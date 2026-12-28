# Hugging Face models: details

Part of the [metal-ssm](https://github.com/karpev98/metal-ssm) documentation: [Hugging Face models](huggingface.md) · [Operators](operators.md) · [Performance](performance.md) · [How it works](how-it-works.md) · [Keras](keras.md) · [JAX](jax.md)

`metal_ssm.patch_hf_models()` routes the recurrent layers of the supported `transformers` architectures to the Metal kernels on `mps`; the [README](https://github.com/karpev98/metal-ssm#hugging-face-models) has the usage example and the table of architectures. This page has the details per model family.

## What goes through the kernels

Prefill, cached decoding and training (backward) all go through the kernels. The tests compare each architecture with the unpatched PyTorch path, using small random-weight configs (`tests/test_transformers_models.py`, `transformers` 4.57, 5.26 and 5.27). For Falcon-Mamba training, the patch follows the model's own forward, which RMS-normalizes `time_step` before `dt_proj`. The upstream fused CUDA training kernel normalizes `delta` after `dt_proj` instead, so a patched training step matches the model's PyTorch path but not a CUDA one.

## `transformers` versions

`transformers` 4.48 to 4.57 and 5.26 or newer are supported. Version 5 gives these models another kernel and cache interface, which changed several times before 5.26; on 5.0 to 5.25 the patch leaves the models on PyTorch and says so in a warning. The Hub remote-code RWKV-5 and RWKV-6 models are not tested on version 5. What differs on 5:

- The models no longer read the cache position, so a cached token has no GPU wait left for the patch to remove there.
- The sparse MoE MLPs run on PyTorch's grouped matmul and keep the model's own code (see [below](#mixture-of-experts-routing)).
- `NemotronH`, `Qwen3_5`, `Qwen3_5Moe`, `Qwen4`, `Qwen4Moe`, `Qwen4Exp`, `LaraMini`, `OlmoHybrid`, `KimiLinear`, `Glm5Next` and `BailingHybrid` are part of the library and are patched, and so is `Zamba` (on version 4 it stays on PyTorch).
- A cache that records past states (`cache.activate_past_recording()`, for `crop`) takes the separate kernels, not the fused step.

## Cached decoding

A cached one-token call (each step of `generate` after the prefill) of `Mamba2`, `FalconH1`, `Bamba`, `Zamba2`, `GraniteMoeHybrid`, `NemotronH`, `Qwen3Next`, `Qwen3_5`, `Qwen4` (both with their MoE forms) and `LaraMini` runs everything between the layer's input and output projections in one fused call, [`ops.mamba2_block_step`](operators.md#mamba2_ssd--mamba2_step) or [`ops.gated_deltanet_block_step`](operators.md#gated_deltanet--gated_deltanet_step), instead of the conv update, the state update and the gated RMSNorm one after the other. The cache is updated the way the model does it (conv and SSM states in place, the Qwen3-Next recurrent state replaced), so a cache can move between patched and unpatched calls. Per token this is 1.4 times faster for `Mamba2` and 4 to 10% for `Qwen3Next` ([measurements](performance.md#block-decode-fused-steps)).

The fused step is taken only when the call is the model's own single-token branch: one token, a cache with a previous state, the cache position past 0 where the model checks it, cache states in the model's dtype, conv width 2 to 4, SiLU activation and no gradient needed. Every other call (prefill, several tokens at once, a call that needs gradients) runs as before on the separate kernels, as does every call with `disabled_ops=("mamba2_block_step",)` or `("gated_deltanet_block_step",)`. The models of `transformers` 4 read `cache_position[0] > 0` in every layer, which waits for the GPU; the fused path reads it once per token. Every class of the Mamba-2 family builds its input projection without extra MLP slots, so the check on its width never rejects a model.

`KimiLinear`, `Glm5Next` and `BailingHybrid` decode a token on [`ops.kimi_delta_attention_block_step`](operators.md#kimi_delta_attention--kimi_delta_attention_block_step), under the same conditions, except that the recurrent state stays in fp32 as these models cache it. A one-token call that cannot take it runs the conv kernel and the model's own recurrence.

`OlmoHybrid` keeps the separate kernels: it doubles beta after the sigmoid, which the patch does not route to the fused step. So does a `Qwen4` model whose output gate is a sigmoid (`output_gate_type="sigmoid"`).

The Mamba-1 models (`Mamba`, `FalconMamba`, `Jamba`, `Zamba`) decode a token on [`ops.mamba1_block_step`](operators.md#selective_scan--selective_scan_step--mamba1_block_step). It includes `x_proj` and `dt_proj`, so on top of the conditions above those two must be plain linear layers: with a quantized layer, an adapter or a hook on either of them the block keeps the separate kernels, as it does when the call passes an attention mask or with `disabled_ops=("mamba1_block_step",)`. The SSM state may be in fp32 or in the model's dtype. The separate path runs the conv update and `selective_scan_step` with the model's projections between them, and on `transformers` 4 reads the cache position of `Mamba` and `FalconMamba` once per token instead of twice per layer. On its own it takes 8 to 14% longer per token than the unpatched model on M5 Max; the fused step is on par for `Mamba` in fp32 on `transformers` 4.57 and 1.1 to 1.4 times faster in the other cases ([measurements](performance.md#block-decode-fused-steps)).

In fp32 the fused and separate paths agree to rounding (1e-6 on the logits). In bf16 and fp16 the fused kernel rounds once per stage where the separate kernels round every intermediate tensor, so layer outputs differ by a few percent of their largest entry in bf16, as far as either is from an fp32 run. For `Mamba` with random weights the bf16 logits of the two paths differ by up to 9 to 14% of the largest logit; measured against an fp32 run, the fused path is the closest of the three (rms error 0.08, against 0.09 for the separate kernels and 0.10 unpatched). On a model with sparse MoE MLPs (Qwen3-Next, Granite) such a difference can change the expert chosen for a token.

## Mixture-of-experts routing

This section is about `transformers` 4. The sparse MLPs of `Qwen3Next` and `GraniteMoeHybrid` wait for the GPU while they route. Qwen3-Next asks, for every expert of every MoE layer, which token rows chose it; with 8 experts that is 8 waits per layer for a token that uses 2 of them. For a call of up to 64 token rows that needs no gradient, the patch reads the chosen experts once per layer and runs only those, in the model's order, so the result is the model's bit for bit. Per token that is 1.6 times faster on a 4-layer bf16 model with 8 experts ([measurements](performance.md#block-decode-fused-steps)). Longer calls and calls that need gradients keep the model's routing.

Granite sorts the rows by expert and reads the group sizes once per layer already; the patch only skips the experts that got no row, which the model runs on empty tensors (1 to 5% of a token with 32 experts). The one read per layer remains.

## Autocast

The patched models run under `torch.autocast("mps", dtype=torch.float16)` or `torch.bfloat16`: prefill, `generate` and training steps. Autocast hands the kernels activations in the half dtype together with fp32 parameters and cache states; the kernel entry points of the patch cast those to the dtype of the activations, as the framework's own ops do under autocast. Logits and gradients stay within 1e-2 of the unpatched autocast run (fp16; bf16 is coarser). A cached token usually takes the separate kernels there, because the cache states are not in the dtype of the layer input. For decoding, a model converted to the half dtype (`model.to(torch.bfloat16)`) is the faster choice.

## Dense layers

The recurrent layers are only part of these models: the projections, MLPs and the LM head around them are `nn.Linear` layers, and they take a large part of a patched fp32 prefill (68% and 77% in the two [hybrid checkpoints measured](performance.md#hybrid-checkpoints-granite-40-h-and-falcon-h1), more in xLSTM-7B). For the architectures that `transformers` itself provides (every row of the table except the Hub remote-code RWKV-5, RWKV-6 and RWKV-7 models) the patch therefore also sends the model's `nn.Linear` layers through [`ops.linear`](operators.md#linear). By default that is PyTorch's own product and nothing changes. With `fp32_matmul_precision="high"` on M5, fp32 layers run on a Metal 4 tensor-op kernel when no gradient is needed, at TF32 accuracy: a long fp32 prefill gets 1.2 to 2.5 times faster, depending on how much of the model is dense layers ([measurements](performance.md)). The layers are switched to an `nn.Linear` subclass with the same parameters on the model's first patched forward and switched back by `unpatch()`. Attention layers of the hybrid models keep PyTorch's `scaled_dot_product_attention`, which is 0.5–6% of a prefill; their query, key, value and output projections are dense layers and take the fast path. In a mixture-of-experts model a TF32-sized difference can send a token to another expert, and its logits then differ by more than the rounding itself: in the random-weight Qwen3-Next test model that happens at 10 of 192 positions.

## RWKV-5 and RWKV-6 (Hub remote code)

The RWKV-5 and RWKV-6 checkpoints on the Hub ship their own modeling code (`trust_remote_code=True`). The patch hooks it whether the model was loaded before or while the patch is active. These files were written for `transformers` 4.34, and current versions refuse to load them: an import check for `bitsandbytes`, a `time_first` entry in `_keep_in_fp32_modules`, and no `generate`. `RWKV/rwkv-5-world-*` also requires the CUDA-only `flash-rwkv` package (checked through `pkg_resources`), and RWKV-6's `_init_weights` gives `time_decay` the wrong shape for models built with `from_config`. If you load the model *while* the patch is active, the patch fixes these for those classes until `unpatch()`:

```python
with metal_ssm.patch_hf_models():
    model = AutoModelForCausalLM.from_pretrained(
        "RWKV/v6-Finch-1B6-HF", trust_remote_code=True, dtype=torch.bfloat16
    ).to("mps")
    out = model.generate(**inputs, max_new_tokens=32)
```

Their PyTorch fallback updates the recurrent state under `no_grad`, so training without the patch gives the decay parameters no gradient at all. With the patch, gradients flow through the full recurrence; the tests compare them with the fp32 reference ops. For `RWKV/rwkv-5-world-*`, the patch provides stand-in `flash_rwkv` and `pkg_resources` modules only while that file is imported, and removes them afterwards; the CUDA function they stand in for is replaced by the Metal kernel, so it is never called. The tests pin the reviewed revisions of `RWKV/v5-Eagle-7B-HF`, `RWKV/v6-Finch-1B6-HF` and `RWKV/rwkv-5-world-1b5`.

## RWKV-7 (`fla-hub`)

The `fla-hub/rwkv7-*` checkpoints (RWKV-7 "Goose") have a `modeling_rwkv7.py` that only re-exports `fla.models.rwkv7`, and `fla` needs Triton. `metal_ssm.models.rwkv7` is a PyTorch port of that model with `fla`'s class names, config fields and parameter names, so the checkpoints load unchanged; `patch_hf_models()` (or `install_import_shims()`) registers it as `fla.models.rwkv7` when `fla` isn't installed:

```python
with metal_ssm.patch_hf_models():
    model = AutoModelForCausalLM.from_pretrained(
        "fla-hub/rwkv7-1.5B-world", trust_remote_code=True, dtype=torch.bfloat16
    ).to("mps")
    out = model.generate(**inputs, max_new_tokens=32)
```

The recurrence runs on `ops.rwkv7` on `mps` (the fp32 reference elsewhere) for prefill, cached decoding (`generate`, a per-layer cache with the two token-shift states and the fp32 wkv state), packed sequences (`cu_seqlens`), left padding and training. Single-token calls that need no gradients, which is every step of `generate` after the prefill, run the time mixing of each layer as one `ops.rwkv7_block_step` kernel ([1.1× to 1.3× faster decoding](performance.md#block-decode-fused-steps)); with gradients, on other devices, for head sizes other than 32, 64 and 128, or with `rwkv7_block_step` in `disabled_ops`, they run the separate ops as before. `fla`'s fused Triton helpers are plain PyTorch here, and its fused cross-entropy is the unfused one (the `use_l2warp` gradient term is kept). Hybrid configs with attention layers (`config.attn`) are not supported. The tests (`tests/test_rwkv7_model.py`) compare the forward with an independent per-token implementation of the official RWKV-7 recurrence, decoding and packing with full forwards, Metal gradients with the reference ops, and load the pinned `fla-hub/rwkv7-0.1B-g1` modeling file and config (no weights); they don't compare against `fla` itself or a real checkpoint.

## xLSTM

For xLSTM, the patch replaces the forward of the mLSTM backend: the one built into `transformers`, and the one of the `xlstm` package (`mlstm_kernels`) that `transformers` prefers when it is installed. It applies on `mps` whatever kernels the config names, and leaves `train_with_padding` and the `siging` kernels alone. The result is the exact recurrence, whatever `chunk_size` says. The xLSTM-7B config names Triton kernels: the built-in backend ignores the names, while the `xlstm` package cannot build the model on a Mac until you pass its `native` kernel names, as the model card shows. In `transformers` 4.57 the built-in backend fails on sequences of `chunk_size` (64) or more tokens, with a `TypeError` or a reshape error depending on the length and mode, on CPU as well as on `mps`; the patched model runs them.

The recurrence is a small part of an xLSTM forward next to the projections around it, so the [dense path](#dense-layers) matters most here: with `fp32_matmul_precision="high"` a long fp32 prefill is about 2.5 times faster.

The tests cover a small random-weight model. `benchmarks/check_xlstm_7b.py` checks the xLSTM-7B checkpoint itself (`NX-AI/xLSTM-7b`, 6.87 B parameters); on M5 Max with `transformers` 4.57.6:

- **fp32:** on a 319-token prompt the patched logits agree to 3e-6 (largest difference over largest logit) with unpatched token-by-token decoding and to 7e-6 with the full forward of the `xlstm` package; the next-token loss is 1.8666 nats in all three. 64 greedy tokens are identical, a prompt fed in two halves through the cache matches one call to 3e-6, and the gradients of a 48-token training step (first and last block) agree to 2e-6 with the built-in backend and 4e-6 with the `xlstm` package.
- **fp32 with `fp32_matmul_precision="high"`** (`--matmul-precision high`): the dense layers and the recurrence use TF32 products. On the 319-token prompt the logits differ from the fp32 ones by 2.7e-3 (0.011 mean absolute logit difference, every argmax the same), the next-token loss is still 1.8666 nats and 64 greedy tokens are identical.
- **bf16:** greedy generation is still identical, but logits are only comparable up to bf16 rounding of the whole model. Measured against the fp32 logits, the patched full forward differs by 3.0% (0.08 mean absolute logit difference, 99.4% same argmax), unpatched token-by-token decoding by 4.2% (0.12, 98.4%) and the full forward of the `xlstm` package by 9.7% (0.12, 99.1%); the next-token losses are 1.870, 1.867 and 1.867 nats. The recurrence keeps its state and sums in fp32; on M5 the products of bf16 inputs are TF32. The `xlstm` package's native chunkwise kernel fails on bf16 inputs on `mps` when it starts without a state (prefill with `use_cache=False`, training); the patched model runs those.

## Import shims

`install_import_shims()` alone registers drop-in `causal_conv1d`, `mamba_ssm` and `fla` modules for other code that imports those packages.
