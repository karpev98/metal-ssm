# metal-ssm

Metal kernels for state-space and linear-recurrent sequence layers — Mamba-1, Mamba-2, Gated DeltaNet, RWKV-4 to RWKV-7, xLSTM (mLSTM and sLSTM) and their companion ops — on Apple Silicon (M1–M5), for **MLX** and **PyTorch** (`device="mps"`).

- **Training and inference:** forward, backward, and single-token decode steps.
- **Variable-length batches:** packed sequences via `cu_seqlens`, with per-sequence initial and final states.
- **One shader core, two frameworks:** the same Metal kernels serve MLX and PyTorch MPS.
- **Nothing to build:** the Metal Shading Language sources ship with the package and are compiled at runtime by macOS. No Xcode, no C++ or Objective-C++ extensions.
- **Tuned per chip generation:** M5 runs chunk-parallel paths on Metal 4 tensor ops; M1–M4 use `simdgroup_matrix` kernels.

## Contents

- [Installation](https://github.com/karpev98/metal-ssm#installation)
- [Quickstart](https://github.com/karpev98/metal-ssm#quickstart)
- [Hugging Face models](https://github.com/karpev98/metal-ssm#hugging-face-models)
- [Operators](https://github.com/karpev98/metal-ssm#operators)
- [Performance](https://github.com/karpev98/metal-ssm#performance)
- [How it works](https://github.com/karpev98/metal-ssm#how-it-works)
- [Configuration](https://github.com/karpev98/metal-ssm#configuration)
- [Benchmarks and development](https://github.com/karpev98/metal-ssm#benchmarks-and-development)
- [License](https://github.com/karpev98/metal-ssm#license)

## Installation

Requires macOS on Apple Silicon and Python 3.11 or newer. MLX and PyTorch are optional extras; neither pulls in the other.

```bash
pip install "metal-ssm[mlx]"     # MLX
pip install "metal-ssm[torch]"   # PyTorch MPS
```

The latest development version installs from GitHub: `pip install "metal-ssm[mlx] @ git+https://github.com/karpev98/metal-ssm"`.

For development (both frameworks plus test and lint tools):

```bash
git clone https://github.com/karpev98/metal-ssm && cd metal-ssm
pip install -e ".[mlx,torch,dev]"
```

## Quickstart

All operators live in `metal_ssm.ops` and take MLX arrays or PyTorch MPS tensors.

### PyTorch

```python
import torch
import metal_ssm
from metal_ssm import ops

metal_ssm.warmup()  # optional: compile shaders ahead of time

x = torch.randn(2, 512, 1024, device="mps", dtype=torch.bfloat16, requires_grad=True)
w = torch.randn(1024, 4, device="mps", dtype=torch.bfloat16, requires_grad=True)
z = torch.randn(2, 512, 1024, device="mps", dtype=torch.bfloat16, requires_grad=True)
norm_w = torch.ones(1024, device="mps", dtype=torch.bfloat16, requires_grad=True)

y = ops.causal_conv1d(x, w, activation="silu")
out = ops.rmsnorm_gated(y, z, norm_w, group_size=256, norm_before_gate=True)
out.sum().backward()
```

### MLX

```python
import mlx.core as mx
from metal_ssm import ops

x = mx.random.normal((2, 512, 1024)).astype(mx.bfloat16)
w = mx.random.normal((1024, 4)).astype(mx.bfloat16)

y = ops.causal_conv1d(x, w, activation="silu")
mx.eval(y)
```

## Hugging Face models

`patch_hf_models()` routes the RWKV, Mamba, Mamba-2, Gated DeltaNet and xLSTM layers of Hugging Face `transformers` models to the Metal kernels when the model runs on `mps`. You don't change any model code. Only the architectures in the table below are affected: attention models are left alone, and in hybrid models the attention layers stay on PyTorch.

> `patch_hf_models()` and `unpatch_hf_models()` were called `patch_transformers()` and `unpatch_transformers()` up to version 0.1.3. The old names still work and emit a `FutureWarning`; they will be removed in a future release.

Example:

```python
import torch
import metal_ssm
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "<model id>"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("mps")
inputs = tokenizer("The capital of France is", return_tensors="pt").to("mps")

with metal_ssm.patch_hf_models():  # or call it once; unpatch_hf_models() reverts it
    out = model.generate(**inputs, max_new_tokens=32)
print(tokenizer.decode(out[0]))
```

| Architecture | Examples | Layers on Metal |
| :--- | :--- | :--- |
| `Rwkv` | RWKV-4 (Raven, Pile) | WKV, decode step |
| Hub remote code `Rwkv5` | `RWKV/v5-Eagle-7B-HF` | WKV with bonus, decode step |
| Hub remote code `Rwkv5` (World) | `RWKV/rwkv-5-world-*` | WKV with bonus, decode step |
| Hub remote code `Rwkv6` | `RWKV/v6-Finch-*-HF` | WKV with bonus, decode step |
| Hub remote code `RWKV7` (`fla`) | `fla-hub/rwkv7-*` (e.g. `rwkv7-0.1B-g1`, `rwkv7-1.5B-world`) | whole model ported to PyTorch; generalized delta rule, decode step |
| `Mamba` | Mamba | conv, selective scan, decode step |
| `FalconMamba` | Falcon-Mamba | conv, selective scan, decode step |
| `Jamba` | Jamba | conv, selective scan, decode step |
| `Mamba2` | Mamba-2, Codestral Mamba | conv, SSD scan, decode step |
| `FalconH1` | Falcon-H1 | conv, SSD scan, decode step |
| `Bamba` | Bamba | conv, SSD scan, decode step |
| `Zamba2` | Zamba2 | conv, SSD scan, decode step |
| `GraniteMoeHybrid` | Granite 4.0 hybrid (H) | conv, SSD scan, decode step |
| `NemotronH` | Nemotron-H | conv, SSD scan, decode step (not tested) |
| `Qwen3Next` | Qwen3-Next | conv, Gated DeltaNet, decode step |
| `xLSTM` | xLSTM-7B (`NX-AI/xLSTM-7b`) | mLSTM recurrence, decode step |

Prefill, cached decoding and training (backward) all go through the kernels. The tests compare each architecture with the unpatched PyTorch path, using small random-weight configs (`tests/test_transformers_models.py`, `transformers` 4.57). For Falcon-Mamba training, the patch follows the model's own forward, which RMS-normalizes `time_step` before `dt_proj`. The upstream fused CUDA training kernel normalizes `delta` after `dt_proj` instead, so a patched training step matches the model's PyTorch path but not a CUDA one.

The recurrent layers are only part of these models: the projections, MLPs and the LM head around them are `nn.Linear` layers, and they take a large part of a patched fp32 prefill (68% and 77% in the two hybrid checkpoints measured below, more in xLSTM-7B). For the architectures that `transformers` itself provides (every row above except the Hub remote-code RWKV-5, RWKV-6 and RWKV-7 models) the patch therefore also sends the model's `nn.Linear` layers through [`ops.linear`](https://github.com/karpev98/metal-ssm#linear). By default that is PyTorch's own product and nothing changes. With `fp32_matmul_precision="high"` on M5, fp32 layers run on a Metal 4 tensor-op kernel when no gradient is needed, at TF32 accuracy: a long fp32 prefill gets 1.2 to 2.5 times faster, depending on how much of the model is dense layers ([measurements](https://github.com/karpev98/metal-ssm#performance)). The layers are switched to an `nn.Linear` subclass with the same parameters on the model's first patched forward and switched back by `unpatch()`. Attention layers of the hybrid models keep PyTorch's `scaled_dot_product_attention`, which is 0.5–6% of a prefill; their query, key, value and output projections are dense layers and take the fast path. In a mixture-of-experts model a TF32-sized difference can send a token to another expert, and its logits then differ by more than the rounding itself: in the random-weight Qwen3-Next test model that happens at 10 of 192 positions.

The RWKV-5 and RWKV-6 checkpoints on the Hub ship their own modeling code (`trust_remote_code=True`). The patch hooks it whether the model was loaded before or while the patch is active. These files were written for `transformers` 4.34, and current versions refuse to load them: an import check for `bitsandbytes`, a `time_first` entry in `_keep_in_fp32_modules`, and no `generate`. `RWKV/rwkv-5-world-*` also requires the CUDA-only `flash-rwkv` package (checked through `pkg_resources`), and RWKV-6's `_init_weights` gives `time_decay` the wrong shape for models built with `from_config`. If you load the model *while* the patch is active, the patch fixes these for those classes until `unpatch()`:

```python
with metal_ssm.patch_hf_models():
    model = AutoModelForCausalLM.from_pretrained(
        "RWKV/v6-Finch-1B6-HF", trust_remote_code=True, dtype=torch.bfloat16
    ).to("mps")
    out = model.generate(**inputs, max_new_tokens=32)
```

Their PyTorch fallback updates the recurrent state under `no_grad`, so training without the patch gives the decay parameters no gradient at all. With the patch, gradients flow through the full recurrence; the tests compare them with the fp32 reference ops. For `RWKV/rwkv-5-world-*`, the patch provides stand-in `flash_rwkv` and `pkg_resources` modules only while that file is imported, and removes them afterwards; the CUDA function they stand in for is replaced by the Metal kernel, so it is never called. The tests pin the reviewed revisions of `RWKV/v5-Eagle-7B-HF`, `RWKV/v6-Finch-1B6-HF` and `RWKV/rwkv-5-world-1b5`.

The `fla-hub/rwkv7-*` checkpoints (RWKV-7 "Goose") have a `modeling_rwkv7.py` that only re-exports `fla.models.rwkv7`, and `fla` needs Triton. `metal_ssm.models.rwkv7` is a PyTorch port of that model with `fla`'s class names, config fields and parameter names, so the checkpoints load unchanged; `patch_hf_models()` (or `install_import_shims()`) registers it as `fla.models.rwkv7` when `fla` isn't installed:

```python
with metal_ssm.patch_hf_models():
    model = AutoModelForCausalLM.from_pretrained(
        "fla-hub/rwkv7-1.5B-world", trust_remote_code=True, dtype=torch.bfloat16
    ).to("mps")
    out = model.generate(**inputs, max_new_tokens=32)
```

The recurrence runs on `ops.rwkv7` on `mps` (the fp32 reference elsewhere) for prefill, cached decoding (`generate`, a per-layer cache with the two token-shift states and the fp32 wkv state), packed sequences (`cu_seqlens`), left padding and training. `fla`'s fused Triton helpers are plain PyTorch here, and its fused cross-entropy is the unfused one (the `use_l2warp` gradient term is kept). Hybrid configs with attention layers (`config.attn`) are not supported. The tests (`tests/test_rwkv7_model.py`) compare the forward with an independent per-token implementation of the official RWKV-7 recurrence, decoding and packing with full forwards, Metal gradients with the reference ops, and load the pinned `fla-hub/rwkv7-0.1B-g1` modeling file and config (no weights); they don't compare against `fla` itself or a real checkpoint.

For xLSTM, the patch replaces the forward of the mLSTM backend: the one built into `transformers`, and the one of the `xlstm` package (`mlstm_kernels`) that `transformers` prefers when it is installed. It applies on `mps` whatever kernels the config names, and leaves `train_with_padding` and the `siging` kernels alone. The result is the exact recurrence, whatever `chunk_size` says. The xLSTM-7B config names Triton kernels: the built-in backend ignores the names, while the `xlstm` package cannot build the model on a Mac until you pass its `native` kernel names, as the model card shows. In `transformers` 4.57 the built-in backend fails on sequences of `chunk_size` (64) or more tokens, with a `TypeError` or a reshape error depending on the length and mode, on CPU as well as on `mps`; the patched model runs them.

The recurrence is a small part of an xLSTM forward next to the projections around it, so the dense path above matters most here: with `fp32_matmul_precision="high"` a long fp32 prefill is about 2.5 times faster.

The tests cover a small random-weight model. `benchmarks/check_xlstm_7b.py` checks the xLSTM-7B checkpoint itself (`NX-AI/xLSTM-7b`, 6.87 B parameters); on M5 Max with `transformers` 4.57.6:

- **fp32:** on a 319-token prompt the patched logits agree to 3e-6 (largest difference over largest logit) with unpatched token-by-token decoding and to 7e-6 with the full forward of the `xlstm` package; the next-token loss is 1.8666 nats in all three. 64 greedy tokens are identical, a prompt fed in two halves through the cache matches one call to 3e-6, and the gradients of a 48-token training step (first and last block) agree to 2e-6 with the built-in backend and 4e-6 with the `xlstm` package.
- **fp32 with `fp32_matmul_precision="high"`** (`--matmul-precision high`): the dense layers and the recurrence use TF32 products. On the 319-token prompt the logits differ from the fp32 ones by 2.7e-3 (0.011 mean absolute logit difference, every argmax the same), the next-token loss is still 1.8666 nats and 64 greedy tokens are identical.
- **bf16:** greedy generation is still identical, but logits are only comparable up to bf16 rounding of the whole model. Measured against the fp32 logits, the patched full forward differs by 3.0% (0.08 mean absolute logit difference, 99.4% same argmax), unpatched token-by-token decoding by 4.2% (0.12, 98.4%) and the full forward of the `xlstm` package by 9.7% (0.12, 99.1%); the next-token losses are 1.870, 1.867 and 1.867 nats. The recurrence keeps its state and sums in fp32; on M5 the products of bf16 inputs are TF32. The `xlstm` package's native chunkwise kernel fails on bf16 inputs on `mps` when it starts without a state (prefill with `use_cache=False`, training); the patched model runs those.

`install_import_shims()` alone registers drop-in `causal_conv1d`, `mamba_ssm` and `fla` modules for other code that imports those packages.

## Operators

| Operator | Layer | Backward | Decode step | `cu_seqlens` |
| :--- | :--- | :---: | :---: | :---: |
| `causal_conv1d`, `causal_conv1d_update` | Depthwise causal conv (`K <= 4`), optional SiLU | yes | `causal_conv1d_update` | yes |
| `rmsnorm_gated` | Group RMSNorm with optional SiLU gate | yes | — | — |
| `mamba2_ssd`, `mamba2_step` | Mamba-2 SSD | yes | `mamba2_step` | yes |
| `gated_deltanet`, `gated_deltanet_step` | Gated DeltaNet | yes | `gated_deltanet_step` | yes |
| `rwkv4` | RWKV-4 WKV (`transformers` `Rwkv` state format) | yes | single-token calls | — |
| `rwkv7` | RWKV-7 generalized delta rule | yes | — | yes |
| `selective_scan`, `selective_scan_step` | Mamba-1 selective scan (S6), `d_state <= 16` | yes | `selective_scan_step` | — |
| `rwkv6`, `rwkv5` | RWKV-6 / RWKV-5 linear attention with bonus (runs on the `rwkv7` kernels) | yes | — | yes |
| `mlstm` | xLSTM mLSTM (matrix memory with exponential gating) | yes | single-token calls | — |
| `slstm` | xLSTM sLSTM (scalar memory with recurrent memory mixing), `D <= 1024` | yes | single-token calls | — |
| `linear` | Dense layer; fp32 on Metal 4 tensor ops on M5 (PyTorch, opt-in) | framework's | — | — |
| `mamba2_quant_step`, `gated_deltanet_quant_step` | Decode step fused with a group-64 `uint4` GEMV (opt-in) | — | yes | — |

### `causal_conv1d` / `causal_conv1d_update`

Depthwise causal 1D convolution over `(B, L, C)` inputs with kernel width up to 4. Optional fused SiLU/Swish activation, prefill state passing, packed batches (`cu_seqlens` or `seq_idx`), strided views, and fused backward. `causal_conv1d_update` is the single-token rolling-state update.

### `rmsnorm_gated`

Fused root-mean-square normalization with optional SiLU gating, `norm_before_gate=True` or `False`, over arbitrary group sizes.

### `mamba2_ssd` / `mamba2_step`

Chunked Mamba-2 structured state space duality over `(B, L, H, P)` inputs: prefill with optional `D`, `z`, `dt_bias`, softplus and `dt_limit`; packed batches via `cu_seqlens` or `seq_idx`; state-recomputing backward; and a single-step decode. On PyTorch on M5, a dense call that needs no gradient runs on Metal 4 tensor ops ([details](https://github.com/karpev98/metal-ssm#chunk-parallel-paths)), which is what the prefill of a patched Falcon-H1 or Granite 4.0 hybrid model uses.

### `gated_deltanet` / `gated_deltanet_step`

Chunked Gated DeltaNet over head-last inputs, with fp32 WY (Householder) triangular solves, optional in-kernel q/k L2 normalization, a recomputing backward and a single-step decode.

### `rwkv4`

RWKV-4 WKV recurrence per channel, with `w = -exp(time_decay)` and `u = time_first`:

```text
y_t = (A_{t-1} + e^{u + k_t} v_t) / (B_{t-1} + e^{u + k_t})
A_t = e^w A_{t-1} + e^{k_t} v_t,    B_t = e^w B_{t-1} + e^{k_t}
```

`k, v` have shape `(B, T, C)`; `time_decay, time_first` have shape `(C,)`. The state is fp32 `(B, 3, C)` with rows `(num, den, max)`, the overflow-safe form `transformers` caches (`A = num * e^max`), so cached states pass through unchanged. One thread per (batch, channel) runs the recurrence in time; the backward replays 16-token chunks from checkpoints and keeps its adjoints in the same scaled form, so keys far outside the fp32 `exp` range stay finite. Gradients flow to `time_decay`, `time_first`, `k` and `v`, not into `initial_state` (as with the CUDA kernel).

```python
y, state = ops.rwkv4(time_decay, time_first, k, v, initial_state=state, return_final_state=True)
```

### `rwkv7`

RWKV-7 generalized delta rule:

```text
S_t = diag(exp(w_t)) S_{t-1} + b_t (a_t^T S_{t-1}) + k_t v_t^T
y_t = scale * r_t^T S_t
```

`r, w, k, a, b` have shape `(B, T, H, K)`, `v` has shape `(B, T, H, V)`, and `w` is the log decay. This follows the FLA `chunk_rwkv7` convention (`a = -kk`, `b = kk * a_lr`). Metal kernels cover K in {32, 64, 128} and any V; other K fall back to the reference. Supports `initial_state` (any float dtype), `return_final_state` (fp32) and `cu_seqlens`.

```python
y, final_state = ops.rwkv7(r, w, k, v, a, b, scale=K**-0.5, return_final_state=True)
```

### `selective_scan` / `selective_scan_step`

Mamba-1 selective scan with a per-channel fp32 state of `N` entries:

```text
delta_t = softplus(dt_t + dt_bias)
h_t     = exp(delta_t * A) * h_{t-1} + delta_t * B_t * x_t
y_t     = (C_t . h_t + D * x_t) * silu(z_t)
```

`x, dt, z` have shape `(B, T, D)`, `B, C` have shape `(B, T, N)` or `(B, T, G, N)` (channel `d` reads group `d // (D / G)`), `A` is `(D, N)` (`-exp(A_log)`), and `D`, `dt_bias` are `(D,)`. Softplus, `D`, `z` and `dt_bias` are optional. Metal kernels cover `N <= 16` (Mamba, Falcon-Mamba and Jamba all use 16); larger `N` falls back to the reference. Supports `initial_state` and `return_final_state` (fp32). The `mamba_ssm` shims add `selective_scan_fn`, `mamba_inner_fn` and the Mamba-1 form of `selective_state_update`.

```python
y, final_state = ops.selective_scan(
    x, dt, A, B, C, D, z, dt_bias=dt_bias, dt_softplus=True, return_final_state=True
)
```

### `rwkv6` / `rwkv5`

RWKV-6 (Finch) recurrence with a per-channel bonus `u`:

```text
y_t = scale * r_t^T (S_{t-1} + diag(u) k_t v_t^T)
S_t = diag(exp(w_t)) S_{t-1} + k_t v_t^T
```

`r, w, k` have shape `(B, T, H, K)`, `v` has shape `(B, T, H, V)`, `u` has shape `(H, K)`, and `w` is the log decay, as in FLA `chunk_rwkv6`. `scale` defaults to `K**-0.5` like FLA; RWKV-6 models use `scale=1.0`. `rwkv5` is the same op with a decay that is constant over time: its `w` is the `(H, K)` log decay.

There is no separate kernel. RWKV-6 is RWKV-7 with `a = b = 0` on `w, k, v` shifted one step in time, plus the bonus term and a last-step update of the final state, so forward and backward run on the `rwkv7` kernels (and K outside {32, 64, 128} falls back to the reference the same way). Supports `initial_state`, `return_final_state` (fp32) and `cu_seqlens` (the shift restarts at each sequence). `install_import_shims()` registers `fla.ops.rwkv6.chunk_rwkv6` and `fused_recurrent_rwkv6` (FLA argument order `r, k, v, w, u`; `reverse=True` is not supported).

```python
y, final_state = ops.rwkv6(r, w, k, v, u, scale=1.0, return_final_state=True)
```

### `mlstm`

The mLSTM of [xLSTM](https://arxiv.org/abs/2405.04517): a matrix memory `C` with a normalizer `n`, exponential input gate and the log-space stabilizer `m`:

```text
m_t = max(logsigmoid(f_t) + m_{t-1}, i_t)
f'  = exp(logsigmoid(f_t) + m_{t-1} - m_t),    i' = exp(i_t - m_t)
C_t = f' C_{t-1} + i' k_t v_t^T,    n_t = f' n_{t-1} + i' k_t
h_t = q~^T C_t / (max(|q~ . n_t|, exp(-m_t)) + eps),    q~ = q_t / sqrt(K)
```

`q, k` have shape `(B, T, H, K)`, `v` has shape `(B, T, H, V)`, and `igate`, `fgate` are the `(B, T, H)` gate pre-activations. The state is `(C (B, H, K, V), n (B, H, K), m (B, H))` in the stabilized form of `mlstm_kernels` and `transformers` (the true memory times `exp(-m)`), so states can be passed between the two. Supports `initial_state` and `return_final_state` (fp32); gradients flow to every input, including the initial state. Any K and V.

```python
h, (C, n, m) = ops.mlstm(q, k, v, igate, fgate, return_final_state=True)
```

A Metal kernel (`mlstm.metal`) scans `m` exactly in fp32, so gates far outside the fp32 `exp` range stay finite. With `m` known, the memory is a linear recurrence with a scalar decay, and it runs on one of three routes, chosen by the per-head state size `K * (V + 1)`:

- **Small heads** (up to 2048 entries; up to 8192 on PyTorch without gradients, on M1–M4): the `rwkv7` kernels with `a = b = 0`. An extra value column of ones carries `n`, and K is split into sub-heads of 128, 64 or 32 (zero-padded to a multiple of 32).
- **Large heads:** 128-token chunks on the framework's batched matmuls; only the states at chunk boundaries are formed.
- **Large heads on M5:** two kernels on Metal 4 tensor ops (`mlstm_tc.metal`), which also take over the scan of `m`. One builds the 64×64 map of every 64-token chunk at once; the other walks the chunks for a tile of 8 to 32 value columns with its slice of the state in threadgroup memory. They serve K up to 832 in multiples of 8 and V in multiples of the tile width. xLSTM-7B (8 heads, 256×512) runs here. The kernels have no backward: on MLX a gradient is that of the matmul route on the same inputs, and on PyTorch a call that needs a gradient takes the matmul route for the forward too. fp32 inputs get full fp32 products at the default `METAL_SSM_FP32_MATMUL_PRECISION=highest`; bf16 inputs and `high` use TF32.

A single token (decoding) is computed directly. Disabling `rwkv7` sends `mlstm` to the reference too.

### `slstm`

The sLSTM of xLSTM: scalar memory cells with exponential gating, where each head's gates read the head's previous hidden state through a recurrent matrix `R` (memory mixing):

```text
raw_g = x_t[g] + bias[g] + R[g] y_{t-1}                       g in (i, f, z, o)
m_t   = max(raw_i, m_{t-1} + logsigmoid(raw_f))               (raw_i while n_{t-1} == 0)
i'    = exp(raw_i - m_t),    f' = exp(m_{t-1} + logsigmoid(raw_f) - m_t)
c_t   = f' c_{t-1} + i' tanh(raw_z),    n_t = f' n_{t-1} + i'
y_t   = sigmoid(raw_o) c_t / n_t
```

`x` has shape `(B, T, 4, H, D)` (gate pre-activations from the layer's input projections), `r` is `(4, H, D, D)` indexed `[gate, head, out, in]`, `bias` is `(4, H, D)`, and the output is `(B, T, H, D)`. The state is fp32 `(B, 4, H, D)` with rows `(y, c, n, m)`. This is the recurrence of the official `xlstm` package's sLSTM cell, which uses the sigmoid forget gate; the paper's exponential forget gate is not offered. Supports `initial_state` and `return_final_state`; gradients flow to `x`, `r` and `bias`, not into the initial state. Metal kernels (`slstm.metal`) cover `D <= 1024`; larger heads fall back to the reference.

```python
y, final_state = ops.slstm(x, r, bias, return_final_state=True)
```

The recurrence is nonlinear in the state, so it cannot be chunked: one threadgroup runs one `(batch, head)` pair token by token, with one thread per hidden unit computing its row of `R y`. The forward saves the state every 32 tokens; the backward replays each segment from its checkpoint.

### `linear`

`ops.linear(x, weight, bias=None)` is `x @ weight.T + bias` for `x (..., I)` and `weight (O, I)`. It exists because PyTorch's fp32 matmul on `mps` does not use the Metal 4 tensor ops of the M5 GPU, while its half-precision matmul and MLX's do: an fp32 model spends most of its time in dense layers that run about 3 times slower than they could.

```python
with metal_ssm.override_config(fp32_matmul_precision="high"), torch.no_grad():
    y = ops.linear(x, weight, bias)
```

With the default `fp32_matmul_precision="highest"` the op is `torch.nn.functional.linear`, bit for bit. With `"high"` on M5, fp32 layers run on `linear_tc.metal`: each simdgroup keeps a 48×32 tile of the output in tensor-op registers and accumulates 16×32×16 products over the input width, 16 simdgroups to a threadgroup sharing the rows of `x` and `weight` they read. The products are TF32 (about 5e-4 relative error per layer) and the sums fp32. The kernel has no backward and needs enough work to pay off, so these stay on PyTorch's product whatever the setting: calls that need a gradient, bf16 / fp16, fewer than 16 rows (a decode step), fewer than 64 outputs, an input width that is not a multiple of 16, and lower tiers. The kernel reads the tensor-op registers in a layout Metal does not document, so the first use checks it against PyTorch and turns it off with a warning if they disagree.

On MLX the op is MLX's matmul, which is TF32 on M5 by itself; `"highest"` gives the fp32-accurate product there.

## Performance

Unless noted: Apple M5, bf16 inputs, one sequence, forward+backward timed as a training step (`value_and_grad` on MLX). "Peak" is peak GPU memory during the step.

### Training step at 32K tokens, same per-head state size

| Op (MLX) | State | Forward | Fwd + bwd | Peak |
| :--- | :--- | ---: | ---: | ---: |
| `rwkv7` | 32 heads, 64×64 | 21 ms | 97 ms | 4.5 GB |
| `gated_deltanet` | 32 heads, 64×64 | 30 ms | 106 ms | 7.7 GB |
| `mamba2_ssd` | 32 heads, 64×64 | 25 ms | 44 ms | 3.3 GB |
| `rwkv7` | 16 heads, 128×128 | 33 ms | 137 ms | 6.2 GB |
| `gated_deltanet` | 16 heads, 128×128 | 28 ms | 96 ms | 8.5 GB |
| `mamba2_ssd` | 16 heads, 128×128 | 24 ms | 48 ms | 3.8 GB |

`gated_deltanet` uses in-kernel q/k L2 normalization; `mamba2_ssd` uses `ngroups = 1` and P = N. With packed batches (16 sequences in 32K tokens), forward+backward takes 102 / 124 / 53 ms (rwkv7 / gated_deltanet / mamba2_ssd) with 64×64 state and 140 / 119 / 59 ms with 128×128.

### Gated DeltaNet: tensor-op path vs recompute kernels (MLX)

16 value heads, K = V = 128.

| Case | Recompute kernels | Tensor-op path |
| :--- | ---: | ---: |
| M5 forward, 4K | 50 ms | 5 ms |
| M5 fwd + bwd, 4K | ≈160 ms | 18 ms |
| M5 fwd + bwd, 32K | 1.35 s, 2.8 GB | 0.15 s, 6.3 GB |
| M5 varlen, 8 sequences in 8K | ≈400 ms, 1.1 GB | 45 ms, 2.0 GB |
| M5 varlen, 16 sequences in 32K | ≈1.55 s, 2.8 GB | 0.15 s, 5.3 GB |
| M1 fwd + bwd, 4K | 1.2 s | 0.1 s, 1.45 GB |
| M1 varlen fwd + bwd, 8K | 4.6 s | 0.21 s |

On M1 the forward alone is about 8× faster at 4K.

### Mamba-2 (MLX)

The chunk-parallel backward on M5 tensor ops is about 1.5× faster than the recompute kernel at 8K–32K tokens, with a 4.4 GB peak at 32K (32 heads, `head_dim` 64, `d_state` 128). Packed batches on the same path:

| Case | Varlen kernels | Chunk-parallel path |
| :--- | ---: | ---: |
| 8 sequences in 8K | ≈580 ms, 0.4 GB | 36 ms, 1.5 GB |
| 16 sequences in 32K | ≈740 ms, 1.6 GB | ≈130 ms, 3.7 GB |

### RWKV-7: chunked vs recurrent backward

Forward+backward, chunked / recurrent backward:

| Case | MLX | PyTorch |
| :--- | ---: | ---: |
| 32 heads, 64×64, 4K | 13 / 20 ms | 17 / 21 ms |
| 32 heads, 64×64, 32K | 97 / 163 ms (4.5 / 4.7 GB) | 117 / 172 ms |
| 16 heads, 128×128, 4K | 16 / 34 ms | 20 / 35 ms |
| 16 heads, 128×128, 32K | 137 / 274 ms (6.2 / 4.9 GB) | 162 / 278 ms |
| 64×64, 16 sequences in 32K | 102 / 130 ms | 127 / 138 ms |
| 128×128, 16 sequences in 32K | 140 / 228 ms | 167 / 251 ms |

The forward takes 2.7 ms at 4K and 21 ms at 32K with 64×64 state (4.3 and 33 ms with 128×128). That matches mlx-lm's forward-only `wkv7_kernel` with K = 128 (33 vs 31 ms at 32K) and is about 25% faster with K = 64 (20 vs 27 ms). On M1 Pro (recurrent backward), the forward takes 84 ms and forward+backward 0.79 s at 32K (32 heads, K = V = 64).

### Mamba-1 selective scan (PyTorch)

bf16, batch 1, `d_state` 16, forward / forward+backward. The last column is the per-token PyTorch loop that `transformers` runs without CUDA kernels (forward, 2K tokens):

| `d_inner`, tokens | M5 Max | M1 Pro | PyTorch loop (M5 Max / M1 Pro) |
| :--- | ---: | ---: | ---: |
| 1536, 2K | 0.8 / 6.4 ms | 2.9 / 22 ms | 92 / 120 ms |
| 1536, 8K | 3.1 / 12 ms | 8.5 / 83 ms | — |
| 5120, 2K | 1.9 / 10 ms | 7.3 / 69 ms | 163 / 235 ms |
| 5120, 8K | 4.5 / 29 ms | 26 / 264 ms | — |

### RWKV-4 WKV (PyTorch)

bf16, forward / forward+backward. The last column is the per-token PyTorch loop `transformers` runs without its CUDA kernel (forward):

| Batch, tokens, channels | M5 Max | M1 Pro | PyTorch loop (M5 Max / M1 Pro) |
| :--- | ---: | ---: | ---: |
| 8, 1K, 2048 | 0.7 / 3.5 ms | 2.8 / 13 ms | 100 / 154 ms |
| 8, 1K, 4096 | 1.2 / 6.6 ms | 5.3 / 26 ms | 115 / 191 ms |
| 1, 4K, 4096 | 2.2 / 12 ms | 6.2 / 21 ms | — |

### xLSTM (fp32)

mLSTM on PyTorch at the xLSTM-7B head size (8 heads, 256×512), `mlstm` / chunkwise PyTorch. "Chunkwise PyTorch" is the `chunkwise--native_autograd` kernel of the `xlstm` package (`mlstm_kernels` 2.0.6) on `mps`, timed through the unpatched and patched backend module:

| Batch, tokens | M5 Max | M1 Pro |
| :--- | ---: | ---: |
| Forward: 1, 512 | 1.0 / 4.3 ms | 9.4 / 10 ms |
| Forward: 1, 2K | 1.9 / 7.5 ms | 20 / 32 ms |
| Forward: 4, 1K | 3.2 / 12 ms | 36 / 46 ms |
| Fwd + bwd: 2, 256 | 4.1 / 6.4 ms | 17 / 23 ms |
| Fwd + bwd: 2, 1K | 16 / 31 ms | 65 / 114 ms |

On M5 a forward without a gradient runs on the tensor-op kernels (the matmul route takes 2.6, 4.7 and 8.2 ms). Everywhere else both sides are batched matmuls, and the gain comes from forming fewer intermediates. A decode step costs the same as the unpatched one (0.21 ms on M5 Max, 0.7 ms on M1 Pro). Small heads run on the Metal kernels: 16 heads of 32×32 at 2K tokens take 2.2 ms forward on the kernels and 2.6 ms on the matmul route on M5 Max (6.4 and 10.7 ms on M1 Pro).

In the whole xLSTM-7B checkpoint (`benchmarks/check_xlstm_7b.py`, M5 Max) the dense layers dominate. In fp32 the recurrence is about 3% of a patched prefill, which takes 0.37 s for 319 tokens and 2.1 s for 1.9K tokens (890 tokens/s), against 0.40 s and 2.1 s on the `xlstm` package's native kernels; greedy decoding runs at 16 tokens/s either way. With `fp32_matmul_precision="high"` the dense layers run on the tensor-op kernel and the fp32 prefill takes 0.25 s and 0.84 s (2300 tokens/s), with logits within 3e-3 of the fp32 ones; decoding stays at 16 tokens/s, since a single token gains nothing from the kernel. In bf16 a prefill takes 0.11 s and 0.57 s (3400 tokens/s), about a tenth of it in the recurrence, and decoding runs at 24 tokens/s. The built-in `transformers` backend has no prefill to compare with: it fails from 64 tokens on.

On MLX on M5 at the 7B head size, a forward on the tensor-op kernels takes 0.5 ms for 512 tokens, 1.6 ms for 2K and 2.8 ms for 4×1K in full fp32, and bf16 inputs take about the same. That is within 20% either way of the kernels of [xLSTM-Metal](https://github.com/MLXPorts/xLSTM-metal) 0.4.0 in its own layout (0.5–0.7, 1.6 and 2.8 ms; it is slower on lengths that are not a multiple of 64, 2.2 against 1.7 ms at 1909 tokens), and the two agree to 4e-6. The matmul route, which a gradient goes through, follows `METAL_SSM_FP32_MATMUL_PRECISION`: at 2K tokens `highest` takes 8.1 ms forward and 30 ms forward+backward, `high` (TF32, 2e-3 relative difference) 3.0 and 15 ms, the same as bf16 inputs.

Two hybrid checkpoints with the same setting (`benchmarks/check_hf_dense.py`, M5 Max, `transformers` 4.57.6, prefill of one prompt in ms; "patched" is the default precision):

| Model, dtype | Tokens | Unpatched | Patched | Patched, `high` | Logits, `high` vs fp32 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Granite 4.0 H Micro, fp32 | 512 | 3327 | 300 | 193 | 1.3e-3, same argmax |
| Granite 4.0 H Micro, fp32 | 2048 | fails | 1087 | 555 | 1.3e-3, same argmax |
| Granite 4.0 H Micro, bf16 | 2048 | fails | 367 | 369 | — |
| Falcon-H1 1.5B Instruct, fp32 | 512 | 1960 | 157 | 137 | 2.0e-3, same argmax |
| Falcon-H1 1.5B Instruct, fp32 | 2048 | 10256 | 556 | 379 | 7.6e-3, same argmax |
| Falcon-H1 1.5B Instruct, bf16 | 2048 | 9918 | 214 | 214 | — |

Granite 4.0 H Micro (`ibm-granite/granite-4.0-h-micro`, 3.19 B parameters) has 36 Mamba-2 and 4 attention layers; Falcon-H1 (`tiiuae/Falcon-H1-1.5B-Instruct`, 1.55 B) has a Mamba-2 mixer and attention in each of its 24 layers. The logits column is the largest difference over the largest logit; at the default precision that figure is 3e-6 to 5e-6 against the unpatched model. The next-token loss changes by at most 3e-4 nats and 32 greedy tokens are the same as the unpatched model's. The setting does nothing in bf16, where PyTorch's product already uses the tensor ops, and nothing for decoding (19 tokens/s for Granite and 30 for Falcon-H1 in fp32, against 11 and 23 unpatched). In bf16 the patched logits differ from the unpatched ones by 2–3% whatever the setting (rounding of the whole model, 99.2–99.9% same argmax), which is also how far each of them is from the fp32 model, and 32 greedy tokens part ways at a near-tie in both models (fp32 logits 27.63 against 27.59 in Granite, where the patched model keeps the fp32 token and the unpatched one does not; 1.377 against 1.374 in Falcon-H1, the other way round). The unpatched Granite model cannot run 2048 tokens on `mps` at all: its PyTorch Mamba-2 scan builds a tensor past the 32-bit indexing limit of MPS.

Where the 2048-token fp32 prefill goes, default precision → `high`: in Granite, dense layers 77% → 64%, the SSD scan 4% → 8%, the convolution 3%, attention product 0.5% → 1%; in Falcon-H1, dense layers 68% → 58%, the SSD scan (256 states per head) 6% → 7%, attention product 4% → 6%, the convolution 2.5%. The rest (15–26%) is norms, activations and tensor reshuffling in the model code. The SSD scan takes 1.4 ms per layer in both models on the [tensor-op forward](https://github.com/karpev98/metal-ssm#chunk-parallel-paths); the kernels a training step uses take 6.8 ms per layer in Granite and 17 ms in Falcon-H1, whose 256 states are outside the fused kernel's sizes.

`ops.linear` on PyTorch, fp32, M5 Max, 1909 rows unless noted (ms):

| Layer | PyTorch fp32 | `high` (tensor ops) | Speedup |
| :--- | ---: | ---: | ---: |
| 4096 → 10944 | 11.7 | 4.0 | 2.9x |
| 10944 → 4096 | 12.3 | 4.6 | 2.7x |
| 4096 → 4096 | 4.5 | 1.8 | 2.6x |
| 4096 → 2048 | 2.4 | 1.1 | 2.2x |
| 4096 → 50304 (LM head) | 56.9 | 16.6 | 3.4x |
| 4096 → 10944, 319 rows | 2.1 | 1.3 | 1.6x |
| 4096 → 10944, 8192 rows | 51.1 | 17.0 | 3.0x |

The relative error against float64 is 5e-4 to 8e-4, against 1e-6 for PyTorch's fp32 product. For comparison, the same 4096 → 10944 layer takes 2.7 ms in bf16 on PyTorch and 4.8 ms in fp32 on MLX.

sLSTM, 4 heads, forward / forward+backward (PyTorch; MLX is equal on M5 Max and 5–20% faster on M1 Pro). "PyTorch loop" is the fp32 reference:

| Batch, tokens, `D` | M5 Max | M1 Pro | PyTorch loop (M5 Max / M1 Pro) |
| :--- | ---: | ---: | ---: |
| 8, 1K, 64 | 2.3 / 8.2 ms | 8.3 / 27 ms | 100 / 523 ms, 286 / 1752 ms |
| 8, 1K, 256 | 20 / 63 ms | 57 / 254 ms | 178 ms / —, 810 ms / — |
| 1, 4K, 256 | 78 / 231 ms | 106 / 380 ms | — |

### Capping memory with `METAL_SSM_CHUNK_BLOCK_MB`

The chunk-parallel `mamba2_ssd` and `gated_deltanet` paths keep the fp32 intermediates of the whole sequence alive by default. A cap processes the chunks in blocks instead, with the same results, trading speed for memory. M5, 32K tokens (Mamba-2: 32 heads, `head_dim` 64, `d_state` 128; DeltaNet: 16 value heads, K = V = 128; varlen: 16 sequences):

| Cap | Mamba-2 dense | Mamba-2 varlen | DeltaNet dense | DeltaNet varlen |
| :--- | ---: | ---: | ---: | ---: |
| unset | 90 ms, 4.4 GB | 132 ms, 3.7 GB | 122 ms, 6.3 GB | 151 ms, 5.3 GB |
| 1024 | 106 ms, 2.7 GB | 168 ms, 2.7 GB | 168 ms, 4.9 GB | 179 ms, 4.4 GB |
| 512 | 163 ms, 2.4 GB | 188 ms, 2.5 GB | 178 ms, 3.5 GB | 211 ms, 3.7 GB |
| 256 | 235 ms, 2.0 GB | 286 ms, 2.4 GB | 195 ms, 3.6 GB | 235 ms, 3.2 GB |

For comparison, the recompute kernels take 0.7–1.6 s at 1.6–2.8 GB. Sequences of about 8K tokens or fewer rarely need a cap.

## How it works

### Hardware tiers

`metal_ssm.get_device_info()` probes `Metal.framework` and selects one of three tiers:

| Tier | Chips | Matrix path |
| :--- | :--- | :--- |
| `TIER_M1` | M1 (`apple7`, Metal 3) | `simdgroup_matrix<half/float, 8, 8>`; bf16 converted to fp32 in registers, fp32 bounce tiles |
| `TIER_M2_M4` | M2–M4 (`apple8`–`apple9`, Metal 3.1+) | Native `simdgroup_matrix<bfloat/half, 8, 8>` with fp32 accumulators |
| `TIER_M5` | M5 (`apple10`, Metal 4) | `mpp::tensor_ops::matmul2d` cooperative tensors; falls back to `TIER_M2_M4` on Metal 3.x toolchains |

All kernels stay within the 32 KB threadgroup memory limit and accumulate recurrent state in fp32.

### Chunk-parallel paths

- **Gated DeltaNet (MLX, `head_k_dim` and `head_v_dim` in {64, 128}):** both directions run chunk-parallel on Metal 4 tensor ops (`gated_deltanet_tc.metal`). The forward builds per-chunk WY inverses and state-transition matrices, then a scan writes outputs and checkpoints (lossless or `int8_sym_g64`). The backward builds per-chunk co-state matrices, runs a reverse co-state scan, then a gradient kernel. Packed batches use the same kernels: each sequence fills whole 64-token chunks with neutral zero padding and the scans restart at sequence boundaries, with no host sync; int8 checkpoints keep each sequence's initial and final states exact.
- **Mamba-2 (MLX, dense):** always chunk-parallel: native matmuls (TF32 on M5) plus elementwise state and co-state scan kernels. On M5 the backward runs on tensor ops (`mamba2_ssd_tc.metal`). On M5, packed batches (`cu_seqlens`, not `seq_idx`) with `head_dim`, `d_state` in {64, 128} and native IO dtypes take the same path, with `dt = 0` padding and scans that restart per sequence.
- **Mamba-2 (PyTorch, M5, no gradient):** three kernels on tensor ops (`mamba2_ssd_fwd_tc.metal`). The first forms `C Bᵀ` for every 64-token chunk; the second turns it into the chunk's 64×64 map from inputs to outputs and the chunk's decay factors, summing the log decay token by token; the third walks the chunks for a tile of 8 to 32 head channels with its slice of the fp32 state in threadgroup memory, and applies `D` and `silu(z)`. Nothing of size T × `d_state` × `head_dim` is formed and no checkpoints are written. It serves dense batches with `d_state` in multiples of 16 and `head_dim` in multiples of the tile width (32 up to 96 states, 16 up to 352, 8 above), and lossless checkpoint policies. fp32 inputs get full fp32 products at the default `METAL_SSM_FP32_MATMUL_PRECISION=highest` (1e-6 from the reference); bf16 and fp16 inputs and `high` use TF32. Calls that need a gradient, packed batches and M1–M4 use the fused-tile kernels (`head_dim`, `d_state` in {64, 128}) or the matmul route with an inter-chunk scan kernel.
- **Mamba-1:** the state is diagonal, so each channel is an independent affine recurrence. One simdgroup handles one channel over 128-token chunks (4 tokens per lane) and keeps its `N` fp32 state entries in registers. A simdgroup affine scan carries them across lanes, with `B` and `C` staged in threadgroup memory. The forward saves the state at every chunk boundary. The backward walks the chunks in reverse: it replays each chunk's states from its checkpoint, then runs a reverse affine scan for the adjoint. Per-group `dB` and `dC` are summed across a threadgroup's channels before atomic adds.
- **RWKV-7:** the forward is a token-recurrent kernel that keeps the fp32 state in registers (eight lanes per state column) and saves every 64th state as an fp32 checkpoint (T/64 × H × K × V × 4 bytes: 0.27 GB at 32K tokens with 32 heads of 64×64, 0.54 GB with 16 heads of 128×128). On M5 with K, V in {64, 128}, MLX and PyTorch use a chunk-parallel backward and the forward skips those checkpoints. Per 64-token chunk, a fused tensor-op kernel (`rwkv7_tc.metal`) builds the chunk's state transition in closed form. The Gated DeltaNet scans then carry state and co-state across chunks, and a second fused kernel computes the chunk's gradients. Both kernels read the caller's token layout through a chunk table, so padded and packed batches need no copies. If a chunk's summed log decay is below −80 (beyond fp32 range for the closed form, far below typical RWKV-7 decay), the recurrent backward runs instead. The recurrent backward replays 64-step segments from the checkpoints (on M5, 4 simdgroups of 4 state columns per threadgroup; elsewhere 8 of 8). PyTorch writes checkpoints only when autograd needs them; MLX cannot tell a traced call from inference, so it always does when the recurrent backward is in use. With bf16, PyTorch's chunked path needs native bfloat (M5).

Results of the chunk-parallel paths match the recurrent kernels to fp32 rounding.

## Configuration

Settings come from environment variables and can be overridden per thread with `metal_ssm.override_config(...)`:

```python
with metal_ssm.override_config(fp32_matmul_precision="high", chunk_block_mb=1024):
    ...
```

| Variable | Values | Effect |
| :--- | :--- | :--- |
| `METAL_SSM_DISABLE_OPS` | comma list: `all`, `causal_conv1d`, `rmsnorm_gated`, `mamba2_ssd`, `gated_deltanet`, `rwkv4`, `rwkv7`, `selective_scan`, `mlstm`, `slstm`, `linear` | Route the listed ops to the pure-PyTorch / pure-MLX fp32 reference implementations. |
| `METAL_SSM_FORCE_TIER` | `TIER_M1` (`M1`), `TIER_M2_M4` (`M2_M4`), `TIER_M5` (`M5`) | Use an equal or lower hardware tier; raises `UnsupportedConfigurationError` above the host GPU. |
| `METAL_SSM_FP32_MATMUL_PRECISION` | `highest` (default), `high` | MLX, fp32 inputs on GPUs with TF32 (M5): `highest` keeps full fp32 accuracy (3×TF32 matmuls, full-fp32 tensor ops); `high` uses one TF32 pass (~1e-3 relative error, faster). bf16 / fp16 inputs always use TF32. The reference fallback honors it too. PyTorch on M5: `high` also runs the `mlstm` and `mamba2_ssd` tensor-op forwards in TF32 and moves fp32 `ops.linear` (the dense layers of a patched `transformers` model) from PyTorch's matmul to a TF32 tensor-op kernel, about 3x faster. |
| `METAL_SSM_CHUNK_BLOCK_MB` | unset / `0` (default), MiB | MLX: cap the fp32 intermediates of the chunk-parallel `mamba2_ssd` and `gated_deltanet` paths (see [the table above](https://github.com/karpev98/metal-ssm#capping-memory-with-metal_ssm_chunk_block_mb)). |
| `METAL_SSM_DISABLE_FUSED_TILES` | `1` / `0` | Use the native-`matmul` intra-chunk baseline instead of fused threadgroup-tile kernels. For MLX `mamba2_ssd` on M5 this only affects `seq_idx` batches and packed batches outside the chunk-parallel limits; for PyTorch on M5, only calls outside the tensor-op forward (gradients, packed batches). |
| `METAL_SSM_DISABLE_STATE_QUANT` | `1` / `0` | Lossless fp16 / bf16 checkpoints instead of quantized ones. |
| `METAL_SSM_FREEZE_CACHE` | `1` / `0` | Raise `ShaderCacheFrozenError` when a shader that was not compiled by `warmup()` is requested. |
| `METAL_SSM_CHECK_FAULTS` | `1` / `0` | Check `cu_seqlens` bounds and order and output finiteness in eager mode; raises `NumericalFaultError`. |
| `METAL_SSM_PROFILE_DISPATCH` | `1` / `0` | Count dispatches by op, tier and execution path; read with `metal_ssm.get_dispatch_telemetry()`. |

The RWKV-7 chunked backward can be switched off with the module flags `metal_ssm.mlx_backend.dispatch._MLX_RWKV7_CHUNKED` and `metal_ssm.torch_backend.dispatch._TORCH_RWKV7_CHUNKED`.

## Benchmarks and development

- `benchmarks/bench_state_space.py`: compares `mamba2_ssd`, `gated_deltanet` and `rwkv7` (MLX or PyTorch, dense or packed; `--rwkv7-both` times both RWKV-7 backwards).
- `benchmarks/profile_rwkv7.py`: splits an RWKV-7 training step into stages.
- `benchmarks/check_xlstm_7b.py`: compares the patched xLSTM-7B checkpoint with unpatched `transformers` (logits, generation, cache, gradients, prefill speed; 27.5 GB download); `--matmul-precision high` checks the TF32 dense path.
- `benchmarks/check_hf_dense.py`: times the prefill and greedy decoding of any supported `transformers` checkpoint unpatched, patched and patched with `fp32_matmul_precision="high"`, and compares the logits (`--model`, `--dtype`, `--tokens`; `--profile` splits the time into dense layers, attention product and the Metal ops).
- `benchmarks/run_benchmarks.py`: performance, unified-memory and release-gate benchmarks.

```bash
pytest                 # tests (Metal tests skip without MLX / PyTorch MPS)
ruff check src tests benchmarks && ruff format --check src tests benchmarks
mypy src
```

CI runs lint, type checks, the build and the tests that need no GPU (`METAL_SSM_TEST_NO_GPU=1`): GitHub's macOS runners have no usable Metal GPU, so the kernel tests run on Apple Silicon machines only.

## License

Apache License 2.0; see [LICENSE](https://github.com/karpev98/metal-ssm/blob/main/LICENSE).
