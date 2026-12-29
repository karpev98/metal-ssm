# metal-ssm

Metal kernels for state-space and linear-recurrent sequence layers — Mamba-1, Mamba-2, Gated DeltaNet, Kimi Delta Attention, RWKV-4 to RWKV-7, xLSTM (mLSTM and sLSTM) and their companion ops — on Apple Silicon (M1–M5), for **MLX** and **PyTorch** (`device="mps"`), with **Keras 3** layers and an experimental **JAX** interface.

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
- [Configuration](https://github.com/karpev98/metal-ssm#configuration)
- [Benchmarks and development](https://github.com/karpev98/metal-ssm#benchmarks-and-development)
- [License](https://github.com/karpev98/metal-ssm#license)

More detail lives in `docs/`: [Hugging Face models](https://github.com/karpev98/metal-ssm/blob/main/docs/huggingface.md), the [operator reference](https://github.com/karpev98/metal-ssm/blob/main/docs/operators.md), all [measurements](https://github.com/karpev98/metal-ssm/blob/main/docs/performance.md), [how the kernels work](https://github.com/karpev98/metal-ssm/blob/main/docs/how-it-works.md), and the [Keras](https://github.com/karpev98/metal-ssm/blob/main/docs/keras.md) and [JAX](https://github.com/karpev98/metal-ssm/blob/main/docs/jax.md) interfaces.

## Installation

Requires macOS on Apple Silicon and Python 3.11 or newer. MLX and PyTorch are optional extras; neither pulls in the other. The Keras and JAX extras install MLX. The minimum versions are MLX 0.32.4 (0.32.5 with Keras) and PyTorch 2.11.

```bash
pip install "metal-ssm[mlx]"     # MLX
pip install "metal-ssm[torch]"   # PyTorch MPS
pip install "metal-ssm[keras]"   # Keras 3 on its MLX backend
pip install "metal-ssm[jax]"     # JAX, experimental (runs through MLX)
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

### Keras

`metal_ssm.keras` has trainable `Mamba`, `Mamba2`, `GatedDeltaNet`, `KimiDeltaAttention`, `RWKV7`, `MLSTM`, `SLSTM`, `CausalConv1D` and `GatedRMSNorm` layers for the Keras 3 MLX backend. They work with `fit`, mixed precision and model saving, have a one-token `step` for decoding, and `load_hf_weights` copies weights from PyTorch checkpoints ([docs/keras.md](https://github.com/karpev98/metal-ssm/blob/main/docs/keras.md)).

```python
import os

os.environ["KERAS_BACKEND"] = "mlx"  # before the first Keras import
import keras
from metal_ssm.keras import Mamba2

inputs = keras.Input((None,), dtype="int32")
h = keras.layers.Embedding(1000, 256)(inputs)
h = h + Mamba2()(keras.layers.LayerNormalization()(h))
model = keras.Model(inputs, keras.layers.Dense(1000)(h))
```

### JAX (experimental)

`metal_ssm.jax.ops` takes JAX arrays and works under `jit`, `grad`, `vmap` and `lax.scan`. Each call is a host callback into MLX that copies its inputs and outputs, and the rest of the JAX program stays on the CPU ([docs/jax.md](https://github.com/karpev98/metal-ssm/blob/main/docs/jax.md)).

## Hugging Face models

`patch_hf_models()` routes the RWKV, Mamba, Mamba-2, Gated DeltaNet, Kimi Delta Attention and xLSTM layers of Hugging Face `transformers` models to the Metal kernels when the model runs on `mps`. You don't change any model code. Only the architectures in the table below are affected: attention models are left alone, and in hybrid models the attention layers stay on PyTorch.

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
| `Mamba` | Mamba | conv, selective scan, fused decode step |
| `FalconMamba` | Falcon-Mamba | conv, selective scan, fused decode step |
| `Jamba` | Jamba | conv, selective scan, fused decode step |
| `Mamba2` | Mamba-2, Codestral Mamba | conv, SSD scan, fused decode step |
| `FalconH1` | Falcon-H1 | conv, SSD scan, fused decode step |
| `Bamba` | Bamba | conv, SSD scan, fused decode step |
| `Zamba2` | Zamba2 | conv, SSD scan, fused decode step |
| `GraniteMoeHybrid` | Granite 4.0 hybrid (H) | conv, SSD scan, fused decode step |
| `NemotronH` | Nemotron-H (`transformers` 5) | conv, SSD scan, fused decode step |
| `Zamba` | Zamba (`transformers` 5) | conv, selective scan, fused decode step |
| `Qwen3Next` | Qwen3-Next | conv, Gated DeltaNet, fused decode step |
| `Qwen3_5`, `Qwen3_5Moe` | Qwen3.5 (`transformers` 5) | conv, Gated DeltaNet, fused decode step |
| `Qwen4`, `Qwen4Moe`, `Qwen4Exp` | Qwen4 (`transformers` 5) | conv, Gated DeltaNet, fused decode step |
| `LaraMini` | Lara 4 Mini (`transformers` 5) | conv, Gated DeltaNet, fused decode step |
| `OlmoHybrid` | OLMo Hybrid (`transformers` 5) | conv, Gated DeltaNet, decode step |
| `KimiLinear` | Kimi Linear (`transformers` 5) | conv, Kimi Delta Attention, fused decode step |
| `Glm5Next` | GLM-5-Next (`transformers` 5) | conv, Kimi Delta Attention, fused decode step |
| `BailingHybrid` | Bailing Hybrid (`transformers` 5) | conv, Kimi Delta Attention, fused decode step |
| `xLSTM` | xLSTM-7B (`NX-AI/xLSTM-7b`) | mLSTM recurrence, decode step |

- Prefill, cached decoding and training (backward) all go through the kernels. The tests compare each architecture with the unpatched PyTorch path on small random-weight configs (`transformers` 4.57, 5.26 and 5.27). `transformers` 4.48 to 4.57 and 5.26 or newer are supported; on 5.0 to 5.25 these models stay on PyTorch, with a warning. The Hub remote-code RWKV-5 and RWKV-6 models are not tested on `transformers` 5.
- With `metal_ssm.override_config(fp32_matmul_precision="high")` on M5, the fp32 `nn.Linear` layers of these models also run on a Metal 4 tensor-op kernel when no gradient is needed, at TF32 accuracy (logits within 1e-3 to 8e-3 of the fp32 ones in the checkpoints measured). A long fp32 prefill gets 1.2 to 2.5 times faster. This covers the architectures `transformers` itself provides, not the Hub remote-code RWKV models.
- The Hub remote-code RWKV-5, RWKV-6 and RWKV-7 checkpoints need `trust_remote_code=True` and should be loaded while the patch is active: the patch works around what stops their modeling files from loading on current `transformers` and on a Mac, and supplies a PyTorch port of the `fla` RWKV-7 model.
- `install_import_shims()` alone registers drop-in `causal_conv1d`, `mamba_ssm` and `fla` modules for other code that imports those packages.

Per-family notes, the remote-code details and the checks on the xLSTM-7B, Granite 4.0 H and Falcon-H1 checkpoints are in [docs/huggingface.md](https://github.com/karpev98/metal-ssm/blob/main/docs/huggingface.md).

## Operators

| Operator | Layer | Backward | Decode step | `cu_seqlens` |
| :--- | :--- | :---: | :---: | :---: |
| `causal_conv1d`, `causal_conv1d_update` | Depthwise causal conv (`K <= 4`), optional SiLU | yes | `causal_conv1d_update` | yes |
| `rmsnorm_gated` | Group RMSNorm with optional SiLU gate | yes | — | — |
| `mamba2_ssd`, `mamba2_step` | Mamba-2 SSD | yes | `mamba2_step` | yes |
| `mamba2_block_step` | Mamba-2 block decode: conv update, SSD step, gate and RMSNorm in one call | — | yes | — |
| `gated_deltanet`, `gated_deltanet_step` | Gated DeltaNet | yes | `gated_deltanet_step` | yes |
| `gated_deltanet_block_step` | Gated DeltaNet block decode: conv update, decay and beta activations, delta-rule step, gate and per-head RMSNorm in one call | — | yes | — |
| `kimi_delta_attention` | Kimi Delta Attention: Gated DeltaNet with a decay per key channel | yes | — | — |
| `kimi_delta_attention_block_step` | Kimi Delta Attention block decode: conv update, decay and beta activations, delta-rule step, per-head RMSNorm and gate in one call | — | yes | — |
| `rwkv4` | RWKV-4 WKV (`transformers` `Rwkv` state format) | yes | single-token calls | — |
| `rwkv7` | RWKV-7 generalized delta rule | yes | — | yes |
| `rwkv7_block_step` | RWKV-7 time-mixing decode: decay, learning-rate and value-mix activations, key normalization, state update, per-head GroupNorm, output correction and gate in one call | — | yes | — |
| `selective_scan`, `selective_scan_step` | Mamba-1 selective scan (S6), `d_state <= 16` | yes | `selective_scan_step` | — |
| `mamba1_block_step` | Mamba-1 block decode: conv update, `x_proj`, `dt_proj`, selective-scan step and gate in one call | — | yes | — |
| `rwkv6`, `rwkv5` | RWKV-6 / RWKV-5 linear attention with bonus (runs on the `rwkv7` kernels) | yes | — | yes |
| `mlstm` | xLSTM mLSTM (matrix memory with exponential gating) | yes | single-token calls | — |
| `slstm` | xLSTM sLSTM (scalar memory with recurrent memory mixing), `D <= 1024` | yes | single-token calls | — |
| `linear` | Dense layer; fp32 on Metal 4 tensor ops on M5 (PyTorch, opt-in) | framework's | — | — |
| `mamba2_quant_step`, `gated_deltanet_quant_step` | Decode step fused with a group-64 `uint4` GEMV (opt-in) | — | yes | — |

Shapes, recurrences, state layouts and limits of each operator are in the [operator reference](https://github.com/karpev98/metal-ssm/blob/main/docs/operators.md); the kernel designs and hardware tiers are in [How it works](https://github.com/karpev98/metal-ssm/blob/main/docs/how-it-works.md).

## Performance

A few measurements; the full tables, conditions and accuracy figures are in [docs/performance.md](https://github.com/karpev98/metal-ssm/blob/main/docs/performance.md).

Training step at 32K tokens on M5 (MLX, bf16, one sequence, 32 heads with 64×64 state):

| Op | Forward | Fwd + bwd | Peak memory |
| :--- | ---: | ---: | ---: |
| `rwkv7` | 21 ms | 97 ms | 4.5 GB |
| `gated_deltanet` | 30 ms | 106 ms | 7.7 GB |
| `mamba2_ssd` | 25 ms | 44 ms | 3.3 GB |

Prefill of patched `transformers` checkpoints on M5 Max (PyTorch `mps`, one prompt):

| Model | Tokens | Unpatched | Patched, fp32 | Patched, fp32 `high` | Patched, bf16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Falcon-H1 1.5B Instruct | 2048 | 10.3 s | 0.56 s | 0.38 s | 0.21 s |
| Granite 4.0 H Micro | 2048 | fails (MPS tensor limit) | 1.09 s | 0.56 s | 0.37 s |
| xLSTM-7B | 1909 | fails from 64 tokens | 2.1 s | 0.84 s | 0.57 s |

"Unpatched" is the fp32 model on PyTorch alone; `high` is `fp32_matmul_precision="high"`. Against the per-token PyTorch loops that `transformers` runs without CUDA kernels, the Mamba-1 selective scan takes 0.8 ms instead of 92 ms (2K tokens, `d_inner` 1536) and the RWKV-4 WKV 0.7 ms instead of 100 ms (8 × 1K tokens, 2048 channels) on M5 Max.

## Configuration

Settings come from environment variables and can be overridden per thread with `metal_ssm.override_config(...)`:

```python
with metal_ssm.override_config(fp32_matmul_precision="high", chunk_block_mb=1024):
    ...
```

| Variable | Values | Effect |
| :--- | :--- | :--- |
| `METAL_SSM_DISABLE_OPS` | comma list: `all`, `causal_conv1d`, `rmsnorm_gated`, `mamba2_ssd`, `gated_deltanet`, `kimi_delta_attention`, `rwkv4`, `rwkv7`, `selective_scan`, `mlstm`, `slstm`, `linear` | Route the listed ops to the pure-PyTorch / pure-MLX fp32 reference implementations. |
| `METAL_SSM_FORCE_TIER` | `TIER_M1` (`M1`), `TIER_M2_M4` (`M2_M4`), `TIER_M5` (`M5`) | Use an equal or lower hardware tier; raises `UnsupportedConfigurationError` above the host GPU. |
| `METAL_SSM_FP32_MATMUL_PRECISION` | `highest` (default), `high` | MLX, fp32 inputs on GPUs with TF32 (M5): `highest` keeps full fp32 accuracy (3×TF32 matmuls, full-fp32 tensor ops); `high` uses one TF32 pass (~1e-3 relative error, faster). bf16 / fp16 inputs always use TF32. The reference fallback honors it too. PyTorch on M5: `high` also runs the `mlstm` and `mamba2_ssd` tensor-op forwards in TF32 and moves fp32 `ops.linear` (the dense layers of a patched `transformers` model) from PyTorch's matmul to a TF32 tensor-op kernel, about 3x faster. |
| `METAL_SSM_CHUNK_BLOCK_MB` | unset / `0` (default), MiB | MLX: cap the fp32 intermediates of the chunk-parallel `mamba2_ssd` and `gated_deltanet` paths (see [the measurements](https://github.com/karpev98/metal-ssm/blob/main/docs/performance.md#capping-memory-with-metal_ssm_chunk_block_mb)). |
| `METAL_SSM_DISABLE_FUSED_TILES` | `1` / `0` | Use the native-`matmul` intra-chunk baseline instead of fused threadgroup-tile kernels. For MLX `mamba2_ssd` on M5 this only affects `seq_idx` batches and packed batches outside the chunk-parallel limits; for PyTorch on M5, only calls outside the tensor-op forward (gradients, packed batches). |
| `METAL_SSM_DISABLE_STATE_QUANT` | `1` / `0` | Lossless fp16 / bf16 checkpoints instead of quantized ones. |
| `METAL_SSM_FREEZE_CACHE` | `1` / `0` | Raise `ShaderCacheFrozenError` when a shader that was not compiled by `warmup()` is requested. |
| `METAL_SSM_CHECK_FAULTS` | `1` / `0` | Check `cu_seqlens` bounds and order and output finiteness in eager mode; raises `NumericalFaultError`. |
| `METAL_SSM_PROFILE_DISPATCH` | `1` / `0` | Count dispatches by op, tier and execution path; read with `metal_ssm.get_dispatch_telemetry()`. |

The RWKV-7 chunked backward can be switched off with the module flags `metal_ssm.mlx_backend.dispatch._MLX_RWKV7_CHUNKED` and `metal_ssm.torch_backend.dispatch._TORCH_RWKV7_CHUNKED`.

## Benchmarks and development

- `benchmarks/bench_state_space.py`: compares `mamba2_ssd`, `gated_deltanet` and `rwkv7` (MLX or PyTorch, dense or packed; `--rwkv7-both` times both RWKV-7 backwards).
- `benchmarks/profile_rwkv7.py`: splits an RWKV-7 training step into stages.
- `benchmarks/bench_block_decode.py`: per-token Mamba-1, Mamba-2, Gated DeltaNet or RWKV-7 block decode, separate ops vs the fused block step.
- `benchmarks/bench_rwkv7_decode.py`: per-token decode of the whole RWKV-7 model (`metal_ssm.models.rwkv7`), separate ops vs the fused block step.
- `benchmarks/bench_hf_decode.py`: per-token `generate` of a patched `transformers` Mamba, Falcon-Mamba, Mamba-2, Nemotron-H or Qwen3-Next model, separate ops vs the fused block step.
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
