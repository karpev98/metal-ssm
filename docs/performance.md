# Performance

Part of the [metal-ssm](https://github.com/karpev98/metal-ssm) documentation: [Hugging Face models](huggingface.md) · [Operators](operators.md) · [Performance](performance.md) · [How it works](how-it-works.md) · [Keras](keras.md) · [JAX](jax.md)

Unless noted: Apple M5, bf16 inputs, one sequence, forward+backward timed as a training step (`value_and_grad` on MLX). "Peak" is peak GPU memory during the step.

## Training step at 32K tokens, same per-head state size

| Op (MLX) | State | Forward | Fwd + bwd | Peak |
| :--- | :--- | ---: | ---: | ---: |
| `rwkv7` | 32 heads, 64×64 | 21 ms | 97 ms | 4.5 GB |
| `gated_deltanet` | 32 heads, 64×64 | 30 ms | 106 ms | 7.7 GB |
| `mamba2_ssd` | 32 heads, 64×64 | 25 ms | 44 ms | 3.3 GB |
| `rwkv7` | 16 heads, 128×128 | 33 ms | 137 ms | 6.2 GB |
| `gated_deltanet` | 16 heads, 128×128 | 28 ms | 96 ms | 8.5 GB |
| `mamba2_ssd` | 16 heads, 128×128 | 24 ms | 48 ms | 3.8 GB |

`gated_deltanet` uses in-kernel q/k L2 normalization; `mamba2_ssd` uses `ngroups = 1` and P = N. With packed batches (16 sequences in 32K tokens), forward+backward takes 102 / 124 / 53 ms (rwkv7 / gated_deltanet / mamba2_ssd) with 64×64 state and 140 / 119 / 59 ms with 128×128.

## Gated DeltaNet: dense sequences on PyTorch

`ops.gated_deltanet` as matmuls and a triangular solve (the default for dense sequences) against the recompute kernels (`checkpoint_policy=CheckpointPolicy()`). bf16, batch 1, in-kernel q/k normalization; forward / forward+backward, and the memory held between the two:

| Heads (q/k, v), size, tokens | M5 Max, matmuls | M5 Max, kernels | M1 Pro, matmuls | M1 Pro, kernels | Memory, matmuls / kernels |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 16, 32, 128, 256 | 1.5 / 5.1 ms | 4.4 / 14.7 ms | 6.1 / 24 ms | 25 / 179 ms | 69 / 12 MB |
| 16, 32, 128, 2048 | 9.3 / 37 ms | 29 / 117 ms | 45 / 185 ms | 201 / 1473 ms | 554 / 100 MB |
| 16, 32, 128, 8192 | 38 / 147 ms | 92 / 450 ms | 175 / 742 ms | 815 / 5830 ms | 2219 / 403 MB |
| 8, 8, 64, 2048 | 4.1 / 13 ms | 13 / 25 ms | 14 / 38 ms | 35 / 99 ms | 90 / 16 MB |

The forward+backward and memory columns above, and the training steps below, were measured while the intermediates were kept for the backward. The backward now recomputes them, which makes a training step slower and keeps far less memory. On M1 Pro, forward+backward and the memory held between the two, on top of the inputs:

| Heads (q/k, v), size, tokens | Kept intermediates | Recomputed (current) | Kernels |
| :--- | ---: | ---: | ---: |
| 16, 32, 128, 256 | 27 ms, 69 MB | 34 ms, 2 MB | 187 ms, 13 MB |
| 16, 32, 128, 2048 | 196 ms, 555 MB | 256 ms, 17 MB | 1521 ms, 101 MB |
| 16, 32, 128, 8192 | 781 ms, 2220 MB | 1086 ms, 67 MB | 5820 ms, 404 MB |
| 8, 8, 64, 2048 | 64 ms, 91 MB | 84 ms, 2 MB | 100 ms, 17 MB |

A stack of 8 layers (`d_model` 2048, 16 heads of 128, 2048 tokens, bf16) takes 1.44 / 1.80 / 6.73 s per training step and adds 3.7 / 1.2 / 1.1 GB at its peak, in the same order.

In a whole model (`Qwen3Next`, `d_model` 2048, 3 Gated DeltaNet layers and 1 attention layer, dense MLPs, random weights) on M5 Max, unpatched / patched:

| dtype, tokens | Prefill, 4.57.6 | Training step, 4.57.6 | Prefill, 5.27.1 | Training step, 5.27.1 |
| :--- | ---: | ---: | ---: | ---: |
| fp32, 256 | 23.2 / 17.1 ms | 76 / 52 ms | 17.5 / 17.0 ms | 60 / 52 ms |
| fp32, 2048 | 132 / 113 ms | 624 / 399 ms | 116 / 106 ms | 545 / 389 ms |
| bf16, 256 | 16.7 / 10.0 ms | 68 / 30 ms | 10.1 / 10.0 ms | 43 / 30 ms |
| bf16, 2048 | 83 / 64 ms | 454 / 221 ms | 60 / 58 ms | 361 / 210 ms |

`transformers` 5 has a triangular solve of its own, so its prefill is about as fast unpatched; the gain there is in training.

## Kimi Delta Attention on PyTorch

`ops.kimi_delta_attention` against the PyTorch code `transformers` 5.27.1 runs for Kimi Linear. 32 heads, K = V = 128, bf16, batch 1, in-kernel q/k normalization; unpatched / ours. "Held" is the memory kept between forward and backward.

| Tokens | M5 Max, forward | M5 Max, fwd + bwd | M1 Pro, forward | M1 Pro, fwd + bwd | Held |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 5.5 / 0.3 ms | 17.8 / 1.7 ms | 23.5 / 0.4 ms | 66 / 6.2 ms | 0.23 / 0.02 GB |
| 256 | 16.4 / 0.4 ms | 59 / 5.0 ms | 137 / 1.6 ms | 376 / 30 ms | 0.93 / 0.08 GB |
| 2048 | 163 / 2.0 ms | 1087 / 39 ms | 1197 / 10.4 ms | out of memory (16 GB) / 184 ms | 7.43 / 0.67 GB |
| 4096 | 348 / 3.7 ms | — | — / 21 ms | — | — |

"Forward" is without a gradient (`torch.no_grad()`), where a kernel scans the tokens. The forward of a training step runs in chunks and takes 11 / 60 ms (M5 Max / M1 Pro) for 2048 tokens.

Whole models with random weights: 3 Kimi Delta Attention layers and 1 attention layer, dense MLPs, vocabulary of 32768, bf16, batch 1. `KimiLinear` has `d_model` 2304, `BailingHybrid` 2560 (both 32 heads of 128), `Glm5Next` 4096 (64 heads of 128). Unpatched / patched:

| Model | Prefill 512, M5 Max | Prefill 2048, M5 Max | Training step 512, M5 Max | Prefill 512, M1 Pro | Prefill 2048, M1 Pro |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `KimiLinear` | 114 / 13 ms | 536 / 56 ms | 444 / 59 ms | 1014 / 161 ms | — / 658 ms |
| `Glm5Next` | 257 / 47 ms | 1193 / 184 ms | — | 2360 / 593 ms | — / 2565 ms |
| `BailingHybrid` | 112 / 15 ms | 544 / 64 ms | 444 / 65 ms | 997 / 214 ms | — / 849 ms |

A dash is a case that was not run. The released checkpoints have mixture-of-experts MLPs, which take a larger share of the time and were not measured in PyTorch. For cached decoding see [the fused steps](#block-decode-fused-steps).

## Kimi Delta Attention on MLX

`ops.kimi_delta_attention` against the reference recurrence in MLX ops (`disabled_ops=("kimi_delta_attention",)`). 32 heads, K = V = 128, bf16, batch 1, in-kernel q/k normalization; reference / kernels. "Peak" is the peak memory of a training step on M5 Max, above the inputs.

| Tokens | M5 Max, forward | M5 Max, fwd + bwd | M1 Pro, forward | M1 Pro, fwd + bwd | Peak |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1.0 / 0.3 ms | 2.6 / 2.9 ms | 3.3 / 0.4 ms | 9.5 / 4.3 ms | 0.25 / 0.07 GB |
| 256 | 11.9 / 0.5 ms | 56 / 3.2 ms | 47 / 1.4 ms | 241 / 14.7 ms | 2.48 / 0.36 GB |
| 2048 | — / 2.0 ms | — / 21 ms | — / 10.2 ms | — / 115 ms | — / 1.64 GB |
| 8192 | — / 7.5 ms | — / 84 ms | — / 36 ms | — / 421 ms | — / 4.91 GB |
| 32768 | — / 30 ms | — / 367 ms | — | — | — / 18.5 GB |

A dash is a case that was not run. The gradient pads to whole chunks of 64 tokens, so very short sequences gain nothing in training on M5. fp32 inputs take 1.7 / 40 ms (forward / forward and backward) for 2048 tokens on M5 Max, where the gradient needs three TF32 products for each fp32 one, and about the time of bf16 on M1 Pro.

The forward is a scan over the tokens in one kernel; the gradient runs the forward again in chunks. MLX does not tell an op whether a gradient will follow, so a training step pays for both: measured in alternation with a chunked forward, 5 to 7% on M5 Max from 256 tokens on, for a forward 2.5 to 3.7 times faster. Long sequences with few or wide heads (`B * H * K * V` below 65536, or `K` above 192) stay on the chunks in both directions, which are up to 4.7 times faster there on M5 Max.

`mlx-lm` 0.32.2 has a forward kernel for this recurrence too. Against it, including the decay and beta activations, with 32 heads of 128 in bf16; `mlx-lm` / ours:

| Tokens | M5 Max | M1 Pro |
| ---: | ---: | ---: |
| 1 | 0.23 / 0.27 ms | 0.30 / 0.37 ms |
| 16 | 0.23 / 0.25 ms | 0.47 / 0.49 ms |
| 256 | 0.47 / 0.50 ms | 2.3 / 1.6 ms |
| 2048 | 3.0 / 2.3 ms | 40 / 11 ms |
| 8192 | 13.3 / 8.9 ms | 241 / 44 ms |

That kernel has no gradient. Training through its loop of MLX ops takes 54 / 3.4 ms on M5 Max and 214 / 17 ms on M1 Pro for forward and backward over 256 tokens.

In the released Kimi Linear 48B checkpoint, quantized to 4 bits (`mlx-community/Kimi-Linear-48B-A3B-Instruct-4bit`), the recurrence is a small part of the time and the kernels make no difference to speed. M5 Max, `mlx-lm` 0.32.2 as is / with its Kimi Delta Attention layers on our ops, prefill in steps of 2048 tokens:

| | `mlx-lm` | Our ops |
| :--- | ---: | ---: |
| Prefill 512 | 134 ms | 133 ms |
| Prefill 2048 | 378 ms | 376 ms |
| Prefill 8192 | 1654 ms | 1642 ms |
| Prefill 16384 | 3778 ms | 3754 ms |
| Decode after 512, per token | 6.50 ms | 6.60 ms |
| Decode after 8192, per token | 6.79 ms | 6.95 ms |

Decoding, ms per token, for 4 layers with the projections of Kimi Linear (width 2304), a two-matrix MLP each and random weights:

| dtype | Chip | Plain MLX | `mx.compile` | Fused step | Fused step in `mx.compile` | Without the block body |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| fp32 | M5 Max | 3.17 | 2.95 | 2.78 | 2.71 | 2.55 |
| bf16 | M5 Max | 2.39 | 2.08 | 1.93 | 1.92 | 1.77 |
| fp32 | M1 Pro | 9.23 | 8.09 | 8.58 | 8.22 | 7.63 |
| bf16 | M1 Pro | 6.33 | 5.52 | 5.59 | 5.17 | 4.69 |

The projections take most of the token, so the whole loop gains 8 to 24% over plain MLX. `mx.compile` alone gets close to the fused step, and on M1 Pro it is slightly faster, except in bf16 when the fused step is compiled too.

## Gated DeltaNet: tensor-op path vs recompute kernels (MLX)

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

## Mamba-2 (MLX)

The chunk-parallel backward on M5 tensor ops is about 1.5× faster than the recompute kernel at 8K–32K tokens, with a 4.4 GB peak at 32K (32 heads, `head_dim` 64, `d_state` 128). Packed batches on the same path:

| Case | Varlen kernels | Chunk-parallel path |
| :--- | ---: | ---: |
| 8 sequences in 8K | ≈580 ms, 0.4 GB | 36 ms, 1.5 GB |
| 16 sequences in 32K | ≈740 ms, 1.6 GB | ≈130 ms, 3.7 GB |

## Block decode: fused steps

Per-token decode of a stack of blocks (batch 1, one synchronization per token), with the block body as separate ops or as one fused block step. Both figures include the projection matmuls and the input RMSNorm, which are not fused. Best of 540 tokens, in ms: separate ops / fused step (speedup).

Mamba-1 (`d_model` 1024, `d_inner` 2048, `d_state` 16, dt rank 64, conv width 4, 4 layers), `mamba1_block_step`. Here `x_proj` and `dt_proj` are part of the block and of the fused step:

| Framework, dtype | M5 Max | M1 Pro |
| :--- | ---: | ---: |
| MLX, fp32 | 0.69 / 0.60 (1.2×) | 1.59 / 1.42 (1.1×) |
| MLX, bf16 | 0.60 / 0.49 (1.2×) | 1.38 / 1.16 (1.2×) |
| PyTorch, fp32 | 0.72 / 0.55 (1.3×) | 1.69 / 1.45 (1.2×) |
| PyTorch, bf16 | 0.66 / 0.46 (1.4×) | 1.48 / 1.17 (1.3×) |

On MLX most of that is also there without a kernel: the same block written in plain MLX ops under `mx.compile` takes 0.54 ms in fp32 and 0.42 ms in bf16 on M5 Max, about as long as the fused step (0.55 and 0.45 ms in that comparison; 0.50 and 0.38 ms with the model around the step compiled too). At `d_model` 2560 all of them are within 10% of each other, because `in_proj` and `out_proj` take most of the token. The step pays off mainly on PyTorch.

Mamba-2 (`d_model` 1024, 32 heads of 64, `d_state` 64, conv width 4), `mamba2_block_step`:

| Framework, dtype, layers | M5 Max | M1 Pro |
| :--- | ---: | ---: |
| MLX, fp32, 4 | 0.78 / 0.57 (1.4×) | 1.72 / 1.32 (1.3×) |
| MLX, bf16, 4 | 0.71 / 0.46 (1.5×) | 1.40 / 1.05 (1.3×) |
| MLX, fp32, 12 | 1.92 / 1.33 (1.4×) | 4.43 / 3.41 (1.3×) |
| PyTorch, fp32, 4 | 0.82 / 0.55 (1.5×) | 1.87 / 1.37 (1.4×) |
| PyTorch, bf16, 4 | 0.79 / 0.50 (1.6×) | 1.65 / 1.23 (1.3×) |
| PyTorch, fp32, 12 | 2.20 / 1.42 (1.5×) | 5.16 / 3.74 (1.4×) |

Gated DeltaNet (Qwen3-Next-like: `d_model` 2048, 32 value heads and 16 key heads of 128, conv width 4, 4 layers), `gated_deltanet_block_step`:

| Framework, dtype | M5 Max | M1 Pro |
| :--- | ---: | ---: |
| MLX, fp32 | 1.55 / 1.36 (1.1×) | 4.49 / 4.25 (1.06×) |
| MLX, bf16 | 1.11 / 0.89 (1.3×) | 2.88 / 2.61 (1.1×) |
| PyTorch, fp32 | 1.64 / 1.44 (1.1×) | 4.90 / 4.61 (1.06×) |
| PyTorch, bf16 | 1.26 / 1.04 (1.2×) | 3.37 / 3.07 (1.1×) |

RWKV-7 time mixing (heads of 64, default LoRA ranks, 4 layers; no channel mixing), `rwkv7_block_step`:

| Framework, dtype, `d_model` | M5 Max | M1 Pro |
| :--- | ---: | ---: |
| MLX, fp32, 768 | 0.76 / 0.44 (1.7×) | 1.55 / 1.02 (1.5×) |
| MLX, bf16, 768 | 0.78 / 0.45 (1.7×) | 1.46 / 0.95 (1.5×) |
| MLX, fp32, 2048 | 1.19 / 0.92 (1.3×) | 3.19 / 2.66 (1.2×) |
| MLX, bf16, 2048 | 0.94 / 0.68 (1.4×) | 2.45 / 1.88 (1.3×) |
| PyTorch, fp32, 768 | 0.98 / 0.64 (1.5×) | 2.09 / 1.36 (1.5×) |
| PyTorch, bf16, 768 | 0.96 / 0.60 (1.6×) | 2.01 / 1.28 (1.6×) |
| PyTorch, fp32, 2048 | 1.52 / 1.11 (1.4×) | 3.76 / 3.01 (1.2×) |
| PyTorch, bf16, 2048 | 1.22 / 0.87 (1.4×) | 2.83 / 2.11 (1.3×) |

The RWKV-7 block gains the most because its separate form is single-token `rwkv7` and a GroupNorm surrounded by framework activations, the key normalization and the output correction. `metal_ssm.models.rwkv7` runs single-token calls through the fused step. Whole-model PyTorch decode of `RWKV7ForCausalLM` (4 layers, heads of 64, vocabulary of 65536; embedding, LayerNorms, channel mixing and LM head included), ms per token with `rwkv7_block_step` disabled / enabled:

| `d_model`, dtype | M5 Max | M1 Pro |
| :--- | ---: | ---: |
| 768, fp32 | 1.74 / 1.36 (1.3×) | 4.19 / 3.44 (1.2×) |
| 768, bf16 | 1.52 / 1.13 (1.3×) | 3.26 / 2.48 (1.3×) |
| 2048, fp32 | 3.55 / 3.14 (1.1×) | 10.38 / 9.59 (1.08×) |
| 2048, bf16 | 2.40 / 2.02 (1.2×) | 6.47 / 5.68 (1.1×) |

On the same input tokens the fp32 logits of the two forms agree to 5e-7. In bf16 they differ by about 1% of the largest logit, because the fused kernel computes the activations and the GroupNorm in fp32 and the separate ops round each intermediate result to bf16. Reproduce with `benchmarks/bench_rwkv7_decode.py`.

`patch_hf_models()` runs the cached one-token call of the Mamba-2 family and of Qwen3-Next on the fused steps. `generate` on random-weight `transformers` models (batch 1, 4 layers, vocabulary of 32768; embedding, projections, MLPs, LM head and the generation loop included), median ms per token with the block step disabled / enabled:

| Model, dtype | M5 Max | M1 Pro |
| :--- | ---: | ---: |
| `Mamba2` (`d_model` 1024, `d_state` 128), fp32 | 2.67 / 1.91 (1.4×) | 6.06 / 4.38 (1.4×) |
| `Mamba2`, bf16 | 2.53 / 1.75 (1.4×) | 5.53 / 3.90 (1.4×) |
| `Qwen3Next` (`d_model` 2048, 3 Gated DeltaNet layers and 1 attention layer, dense MLPs), fp32 | 4.44 / 4.12 (1.08×) | 11.66 / 11.19 (1.04×) |
| `Qwen3Next`, bf16 | 3.66 / 3.34 (1.10×) | 8.73 / 8.16 (1.07×) |

About half of the Mamba-2 gain is not the kernel: the model reads `cache_position[0] > 0` in every layer, which waits for the GPU each time, and the fused path reads it once per token (on M1 Pro fp32 the fused path is 1.15 times faster with the read in every layer and 1.4 times with one read). Qwen3-Next gains less because its projections, MLPs and LM head take most of the token. With the sparse mixture-of-experts MLPs of the released Qwen3-Next checkpoints (8 experts, 2 per token) the bf16 rows become 4.45 / 4.17 ms on M5 Max and 10.67 / 10.10 ms on M1 Pro. The model's own routing synchronizes with the GPU for every expert and then takes more than the layers (6.79 and 15.85 ms with the fused step); the patch reads the chosen experts once per MoE layer and gives the same logits bit for bit, 1.6 times faster. On the same tokens the fp32 logits of the two forms agree to 1e-6; in bf16 they differ by 2 to 3% of the largest logit, and the layer outputs of both are equally far from an fp32 run. Reproduce with `benchmarks/bench_hf_decode.py` (`--arch mamba2` or `--arch qwen3_next`, `--experts 8`).

The figures above are for `transformers` 4.57. Version 5 no longer reads the cache position and runs the experts on a grouped matmul, so there the unpatched models are faster to begin with and the gain comes from the kernels alone. `transformers` 5.27.1, M5 Max, same setup, median ms per token:

| Model, dtype | Unpatched | Separate kernels | Fused step | Fused vs unpatched |
| :--- | ---: | ---: | ---: | ---: |
| `Mamba2`, fp32 | 2.09 | 2.10 | 1.64 | 1.28× |
| `Mamba2`, bf16 | 2.01 | 2.03 | 1.54 | 1.31× |
| `NemotronH` (`d_model` 1024, 3 Mamba-2 layers and 1 attention layer), fp32 | 1.98 | 1.98 | 1.62 | 1.22× |
| `NemotronH`, bf16 | 1.88 | 1.88 | 1.50 | 1.25× |
| `Qwen3Next`, bf16 | 3.36 | 3.17 | 2.82 | 1.19× |
| `Qwen3Next`, 8 experts, bf16 | 3.76 | 3.61 | 3.23 | 1.16× |
| `Qwen3_5` (`d_model` 2048, 4 layers), fp32 | 4.07 | 3.88 | 3.59 | 1.13× |
| `Qwen3_5`, bf16 | 3.29 | 3.11 | 2.75 | 1.20× |
| `Qwen3_5Moe`, 64 experts, fp32 | 4.45 | 4.29 | 3.95 | 1.13× |
| `Qwen3_5Moe`, 64 experts, bf16 | 3.83 | 3.63 | 3.26 | 1.17× |

Reproduce with `benchmarks/bench_hf_decode.py` (`--arch mamba2`, `--arch nemotron_h` or `--arch qwen3_next`).

The Mamba-1 models on the same setup (`d_model` 1024, 4 layers, no MLPs), M5 Max, median ms per token:

| Model, dtype | `transformers` | Unpatched | Separate kernels | Fused step | Fused vs unpatched |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Mamba`, fp32 | 4.57 | 1.88 | 2.10 | 1.87 | 1.00× |
| `Mamba`, bf16 | 4.57 | 1.76 | 1.94 | 1.63 | 1.08× |
| `FalconMamba`, fp32 | 4.57 | 2.06 | 2.31 | 1.87 | 1.10× |
| `FalconMamba`, bf16 | 4.57 | 2.00 | 2.29 | 1.64 | 1.22× |
| `Mamba`, fp32 | 5.27.1 | 1.83 | 1.98 | 1.59 | 1.15× |
| `Mamba`, bf16 | 5.27.1 | 1.76 | 1.89 | 1.35 | 1.30× |
| `FalconMamba`, fp32 | 5.27.1 | 1.98 | 2.15 | 1.61 | 1.23× |
| `FalconMamba`, bf16 | 5.27.1 | 1.94 | 2.11 | 1.37 | 1.41× |

The state of Mamba-1 is small, so the model's own ops are already cheap for one token and the separate kernels lose to them; only the fused step gains. On M1 Pro the `generate` timings varied too much between runs for a table. `Jamba` and `Zamba` are tested but not timed. Reproduce with `benchmarks/bench_hf_decode.py` (`--arch mamba` or `--arch falcon_mamba`).

The Kimi Delta Attention models of [the section above](#kimi-delta-attention-on-pytorch), bf16, median ms per token. "Conv kernel only" is the patch with `kimi_delta_attention_block_step` disabled, where the recurrence stays the model's own:

| Model | M5 Max: unpatched | Conv kernel only | Fused step | M1 Pro: unpatched | Conv kernel only | Fused step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `KimiLinear` | 3.63 | 3.84 | 3.09 (1.17×) | 12.10 | 12.55 | 10.26 (1.18×) |
| `Glm5Next` | 10.57 | 10.77 | 9.93 (1.06×) | 34.02 | 34.60 | 31.39 (1.08×) |
| `BailingHybrid` | 4.10 | 4.34 | 3.61 (1.14×) | 14.43 | 14.82 | 12.47 (1.16×) |

The gain is CPU-side dispatch overhead; the kernels themselves were already cheap. What remains is mostly the projections: the same loop with the block body removed takes 1.16 ms (M5 Max) and 3.56 ms (M1 Pro) for Gated DeltaNet in MLX fp32, and 0.44 and 1.02 ms for Mamba-2, so the Gated DeltaNet block has little left to fuse. Not measured on M2–M4. Reproduce with `benchmarks/bench_block_decode.py` (`--arch mamba1`, `--arch mamba2`, `--arch gated_deltanet` or `--arch rwkv7`).

On PyTorch the separate decode ops (`causal_conv1d_update`, `mamba2_step`, `gated_deltanet_step`, `selective_scan_step`, single-token `rwkv7`, ...) reuse their kernel parameter buffers between calls: uploading a fresh one from the host costs about 0.2 ms per call on MPS, several times the kernel itself. With the buffers cached, the three-op PyTorch Mamba-2 rows above went from 4.83 / 4.76 / 14.65 ms to the figures shown on M1 Pro and from 2.16 / 2.16 / 6.40 ms on M5 Max, and a Mamba-1 block step (`d_model` 768, M1 Pro) from 0.85 to 0.38 ms per layer.

## RWKV-7: chunked vs recurrent backward

Forward+backward, chunked / recurrent backward:

| Case | MLX | PyTorch |
| :--- | ---: | ---: |
| 32 heads, 64×64, 4K | 13 / 20 ms | 17 / 21 ms |
| 32 heads, 64×64, 32K | 97 / 163 ms (4.5 / 4.7 GB) | 117 / 172 ms |
| 16 heads, 128×128, 4K | 16 / 34 ms | 20 / 35 ms |
| 16 heads, 128×128, 32K | 137 / 274 ms (6.2 / 4.9 GB) | 162 / 278 ms |
| 64×64, 16 sequences in 32K | 102 / 130 ms | 127 / 138 ms |
| 128×128, 16 sequences in 32K | 140 / 228 ms | 167 / 251 ms |

The forward takes 2.7 ms at 4K and 21 ms at 32K with 64×64 state (4.3 and 33 ms with 128×128). That matches mlx-lm's forward-only `wkv7_kernel` with K = 128 (33 vs 31 ms at 32K) and is about 25% faster with K = 64 (20 vs 27 ms). On M1 Pro (bf16, MLX), the forward takes 84 ms at 32K (32 heads, K = V = 64). Forward+backward at 8K, chunked / recurrent: 205 / 390 ms (1.60 / 1.38 GB peak) with 16 heads of 128×128 and 160 / 140 ms (1.07 / 1.28 GB) with 32 heads of 64×64; at 32K with 64×64 state, 0.76 / 0.56 s (3.8 / 4.7 GB) on a 16 GB machine. With 64-wide heads the chunked backward is thus leaner but no faster on M1, and its shaders take about 50 s to compile the first time, so M1 uses the recurrent one there. The recurrent figures in the M5 table above predate a rewrite of the recurrent backward's memory access (about 1.5× faster on M1 Pro) and have not been re-measured.

## First run

macOS compiles a shader the first time it is used and keeps the result, so the first call of an operator is slower than the next ones. Most shaders take well under a second. Two training paths take much longer on an M1 Pro, because their matrix products run on Metal 4 tensor ops, which M1 has no hardware for:

| Training step | First compilation, M1 Pro |
| :--- | ---: |
| Gated DeltaNet, MLX, 64-wide heads | about 27 s |
| RWKV-7 with 128-wide heads, MLX or PyTorch | about 2 minutes |

During that time the program looks stuck while `MTLCompilerService` uses a full CPU core. It can happen again after a macOS, MLX or PyTorch update.

## Mamba-1 selective scan (PyTorch)

bf16, batch 1, `d_state` 16, forward / forward+backward. The last column is the per-token PyTorch loop that `transformers` runs without CUDA kernels (forward, 2K tokens):

| `d_inner`, tokens | M5 Max | M1 Pro | PyTorch loop (M5 Max / M1 Pro) |
| :--- | ---: | ---: | ---: |
| 1536, 2K | 0.8 / 6.4 ms | 2.9 / 22 ms | 92 / 120 ms |
| 1536, 8K | 3.1 / 12 ms | 8.5 / 83 ms | — |
| 5120, 2K | 1.9 / 10 ms | 7.3 / 69 ms | 163 / 235 ms |
| 5120, 8K | 4.5 / 29 ms | 26 / 264 ms | — |

## RWKV-4 WKV (PyTorch)

bf16, forward / forward+backward. The last column is the per-token PyTorch loop `transformers` runs without its CUDA kernel (forward):

| Batch, tokens, channels | M5 Max | M1 Pro | PyTorch loop (M5 Max / M1 Pro) |
| :--- | ---: | ---: | ---: |
| 8, 1K, 2048 | 0.7 / 3.5 ms | 2.8 / 13 ms | 100 / 154 ms |
| 8, 1K, 4096 | 1.2 / 6.6 ms | 5.3 / 26 ms | 115 / 191 ms |
| 1, 4K, 4096 | 2.2 / 12 ms | 6.2 / 21 ms | — |

## mLSTM (PyTorch, fp32)

mLSTM on PyTorch at the xLSTM-7B head size (8 heads, 256×512), `mlstm` / chunkwise PyTorch. "Chunkwise PyTorch" is the `chunkwise--native_autograd` kernel of the `xlstm` package (`mlstm_kernels` 2.0.6) on `mps`, timed through the unpatched and patched backend module:

| Batch, tokens | M5 Max | M1 Pro |
| :--- | ---: | ---: |
| Forward: 1, 512 | 1.0 / 4.3 ms | 9.4 / 10 ms |
| Forward: 1, 2K | 1.9 / 7.5 ms | 20 / 32 ms |
| Forward: 4, 1K | 3.2 / 12 ms | 36 / 46 ms |
| Fwd + bwd: 2, 256 | 4.1 / 6.4 ms | 17 / 23 ms |
| Fwd + bwd: 2, 1K | 16 / 31 ms | 65 / 114 ms |

On M5 a forward without a gradient runs on the tensor-op kernels (the matmul route takes 2.6, 4.7 and 8.2 ms). Everywhere else both sides are batched matmuls, and the gain comes from forming fewer intermediates. A decode step costs the same as the unpatched one (0.21 ms on M5 Max, 0.7 ms on M1 Pro). Small heads run on the Metal kernels: 16 heads of 32×32 at 2K tokens take 2.2 ms forward on the kernels and 2.6 ms on the matmul route on M5 Max (6.4 and 10.7 ms on M1 Pro).

## xLSTM-7B checkpoint

In the whole xLSTM-7B checkpoint (`benchmarks/check_xlstm_7b.py`, M5 Max) the dense layers dominate. In fp32 the recurrence is about 3% of a patched prefill, which takes 0.37 s for 319 tokens and 2.1 s for 1.9K tokens (890 tokens/s), against 0.40 s and 2.1 s on the `xlstm` package's native kernels; greedy decoding runs at 16 tokens/s either way. With `fp32_matmul_precision="high"` the dense layers run on the tensor-op kernel and the fp32 prefill takes 0.25 s and 0.84 s (2300 tokens/s), with logits within 3e-3 of the fp32 ones; decoding stays at 16 tokens/s, since a single token gains nothing from the kernel. In bf16 a prefill takes 0.11 s and 0.57 s (3400 tokens/s), about a tenth of it in the recurrence, and decoding runs at 24 tokens/s. The built-in `transformers` backend has no prefill to compare with: it fails from 64 tokens on.

## mLSTM on MLX

On MLX on M5 at the 7B head size, a forward on the tensor-op kernels takes 0.5 ms for 512 tokens, 1.6 ms for 2K and 2.8 ms for 4×1K in full fp32, and bf16 inputs take about the same. That is within 20% either way of the kernels of [xLSTM-Metal](https://github.com/MLXPorts/xLSTM-metal) 0.4.0 in its own layout (0.5–0.7, 1.6 and 2.8 ms; it is slower on lengths that are not a multiple of 64, 2.2 against 1.7 ms at 1909 tokens), and the two agree to 4e-6. The matmul route, which a gradient goes through, follows `METAL_SSM_FP32_MATMUL_PRECISION`: at 2K tokens `highest` takes 8.1 ms forward and 30 ms forward+backward, `high` (TF32, 2e-3 relative difference) 3.0 and 15 ms, the same as bf16 inputs.

## Hybrid checkpoints: Granite 4.0 H and Falcon-H1

Two hybrid checkpoints unpatched, patched, and patched with `fp32_matmul_precision="high"` (`benchmarks/check_hf_dense.py`, M5 Max, `transformers` 4.57.6, prefill of one prompt in ms; "patched" is the default precision):

| Model, dtype | Tokens | Unpatched | Patched | Patched, `high` | Logits, `high` vs fp32 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Granite 4.0 H Micro, fp32 | 512 | 3327 | 300 | 193 | 1.3e-3, same argmax |
| Granite 4.0 H Micro, fp32 | 2048 | fails | 1087 | 555 | 1.3e-3, same argmax |
| Granite 4.0 H Micro, bf16 | 2048 | fails | 367 | 369 | — |
| Falcon-H1 1.5B Instruct, fp32 | 512 | 1960 | 157 | 137 | 2.0e-3, same argmax |
| Falcon-H1 1.5B Instruct, fp32 | 2048 | 10256 | 556 | 379 | 7.6e-3, same argmax |
| Falcon-H1 1.5B Instruct, bf16 | 2048 | 9918 | 214 | 214 | — |

Granite 4.0 H Micro (`ibm-granite/granite-4.0-h-micro`, 3.19 B parameters) has 36 Mamba-2 and 4 attention layers; Falcon-H1 (`tiiuae/Falcon-H1-1.5B-Instruct`, 1.55 B) has a Mamba-2 mixer and attention in each of its 24 layers. The logits column is the largest difference over the largest logit; at the default precision that figure is 3e-6 to 5e-6 against the unpatched model. The next-token loss changes by at most 3e-4 nats and 32 greedy tokens are the same as the unpatched model's. The setting does nothing in bf16, where PyTorch's product already uses the tensor ops, and nothing for decoding (19 tokens/s for Granite and 30 for Falcon-H1 in fp32, against 11 and 23 unpatched). In bf16 the patched logits differ from the unpatched ones by 2–3% whatever the setting (rounding of the whole model, 99.2–99.9% same argmax), which is also how far each of them is from the fp32 model, and 32 greedy tokens part ways at a near-tie in both models (fp32 logits 27.63 against 27.59 in Granite, where the patched model keeps the fp32 token and the unpatched one does not; 1.377 against 1.374 in Falcon-H1, the other way round). The unpatched Granite model cannot run 2048 tokens on `mps` at all: its PyTorch Mamba-2 scan builds a tensor past the 32-bit indexing limit of MPS.

Where the 2048-token fp32 prefill goes, default precision → `high`: in Granite, dense layers 77% → 64%, the SSD scan 4% → 8%, the convolution 3%, attention product 0.5% → 1%; in Falcon-H1, dense layers 68% → 58%, the SSD scan (256 states per head) 6% → 7%, attention product 4% → 6%, the convolution 2.5%. The rest (15–26%) is norms, activations and tensor reshuffling in the model code. The SSD scan takes 1.4 ms per layer in both models on the [tensor-op forward](how-it-works.md#chunk-parallel-paths); the kernels a training step uses take 6.8 ms per layer in Granite and 17 ms in Falcon-H1, whose 256 states are outside the fused kernel's sizes.

## Dense layers (`ops.linear`)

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

## sLSTM

4 heads, forward / forward+backward (PyTorch; MLX is equal on M5 Max and 5–20% faster on M1 Pro). "PyTorch loop" is the fp32 reference:

| Batch, tokens, `D` | M5 Max | M1 Pro | PyTorch loop (M5 Max / M1 Pro) |
| :--- | ---: | ---: | ---: |
| 8, 1K, 64 | 2.3 / 8.2 ms | 8.3 / 27 ms | 100 / 523 ms, 286 / 1752 ms |
| 8, 1K, 256 | 20 / 63 ms | 57 / 254 ms | 178 ms / —, 810 ms / — |
| 1, 4K, 256 | 78 / 231 ms | 106 / 380 ms | — |

## Capping memory with `METAL_SSM_CHUNK_BLOCK_MB`

The chunk-parallel `mamba2_ssd` and `gated_deltanet` paths keep the fp32 intermediates of the whole sequence alive by default. A cap processes the chunks in blocks instead, with the same results, trading speed for memory. M5, 32K tokens (Mamba-2: 32 heads, `head_dim` 64, `d_state` 128; DeltaNet: 16 value heads, K = V = 128; varlen: 16 sequences):

| Cap | Mamba-2 dense | Mamba-2 varlen | DeltaNet dense | DeltaNet varlen |
| :--- | ---: | ---: | ---: | ---: |
| unset | 90 ms, 4.4 GB | 132 ms, 3.7 GB | 122 ms, 6.3 GB | 151 ms, 5.3 GB |
| 1024 | 106 ms, 2.7 GB | 168 ms, 2.7 GB | 168 ms, 4.9 GB | 179 ms, 4.4 GB |
| 512 | 163 ms, 2.4 GB | 188 ms, 2.5 GB | 178 ms, 3.5 GB | 211 ms, 3.7 GB |
| 256 | 235 ms, 2.0 GB | 286 ms, 2.4 GB | 195 ms, 3.6 GB | 235 ms, 3.2 GB |

For comparison, the recompute kernels take 0.7–1.6 s at 1.6–2.8 GB. Sequences of about 8K tokens or fewer rarely need a cap.
