# Operator reference

Part of the [metal-ssm](https://github.com/karpev98/metal-ssm) documentation: [Hugging Face models](huggingface.md) · [Operators](operators.md) · [Performance](performance.md) · [How it works](how-it-works.md) · [Keras](keras.md) · [JAX](jax.md)

All operators live in `metal_ssm.ops` and take MLX arrays or PyTorch MPS tensors. The [README](https://github.com/karpev98/metal-ssm#operators) has the overview table.

## `causal_conv1d` / `causal_conv1d_update`

Depthwise causal 1D convolution over `(B, L, C)` inputs with kernel width up to 4. Optional fused SiLU/Swish activation, prefill state passing, packed batches (`cu_seqlens` or `seq_idx`), strided views, and fused backward. `causal_conv1d_update` is the single-token rolling-state update.

## `rmsnorm_gated`

Fused root-mean-square normalization with optional SiLU gating, `norm_before_gate=True` or `False`, over arbitrary group sizes.

## `mamba2_ssd` / `mamba2_step`

Chunked Mamba-2 structured state space duality over `(B, L, H, P)` inputs: prefill with optional `D`, `z`, `dt_bias`, softplus and `dt_limit`; packed batches via `cu_seqlens` or `seq_idx`; state-recomputing backward; and a single-step decode. On PyTorch on M5, a dense call that needs no gradient runs on Metal 4 tensor ops ([details](how-it-works.md#chunk-parallel-paths)), which is what the prefill of a patched Falcon-H1 or Granite 4.0 hybrid model uses.

`mamba2_block_step` is the fused decode path for a whole Mamba-2 block: it takes the `in_proj` output `zxbcdt` of shape `(B, 2 * d_inner + 2 * G * N + H)`, laid out `[z | x | B | C | dt]`, and does everything up to `out_proj`. One kernel runs the causal-conv update over `[x | B | C]`, the SSD state update, `y = S @ C + D * x` and the `SiLU(z)` gate; the group RMSNorm follows in the same call. It replaces `causal_conv1d_update` + `mamba2_step` + `rmsnorm_gated`, keeps the values between them in fp32, and returns new state tensors (inputs are not modified). Conv widths 2 to 4, any `G` dividing `H`, `D` of shape `(H,)` or `(H, P)`, decode only (no gradients). `patch_hf_models()` uses it for the cached one-token call of the Mamba-2 models ([details](huggingface.md#cached-decoding)).

```python
zxbcdt = in_proj(norm(h))                       # (B, 2 * d_inner + 2 * G * N + H)
y, conv_state, ssm_state = ops.mamba2_block_step(
    zxbcdt, conv_state, ssm_state, conv_weight, conv_bias, A, D,
    dt_bias=dt_bias, norm_weight=norm_weight,
)
h = h + out_proj(y)
```

## `gated_deltanet` / `gated_deltanet_step`

Chunked Gated DeltaNet over head-last inputs, with fp32 WY (Householder) triangular solves, optional in-kernel q/k L2 normalization, a recomputing backward and a single-step decode.

On PyTorch, dense sequences (no `cu_seqlens`) run as fp32 matmuls and one batched triangular solve per chunk of 64 tokens. The backward recomputes that forward and differentiates it with autograd, so between forward and backward a layer keeps little more than its inputs and output ([measurements](performance.md#gated-deltanet-dense-sequences-on-pytorch)). Packed sequences always use the recompute kernels; `checkpoint_policy=metal_ssm.CheckpointPolicy()` selects them for dense ones.

`gated_deltanet_block_step` is the fused decode path for a whole Gated DeltaNet block (the Qwen3-Next layout): it takes the projections before the short convolution, `qkv` of shape `(B, 2 * H_k * K + H_v * V)` laid out `[q | k | v]`, together with the per-head decay input `a` and beta input `b` (both `(B, H_v)`), and does everything up to `o_proj`. One kernel runs the causal-conv update over `[q | k | v]`, the decay `A * softplus(a + dt_bias)` and `beta = sigmoid(b)`, the optional q/k L2 normalization and the delta-rule state update with its readout; the per-head RMSNorm and `SiLU(gate)` follow in the same call. It replaces `causal_conv1d_update` + `gated_deltanet_step` + `rmsnorm_gated` and the framework activations between them, keeps intermediate values in fp32, and returns new state tensors (inputs are not modified). Conv widths 2 to 4, `H_k` dividing `H_v`, norm weight of shape `(V,)` or `(H_v * V,)`, decode only (no gradients). Without `A`, `a` is taken as the log decay itself. `patch_hf_models()` uses it for the cached one-token call of Qwen3-Next and Qwen3.5 ([details](huggingface.md#cached-decoding)).

```python
out, conv_state, state = ops.gated_deltanet_block_step(
    qkv, a, b, conv_state, state, conv_weight, conv_bias, gate,
    A=A, dt_bias=dt_bias, norm_weight=norm_weight, norm_eps=1e-6,
)
h = h + o_proj(out)
```

## `kimi_delta_attention` / `kimi_delta_attention_block_step`

Kimi Delta Attention, the linear attention of Kimi Linear, GLM-5-Next and Bailing Hybrid: Gated DeltaNet with one decay per key channel instead of one per head.

```text
S'  = diag(exp(g_t)) S_{t-1}
S_t = S' + beta_t k_t (v_t - S'^T k_t)^T,    out_t = S_t^T (scale * q_t)
```

`q, k, g` have shape `(B, L, H, K)`, `v` `(B, L, H, V)`, `beta` `(B, L, H)` and the state `(B, H, K, V)`; `g` is the log decay, at most 0, and `scale` defaults to `K ** -0.5`. Everything runs in fp32 and the state stays fp32 whatever the inputs are.

Without a gradient one kernel scans the sequence token by token. For the gradient, and for the long sequences with few or wide heads where it is faster, each chunk of 64 tokens is one triangular solve, as for `gated_deltanet` on PyTorch. A decay per channel does not factor out of the key products of the solve, so one kernel computes them token by token and another their gradient; nothing of size 64 × 64 × `K` is formed. Packed sequences (`cu_seqlens`) are not supported. See the measurements for [PyTorch](performance.md#kimi-delta-attention-on-pytorch) and [MLX](performance.md#kimi-delta-attention-on-mlx).

On MLX the products of matrices in the chunks follow `fp32_matmul_precision` like the other matmul paths: on M5 half inputs use TF32, which leaves the final state accurate to about 1e-3 instead of 1e-6. fp32 inputs keep full precision by default.

`kimi_delta_attention_block_step` decodes one token of a whole block, from the projections before the short convolution to `o_proj`. The decay input `f` `(B, H * K)` becomes `-decay_rate * softplus(f + dt_bias)`, or with `decay_lower_bound` `bound * sigmoid(decay_rate * (f + dt_bias))`, the form of GLM-5-Next. The output is RMS-normalized per head and multiplied by `sigmoid(gate)`. Conv widths 2 to 4, decode only (no gradients).

```python
out, state = ops.kimi_delta_attention(
    q, k, v, g, beta, use_qk_l2norm_in_kernel=True, return_final_state=True
)
out, conv_state, state = ops.kimi_delta_attention_block_step(
    qkv, f, b, conv_state, state, conv_weight, None, gate,
    decay_rate=A_log.exp(), dt_bias=dt_bias, norm_weight=norm_weight,
)
```

## `rwkv4`

RWKV-4 WKV recurrence per channel, with `w = -exp(time_decay)` and `u = time_first`:

```text
y_t = (A_{t-1} + e^{u + k_t} v_t) / (B_{t-1} + e^{u + k_t})
A_t = e^w A_{t-1} + e^{k_t} v_t,    B_t = e^w B_{t-1} + e^{k_t}
```

`k, v` have shape `(B, T, C)`; `time_decay, time_first` have shape `(C,)`. The state is fp32 `(B, 3, C)` with rows `(num, den, max)`, the overflow-safe form `transformers` caches (`A = num * e^max`), so cached states pass through unchanged. One thread per (batch, channel) runs the recurrence in time; the backward replays 16-token chunks from checkpoints and keeps its adjoints in the same scaled form, so keys far outside the fp32 `exp` range stay finite. Gradients flow to `time_decay`, `time_first`, `k` and `v`, not into `initial_state` (as with the CUDA kernel).

```python
y, state = ops.rwkv4(time_decay, time_first, k, v, initial_state=state, return_final_state=True)
```

## `rwkv7`

RWKV-7 generalized delta rule:

```text
S_t = diag(exp(w_t)) S_{t-1} + b_t (a_t^T S_{t-1}) + k_t v_t^T
y_t = scale * r_t^T S_t
```

`r, w, k, a, b` have shape `(B, T, H, K)`, `v` has shape `(B, T, H, V)`, and `w` is the log decay. This follows the FLA `chunk_rwkv7` convention (`a = -kk`, `b = kk * a_lr`). Metal kernels cover K in {32, 64, 128} and any V; other K fall back to the reference. Supports `initial_state` (any float dtype), `return_final_state` (fp32) and `cu_seqlens`.

```python
y, final_state = ops.rwkv7(r, w, k, v, a, b, scale=K**-0.5, return_final_state=True)
```

`rwkv7_block_step` is the fused decode path for an RWKV-7 time-mixing block: it takes the outputs of the projections and LoRAs for one token and does everything up to `o_proj` in one kernel:

```text
w   = w_scale * sigmoid(w)                 a = sigmoid(a)
v   = v + (v_first - v) * sigmoid(v_gate)  (layers after the first)
kk  = normalize(k * k_k)                   k = k * (1 + (a - 1) * k_a)
S   = diag(exp(w)) S - (kk * a) (kk^T S) + k v^T
out = (GroupNorm(r^T S) + sum(r * k * r_k) * v) * gate
```

`r, w, k, a` are `(B, H * K)` and `v, gate, v_first, v_gate` are `(B, H * V)`; `w` and `a` are the LoRA outputs before their sigmoids, the state is fp32 `(B, H, K, V)`, and `k_k`, `k_a`, `r_k` and the GroupNorm weight and bias are the module's parameters (in the IO dtype or fp32). It replaces single-token `rwkv7`, `nn.GroupNorm` and the framework ops around them, keeps intermediate values in fp32, and returns a new state. The token shift, its six mixes and the projections stay in the framework. K in {32, 64, 128}, V up to 1024 (other shapes run the reference), decode only (no gradients). `metal_ssm.models.rwkv7` calls it for single-token steps that need no gradients.

```python
out, state = ops.rwkv7_block_step(
    r_proj(xr), w_lora(xw), k_proj(xk), v_proj(xv), a_lora(xa), state,
    k_k, k_a, r_k, g_lora(xg),
    v_first=v_first, v_gate=v_lora(xv),  # omit both in the first layer
    norm_weight=g_norm.weight, norm_bias=g_norm.bias, norm_eps=g_norm.eps,
)
h = h + o_proj(out)
```

## `selective_scan` / `selective_scan_step` / `mamba1_block_step`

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

`mamba1_block_step` is the fused decode path for a whole Mamba-1 block. It takes the `in_proj` output `xz` of shape `(B, 2 * D)`, laid out `[x | z]`, and does everything up to `out_proj`: the causal-conv update with its activation, `x_proj`, the split into `dt`, `B` and `C`, `dt_proj` with its bias and softplus, the state update and the `silu(z)` gate. The two small projections are part of the kernels, so it takes their weights in the layout of `nn.Linear`: `x_proj` `(R + 2N, D)` and `dt_proj` `(D, R)`. An `x_proj` of shape `(G, R + 2N, D / G)` gives every group of consecutive channels its own projection (the heads of Zamba). `param_norm_eps` RMS-normalizes `dt`, `B` and `C`, each on its own, before they are used (Falcon-Mamba and Jamba; `param_norm_weight` holds the weights of the three norms one after the other). Intermediate values stay in fp32, and new states are returned (the SSM state in fp32; inputs are not modified). Conv widths 2 to 4, decode only (no gradients); `N > 16` or `R + 2N > 1024` runs the reference. `patch_hf_models()` uses it for the cached one-token call of the Mamba-1 models ([details](huggingface.md#cached-decoding)).

```python
y, conv_state, ssm_state = ops.mamba1_block_step(
    in_proj(h), conv_state, ssm_state, conv_weight, conv_bias,
    x_proj.weight, dt_proj.weight, A_log, D, dt_bias=dt_proj.bias,
)
h = h + out_proj(y)
```

## `rwkv6` / `rwkv5`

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

## `mlstm`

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

## `slstm`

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

## `linear`

`ops.linear(x, weight, bias=None)` is `x @ weight.T + bias` for `x (..., I)` and `weight (O, I)`. It exists because PyTorch's fp32 matmul on `mps` does not use the Metal 4 tensor ops of the M5 GPU, while its half-precision matmul and MLX's do: an fp32 model spends most of its time in dense layers that run about 3 times slower than they could.

```python
with metal_ssm.override_config(fp32_matmul_precision="high"), torch.no_grad():
    y = ops.linear(x, weight, bias)
```

With the default `fp32_matmul_precision="highest"` the op is `torch.nn.functional.linear`, bit for bit. With `"high"` on M5, fp32 layers run on `linear_tc.metal`: each simdgroup keeps a 48×32 tile of the output in tensor-op registers and accumulates 16×32×16 products over the input width, 16 simdgroups to a threadgroup sharing the rows of `x` and `weight` they read. The products are TF32 (about 5e-4 relative error per layer) and the sums fp32. The kernel has no backward and needs enough work to pay off, so these stay on PyTorch's product whatever the setting: calls that need a gradient, bf16 / fp16, fewer than 16 rows (a decode step), fewer than 64 outputs, an input width that is not a multiple of 16, and lower tiers. The kernel reads the tensor-op registers in a layout Metal does not document, so the first use checks it against PyTorch and turns it off with a warning if they disagree.

On MLX the op is MLX's matmul, which is TF32 on M5 by itself; `"highest"` gives the fp32-accurate product there.
