"""Kimi Delta Attention on MLX: Gated DeltaNet with one decay per key channel."""

from __future__ import annotations

from functools import lru_cache, partial
from typing import Any

import mlx.core as mx

from metal_ssm._mlx_precision import mlx_matmul, use_exact_fp32_matmul
from metal_ssm.config import RuntimeConfig, get_config
from metal_ssm.device import resolve_tier
from metal_ssm.mlx_backend.dispatch import (
    _MLX_BLOCK_STEP_PARAMS,
    _ceil_div,
    _check_mlx_finite,
    _f32_to_u32_bits,
    _mlx_dtype_to_io_name,
    _needs_bf16_bitcast,
    _to_kernel_io,
)
from metal_ssm.shader_cache import IODtypeName, SpecializationKey, get_or_compile_shader
from metal_ssm.telemetry import record_dispatch

_CHUNK = 64
_SCAN_MAX_K = 256  # the scan kernel keeps K / 4 values of the state in every thread

_GRAM_FWD_BODY = """
kda_gram_fwd_impl(
    q, k, g, qk, kk, threadgroup_position_in_grid.x, thread_position_in_threadgroup.x);
"""

_GRAM_BWD_BODY = """
threadgroup float2 _ma_x_tri[KDA_TRI];
kda_gram_bwd_impl(
    q, k, g, x_qk, x_kk, dq, dk, dg,
    threadgroup_position_in_grid, thread_position_in_threadgroup, _ma_x_tri);
"""

_TRI_INV_BODY = """
threadgroup float _ma_s_l[KDA_CHUNK * KDA_CHUNK];
kda_tri_inv_impl(
    l, inv, threadgroup_position_in_grid.x, thread_position_in_threadgroup.x, _ma_s_l);
"""

_SCAN_BODY = """
threadgroup float4 _ma_s_tok[3 * KDA_BLOCK * KDA_K4];
kda_scan_fwd_impl(
    MA_IO_CONST_PTR(q), MA_IO_CONST_PTR(k), MA_IO_CONST_PTR(v), g, beta, state_in, params,
    MA_IO_PTR(out), next_state, threadgroup_position_in_grid,
    thread_position_in_threadgroup.x, _ma_s_tok);
"""

_BLOCK_STEP_BODY = """
threadgroup float _ma_s_head[3 * D_STATE + 1];
kda_block_decode_step_impl(
    MA_IO_CONST_PTR(qkv), MA_IO_CONST_PTR(f_in), MA_IO_CONST_PTR(b_in),
    MA_IO_CONST_PTR(conv_state), MA_IO_CONST_PTR(conv_weight), MA_IO_CONST_PTR(conv_bias),
    rate, dt_bias, state_in, params, out, MA_IO_PTR(next_conv), next_state,
    threadgroup_position_in_grid, thread_position_in_threadgroup, _ma_s_head);
"""

_BLOCK_STEP_INPUTS = [
    "qkv",
    "f_in",
    "b_in",
    "conv_state",
    "conv_weight",
    "conv_bias",
    "rate",
    "dt_bias",
    "state_in",
    "params",
]

# entry point -> (inputs, outputs, body)
_KERNELS: dict[str, tuple[list[str], list[str], str]] = {
    "kda_gram_fwd": (["q", "k", "g"], ["qk", "kk"], _GRAM_FWD_BODY),
    "kda_gram_bwd": (["q", "k", "g", "x_qk", "x_kk"], ["dq", "dk", "dg"], _GRAM_BWD_BODY),
    "kda_tri_inv": (["l"], ["inv"], _TRI_INV_BODY),
    "kda_scan_fwd": (
        ["q", "k", "v", "g", "beta", "state_in", "params"],
        ["out", "next_state"],
        _SCAN_BODY,
    ),
    "kda_block_decode_step": (
        _BLOCK_STEP_INPUTS,
        ["out", "next_conv", "next_state"],
        _BLOCK_STEP_BODY,
    ),
}


def _kernel(
    entry: str,
    pass_kind: str,
    k_dim: int,
    tier: str,
    *,
    v_dim: int = _CHUNK,
    io_dtype: IODtypeName = "fp32",
) -> tuple[Any, bool]:
    inputs, outputs, body = _KERNELS[entry]

    def compile_kernel(header: str, source: str) -> Any:
        return mx.fast.metal_kernel(
            name=f"ma_{entry}_{tier.lower()}_{io_dtype}_v{v_dim}_k{k_dim}",
            input_names=inputs,
            output_names=outputs,
            source=source,
            header=header,
            ensure_row_contiguous=True,
        )

    return get_or_compile_shader(
        SpecializationKey(
            framework="mlx",
            op_name="kimi_delta_attention",
            pass_kind=pass_kind,
            effective_tier=tier,
            io_dtype=io_dtype,
            head_dim=v_dim,
            d_state=k_dim,
        ),
        shader_file="kimi_delta.metal",
        entry_name=entry,
        compiler_fn=compile_kernel,
        mlx_body=body,
    )


def _record(op: str, pass_kind: Any, cfg: RuntimeConfig, cache_hit: bool) -> None:
    requested_tier, tier = resolve_tier("mlx", cfg)
    record_dispatch(
        op_name=op,
        pass_kind=pass_kind,
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )


@mx.custom_function
def _decayed_products(q: Any, k: Any, g: Any) -> tuple[Any, Any]:
    """``(q_i, k_j)`` and ``(k_i, k_j)`` under the decay from token j to i, per chunk.

    Takes fp32 ``(N, 64, K)`` arrays and returns two ``(N, 64, 64)`` lower triangles, the
    second one without its diagonal.
    """
    n, _, k_dim = q.shape
    kernel, _ = _kernel("kda_gram_fwd", "fwd", k_dim, resolve_tier("mlx", get_config())[1])
    qk, kk = kernel(
        inputs=[q, k, g],
        grid=(n * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, _CHUNK, _CHUNK)] * 2,
        output_dtypes=[mx.float32] * 2,
    )
    return qk, kk


@_decayed_products.vjp
def _decayed_products_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[Any, ...]:
    n, _, k_dim = primals[0].shape
    cfg = get_config()
    kernel, cache_hit = _kernel("kda_gram_bwd", "bwd", k_dim, resolve_tier("mlx", cfg)[1])
    _record("kimi_delta_attention", "bwd", cfg, cache_hit)
    grads = kernel(
        inputs=[*primals, *cotangents],
        grid=(_ceil_div(k_dim, 128) * 128, n, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[primals[0].shape] * 3,
        output_dtypes=[mx.float32] * 3,
    )
    return tuple(grads)


def _unit_solve(exact: bool) -> Any:
    """``(lower, r) -> (w, inv)`` with ``(I + lower) w = r`` and ``inv = (I + lower)^-1``.

    ``lower`` holds strict lower triangles of 64 x 64.  The inverse is an output only for the
    gradient to reuse.
    """

    @mx.custom_function
    def solve(lower: Any, r: Any) -> tuple[Any, Any]:
        n = lower.size // (_CHUNK * _CHUNK)
        kernel, _ = _kernel("kda_tri_inv", "solve", _CHUNK, resolve_tier("mlx", get_config())[1])
        (inv,) = kernel(
            inputs=[lower],
            grid=(n * _CHUNK, 1, 1),
            threadgroup=(_CHUNK, 1, 1),
            output_shapes=[lower.shape],
            output_dtypes=[mx.float32],
        )
        return mlx_matmul(inv, r, exact_fp32=exact), inv

    @solve.vjp
    def solve_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[Any, Any]:
        w, inv = outputs
        dr = mlx_matmul(inv.swapaxes(-1, -2), cotangents[0], exact_fp32=exact)
        return -mlx_matmul(dr, w.swapaxes(-1, -2), exact_fp32=exact), dr

    return solve


def _chunk_scan(exact: bool) -> Any:
    """``(w_v, w_k, k_out, carry, state) -> (starts, news, final state)`` over the chunks.

    ``new = w_v - w_k state`` are the solved updates of a chunk, ``state * carry + k_out^T new``
    its outgoing state.  All but the state itself is batched over the chunks (axis 2), in the
    gradient too.
    """
    matmul = partial(mlx_matmul, exact_fp32=exact)

    def chunks(*arrays: Any) -> list[list[Any]]:
        n = arrays[0].shape[2]
        return [[c.squeeze(2) for c in mx.split(a, n, axis=2)] for a in arrays]

    @mx.custom_function
    def scan(w_v: Any, w_k: Any, k_out: Any, carry: Any, state: Any) -> tuple[Any, Any, Any]:
        starts, news = [], []
        for wv, wk, ko, c in zip(
            *chunks(w_v, w_k, k_out.swapaxes(-1, -2), carry[..., None]), strict=True
        ):
            starts.append(state)
            news.append(wv - matmul(wk, state))
            state = state * c + matmul(ko, news[-1])
        return mx.stack(starts, axis=2), mx.stack(news, axis=2), state

    @scan.vjp
    def scan_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[Any, ...]:
        _, w_k, k_out, carry, _ = primals
        starts, news, _ = outputs
        d_starts, d_news, d_state = cotangents
        d_ends, d_new_sums = [], []
        rows = chunks(d_starts, d_news, w_k.swapaxes(-1, -2), k_out, carry[..., None])
        for ds, dn, wk, ko, c in reversed(list(zip(*rows, strict=True))):
            d_ends.append(d_state)
            d_new_sums.append(dn + matmul(ko, d_state))
            d_state = ds + d_state * c - matmul(wk, d_new_sums[-1])
        d_end = mx.stack(d_ends[::-1], axis=2)
        d_new = mx.stack(d_new_sums[::-1], axis=2)
        return (
            d_new,
            -matmul(d_new, starts.swapaxes(-1, -2)),
            matmul(news, d_end.swapaxes(-1, -2)),
            (d_end * starts).sum(axis=-1),
            d_state,
        )

    return scan


_SOLVE = {exact: _unit_solve(exact) for exact in (False, True)}
_SCAN = {exact: _chunk_scan(exact) for exact in (False, True)}


def _l2norm(x: Any) -> Any:
    return x * mx.rsqrt(mx.square(x).sum(axis=-1, keepdims=True) + 1e-6)


def _chunked_attention(
    q: Any, k: Any, v: Any, g: Any, beta: Any, state: Any, *, scale: float, normalize: bool
) -> tuple[Any, Any]:
    """The differentiable path: one triangular solve per chunk of 64 tokens.

    Everything is fp32.  On M5 the matmuls run in TF32 for half inputs, and for fp32 ones
    unless ``fp32_matmul_precision`` is ``"highest"`` (the default).
    """
    f32 = mx.float32
    batch, seq_len, heads, k_dim = q.shape
    v_dim = v.shape[3]
    exact = use_exact_fp32_matmul(v.dtype)
    matmul = partial(mlx_matmul, exact_fp32=exact)
    pad = -seq_len % _CHUNK

    def chunked(t: Any) -> Any:
        """(B, L, H, D) -> (B, H, chunks, 64, D)"""
        t = t.astype(f32)
        if pad:
            t = mx.pad(t, [(0, 0), (0, pad), (0, 0), (0, 0)])
        return t.reshape(batch, -1, _CHUNK, heads, t.shape[3]).transpose(0, 3, 1, 2, 4)

    qc, kc, vc = chunked(q), chunked(k), chunked(v)
    if normalize:
        qc, kc = _l2norm(qc), _l2norm(kc)
    qc = qc * scale
    gc, bc = chunked(g), chunked(mx.expand_dims(beta, -1))

    products: Any = _decayed_products
    qk, kk = products(*(t.reshape(-1, _CHUNK, k_dim) for t in (qc, kc, gc)))
    square = (batch, heads, -1, _CHUNK, _CHUNK)
    cum = mx.cumsum(gc, axis=3)
    cum_exp = mx.exp(cum)
    solved, _ = _SOLVE[exact](
        kk.reshape(square) * bc, mx.concatenate([vc * bc, kc * (bc * cum_exp)], axis=-1)
    )
    w_v, w_k = mx.split(solved, [v_dim], axis=-1)
    k_out = kc * mx.exp(cum[..., -1:, :] - cum)
    starts, news, state = _SCAN[exact](w_v, w_k, k_out, cum_exp[..., -1, :], state)
    out = matmul(qc * cum_exp, starts) + matmul(qk.reshape(square), news)
    out = out.transpose(0, 2, 3, 1, 4).reshape(batch, -1, heads, v_dim)
    if pad:
        out = out[:, :seq_len]
    return out.astype(v.dtype), state


def _scan_is_faster(batch: int, seq_len: int, heads: int, k_dim: int, v_dim: int) -> bool:
    """Whether the token scan beats the chunks, as measured on M1 Pro and M5 Max.

    The scan is sequential over the tokens: with few heads it leaves the GPU idle, and from
    about 192 key channels on every token takes much longer.
    """
    if seq_len <= _CHUNK:
        return k_dim <= _SCAN_MAX_K
    return k_dim <= 192 and batch * heads * k_dim * v_dim >= 65536


def _token_scan(
    q: Any, k: Any, v: Any, g: Any, beta: Any, state: Any, *, scale: float, normalize: bool
) -> tuple[Any, Any]:
    """The recurrence token by token in one kernel, without a gradient."""
    f32 = mx.float32
    cfg = get_config()
    tier = resolve_tier("mlx", cfg)[1]
    batch, seq_len, heads, k_dim = q.shape
    v_dim = v.shape[3]
    dtype = v.dtype if q.dtype == k.dtype == v.dtype else f32
    io_dtype = _mlx_dtype_to_io_name(dtype, "kimi_delta_attention")
    bitcast = _needs_bf16_bitcast(io_dtype, tier)
    kernel, cache_hit = _kernel(
        "kda_scan_fwd", "scan_fwd", k_dim, tier, v_dim=v_dim, io_dtype=io_dtype
    )
    _record("kimi_delta_attention", "fwd", cfg, cache_hit)

    def io(t: Any) -> Any:
        return _to_kernel_io(t.astype(dtype), bitcast_bf16=bitcast, force_contiguous=bitcast)

    params = mx.array([seq_len, heads, _f32_to_u32_bits(scale), int(normalize)], dtype=mx.uint32)
    out, next_state = kernel(
        inputs=[io(q), io(k), io(v), g.astype(f32), beta.astype(f32), state, params],
        grid=(_ceil_div(v_dim, 32) * 128, batch * heads, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[v.shape, state.shape],
        output_dtypes=[mx.uint16 if bitcast else dtype, f32],
    )
    if bitcast:
        out = out.view(dtype)
    return out.astype(v.dtype), next_state


@lru_cache(maxsize=64)
def _attention(scale: float, normalize: bool) -> Any:
    """The token scan with the gradient of the chunked path.

    The gradient evaluates the chunked forward again, so nothing but the inputs is held between
    forward and backward.
    """
    chunked = partial(_chunked_attention, scale=scale, normalize=normalize)

    @mx.custom_function
    def attention(q: Any, k: Any, v: Any, g: Any, beta: Any, state: Any) -> tuple[Any, Any]:
        return _token_scan(q, k, v, g, beta, state, scale=scale, normalize=normalize)

    @attention.vjp
    def attention_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[Any, ...]:
        # Without the dependency the two forwards run at once and slow each other down.
        primals = mx.depends(list(primals), [*outputs, *cotangents])
        return tuple(mx.vjp(chunked, primals, list(cotangents))[1])

    return attention


def mlx_kimi_delta_attention(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    scale: float | None = None,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cfg: RuntimeConfig | None = None,
) -> Any:
    """Kimi Delta Attention: a scan over the tokens or over chunks of 64, whichever is faster.

    The gradient always goes through the chunks.
    """
    if cfg is None:
        cfg = get_config()
    f32 = mx.float32
    batch, seq_len, heads, k_dim = q.shape
    v_dim = v.shape[3]
    state = (
        mx.zeros((batch, heads, k_dim, v_dim), dtype=f32)
        if initial_state is None
        else initial_state.astype(f32)
    )
    if batch == 0 or seq_len == 0 or heads == 0:
        empty = mx.zeros(v.shape, dtype=v.dtype)
        return (empty, state) if return_final_state else empty

    factor = k_dim**-0.5 if scale is None else float(scale)
    args = (q, k, v, g, beta, state)
    if _scan_is_faster(batch, seq_len, heads, k_dim, v_dim):
        out, state = _attention(factor, use_qk_l2norm_in_kernel)(*args)
    else:
        _, cache_hit = _kernel("kda_gram_fwd", "fwd", k_dim, resolve_tier("mlx", cfg)[1])
        _record("kimi_delta_attention", "fwd", cfg, cache_hit)
        out, state = _chunked_attention(*args, scale=factor, normalize=use_qk_l2norm_in_kernel)
    if cfg.check_faults:
        _check_mlx_finite((out, state), "kimi_delta_attention")
    return (out, state) if return_final_state else out


def mlx_kimi_delta_attention_block_step(
    qkv: Any,
    f: Any,
    b: Any,
    conv_state: Any,
    state: Any,
    conv_weight: Any,
    conv_bias: Any | None = None,
    gate: Any | None = None,
    *,
    decay_rate: Any | None = None,
    dt_bias: Any | None = None,
    decay_lower_bound: float | None = None,
    beta_sigmoid: bool = True,
    conv_activation: str = "silu",
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    norm_weight: Any | None = None,
    norm_eps: float = 1e-5,
    cfg: RuntimeConfig | None = None,
) -> tuple[Any, Any, Any]:
    """Dispatch the fused Kimi Delta Attention block decode step on MLX.

    One kernel replaces the convolution update over ``[q | k | v]``, the decay and beta
    activations and the delta-rule step; the RMSNorm and the gate are framework ops, because
    the reduction of the norm spans threadgroups.
    """
    op = "kimi_delta_attention_block_step"
    if cfg is None:
        cfg = get_config()
    f32, dtype = mx.float32, qkv.dtype
    io_dtype = _mlx_dtype_to_io_name(dtype, op)
    tier = resolve_tier("mlx", cfg)[1]
    bitcast = _needs_bf16_bitcast(io_dtype, tier)
    kernel_dtype = mx.uint16 if bitcast else dtype

    batch, heads, k_dim, v_dim = state.shape
    conv_ch, conv_width = conv_weight.shape
    kernel, cache_hit = _kernel(
        "kda_block_decode_step", "block_step", k_dim, tier, v_dim=v_dim, io_dtype=io_dtype
    )
    if cfg.profile_dispatch:
        _record(op, "block_step", cfg, cache_hit)
    if batch == 0:
        return mx.zeros((0, heads * v_dim), dtype=dtype), conv_state, state.astype(f32)

    if decay_rate is None:
        decay_mode = 0
    else:
        decay_mode = 1 if decay_lower_bound is None else 2
    values = (
        batch,
        conv_width,
        int(conv_bias is not None),
        int(conv_activation != "none"),
        heads,
        _f32_to_u32_bits(k_dim**-0.5 if scale is None else float(scale)),
        int(use_qk_l2norm_in_kernel),
        decay_mode,
        _f32_to_u32_bits(float(decay_lower_bound or 0.0)),
        int(dt_bias is not None),
        int(beta_sigmoid),
    )
    params_key = ("kda", *values)
    params = _MLX_BLOCK_STEP_PARAMS.get(params_key)
    if params is None:
        params = mx.array(values, dtype=mx.uint32)
        mx.eval(params)
        if len(_MLX_BLOCK_STEP_PARAMS) >= 64:
            _MLX_BLOCK_STEP_PARAMS.clear()
        _MLX_BLOCK_STEP_PARAMS[params_key] = params

    def io(t: Any | None) -> Any:
        if t is None:
            return mx.zeros((1,), dtype=kernel_dtype)
        return _to_kernel_io(t.astype(dtype), bitcast_bf16=bitcast, force_contiguous=bitcast)

    def fp32(t: Any | None) -> Any:
        return mx.zeros((1,), dtype=f32) if t is None else t.astype(f32)

    u, next_conv, next_state = kernel(
        inputs=[
            io(qkv),
            io(f),
            io(b),
            io(conv_state),
            io(conv_weight),
            io(conv_bias),
            fp32(decay_rate),
            fp32(dt_bias),
            fp32(state),
            params,
        ],
        grid=(_ceil_div(v_dim, 8) * 32, heads * 8, batch),
        threadgroup=(32, 8, 1),
        output_shapes=[(batch, heads, v_dim), (batch, conv_ch, conv_width - 1), state.shape],
        output_dtypes=[f32, kernel_dtype, f32],
    )
    if bitcast:
        next_conv = next_conv.view(dtype)
    u = mx.fast.rms_norm(u, None if norm_weight is None else norm_weight.astype(f32), norm_eps)
    out = u.reshape(batch, heads * v_dim)
    if gate is not None:
        out = out * mx.sigmoid(gate.astype(f32))
    out = out.astype(dtype)
    if cfg.check_faults:
        _check_mlx_finite((out, next_state), op)
    return out, next_conv, next_state
