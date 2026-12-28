"""Drop-in shim for upstream ``flash-linear-attention (fla) == 0.4.*`` Gated DeltaNet and RWKV-6 APIs."""

from __future__ import annotations

import importlib
import warnings
from typing import Any

from metal_ssm.shims._dtypes import as_dtype_of

__all__ = [
    "chunk_gated_delta_rule",
    "chunk_kimi_delta_attention",
    "chunk_rwkv6",
    "fused_recurrent_gated_delta_rule",
    "fused_recurrent_rwkv6",
]


def _transpose_4d_head_first(t: Any) -> Any:
    if type(t).__module__.startswith("torch"):
        return t.transpose(1, 2).contiguous()
    mx = importlib.import_module("mlx.core")
    return mx.contiguous(mx.transpose(t, (0, 2, 1, 3)))


def _transpose_3d_head_first(t: Any) -> Any:
    if type(t).__module__.startswith("torch"):
        return t.transpose(1, 2).contiguous()
    mx = importlib.import_module("mlx.core")
    return mx.contiguous(mx.transpose(t, (0, 2, 1)))


def chunk_gated_delta_rule(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    scale: float | None = None,
    initial_state: Any = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Any = None,
    chunk_size: int = 64,
    head_first: bool = False,
) -> tuple[Any, Any]:
    """Drop-in replacement for ``fla.ops.gated_delta_rule.chunk_gated_delta_rule``."""
    ops = importlib.import_module("metal_ssm.ops")

    if head_first:
        warnings.warn(
            "head_first=True is deprecated in chunk_gated_delta_rule; "
            "pass head-last (B, T, H, D) tensors instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        q = _transpose_4d_head_first(q)
        k = _transpose_4d_head_first(k)
        v = _transpose_4d_head_first(v)
        g = _transpose_3d_head_first(g)
        beta = _transpose_3d_head_first(beta)

    k, v, g, beta, initial_state = as_dtype_of(q, k, v, g, beta, initial_state)
    res = ops.gated_deltanet(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        return_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
    )

    if output_final_state:
        out, final_state = res
    else:
        out = res
        final_state = None

    if head_first:
        out = _transpose_4d_head_first(out)

    return out, final_state


def chunk_kimi_delta_attention(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Any, Any]:
    """Stand-in for the ``chunk_kimi_delta_attention`` of the ``transformers`` models.

    The decay ``g`` has one value per head and channel, ``(B, T, H, K)``.  The state is fp32.
    """
    ops = importlib.import_module("metal_ssm.ops")
    out, state = ops.kimi_delta_attention(
        query,
        key,
        value,
        g,
        beta,
        initial_state=initial_state,
        return_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    return out, (state if output_final_state else None)


def fused_recurrent_gated_delta_rule(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any = None,
    scale: float | None = None,
    initial_state: Any = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Any = None,
    head_first: bool = False,
) -> tuple[Any, Any]:
    """Drop-in replacement for ``fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule``."""
    ops = importlib.import_module("metal_ssm.ops")

    if head_first:
        warnings.warn(
            "head_first=True is deprecated in fused_recurrent_gated_delta_rule; "
            "pass head-last (B, T, H, D) tensors instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        q = _transpose_4d_head_first(q)
        k = _transpose_4d_head_first(k)
        v = _transpose_4d_head_first(v)
        g = _transpose_3d_head_first(g)
        if beta is not None:
            beta = _transpose_3d_head_first(beta)

    if beta is None:
        if hasattr(g, "new_ones"):
            beta = g.new_ones(g.shape)
        else:
            mx = importlib.import_module("mlx.core")
            beta = mx.ones(g.shape, dtype=g.dtype)

    seq_len = int(q.shape[1])
    if seq_len == 1 and cu_seqlens is None and initial_state is not None:
        q_step = q[:, 0]
        k_step = k[:, 0]
        v_step = v[:, 0]
        g_step = g[:, 0]
        beta_step = beta[:, 0]
        k_step, v_step, g_step, beta_step, initial_state = as_dtype_of(
            q_step, k_step, v_step, g_step, beta_step, initial_state
        )
        out_step, next_state = ops.gated_deltanet_step(
            q_step,
            k_step,
            v_step,
            g_step,
            beta_step,
            initial_state,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        out = out_step.unsqueeze(1) if hasattr(out_step, "unsqueeze") else out_step[:, None]
        if head_first:
            out = _transpose_4d_head_first(out)
        return out, (next_state if output_final_state else None)

    return (
        chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
            chunk_size=64,
            head_first=False,
        )
        if not head_first
        else _finish_head_first_recurrent(
            ops,
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
        )
    )


def _finish_head_first_recurrent(
    ops: Any,
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    scale: float | None,
    initial_state: Any,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    cu_seqlens: Any,
) -> tuple[Any, Any]:
    k, v, g, beta, initial_state = as_dtype_of(q, k, v, g, beta, initial_state)
    res = ops.gated_deltanet(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        return_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        chunk_size=64,
        cu_seqlens=cu_seqlens,
    )
    if output_final_state:
        out, final_state = res
    else:
        out, final_state = res, None
    return _transpose_4d_head_first(out), final_state


def _rwkv6(
    name: str,
    r: Any,
    k: Any,
    v: Any,
    w: Any,
    u: Any,
    scale: float | None,
    initial_state: Any,
    output_final_state: bool,
    cu_seqlens: Any,
    head_first: bool,
) -> tuple[Any, Any]:
    ops = importlib.import_module("metal_ssm.ops")
    if head_first:
        warnings.warn(
            f"head_first=True is deprecated in {name}; pass head-last (B, T, H, D) tensors instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        r, k, v, w = (_transpose_4d_head_first(t) for t in (r, k, v, w))
    res = ops.rwkv6(
        r,
        w,
        k,
        v,
        u,
        scale=scale,
        initial_state=initial_state,
        return_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    out, final_state = res if output_final_state else (res, None)
    if head_first:
        out = _transpose_4d_head_first(out)
    return out, final_state


def chunk_rwkv6(
    r: Any,
    k: Any,
    v: Any,
    w: Any,
    u: Any,
    scale: float | None = None,
    initial_state: Any = None,
    output_final_state: bool = False,
    cu_seqlens: Any = None,
    cu_seqlens_cpu: Any = None,
    head_first: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Drop-in replacement for ``fla.ops.rwkv6.chunk_rwkv6`` (``w`` is the log decay).

    ``cu_seqlens_cpu`` and ``chunk_size`` are accepted and ignored.
    """
    del cu_seqlens_cpu, kwargs
    return _rwkv6(
        "chunk_rwkv6",
        r,
        k,
        v,
        w,
        u,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        head_first,
    )


def fused_recurrent_rwkv6(
    r: Any,
    k: Any,
    v: Any,
    w: Any,
    u: Any,
    scale: float | None = None,
    initial_state: Any = None,
    output_final_state: bool = False,
    reverse: bool = False,
    cu_seqlens: Any = None,
    head_first: bool = False,
) -> tuple[Any, Any]:
    """Drop-in replacement for ``fla.ops.rwkv6.fused_recurrent_rwkv6`` (``reverse=False`` only)."""
    if reverse:
        from metal_ssm.exceptions import UnsupportedConfigurationError

        raise UnsupportedConfigurationError(
            "fused_recurrent_rwkv6(reverse=True) is not supported.",
            op="rwkv6",
            reason="reverse",
        )
    return _rwkv6(
        "fused_recurrent_rwkv6",
        r,
        k,
        v,
        w,
        u,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        head_first,
    )
