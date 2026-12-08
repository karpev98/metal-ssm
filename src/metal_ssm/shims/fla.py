"""Drop-in shim for upstream ``flash-linear-attention (fla) == 0.4.*`` Gated DeltaNet APIs."""

from __future__ import annotations

import importlib
import warnings
from typing import Any

__all__ = [
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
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
