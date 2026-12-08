"""fp32 matmul precision control for MLX native-matmul paths (TF32 vs. full fp32)."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from metal_ssm.config import get_config

__all__ = ["mlx_matmul", "mlx_matmul_uses_tf32", "split_tf32", "use_exact_fp32_matmul"]

# On GPUs with matrix accelerators (M5), MLX runs fp32 ``mx.matmul`` in TF32 by default
# (10-bit mantissa, ~1e-3 relative error). With ``fp32_matmul_precision="highest"`` and
# fp32 inputs, the native-matmul paths below use a 3-pass split ("3xTF32"): each operand
# is split into a TF32-exact high part and a residual, and hi*hi + hi*lo + lo*hi recovers
# ~fp32 accuracy while still running on the accelerated matmul. bf16/fp16 inputs always
# use one plain matmul: their own rounding error exceeds TF32's.

_TF32_HI_MASK = 0xFFFFE000  # keep sign, exponent and the top 10 mantissa bits
_mlx_tf32_probe: bool | None = None


def mlx_matmul_uses_tf32() -> bool:
    """Return ``True`` if MLX's GPU fp32 matmul rounds inputs to TF32 (probed once)."""
    global _mlx_tf32_probe
    if _mlx_tf32_probe is None:
        # Shapes match the 64-token chunk matmuls used below, so the probe hits the same
        # kernel family. 1 + 2**-20 is exact in fp32 but rounds to 1.0 in TF32.
        a = mx.full((8, 64, 64), 1.0 + 2.0**-20, dtype=mx.float32)
        eye = mx.broadcast_to(mx.eye(64, 128, dtype=mx.float32), (8, 64, 128))
        out = mx.matmul(a, eye)[..., :64]
        _mlx_tf32_probe = bool(mx.any(out != a).item())
    return _mlx_tf32_probe


def use_exact_fp32_matmul(orig_dtype: Any) -> bool:
    """Return ``True`` when native matmuls must use the 3-pass split for full fp32 accuracy."""
    return (
        orig_dtype == mx.float32
        and get_config().fp32_matmul_precision == "highest"
        and mlx_matmul_uses_tf32()
    )


def split_tf32(a: Any) -> tuple[Any, Any]:
    """Split fp32 ``a`` into a TF32-exact high part and the fp32 residual (``hi + lo == a``)."""
    hi_bits = mx.bitwise_and(mx.view(a, mx.uint32), mx.array(_TF32_HI_MASK, dtype=mx.uint32))
    hi = mx.view(hi_bits, mx.float32)
    return hi, a - hi


def _matmul_3xtf32(a: Any, b: Any) -> Any:
    a_hi, a_lo = split_tf32(a)
    b_hi, b_lo = split_tf32(b)
    return mx.matmul(a_hi, b_hi) + (mx.matmul(a_hi, b_lo) + mx.matmul(a_lo, b_hi))


def _sum_to_shape(g: Any, shape: tuple[int, ...]) -> Any:
    """Reduce a broadcast gradient back to an operand's shape."""
    extra = g.ndim - len(shape)
    if extra > 0:
        g = mx.sum(g, axis=tuple(range(extra)))
    axes = tuple(i for i, n in enumerate(shape) if n == 1 and g.shape[i] != 1)
    if axes:
        g = mx.sum(g, axis=axes, keepdims=True)
    return g


@mx.custom_function
def _exact_matmul(a: Any, b: Any) -> Any:
    return _matmul_3xtf32(a, b)


@_exact_matmul.vjp
def _exact_matmul_vjp(primals: Any, cotangent: Any, output: Any) -> tuple[Any, Any]:
    # ``view`` has no VJP, and the gradients should be fp32-exact too: both are again
    # 3xTF32 matmuls. Operands may broadcast in batch dims, so reduce back to their shapes.
    a, b = primals
    ga = _matmul_3xtf32(cotangent, mx.swapaxes(b, -1, -2))
    gb = _matmul_3xtf32(mx.swapaxes(a, -1, -2), cotangent)
    return _sum_to_shape(ga, tuple(a.shape)), _sum_to_shape(gb, tuple(b.shape))


def mlx_matmul(a: Any, b: Any, *, exact_fp32: bool) -> Any:
    """``mx.matmul`` on fp32 operands, optionally with the 3xTF32 split (see above).

    The exact variant is differentiable, and its gradients use the 3xTF32 split as well.
    """
    if not exact_fp32:
        return mx.matmul(a, b)
    return _exact_matmul(a, b)
