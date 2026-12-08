"""Constants of the fused RWKV-7 chunk kernels (``rwkv7_tc.metal``), shared by both backends."""

from __future__ import annotations

# 64-token chunks; K and V (D_STATE / HEAD_DIM) the kernels are built for.
CHUNK = 64
DIMS = (64, 128)
# Threadgroups in the persistent grid (each walks (chunk, head) items with its own scratch).
THREADGROUPS = 256
# The closed form divides by the cumulative in-chunk decay, which overflows fp32 when a
# chunk's summed log decay drops below about -88; below this bound the backends fall back.
MIN_LOG_DECAY = -80.0


def slot_floats(k_dim: int, v_dim: int) -> int:
    """fp32 scratch per threadgroup (the slot layout in ``rwkv7_tc.metal``)."""
    k_panels = 11 * CHUNK * k_dim  # A^, B^, K^, R^, gamma, dlog gamma, XG, dA^, dR^, dB^, dK^
    tiles = 4 * CHUNK * CHUNK  # M, A_ak, Q_rb, Q_rk (and their gradients)
    work = 3 * CHUNK * max(k_dim, v_dim) + 2 * CHUNK * v_dim  # X0..X2, v, dY
    return k_panels + tiles + work + k_dim * v_dim  # + G'
