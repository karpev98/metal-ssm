"""Grid policy of the ``mamba2_recompute_bwd`` kernel, shared by both backends."""

from __future__ import annotations

# The kernel runs one threadgroup per (chunk, group, batch row), which walks the heads of
# its group one after another.  A long batch has enough chunks to fill the GPU, but a
# short one leaves most of it idle.  Below MIN_THREADGROUPS threadgroups the heads of a
# group are therefore split over several threadgroups (``params[18]``), which then add
# dB / dC atomically.  M1 Pro, MLX bf16, ngroups = 1, forward+backward:
#   32 heads x 64x64:   64 tokens 11.1 -> 1.3 ms, 512: 13.2 -> 5.0 ms, 1024: 14.3 -> 9.8 ms
#   80 heads x 64x64:   64 tokens 26.3 -> 2.3 ms, 512: 31.3 -> 11.7 ms
#   16 heads x 128x128: 64 tokens 14.3 -> 1.9 ms, 512: 17.2 -> 6.5 ms
# From 64 threadgroups on (2K tokens at batch 1) the M1 Pro GPU is full and splitting
# further only adds atomics (about +5% at 256), so longer batches keep the old grid.
MIN_THREADGROUPS = 64


def heads_per_threadgroup(
    num_chunks: int, ngroups: int, batch: int, heads_per_group: int
) -> tuple[int, int]:
    """Return ``(heads_per_tg, threadgroups_per_group)`` for the backward grid.

    ``heads_per_tg == 0`` keeps the whole group on one threadgroup (no atomics).
    """
    base = max(num_chunks * ngroups * batch, 1)
    if heads_per_group <= 1 or base >= MIN_THREADGROUPS:
        return 0, 1
    want = min(heads_per_group, -(-MIN_THREADGROUPS // base))
    heads_per_tg = -(-heads_per_group // want)
    return heads_per_tg, -(-heads_per_group // heads_per_tg)
