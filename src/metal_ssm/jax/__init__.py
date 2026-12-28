"""Experimental: ``metal_ssm.ops`` for JAX arrays, run on the GPU through MLX.

``from metal_ssm.jax import ops`` gives the functions of :mod:`metal_ssm.ops` for JAX arrays,
usable under ``jit``, ``grad``, ``vmap`` and ``lax.scan``. Each call is a host callback into
the MLX backend: JAX itself keeps running on its own device (the CPU on a Mac), and every
call copies its inputs and outputs. This module may change in any release.
"""

from __future__ import annotations

try:
    import jax as _jax  # noqa: F401
    import mlx.core as _mx  # noqa: F401
except ImportError as exc:
    raise ImportError(
        'metal_ssm.jax needs JAX and MLX: run `pip install "metal-ssm[jax]"` '
        f"(import failed: {exc})."
    ) from exc

from metal_ssm.jax import ops

__all__ = ["ops"]
