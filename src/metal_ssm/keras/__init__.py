"""Keras 3 layers and operators on the Metal kernels, for the Keras MLX backend.

Select the backend before the first Keras import (``KERAS_BACKEND=mlx``), then::

    from metal_ssm.keras import Mamba2

``metal_ssm.keras.ops`` has the functions of :mod:`metal_ssm.ops`, extended to Keras
variables and to the symbolic tensors of functional models.
"""

from __future__ import annotations

_HINT = (
    "metal_ssm.keras needs Keras 3.16 or newer on the MLX backend: run "
    '`pip install "metal-ssm[keras]"` and set KERAS_BACKEND=mlx before Keras is imported.'
)

try:
    import keras as _keras
except ImportError as exc:
    raise ImportError(f"{_HINT} (importing keras failed: {exc})") from exc

if _keras.backend.backend() != "mlx":
    raise ImportError(f"{_HINT} The active backend is {_keras.backend.backend()!r}.")

from metal_ssm.keras import ops
from metal_ssm.keras.convert import load_hf_weights
from metal_ssm.keras.layers import (
    MLSTM,
    RWKV7,
    SLSTM,
    CausalConv1D,
    GatedDeltaNet,
    GatedRMSNorm,
    KimiDeltaAttention,
    Mamba,
    Mamba2,
)

__all__ = [
    "MLSTM",
    "RWKV7",
    "SLSTM",
    "CausalConv1D",
    "GatedDeltaNet",
    "GatedRMSNorm",
    "KimiDeltaAttention",
    "Mamba",
    "Mamba2",
    "load_hf_weights",
    "ops",
]
