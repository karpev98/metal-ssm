"""Mixed-dtype calls of the shims."""

from __future__ import annotations

import sys
from typing import Any


def as_dtype_of(ref: Any, *tensors: Any) -> tuple[Any, ...]:
    """``tensors`` in the dtype of ``ref``; ``None`` and non-PyTorch values pass through.

    The CUDA kernels these shims stand in for take weights and states in another dtype
    than the activations (fp32 parameters with half activations under ``torch.autocast``).
    The Metal ops want one dtype, so the shims cast to the dtype of the activations, as
    autocast does for the model's own layers.
    """
    torch = sys.modules.get("torch")
    if torch is None or not isinstance(ref, torch.Tensor):
        return tensors
    dtype = ref.dtype
    return tuple(
        t.to(dtype)
        if isinstance(t, torch.Tensor) and t.dtype != dtype and t.is_floating_point()
        else t
        for t in tensors
    )
