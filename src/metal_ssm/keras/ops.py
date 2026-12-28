"""``metal_ssm.ops`` for Keras tensors, variables and symbolic ``KerasTensor`` inputs."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import keras
import numpy as np

from metal_ssm import ops as _ops

__all__ = [name for name in _ops.__all__ if name != "ActivationMode"]


def _to_array(x: Any) -> Any:
    if isinstance(x, (keras.Variable, np.ndarray)):
        return keras.ops.convert_to_tensor(x)
    return x


@keras.saving.register_keras_serializable(package="metal_ssm")
class MetalOp(keras.Operation):
    """Graph node that runs one ``metal_ssm.ops`` function in a functional Keras model."""

    def __init__(self, op_name: str, name: str | None = None) -> None:
        super().__init__(name=name)
        if op_name not in __all__:
            raise ValueError(f"Unknown metal_ssm operator {op_name!r}; expected one of {__all__}.")
        self.op_name = op_name

    def call(self, *args: Any, **kwargs: Any) -> Any:
        args, kwargs = keras.tree.map_structure(_to_array, (args, kwargs))
        return getattr(_ops, self.op_name)(*args, **kwargs)

    def get_config(self) -> dict[str, Any]:
        return {"op_name": self.op_name, "name": self.name}


def _wrap(op_name: str) -> Callable[..., Any]:
    fn = getattr(_ops, op_name)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if any(isinstance(x, keras.KerasTensor) for x in keras.tree.flatten((args, kwargs))):
            return MetalOp(op_name)(*args, **kwargs)
        args, kwargs = keras.tree.map_structure(_to_array, (args, kwargs))
        return fn(*args, **kwargs)

    return wrapper


for _name in __all__:
    globals()[_name] = _wrap(_name)
