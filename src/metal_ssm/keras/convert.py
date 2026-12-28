"""Copy pretrained PyTorch weights into the Keras layers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import keras
import mlx.core as mx
import numpy as np

from metal_ssm.keras import layers as _layers

__all__ = ["load_hf_weights"]


def _dense(*names: str, prefix: str = "") -> dict[str, str]:
    table = {}
    for name in names:
        table[f"{prefix}{name}.weight"] = f"{name}.kernel"
        table[f"{prefix}{name}.bias"] = f"{name}.bias"
    return table


_CONV = {"conv1d.weight": "conv_kernel", "conv1d.bias": "conv_bias"}
_SSM = {"A_log": "A_log", "D": "D"}

# Checkpoint name -> attribute of the layer. ``.kernel`` entries are transposed.
_TABLES: dict[type, dict[str, str]] = {
    _layers.Mamba: {
        **_dense("in_proj", "x_proj", "dt_proj", "out_proj"),
        "dt_proj.bias": "dt_bias",
        **_CONV,
        **_SSM,
    },
    _layers.Mamba2: {
        **_dense("in_proj", "out_proj"),
        "dt_bias": "dt_bias",
        "norm.weight": "norm_scale",
        **_CONV,
        **_SSM,
    },
    _layers.GatedDeltaNet: {
        **_dense("in_proj_qkvz", "in_proj_ba", "out_proj"),
        "dt_bias": "dt_bias",
        "A_log": "A_log",
        "norm.weight": "norm_scale",
        **_CONV,
    },
    _layers.KimiDeltaAttention: {
        **_dense("q_proj", "k_proj", "v_proj", "b_proj", "g_a_proj", "g_b_proj", "o_proj"),
        **_dense("f_a_proj", "f_b_proj", prefix="forget_gate."),
        "forget_gate.dt_bias": "dt_bias",
        "forget_gate.A_log": "A_log",
        "o_norm.weight": "norm_scale",
        **_CONV,
    },
    _layers.RWKV7: {
        **{name: name for name in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "k_k", "k_a", "r_k")},
        **_dense("r_proj", "k_proj", "v_proj", "o_proj"),
        **{
            f"{lora}.lora.{index}.{kind}": f"{lora}_{part}.{attr}"
            for lora in ("w_lora", "a_lora", "g_lora", "v_lora")
            for index, part in ((0, "down"), (2, "up"))
            for kind, attr in (("weight", "kernel"), ("bias", "bias"))
        },
        "g_norm.weight": "norm_scale",
        "g_norm.bias": "norm_bias",
    },
    _layers.MLSTM: {
        **_dense("q", "k", "v", "ogate_preact", "igate_preact", "fgate_preact", "out_proj"),
        "multihead_norm.weight": "norm_scale",
        "multihead_norm.bias": "norm_bias",
    },
}

# The weight whose first axis is the model width, to build a layer that is not built yet.
_WIDTH = {
    _layers.KimiDeltaAttention: "o_proj.weight",
    _layers.RWKV7: "o_proj.weight",
}


def _read_files(path: Path, prefix: str) -> dict[str, Any]:
    """The tensors under ``prefix`` of a ``.safetensors`` file or a model directory."""
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        if index.exists():
            names = json.loads(index.read_text())["weight_map"]
            files = sorted({path / f for name, f in names.items() if name.startswith(prefix)})
        else:
            files = sorted(path.glob("*.safetensors"))
    else:
        files = [path]
    if not files or not all(f.is_file() for f in files):
        raise FileNotFoundError(f"No safetensors weights for {prefix!r} in {path}.")
    tensors: dict[str, Any] = {}
    for file in files:  # MLX reads a tensor only when it is used
        loaded: Any = mx.load(str(file))
        tensors.update({k: v for k, v in loaded.items() if k.startswith(prefix)})
    return tensors


def _to_mlx(x: Any) -> mx.array:
    if isinstance(x, mx.array):
        return x
    if hasattr(x, "detach"):  # a torch tensor; numpy has no bf16
        x = x.detach().cpu().float().numpy()
    return mx.array(np.asarray(x))


def _variable(layer: Any, path: str) -> Any:
    for name in path.split("."):
        layer = getattr(layer, name, None)
    return layer


def load_hf_weights(layer: Any, weights: Any, prefix: str = "") -> Any:
    """Copy the weights of a PyTorch mixer into ``layer`` and return the layer.

    Args:
        layer: a mixer of :mod:`metal_ssm.keras`, created with the sizes of the checkpoint.
            It is built here if needed.
        weights: a state dict (PyTorch, MLX or NumPy arrays), a ``.safetensors`` file, or a
            local model directory in the Hugging Face layout.
        prefix: the mixer's name in the model, e.g. ``"backbone.layers.0.mixer."``.

    The names are those of the ``transformers`` mixers Mamba, Mamba-2, Qwen3-Next, Kimi Linear
    (and GLM-5-Next) and xLSTM, and of the ``fla`` RWKV-7 layer. Every weight has to match:
    a missing, unknown or wrongly shaped one raises, and leaves the layer as it was.
    """
    kind = next((cls for cls in _TABLES if isinstance(layer, cls)), None)
    if kind is None:
        supported = ", ".join(sorted(cls.__name__ for cls in _TABLES))
        raise TypeError(f"No weight names for {type(layer).__name__}; expected one of {supported}.")
    if prefix and not prefix.endswith("."):
        prefix += "."
    if not isinstance(weights, Mapping):
        weights = _read_files(Path(weights), prefix)
    found = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
    if not found:
        raise ValueError(f"The checkpoint has no weights that start with {prefix!r}.")
    if kind is _layers.RWKV7 and "x_x" in found:  # version 1 of the fla checkpoints
        stacked = _to_mlx(found.pop("x_x"))
        found.update({f"x_{c}": stacked[i] for i, c in enumerate("rwkvag")})

    if not layer.built:
        width = _WIDTH.get(kind, "out_proj.weight")
        if width not in found:
            raise ValueError(f"The checkpoint has no {prefix}{width}.")
        layer.build((None, None, int(found[width].shape[0])))

    pairs, missing = [], []
    for name, path in _TABLES[kind].items():
        variable = _variable(layer, path)
        if variable is None:  # e.g. a bias that this layer was created without
            continue
        if name not in found:
            missing.append(prefix + name)
            continue
        value = _to_mlx(found.pop(name))
        if path.endswith(".kernel"):
            value = value.T
        target = tuple(variable.shape)
        squeezed = tuple(d for d in value.shape if d != 1)
        if squeezed != tuple(d for d in target if d != 1):
            raise ValueError(
                f"{prefix}{name} does not fit {type(layer).__name__}: the checkpoint gives "
                f"{tuple(value.shape)} and the layer has {target}."
            )
        pairs.append((variable, value.reshape(target)))
    if missing or found:
        raise ValueError(
            f"The checkpoint does not match {type(layer).__name__}. Missing: {missing or 'none'}. "
            f"Not used: {sorted(prefix + k for k in found) or 'none'}."
        )
    for variable, value in pairs:
        variable.assign(keras.ops.cast(value, variable.dtype))
    return layer
