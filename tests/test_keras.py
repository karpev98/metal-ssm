"""Keras layers and operators on the Keras MLX backend."""

from __future__ import annotations

import importlib.util
import os
from typing import Any

import numpy as np
import pytest
from conftest import has_mlx

if importlib.util.find_spec("keras") is None or importlib.util.find_spec("keras_mlx") is None:
    pytest.skip("Keras with its MLX backend is not installed", allow_module_level=True)
if not has_mlx():
    pytest.skip("needs MLX with a Metal GPU", allow_module_level=True)

# Keras reads the backend once, on its first import.
os.environ.setdefault("KERAS_BACKEND", "mlx")
import keras

if keras.backend.backend() != "mlx":
    pytest.skip("KERAS_BACKEND is not mlx", allow_module_level=True)

import mlx.core as mx

import metal_ssm
from metal_ssm import keras as mk

D_MODEL = 64
LAYERS: dict[str, Any] = {
    "conv": lambda **kw: mk.CausalConv1D(**kw),
    "mamba": lambda **kw: mk.Mamba(**kw),
    "mamba2": lambda **kw: mk.Mamba2(d_state=32, head_dim=32, n_groups=2, **kw),
    "gdn": lambda **kw: mk.GatedDeltaNet(2, 32, value_dim=16, num_value_heads=4, **kw),
}
all_layers = pytest.mark.parametrize("kind", LAYERS)
mixers = pytest.mark.parametrize("kind", ["mamba", "mamba2", "gdn"])


def _x(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def _np(x: Any) -> np.ndarray:
    return np.asarray(keras.ops.convert_to_numpy(keras.ops.cast(x, "float32")))


# --- agreement with the Hugging Face mixers ------------------------------------------------


def _hf_mixer(kind: str) -> Any:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if kind == "mamba":
        from transformers.models.mamba.modeling_mamba import MambaConfig, MambaMixer

        return MambaMixer(MambaConfig(hidden_size=D_MODEL, state_size=16), 0)
    if kind == "mamba2":
        from transformers.models.mamba2.modeling_mamba2 import Mamba2Config, Mamba2Mixer

        cfg = Mamba2Config(
            hidden_size=D_MODEL, state_size=32, head_dim=32, num_heads=4, expand=2, n_groups=2
        )
        return Mamba2Mixer(cfg, 0)
    from transformers.models.qwen3_next.modeling_qwen3_next import (
        Qwen3NextConfig,
        Qwen3NextGatedDeltaNet,
    )

    cfg = Qwen3NextConfig(
        hidden_size=D_MODEL,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=16,
        linear_num_value_heads=4,
    )
    return Qwen3NextGatedDeltaNet(cfg, 0)


def _copy_weights(layer: Any, sd: dict[str, np.ndarray]) -> None:
    used = set()

    def take(name: str) -> np.ndarray:
        used.add(name)
        return sd[name]

    for name in ("in_proj", "x_proj", "dt_proj", "out_proj", "in_proj_qkvz", "in_proj_ba"):
        dense = getattr(layer, name, None)
        if dense is not None:
            dense.kernel.assign(take(f"{name}.weight").T)
    layer.conv_kernel.assign(take("conv1d.weight")[:, 0])
    if layer.conv_bias is not None:
        layer.conv_bias.assign(take("conv1d.bias"))
    layer.dt_bias.assign(take("dt_bias" if "dt_bias" in sd else "dt_proj.bias"))
    layer.A_log.assign(take("A_log"))
    if "D" in sd:
        layer.D.assign(take("D"))
    if "norm.weight" in sd:
        layer.norm_scale.assign(take("norm.weight"))
    assert used == set(sd), "a Hugging Face weight was not copied"


@mixers
def test_forward_and_gradients_match_hugging_face(kind: str) -> None:
    hf = _hf_mixer(kind)
    import torch

    # The configs leave some parameters uninitialized outside a full model.
    rng = np.random.default_rng(1)
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if name.endswith("proj.weight") or name.startswith(("in_proj", "conv1d")):
                p.copy_(torch.from_numpy(rng.standard_normal(p.shape).astype("f") * 0.1))
            elif name == "norm.weight":
                p.copy_(torch.from_numpy(rng.uniform(0.5, 1.5, p.shape).astype("f")))
    sd = {k: v.detach().numpy() for k, v in hf.state_dict().items()}

    x = _x(2, 70, D_MODEL)
    layer = LAYERS[kind](epsilon=hf.norm.variance_epsilon) if kind != "mamba" else LAYERS[kind]()
    layer.build(x.shape)
    _copy_weights(layer, sd)

    xt = torch.from_numpy(x).requires_grad_()
    forward = (
        hf.forward if kind == "gdn" else (hf.slow_forward if kind == "mamba" else hf.torch_forward)
    )
    want = forward(xt)
    want.square().sum().backward()
    np.testing.assert_allclose(_np(layer(x)), want.detach().numpy(), rtol=1e-3, atol=2e-4)

    def loss(xi: Any, weights: list[Any]) -> Any:
        out, _ = layer.stateless_call(weights, [], xi)
        return keras.ops.sum(keras.ops.square(out))

    gx, gw = mx.grad(loss, argnums=(0, 1))(mx.array(x), [v.value for v in layer.weights])
    grads = {v.path.removeprefix(f"{layer.name}/"): _np(g) for v, g in zip(layer.weights, gw)}
    params = dict(hf.named_parameters())
    checks = {
        "conv_kernel": params["conv1d.weight"].grad[:, 0],
        "A_log": params["A_log"].grad,
        "out_proj/kernel": params["out_proj.weight"].grad.T,
        "dt_bias": params["dt_bias" if "dt_bias" in params else "dt_proj.bias"].grad,
    }
    if "norm.weight" in params:
        checks["norm_scale"] = params["norm.weight"].grad
    for name, g in {**checks, "input": xt.grad}.items():
        got = _np(gx) if name == "input" else grads[name]
        ref = g.numpy()
        assert np.abs(got - ref).max() <= 2e-3 * np.abs(ref).max() + 1e-5, name


# --- state, decoding, masks ----------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float32", "mixed_bfloat16", "mixed_float16"])
@all_layers
def test_split_sequence_and_step_match_full_sequence(kind: str, dtype: str) -> None:
    layer = LAYERS[kind](dtype=dtype)
    x = _x(2, 20, D_MODEL)
    full = layer(x)
    assert keras.backend.standardize_dtype(full.dtype) == layer.compute_dtype
    tol = 1e-4 if dtype == "float32" else 5e-2
    scale = np.abs(_np(full)).max()

    head, state = layer(x[:, :12], return_state=True)
    tail, _ = layer(x[:, 12:], initial_state=state, return_state=True)
    split = np.concatenate([_np(head), _np(tail)], axis=1)
    np.testing.assert_allclose(split, _np(full), atol=tol * scale)

    state = layer.get_initial_state(2)
    steps = []
    for t in range(x.shape[1]):
        # Both accepted input ranks.
        y, state = layer.step(x[:, t] if t % 2 else x[:, t : t + 1], state)
        assert len(y.shape) == (2 if t % 2 else 3)
        steps.append(_np(y).reshape(2, 1, -1))
    np.testing.assert_allclose(np.concatenate(steps, axis=1), _np(full), atol=tol * scale)


@all_layers
def test_gradient_reaches_the_initial_state(kind: str) -> None:
    layer = LAYERS[kind]()
    x = mx.array(_x(2, 8, D_MODEL))
    _, state = layer(x, return_state=True)

    def loss(s: Any) -> Any:
        return mx.sum(mx.square(layer(x, initial_state=s)))

    for g in keras.tree.flatten(mx.grad(loss)(state)):
        assert np.isfinite(_np(g)).all() and np.abs(_np(g)).max() > 0


@all_layers
def test_right_padding_does_not_change_valid_outputs(kind: str) -> None:
    layer = LAYERS[kind]()
    x = _x(2, 16, D_MODEL)
    mask = np.arange(16)[None] < np.array([[16], [9]])
    out = _np(layer(x, mask=mask))
    np.testing.assert_allclose(out[1, :9], _np(layer(x[1:, :9]))[0], atol=1e-4)


@all_layers
def test_embedding_mask_is_used_with_and_without_a_state(kind: str) -> None:
    ids = np.array([[0, 0, 3, 4, 5, 6]])  # left padding
    emb = keras.layers.Embedding(8, D_MODEL, mask_zero=True, embeddings_initializer="ones")
    layer = LAYERS[kind]()
    want = _np(layer(_np(emb(ids)), mask=ids != 0))
    np.testing.assert_allclose(_np(layer(emb(ids))), want, atol=1e-5)
    got = layer(emb(ids), initial_state=layer.get_initial_state(1))
    np.testing.assert_allclose(_np(got), want, atol=1e-5)


# --- Keras integration ---------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float32", "mixed_bfloat16"])
@mixers
def test_fit_save_and_reload(kind: str, dtype: str, tmp_path: Any) -> None:
    keras.utils.set_random_seed(0)
    inputs = keras.Input((None,), dtype="int32")
    h = keras.layers.Embedding(16, D_MODEL)(inputs)
    h = h + LAYERS[kind](dtype=dtype)(mk.GatedRMSNorm(dtype=dtype)(h))
    model = keras.Model(inputs, keras.layers.Dense(16, dtype="float32")(h))
    assert model.output_shape == (None, None, 16)
    model.compile(
        optimizer=keras.optimizers.Adam(3e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        jit_compile=True,
    )
    ids = np.random.default_rng(0).integers(0, 16, (32, 33))
    ids[:, 1:] = (ids[:, :1] + 3 * np.arange(1, 33)) % 16
    metal_ssm.reset_dispatch_telemetry()
    with metal_ssm.override_config(profile_dispatch=True):
        losses = model.fit(ids[:, :-1], ids[:, 1:], batch_size=8, epochs=8, verbose=0).history[
            "loss"
        ]
    assert metal_ssm.get_dispatch_telemetry(), "the Metal kernels did not run"
    assert losses[-1] < 0.5 * losses[0]

    path = tmp_path / "model.keras"
    model.save(path)
    loaded = keras.models.load_model(path)
    np.testing.assert_array_equal(
        loaded.predict(ids[:4], verbose=0), model.predict(ids[:4], verbose=0)
    )


@all_layers
def test_config_round_trip_and_symbolic_state(kind: str) -> None:
    layer = LAYERS[kind](name="mixer")
    clone = type(layer).from_config(layer.get_config())
    assert clone.get_config() == layer.get_config()

    x = keras.Input((None, D_MODEL))
    y, state = clone(x, return_state=True)
    assert y.shape == (None, None, D_MODEL)
    real = clone.get_initial_state(3)
    for sym, arr in zip(keras.tree.flatten(state), keras.tree.flatten(real)):
        assert sym.shape == (None, *arr.shape[1:])


def test_step_works_under_mx_compile() -> None:
    for make in LAYERS.values():
        layer = make()
        layer.build((None, None, D_MODEL))
        x, state = mx.array(_x(2, D_MODEL)), layer.get_initial_state(2)
        want, _ = layer.step(x, state)
        got, _ = mx.compile(layer.step)(x, state)
        np.testing.assert_allclose(_np(got), _np(want), atol=1e-5)


def test_ops_in_a_functional_model(tmp_path: Any) -> None:
    q, v = keras.Input((None, 2, 32)), keras.Input((None, 2, 16))
    g = keras.Input((None, 2))
    out, state = mk.ops.gated_deltanet(
        q, q, v, -keras.ops.softplus(g), keras.ops.sigmoid(g), return_final_state=True
    )
    assert out.shape == (None, None, 2, 16) and state.shape == (None, 2, 32, 16)
    model = keras.Model([q, v, g], [out, state])
    data = [_x(2, 70, 2, 32) * 0.1, _x(2, 70, 2, 16), _x(2, 70, 2)]
    want = mk.ops.gated_deltanet(
        data[0],
        data[0],
        keras.Variable(data[1]),
        -keras.ops.softplus(data[2]),
        keras.ops.sigmoid(data[2]),
        return_final_state=True,
    )
    model.save(tmp_path / "ops.keras")
    for m in (model, keras.models.load_model(tmp_path / "ops.keras")):
        for a, b in zip(m(data), want):
            np.testing.assert_allclose(_np(a), _np(b), atol=1e-5)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="width"):
        mk.CausalConv1D(kernel_size=5)
    with pytest.raises(ValueError, match="head_dim"):
        mk.Mamba2(head_dim=48).build((None, None, D_MODEL))
    with pytest.raises(ValueError, match="multiple"):
        mk.GatedDeltaNet(4, 32, num_value_heads=6)
    with pytest.raises(ValueError, match="built"):
        mk.Mamba().step(_x(1, D_MODEL), None)
