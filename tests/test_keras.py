"""Keras layers and operators on the Keras MLX backend."""

from __future__ import annotations

import importlib.util
import json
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
    "mamba2_norm_groups": lambda **kw: mk.Mamba2(
        d_state=32, head_dim=32, n_groups=2, norm_groups=2, **kw
    ),
    "gdn": lambda **kw: mk.GatedDeltaNet(2, 32, value_dim=16, num_value_heads=4, **kw),
    "kimi": lambda **kw: mk.KimiDeltaAttention(2, 32, **kw),
    "kimi_bounded": lambda **kw: mk.KimiDeltaAttention(2, 32, decay_lower_bound=-0.5, **kw),
    "rwkv7": lambda **kw: mk.RWKV7(32, **kw),
    "mlstm": lambda **kw: mk.MLSTM(4, **kw),
    "slstm": lambda **kw: mk.SLSTM(4, **kw),
}
all_layers = pytest.mark.parametrize("kind", LAYERS)
mixers = pytest.mark.parametrize("kind", [k for k in LAYERS if k != "conv"])
packable = pytest.mark.parametrize("kind", ["conv", "mamba2", "gdn", "rwkv7"])


def _x(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def _np(x: Any) -> np.ndarray:
    return np.asarray(keras.ops.convert_to_numpy(keras.ops.cast(x, "float32")))


# On M5 MLX's own fp32 matmul, which the dense projections of the layers use, runs in TF32
# unless MLX_ENABLE_TF32=0 is set. Its rounding depends on the shapes, so two ways to compute
# the same thing agree to about 1e-3 of the largest entry there. Gradients can amplify that: the
# RWKV-7 input gradient of these tests does by about 40. Run with MLX_ENABLE_TF32=0 for the
# strict tolerances on M5.
TF32 = (
    metal_ssm.get_device_info().detected_tier == "TIER_M5"
    and os.environ.get("MLX_ENABLE_TF32", "1") != "0"
)


def _close(got: Any, want: Any, atol: float, rtol: float = 1e-7) -> None:
    got, want = np.asarray(got), np.asarray(want)
    if TF32:
        atol = max(atol, 5e-3 * float(np.abs(want).max()))
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)


def _layer(kind: str, **kw: Any) -> Any:
    """A built layer whose zero-initialized kernels are random, so that every path counts."""
    layer = LAYERS[kind](**kw)
    layer.build((None, None, D_MODEL))
    rng = np.random.default_rng(7)
    for v in layer.weights:
        if len(v.shape) > 1 and not _np(v).any():
            v.assign(rng.standard_normal(v.shape).astype("f") * 0.1)
    return layer


# --- agreement with the PyTorch mixers -----------------------------------------------------

HF_KINDS = [k for k in LAYERS if k not in ("conv", "slstm", "mamba2_norm_groups")]


def _torch_mixer(kind: str) -> tuple[Any, Any]:
    """The PyTorch reference and its forward function."""
    pytest.importorskip("torch")
    if kind == "rwkv7":
        from metal_ssm.models.rwkv7 import RWKV7Attention

        m = RWKV7Attention(hidden_size=D_MODEL, head_dim=32, layer_idx=0, num_hidden_layers=1)
        return m, lambda x: m(x)[0]
    pytest.importorskip("transformers")
    if kind == "mamba":
        from transformers.models.mamba.modeling_mamba import MambaConfig, MambaMixer

        m = MambaMixer(MambaConfig(hidden_size=D_MODEL, state_size=16), 0)
        return m, getattr(m, "slow_forward", m.forward)  # gone in transformers 5
    if kind == "mamba2":
        from transformers.models.mamba2.modeling_mamba2 import Mamba2Config, Mamba2Mixer

        cfg = Mamba2Config(
            hidden_size=D_MODEL, state_size=32, head_dim=32, num_heads=4, expand=2, n_groups=2
        )
        m = Mamba2Mixer(cfg, 0)
        return m, getattr(m, "torch_forward", m.forward)
    if kind == "mlstm":
        from transformers.models.xlstm.modeling_xlstm import xLSTMConfig, xLSTMLayer

        # One chunk or more takes a path that raises in transformers 4.57.
        m = xLSTMLayer(xLSTMConfig(hidden_size=D_MODEL, num_heads=4, chunk_size=256))
        return m, lambda x: m(x)[0]
    if kind.startswith("kimi"):
        name, cls = "kimi_linear", "KimiLinear"
        kw: dict[str, Any] = {}
        if kind == "kimi_bounded":
            name, cls, kw = "glm5_next", "Glm5NextText", {"linear_lower_bound": -0.5}
        mod = pytest.importorskip(f"transformers.models.{name}.modeling_{name}")
        cfg = getattr(mod, f"{cls}Config")(
            hidden_size=D_MODEL, linear_num_heads=2, linear_head_dim=32, **kw
        )
        attention = "DeltaAttention" if kind == "kimi" else "LinearAttention"
        m = getattr(mod, cls + attention)(cfg, 0)
        return m, m.forward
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
    m = Qwen3NextGatedDeltaNet(cfg, 0)
    return m, m.forward


def _randomize(module: Any) -> None:
    # The configs leave some parameters uninitialized outside a full model.
    import torch

    rng = np.random.default_rng(1)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if "norm" in name:
                value = rng.uniform(0.5, 1.5, p.shape)
            elif name.endswith("A_log"):
                value = rng.uniform(0.0, 1.0, p.shape)
            elif name.endswith(("dt_bias", "dt_proj.bias")):
                value = rng.uniform(-4.0, 0.0, p.shape)
            elif name.endswith(".weight"):
                value = rng.standard_normal(p.shape) * 0.1
            else:
                continue
            p.copy_(torch.from_numpy(np.asarray(value, np.float32)))


def _compare(layer: Any, forward: Any, checks: dict[str, Any]) -> None:
    """Outputs, and the gradients of the input and of ``checks`` (path: torch gradient)."""
    import torch

    x = _x(2, 70, D_MODEL)
    xt = torch.from_numpy(x).requires_grad_()
    want = forward(xt)
    want.square().sum().backward()
    _close(_np(layer(x)), want.detach().numpy(), rtol=1e-3, atol=2e-4)

    def loss(xi: Any, weights: list[Any]) -> Any:
        out, _ = layer.stateless_call(weights, [], xi)
        return keras.ops.sum(keras.ops.square(out))

    gx, gw = mx.grad(loss, argnums=(0, 1))(mx.array(x), [v.value for v in layer.weights])
    grads = {v.path.removeprefix(f"{layer.name}/"): _np(g) for v, g in zip(layer.weights, gw)}
    assert set(checks) == set(grads)
    grads["input"] = _np(gx)
    for name, get in {**checks, "input": lambda: xt.grad}.items():
        ref = get().numpy()
        got = grads[name].reshape(ref.shape)
        assert np.abs(got - ref).max() <= (3e-2 if TF32 else 3e-3) * np.abs(ref).max() + 1e-5, name


@pytest.mark.parametrize("kind", HF_KINDS)
def test_forward_and_gradients_match_pytorch(kind: str) -> None:
    from metal_ssm.keras.convert import _TABLES

    module, forward = _torch_mixer(kind)
    _randomize(module)
    norm = getattr(module, "norm", None) or getattr(module, "o_norm", None)
    kwargs = {} if norm is None else {"epsilon": norm.variance_epsilon}
    if kind == "mamba2" and hasattr(norm, "group_size"):  # transformers 5
        kwargs["norm_groups"] = 128 // norm.group_size
    layer = LAYERS[kind](**kwargs)
    # The layer is built from the checkpoint; the prefix is that of the mixer in a model.
    state = {f"layers.0.mixer.{k}": v for k, v in module.state_dict().items()}
    assert mk.load_hf_weights(layer, state, prefix="layers.0.mixer") is layer

    params = dict(module.named_parameters())
    checks = {}
    for name, path in _TABLES[type(layer)].items():
        if name in params:
            transpose = path.endswith(".kernel")
            checks[path.replace(".", "/")] = lambda p=params[name], t=transpose: (
                p.grad.T if t else p.grad
            )
    _compare(layer, forward, checks)


def test_slstm_matches_the_xlstm_package() -> None:
    pytest.importorskip("xlstm")
    import torch
    from xlstm.blocks.slstm.layer import sLSTMLayer, sLSTMLayerConfig

    module = sLSTMLayer(sLSTMLayerConfig(embedding_dim=D_MODEL, num_heads=4, backend="vanilla"))
    module.reset_parameters()
    layer = LAYERS["slstm"]()
    layer.build((None, None, D_MODEL))
    cell = module.slstm_cell

    def gate_bias(t: Any) -> Any:
        return t.reshape(4, 4, 16)

    np.testing.assert_allclose(_np(layer.gate_bias), gate_bias(cell._bias_.detach()), atol=1e-5)
    rng = np.random.default_rng(1)
    with torch.no_grad():
        for p in (cell._recurrent_kernel_, module.group_norm.weight):
            p.copy_(torch.from_numpy(rng.standard_normal(p.shape).astype("f") * 0.1))
    conv = module.conv1d.conv
    # The package feeds its forget gate's weights to the cell's input gate and vice versa.
    gates = [module.fgate, module.igate, module.zgate, module.ogate]

    def recurrent(t: Any) -> Any:  # (H, gate * out, in)
        return t.reshape(4, 4, 16, 16).transpose(0, 1)

    layer.gate_kernel.assign(np.stack([g.weight.detach().numpy() for g in gates]))
    layer.recurrent_kernel.assign(recurrent(cell._recurrent_kernel_.detach()).numpy())
    layer.conv_kernel.assign(conv.weight.detach().numpy()[:, 0])
    layer.conv_bias.assign(conv.bias.detach().numpy())
    layer.norm_scale.assign(1 + module.group_norm.weight.detach().numpy())
    _compare(
        layer,
        module,
        {
            "gate_kernel": lambda: torch.stack([g.weight.grad for g in gates]),
            "recurrent_kernel": lambda: recurrent(cell._recurrent_kernel_.grad),
            "gate_bias": lambda: gate_bias(cell._bias_.grad),
            "conv_kernel": lambda: conv.weight.grad[:, 0],
            "conv_bias": lambda: conv.bias.grad,
            "norm_scale": lambda: module.group_norm.weight.grad,
        },
    )


def test_rwkv7_later_layer_matches_pytorch() -> None:
    torch = pytest.importorskip("torch")
    from metal_ssm.models.rwkv7 import RWKV7Attention

    module = RWKV7Attention(hidden_size=D_MODEL, head_dim=32, layer_idx=1, num_hidden_layers=3)
    layer = mk.RWKV7(32, layer_index=1, num_layers=3)
    layer.build((None, None, D_MODEL))
    # The deterministic part of the initialization is that of the reference.
    for name in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "k_k", "k_a", "r_k"):
        want = getattr(module, name).detach().numpy()
        np.testing.assert_allclose(_np(getattr(layer, name)).reshape(want.shape), want, atol=1e-5)
    for name in ("w_lora", "a_lora", "v_lora"):
        want = getattr(module, name).lora[2].bias.detach().numpy()
        np.testing.assert_allclose(_np(getattr(layer, f"{name}_up").bias), want, atol=1e-5)
    np.testing.assert_allclose(_np(layer.norm_scale), module.g_norm.weight.detach(), atol=1e-6)

    _randomize(module)
    mk.load_hf_weights(layer, module.state_dict())
    x, v = _x(2, 20, D_MODEL), _x(2, 20, D_MODEL, seed=3)
    want = module(torch.from_numpy(x), v_first=torch.from_numpy(v))[0].detach().numpy()
    _close(_np(layer(x, v_first=v)), want, rtol=1e-3, atol=2e-4)


def test_load_weights_from_files(tmp_path: Any) -> None:
    source = _layer("mamba")
    names = {
        "in_proj.weight": _np(source.in_proj.kernel).T,
        "x_proj.weight": _np(source.x_proj.kernel).T,
        "dt_proj.weight": _np(source.dt_proj.kernel).T,
        "dt_proj.bias": _np(source.dt_bias),
        "out_proj.weight": _np(source.out_proj.kernel).T,
        "conv1d.weight": _np(source.conv_kernel)[:, None],
        "conv1d.bias": _np(source.conv_bias),
        "A_log": _np(source.A_log),
        "D": _np(source.D),
    }
    tensors = {f"m.0.{k}": mx.array(np.ascontiguousarray(v)) for k, v in names.items()}
    tensors["m.1.D"] = mx.zeros(3)
    x = _x(1, 6, D_MODEL)
    want = _np(source(x))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    for path in (tmp_path, tmp_path / "model.safetensors"):
        layer = mk.load_hf_weights(mk.Mamba(), str(path), prefix="m.0")
        _close(_np(layer(x)), want, atol=1e-6)

    # Sharded, as large models are saved.
    split = {"a.safetensors": {}, "b.safetensors": {}}
    for i, (k, v) in enumerate(tensors.items()):
        split["ab"[i % 2] + ".safetensors"][k] = v
    (tmp_path / "sharded").mkdir()
    for file, part in split.items():
        mx.save_safetensors(str(tmp_path / "sharded" / file), part)
    index = {"weight_map": {k: f for f, part in split.items() for k in part}}
    (tmp_path / "sharded" / "model.safetensors.index.json").write_text(json.dumps(index))
    layer = mk.load_hf_weights(mk.Mamba(), tmp_path / "sharded", prefix="m.0.")
    _close(_np(layer(x)), want, atol=1e-6)

    # Errors name the weight and change nothing.
    before = _np(layer.D)
    for change, match in (
        ({"m.0.D": None}, "Missing: .*m.0.D"),
        ({"m.0.extra": mx.zeros(1)}, "Not used: .*m.0.extra"),
        ({"m.0.D": mx.zeros(3), "m.0.A_log": tensors["m.0.A_log"] + 1}, "m.0.D does not fit"),
    ):
        bad = {k: v for k, v in {**tensors, **change}.items() if v is not None}
        with pytest.raises(ValueError, match=match):
            mk.load_hf_weights(layer, bad, prefix="m.0")
        np.testing.assert_array_equal(_np(layer.D), before)
    with pytest.raises(ValueError, match="start with"):
        mk.load_hf_weights(layer, tensors, prefix="nope")
    with pytest.raises(FileNotFoundError):
        mk.load_hf_weights(layer, tmp_path / "none", prefix="m.0")
    with pytest.raises(TypeError, match="CausalConv1D"):
        mk.load_hf_weights(mk.CausalConv1D(), tensors)


# --- state, decoding, masks ----------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float32", "mixed_bfloat16", "mixed_float16"])
@all_layers
def test_split_sequence_and_step_match_full_sequence(kind: str, dtype: str) -> None:
    layer = _layer(kind, dtype=dtype)
    x = _x(2, 20, D_MODEL)
    full = layer(x)
    assert keras.backend.standardize_dtype(full.dtype) == layer.compute_dtype
    tol = 1e-4 if dtype == "float32" else 5e-2
    scale = np.abs(_np(full)).max()

    head, state = layer(x[:, :12], return_state=True)
    tail, _ = layer(x[:, 12:], initial_state=state, return_state=True)
    split = np.concatenate([_np(head), _np(tail)], axis=1)
    _close(split, _np(full), atol=tol * scale)

    state = layer.get_initial_state(2)
    steps = []
    for t in range(x.shape[1]):
        # Both accepted input ranks.
        y, state = layer.step(x[:, t] if t % 2 else x[:, t : t + 1], state)
        assert len(y.shape) == (2 if t % 2 else 3)
        steps.append(_np(y).reshape(2, 1, -1))
    _close(np.concatenate(steps, axis=1), _np(full), atol=tol * scale)


@all_layers
def test_gradient_reaches_the_initial_state(kind: str) -> None:
    layer = _layer(kind)
    x = mx.array(_x(2, 8, D_MODEL))
    _, state = layer(x, return_state=True)

    def loss(s: Any) -> Any:
        return mx.sum(mx.square(layer(x, initial_state=s)))

    grads = mx.grad(loss)(state)
    if kind == "slstm":  # documented: only the convolution state gets one
        grads = grads[0]
    if kind == "mlstm":  # n counts only once the input gate has opened
        grads = (grads[0], grads[2])
    for g in keras.tree.flatten(grads):
        assert np.isfinite(_np(g)).all() and np.abs(_np(g)).max() > 0


@all_layers
def test_right_padding_does_not_change_valid_outputs(kind: str) -> None:
    layer = _layer(kind)
    x = _x(2, 16, D_MODEL)
    mask = np.arange(16)[None] < np.array([[16], [9]])
    out = _np(layer(x, mask=mask))
    _close(out[1, :9], _np(layer(x[1:, :9]))[0], atol=1e-4)


@all_layers
def test_embedding_mask_is_used_with_and_without_a_state(kind: str) -> None:
    ids = np.array([[0, 0, 3, 4, 5, 6]])  # left padding
    emb = keras.layers.Embedding(8, D_MODEL, mask_zero=True, embeddings_initializer="ones")
    layer = _layer(kind)
    want = _np(layer(_np(emb(ids)), mask=ids != 0))
    np.testing.assert_allclose(_np(layer(emb(ids))), want, atol=1e-5)
    got = layer(emb(ids), initial_state=layer.get_initial_state(1))
    np.testing.assert_allclose(_np(got), want, atol=1e-5)


@packable
def test_packed_batch_matches_separate_sequences(kind: str) -> None:
    layer = _layer(kind)
    x, x2 = _x(1, 40, D_MODEL), _x(1, 12, D_MODEL, seed=1)
    cu, cu2 = [0, 9, 10, 40], [0, 5, 6, 12]

    def packed(x: Any, cu: Any, state: Any = None) -> Any:
        return layer(x, initial_state=state, return_state=True, cu_seqlens=mx.array(cu))

    y, state = packed(x, cu)
    y2, state2 = packed(x2, cu2, state)
    for n in range(3):
        a, s = layer(x[:, cu[n] : cu[n + 1]], return_state=True)
        b, s = layer(x2[:, cu2[n] : cu2[n + 1]], initial_state=s, return_state=True)
        _close(_np(y)[:, cu[n] : cu[n + 1]], _np(a), atol=1e-4)
        _close(_np(y2)[:, cu2[n] : cu2[n + 1]], _np(b), atol=1e-4)
        for got, want in zip(keras.tree.flatten(state2), keras.tree.flatten(s)):
            _close(_np(got)[n], _np(want)[0], atol=1e-4)


def test_rwkv7_later_layers_use_the_first_value() -> None:
    first = _layer("rwkv7", num_layers=2)
    second = _layer("rwkv7", num_layers=2, layer_index=1)
    x = _x(2, 10, D_MODEL)
    h, value = first(x, return_value=True)
    full = _np(second(h, v_first=value))
    other = _np(second(h, v_first=value * 0))
    assert np.abs(full - other).max() > 0.1 * np.abs(full).max()
    s1, s2 = first.get_initial_state(2), second.get_initial_state(2)
    for t in range(10):
        y, s1, v = first.step(x[:, t], s1, return_value=True)
        y, s2 = second.step(y, s2, v_first=v)
        _close(_np(y), full[:, t], atol=1e-4)
    with pytest.raises(ValueError, match="v_first"):
        second(h)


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
    with pytest.raises(ValueError, match="negative"):
        mk.KimiDeltaAttention(2, 32, decay_lower_bound=0.5)
    with pytest.raises(ValueError, match="layer_index"):
        mk.RWKV7(layer_index=1)
    with pytest.raises(ValueError, match="divisible"):
        mk.RWKV7(48).build((None, None, D_MODEL))
    with pytest.raises(ValueError, match="divisible"):
        mk.MLSTM(num_heads=5).build((None, None, D_MODEL))
    with pytest.raises(ValueError, match="divisible"):
        mk.SLSTM(num_heads=5).build((None, None, D_MODEL))
    with pytest.raises(ValueError, match="built"):
        mk.Mamba().step(_x(1, D_MODEL), None)
