"""Kimi Delta Attention: the op, its gradients and the fused decode step."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import metal_ssm
from metal_ssm import ops
from metal_ssm.exceptions import InvalidInputLayoutError, UnsupportedConfigurationError

FRAMEWORKS = [
    pytest.param("mlx", marks=pytest.mark.requires_mlx),
    pytest.param("torch", marks=pytest.mark.requires_torch_mps),
]
DTYPES = ("fp32", "bf16", "fp16")


def _to(fw: str, x: Any, dtype: str = "fp32") -> Any:
    if x is None:
        return None
    if fw == "torch":
        import torch

        dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
        return torch.tensor(x, dtype=torch.float32).to(dt).to("mps")
    import mlx.core as mx

    dt = {"fp32": mx.float32, "bf16": mx.bfloat16, "fp16": mx.float16}[dtype]
    return mx.array(np.asarray(x, np.float32)).astype(dt)


def _np(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if type(x).__module__.startswith("torch"):
        return x.detach().float().cpu().numpy()
    import mlx.core as mx

    return np.array(x.astype(mx.float32))


def _rel(got: Any, want: np.ndarray) -> float:
    return float(np.abs(_np(got) - want).max() / max(np.abs(want).max(), 1e-30))


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x**2).sum(-1, keepdims=True) + 1e-6)


def _np_kda(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, g: np.ndarray, beta: np.ndarray, state: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The recurrence in float64, for normalized q and k."""
    q, k = _unit(q.astype(np.float64)), _unit(k.astype(np.float64))
    s = state.astype(np.float64)
    outs = []
    for t in range(q.shape[1]):
        s = s * np.exp(g[:, t].astype(np.float64))[..., None]
        err = v[:, t] - np.einsum("bhkv,bhk->bhv", s, k[:, t])
        s = s + np.einsum("bhk,bhv,bh->bhkv", k[:, t], err, beta[:, t])
        outs.append(np.einsum("bhkv,bhk->bhv", s, q[:, t]) * q.shape[-1] ** -0.5)
    return np.stack(outs, 1), s


def _inputs(
    batch: int, length: int, heads: int, k_dim: int, v_dim: int, decay: float, seed: int = 0
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [
        rng.normal(size=(batch, length, heads, k_dim)),
        rng.normal(size=(batch, length, heads, k_dim)),
        rng.normal(size=(batch, length, heads, v_dim)),
        -decay * rng.random((batch, length, heads, k_dim)),
        rng.random((batch, length, heads)),
        rng.normal(size=(batch, heads, k_dim, v_dim)),
    ]


SHAPES = [(2, 130, 3, 32, 16), (1, 64, 2, 128, 128), (3, 1, 2, 33, 7), (2, 200, 1, 140, 40)]


@pytest.mark.parametrize("fw", FRAMEWORKS)
@pytest.mark.parametrize("decay", [0.0, 0.1, 5.0])
@pytest.mark.parametrize("shape", SHAPES)
def test_op_matches_the_float64_recurrence(fw: str, decay: float, shape: tuple[int, ...]) -> None:
    x = _inputs(*shape, decay)  # type: ignore[arg-type]
    want, want_state = _np_kda(*x)
    out, state = ops.kimi_delta_attention(
        *(_to(fw, t) for t in x[:5]),
        initial_state=_to(fw, x[5]),
        return_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert _rel(out, want) < 2e-5
    assert _rel(state, want_state) < 2e-5


SCAN_CASES = [
    # (batch, length, heads, K, V), scan on MLX, scan on PyTorch
    ((1, 1, 2, 32, 32), True, True),
    ((2, 64, 1, 256, 40), True, True),
    ((1, 150, 4, 128, 128), True, True),
    ((1, 150, 2, 32, 32), False, True),
    ((1, 70, 1, 256, 256), False, False),
    ((1, 20, 1, 260, 16), False, False),
]


@pytest.mark.parametrize("fw", FRAMEWORKS)
@pytest.mark.parametrize("dtypes", [("fp32",) * 3, ("bf16",) * 3, ("fp16",) * 3, ("bf16", "fp32")])
@pytest.mark.parametrize("case", SCAN_CASES)
def test_the_token_scan_runs_where_it_is_faster(
    fw: str, dtypes: tuple[str, ...], case: tuple[Any, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    if fw == "torch":
        import metal_ssm.torch_backend.kimi_delta as backend
    else:
        import metal_ssm.mlx_backend.kimi_delta as backend
    shape, *expected = case
    calls = []
    scan = backend._token_scan

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return scan(*args, **kwargs)

    monkeypatch.setattr(backend, "_token_scan", spy)
    x = _inputs(*shape, 0.3)
    # Two dtypes mean q and k in the first and v in the second.
    q, k = _to(fw, x[0], dtypes[0]), _to(fw, x[1], dtypes[0])
    v = _to(fw, x[2], dtypes[1])
    want, want_state = _np_kda(_np(q), _np(k), _np(v), x[3], x[4], x[5])
    out, state = ops.kimi_delta_attention(
        q,
        k,
        v,
        _to(fw, x[3]),
        _to(fw, x[4]),
        initial_state=_to(fw, x[5]),
        use_qk_l2norm_in_kernel=True,
        return_final_state=True,
    )
    assert out.dtype == v.dtype and state.dtype == _to(fw, x[5]).dtype
    half = "fp32" not in dtypes
    assert _rel(out, want) < (1e-2 if half else 2e-3 if "bf16" in dtypes else 2e-5)
    assert _rel(state, want_state) < (2e-5 if dtypes[0] == "fp32" else 5e-3)
    assert bool(calls) is expected[fw == "torch"]


@pytest.mark.requires_torch_mps
def test_torch_keeps_the_chunks_when_a_gradient_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    import metal_ssm.torch_backend.kimi_delta as backend

    x = [_to("torch", t) for t in _inputs(1, 70, 4, 32, 32, 0.3)]
    want = ops.kimi_delta_attention(*x[:5], initial_state=x[5])
    monkeypatch.delattr(backend, "_token_scan")
    for i in range(6):
        x[i].requires_grad_()
        got = ops.kimi_delta_attention(*x[:5], initial_state=x[5])
        assert got.requires_grad
        assert _rel(got, _np(want)) < 2e-5
        x[i].requires_grad_(False)
    monkeypatch.undo()
    x[0].requires_grad_()
    with torch.no_grad():
        got = ops.kimi_delta_attention(*x[:5], initial_state=x[5])
    assert not got.requires_grad and _rel(got, _np(want)) < 1e-6


def _vjp(fw: str, x: list[np.ndarray], dy: np.ndarray, ds: np.ndarray) -> list[np.ndarray]:
    """Gradients of ``(out * dy).sum() + (state * ds).sum()`` for the arguments in ``x``."""

    def loss(*args: Any) -> Any:
        out, state = ops.kimi_delta_attention(
            *args[:5],
            initial_state=args[5],
            return_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        return (out * _to(fw, dy)).sum() + (state * _to(fw, ds)).sum()

    leaves = [_to(fw, t) for t in x]
    if fw == "torch":
        loss(*(t.requires_grad_() for t in leaves)).backward()
        return [_np(t.grad) for t in leaves]
    import mlx.core as mx

    return [_np(t) for t in mx.grad(loss, argnums=tuple(range(6)))(*leaves)]


@pytest.mark.parametrize("fw", FRAMEWORKS)
@pytest.mark.parametrize("decay", [0.1, 5.0])
@pytest.mark.parametrize("shape", [(2, 150, 2, 40, 24), (1, 64, 3, 128, 128), (2, 5, 1, 7, 9)])
def test_gradients_match_the_reference(fw: str, decay: float, shape: tuple[int, ...]) -> None:
    x = _inputs(*shape, decay)  # type: ignore[arg-type]
    rng = np.random.default_rng(1)
    dy, ds = rng.normal(size=x[2].shape), rng.normal(size=x[5].shape)
    with metal_ssm.override_config(disabled_ops=frozenset({"kimi_delta_attention"})):
        want = _vjp(fw, x, dy, ds)
    metal_ssm.reset_dispatch_telemetry()
    with metal_ssm.override_config(profile_dispatch=True):
        got = _vjp(fw, x, dy, ds)
    paths = {(k[1], k[5]) for k in metal_ssm.get_dispatch_telemetry()}
    # Autograd of PyTorch runs on its own thread, which does not see the override.
    assert paths == {("fwd", "metal")} | ({("bwd", "metal")} if fw == "mlx" else set())
    for g, w in zip(got, want, strict=True):
        assert _rel(w, g) < 5e-5


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_half_inputs_and_split_sequences(fw: str) -> None:
    x = _inputs(2, 100, 2, 32, 32, 0.5)
    half = [_to(fw, t, "bf16") for t in x[:5]]
    full, state = ops.kimi_delta_attention(*half, return_final_state=True)
    assert full.dtype == half[0].dtype and state.dtype == _to(fw, x[5]).dtype
    head, mid = ops.kimi_delta_attention(*(t[:, :37] for t in half), return_final_state=True)
    tail, last = ops.kimi_delta_attention(
        *(t[:, 37:] for t in half), initial_state=mid, return_final_state=True
    )
    assert _rel(np.concatenate([_np(head), _np(tail)], 1), _np(full)) < 1e-2
    # MLX multiplies the matrices of half inputs in TF32 on M5.
    assert _rel(last, _np(state)) < (1e-5 if fw == "torch" else 5e-3)


@pytest.mark.requires_mlx
def test_mlx_compile_and_grad_only_of_some_arguments() -> None:
    import mlx.core as mx

    x = [_to("mlx", t) for t in _inputs(1, 70, 2, 16, 8, 0.5)[:5]]

    def loss(v: Any, g: Any) -> Any:
        return mx.square(ops.kimi_delta_attention(x[0], x[1], v, g, x[4])).sum()

    want = mx.grad(loss, argnums=(0, 1))(x[2], x[3])
    got = mx.compile(mx.grad(loss, argnums=(0, 1)))(x[2], x[3])
    for g, w in zip(got, want, strict=True):
        assert _rel(g, _np(w)) < 1e-6


# batch, heads, K, V, conv width, conv bias, decay mode, dt bias, norm weight, gate
STEP_CASES = [
    (1, 32, 128, 128, 4, False, "softplus", True, True, True),
    (3, 4, 64, 64, 4, True, "bounded", True, True, True),
    (2, 6, 33, 20, 3, True, "log", False, False, True),
    (5, 1, 100, 7, 2, False, "softplus", False, False, False),
    (2, 3, 16, 40, 4, False, "bounded", False, True, False),
]


def _step_inputs(case: tuple[Any, ...]) -> tuple[list[Any], dict[str, Any]]:
    batch, heads, k_dim, v_dim, width, bias, mode, dt, norm, gate = case
    rng = np.random.default_rng(3)
    ch = 2 * heads * k_dim + heads * v_dim
    f = rng.normal(size=(batch, heads * k_dim))
    args = [
        rng.normal(size=(batch, ch)),
        -np.abs(f) if mode == "log" else f,
        rng.normal(size=(batch, heads)),
        rng.normal(size=(batch, ch, width - 1)),
        rng.normal(size=(batch, heads, k_dim, v_dim)),
        rng.normal(size=(ch, width)),
        rng.normal(size=ch) if bias else None,
        rng.normal(size=(batch, heads * v_dim)) if gate else None,
    ]
    kwargs = {
        "decay_rate": None if mode == "log" else rng.uniform(1, 4, size=heads),
        "dt_bias": rng.normal(size=heads * k_dim) - 2 if dt else None,
        "norm_weight": rng.normal(size=v_dim) + 1 if norm else None,
    }
    return args, kwargs


def _np_step(
    args: list[Any], kwargs: dict[str, Any], lower_bound: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    qkv, f, b, conv_state, state, weight, bias, gate = args
    batch, heads, k_dim, v_dim = state.shape
    window = np.concatenate([conv_state, qkv[..., None]], -1)
    x = (window * weight).sum(-1) + (0 if bias is None else bias)
    x = x / (1 + np.exp(-x))
    q, k, v = np.split(x, [heads * k_dim, 2 * heads * k_dim], axis=1)
    g = f.reshape(batch, heads, k_dim)
    if kwargs["decay_rate"] is not None:
        if kwargs["dt_bias"] is not None:
            g = g + kwargs["dt_bias"].reshape(heads, k_dim)
        rate = kwargs["decay_rate"][:, None]
        if lower_bound is None:
            g = -rate * np.log1p(np.exp(g))
        else:
            g = lower_bound / (1 + np.exp(-rate * g))
    out, next_state = _np_kda(
        q.reshape(batch, 1, heads, k_dim),
        k.reshape(batch, 1, heads, k_dim),
        v.reshape(batch, 1, heads, v_dim),
        g[:, None],
        1 / (1 + np.exp(-b[:, None])),
        state,
    )
    out = out[:, 0]
    out = out / np.sqrt((out**2).mean(-1, keepdims=True) + 1e-5)
    if kwargs["norm_weight"] is not None:
        out = out * kwargs["norm_weight"]
    out = out.reshape(batch, -1)
    if gate is not None:
        out = out / (1 + np.exp(-gate))
    return out, window[..., 1:], next_state


@pytest.mark.parametrize("fw", FRAMEWORKS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", STEP_CASES)
def test_block_step(fw: str, dtype: str, case: tuple[Any, ...]) -> None:
    args, kwargs = _step_inputs(case)
    bound = -5.0 if case[6] == "bounded" else None
    want = _np_step(args, kwargs, bound)
    inputs = [_to(fw, t, "fp32" if i == 4 else dtype) for i, t in enumerate(args)]
    got = ops.kimi_delta_attention_block_step(
        *inputs,
        **{name: _to(fw, t) for name, t in kwargs.items()},
        decay_lower_bound=bound,
    )
    tol = {"fp32": 2e-5, "bf16": 3e-2, "fp16": 4e-3}[dtype]
    assert got[0].dtype == got[1].dtype == inputs[0].dtype
    assert got[2].dtype == inputs[4].dtype
    for g, w in zip(got, want, strict=True):
        assert _rel(g, w) < tol


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_block_step_fault_checks_and_errors(fw: str) -> None:
    args, _ = _step_inputs(STEP_CASES[2])
    inputs = [_to(fw, t) for t in args]
    with pytest.raises(InvalidInputLayoutError):
        ops.kimi_delta_attention_block_step(*inputs, decay_lower_bound=-5.0)
    with pytest.raises(InvalidInputLayoutError):
        ops.kimi_delta_attention_block_step(inputs[0][:, 1:], *inputs[1:])
    with pytest.raises(UnsupportedConfigurationError):
        ops.kimi_delta_attention_block_step(*inputs, conv_activation="gelu")  # type: ignore[arg-type]
    inputs[0][0, 0] = float("nan")
    with (
        metal_ssm.override_config(check_faults=True),
        pytest.raises(metal_ssm.exceptions.NumericalFaultError),
    ):
        ops.kimi_delta_attention_block_step(*inputs)


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_empty_inputs(fw: str) -> None:
    x = [_to(fw, t) for t in _inputs(2, 5, 2, 16, 8, 0.1)]
    out, state = ops.kimi_delta_attention(
        *(t[:, :0] for t in x[:5]), initial_state=x[5], return_final_state=True
    )
    assert out.shape == (2, 0, 2, 8)
    assert _rel(state, _np(x[5])) == 0.0
