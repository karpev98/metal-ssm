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


@pytest.mark.requires_torch_mps
@pytest.mark.parametrize("decay", [0.1, 5.0])
def test_gradients_match_the_reference(decay: float) -> None:
    x = _inputs(2, 150, 2, 40, 24, decay)
    rng = np.random.default_rng(1)
    dy, ds = _to("torch", rng.normal(size=x[2].shape)), _to("torch", rng.normal(size=x[5].shape))
    grads = []
    for disabled in (frozenset({"kimi_delta_attention"}), frozenset()):
        leaves = [_to("torch", t).requires_grad_() for t in x]
        with metal_ssm.override_config(disabled_ops=disabled):
            out, state = ops.kimi_delta_attention(
                *leaves[:5],
                initial_state=leaves[5],
                return_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            ((out * dy).sum() + (state * ds).sum()).backward()
        grads.append([t.grad for t in leaves])
    for want, got in zip(*grads, strict=True):
        assert _rel(got, _np(want)) < 5e-5


@pytest.mark.requires_torch_mps
def test_half_inputs_and_split_sequences() -> None:
    import torch

    x = _inputs(2, 100, 2, 32, 32, 0.5)
    half = [_to("torch", t, "bf16") for t in x[:5]]
    full, state = ops.kimi_delta_attention(*half, return_final_state=True)
    assert full.dtype == torch.bfloat16 and state.dtype == torch.float32
    head, mid = ops.kimi_delta_attention(*(t[:, :37] for t in half), return_final_state=True)
    tail, last = ops.kimi_delta_attention(
        *(t[:, 37:] for t in half), initial_state=mid, return_final_state=True
    )
    assert _rel(torch.cat([head, tail], 1), _np(full)) < 1e-2
    assert _rel(last, _np(state)) < 1e-5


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


@pytest.mark.requires_torch_mps
def test_block_step_fault_checks_and_errors() -> None:
    args, _ = _step_inputs(STEP_CASES[2])
    inputs = [_to("torch", t) for t in args]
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


@pytest.mark.requires_torch_mps
def test_empty_inputs() -> None:
    x = [_to("torch", t) for t in _inputs(2, 5, 2, 16, 8, 0.1)]
    out, state = ops.kimi_delta_attention(
        *(t[:, :0] for t in x[:5]), initial_state=x[5], return_final_state=True
    )
    assert out.shape == (2, 0, 2, 8)
    assert _rel(state, _np(x[5])) == 0.0
