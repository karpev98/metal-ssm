"""The fused Mamba-1 block decode step."""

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
OPTIONAL = ("conv_bias", "D", "dt_bias")
_OP = "mamba1_block_step"

# batch, groups, channels per group, N, R, conv width, norm, what is missing
CASES = [
    (1, 1, 1536, 16, 48, 4, None, ()),
    (3, 1, 256, 16, 16, 4, None, ()),
    (2, 1, 257, 8, 5, 3, "plain", ("conv_bias",)),
    (2, 1, 40, 16, 1, 2, "weighted", ("D",)),
    (2, 2, 300, 16, 20, 4, None, ("dt_bias",)),
    (1, 3, 7, 1, 260, 4, "weighted", OPTIONAL),
]


def _to(fw: str, x: Any, dtype: str = "fp32") -> Any:
    if x is None:
        return None
    if fw == "torch":
        import torch

        dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
        return torch.tensor(np.asarray(x, np.float32)).to("mps", dt)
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


def _inputs(case: tuple[Any, ...], seed: int = 0) -> dict[str, Any]:
    batch, groups, d_group, d_state, rank, kw, norm, missing = case
    rng = np.random.default_rng(seed)
    dm, width = groups * d_group, rank + 2 * d_state
    x = {
        "xz": rng.normal(size=(batch, 2 * dm)),
        "conv_state": rng.normal(size=(batch, dm, kw - 1)),
        "ssm_state": rng.normal(size=(batch, dm, d_state)),
        "conv_weight": rng.normal(size=(dm, kw)) * 0.5,
        "conv_bias": rng.normal(size=(dm,)) * 0.1,
        "x_proj_weight": rng.normal(size=(groups, width, d_group)) * d_group**-0.5,
        "dt_proj_weight": rng.normal(size=(dm, rank)) * rank**-0.5,
        "A_log": np.log(np.arange(1, d_state + 1)) + 0.1 * rng.normal(size=(dm, d_state)),
        "D": rng.normal(size=(dm,)),
        "dt_bias": rng.normal(size=(dm,)) - 3.0,
        "param_norm_weight": 1 + 0.2 * rng.normal(size=(width,)) if norm == "weighted" else None,
    }
    return x | dict.fromkeys(missing)


def _want(x: dict[str, Any], eps: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The step in float64."""
    batch, dm, n = x["ssm_state"].shape
    groups, width, _ = x["x_proj_weight"].shape
    rank = width - 2 * n

    def silu(t: np.ndarray) -> np.ndarray:
        return t / (1 + np.exp(-t))

    zero = np.zeros(dm)
    bias, d_skip, dt_bias = (zero if x[name] is None else x[name] for name in OPTIONAL)
    u, z = np.split(x["xz"], 2, axis=1)
    window = np.concatenate([x["conv_state"], u[..., None]], -1)
    u = silu((window * x["conv_weight"]).sum(-1) + bias)
    p = np.einsum("gpd,bgd->bgp", x["x_proj_weight"], u.reshape(batch, groups, -1))
    parts = np.split(p, [rank, rank + n], axis=-1)
    if eps is not None:
        parts = [t / np.sqrt((t**2).mean(-1, keepdims=True) + eps) for t in parts]
        if x["param_norm_weight"] is not None:
            weights = np.split(x["param_norm_weight"], [rank, rank + n])
            parts = [t * w for t, w in zip(parts, weights, strict=True)]
    dt, b, c = (np.repeat(t, dm // groups, axis=1) for t in parts)  # per channel
    delta = np.log1p(np.exp((x["dt_proj_weight"] * dt).sum(-1) + dt_bias))[..., None]
    state = np.exp(-delta * np.exp(x["A_log"])) * x["ssm_state"] + delta * b * u[..., None]
    return ((c * state).sum(-1) + d_skip * u) * silu(z), window[..., 1:], state


@pytest.mark.parametrize("fw", FRAMEWORKS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_step_matches_float64(fw: str, dtype: str, wide: bool, case: tuple[Any, ...]) -> None:
    """``wide`` keeps the state and the small parameters in fp32."""
    eps = 1e-5 if case[6] else None
    fp32 = {"ssm_state", "A_log", "D", "dt_bias", "param_norm_weight"} if wide else set()
    x = {name: _to(fw, t, "fp32" if name in fp32 else dtype) for name, t in _inputs(case).items()}
    # The rounding of the inputs is not the step's.
    want = _want({k: None if t is None else _np(t).astype(np.float64) for k, t in x.items()}, eps)
    names = {t.dtype for t in x.values() if t is not None}
    assert len(names) == (2 if wide and dtype != "fp32" else 1)
    for disabled in ((), (_OP,)):
        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(disabled_ops=disabled, profile_dispatch=True):
            got = ops.mamba1_block_step(**x, param_norm_eps=eps)
        ((key, _),) = metal_ssm.get_dispatch_telemetry().items()
        assert (key[0], key[1], key[5]) == (
            _OP,
            "block_step",
            "reference" if disabled else "metal",
        )
        assert got[0].dtype == got[1].dtype == x["xz"].dtype
        assert got[2].dtype == _to(fw, 0.0).dtype
        tol = {"fp32": 5e-6, "bf16": 5e-3, "fp16": 1e-3}[dtype]
        for g, w, t in zip(got, want, (tol, 0.0, 5e-6), strict=True):
            assert tuple(g.shape) == w.shape
            assert _rel(g, w) <= t


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_extreme_activations_stay_finite(fw: str) -> None:
    x = _inputs(CASES[1])
    x["xz"] = np.sign(x["xz"]) * 500.0
    x["dt_bias"] = np.sign(x["dt_bias"] + 3.0) * 200.0
    want = _want(x | {"dt_bias": np.maximum(x["dt_bias"], -700)}, None)
    got = ops.mamba1_block_step(**{k: _to(fw, t) for k, t in x.items()})
    for g, w in zip(got, want, strict=True):
        assert _rel(g, w) < 2e-5


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_wide_projections_and_states_take_the_reference(fw: str) -> None:
    for case in ((1, 1, 32, 20, 4, 4, None, ()), (1, 1, 32, 16, 1000, 4, None, ())):
        x = _inputs(case)
        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(profile_dispatch=True):
            got = ops.mamba1_block_step(**{k: _to(fw, t) for k, t in x.items()})
        assert {k[5] for k in metal_ssm.get_dispatch_telemetry()} == {"reference"}
        for g, w in zip(got, _want(x, None), strict=True):
            assert _rel(g, w) < 5e-6


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_plain_projection_empty_batch_faults_and_errors(fw: str) -> None:
    x = {k: _to(fw, t) for k, t in _inputs(CASES[1]).items()}
    want = ops.mamba1_block_step(**x)
    got = ops.mamba1_block_step(**(x | {"x_proj_weight": x["x_proj_weight"][0]}))
    assert all(_rel(g, _np(w)) == 0.0 for g, w in zip(got, want, strict=True))
    states = ("xz", "conv_state", "ssm_state")
    empty = ops.mamba1_block_step(**(x | {k: x[k][:0] for k in states}))
    assert [tuple(t.shape) for t in empty] == [(0, 256), (0, 256, 3), (0, 256, 16)]
    with pytest.raises(InvalidInputLayoutError):
        ops.mamba1_block_step(**(x | {"xz": x["xz"][:, 1:]}))
    with pytest.raises(InvalidInputLayoutError):
        ops.mamba1_block_step(**(x | {"param_norm_weight": x["D"][:48]}))
    with pytest.raises(UnsupportedConfigurationError):
        ops.mamba1_block_step(**x, conv_activation="gelu")  # type: ignore[arg-type]
    x["xz"][0, 0] = float("nan")
    with (
        metal_ssm.override_config(check_faults=True),
        pytest.raises(metal_ssm.exceptions.NumericalFaultError),
    ):
        ops.mamba1_block_step(**x)
