from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

import metal_ssm
from metal_ssm import ops
from metal_ssm.exceptions import InvalidInputLayoutError, UnsupportedConfigurationError
from metal_ssm.reference import ref_mamba2_block_step

FRAMEWORKS = [
    pytest.param("mlx", marks=pytest.mark.requires_mlx),
    pytest.param("torch", marks=pytest.mark.requires_torch_mps),
]

# Relative max-error budgets against the float64 recurrence: (output, ssm state).
TOLERANCES = {"fp32": (2e-5, 1e-5), "fp16": (4e-3, 3e-3), "bf16": (3e-2, 2e-2)}

# batch, heads, head_dim, d_state, groups, conv_width, D mode (0 none, 1 (H,), 2 (H, P)),
# conv bias, dt bias + softplus, conv activation, rmsnorm, norm group, norm_before_gate
CASES = [
    (1, 32, 64, 64, 1, 4, 1, True, True, "silu", True, None, False),
    (3, 8, 64, 128, 1, 4, 1, True, True, "silu", True, 64, False),
    (2, 8, 20, 48, 2, 3, 2, True, True, "silu", True, 40, True),
    (2, 6, 12, 16, 3, 2, 0, False, False, "none", False, None, False),
    (5, 4, 64, 64, 4, 4, 1, True, False, "swish", True, None, True),
    (2, 4, 7, 33, 1, 4, 2, False, True, "silu", True, 7, False),
    (17, 2, 9, 5, 2, 4, 1, True, True, "silu", True, None, False),
]


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _np_block_step(
    zxbcdt: np.ndarray,
    conv_state: np.ndarray,
    ssm_state: np.ndarray,
    conv_weight: np.ndarray,
    conv_bias: np.ndarray | None,
    A: np.ndarray,
    D: np.ndarray | None,
    *,
    dt_bias: np.ndarray | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    conv_activation: str = "silu",
    rmsnorm: bool = True,
    norm_weight: np.ndarray | None = None,
    norm_eps: float = 1e-5,
    norm_group_size: int | None = None,
    norm_before_gate: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Float64 Mamba-2 block decode step written independently of the library reference."""
    f64 = np.float64
    batch, nheads, head_dim, d_state = ssm_state.shape
    d_inner = nheads * head_dim
    conv_ch = conv_weight.shape[0]
    ngroups = (conv_ch - d_inner) // (2 * d_state)

    z = zxbcdt[:, :d_inner].astype(f64)
    xbc_in = zxbcdt[:, d_inner : d_inner + conv_ch].astype(f64)
    dt = zxbcdt[:, d_inner + conv_ch :].astype(f64)

    window = np.concatenate([conv_state.astype(f64), xbc_in[:, :, None]], axis=-1)
    xbc = (window * conv_weight.astype(f64)[None]).sum(-1)
    if conv_bias is not None:
        xbc = xbc + conv_bias.astype(f64)[None]
    if conv_activation != "none":
        xbc = _silu(xbc)
    next_conv = window[:, :, 1:]

    x = xbc[:, :d_inner].reshape(batch, nheads, head_dim)
    b_grp = xbc[:, d_inner : d_inner + ngroups * d_state].reshape(batch, ngroups, d_state)
    c_grp = xbc[:, d_inner + ngroups * d_state :].reshape(batch, ngroups, d_state)
    b_h = np.repeat(b_grp, nheads // ngroups, axis=1)
    c_h = np.repeat(c_grp, nheads // ngroups, axis=1)

    if dt_bias is not None:
        dt = dt + dt_bias.astype(f64)[None]
    if dt_softplus:
        dt = np.log1p(np.exp(-np.abs(dt))) + np.maximum(dt, 0.0)
    dt = np.clip(dt, dt_limit[0], dt_limit[1])
    decay = np.exp(dt * A.astype(f64)[None])

    next_state = ssm_state.astype(f64) * decay[:, :, None, None] + (
        dt[:, :, None, None] * x[:, :, :, None] * b_h[:, :, None, :]
    )
    y = (next_state * c_h[:, :, None, :]).sum(-1)
    if D is not None:
        d64 = D.astype(f64)
        y = y + (d64[None, :, None] if d64.ndim == 1 else d64[None]) * x
    y = y.reshape(batch, d_inner)

    gate = _silu(z)
    if not rmsnorm:
        return y * gate, next_conv, next_state

    group = d_inner if norm_group_size is None else norm_group_size
    u = y if norm_before_gate else y * gate
    grouped = u.reshape(batch, d_inner // group, group)
    grouped = grouped / np.sqrt((grouped**2).mean(-1, keepdims=True) + norm_eps)
    out = grouped.reshape(batch, d_inner)
    if norm_weight is not None:
        out = out * norm_weight.astype(f64)[None]
    if norm_before_gate:
        out = out * gate
    return out, next_conv, next_state


class _Framework:
    def __init__(self, name: str) -> None:
        self.name = name
        if name == "mlx":
            import mlx.core as mx

            self.mx = mx
            self.dtypes = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}
        else:
            import torch

            self.torch = torch
            self.dtypes = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

    def arr(self, a: np.ndarray | None, dtype_name: str = "fp32") -> Any:
        if a is None:
            return None
        if self.name == "mlx":
            return self.mx.array(a).astype(self.dtypes[dtype_name])
        return self.torch.tensor(a, device="mps").to(self.dtypes[dtype_name])

    def npy(self, t: Any) -> np.ndarray:
        if self.name == "mlx":
            self.mx.eval(t)
            return np.array(t.astype(self.mx.float32), copy=True)
        return t.detach().to(device="cpu", dtype=self.torch.float32).numpy()


def _make_case(rng: np.random.Generator, case: tuple[Any, ...]) -> tuple[dict[str, Any], dict]:
    batch, nheads, head_dim, d_state, ngroups, kw, d_mode, bias, dtb, act, rms, group, nbg = case
    d_inner = nheads * head_dim
    conv_ch = d_inner + 2 * ngroups * d_state

    def rand(shape: tuple[int, ...], scale: float = 1.0) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    arrays = {
        "zxbcdt": rand((batch, d_inner + conv_ch + nheads)),
        "conv_state": rand((batch, conv_ch, kw - 1)),
        "ssm_state": rand((batch, nheads, head_dim, d_state), 0.5),
        "conv_weight": rand((conv_ch, kw), 0.4),
        "conv_bias": rand((conv_ch,), 0.1) if bias else None,
        "A": -np.exp(rand((nheads,), 0.5)),
        "D": None if d_mode == 0 else rand((nheads,) if d_mode == 1 else (nheads, head_dim)),
        "dt_bias": rand((nheads,)) if dtb else None,
        "norm_weight": 1.0 + rand((d_inner,), 0.1) if rms else None,
    }
    options = {
        "dt_softplus": dtb,
        "conv_activation": act,
        "rmsnorm": rms,
        "norm_group_size": group,
        "norm_before_gate": nbg,
    }
    return arrays, options


def _call(fw: _Framework, arrays: dict[str, Any], options: dict, dtype_name: str) -> Any:
    io = {k: fw.arr(v, dtype_name) for k, v in arrays.items()}
    io["A"] = fw.arr(arrays["A"], "fp32")
    return ops.mamba2_block_step(
        io["zxbcdt"],
        io["conv_state"],
        io["ssm_state"],
        io["conv_weight"],
        io["conv_bias"],
        io["A"],
        io["D"],
        dt_bias=io["dt_bias"],
        norm_weight=io["norm_weight"],
        **options,
    )


def _rounded(fw: _Framework, arrays: dict[str, Any], dtype_name: str) -> dict[str, Any]:
    """Inputs as the kernel sees them: rounded to the IO dtype (``A`` stays fp32)."""
    out = {k: None if v is None else fw.npy(fw.arr(v, dtype_name)) for k, v in arrays.items()}
    out["A"] = arrays["A"]
    return out


def _rel(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.abs(actual - expected).max() / (np.abs(expected).max() + 1e-12))


class TestMamba2BlockStepParity:
    @pytest.mark.parametrize("framework", FRAMEWORKS)
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    def test_matches_float64_recurrence(self, framework: str, dtype_name: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(7)
        tol_y, tol_state = TOLERANCES[dtype_name]
        for case in CASES:
            arrays, options = _make_case(rng, case)
            y, next_conv, next_state = _call(fw, arrays, options, dtype_name)

            seen = _rounded(fw, arrays, dtype_name)
            params = {k: seen.pop(k) for k in ("dt_bias", "norm_weight")}
            exp_y, exp_conv, exp_state = _np_block_step(**seen, **params, **options)

            for got, want in ((y, exp_y), (next_conv, exp_conv), (next_state, exp_state)):
                assert tuple(got.shape) == want.shape, case
                assert got.dtype == fw.dtypes[dtype_name], case
            assert _rel(fw.npy(y), exp_y) < tol_y, case
            assert _rel(fw.npy(next_state), exp_state) < tol_state, case
            # The conv window is a shift of values already in the IO dtype: exact.
            np.testing.assert_array_equal(fw.npy(next_conv), exp_conv.astype(np.float32))

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_decode_chain_matches_three_op_composition(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(11)
        batch, nheads, head_dim, d_state, ngroups, kw = 2, 8, 32, 64, 2, 4
        d_inner = nheads * head_dim
        conv_ch = d_inner + 2 * ngroups * d_state
        case = (batch, nheads, head_dim, d_state, ngroups, kw, 1, True, True, "silu", True, 64, 0)
        arrays, _ = _make_case(rng, case)
        t = {k: fw.arr(v) for k, v in arrays.items()}

        conv_f, state_f = t["conv_state"], t["ssm_state"]
        conv_c, state_c = t["conv_state"], t["ssm_state"]
        for _ in range(24):
            zx = fw.arr(rng.standard_normal((batch, d_inner + conv_ch + nheads)).astype(np.float32))
            y_f, conv_f, state_f = ops.mamba2_block_step(
                zx,
                conv_f,
                state_f,
                t["conv_weight"],
                t["conv_bias"],
                t["A"],
                t["D"],
                dt_bias=t["dt_bias"],
                norm_weight=t["norm_weight"],
                norm_group_size=64,
            )

            xbc, conv_c = ops.causal_conv1d_update(
                zx[:, d_inner : d_inner + conv_ch], conv_c, t["conv_weight"], t["conv_bias"]
            )
            split = d_inner + ngroups * d_state
            y_c, state_c = ops.mamba2_step(
                xbc[:, :d_inner].reshape(batch, nheads, head_dim),
                zx[:, d_inner + conv_ch :],
                t["A"],
                xbc[:, d_inner:split].reshape(batch, ngroups, d_state),
                xbc[:, split:].reshape(batch, ngroups, d_state),
                state_c,
                t["D"],
                dt_bias=t["dt_bias"],
                dt_softplus=True,
            )
            y_c = ops.rmsnorm_gated(
                y_c.reshape(batch, d_inner),
                zx[:, :d_inner],
                t["norm_weight"],
                group_size=64,
                norm_before_gate=False,
            )
            assert _rel(fw.npy(y_f), fw.npy(y_c)) < 1e-4

        np.testing.assert_array_equal(fw.npy(conv_f), fw.npy(conv_c))
        assert _rel(fw.npy(state_f), fw.npy(state_c)) < 1e-4

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_dt_limit_and_no_softplus(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(3)
        arrays, options = _make_case(
            rng, (2, 4, 16, 32, 2, 4, 1, True, True, "silu", True, None, False)
        )
        for softplus, limit in ((True, (0.05, 0.4)), (False, (0.0, math.inf)), (False, (0.1, 0.3))):
            opts = {**options, "dt_softplus": softplus, "dt_limit": limit}
            y, _, state = _call(fw, arrays, opts, "fp32")
            params = {k: arrays[k] for k in ("dt_bias", "norm_weight")}
            core = {k: v for k, v in arrays.items() if k not in params}
            exp_y, _, exp_state = _np_block_step(**core, **params, **opts)
            assert _rel(fw.npy(y), exp_y) < 2e-5, (softplus, limit)
            assert _rel(fw.npy(state), exp_state) < 1e-5, (softplus, limit)

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_empty_batch(self, framework: str) -> None:
        fw = _Framework(framework)
        nheads, head_dim, d_state, kw = 4, 16, 32, 4
        d_inner = nheads * head_dim
        conv_ch = d_inner + 2 * d_state
        y, conv, state = ops.mamba2_block_step(
            fw.arr(np.zeros((0, d_inner + conv_ch + nheads), np.float32)),
            fw.arr(np.zeros((0, conv_ch, kw - 1), np.float32)),
            fw.arr(np.zeros((0, nheads, head_dim, d_state), np.float32)),
            fw.arr(np.zeros((conv_ch, kw), np.float32)),
            None,
            fw.arr(-np.ones((nheads,), np.float32)),
        )
        assert tuple(y.shape) == (0, d_inner)
        assert tuple(conv.shape) == (0, conv_ch, kw - 1)
        assert tuple(state.shape) == (0, nheads, head_dim, d_state)


class TestMamba2BlockStepInputHandling:
    @pytest.mark.requires_torch_mps
    def test_torch_views_inputs_untouched_and_no_grad(self) -> None:
        import torch

        fw = _Framework("torch")
        rng = np.random.default_rng(5)
        arrays, options = _make_case(
            rng, (2, 4, 16, 32, 2, 4, 1, True, True, "silu", True, None, False)
        )
        t = {k: fw.arr(v) for k, v in arrays.items()}
        expected = _call(fw, arrays, options, "fp32")

        # Storage offsets and non-contiguous layouts must not change the result.
        zx_big = torch.zeros((5, t["zxbcdt"].shape[1]), device="mps")
        zx_big[2:4] = t["zxbcdt"]
        conv_nc = t["conv_state"].transpose(1, 2).contiguous().transpose(1, 2)
        state_big = torch.zeros((3, *t["ssm_state"].shape[1:]), device="mps")
        state_big[1:] = t["ssm_state"]
        weight_nc = t["conv_weight"].t().contiguous().t()
        a_big = torch.zeros((7,), device="mps")
        a_big[3:] = t["A"]
        assert not conv_nc.is_contiguous() and not weight_nc.is_contiguous()

        state_view = state_big[1:]
        state_before = state_view.clone()
        conv_before = conv_nc.clone()
        got = ops.mamba2_block_step(
            zx_big[2:4].requires_grad_(True),
            conv_nc,
            state_view,
            weight_nc.requires_grad_(True),
            t["conv_bias"],
            a_big[3:],
            t["D"],
            dt_bias=t["dt_bias"],
            norm_weight=t["norm_weight"],
            **options,
        )
        for g, e in zip(got, expected, strict=True):
            assert not g.requires_grad
            np.testing.assert_allclose(fw.npy(g), fw.npy(e), rtol=0, atol=1e-5)
        assert torch.equal(state_view, state_before)
        assert torch.equal(conv_nc, conv_before)

    @pytest.mark.requires_mlx
    def test_mlx_views_and_inputs_untouched(self) -> None:
        import mlx.core as mx

        fw = _Framework("mlx")
        rng = np.random.default_rng(5)
        arrays, options = _make_case(
            rng, (2, 4, 16, 32, 2, 4, 1, True, True, "silu", True, None, False)
        )
        t = {k: fw.arr(v) for k, v in arrays.items()}
        expected = _call(fw, arrays, options, "fp32")

        zx_view = mx.concatenate([mx.zeros_like(t["zxbcdt"]), t["zxbcdt"]])[2:]
        conv_nc = mx.transpose(mx.array(arrays["conv_state"].transpose(0, 2, 1).copy()), (0, 2, 1))
        weight_nc = mx.array(np.ascontiguousarray(arrays["conv_weight"].T)).T
        got = ops.mamba2_block_step(
            zx_view,
            conv_nc,
            t["ssm_state"],
            weight_nc,
            t["conv_bias"],
            t["A"],
            t["D"],
            dt_bias=t["dt_bias"],
            norm_weight=t["norm_weight"],
            **options,
        )
        for g, e in zip(got, expected, strict=True):
            np.testing.assert_allclose(fw.npy(g), fw.npy(e), rtol=0, atol=1e-5)
        np.testing.assert_array_equal(fw.npy(t["ssm_state"]), arrays["ssm_state"])
        np.testing.assert_array_equal(fw.npy(conv_nc), arrays["conv_state"])


class TestMamba2BlockStepRoutingAndValidation:
    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_disabled_op_uses_reference_and_records_telemetry(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(9)
        arrays, options = _make_case(
            rng, (2, 4, 16, 32, 2, 3, 2, True, True, "silu", True, 16, False)
        )
        kernel_out = [fw.npy(o) for o in _call(fw, arrays, options, "fp32")]

        for disabled in ("mamba2_block_step", "mamba2_ssd", "all"):
            metal_ssm.reset_dispatch_telemetry()
            with metal_ssm.override_config(
                disabled_ops=frozenset({disabled}), profile_dispatch=True, check_faults=True
            ):
                ref_out = [fw.npy(o) for o in _call(fw, arrays, options, "fp32")]
            keys = [k for k in metal_ssm.get_dispatch_telemetry() if k[0] == "mamba2_block_step"]
            assert [k[5] for k in keys] == ["reference"], disabled
            for got, want in zip(kernel_out, ref_out, strict=True):
                np.testing.assert_allclose(got, want, rtol=0, atol=2e-5)

        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(profile_dispatch=True):
            _call(fw, arrays, options, "fp32")
        keys = [k for k in metal_ssm.get_dispatch_telemetry() if k[0] == "mamba2_block_step"]
        assert len(keys) == 1 and keys[0][1] == "block_step" and keys[0][5] != "reference"

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_reference_matches_float64_recurrence(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(13)
        for case in CASES[1:4]:
            arrays, options = _make_case(rng, case)
            t = {k: fw.arr(v) for k, v in arrays.items()}
            params = {k: t.pop(k) for k in ("dt_bias", "norm_weight")}
            got = ref_mamba2_block_step(**t, **params, **options)
            np_params = {k: arrays[k] for k in ("dt_bias", "norm_weight")}
            core = {k: v for k, v in arrays.items() if k not in np_params}
            want = _np_block_step(**core, **np_params, **options)
            for g, w in zip(got, want, strict=True):
                assert _rel(fw.npy(g), w) < 2e-5, case

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_validation_errors(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(1)
        arrays, options = _make_case(
            rng, (2, 4, 16, 32, 2, 4, 1, True, True, "silu", True, None, False)
        )

        def call(**overrides: Any) -> Any:
            a = {**arrays, **{k: v for k, v in overrides.items() if k in arrays}}
            o = {**options, **{k: v for k, v in overrides.items() if k not in arrays}}
            return _call(fw, a, o, "fp32")

        bad_layouts = {
            "zxbcdt": arrays["zxbcdt"][:, :-1],
            "conv_state": arrays["conv_state"][:, :, :-1],
            "ssm_state": arrays["ssm_state"][0],
            "conv_weight": arrays["conv_weight"][:-1],
            "conv_bias": arrays["conv_bias"][:-1],
            "A": arrays["A"][:-1],
            "D": arrays["D"][:-1],
            "dt_bias": arrays["dt_bias"][:-1],
            "norm_weight": arrays["norm_weight"][:-1],
        }
        for name, bad in bad_layouts.items():
            with pytest.raises(InvalidInputLayoutError):
                call(**{name: bad})
        with pytest.raises(InvalidInputLayoutError):
            call(norm_group_size=7)

        wide = np.zeros((arrays["conv_weight"].shape[0], 5), np.float32)
        with pytest.raises(UnsupportedConfigurationError):
            call(
                conv_weight=wide,
                conv_state=np.zeros((2, wide.shape[0], 4), np.float32),
            )
        with pytest.raises(UnsupportedConfigurationError):
            call(conv_activation="relu")

        # Mixed IO dtypes are rejected rather than silently cast.
        t = {k: fw.arr(v) for k, v in arrays.items()}
        with pytest.raises(metal_ssm.exceptions.MetalSSMError):
            ops.mamba2_block_step(
                t["zxbcdt"],
                fw.arr(arrays["conv_state"], "fp16"),
                t["ssm_state"],
                t["conv_weight"],
                t["conv_bias"],
                t["A"],
                t["D"],
            )
