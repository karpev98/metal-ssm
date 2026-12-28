from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import metal_ssm
from metal_ssm import ops
from metal_ssm.exceptions import InvalidInputLayoutError, UnsupportedConfigurationError
from metal_ssm.reference import ref_gated_deltanet_block_step

FRAMEWORKS = [
    pytest.param("mlx", marks=pytest.mark.requires_mlx),
    pytest.param("torch", marks=pytest.mark.requires_torch_mps),
]

# Relative max-error budgets against the float64 recurrence: (output, state).
TOLERANCES = {"fp32": (2e-5, 1e-5), "fp16": (4e-3, 3e-3), "bf16": (3e-2, 2e-2)}

# batch, value heads, key heads, K, V, conv width, conv bias, A, dt bias, beta sigmoid,
# beta scale, conv activation, q/k L2 norm, rmsnorm, norm weight (0 none, 1 (V,), 2 (H_v V,)),
# gate
CASES = [
    (1, 32, 16, 128, 128, 4, False, True, True, True, 1.0, "silu", True, True, 1, True),
    (3, 8, 8, 64, 64, 4, True, True, True, True, 2.0, "silu", True, True, 2, True),
    (2, 6, 2, 48, 20, 3, True, False, False, False, 1.0, "none", False, False, 0, True),
    (2, 4, 4, 33, 7, 2, False, True, False, True, 1.0, "swish", True, True, 0, False),
    (5, 4, 1, 16, 40, 4, True, True, True, True, 1.0, "silu", False, True, 1, True),
    (2, 4, 2, 100, 96, 4, True, True, True, True, 1.0, "silu", True, False, 0, False),
    (17, 2, 1, 5, 9, 4, True, False, False, True, 0.5, "silu", True, True, 2, True),
]
SMALL_CASE = (2, 4, 2, 32, 16, 4, True, True, True, True, 1.0, "silu", True, True, 1, True)

OPTION_KEYS = (
    "beta_sigmoid",
    "beta_scale",
    "conv_activation",
    "scale",
    "use_qk_l2norm_in_kernel",
    "rmsnorm",
    "norm_eps",
)
PARAM_KEYS = ("A", "dt_bias", "norm_weight")


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _np_block_step(
    qkv: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    conv_state: np.ndarray,
    state: np.ndarray,
    conv_weight: np.ndarray,
    conv_bias: np.ndarray | None = None,
    gate: np.ndarray | None = None,
    *,
    A: np.ndarray | None = None,
    dt_bias: np.ndarray | None = None,
    beta_sigmoid: bool = True,
    beta_scale: float = 1.0,
    conv_activation: str = "silu",
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    rmsnorm: bool = True,
    norm_weight: np.ndarray | None = None,
    norm_eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Float64 Gated DeltaNet block decode step written independently of the library."""
    f64 = np.float64
    batch, h_v, k_dim, v_dim = state.shape
    val_dim = h_v * v_dim
    key_dim = (qkv.shape[1] - val_dim) // 2
    h_k = key_dim // k_dim

    window = np.concatenate([conv_state.astype(f64), qkv.astype(f64)[:, :, None]], axis=-1)
    conv = (window * conv_weight.astype(f64)[None]).sum(-1)
    if conv_bias is not None:
        conv = conv + conv_bias.astype(f64)[None]
    if conv_activation != "none":
        conv = _silu(conv)
    next_conv = window[:, :, 1:]

    q = conv[:, :key_dim].reshape(batch, h_k, k_dim)
    k = conv[:, key_dim : 2 * key_dim].reshape(batch, h_k, k_dim)
    v = conv[:, 2 * key_dim :].reshape(batch, h_v, v_dim)
    if use_qk_l2norm_in_kernel:
        q = q / np.sqrt((q**2).sum(-1, keepdims=True) + 1e-6)
        k = k / np.sqrt((k**2).sum(-1, keepdims=True) + 1e-6)
    q = np.repeat(q, h_v // h_k, axis=1) * (k_dim**-0.5 if scale is None else scale)
    k = np.repeat(k, h_v // h_k, axis=1)

    log_decay = a.astype(f64)
    if A is not None:
        raw = log_decay if dt_bias is None else log_decay + dt_bias.astype(f64)[None]
        log_decay = A.astype(f64)[None] * (np.log1p(np.exp(-np.abs(raw))) + np.maximum(raw, 0.0))
    decay = np.exp(np.clip(log_decay, -88.0, 0.0))
    beta = b.astype(f64)
    if beta_sigmoid:
        beta = 1.0 / (1.0 + np.exp(-beta))
    beta = beta * beta_scale

    # One token of the delta rule, written per head with explicit matrices.
    next_state = np.empty(state.shape, f64)
    out = np.empty((batch, h_v, v_dim), f64)
    for i in range(batch):
        for h in range(h_v):
            s = decay[i, h] * state[i, h].astype(f64)
            err = v[i, h] - k[i, h] @ s
            s = s + beta[i, h] * np.outer(k[i, h], err)
            next_state[i, h] = s
            out[i, h] = q[i, h] @ s

    gate_act = None if gate is None else _silu(gate.astype(f64)).reshape(batch, h_v, v_dim)
    if rmsnorm:
        out = out / np.sqrt((out**2).mean(-1, keepdims=True) + norm_eps)
        if norm_weight is not None:
            w = norm_weight.astype(f64)
            out = out * (w[None, None] if w.shape[0] == v_dim else w.reshape(1, h_v, v_dim))
    if gate_act is not None:
        out = out * gate_act
    return out.reshape(batch, val_dim), next_conv, next_state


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
    batch, h_v, h_k, k_dim, v_dim, kw, bias, use_a, dtb, bsig, bscale, act, l2, rms, wmode, g = case
    val_dim = h_v * v_dim
    conv_ch = 2 * h_k * k_dim + val_dim

    def rand(shape: tuple[int, ...], scale: float = 1.0) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    arrays = {
        "qkv": rand((batch, conv_ch)),
        # Without A the input is the log decay itself and has to be non-positive.
        "a": rand((batch, h_v)) if use_a else -np.abs(rand((batch, h_v))),
        "b": rand((batch, h_v)) if bsig else np.abs(rand((batch, h_v))) * 0.5,
        "conv_state": rand((batch, conv_ch, kw - 1)),
        "state": rand((batch, h_v, k_dim, v_dim), 0.5),
        "conv_weight": rand((conv_ch, kw), 0.4),
        "conv_bias": rand((conv_ch,), 0.1) if bias else None,
        "gate": rand((batch, val_dim)) if g else None,
        "A": -np.exp(rand((h_v,), 0.5)) if use_a else None,
        "dt_bias": rand((h_v,)) if dtb else None,
        "norm_weight": (
            None if wmode == 0 else 1.0 + rand((v_dim,) if wmode == 1 else (val_dim,), 0.1)
        ),
    }
    options = {
        "beta_sigmoid": bsig,
        "beta_scale": bscale,
        "conv_activation": act,
        "use_qk_l2norm_in_kernel": l2,
        "rmsnorm": rms,
    }
    return arrays, options


def _to_framework(fw: _Framework, arrays: dict[str, Any], dtype_name: str) -> dict[str, Any]:
    """Tensors in the IO dtype; the per-head parameters stay fp32, as a model keeps them."""
    return {k: fw.arr(v, "fp32" if k in PARAM_KEYS else dtype_name) for k, v in arrays.items()}


def _invoke(fn: Any, t: dict[str, Any], options: dict) -> Any:
    return fn(
        t["qkv"],
        t["a"],
        t["b"],
        t["conv_state"],
        t["state"],
        t["conv_weight"],
        t["conv_bias"],
        t["gate"],
        A=t["A"],
        dt_bias=t["dt_bias"],
        norm_weight=t["norm_weight"],
        **options,
    )


def _call(fw: _Framework, arrays: dict[str, Any], options: dict, dtype_name: str) -> Any:
    return _invoke(ops.gated_deltanet_block_step, _to_framework(fw, arrays, dtype_name), options)


def _expected(arrays: dict[str, Any], options: dict) -> Any:
    core = {k: v for k, v in arrays.items() if k not in PARAM_KEYS}
    return _np_block_step(**core, **{k: arrays[k] for k in PARAM_KEYS}, **options)


def _rounded(fw: _Framework, arrays: dict[str, Any], dtype_name: str) -> dict[str, Any]:
    """Inputs as the kernel sees them: rounded to the IO dtype (parameters stay fp32)."""
    t = _to_framework(fw, arrays, dtype_name)
    return {k: None if v is None else fw.npy(v) for k, v in t.items()}


def _rel(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.abs(actual - expected).max() / (np.abs(expected).max() + 1e-12))


class TestGatedDeltaNetBlockStepParity:
    @pytest.mark.parametrize("framework", FRAMEWORKS)
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    def test_matches_float64_recurrence(self, framework: str, dtype_name: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(7)
        tol_out, tol_state = TOLERANCES[dtype_name]
        for case in CASES:
            arrays, options = _make_case(rng, case)
            out, next_conv, next_state = _call(fw, arrays, options, dtype_name)
            exp_out, exp_conv, exp_state = _expected(_rounded(fw, arrays, dtype_name), options)

            for got, want in ((out, exp_out), (next_conv, exp_conv), (next_state, exp_state)):
                assert tuple(got.shape) == want.shape, case
                assert got.dtype == fw.dtypes[dtype_name], case
            assert _rel(fw.npy(out), exp_out) < tol_out, case
            assert _rel(fw.npy(next_state), exp_state) < tol_state, case
            # The conv window is a shift of values already in the IO dtype: exact.
            np.testing.assert_array_equal(fw.npy(next_conv), exp_conv.astype(np.float32))

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_decode_chain_matches_separate_ops(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(11)
        batch, h_v, h_k, k_dim, v_dim, kw = 2, 8, 4, 64, 48, 4
        key_dim, val_dim = h_k * k_dim, h_v * v_dim
        case = (batch, h_v, h_k, k_dim, v_dim, kw, True, True, True, True, 1.0, "silu", 1, 1, 1, 1)
        arrays, _ = _make_case(rng, case)
        t = _to_framework(fw, arrays, "fp32")
        a_param, dt_bias = arrays["A"], arrays["dt_bias"]

        conv_f, state_f = t["conv_state"], t["state"]
        conv_c, state_c = t["conv_state"], t["state"]
        for _ in range(24):
            qkv_np = rng.standard_normal((batch, 2 * key_dim + val_dim)).astype(np.float32)
            a_np = rng.standard_normal((batch, h_v)).astype(np.float32)
            b_np = rng.standard_normal((batch, h_v)).astype(np.float32)
            gate_np = rng.standard_normal((batch, val_dim)).astype(np.float32)
            qkv, gate = fw.arr(qkv_np), fw.arr(gate_np)

            out_f, conv_f, state_f = ops.gated_deltanet_block_step(
                qkv,
                fw.arr(a_np),
                fw.arr(b_np),
                conv_f,
                state_f,
                t["conv_weight"],
                t["conv_bias"],
                gate,
                A=t["A"],
                dt_bias=t["dt_bias"],
                norm_weight=t["norm_weight"],
            )

            conv_out, conv_c = ops.causal_conv1d_update(
                qkv, conv_c, t["conv_weight"], t["conv_bias"]
            )
            raw = a_np + dt_bias[None]
            g_np = a_param[None] * (np.log1p(np.exp(-np.abs(raw))) + np.maximum(raw, 0.0))
            out_c, state_c = ops.gated_deltanet_step(
                conv_out[:, :key_dim].reshape(batch, h_k, k_dim),
                conv_out[:, key_dim : 2 * key_dim].reshape(batch, h_k, k_dim),
                conv_out[:, 2 * key_dim :].reshape(batch, h_v, v_dim),
                fw.arr(g_np.astype(np.float32)),
                fw.arr((1.0 / (1.0 + np.exp(-b_np))).astype(np.float32)),
                state_c,
                use_qk_l2norm_in_kernel=True,
            )
            out_c = ops.rmsnorm_gated(
                out_c.reshape(batch * h_v, v_dim),
                gate.reshape(batch * h_v, v_dim),
                t["norm_weight"],
                norm_before_gate=True,
            )
            assert _rel(fw.npy(out_f), fw.npy(out_c).reshape(batch, val_dim)) < 1e-4

        np.testing.assert_array_equal(fw.npy(conv_f), fw.npy(conv_c))
        assert _rel(fw.npy(state_f), fw.npy(state_c)) < 1e-4

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_scale_eps_and_decay_clamp(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(3)
        arrays, options = _make_case(rng, SMALL_CASE)
        for extra in ({"scale": 0.37}, {"norm_eps": 0.25}, {"scale": 1.0, "norm_eps": 1e-6}):
            opts = {**options, **extra}
            out, _, state = _call(fw, arrays, opts, "fp32")
            exp_out, _, exp_state = _expected(arrays, opts)
            assert _rel(fw.npy(out), exp_out) < 2e-5, extra
            assert _rel(fw.npy(state), exp_state) < 1e-5, extra

        # A raw log decay outside [-88, 0] is clamped, never amplified.
        raw = {**arrays, "A": None, "dt_bias": None}
        raw["a"] = np.array([[3.0, -200.0, -0.5, 0.0], [-1e4, 1e4, -2.0, -1e-3]], np.float32)
        out, _, state = _call(fw, raw, options, "fp32")
        exp_out, _, exp_state = _expected(raw, options)
        assert np.isfinite(fw.npy(state)).all()
        assert _rel(fw.npy(out), exp_out) < 2e-5
        assert _rel(fw.npy(state), exp_state) < 1e-5

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_empty_batch(self, framework: str) -> None:
        fw = _Framework(framework)
        h_v, h_k, k_dim, v_dim, kw = 4, 2, 32, 16, 4
        val_dim = h_v * v_dim
        conv_ch = 2 * h_k * k_dim + val_dim
        out, conv, state = ops.gated_deltanet_block_step(
            fw.arr(np.zeros((0, conv_ch), np.float32)),
            fw.arr(np.zeros((0, h_v), np.float32)),
            fw.arr(np.zeros((0, h_v), np.float32)),
            fw.arr(np.zeros((0, conv_ch, kw - 1), np.float32)),
            fw.arr(np.zeros((0, h_v, k_dim, v_dim), np.float32)),
            fw.arr(np.zeros((conv_ch, kw), np.float32)),
        )
        assert tuple(out.shape) == (0, val_dim)
        assert tuple(conv.shape) == (0, conv_ch, kw - 1)
        assert tuple(state.shape) == (0, h_v, k_dim, v_dim)


class TestGatedDeltaNetBlockStepInputHandling:
    @pytest.mark.requires_torch_mps
    def test_torch_views_inputs_untouched_and_no_grad(self) -> None:
        import torch

        fw = _Framework("torch")
        rng = np.random.default_rng(5)
        arrays, options = _make_case(rng, SMALL_CASE)
        t = _to_framework(fw, arrays, "fp32")
        expected = _invoke(ops.gated_deltanet_block_step, t, options)

        # Storage offsets and non-contiguous layouts must not change the result.
        qkv_big = torch.zeros((5, t["qkv"].shape[1]), device="mps")
        qkv_big[2:4] = t["qkv"]
        conv_nc = t["conv_state"].transpose(1, 2).contiguous().transpose(1, 2)
        state_big = torch.zeros((3, *t["state"].shape[1:]), device="mps")
        state_big[1:] = t["state"]
        weight_nc = t["conv_weight"].t().contiguous().t()
        a_big = torch.zeros((7,), device="mps")
        a_big[3:] = t["A"]
        ab_nc = torch.stack([t["a"], t["b"]], dim=-1)
        assert not conv_nc.is_contiguous() and not weight_nc.is_contiguous()
        assert not ab_nc[..., 0].is_contiguous()

        state_view = state_big[1:]
        state_before = state_view.clone()
        conv_before = conv_nc.clone()
        views = {
            **t,
            "qkv": qkv_big[2:4].requires_grad_(True),
            "a": ab_nc[..., 0],
            "b": ab_nc[..., 1],
            "conv_state": conv_nc,
            "state": state_view,
            "conv_weight": weight_nc.requires_grad_(True),
            "A": a_big[3:],
        }
        got = _invoke(ops.gated_deltanet_block_step, views, options)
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
        arrays, options = _make_case(rng, SMALL_CASE)
        t = _to_framework(fw, arrays, "fp32")
        expected = _invoke(ops.gated_deltanet_block_step, t, options)

        views = {
            **t,
            "qkv": mx.concatenate([mx.zeros_like(t["qkv"]), t["qkv"]])[2:],
            "conv_state": mx.transpose(
                mx.array(arrays["conv_state"].transpose(0, 2, 1).copy()), (0, 2, 1)
            ),
            "state": mx.transpose(
                mx.array(arrays["state"].transpose(0, 1, 3, 2).copy()), (0, 1, 3, 2)
            ),
            "conv_weight": mx.array(np.ascontiguousarray(arrays["conv_weight"].T)).T,
        }
        got = _invoke(ops.gated_deltanet_block_step, views, options)
        for g, e in zip(got, expected, strict=True):
            np.testing.assert_allclose(fw.npy(g), fw.npy(e), rtol=0, atol=1e-5)
        np.testing.assert_array_equal(fw.npy(views["state"]), arrays["state"])
        np.testing.assert_array_equal(fw.npy(views["conv_state"]), arrays["conv_state"])


class TestGatedDeltaNetBlockStepRoutingAndValidation:
    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_disabled_op_uses_reference_and_records_telemetry(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(9)
        arrays, options = _make_case(rng, SMALL_CASE)
        kernel_out = [fw.npy(o) for o in _call(fw, arrays, options, "fp32")]
        name = "gated_deltanet_block_step"

        for disabled in (name, "gated_deltanet", "all"):
            metal_ssm.reset_dispatch_telemetry()
            with metal_ssm.override_config(
                disabled_ops=frozenset({disabled}), profile_dispatch=True, check_faults=True
            ):
                ref_out = [fw.npy(o) for o in _call(fw, arrays, options, "fp32")]
            keys = [k for k in metal_ssm.get_dispatch_telemetry() if k[0] == name]
            assert [k[5] for k in keys] == ["reference"], disabled
            for got, want in zip(kernel_out, ref_out, strict=True):
                np.testing.assert_allclose(got, want, rtol=0, atol=2e-5)

        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(profile_dispatch=True):
            _call(fw, arrays, options, "fp32")
        keys = [k for k in metal_ssm.get_dispatch_telemetry() if k[0] == name]
        assert len(keys) == 1 and keys[0][1] == "block_step" and keys[0][5] != "reference"

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_reference_matches_float64_recurrence(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(13)
        for case in CASES[1:5]:
            arrays, options = _make_case(rng, case)
            got = _invoke(ref_gated_deltanet_block_step, _to_framework(fw, arrays, "fp32"), options)
            want = _expected(arrays, options)
            for g, w in zip(got, want, strict=True):
                assert _rel(fw.npy(g), w) < 2e-5, case

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_validation_errors(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(1)
        arrays, options = _make_case(rng, SMALL_CASE)

        def call(**overrides: Any) -> Any:
            a = {**arrays, **{k: v for k, v in overrides.items() if k in arrays}}
            o = {**options, **{k: v for k, v in overrides.items() if k not in arrays}}
            return _call(fw, a, o, "fp32")

        bad_layouts = {
            "qkv": arrays["qkv"][:, :-1],
            "a": arrays["a"][:, :-1],
            "b": arrays["b"][:1],
            "conv_state": arrays["conv_state"][:, :, :-1],
            "state": arrays["state"][0],
            "conv_weight": arrays["conv_weight"][:-1],
            "conv_bias": arrays["conv_bias"][:-1],
            "gate": arrays["gate"][:, :-1],
            "A": arrays["A"][:-1],
            "dt_bias": arrays["dt_bias"][:-1],
            "norm_weight": arrays["norm_weight"][:-1],
        }
        for name, bad in bad_layouts.items():
            with pytest.raises(InvalidInputLayoutError):
                call(**{name: bad})
        # A bias for the decay only makes sense together with A.
        with pytest.raises(InvalidInputLayoutError):
            call(A=None)

        # Three key heads do not divide four value heads.
        h_v, k_dim, v_dim = arrays["state"].shape[1:]
        odd_ch = 2 * 3 * k_dim + h_v * v_dim
        with pytest.raises(InvalidInputLayoutError):
            call(
                qkv=np.zeros((2, odd_ch), np.float32),
                conv_state=np.zeros((2, odd_ch, 3), np.float32),
                conv_weight=np.zeros((odd_ch, 4), np.float32),
                conv_bias=None,
            )

        wide = np.zeros((arrays["conv_weight"].shape[0], 5), np.float32)
        with pytest.raises(UnsupportedConfigurationError):
            call(conv_weight=wide, conv_state=np.zeros((2, wide.shape[0], 4), np.float32))
        with pytest.raises(UnsupportedConfigurationError):
            call(conv_activation="relu")

        # Mixed IO dtypes are rejected rather than silently cast.
        t = _to_framework(fw, arrays, "fp32")
        with pytest.raises(metal_ssm.exceptions.MetalSSMError):
            _invoke(
                ops.gated_deltanet_block_step,
                {**t, "conv_state": fw.arr(arrays["conv_state"], "fp16")},
                options,
            )
