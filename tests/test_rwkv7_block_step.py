from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import metal_ssm
from metal_ssm import ops
from metal_ssm.exceptions import InvalidInputLayoutError
from metal_ssm.reference import ref_rwkv7_block_step

FRAMEWORKS = [
    pytest.param("mlx", marks=pytest.mark.requires_mlx),
    pytest.param("torch", marks=pytest.mark.requires_torch_mps),
]

# Relative max-error budgets against the float64 recurrence: (output, state). The state is
# fp32 for every IO dtype, so its budget does not depend on the dtype.
TOLERANCES = {"fp32": (2e-5, 1e-5), "fp16": (4e-3, 1e-5), "bf16": (3e-2, 1e-5)}

W_SCALE = -0.6065306597126334

# batch, heads, K, V, value mix, gate, groupnorm, norm weight, norm bias, flat r_k
CASES = [
    (1, 12, 64, 64, True, True, True, True, True, False),
    (3, 4, 64, 64, False, False, True, True, True, True),
    (2, 3, 32, 48, True, True, False, False, False, False),
    (2, 2, 128, 100, True, False, True, False, False, False),
    (5, 2, 32, 7, False, True, True, True, False, True),
    (2, 2, 64, 200, True, True, True, False, True, False),
    (17, 1, 32, 33, True, True, True, True, True, False),
]
SMALL_CASE = (2, 3, 32, 24, True, True, True, True, True, False)

TENSOR_KEYS = ("r", "w", "k", "v", "a", "state", "k_k", "k_a", "r_k", "gate")
KEYWORD_KEYS = ("v_first", "v_gate", "norm_weight", "norm_bias")
# Parameters and the state stay fp32 when the IO dtype is half precision, as a model that
# keeps them in fp32 passes them.
FP32_KEYS = ("state", "k_k", "k_a", "r_k", "norm_weight", "norm_bias")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _np_block_step(
    r: np.ndarray,
    w: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    state: np.ndarray,
    k_k: np.ndarray,
    k_a: np.ndarray,
    r_k: np.ndarray,
    gate: np.ndarray | None = None,
    *,
    v_first: np.ndarray | None = None,
    v_gate: np.ndarray | None = None,
    w_scale: float = W_SCALE,
    groupnorm: bool = True,
    norm_weight: np.ndarray | None = None,
    norm_bias: np.ndarray | None = None,
    norm_eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Float64 RWKV-7 time-mixing decode step written independently of the library."""
    f64 = np.float64
    batch, heads, k_dim, v_dim = state.shape

    def hk(t: np.ndarray) -> np.ndarray:
        return t.astype(f64).reshape(-1, heads, k_dim)

    def hv(t: np.ndarray) -> np.ndarray:
        return t.astype(f64).reshape(-1, heads, v_dim)

    r64, k64 = hk(r), hk(k)
    decay = np.exp(w_scale * _sigmoid(hk(w)))
    lr = _sigmoid(hk(a))
    v64 = hv(v)
    if v_first is not None and v_gate is not None:
        v64 = v64 + (hv(v_first) - v64) * _sigmoid(hv(v_gate))
    kk = k64 * hk(k_k)
    kk = kk / np.maximum(np.sqrt((kk**2).sum(-1, keepdims=True)), 1e-12)
    k64 = k64 * (1.0 + (lr - 1.0) * hk(k_a))

    # One token of the generalized delta rule, per head with explicit matrices (K, V).
    next_state = np.empty(state.shape, f64)
    out = np.empty((batch, heads, v_dim), f64)
    for i in range(batch):
        for h in range(heads):
            s = state[i, h].astype(f64)
            removed = kk[i, h] @ s
            s = decay[i, h][:, None] * s - np.outer(kk[i, h] * lr[i, h], removed)
            s = s + np.outer(k64[i, h], v64[i, h])
            next_state[i, h] = s
            out[i, h] = r64[i, h] @ s

    if groupnorm:
        out = out - out.mean(-1, keepdims=True)
        out = out / np.sqrt((out**2).mean(-1, keepdims=True) + norm_eps)
        if norm_weight is not None:
            out = out * hv(norm_weight)
        if norm_bias is not None:
            out = out + hv(norm_bias)
    out = out + (r64 * k64 * hk(r_k)).sum(-1, keepdims=True) * v64
    if gate is not None:
        out = out * hv(gate)
    return out.reshape(batch, heads * v_dim), next_state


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
    batch, heads, k_dim, v_dim, vmix, gate, gnorm, norm_w, norm_b, flat_rk = case
    key_dim, val_dim = heads * k_dim, heads * v_dim

    def rand(shape: tuple[int, ...], scale: float = 1.0) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    arrays = {
        "r": rand((batch, key_dim)),
        "w": rand((batch, key_dim), 2.0),
        "k": rand((batch, key_dim)),
        "v": rand((batch, val_dim)),
        "a": rand((batch, key_dim), 2.0),
        "state": rand((batch, heads, k_dim, v_dim), 0.5),
        "k_k": 0.7 + rand((key_dim,), 0.2),
        "k_a": 1.0 + rand((key_dim,), 0.2),
        "r_k": rand((key_dim,) if flat_rk else (heads, k_dim), 0.2),
        "gate": rand((batch, val_dim)) if gate else None,
        "v_first": rand((batch, val_dim)) if vmix else None,
        "v_gate": rand((batch, val_dim)) if vmix else None,
        "norm_weight": 1.0 + rand((val_dim,), 0.2) if norm_w else None,
        "norm_bias": rand((val_dim,), 0.2) if norm_b else None,
    }
    # The RWKV-7 model passes head_dim * 1e-5 to its GroupNorm.
    options = {"groupnorm": gnorm, "norm_eps": k_dim * 1e-5}
    return arrays, options


def _to_framework(
    fw: _Framework, arrays: dict[str, Any], dtype_name: str, *, fp32_params: bool = True
) -> dict[str, Any]:
    return {
        k: fw.arr(v, "fp32" if (fp32_params and k in FP32_KEYS) else dtype_name)
        for k, v in arrays.items()
    }


def _invoke(fn: Any, t: dict[str, Any], options: dict) -> Any:
    return fn(*(t[k] for k in TENSOR_KEYS), **{k: t[k] for k in KEYWORD_KEYS}, **options)


def _call(fw: _Framework, arrays: dict[str, Any], options: dict, dtype_name: str) -> Any:
    return _invoke(ops.rwkv7_block_step, _to_framework(fw, arrays, dtype_name), options)


def _expected(arrays: dict[str, Any], options: dict) -> Any:
    return _invoke(_np_block_step, arrays, options)


def _rounded(fw: _Framework, t: dict[str, Any]) -> dict[str, Any]:
    """Inputs as the kernel sees them: rounded to the dtype they were passed in."""
    return {k: None if v is None else fw.npy(v) for k, v in t.items()}


def _rel(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.abs(actual - expected).max() / (np.abs(expected).max() + 1e-12))


class TestRWKV7BlockStepParity:
    @pytest.mark.parametrize("framework", FRAMEWORKS)
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    def test_matches_float64_recurrence(self, framework: str, dtype_name: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(7)
        tol_out, tol_state = TOLERANCES[dtype_name]
        for case in CASES:
            arrays, options = _make_case(rng, case)
            t = _to_framework(fw, arrays, dtype_name)
            out, next_state = _invoke(ops.rwkv7_block_step, t, options)
            exp_out, exp_state = _expected(_rounded(fw, t), options)

            assert tuple(out.shape) == exp_out.shape, case
            assert tuple(next_state.shape) == exp_state.shape, case
            assert out.dtype == fw.dtypes[dtype_name], case
            assert next_state.dtype == fw.dtypes["fp32"], case
            assert _rel(fw.npy(out), exp_out) < tol_out, case
            assert _rel(fw.npy(next_state), exp_state) < tol_state, case

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    @pytest.mark.parametrize("dtype_name", ["fp16", "bf16"])
    def test_half_precision_parameters_and_state(self, framework: str, dtype_name: str) -> None:
        """Parameters and the state may also arrive in the IO dtype; the state returns fp32."""
        fw = _Framework(framework)
        rng = np.random.default_rng(17)
        tol_out, _ = TOLERANCES[dtype_name]
        for case in (CASES[0], CASES[2], SMALL_CASE):
            arrays, options = _make_case(rng, case)
            t = _to_framework(fw, arrays, dtype_name, fp32_params=False)
            assert t["state"].dtype == fw.dtypes[dtype_name]
            out, next_state = _invoke(ops.rwkv7_block_step, t, options)
            exp_out, exp_state = _expected(_rounded(fw, t), options)
            assert out.dtype == fw.dtypes[dtype_name]
            assert next_state.dtype == fw.dtypes["fp32"]
            assert _rel(fw.npy(out), exp_out) < tol_out, case
            assert _rel(fw.npy(next_state), exp_state) < 1e-5, case

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_decode_chain_matches_separate_ops(self, framework: str) -> None:
        """The fused step against ``ops.rwkv7`` with ``T = 1`` and the model's formulas."""
        fw = _Framework(framework)
        rng = np.random.default_rng(11)
        batch, heads, k_dim, v_dim = 2, 6, 64, 48
        key_dim, val_dim = heads * k_dim, heads * v_dim
        eps = k_dim * 1e-5
        arrays, _ = _make_case(rng, (batch, heads, k_dim, v_dim, 1, 1, 1, 1, 1, 0))
        params = {k: fw.arr(arrays[k]) for k in ("k_k", "k_a", "r_k", "norm_weight", "norm_bias")}

        def rand(shape: tuple[int, ...], scale: float = 1.0) -> np.ndarray:
            return (rng.standard_normal(shape) * scale).astype(np.float32)

        state_f = state_c = fw.arr(arrays["state"])
        for _ in range(24):
            r, k = rand((batch, key_dim)), rand((batch, key_dim))
            w, a = rand((batch, key_dim), 2.0), rand((batch, key_dim), 2.0)
            v, v_first = rand((batch, val_dim)), rand((batch, val_dim))
            v_gate, gate = rand((batch, val_dim)), rand((batch, val_dim))

            out_f, state_f = ops.rwkv7_block_step(
                fw.arr(r),
                fw.arr(w),
                fw.arr(k),
                fw.arr(v),
                fw.arr(a),
                state_f,
                params["k_k"],
                params["k_a"],
                params["r_k"],
                fw.arr(gate),
                v_first=fw.arr(v_first),
                v_gate=fw.arr(v_gate),
                norm_weight=params["norm_weight"],
                norm_bias=params["norm_bias"],
                norm_eps=eps,
            )

            # RWKV7Attention.forward for one token, fp32 numpy around ops.rwkv7.
            f32 = np.float32
            decay = (W_SCALE * _sigmoid(w)).astype(f32)
            lr = _sigmoid(a).astype(f32)
            v_mix = (v + (v_first - v) * _sigmoid(v_gate)).astype(f32)
            kk = (k * arrays["k_k"]).reshape(batch, heads, k_dim)
            kk = kk / np.maximum(np.sqrt((kk**2).sum(-1, keepdims=True)), 1e-12)
            k_adj = (k + k * (lr - 1.0) * arrays["k_a"]).astype(f32)
            shape_k = (batch, 1, heads, k_dim)
            y, state_c = ops.rwkv7(
                fw.arr(r.reshape(shape_k)),
                fw.arr(decay.reshape(shape_k)),
                fw.arr(k_adj.reshape(shape_k)),
                fw.arr(v_mix.reshape(batch, 1, heads, v_dim)),
                fw.arr((-kk).reshape(shape_k).astype(f32)),
                fw.arr((kk * lr.reshape(kk.shape)).reshape(shape_k).astype(f32)),
                scale=1.0,
                initial_state=state_c,
                return_final_state=True,
            )
            o = fw.npy(y).reshape(batch, heads, v_dim).astype(np.float64)
            o = o - o.mean(-1, keepdims=True)
            o = o / np.sqrt((o**2).mean(-1, keepdims=True) + eps)
            o = o.reshape(batch, val_dim) * arrays["norm_weight"] + arrays["norm_bias"]
            corr = (r * k_adj).reshape(batch, heads, k_dim) * arrays["r_k"]
            corr = corr.sum(-1, keepdims=True) * v_mix.reshape(batch, heads, v_dim)
            out_c = (o + corr.reshape(batch, val_dim)) * gate
            assert _rel(fw.npy(out_f), out_c) < 1e-4

        assert _rel(fw.npy(state_f), fw.npy(state_c)) < 1e-4

    @pytest.mark.requires_torch_mps
    def test_matches_model_attention_layer(self) -> None:
        """Token by token against ``RWKV7Attention.forward`` over a whole sequence."""
        torch = pytest.importorskip("torch")
        pytest.importorskip("transformers")
        from metal_ssm.models.rwkv7 import RWKV7Attention

        torch.manual_seed(0)
        batch, seq_len, hidden, head_dim = 2, 12, 256, 64
        for layer_idx in (0, 1):
            attn = RWKV7Attention(
                hidden_size=hidden, head_dim=head_dim, layer_idx=layer_idx, num_hidden_layers=2
            )
            with torch.no_grad():
                for p in attn.parameters():
                    p.add_(torch.randn_like(p) * 0.1)
            attn = attn.to("mps").eval()
            x = torch.randn(batch, seq_len, hidden, device="mps")
            v_first_seq = torch.randn(batch, seq_len, hidden, device="mps")
            with torch.no_grad():
                want = attn(x, v_first=None if layer_idx == 0 else v_first_seq)[0]

                state = torch.zeros(batch, hidden // head_dim, head_dim, head_dim, device="mps")
                prev = torch.zeros(batch, hidden, device="mps")
                for t in range(seq_len):
                    xt = x[:, t]
                    delta = prev - xt
                    prev = xt
                    xr, xw, xk, xv, xa, xg = (
                        torch.addcmul(xt, delta, getattr(attn, name).view(-1))
                        for name in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g")
                    )
                    out, state = ops.rwkv7_block_step(
                        attn.r_proj(xr),
                        attn.w_lora(xw),
                        attn.k_proj(xk),
                        attn.v_proj(xv),
                        attn.a_lora(xa),
                        state,
                        attn.k_k,
                        attn.k_a,
                        attn.r_k,
                        attn.g_lora(xg),
                        v_first=None if layer_idx == 0 else v_first_seq[:, t],
                        v_gate=None if layer_idx == 0 else attn.v_lora(xv),
                        norm_weight=attn.g_norm.weight,
                        norm_bias=attn.g_norm.bias,
                        norm_eps=attn.g_norm.eps,
                    )
                    got = attn.o_proj(out)
                    scale = float(want[:, t].abs().max())
                    assert float((got - want[:, t]).abs().max()) < 2e-4 * scale, (layer_idx, t)

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_w_scale_eps_and_saturated_inputs(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(3)
        arrays, options = _make_case(rng, SMALL_CASE)
        for extra in ({"w_scale": -1.5}, {"norm_eps": 0.25}, {"w_scale": -0.1, "norm_eps": 1e-7}):
            opts = {**options, **extra}
            out, state = _call(fw, arrays, opts, "fp32")
            exp_out, exp_state = _expected(arrays, opts)
            assert _rel(fw.npy(out), exp_out) < 2e-5, extra
            assert _rel(fw.npy(state), exp_state) < 1e-5, extra

        # Saturated sigmoids and an all-zero key (its normalization divides by the floor).
        sat = {k: None if v is None else v.copy() for k, v in arrays.items()}
        sat["w"][0], sat["a"][0], sat["v_gate"][0] = 80.0, -80.0, 80.0
        sat["w"][1], sat["a"][1], sat["v_gate"][1] = -80.0, 80.0, -80.0
        sat["k"][1, :32] = 0.0
        out, state = _call(fw, sat, options, "fp32")
        exp_out, exp_state = _expected(sat, options)
        assert np.isfinite(fw.npy(out)).all() and np.isfinite(fw.npy(state)).all()
        assert _rel(fw.npy(out), exp_out) < 2e-5
        assert _rel(fw.npy(state), exp_state) < 1e-5

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_empty_batch(self, framework: str) -> None:
        fw = _Framework(framework)
        heads, k_dim, v_dim = 3, 32, 16

        def z(*shape: int) -> Any:
            return fw.arr(np.zeros(shape, np.float32))

        out, state = ops.rwkv7_block_step(
            z(0, heads * k_dim),
            z(0, heads * k_dim),
            z(0, heads * k_dim),
            z(0, heads * v_dim),
            z(0, heads * k_dim),
            z(0, heads, k_dim, v_dim),
            z(heads * k_dim),
            z(heads * k_dim),
            z(heads, k_dim),
        )
        assert tuple(out.shape) == (0, heads * v_dim)
        assert tuple(state.shape) == (0, heads, k_dim, v_dim)


class TestRWKV7BlockStepInputHandling:
    @pytest.mark.requires_torch_mps
    def test_torch_views_inputs_untouched_and_no_grad(self) -> None:
        import torch

        fw = _Framework("torch")
        rng = np.random.default_rng(5)
        arrays, options = _make_case(rng, SMALL_CASE)
        t = _to_framework(fw, arrays, "fp32")
        expected = _invoke(ops.rwkv7_block_step, t, options)

        # Storage offsets and non-contiguous layouts must not change the result.
        r_big = torch.zeros((5, t["r"].shape[1]), device="mps")
        r_big[2:4] = t["r"]
        wa_nc = torch.stack([t["w"], t["a"]], dim=-1)
        state_big = torch.zeros((3, *t["state"].shape[1:]), device="mps")
        state_big[1:] = t["state"]
        state_nc = t["state"].transpose(2, 3).contiguous().transpose(2, 3)
        rk_nc = t["r_k"].t().contiguous().t()
        kk_big = torch.zeros((t["k_k"].shape[0] + 3,), device="mps")
        kk_big[3:] = t["k_k"]
        assert not wa_nc[..., 0].is_contiguous() and not rk_nc.is_contiguous()
        assert not state_nc.is_contiguous()

        for state_view in (state_big[1:], state_nc):
            state_before = state_view.clone()
            views = {
                **t,
                "r": r_big[2:4].requires_grad_(True),
                "w": wa_nc[..., 0],
                "a": wa_nc[..., 1],
                "state": state_view,
                "r_k": rk_nc.requires_grad_(True),
                "k_k": kk_big[3:],
            }
            got = _invoke(ops.rwkv7_block_step, views, options)
            for g, e in zip(got, expected, strict=True):
                assert not g.requires_grad
                np.testing.assert_allclose(fw.npy(g), fw.npy(e), rtol=0, atol=1e-5)
            assert torch.equal(state_view, state_before)

    @pytest.mark.requires_mlx
    def test_mlx_views_and_inputs_untouched(self) -> None:
        import mlx.core as mx

        fw = _Framework("mlx")
        rng = np.random.default_rng(5)
        arrays, options = _make_case(rng, SMALL_CASE)
        t = _to_framework(fw, arrays, "fp32")
        expected = _invoke(ops.rwkv7_block_step, t, options)

        views = {
            **t,
            "r": mx.concatenate([mx.zeros_like(t["r"]), t["r"]])[2:],
            "w": mx.stack([t["w"], t["a"]], axis=-1)[..., 0],
            "state": mx.transpose(
                mx.array(arrays["state"].transpose(0, 1, 3, 2).copy()), (0, 1, 3, 2)
            ),
            "r_k": mx.array(np.ascontiguousarray(arrays["r_k"].T)).T,
        }
        got = _invoke(ops.rwkv7_block_step, views, options)
        for g, e in zip(got, expected, strict=True):
            np.testing.assert_allclose(fw.npy(g), fw.npy(e), rtol=0, atol=1e-5)
        np.testing.assert_array_equal(fw.npy(views["state"]), arrays["state"])


class TestRWKV7BlockStepRoutingAndValidation:
    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_disabled_op_uses_reference_and_records_telemetry(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(9)
        arrays, options = _make_case(rng, SMALL_CASE)
        kernel_out = [fw.npy(o) for o in _call(fw, arrays, options, "fp32")]
        name = "rwkv7_block_step"

        for disabled in (name, "rwkv7", "all"):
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
        with metal_ssm.override_config(profile_dispatch=True, check_faults=True):
            _call(fw, arrays, options, "fp32")
        keys = [k for k in metal_ssm.get_dispatch_telemetry() if k[0] == name]
        assert len(keys) == 1 and keys[0][1] == "block_step" and keys[0][5] != "reference"

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_unsupported_shapes_use_reference(self, framework: str) -> None:
        """Key widths without a kernel and very wide value heads run the reference."""
        fw = _Framework(framework)
        rng = np.random.default_rng(21)
        name = "rwkv7_block_step"
        for case in (
            (2, 3, 48, 20, True, True, True, True, True, False),
            (1, 2, 16, 16, False, True, True, False, False, True),
            (1, 1, 32, 1100, True, False, True, True, False, False),
        ):
            arrays, options = _make_case(rng, case)
            metal_ssm.reset_dispatch_telemetry()
            with metal_ssm.override_config(profile_dispatch=True):
                out, state = _call(fw, arrays, options, "fp32")
            keys = [k for k in metal_ssm.get_dispatch_telemetry() if k[0] == name]
            assert [k[5] for k in keys] == ["reference"], case
            exp_out, exp_state = _expected(arrays, options)
            assert _rel(fw.npy(out), exp_out) < 2e-5, case
            assert _rel(fw.npy(state), exp_state) < 1e-5, case

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_reference_matches_float64_recurrence(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(13)
        for case in CASES[1:5]:
            arrays, options = _make_case(rng, case)
            got = _invoke(ref_rwkv7_block_step, _to_framework(fw, arrays, "fp32"), options)
            want = _expected(arrays, options)
            for g, w in zip(got, want, strict=True):
                assert _rel(fw.npy(g), w) < 2e-5, case

    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_validation_errors(self, framework: str) -> None:
        fw = _Framework(framework)
        rng = np.random.default_rng(1)
        arrays, options = _make_case(rng, SMALL_CASE)

        def call(**overrides: Any) -> Any:
            return _call(fw, {**arrays, **overrides}, options, "fp32")

        bad_layouts = {
            "r": arrays["r"][:, :-1],
            "w": arrays["w"][:1],
            "k": arrays["k"][:, :-1],
            "v": arrays["v"][:, :-1],
            "a": arrays["a"].reshape(2, 3, 32),
            "state": arrays["state"][0],
            "k_k": arrays["k_k"][:-1],
            "k_a": arrays["k_a"].reshape(3, 32),
            "r_k": arrays["r_k"][:, :-1],
            "gate": arrays["gate"][:, :-1],
            "v_first": arrays["v_first"][:1],
            "v_gate": arrays["v_gate"][:, :-1],
            "norm_weight": arrays["norm_weight"][:24],
            "norm_bias": arrays["norm_bias"][:-1],
        }
        for name, bad in bad_layouts.items():
            with pytest.raises(InvalidInputLayoutError):
                call(**{name: bad})
        # The value mix needs both the first layer's value and its gate.
        with pytest.raises(InvalidInputLayoutError):
            call(v_first=None)
        with pytest.raises(InvalidInputLayoutError):
            call(v_gate=None)

        # Mixed IO dtypes are rejected rather than silently cast.
        t = _to_framework(fw, arrays, "fp32")
        for name in ("w", "v", "gate", "v_gate"):
            with pytest.raises(metal_ssm.exceptions.MetalSSMError):
                _invoke(ops.rwkv7_block_step, {**t, name: fw.arr(arrays[name], "fp16")}, options)
        # A half-precision parameter with fp32 IO is not a supported mix either.
        with pytest.raises(metal_ssm.exceptions.MetalSSMError):
            _invoke(ops.rwkv7_block_step, {**t, "k_k": fw.arr(arrays["k_k"], "fp16")}, options)
