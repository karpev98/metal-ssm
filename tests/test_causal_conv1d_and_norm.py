from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

import metal_ssm
from metal_ssm.reference import (
    ref_causal_conv1d,
    ref_causal_conv1d_update,
    ref_rmsnorm_gated,
)


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _np_causal_conv1d_ref(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    activation: Literal["none", "silu", "swish"] = "silu",
    initial_state: np.ndarray | None = None,
    return_final_state: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    x64 = x.astype(np.float64)
    w64 = weight.astype(np.float64)
    b, seq_len, c = x64.shape
    _, k = w64.shape

    if initial_state is not None:
        hist = np.transpose(initial_state.astype(np.float64), (0, 2, 1))
    else:
        hist = np.zeros((b, k - 1, c), dtype=np.float64)

    padded = np.concatenate([hist, x64], axis=1)
    out = np.zeros((b, seq_len, c), dtype=np.float64)
    for d in range(k):
        # d=0 multiplies x[t] with w[:, k - 1], d=k-1 multiplies x[t - (k - 1)] with w[:, 0]
        slice_x = padded[:, (k - 1 - d) : (k - 1 - d + seq_len), :]
        out += slice_x * w64[:, k - 1 - d][None, None, :]

    if bias is not None:
        out += bias.astype(np.float64)[None, None, :]

    if activation in ("silu", "swish"):
        out = _silu_np(out)
    elif activation != "none":
        raise ValueError(f"Unexpected activation: {activation}")

    if return_final_state:
        final_state = np.transpose(padded[:, -(k - 1) :, :], (0, 2, 1))
        return out, final_state
    return out


def _np_rmsnorm_gated_ref(
    x: np.ndarray,
    z: np.ndarray | None = None,
    weight: np.ndarray | None = None,
    *,
    eps: float = 1e-5,
    group_size: int | None = None,
    norm_before_gate: bool = True,
) -> np.ndarray:
    x64 = x.astype(np.float64)
    orig_shape = x64.shape
    d = orig_shape[-1]
    g_size = d if group_size is None else group_size
    num_groups = d // g_size

    xg = x64.reshape(-1, num_groups, g_size)
    zg = z.astype(np.float64).reshape(-1, num_groups, g_size) if z is not None else None
    wg = weight.astype(np.float64).reshape(1, num_groups, g_size) if weight is not None else 1.0

    if norm_before_gate:
        u = xg
        rstd = 1.0 / np.sqrt(np.mean(u * u, axis=-1, keepdims=True) + eps)
        y = u * rstd * wg
        if zg is not None:
            y = y * _silu_np(zg)
    else:
        u = xg * _silu_np(zg) if zg is not None else xg
        rstd = 1.0 / np.sqrt(np.mean(u * u, axis=-1, keepdims=True) + eps)
        y = u * rstd * wg

    return y.reshape(orig_shape)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    norm_a = float(np.linalg.norm(af))
    norm_b = float(np.linalg.norm(bf))
    if norm_a == 0.0 and norm_b == 0.0:
        return 1.0
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (norm_a * norm_b))


def _assert_parity(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    dtype_name: str,
    strict_fp32_grad: bool = False,
    label: str = "",
) -> None:
    assert np.all(np.isfinite(actual)), f"{label}: found NaN/Inf in actual output"
    actual64 = actual.astype(np.float64)
    expected64 = expected.astype(np.float64)

    if strict_fp32_grad:
        max_abs = float(np.max(np.abs(actual64 - expected64)))
        cos = _cosine_similarity(actual64, expected64)
        assert max_abs <= 1e-4, f"{label}: fp32 max_abs_err {max_abs:.3e} > 1e-4"
        assert cos >= 0.99999, f"{label}: fp32 cos_sim {cos:.7f} < 0.99999"
        return

    bounds = {
        "fp32": (1e-4, 1e-3, 0.99999),
        "fp16": (5e-3, 1e-2, 0.9999),
        "bf16": (1e-2, 2e-2, 0.9999),
    }
    atol, rtol, min_cos = bounds[dtype_name]
    np.testing.assert_allclose(
        actual64,
        expected64,
        atol=atol,
        rtol=rtol,
        err_msg=f"{label} ({dtype_name}) violated atol={atol}, rtol={rtol}",
    )
    if expected64.size >= 4 and float(np.linalg.norm(expected64)) > 1e-6:
        cos = _cosine_similarity(actual64, expected64)
        assert cos >= min_cos, f"{label} ({dtype_name}): cos_sim {cos:.6f} < {min_cos}"


def _torch_to_np(t: object) -> np.ndarray:
    import torch

    assert isinstance(t, torch.Tensor)
    return t.detach().to(device="cpu", dtype=torch.float32).numpy()


def _mx_to_np(a: object) -> np.ndarray:
    import mlx.core as mx

    assert isinstance(a, mx.array)
    mx.eval(a)
    return np.array(a.astype(mx.float32), copy=True)


# =============================================================================
# 1. Causal Conv1D Forward Prefill & Rolling Update Equivalence
# =============================================================================


class TestCausalConv1DForwardAndStep:
    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("seq_len", [1, 3, 64, 1025, 8192])
    @pytest.mark.parametrize("conv_width", [2, 3, 4])
    def test_torch_prefill_sequence_lengths_and_widths(
        self,
        seq_len: int,
        conv_width: int,
        hardware_tier_override: str,
    ) -> None:
        import torch

        rng = np.random.default_rng(100 + seq_len + conv_width)
        b = 1 if seq_len == 8192 else 2
        c = 16 if seq_len == 8192 else 24

        x_np = rng.standard_normal((b, seq_len, c)).astype(np.float32) * 0.5
        w_np = rng.standard_normal((c, conv_width)).astype(np.float32) * 0.3
        bias_np = rng.standard_normal((c,)).astype(np.float32) * 0.1
        init_np = rng.standard_normal((b, c, conv_width - 1)).astype(np.float32) * 0.4

        ref_out, ref_state = _np_causal_conv1d_ref(
            x_np,
            w_np,
            bias_np,
            activation="silu",
            initial_state=init_np,
            return_final_state=True,
        )

        x_t = torch.tensor(x_np, device="mps", dtype=torch.float16)
        w_t = torch.tensor(w_np, device="mps", dtype=torch.float16)
        b_t = torch.tensor(bias_np, device="mps", dtype=torch.float16)
        init_t = torch.tensor(init_np, device="mps", dtype=torch.float16)

        out_t, state_t = metal_ssm.ops.causal_conv1d(
            x_t,
            w_t,
            b_t,
            activation="silu",
            initial_state=init_t,
            return_final_state=True,
        )
        _assert_parity(
            _torch_to_np(out_t),
            ref_out,
            dtype_name="fp16",
            label=f"torch_conv_fwd[L={seq_len},K={conv_width},{hardware_tier_override}]",
        )
        _assert_parity(
            _torch_to_np(state_t),
            ref_state,
            dtype_name="fp16",
            label=f"torch_conv_state[L={seq_len},K={conv_width},{hardware_tier_override}]",
        )

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize("seq_len", [1, 3, 64, 1025, 8192])
    @pytest.mark.parametrize("conv_width", [2, 3, 4])
    def test_mlx_prefill_sequence_lengths_and_widths(
        self,
        seq_len: int,
        conv_width: int,
        hardware_tier_override: str,
    ) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(200 + seq_len + conv_width)
        b = 1 if seq_len == 8192 else 2
        c = 16 if seq_len == 8192 else 24

        x_np = rng.standard_normal((b, seq_len, c)).astype(np.float32) * 0.5
        w_np = rng.standard_normal((c, conv_width)).astype(np.float32) * 0.3
        bias_np = rng.standard_normal((c,)).astype(np.float32) * 0.1
        init_np = rng.standard_normal((b, c, conv_width - 1)).astype(np.float32) * 0.4

        ref_out, ref_state = _np_causal_conv1d_ref(
            x_np,
            w_np,
            bias_np,
            activation="silu",
            initial_state=init_np,
            return_final_state=True,
        )

        x_mx = mx.array(x_np, dtype=mx.float16)
        w_mx = mx.array(w_np, dtype=mx.float16)
        b_mx = mx.array(bias_np, dtype=mx.float16)
        init_mx = mx.array(init_np, dtype=mx.float16)

        out_mx, state_mx = metal_ssm.ops.causal_conv1d(
            x_mx,
            w_mx,
            b_mx,
            activation="silu",
            initial_state=init_mx,
            return_final_state=True,
        )
        _assert_parity(
            _mx_to_np(out_mx),
            ref_out,
            dtype_name="fp16",
            label=f"mlx_conv_fwd[L={seq_len},K={conv_width},{hardware_tier_override}]",
        )
        _assert_parity(
            _mx_to_np(state_mx),
            ref_state,
            dtype_name="fp16",
            label=f"mlx_conv_state[L={seq_len},K={conv_width},{hardware_tier_override}]",
        )

    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("activation", ["none", "silu", "swish"])
    @pytest.mark.parametrize("use_bias", [False, True])
    @pytest.mark.parametrize("use_init_state", [False, True])
    @pytest.mark.parametrize("return_final_state", [False, True])
    def test_torch_conv_options_and_pure_ref(
        self,
        activation: Literal["none", "silu", "swish"],
        use_bias: bool,
        use_init_state: bool,
        return_final_state: bool,
    ) -> None:
        import torch

        rng = np.random.default_rng(301)
        b, seq_len, c, k = 2, 67, 20, 4
        x_np = rng.standard_normal((b, seq_len, c)).astype(np.float32) * 0.5
        w_np = rng.standard_normal((c, k)).astype(np.float32) * 0.3
        bias_np = rng.standard_normal((c,)).astype(np.float32) * 0.1 if use_bias else None
        init_np = (
            rng.standard_normal((b, c, k - 1)).astype(np.float32) * 0.4 if use_init_state else None
        )

        ref_res = _np_causal_conv1d_ref(
            x_np,
            w_np,
            bias_np,
            activation=activation,
            initial_state=init_np,
            return_final_state=return_final_state,
        )

        x_t = torch.tensor(x_np, device="mps", dtype=torch.float32)
        w_t = torch.tensor(w_np, device="mps", dtype=torch.float32)
        b_t = (
            torch.tensor(bias_np, device="mps", dtype=torch.float32)
            if bias_np is not None
            else None
        )
        init_t = (
            torch.tensor(init_np, device="mps", dtype=torch.float32)
            if init_np is not None
            else None
        )

        res = metal_ssm.ops.causal_conv1d(
            x_t,
            w_t,
            b_t,
            activation=activation,
            initial_state=init_t,
            return_final_state=return_final_state,
        )
        pure_res = ref_causal_conv1d(
            x_t,
            w_t,
            b_t,
            activation=activation,
            initial_state=init_t,
            return_final_state=return_final_state,
        )

        if return_final_state:
            assert (
                isinstance(res, tuple)
                and isinstance(ref_res, tuple)
                and isinstance(pure_res, tuple)
            )
            _assert_parity(
                _torch_to_np(res[0]), ref_res[0], dtype_name="fp32", label="conv_opt_out"
            )
            _assert_parity(
                _torch_to_np(res[1]), ref_res[1], dtype_name="fp32", label="conv_opt_state"
            )
            _assert_parity(
                _torch_to_np(pure_res[0]), ref_res[0], dtype_name="fp32", label="pure_conv_out"
            )
            _assert_parity(
                _torch_to_np(pure_res[1]), ref_res[1], dtype_name="fp32", label="pure_conv_state"
            )
        else:
            assert not isinstance(res, tuple) and isinstance(ref_res, np.ndarray)
            _assert_parity(_torch_to_np(res), ref_res, dtype_name="fp32", label="conv_opt_out")
            _assert_parity(
                _torch_to_np(pure_res), ref_res, dtype_name="fp32", label="pure_conv_out"
            )

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize("activation", ["none", "silu", "swish"])
    @pytest.mark.parametrize("use_bias", [False, True])
    @pytest.mark.parametrize("use_init_state", [False, True])
    def test_mlx_conv_options_and_pure_ref(
        self,
        activation: Literal["none", "silu", "swish"],
        use_bias: bool,
        use_init_state: bool,
    ) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(302)
        b, seq_len, c, k = 2, 67, 20, 3
        x_np = rng.standard_normal((b, seq_len, c)).astype(np.float32) * 0.5
        w_np = rng.standard_normal((c, k)).astype(np.float32) * 0.3
        bias_np = rng.standard_normal((c,)).astype(np.float32) * 0.1 if use_bias else None
        init_np = (
            rng.standard_normal((b, c, k - 1)).astype(np.float32) * 0.4 if use_init_state else None
        )

        ref_out, ref_state = _np_causal_conv1d_ref(
            x_np,
            w_np,
            bias_np,
            activation=activation,
            initial_state=init_np,
            return_final_state=True,
        )

        x_mx = mx.array(x_np, dtype=mx.float32)
        w_mx = mx.array(w_np, dtype=mx.float32)
        b_mx = mx.array(bias_np, dtype=mx.float32) if bias_np is not None else None
        init_mx = mx.array(init_np, dtype=mx.float32) if init_np is not None else None

        out_mx, state_mx = metal_ssm.ops.causal_conv1d(
            x_mx,
            w_mx,
            b_mx,
            activation=activation,
            initial_state=init_mx,
            return_final_state=True,
        )
        pure_out, pure_state = ref_causal_conv1d(
            x_mx,
            w_mx,
            b_mx,
            activation=activation,
            initial_state=init_mx,
            return_final_state=True,
        )
        _assert_parity(_mx_to_np(out_mx), ref_out, dtype_name="fp32", label="mlx_conv_opt")
        _assert_parity(_mx_to_np(state_mx), ref_state, dtype_name="fp32", label="mlx_state_opt")
        _assert_parity(_mx_to_np(pure_out), ref_out, dtype_name="fp32", label="mlx_pure_conv")
        _assert_parity(_mx_to_np(pure_state), ref_state, dtype_name="fp32", label="mlx_pure_state")

    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("conv_width", [2, 3, 4])
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    def test_torch_rolling_update_matches_full_prefill(
        self,
        conv_width: int,
        dtype_name: str,
        hardware_tier_override: str,
    ) -> None:
        import torch

        dtype_map = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        tdtype = dtype_map[dtype_name]
        rng = np.random.default_rng(400 + conv_width)
        b, seq_len, c = 2, 19, 16

        x_t = torch.tensor(rng.standard_normal((b, seq_len, c)), device="mps", dtype=tdtype)
        w_t = torch.tensor(rng.standard_normal((c, conv_width)) * 0.3, device="mps", dtype=tdtype)
        b_t = torch.tensor(rng.standard_normal((c,)) * 0.1, device="mps", dtype=tdtype)
        init_t = torch.tensor(
            rng.standard_normal((b, c, conv_width - 1)) * 0.4,
            device="mps",
            dtype=tdtype,
        )

        full_out, full_state = metal_ssm.ops.causal_conv1d(
            x_t,
            w_t,
            b_t,
            activation="silu",
            initial_state=init_t,
            return_final_state=True,
        )

        state = init_t.clone()
        step_outs = []
        for t in range(seq_len):
            # Alternate 2D (B, C) and 3D (B, 1, C) step inputs
            if t % 2 == 0:
                step_in = x_t[:, t, :]
                y_step, state = metal_ssm.ops.causal_conv1d_update(
                    step_in, state, w_t, b_t, activation="silu"
                )
                assert y_step.shape == (b, c)
                step_outs.append(y_step.unsqueeze(1))
            else:
                step_in = x_t[:, t : t + 1, :]
                y_step, state = metal_ssm.ops.causal_conv1d_update(
                    step_in, state, w_t, b_t, activation="silu"
                )
                assert y_step.shape == (b, 1, c)
                step_outs.append(y_step)

        stacked = torch.cat(step_outs, dim=1)
        _assert_parity(
            _torch_to_np(stacked),
            _torch_to_np(full_out),
            dtype_name=dtype_name,
            label=f"torch_rolling_step[K={conv_width},{dtype_name},{hardware_tier_override}]",
        )
        _assert_parity(
            _torch_to_np(state),
            _torch_to_np(full_state),
            dtype_name=dtype_name,
            label=f"torch_rolling_final_state[K={conv_width},{dtype_name}]",
        )

        # Verify pure reference step as well
        ref_y0, ref_s0 = ref_causal_conv1d_update(x_t[:, 0, :], init_t, w_t, b_t, activation="silu")
        _assert_parity(
            _torch_to_np(ref_y0),
            _torch_to_np(full_out[:, 0, :]),
            dtype_name=dtype_name,
            label="torch_pure_step",
        )
        assert ref_s0.shape == (b, c, conv_width - 1)

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize("conv_width", [2, 3, 4])
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    def test_mlx_rolling_update_matches_full_prefill(
        self,
        conv_width: int,
        dtype_name: str,
        hardware_tier_override: str,
    ) -> None:
        import mlx.core as mx

        dtype_map = {
            "fp32": mx.float32,
            "fp16": mx.float16,
            "bf16": mx.bfloat16,
        }
        mdtype = dtype_map[dtype_name]
        rng = np.random.default_rng(500 + conv_width)
        b, seq_len, c = 2, 19, 16

        x_mx = mx.array(rng.standard_normal((b, seq_len, c)).astype(np.float32)).astype(mdtype)
        w_mx = mx.array((rng.standard_normal((c, conv_width)) * 0.3).astype(np.float32)).astype(
            mdtype
        )
        b_mx = mx.array((rng.standard_normal((c,)) * 0.1).astype(np.float32)).astype(mdtype)
        init_mx = mx.array(
            (rng.standard_normal((b, c, conv_width - 1)) * 0.4).astype(np.float32)
        ).astype(mdtype)

        full_out, full_state = metal_ssm.ops.causal_conv1d(
            x_mx,
            w_mx,
            b_mx,
            activation="silu",
            initial_state=init_mx,
            return_final_state=True,
        )

        state = init_mx
        step_outs = []
        for t in range(seq_len):
            if t % 2 == 0:
                y_step, state = metal_ssm.ops.causal_conv1d_update(
                    x_mx[:, t, :], state, w_mx, b_mx, activation="silu"
                )
                assert y_step.shape == (b, c)
                step_outs.append(mx.expand_dims(y_step, axis=1))
            else:
                y_step, state = metal_ssm.ops.causal_conv1d_update(
                    x_mx[:, t : t + 1, :], state, w_mx, b_mx, activation="silu"
                )
                assert y_step.shape == (b, 1, c)
                step_outs.append(y_step)

        stacked = mx.concatenate(step_outs, axis=1)
        _assert_parity(
            _mx_to_np(stacked),
            _mx_to_np(full_out),
            dtype_name=dtype_name,
            label=f"mlx_rolling_step[K={conv_width},{dtype_name},{hardware_tier_override}]",
        )
        _assert_parity(
            _mx_to_np(state),
            _mx_to_np(full_state),
            dtype_name=dtype_name,
            label=f"mlx_rolling_final_state[K={conv_width},{dtype_name}]",
        )

        ref_y0, ref_s0 = ref_causal_conv1d_update(
            x_mx[:, 0, :], init_mx, w_mx, b_mx, activation="silu"
        )
        _assert_parity(
            _mx_to_np(ref_y0),
            _mx_to_np(full_out[:, 0, :]),
            dtype_name=dtype_name,
            label="mlx_pure_step",
        )
        assert ref_s0.shape == (b, c, conv_width - 1)


# =============================================================================
# 2. Causal Conv1D Backward Gradient Parity (fp32 vs float64 CPU, fp16 & bf16)
# =============================================================================


def _cpu_fp64_conv_grads(
    x_np: np.ndarray,
    w_np: np.ndarray,
    bias_np: np.ndarray | None,
    init_np: np.ndarray | None,
    dout_np: np.ndarray,
    dfinal_np: np.ndarray | None,
    activation: Literal["none", "silu", "swish"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    import torch
    import torch.nn.functional as F

    x = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
    b = (
        torch.tensor(bias_np, dtype=torch.float64, requires_grad=True)
        if bias_np is not None
        else None
    )
    init = (
        torch.tensor(init_np, dtype=torch.float64, requires_grad=True)
        if init_np is not None
        else None
    )

    batch, _seq_len, channels = x.shape
    k = w.shape[1]
    if init is not None:
        hist = init.transpose(1, 2)
    else:
        hist = torch.zeros((batch, k - 1, channels), dtype=torch.float64)

    padded = torch.cat([hist, x], dim=1)  # (B, L + K - 1, C)
    out = F.conv1d(
        padded.transpose(1, 2),
        w.unsqueeze(1),
        bias=b,
        groups=channels,
    ).transpose(1, 2)
    if activation in ("silu", "swish"):
        out = F.silu(out)

    loss = (out * torch.tensor(dout_np, dtype=torch.float64)).sum()
    if dfinal_np is not None:
        final_state = padded[:, -(k - 1) :, :].transpose(1, 2)
        loss = loss + (final_state * torch.tensor(dfinal_np, dtype=torch.float64)).sum()

    loss.backward()
    assert x.grad is not None and w.grad is not None
    return (
        x.grad.numpy(),
        w.grad.numpy(),
        b.grad.numpy() if b is not None and b.grad is not None else None,
        init.grad.numpy() if init is not None and init.grad is not None else None,
        out.detach().numpy(),
    )


class TestCausalConv1DBackwardParity:
    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("conv_width", [2, 3, 4])
    @pytest.mark.parametrize("activation", ["none", "silu"])
    @pytest.mark.parametrize("return_final_state", [False, True])
    def test_torch_fp32_backward_vs_cpu_float64(
        self,
        conv_width: int,
        activation: Literal["none", "silu"],
        return_final_state: bool,
        hardware_tier_override: str,
    ) -> None:
        import torch

        rng = np.random.default_rng(600 + conv_width)
        b, seq_len, c = 2, 263, 20  # 263 crosses the 256-token tile boundary!
        x_np = rng.standard_normal((b, seq_len, c)).astype(np.float32) * 0.5
        w_np = rng.standard_normal((c, conv_width)).astype(np.float32) * 0.3
        bias_np = rng.standard_normal((c,)).astype(np.float32) * 0.1
        init_np = rng.standard_normal((b, c, conv_width - 1)).astype(np.float32) * 0.4
        dout_np = rng.standard_normal((b, seq_len, c)).astype(np.float32) * 0.2
        dfinal_np = (
            rng.standard_normal((b, c, conv_width - 1)).astype(np.float32) * 0.2
            if return_final_state
            else None
        )

        dx_ref, dw_ref, db_ref, dinit_ref, out_ref = _cpu_fp64_conv_grads(
            x_np, w_np, bias_np, init_np, dout_np, dfinal_np, activation
        )

        x = torch.tensor(x_np, device="mps", dtype=torch.float32, requires_grad=True)
        w = torch.tensor(w_np, device="mps", dtype=torch.float32, requires_grad=True)
        bias = torch.tensor(bias_np, device="mps", dtype=torch.float32, requires_grad=True)
        init = torch.tensor(init_np, device="mps", dtype=torch.float32, requires_grad=True)
        dout = torch.tensor(dout_np, device="mps", dtype=torch.float32)

        if return_final_state:
            out, fstate = metal_ssm.ops.causal_conv1d(
                x,
                w,
                bias,
                activation=activation,
                initial_state=init,
                return_final_state=True,
            )
            assert dfinal_np is not None
            dfinal = torch.tensor(dfinal_np, device="mps", dtype=torch.float32)
            loss = (out * dout).sum() + (fstate * dfinal).sum()
        else:
            out = metal_ssm.ops.causal_conv1d(
                x,
                w,
                bias,
                activation=activation,
                initial_state=init,
                return_final_state=False,
            )
            loss = (out * dout).sum()

        loss.backward()
        assert x.grad is not None and w.grad is not None
        assert bias.grad is not None and init.grad is not None
        assert db_ref is not None and dinit_ref is not None

        _assert_parity(
            _torch_to_np(out),
            out_ref,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label="torch_fp32_out",
        )
        _assert_parity(
            _torch_to_np(x.grad),
            dx_ref,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label="torch_fp32_dx",
        )
        _assert_parity(
            _torch_to_np(w.grad),
            dw_ref,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label="torch_fp32_dw",
        )
        _assert_parity(
            _torch_to_np(bias.grad),
            db_ref,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label="torch_fp32_dbias",
        )
        _assert_parity(
            _torch_to_np(init.grad),
            dinit_ref,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label=f"torch_fp32_dinit[{hardware_tier_override}]",
        )

    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("dtype_name", ["fp16", "bf16"])
    @pytest.mark.parametrize("conv_width", [2, 4])
    def test_torch_low_precision_forward_and_backward_parity(
        self,
        dtype_name: str,
        conv_width: int,
        hardware_tier_override: str,
    ) -> None:
        import torch

        tdtype = torch.float16 if dtype_name == "fp16" else torch.bfloat16
        rng = np.random.default_rng(700 + conv_width)
        b, seq_len, c = 2, 260, 16

        x_t = torch.tensor(
            rng.standard_normal((b, seq_len, c)) * 0.5,
            device="mps",
            dtype=tdtype,
            requires_grad=True,
        )
        w_t = torch.tensor(
            rng.standard_normal((c, conv_width)) * 0.3,
            device="mps",
            dtype=tdtype,
            requires_grad=True,
        )
        b_t = torch.tensor(
            rng.standard_normal((c,)) * 0.1,
            device="mps",
            dtype=tdtype,
            requires_grad=True,
        )
        init_t = torch.tensor(
            rng.standard_normal((b, c, conv_width - 1)) * 0.4,
            device="mps",
            dtype=tdtype,
            requires_grad=True,
        )
        dout_t = torch.tensor(
            rng.standard_normal((b, seq_len, c)) * 0.2,
            device="mps",
            dtype=tdtype,
        )

        # Quantize inputs identically into float64 CPU reference
        dx_ref, dw_ref, db_ref, dinit_ref, out_ref = _cpu_fp64_conv_grads(
            _torch_to_np(x_t),
            _torch_to_np(w_t),
            _torch_to_np(b_t),
            _torch_to_np(init_t),
            _torch_to_np(dout_t),
            None,
            "silu",
        )

        out = metal_ssm.ops.causal_conv1d(x_t, w_t, b_t, activation="silu", initial_state=init_t)
        (out.float() * dout_t.float()).sum().backward()

        assert x_t.grad is not None and w_t.grad is not None
        assert b_t.grad is not None and init_t.grad is not None
        assert db_ref is not None and dinit_ref is not None

        tag = f"torch_{dtype_name}_K{conv_width}_{hardware_tier_override}"
        _assert_parity(_torch_to_np(out), out_ref, dtype_name=dtype_name, label=f"{tag}_out")
        _assert_parity(_torch_to_np(x_t.grad), dx_ref, dtype_name=dtype_name, label=f"{tag}_dx")
        _assert_parity(_torch_to_np(w_t.grad), dw_ref, dtype_name=dtype_name, label=f"{tag}_dw")
        _assert_parity(_torch_to_np(b_t.grad), db_ref, dtype_name=dtype_name, label=f"{tag}_dbias")
        _assert_parity(
            _torch_to_np(init_t.grad), dinit_ref, dtype_name=dtype_name, label=f"{tag}_dinit"
        )

    @pytest.mark.requires_mlx
    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    @pytest.mark.parametrize("conv_width", [2, 3, 4])
    def test_mlx_forward_and_backward_parity_mx_grad(
        self,
        dtype_name: str,
        conv_width: int,
        hardware_tier_override: str,
    ) -> None:
        import mlx.core as mx

        dtype_map = {
            "fp32": mx.float32,
            "fp16": mx.float16,
            "bf16": mx.bfloat16,
        }
        mdtype = dtype_map[dtype_name]
        rng = np.random.default_rng(800 + conv_width)
        b, seq_len, c = 2, 261, 16

        x_mx = mx.array((rng.standard_normal((b, seq_len, c)) * 0.5).astype(np.float32)).astype(
            mdtype
        )
        w_mx = mx.array((rng.standard_normal((c, conv_width)) * 0.3).astype(np.float32)).astype(
            mdtype
        )
        b_mx = mx.array((rng.standard_normal((c,)) * 0.1).astype(np.float32)).astype(mdtype)
        init_mx = mx.array(
            (rng.standard_normal((b, c, conv_width - 1)) * 0.4).astype(np.float32)
        ).astype(mdtype)
        dout_mx = mx.array((rng.standard_normal((b, seq_len, c)) * 0.2).astype(np.float32)).astype(
            mdtype
        )
        dfinal_mx = mx.array(
            (rng.standard_normal((b, c, conv_width - 1)) * 0.2).astype(np.float32)
        ).astype(mdtype)

        dx_ref, dw_ref, db_ref, dinit_ref, out_ref = _cpu_fp64_conv_grads(
            _mx_to_np(x_mx),
            _mx_to_np(w_mx),
            _mx_to_np(b_mx),
            _mx_to_np(init_mx),
            _mx_to_np(dout_mx),
            _mx_to_np(dfinal_mx),
            "silu",
        )

        def loss_fn(x_in: mx.array, w_in: mx.array, b_in: mx.array, init_in: mx.array) -> mx.array:
            y, fstate = metal_ssm.ops.causal_conv1d(
                x_in,
                w_in,
                b_in,
                activation="silu",
                initial_state=init_in,
                return_final_state=True,
            )
            return mx.sum(y.astype(mx.float32) * dout_mx.astype(mx.float32)) + mx.sum(
                fstate.astype(mx.float32) * dfinal_mx.astype(mx.float32)
            )

        out_mx, _ = metal_ssm.ops.causal_conv1d(
            x_mx, w_mx, b_mx, activation="silu", initial_state=init_mx, return_final_state=True
        )
        grads = mx.grad(loss_fn, argnums=(0, 1, 2, 3))(x_mx, w_mx, b_mx, init_mx)
        mx.eval(out_mx, *grads)

        assert db_ref is not None and dinit_ref is not None
        strict = dtype_name == "fp32"
        tag = f"mlx_{dtype_name}_K{conv_width}_{hardware_tier_override}"
        _assert_parity(
            _mx_to_np(out_mx),
            out_ref,
            dtype_name=dtype_name,
            strict_fp32_grad=strict,
            label=f"{tag}_out",
        )
        _assert_parity(
            _mx_to_np(grads[0]),
            dx_ref,
            dtype_name=dtype_name,
            strict_fp32_grad=strict,
            label=f"{tag}_dx",
        )
        _assert_parity(
            _mx_to_np(grads[1]),
            dw_ref,
            dtype_name=dtype_name,
            strict_fp32_grad=strict,
            label=f"{tag}_dw",
        )
        _assert_parity(
            _mx_to_np(grads[2]),
            db_ref,
            dtype_name=dtype_name,
            strict_fp32_grad=strict,
            label=f"{tag}_dbias",
        )
        _assert_parity(
            _mx_to_np(grads[3]),
            dinit_ref,
            dtype_name=dtype_name,
            strict_fp32_grad=strict,
            label=f"{tag}_dinit",
        )


# =============================================================================
# 3. View & Stride Safety (Non-Zero storage_offset Slices & Transposed Views)
# =============================================================================


class TestViewAndStrideSafety:
    @pytest.mark.requires_torch_mps
    def test_torch_nonzero_storage_offset_slice_and_transposed_views(
        self, hardware_tier_override: str
    ) -> None:
        import torch

        rng = np.random.default_rng(901)
        # 3a. Non-zero storage_offset sliced view: x[:, 13:525, :]
        x_full = torch.tensor(
            rng.standard_normal((2, 600, 24)) * 0.5,
            device="mps",
            dtype=torch.float32,
        )
        w = torch.tensor(
            rng.standard_normal((24, 4)) * 0.3,
            device="mps",
            dtype=torch.float32,
            requires_grad=True,
        )
        b = torch.tensor(
            rng.standard_normal((24,)) * 0.1,
            device="mps",
            dtype=torch.float32,
            requires_grad=True,
        )

        x_slice = x_full[:, 13:525, :].detach().requires_grad_(True)
        # Create a direct storage_offset > 0 view on MPS
        x_view = x_full.detach().clone().requires_grad_(True)
        x_sliced_view = x_view[:, 13:525, :]
        assert x_sliced_view.storage_offset() > 0

        y_view = metal_ssm.ops.causal_conv1d(x_sliced_view, w, b, activation="silu")
        y_contig = metal_ssm.ops.causal_conv1d(
            x_sliced_view.contiguous(), w.detach(), b.detach(), activation="silu"
        )
        ref_out = _np_causal_conv1d_ref(
            _torch_to_np(x_sliced_view.contiguous()),
            _torch_to_np(w),
            _torch_to_np(b),
            activation="silu",
        )
        assert isinstance(ref_out, np.ndarray)
        _assert_parity(
            _torch_to_np(y_view),
            ref_out,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label=f"torch_storage_offset_slice[{hardware_tier_override}]",
        )
        _assert_parity(
            _torch_to_np(y_view),
            _torch_to_np(y_contig),
            dtype_name="fp32",
            strict_fp32_grad=True,
            label="torch_slice_vs_contig",
        )

        y_view.sum().backward()
        assert x_view.grad is not None
        # Outside slice [13:525] gradients must be strictly zero!
        assert float(x_view.grad[:, :13, :].abs().max().item()) == 0.0
        assert float(x_view.grad[:, 525:, :].abs().max().item()) == 0.0
        _ = x_slice

        # 3b. Channel-first transposed view: x_bcl.transpose(1, 2)
        x_bcl_base = torch.tensor(
            rng.standard_normal((2, 24, 270)) * 0.5,
            device="mps",
            dtype=torch.float32,
            requires_grad=True,
        )
        x_transposed = x_bcl_base.transpose(1, 2)
        assert not x_transposed.is_contiguous()

        y_trans = metal_ssm.ops.causal_conv1d(
            x_transposed, w.detach(), b.detach(), activation="silu"
        )
        ref_trans = _np_causal_conv1d_ref(
            _torch_to_np(x_transposed.contiguous()),
            _torch_to_np(w),
            _torch_to_np(b),
            activation="silu",
        )
        assert isinstance(ref_trans, np.ndarray)
        _assert_parity(
            _torch_to_np(y_trans),
            ref_trans,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label=f"torch_transposed_bcl[{hardware_tier_override}]",
        )
        y_trans.sum().backward()
        assert x_bcl_base.grad is not None and torch.isfinite(x_bcl_base.grad).all()

        # Also check rmsnorm_gated on a sliced view with storage_offset > 0
        norm_slice = x_full[:, 13:525, :]
        assert norm_slice.storage_offset() > 0
        yn_slice = metal_ssm.ops.rmsnorm_gated(norm_slice)
        yn_contig = metal_ssm.ops.rmsnorm_gated(norm_slice.contiguous())
        _assert_parity(
            _torch_to_np(yn_slice),
            _torch_to_np(yn_contig),
            dtype_name="fp32",
            strict_fp32_grad=True,
            label="torch_rmsnorm_sliced_offset",
        )

    @pytest.mark.requires_mlx
    def test_mlx_nonzero_offset_slice_and_transposed_views(
        self, hardware_tier_override: str
    ) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(902)
        x_full_np = (rng.standard_normal((2, 600, 24)) * 0.5).astype(np.float32)
        w_np = (rng.standard_normal((24, 4)) * 0.3).astype(np.float32)
        b_np = (rng.standard_normal((24,)) * 0.1).astype(np.float32)

        x_full = mx.array(x_full_np)
        w_mx = mx.array(w_np)
        b_mx = mx.array(b_np)
        mx.eval(x_full, w_mx, b_mx)

        # 3a. Non-zero offset slice x[:, 13:525, :]
        x_slice = x_full[:, 13:525, :]
        y_slice = metal_ssm.ops.causal_conv1d(x_slice, w_mx, b_mx, activation="silu")
        ref_slice = _np_causal_conv1d_ref(x_full_np[:, 13:525, :], w_np, b_np, activation="silu")
        assert isinstance(ref_slice, np.ndarray)
        _assert_parity(
            _mx_to_np(y_slice),
            ref_slice,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label=f"mlx_sliced_offset[{hardware_tier_override}]",
        )

        # 3b. Channel-first transposed view mx.transpose(x_bcl, (0, 2, 1))
        x_bcl_np = (rng.standard_normal((2, 24, 270)) * 0.5).astype(np.float32)
        x_bcl = mx.array(x_bcl_np)
        mx.eval(x_bcl)
        x_trans = mx.transpose(x_bcl, (0, 2, 1))

        y_trans = metal_ssm.ops.causal_conv1d(x_trans, w_mx, b_mx, activation="silu")
        ref_trans = _np_causal_conv1d_ref(
            np.transpose(x_bcl_np, (0, 2, 1)), w_np, b_np, activation="silu"
        )
        assert isinstance(ref_trans, np.ndarray)
        _assert_parity(
            _mx_to_np(y_trans),
            ref_trans,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label=f"mlx_transposed_bcl[{hardware_tier_override}]",
        )

        def grad_over_transposed(arr_bcl: mx.array) -> mx.array:
            xt = mx.transpose(arr_bcl, (0, 2, 1))
            yt = metal_ssm.ops.causal_conv1d(xt, w_mx, b_mx, activation="silu")
            return mx.sum(yt)

        g_bcl = mx.grad(grad_over_transposed)(x_bcl)
        mx.eval(g_bcl)
        assert g_bcl.shape == (2, 24, 270)
        assert np.all(np.isfinite(_mx_to_np(g_bcl)))


# =============================================================================
# 4. TIER_M1 bfloat16 Large-Magnitude (> 65504 fp16 Max) Non-Overflow Tests
# =============================================================================


class TestTierM1BFloat16LargeMagnitudeNoOverflow:
    @pytest.mark.requires_torch_mps
    def test_torch_tier_m1_bf16_exceeding_fp16_max_does_not_overflow(self) -> None:
        import torch

        with metal_ssm.override_config(force_tier="TIER_M1"):
            assert metal_ssm.get_device_info().effective_tier == "TIER_M1"

            # Base ~ 100.0 * 1000.0 = 100_000.0 > fp16 max (65504.0)!
            x_base = torch.linspace(
                80.0, 120.0, steps=2 * 32 * 64, device="mps", dtype=torch.bfloat16
            )
            x_large = (x_base.reshape(2, 32, 64) * 1000.0).detach().requires_grad_(True)
            assert float(x_large.max().item()) > 65504.0

            w_conv = torch.full(
                (64, 4), 0.25, device="mps", dtype=torch.bfloat16, requires_grad=True
            )
            y_conv = metal_ssm.ops.causal_conv1d(x_large, w_conv, activation="none")
            assert torch.isfinite(y_conv).all(), "TIER_M1 bf16 causal_conv1d overflowed to Inf/NaN!"
            assert float(y_conv[:, 4:, :].min().item()) > 70_000.0

            ref_conv = _np_causal_conv1d_ref(
                _torch_to_np(x_large), _torch_to_np(w_conv), activation="none"
            )
            assert isinstance(ref_conv, np.ndarray)
            _assert_parity(
                _torch_to_np(y_conv),
                ref_conv,
                dtype_name="bf16",
                label="torch_m1_bf16_large_conv",
            )
            (y_conv.float() * 1e-4).sum().backward()
            assert x_large.grad is not None and torch.isfinite(x_large.grad).all()

            # Step update with > 65504 values
            state = torch.full((2, 64, 3), 100_000.0, device="mps", dtype=torch.bfloat16)
            y_step, next_state = metal_ssm.ops.causal_conv1d_update(
                x_large[:, 0, :].detach(), state, w_conv.detach(), activation="none"
            )
            assert torch.isfinite(y_step).all() and torch.isfinite(next_state).all()

            # RMSNormGated with 1e5 inputs (if downcast to fp16 -> Inf -> Inf/Inf = NaN!)
            x_norm = (x_base.reshape(2, 32, 64) * 1000.0).detach().requires_grad_(True)
            w_norm = torch.ones((64,), device="mps", dtype=torch.bfloat16, requires_grad=True)
            y_norm = metal_ssm.ops.rmsnorm_gated(x_norm, weight=w_norm)
            assert torch.isfinite(y_norm).all(), "TIER_M1 bf16 rmsnorm_gated produced NaN/Inf!"
            ref_norm = _np_rmsnorm_gated_ref(_torch_to_np(x_norm), weight=_torch_to_np(w_norm))
            _assert_parity(
                _torch_to_np(y_norm),
                ref_norm,
                dtype_name="bf16",
                label="torch_m1_bf16_large_rmsnorm",
            )
            y_norm.float().sum().backward()
            assert x_norm.grad is not None and torch.isfinite(x_norm.grad).all()

    @pytest.mark.requires_mlx
    def test_mlx_tier_m1_bf16_exceeding_fp16_max_does_not_overflow(self) -> None:
        import mlx.core as mx

        with metal_ssm.override_config(force_tier="TIER_M1"):
            assert metal_ssm.get_device_info().effective_tier == "TIER_M1"

            x_np = np.linspace(80.0, 120.0, num=2 * 32 * 64, dtype=np.float32).reshape(2, 32, 64)
            x_large = mx.array(x_np, dtype=mx.bfloat16) * mx.array(1000.0, dtype=mx.bfloat16)
            w_conv = mx.full((64, 4), 0.25, dtype=mx.bfloat16)
            w_norm = mx.ones((64,), dtype=mx.bfloat16)
            mx.eval(x_large, w_conv, w_norm)

            assert float(mx.max(x_large.astype(mx.float32)).item()) > 65504.0

            y_conv = metal_ssm.ops.causal_conv1d(x_large, w_conv, activation="none")
            y_norm = metal_ssm.ops.rmsnorm_gated(x_large, weight=w_norm)
            mx.eval(y_conv, y_norm)

            y_conv_np = _mx_to_np(y_conv)
            y_norm_np = _mx_to_np(y_norm)
            assert np.all(np.isfinite(y_conv_np)), "MLX TIER_M1 bf16 causal_conv1d overflowed!"
            assert np.all(np.isfinite(y_norm_np)), "MLX TIER_M1 bf16 rmsnorm_gated overflowed!"
            assert float(y_conv_np[:, 4:, :].min()) > 70_000.0

            ref_conv = _np_causal_conv1d_ref(
                _mx_to_np(x_large), _mx_to_np(w_conv), activation="none"
            )
            ref_norm = _np_rmsnorm_gated_ref(_mx_to_np(x_large), weight=_mx_to_np(w_norm))
            assert isinstance(ref_conv, np.ndarray)
            _assert_parity(y_conv_np, ref_conv, dtype_name="bf16", label="mlx_m1_bf16_large_conv")
            _assert_parity(y_norm_np, ref_norm, dtype_name="bf16", label="mlx_m1_bf16_large_norm")

            def grad_fn(inp: mx.array) -> mx.array:
                yc = metal_ssm.ops.causal_conv1d(inp, w_conv, activation="none")
                yn = metal_ssm.ops.rmsnorm_gated(yc, weight=w_norm)
                return mx.sum(yn.astype(mx.float32))

            gx = mx.grad(grad_fn)(x_large)
            mx.eval(gx)
            assert np.all(np.isfinite(_mx_to_np(gx)))


# =============================================================================
# 5. RMSNormGated Forward & Backward Across D_group, Options, and Dtypes
# =============================================================================


def _cpu_fp64_rmsnorm_grads(
    x_np: np.ndarray,
    z_np: np.ndarray | None,
    w_np: np.ndarray | None,
    dout_np: np.ndarray,
    *,
    eps: float = 1e-5,
    group_size: int | None = None,
    norm_before_gate: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    import torch
    import torch.nn.functional as F

    x = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    z = torch.tensor(z_np, dtype=torch.float64, requires_grad=True) if z_np is not None else None
    w = torch.tensor(w_np, dtype=torch.float64, requires_grad=True) if w_np is not None else None

    orig_shape = x.shape
    d = orig_shape[-1]
    g_size = d if group_size is None else group_size
    num_groups = d // g_size

    xg = x.reshape(-1, num_groups, g_size)
    zg = z.reshape(-1, num_groups, g_size) if z is not None else None
    wg = w.reshape(1, num_groups, g_size) if w is not None else 1.0

    if norm_before_gate:
        u = xg
        rstd = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = u * rstd * wg
        if zg is not None:
            y = y * F.silu(zg)
    else:
        u = xg * F.silu(zg) if zg is not None else xg
        rstd = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = u * rstd * wg

    out = y.reshape(orig_shape)
    loss = (out * torch.tensor(dout_np, dtype=torch.float64)).sum()
    loss.backward()
    assert x.grad is not None
    return (
        x.grad.numpy(),
        z.grad.numpy() if z is not None and z.grad is not None else None,
        w.grad.numpy() if w is not None and w.grad is not None else None,
        out.detach().numpy(),
    )


class TestRMSNormGatedForwardAndBackward:
    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("d_group", [64, 512, 2048, 4096])
    @pytest.mark.parametrize("norm_before_gate", [True, False])
    def test_torch_rmsnorm_fp32_analytical_parity_across_d_group(
        self,
        d_group: int,
        norm_before_gate: bool,
        hardware_tier_override: str,
    ) -> None:
        import torch

        rng = np.random.default_rng(1100 + d_group)
        num_groups = 2 if d_group <= 2048 else 1
        d = d_group * num_groups
        shape = (2, 9, d)

        x_np = rng.standard_normal(shape).astype(np.float32) * 0.7
        z_np = rng.standard_normal(shape).astype(np.float32) * 0.7
        w_np = (1.0 + rng.standard_normal((d,)) * 0.2).astype(np.float32)
        dout_np = rng.standard_normal(shape).astype(np.float32) * 0.2

        dx_ref, dz_ref, dw_ref, out_ref = _cpu_fp64_rmsnorm_grads(
            x_np,
            z_np,
            w_np,
            dout_np,
            eps=1e-5,
            group_size=d_group,
            norm_before_gate=norm_before_gate,
        )

        x = torch.tensor(x_np, device="mps", dtype=torch.float32, requires_grad=True)
        z = torch.tensor(z_np, device="mps", dtype=torch.float32, requires_grad=True)
        w = torch.tensor(w_np, device="mps", dtype=torch.float32, requires_grad=True)
        dout = torch.tensor(dout_np, device="mps", dtype=torch.float32)

        out = metal_ssm.ops.rmsnorm_gated(
            x,
            z,
            w,
            eps=1e-5,
            group_size=d_group,
            norm_before_gate=norm_before_gate,
        )
        (out * dout).sum().backward()

        assert x.grad is not None and z.grad is not None and w.grad is not None
        assert dz_ref is not None and dw_ref is not None

        tag = f"torch_rmsnorm_fp32[Dg={d_group},nbg={norm_before_gate},{hardware_tier_override}]"
        _assert_parity(
            _torch_to_np(out),
            out_ref,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label=f"{tag}_out",
        )
        _assert_parity(
            _torch_to_np(x.grad),
            dx_ref,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label=f"{tag}_dx",
        )
        _assert_parity(
            _torch_to_np(z.grad),
            dz_ref,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label=f"{tag}_dz",
        )
        _assert_parity(
            _torch_to_np(w.grad),
            dw_ref,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label=f"{tag}_dw",
        )

    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("dtype_name", ["fp16", "bf16", "fp32"])
    @pytest.mark.parametrize("has_z", [True, False])
    @pytest.mark.parametrize("has_weight", [True, False])
    @pytest.mark.parametrize("norm_before_gate", [True, False])
    def test_torch_rmsnorm_options_and_dtypes(
        self,
        dtype_name: str,
        has_z: bool,
        has_weight: bool,
        norm_before_gate: bool,
        hardware_tier_override: str,
    ) -> None:
        import torch

        dtype_map = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }
        tdtype = dtype_map[dtype_name]
        rng = np.random.default_rng(1200)
        shape = (2, 17, 512)

        x = torch.tensor(
            rng.standard_normal(shape) * 0.6,
            device="mps",
            dtype=tdtype,
            requires_grad=True,
        )
        z = (
            torch.tensor(
                rng.standard_normal(shape) * 0.6,
                device="mps",
                dtype=tdtype,
                requires_grad=True,
            )
            if has_z
            else None
        )
        w = (
            torch.tensor(
                1.0 + rng.standard_normal((512,)) * 0.2,
                device="mps",
                dtype=tdtype,
                requires_grad=True,
            )
            if has_weight
            else None
        )
        dout = torch.tensor(
            rng.standard_normal(shape) * 0.2,
            device="mps",
            dtype=tdtype,
        )

        dx_ref, dz_ref, dw_ref, out_ref = _cpu_fp64_rmsnorm_grads(
            _torch_to_np(x),
            _torch_to_np(z) if z is not None else None,
            _torch_to_np(w) if w is not None else None,
            _torch_to_np(dout),
            eps=1e-5,
            group_size=256,
            norm_before_gate=norm_before_gate,
        )

        out = metal_ssm.ops.rmsnorm_gated(
            x,
            z,
            w,
            eps=1e-5,
            group_size=256,
            norm_before_gate=norm_before_gate,
        )
        pure_out = ref_rmsnorm_gated(
            x.detach(),
            z.detach() if z is not None else None,
            w.detach() if w is not None else None,
            eps=1e-5,
            group_size=256,
            norm_before_gate=norm_before_gate,
        )
        (out.float() * dout.float()).sum().backward()

        strict = dtype_name == "fp32"
        tag = (
            f"torch_norm[{dtype_name},z={has_z},w={has_weight},"
            f"nbg={norm_before_gate},{hardware_tier_override}]"
        )
        _assert_parity(
            _torch_to_np(out),
            out_ref,
            dtype_name=dtype_name,
            strict_fp32_grad=strict,
            label=f"{tag}_out",
        )
        _assert_parity(
            _torch_to_np(pure_out),
            out_ref,
            dtype_name=dtype_name,
            strict_fp32_grad=strict,
            label=f"{tag}_pure",
        )
        assert x.grad is not None
        _assert_parity(
            _torch_to_np(x.grad),
            dx_ref,
            dtype_name=dtype_name,
            strict_fp32_grad=strict,
            label=f"{tag}_dx",
        )
        if z is not None:
            assert z.grad is not None and dz_ref is not None
            _assert_parity(
                _torch_to_np(z.grad),
                dz_ref,
                dtype_name=dtype_name,
                strict_fp32_grad=strict,
                label=f"{tag}_dz",
            )
        if w is not None:
            assert w.grad is not None and dw_ref is not None
            _assert_parity(
                _torch_to_np(w.grad),
                dw_ref,
                dtype_name=dtype_name,
                strict_fp32_grad=strict,
                label=f"{tag}_dw",
            )

    @pytest.mark.requires_mlx
    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("d_group", [64, 512, 2048, 4096])
    @pytest.mark.parametrize("norm_before_gate", [True, False])
    def test_mlx_rmsnorm_fp32_analytical_parity_across_d_group(
        self,
        d_group: int,
        norm_before_gate: bool,
        hardware_tier_override: str,
    ) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(1300 + d_group)
        num_groups = 2 if d_group <= 2048 else 1
        d = d_group * num_groups
        shape = (2, 9, d)

        x_mx = mx.array((rng.standard_normal(shape) * 0.7).astype(np.float32))
        z_mx = mx.array((rng.standard_normal(shape) * 0.7).astype(np.float32))
        w_mx = mx.array((1.0 + rng.standard_normal((d,)) * 0.2).astype(np.float32))
        dout_mx = mx.array((rng.standard_normal(shape) * 0.2).astype(np.float32))

        dx_ref, dz_ref, dw_ref, out_ref = _cpu_fp64_rmsnorm_grads(
            _mx_to_np(x_mx),
            _mx_to_np(z_mx),
            _mx_to_np(w_mx),
            _mx_to_np(dout_mx),
            eps=1e-5,
            group_size=d_group,
            norm_before_gate=norm_before_gate,
        )

        out_mx = metal_ssm.ops.rmsnorm_gated(
            x_mx,
            z_mx,
            w_mx,
            eps=1e-5,
            group_size=d_group,
            norm_before_gate=norm_before_gate,
        )

        def loss_fn(xi: mx.array, zi: mx.array, wi: mx.array) -> mx.array:
            y = metal_ssm.ops.rmsnorm_gated(
                xi,
                zi,
                wi,
                eps=1e-5,
                group_size=d_group,
                norm_before_gate=norm_before_gate,
            )
            return mx.sum(y * dout_mx)

        dx_mx, dz_mx, dw_mx = mx.grad(loss_fn, argnums=(0, 1, 2))(x_mx, z_mx, w_mx)
        mx.eval(out_mx, dx_mx, dz_mx, dw_mx)

        assert dz_ref is not None and dw_ref is not None
        tag = f"mlx_rmsnorm_fp32[Dg={d_group},nbg={norm_before_gate},{hardware_tier_override}]"
        _assert_parity(
            _mx_to_np(out_mx),
            out_ref,
            dtype_name="fp32",
            strict_fp32_grad=True,
            label=f"{tag}_out",
        )
        _assert_parity(
            _mx_to_np(dx_mx), dx_ref, dtype_name="fp32", strict_fp32_grad=True, label=f"{tag}_dx"
        )
        _assert_parity(
            _mx_to_np(dz_mx), dz_ref, dtype_name="fp32", strict_fp32_grad=True, label=f"{tag}_dz"
        )
        _assert_parity(
            _mx_to_np(dw_mx), dw_ref, dtype_name="fp32", strict_fp32_grad=True, label=f"{tag}_dw"
        )

    @pytest.mark.requires_mlx
    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("dtype_name", ["fp16", "bf16"])
    @pytest.mark.parametrize("has_z", [True, False])
    @pytest.mark.parametrize("has_weight", [True, False])
    @pytest.mark.parametrize("norm_before_gate", [True, False])
    def test_mlx_rmsnorm_options_and_low_precision_dtypes(
        self,
        dtype_name: str,
        has_z: bool,
        has_weight: bool,
        norm_before_gate: bool,
        hardware_tier_override: str,
    ) -> None:
        import mlx.core as mx

        mdtype = mx.float16 if dtype_name == "fp16" else mx.bfloat16
        rng = np.random.default_rng(1400)
        shape = (2, 17, 512)

        x_mx = mx.array((rng.standard_normal(shape) * 0.6).astype(np.float32)).astype(mdtype)
        z_mx = (
            mx.array((rng.standard_normal(shape) * 0.6).astype(np.float32)).astype(mdtype)
            if has_z
            else None
        )
        w_mx = (
            mx.array((1.0 + rng.standard_normal((512,)) * 0.2).astype(np.float32)).astype(mdtype)
            if has_weight
            else None
        )
        dout_mx = mx.array((rng.standard_normal(shape) * 0.2).astype(np.float32)).astype(mdtype)

        dx_ref, dz_ref, dw_ref, out_ref = _cpu_fp64_rmsnorm_grads(
            _mx_to_np(x_mx),
            _mx_to_np(z_mx) if z_mx is not None else None,
            _mx_to_np(w_mx) if w_mx is not None else None,
            _mx_to_np(dout_mx),
            eps=1e-5,
            group_size=256,
            norm_before_gate=norm_before_gate,
        )

        out_mx = metal_ssm.ops.rmsnorm_gated(
            x_mx,
            z_mx,
            w_mx,
            eps=1e-5,
            group_size=256,
            norm_before_gate=norm_before_gate,
        )
        pure_out = ref_rmsnorm_gated(
            x_mx,
            z_mx,
            w_mx,
            eps=1e-5,
            group_size=256,
            norm_before_gate=norm_before_gate,
        )

        tag = (
            f"mlx_norm[{dtype_name},z={has_z},w={has_weight},"
            f"nbg={norm_before_gate},{hardware_tier_override}]"
        )
        _assert_parity(_mx_to_np(out_mx), out_ref, dtype_name=dtype_name, label=f"{tag}_out")
        _assert_parity(_mx_to_np(pure_out), out_ref, dtype_name=dtype_name, label=f"{tag}_pure")

        if has_z and has_weight:
            assert (
                z_mx is not None and w_mx is not None and dz_ref is not None and dw_ref is not None
            )

            def loss_all(xi: mx.array, zi: mx.array, wi: mx.array) -> mx.array:
                y = metal_ssm.ops.rmsnorm_gated(
                    xi, zi, wi, eps=1e-5, group_size=256, norm_before_gate=norm_before_gate
                )
                return mx.sum(y.astype(mx.float32) * dout_mx.astype(mx.float32))

            dx_mx, dz_mx, dw_mx = mx.grad(loss_all, argnums=(0, 1, 2))(x_mx, z_mx, w_mx)
            _assert_parity(_mx_to_np(dx_mx), dx_ref, dtype_name=dtype_name, label=f"{tag}_dx")
            _assert_parity(_mx_to_np(dz_mx), dz_ref, dtype_name=dtype_name, label=f"{tag}_dz")
            _assert_parity(_mx_to_np(dw_mx), dw_ref, dtype_name=dtype_name, label=f"{tag}_dw")
        else:

            def loss_x(xi: mx.array) -> mx.array:
                y = metal_ssm.ops.rmsnorm_gated(
                    xi, z_mx, w_mx, eps=1e-5, group_size=256, norm_before_gate=norm_before_gate
                )
                return mx.sum(y.astype(mx.float32) * dout_mx.astype(mx.float32))

            dx_mx = mx.grad(loss_x)(x_mx)
            _assert_parity(_mx_to_np(dx_mx), dx_ref, dtype_name=dtype_name, label=f"{tag}_dx")

    @pytest.mark.requires_mlx
    def test_mlx_compile_value_and_grad_fused_chain_no_graph_break(
        self, hardware_tier_override: str
    ) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(1500)
        x = mx.array((rng.standard_normal((2, 64, 64)) * 0.5).astype(np.float32)).astype(
            mx.bfloat16
        )
        z = mx.array((rng.standard_normal((2, 64, 64)) * 0.5).astype(np.float32)).astype(
            mx.bfloat16
        )
        w_conv = mx.array((rng.standard_normal((64, 4)) * 0.2).astype(np.float32)).astype(
            mx.bfloat16
        )
        w_norm = mx.ones((64,), dtype=mx.bfloat16)

        def step_fn(xi: mx.array, zi: mx.array, wc: mx.array, wn: mx.array) -> mx.array:
            y = metal_ssm.ops.causal_conv1d(xi, wc, activation="silu")
            yn = metal_ssm.ops.rmsnorm_gated(y, zi, wn, norm_before_gate=True)
            return mx.mean(yn.astype(mx.float32) ** 2)

        compiled_step = mx.compile(mx.value_and_grad(step_fn, argnums=(0, 1, 2, 3)))
        loss, grads = compiled_step(x, z, w_conv, w_norm)
        mx.eval(loss, *grads)
        assert bool(mx.isfinite(loss).item())
        for g in grads:
            assert np.all(np.isfinite(_mx_to_np(g)))
