from __future__ import annotations

import numpy as np
import pytest

import metal_ssm
from metal_ssm.reference import ref_gated_deltanet


def _l2norm_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    denom = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    return x / denom


def _np_gated_deltanet_recurrent_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    *,
    scale: float | None = None,
    initial_state: np.ndarray | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    g64 = np.minimum(g.astype(np.float64), 0.0)
    beta64 = beta.astype(np.float64)

    if use_qk_l2norm_in_kernel:
        q64 = _l2norm_np(q64)
        k64 = _l2norm_np(k64)

    batch, seq_len, h_k, k_dim = q64.shape
    _, _, h_v, v_dim = v64.shape
    heads_per_group = h_v // h_k
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    q_exp = np.repeat(q64 * eff_scale, heads_per_group, axis=2)  # (B, L, H_v, K)
    k_exp = np.repeat(k64, heads_per_group, axis=2)  # (B, L, H_v, K)

    if initial_state is not None:
        state = initial_state.astype(np.float64).copy()  # (B, H_v, K, V)
    else:
        state = np.zeros((batch, h_v, k_dim, v_dim), dtype=np.float64)

    out = np.zeros((batch, seq_len, h_v, v_dim), dtype=np.float64)
    for t in range(seq_len):
        decay = np.exp(g64[:, t, :])  # (B, H_v)
        k_t = k_exp[:, t, :, :]  # (B, H_v, K)
        q_t = q_exp[:, t, :, :]  # (B, H_v, K)
        v_t = v64[:, t, :, :]  # (B, H_v, V)
        b_t = beta64[:, t, :]  # (B, H_v)

        state_decayed = decay[:, :, None, None] * state
        pred_v = np.einsum("bhkv,bhk->bhv", state_decayed, k_t)
        delta_v = v_t - pred_v
        state = state_decayed + (b_t[:, :, None] * k_t)[:, :, :, None] * delta_v[:, :, None, :]
        out[:, t, :, :] = np.einsum("bhkv,bhk->bhv", state, q_t)

    if return_final_state:
        return out, state
    return out


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _assert_deltanet_parity(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    dtype_name: str,
    label: str,
) -> None:
    assert np.all(np.isfinite(actual)), f"{label}: NaN/Inf in output"
    act64 = actual.astype(np.float64)
    exp64 = expected.astype(np.float64)
    bounds = {
        "fp32": (1e-4, 1e-3, 0.9999),
        "fp16": (5e-3, 1e-2, 0.999),
        "bf16": (1e-2, 2e-2, 0.999),
    }
    atol, rtol, min_cos = bounds[dtype_name]
    np.testing.assert_allclose(
        act64,
        exp64,
        atol=atol,
        rtol=rtol,
        err_msg=f"{label} ({dtype_name}) violated atol={atol}, rtol={rtol}",
    )
    if exp64.size >= 4 and float(np.linalg.norm(exp64)) > 1e-6:
        cos = _cosine_sim(act64, exp64)
        assert cos >= min_cos, f"{label} ({dtype_name}): cos_sim {cos:.6f} < {min_cos}"


def _torch_np(t: object) -> np.ndarray:
    import torch

    assert isinstance(t, torch.Tensor)
    return t.detach().to(device="cpu", dtype=torch.float32).numpy()


def _mx_np(a: object) -> np.ndarray:
    import mlx.core as mx

    assert isinstance(a, mx.array)
    mx.eval(a)
    return np.array(a.astype(mx.float32), copy=True)


def _sample_deltanet_np(
    rng: np.random.Generator,
    *,
    batch: int,
    seq_len: int,
    h_k: int,
    h_v: int,
    k_dim: int,
    v_dim: int,
) -> dict[str, np.ndarray]:
    k_raw = rng.standard_normal((batch, seq_len, h_k, k_dim)).astype(np.float32)
    k_normed = (k_raw / np.sqrt(np.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)) * 0.6
    q_raw = (rng.standard_normal((batch, seq_len, h_k, k_dim)) * 0.4).astype(np.float32)
    return {
        "q": q_raw,
        "k": k_normed.astype(np.float32),
        "v": (rng.standard_normal((batch, seq_len, h_v, v_dim)) * 0.4).astype(np.float32),
        "g": (-rng.uniform(0.05, 0.6, size=(batch, seq_len, h_v))).astype(np.float32),
        "beta": rng.uniform(0.1, 1.4, size=(batch, seq_len, h_v)).astype(np.float32),
        "s0": (rng.standard_normal((batch, h_v, k_dim, v_dim)) * 0.15).astype(np.float32),
    }


class TestGatedDeltaNetForwardAndDecode:
    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("v_dim", [128, 256])
    @pytest.mark.parametrize("use_qk_l2norm", [False, True])
    def test_torch_prefill_gva_broadcast_and_l2norm(
        self,
        v_dim: int,
        use_qk_l2norm: bool,
        hardware_tier_override: str,
    ) -> None:
        import torch

        rng = np.random.default_rng(3000 + v_dim + int(use_qk_l2norm))
        data = _sample_deltanet_np(
            rng, batch=1, seq_len=130, h_k=16, h_v=32, k_dim=128, v_dim=v_dim
        )
        ref_out, ref_state = _np_gated_deltanet_recurrent_ref(
            data["q"],
            data["k"],
            data["v"],
            data["g"],
            data["beta"],
            initial_state=data["s0"],
            return_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
        )

        out, fstate = metal_ssm.ops.gated_deltanet(
            torch.tensor(data["q"], device="mps", dtype=torch.float32),
            torch.tensor(data["k"], device="mps", dtype=torch.float32),
            torch.tensor(data["v"], device="mps", dtype=torch.float32),
            torch.tensor(data["g"], device="mps", dtype=torch.float32),
            torch.tensor(data["beta"], device="mps", dtype=torch.float32),
            initial_state=torch.tensor(data["s0"], device="mps", dtype=torch.float32),
            return_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
        )
        tag = f"torch_deltanet_fwd[V={v_dim},l2={use_qk_l2norm},{hardware_tier_override}]"
        _assert_deltanet_parity(_torch_np(out), ref_out, dtype_name="fp32", label=f"{tag}_out")
        _assert_deltanet_parity(_torch_np(fstate), ref_state, dtype_name="fp32", label=f"{tag}_st")

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize("v_dim", [128, 256])
    @pytest.mark.parametrize("use_qk_l2norm", [False, True])
    def test_mlx_prefill_gva_broadcast_and_l2norm(
        self,
        v_dim: int,
        use_qk_l2norm: bool,
        hardware_tier_override: str,
    ) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(3100 + v_dim + int(use_qk_l2norm))
        data = _sample_deltanet_np(
            rng, batch=1, seq_len=130, h_k=16, h_v=32, k_dim=128, v_dim=v_dim
        )
        ref_out, ref_state = _np_gated_deltanet_recurrent_ref(
            data["q"],
            data["k"],
            data["v"],
            data["g"],
            data["beta"],
            initial_state=data["s0"],
            return_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
        )

        out, fstate = metal_ssm.ops.gated_deltanet(
            mx.array(data["q"]),
            mx.array(data["k"]),
            mx.array(data["v"]),
            mx.array(data["g"]),
            mx.array(data["beta"]),
            initial_state=mx.array(data["s0"]),
            return_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
        )
        tag = f"mlx_deltanet_fwd[V={v_dim},l2={use_qk_l2norm},{hardware_tier_override}]"
        _assert_deltanet_parity(_mx_np(out), ref_out, dtype_name="fp32", label=f"{tag}_out")
        _assert_deltanet_parity(_mx_np(fstate), ref_state, dtype_name="fp32", label=f"{tag}_st")

    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    def test_torch_step_decay_readout_and_hybrid_vs_fused(
        self,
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
        rng = np.random.default_rng(3200)
        # Non-trivial negative g_t in [-0.8, -0.2] to verify exp(g_t) readout parity!
        data = _sample_deltanet_np(rng, batch=2, seq_len=17, h_k=2, h_v=4, k_dim=64, v_dim=64)
        data["g"] = (-rng.uniform(0.2, 0.8, size=data["g"].shape)).astype(np.float32)

        q_t = torch.tensor(data["q"], device="mps", dtype=tdtype)
        k_t = torch.tensor(data["k"], device="mps", dtype=tdtype)
        v_t = torch.tensor(data["v"], device="mps", dtype=tdtype)
        g_t = torch.tensor(data["g"], device="mps", dtype=tdtype)
        b_t = torch.tensor(data["beta"], device="mps", dtype=tdtype)
        s0_t = torch.tensor(data["s0"], device="mps", dtype=tdtype)

        # A checkpoint policy keeps the call on the kernels.
        policy = metal_ssm.CheckpointPolicy()
        with metal_ssm.override_config(disable_fused_tiles=False):
            out_fused, st_fused = metal_ssm.ops.gated_deltanet(
                q_t,
                k_t,
                v_t,
                g_t,
                b_t,
                initial_state=s0_t,
                return_final_state=True,
                checkpoint_policy=policy,
            )
        with metal_ssm.override_config(disable_fused_tiles=True):
            out_hybrid, st_hybrid = metal_ssm.ops.gated_deltanet(
                q_t, k_t, v_t, g_t, b_t, initial_state=s0_t, return_final_state=True
            )

        _assert_deltanet_parity(
            _torch_np(out_fused),
            _torch_np(out_hybrid),
            dtype_name=dtype_name,
            label=f"torch_deltanet_fused_vs_hybrid[{dtype_name},{hardware_tier_override}]",
        )
        _assert_deltanet_parity(
            _torch_np(st_fused),
            _torch_np(st_hybrid),
            dtype_name=dtype_name,
            label="torch_deltanet_state_fused_vs_hybrid",
        )

        state = s0_t.clone()
        steps = []
        for t in range(q_t.shape[1]):
            y_step, state = metal_ssm.ops.gated_deltanet_step(
                q_t[:, t], k_t[:, t], v_t[:, t], g_t[:, t], b_t[:, t], state
            )
            steps.append(y_step.unsqueeze(1))
        stacked = torch.cat(steps, dim=1)
        _assert_deltanet_parity(
            _torch_np(stacked),
            _torch_np(out_fused),
            dtype_name=dtype_name,
            label=f"torch_deltanet_step[{dtype_name}]",
        )
        _assert_deltanet_parity(
            _torch_np(state),
            _torch_np(st_fused),
            dtype_name=dtype_name,
            label=f"torch_deltanet_step_state[{dtype_name}]",
        )

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    def test_mlx_step_decay_readout_and_hybrid_vs_fused(
        self,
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
        rng = np.random.default_rng(3300)
        data = _sample_deltanet_np(rng, batch=2, seq_len=17, h_k=2, h_v=4, k_dim=64, v_dim=64)
        data["g"] = (-rng.uniform(0.2, 0.8, size=data["g"].shape)).astype(np.float32)

        q_mx = mx.array(data["q"]).astype(mdtype)
        k_mx = mx.array(data["k"]).astype(mdtype)
        v_mx = mx.array(data["v"]).astype(mdtype)
        g_mx = mx.array(data["g"]).astype(mdtype)
        b_mx = mx.array(data["beta"]).astype(mdtype)
        s0_mx = mx.array(data["s0"]).astype(mdtype)

        with metal_ssm.override_config(disable_fused_tiles=False):
            out_fused, st_fused = metal_ssm.ops.gated_deltanet(
                q_mx, k_mx, v_mx, g_mx, b_mx, initial_state=s0_mx, return_final_state=True
            )
        with metal_ssm.override_config(disable_fused_tiles=True):
            out_hybrid, st_hybrid = metal_ssm.ops.gated_deltanet(
                q_mx, k_mx, v_mx, g_mx, b_mx, initial_state=s0_mx, return_final_state=True
            )

        _assert_deltanet_parity(
            _mx_np(out_fused),
            _mx_np(out_hybrid),
            dtype_name=dtype_name,
            label=f"mlx_deltanet_fused_vs_hybrid[{dtype_name},{hardware_tier_override}]",
        )
        _assert_deltanet_parity(
            _mx_np(st_fused),
            _mx_np(st_hybrid),
            dtype_name=dtype_name,
            label="mlx_deltanet_state_fused_vs_hybrid",
        )

        state = s0_mx
        steps = []
        for t in range(data["q"].shape[1]):
            y_step, state = metal_ssm.ops.gated_deltanet_step(
                q_mx[:, t], k_mx[:, t], v_mx[:, t], g_mx[:, t], b_mx[:, t], state
            )
            steps.append(mx.expand_dims(y_step, axis=1))
        stacked = mx.concatenate(steps, axis=1)
        _assert_deltanet_parity(
            _mx_np(stacked),
            _mx_np(out_fused),
            dtype_name=dtype_name,
            label=f"mlx_deltanet_step[{dtype_name}]",
        )
        _assert_deltanet_parity(
            _mx_np(state),
            _mx_np(st_fused),
            dtype_name=dtype_name,
            label=f"mlx_deltanet_step_state[{dtype_name}]",
        )


class TestGatedDeltaNetStabilityAndBackward:
    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("dtype_name", ["fp16", "bf16", "fp32"])
    def test_stiff_householder_beta_near_two_stability_torch(
        self,
        dtype_name: str,
        hardware_tier_override: str,
    ) -> None:
        import torch

        dtype_map = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }
        tdtype = dtype_map[dtype_name]
        rng = np.random.default_rng(3400)
        # Unit-norm keys with beta -> 2.0 (spectral boundary of Householder reflection I - 2 k k^T)
        k_raw = rng.standard_normal((1, 256, 2, 64)).astype(np.float32)
        k_unit = k_raw / np.linalg.norm(k_raw, axis=-1, keepdims=True)
        q_np = (rng.standard_normal((1, 256, 2, 64)) * 0.5).astype(np.float32)
        v_np = (rng.standard_normal((1, 256, 4, 64)) * 0.5).astype(np.float32)
        g_np = (-rng.uniform(0.001, 0.05, size=(1, 256, 4))).astype(np.float32)
        beta_np = np.full((1, 256, 4), 1.999, dtype=np.float32)

        q_t = torch.tensor(q_np, device="mps", dtype=tdtype, requires_grad=True)
        k_t = torch.tensor(k_unit, device="mps", dtype=tdtype, requires_grad=True)
        v_t = torch.tensor(v_np, device="mps", dtype=tdtype, requires_grad=True)
        g_t = torch.tensor(g_np, device="mps", dtype=tdtype, requires_grad=True)
        b_t = torch.tensor(beta_np, device="mps", dtype=tdtype, requires_grad=True)

        ref_out = _np_gated_deltanet_recurrent_ref(
            _torch_np(q_t),
            _torch_np(k_t),
            _torch_np(v_t),
            _torch_np(g_t),
            _torch_np(b_t),
        )
        assert isinstance(ref_out, np.ndarray)

        out = metal_ssm.ops.gated_deltanet(q_t, k_t, v_t, g_t, b_t)
        assert torch.isfinite(out).all(), "Stiff Householder WY solve produced NaN/Inf!"
        _assert_deltanet_parity(
            _torch_np(out),
            ref_out,
            dtype_name=dtype_name,
            label=f"stiff_householder_torch[{dtype_name},{hardware_tier_override}]",
        )
        (out.float() * 0.05).sum().backward()
        for grad in (q_t.grad, k_t.grad, v_t.grad, g_t.grad, b_t.grad):
            assert grad is not None and torch.isfinite(grad).all()

    @pytest.mark.requires_mlx
    def test_stiff_householder_beta_near_two_stability_mlx(
        self, hardware_tier_override: str
    ) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(3450)
        k_raw = rng.standard_normal((1, 256, 2, 64)).astype(np.float32)
        k_unit = k_raw / np.linalg.norm(k_raw, axis=-1, keepdims=True)
        q_mx = mx.array((rng.standard_normal((1, 256, 2, 64)) * 0.5).astype(np.float32)).astype(
            mx.bfloat16
        )
        k_mx = mx.array(k_unit.astype(np.float32)).astype(mx.bfloat16)
        v_mx = mx.array((rng.standard_normal((1, 256, 4, 64)) * 0.5).astype(np.float32)).astype(
            mx.bfloat16
        )
        g_mx = mx.array((-rng.uniform(0.001, 0.05, size=(1, 256, 4))).astype(np.float32)).astype(
            mx.bfloat16
        )
        b_mx = mx.full((1, 256, 4), 1.999, dtype=mx.bfloat16)

        ref_out = _np_gated_deltanet_recurrent_ref(
            _mx_np(q_mx), _mx_np(k_mx), _mx_np(v_mx), _mx_np(g_mx), _mx_np(b_mx)
        )
        assert isinstance(ref_out, np.ndarray)
        out_mx = metal_ssm.ops.gated_deltanet(q_mx, k_mx, v_mx, g_mx, b_mx)
        _assert_deltanet_parity(
            _mx_np(out_mx),
            ref_out,
            dtype_name="bf16",
            label=f"stiff_householder_mlx[{hardware_tier_override}]",
        )

    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("seq_len", [64, 513, 4096, 32768])
    def test_torch_backward_gradient_parity(
        self,
        seq_len: int,
        hardware_tier_override: str,
    ) -> None:
        import torch

        rng = np.random.default_rng(3500 + seq_len)
        tdtype = torch.bfloat16 if seq_len >= 4096 else torch.float32
        dname = "bf16" if seq_len >= 4096 else "fp32"
        data = _sample_deltanet_np(rng, batch=1, seq_len=seq_len, h_k=2, h_v=4, k_dim=64, v_dim=64)
        dout_np = (rng.standard_normal((1, seq_len, 4, 64)) * 0.05).astype(np.float32)

        keys = ("q", "k", "v", "g", "beta", "s0")
        vars_kern = [
            torch.tensor(data[k], device="mps", dtype=tdtype, requires_grad=True) for k in keys
        ]
        dout_t = torch.tensor(dout_np, device="mps", dtype=tdtype)
        out_kern = metal_ssm.ops.gated_deltanet(
            vars_kern[0],
            vars_kern[1],
            vars_kern[2],
            vars_kern[3],
            vars_kern[4],
            initial_state=vars_kern[5],
        )
        (out_kern.float() * dout_t.float()).sum().backward()

        vars_ref = [v.detach().to(torch.float32).requires_grad_(True) for v in vars_kern]
        out_ref = ref_gated_deltanet(
            vars_ref[0],
            vars_ref[1],
            vars_ref[2],
            vars_ref[3],
            vars_ref[4],
            initial_state=vars_ref[5],
        )
        (out_ref * dout_t.to(torch.float32)).sum().backward()

        tag = f"torch_deltanet_bwd[L={seq_len},{dname},{hardware_tier_override}]"
        _assert_deltanet_parity(
            _torch_np(out_kern), _torch_np(out_ref), dtype_name=dname, label=f"{tag}_out"
        )
        for gname, vk, vr in zip(
            ("dQ", "dK", "dV", "dg", "dbeta", "dS0"), vars_kern, vars_ref, strict=True
        ):
            assert vk.grad is not None and vr.grad is not None
            _assert_deltanet_parity(
                _torch_np(vk.grad), _torch_np(vr.grad), dtype_name=dname, label=f"{tag}_{gname}"
            )

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize("seq_len", [64, 513])
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    def test_mlx_backward_gradient_parity(
        self,
        seq_len: int,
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
        rng = np.random.default_rng(3600 + seq_len)
        data = _sample_deltanet_np(rng, batch=1, seq_len=seq_len, h_k=2, h_v=4, k_dim=64, v_dim=64)
        dout_mx = mx.array(
            (rng.standard_normal((1, seq_len, 4, 64)) * 0.05).astype(np.float32)
        ).astype(mdtype)
        dout_f32 = dout_mx.astype(mx.float32)

        args_mx = tuple(
            mx.array(data[k]).astype(mdtype) for k in ("q", "k", "v", "g", "beta", "s0")
        )
        args_ref = tuple(a.astype(mx.float32) for a in args_mx)

        def loss_kern(
            qi: mx.array, ki: mx.array, vi: mx.array, gi: mx.array, bi: mx.array, s0i: mx.array
        ) -> mx.array:
            y = metal_ssm.ops.gated_deltanet(qi, ki, vi, gi, bi, initial_state=s0i)
            return mx.sum(y.astype(mx.float32) * dout_f32)

        def loss_ref(
            qi: mx.array, ki: mx.array, vi: mx.array, gi: mx.array, bi: mx.array, s0i: mx.array
        ) -> mx.array:
            y = ref_gated_deltanet(qi, ki, vi, gi, bi, initial_state=s0i)
            return mx.sum(y * dout_f32)

        grads_kern = mx.grad(loss_kern, argnums=(0, 1, 2, 3, 4, 5))(*args_mx)
        grads_ref = mx.grad(loss_ref, argnums=(0, 1, 2, 3, 4, 5))(*args_ref)
        mx.eval(*grads_kern, *grads_ref)

        tag = f"mlx_deltanet_bwd[L={seq_len},{dtype_name},{hardware_tier_override}]"
        for gname, gk, gr in zip(
            ("dQ", "dK", "dV", "dg", "dbeta", "dS0"), grads_kern, grads_ref, strict=True
        ):
            _assert_deltanet_parity(
                _mx_np(gk), _mx_np(gr), dtype_name=dtype_name, label=f"{tag}_{gname}"
            )

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize(
        ("dtype_name", "seq_len", "k_dim", "v_dim", "h_k", "h_v", "use_init", "quant"),
        [
            ("fp32", 200, 64, 64, 2, 4, True, False),
            ("fp32", 513, 128, 128, 4, 4, False, True),
            ("fp16", 130, 128, 64, 1, 2, True, False),
            ("bf16", 700, 64, 128, 2, 4, True, True),
        ],
    )
    def test_mlx_tensor_op_backward_matches_recompute_kernel(
        self,
        monkeypatch: pytest.MonkeyPatch,
        dtype_name: str,
        seq_len: int,
        k_dim: int,
        v_dim: int,
        h_k: int,
        h_v: int,
        use_init: bool,
        quant: bool,
    ) -> None:
        """The chunk-parallel tensor-op backward matches the token-sequential kernel."""
        import mlx.core as mx

        from metal_ssm import CheckpointPolicy
        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        mdtype = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}[dtype_name]
        rng = np.random.default_rng(8200 + seq_len)
        batch = 2

        def rand(*shape: int, scale: float = 1.0) -> mx.array:
            return mx.array((scale * rng.standard_normal(shape)).astype(np.float32))

        q = rand(batch, seq_len, h_k, k_dim).astype(mdtype)
        k = rand(batch, seq_len, h_k, k_dim).astype(mdtype)
        v = rand(batch, seq_len, h_v, v_dim).astype(mdtype)
        g = (-mx.abs(rand(batch, seq_len, h_v, scale=0.1))).astype(mdtype)
        beta = mx.sigmoid(rand(batch, seq_len, h_v)).astype(mdtype)
        h0 = rand(batch, h_v, k_dim, v_dim, scale=0.3).astype(mdtype) if use_init else None
        w_o = rand(batch, seq_len, h_v, v_dim)
        w_f = rand(batch, h_v, k_dim, v_dim)
        policy = (
            CheckpointPolicy(quant_mode="int8_sym_g64", anchor_every_n_chunks=3) if quant else None
        )

        def loss(*args: mx.array) -> mx.array:
            qi, ki, vi, gi, bi, *rest = args
            out, fin = metal_ssm.ops.gated_deltanet(
                qi,
                ki,
                vi,
                gi,
                bi,
                initial_state=rest[0] if rest else None,
                return_final_state=True,
                use_qk_l2norm_in_kernel=True,
                checkpoint_policy=policy,
            )
            return mx.sum(out.astype(mx.float32) * w_o) + mx.sum(fin.astype(mx.float32) * w_f)

        args = [q, k, v, g, beta] + ([h0] if h0 is not None else [])
        argnums = tuple(range(len(args)))
        all_tiers = frozenset({"TIER_M1", "TIER_M2_M4", "TIER_M5"})
        monkeypatch.setattr(mlx_dispatch, "_MLX_DELTANET_CHUNK_BWD_TIERS", all_tiers)
        if quant:
            # One chunk per block: exercises the blocked co-state chain.
            monkeypatch.setattr(mlx_dispatch, "_MLX_DELTANET_TC_BLOCK_BYTES", 1)
        grads_tc = mx.grad(loss, argnums=argnums)(*args)
        mx.eval(*grads_tc)
        monkeypatch.setattr(mlx_dispatch, "_MLX_DELTANET_CHUNK_BWD_TIERS", frozenset())
        grads_ref = mx.grad(loss, argnums=argnums)(*args)
        mx.eval(*grads_ref)

        names = ["dq", "dk", "dv", "dg", "dbeta"] + (["dh0"] if h0 is not None else [])
        # fp32 runs the tensor ops at full precision; half types use TF32 on M5.
        tol = 1e-4 if dtype_name == "fp32" else 2e-2
        for name, g_tc, g_ref in zip(names, grads_tc, grads_ref, strict=True):
            got = _mx_np(g_tc).astype(np.float64)
            want = _mx_np(g_ref).astype(np.float64)
            rel = float(np.abs(got - want).max() / (np.abs(want).max() + 1e-20))
            assert rel < tol, f"tensor-op bwd {name} [{dtype_name}, L={seq_len}]: rel {rel:.2e}"

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize(
        ("dtype_name", "seq_len", "k_dim", "v_dim", "use_init", "quant", "small_blocks"),
        [
            ("fp32", 200, 64, 64, True, False, False),
            ("fp32", 513, 128, 128, False, False, True),
            ("fp16", 700, 64, 128, True, True, True),
            ("bf16", 1000, 128, 64, True, False, False),
        ],
    )
    def test_mlx_tensor_op_forward_matches_inter_chunk_kernel(
        self,
        monkeypatch: pytest.MonkeyPatch,
        dtype_name: str,
        seq_len: int,
        k_dim: int,
        v_dim: int,
        use_init: bool,
        quant: bool,
        small_blocks: bool,
    ) -> None:
        """The tensor-op forward matches the WY + inter-chunk kernels (output and state)."""
        import mlx.core as mx

        from metal_ssm import CheckpointPolicy
        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        mdtype = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}[dtype_name]
        rng = np.random.default_rng(9100 + seq_len)
        batch, h_k, h_v = 2, 2, 4

        def rand(*shape: int, scale: float = 1.0) -> mx.array:
            return mx.array((scale * rng.standard_normal(shape)).astype(np.float32))

        q = rand(batch, seq_len, h_k, k_dim).astype(mdtype)
        k = rand(batch, seq_len, h_k, k_dim).astype(mdtype)
        v = rand(batch, seq_len, h_v, v_dim).astype(mdtype)
        g = (-mx.abs(rand(batch, seq_len, h_v, scale=0.1))).astype(mdtype)
        beta = mx.sigmoid(rand(batch, seq_len, h_v)).astype(mdtype)
        h0 = rand(batch, h_v, k_dim, v_dim, scale=0.3).astype(mdtype) if use_init else None
        policy = (
            CheckpointPolicy(quant_mode="int8_sym_g64", anchor_every_n_chunks=3) if quant else None
        )

        def run() -> tuple[mx.array, mx.array]:
            out, fin = metal_ssm.ops.gated_deltanet(
                q,
                k,
                v,
                g,
                beta,
                initial_state=h0,
                return_final_state=True,
                use_qk_l2norm_in_kernel=True,
                checkpoint_policy=policy,
            )
            mx.eval(out, fin)
            return out, fin

        all_tiers = frozenset({"TIER_M1", "TIER_M2_M4", "TIER_M5"})
        monkeypatch.setattr(mlx_dispatch, "_MLX_DELTANET_CHUNK_FWD_TIERS", all_tiers)
        if small_blocks:
            monkeypatch.setattr(mlx_dispatch, "_MLX_DELTANET_TC_BLOCK_BYTES", 1)
        got = run()
        monkeypatch.setattr(mlx_dispatch, "_MLX_DELTANET_CHUNK_FWD_TIERS", frozenset())
        want = run()

        # int8 checkpoints carry the quantized state forward in both paths, with
        # independent rounding noise, so they agree only to the quantization error.
        tol = 2e-2 if quant else (1e-4 if dtype_name == "fp32" else 2e-2)
        for name, a, b in zip(("out", "final_state"), got, want, strict=True):
            an = _mx_np(a).astype(np.float64)
            bn = _mx_np(b).astype(np.float64)
            rel = float(np.abs(an - bn).max() / (np.abs(bn).max() + 1e-20))
            assert rel < tol, f"tensor-op fwd {name} [{dtype_name}, L={seq_len}]: rel {rel:.2e}"

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize(
        ("dtype_name", "lens", "seq_len", "k_dim", "v_dim", "use_init", "quant", "small_blocks"),
        [
            ("fp32", (100, 0, 200, 37), 400, 64, 64, True, False, False),
            ("fp32", (64, 128, 1), 193, 128, 128, False, False, True),
            ("bf16", (513, 70, 190), 773, 128, 128, True, False, False),
            ("fp16", (300, 5, 0), 320, 64, 128, True, True, True),
        ],
    )
    def test_mlx_tensor_op_varlen_matches_varlen_kernels(
        self,
        monkeypatch: pytest.MonkeyPatch,
        dtype_name: str,
        lens: tuple[int, ...],
        seq_len: int,
        k_dim: int,
        v_dim: int,
        use_init: bool,
        quant: bool,
        small_blocks: bool,
    ) -> None:
        """Packed cu_seqlens batches on the tensor-op kernels match the varlen kernels.

        Covers empty sequences, sequences not a multiple of the chunk size, tokens past
        ``cu_seqlens[-1]`` and (with one chunk per block) the blocked per-sequence carry.
        """
        import mlx.core as mx

        from metal_ssm import CheckpointPolicy
        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        mdtype = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}[dtype_name]
        rng = np.random.default_rng(9300 + seq_len)
        h_k, h_v, nseq = 2, 4, len(lens)

        def rand(*shape: int, scale: float = 1.0) -> mx.array:
            return mx.array((scale * rng.standard_normal(shape)).astype(np.float32))

        cu = mx.array(np.concatenate([[0], np.cumsum(lens)]).astype(np.int32))
        q = rand(1, seq_len, h_k, k_dim).astype(mdtype)
        k = rand(1, seq_len, h_k, k_dim).astype(mdtype)
        v = rand(1, seq_len, h_v, v_dim).astype(mdtype)
        g = (-mx.abs(rand(1, seq_len, h_v, scale=0.1))).astype(mdtype)
        beta = mx.sigmoid(rand(1, seq_len, h_v)).astype(mdtype)
        h0 = rand(nseq, h_v, k_dim, v_dim, scale=0.3).astype(mdtype) if use_init else None
        w_o = rand(1, seq_len, h_v, v_dim)
        w_f = rand(nseq, h_v, k_dim, v_dim)
        policy = (
            CheckpointPolicy(quant_mode="int8_sym_g64", anchor_every_n_chunks=2) if quant else None
        )

        def run(*args: mx.array) -> tuple[mx.array, mx.array]:
            qi, ki, vi, gi, bi, *rest = args
            out, fin = metal_ssm.ops.gated_deltanet(
                qi,
                ki,
                vi,
                gi,
                bi,
                initial_state=rest[0] if rest else None,
                return_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu,
                checkpoint_policy=policy,
            )
            return out, fin

        def loss(*args: mx.array) -> mx.array:
            out, fin = run(*args)
            return mx.sum(out.astype(mx.float32) * w_o) + mx.sum(fin.astype(mx.float32) * w_f)

        args = [q, k, v, g, beta] + ([h0] if h0 is not None else [])
        argnums = tuple(range(len(args)))
        if small_blocks:
            monkeypatch.setattr(mlx_dispatch, "_MLX_DELTANET_TC_BLOCK_BYTES", 1)
        results = []
        for tiers in (frozenset({"TIER_M1", "TIER_M2_M4", "TIER_M5"}), frozenset()):
            monkeypatch.setattr(mlx_dispatch, "_MLX_DELTANET_CHUNK_FWD_TIERS", tiers)
            monkeypatch.setattr(mlx_dispatch, "_MLX_DELTANET_CHUNK_BWD_TIERS", tiers)
            outs = (*run(*args), *mx.grad(loss, argnums=argnums)(*args))
            mx.eval(*outs)
            results.append(outs)

        names = ["out", "fin", "dq", "dk", "dv", "dg", "dbeta"] + (["dh0"] if use_init else [])
        tol = 1e-4 if (dtype_name == "fp32" and not quant) else 2e-2
        for name, got, want in zip(names, *results, strict=True):
            gn = _mx_np(got).astype(np.float64)
            wn = _mx_np(want).astype(np.float64)
            rel = float(np.abs(gn - wn).max() / (np.abs(wn).max() + 1e-20))
            assert rel < tol, f"tensor-op varlen {name} [{dtype_name}, {lens}]: rel {rel:.2e}"


class TestGatedDeltaNetReferenceFallbackAndValidation:
    @pytest.mark.requires_torch_mps
    def test_torch_disabled_ops_pure_reference_and_validation(self) -> None:
        import torch

        from metal_ssm.exceptions import (
            InvalidInputLayoutError,
            UnsupportedConfigurationError,
        )

        rng = np.random.default_rng(3700)
        data = _sample_deltanet_np(rng, batch=1, seq_len=130, h_k=2, h_v=4, k_dim=64, v_dim=64)
        q_t = torch.tensor(data["q"], device="mps", dtype=torch.float32)
        k_t = torch.tensor(data["k"], device="mps", dtype=torch.float32)
        v_t = torch.tensor(data["v"], device="mps", dtype=torch.float32)
        g_t = torch.tensor(data["g"], device="mps", dtype=torch.float32)
        b_t = torch.tensor(data["beta"], device="mps", dtype=torch.float32)
        s0_t = torch.tensor(data["s0"], device="mps", dtype=torch.float32)
        cu_t = torch.tensor([0, 64, 130], device="mps", dtype=torch.int32)
        init_var = torch.randn((2, 4, 64, 64), device="mps", dtype=torch.float32) * 0.1
        pol = metal_ssm.CheckpointPolicy(quant_mode="int8_sym_g64", seed=11)

        with metal_ssm.override_config(
            disabled_ops=frozenset({"all"}),
            check_faults=True,
            profile_dispatch=True,
        ):
            y_dense, st_dense = metal_ssm.ops.gated_deltanet(
                q_t,
                k_t,
                v_t,
                g_t,
                b_t,
                initial_state=s0_t,
                return_final_state=True,
                use_qk_l2norm_in_kernel=True,
                checkpoint_policy=pol,
            )
            assert y_dense.shape == (1, 130, 4, 64) and st_dense.shape == (1, 4, 64, 64)

            y_var, st_var = metal_ssm.ops.gated_deltanet(
                q_t,
                k_t,
                v_t,
                g_t,
                b_t,
                initial_state=init_var,
                return_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_t,
            )
            assert y_var.shape == (1, 130, 4, 64) and st_var.shape == (2, 4, 64, 64)

            # 3D and 4D single-step reference paths
            y_s3, next_s3 = metal_ssm.ops.gated_deltanet_step(
                q_t[:, 0],
                k_t[:, 0],
                v_t[:, 0],
                g_t[:, 0],
                b_t[:, 0],
                s0_t,
                use_qk_l2norm_in_kernel=True,
            )
            assert y_s3.shape == (1, 4, 64) and next_s3.shape == (1, 4, 64, 64)

            y_s4, next_s4 = metal_ssm.ops.gated_deltanet_step(
                q_t[:, 0:1],
                k_t[:, 0:1],
                v_t[:, 0:1],
                g_t[:, 0:1],
                b_t[:, 0:1],
                next_s3,
                use_qk_l2norm_in_kernel=False,
            )
            assert y_s4.shape in ((1, 4, 64), (1, 1, 4, 64)) and next_s4.shape == (1, 4, 64, 64)

        # Validation error branches on gated_deltanet & gated_deltanet_step
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.gated_deltanet(q_t, k_t, v_t, g_t, b_t, chunk_size=32)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet(q_t[:, 0], k_t[:, 0], v_t, g_t, b_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet(q_t, k_t[:, :10], v_t, g_t, b_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet(q_t, k_t, v_t[:, :, :3], g_t, b_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet(q_t, k_t, v_t, g_t[:, :, :2], b_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet(q_t, k_t, v_t, g_t, b_t[:, :, :2])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet(
                q_t.repeat(2, 1, 1, 1),
                k_t.repeat(2, 1, 1, 1),
                v_t.repeat(2, 1, 1, 1),
                g_t.repeat(2, 1, 1),
                b_t.repeat(2, 1, 1),
                cu_seqlens=cu_t,
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet(q_t, k_t, v_t, g_t, b_t, initial_state=init_var)
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.gated_deltanet_step(None, None, None, None, None, None)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet_step(
                q_t[:, :2], k_t[:, :2], v_t[:, :2], g_t[:, :2], b_t[:, :2], s0_t
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet_step(
                q_t[:, 0], k_t[:, 0], v_t[:, 0], g_t[:, 0], b_t[:, 0], s0_t[:, :2]
            )

    @pytest.mark.requires_mlx
    def test_mlx_disabled_ops_pure_reference_deltanet(self) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(3800)
        data = _sample_deltanet_np(rng, batch=1, seq_len=130, h_k=2, h_v=4, k_dim=64, v_dim=64)
        q_mx = mx.array(data["q"])
        k_mx = mx.array(data["k"])
        v_mx = mx.array(data["v"])
        g_mx = mx.array(data["g"])
        b_mx = mx.array(data["beta"])
        s0_mx = mx.array(data["s0"])
        cu_mx = mx.array([0, 64, 130], dtype=mx.int32)
        init_var = mx.array((rng.standard_normal((2, 4, 64, 64)) * 0.1).astype(np.float32))
        pol = metal_ssm.CheckpointPolicy(quant_mode="int8_sym_g64", seed=12)

        with metal_ssm.override_config(
            disabled_ops=frozenset({"all"}),
            check_faults=True,
            profile_dispatch=True,
        ):
            y_dense, st_dense = metal_ssm.ops.gated_deltanet(
                q_mx,
                k_mx,
                v_mx,
                g_mx,
                b_mx,
                initial_state=s0_mx,
                return_final_state=True,
                use_qk_l2norm_in_kernel=True,
                checkpoint_policy=pol,
            )
            y_var, st_var = metal_ssm.ops.gated_deltanet(
                q_mx,
                k_mx,
                v_mx,
                g_mx,
                b_mx,
                initial_state=init_var,
                return_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_mx,
            )
            y_step, next_st = metal_ssm.ops.gated_deltanet_step(
                q_mx[:, 0],
                k_mx[:, 0],
                v_mx[:, 0],
                g_mx[:, 0],
                b_mx[:, 0],
                s0_mx,
                use_qk_l2norm_in_kernel=True,
            )
            mx.eval(y_dense, st_dense, y_var, st_var, y_step, next_st)
            assert y_dense.shape == (1, 130, 4, 64) and st_var.shape == (2, 4, 64, 64)
            assert y_step.shape == (1, 4, 64) and next_st.shape == (1, 4, 64, 64)

    @pytest.mark.requires_torch_mps
    @pytest.mark.requires_mlx
    def test_deltanet_hybrid_bwd_and_validation_matrix(self) -> None:
        import mlx.core as mx
        import torch

        from metal_ssm.exceptions import (
            InvalidInputLayoutError,
            UnsupportedConfigurationError,
        )

        rng = np.random.default_rng(3900)
        data = _sample_deltanet_np(rng, batch=1, seq_len=70, h_k=2, h_v=4, k_dim=64, v_dim=64)

        q_t = torch.tensor(data["q"], device="mps", dtype=torch.float32, requires_grad=True)
        k_t = torch.tensor(data["k"], device="mps", dtype=torch.float32, requires_grad=True)
        v_t = torch.tensor(data["v"], device="mps", dtype=torch.float32, requires_grad=True)
        g_t = torch.tensor(data["g"], device="mps", dtype=torch.float32, requires_grad=True)
        b_t = torch.tensor(data["beta"], device="mps", dtype=torch.float32, requires_grad=True)
        s0_t = torch.tensor(data["s0"], device="mps", dtype=torch.float32, requires_grad=True)

        with metal_ssm.override_config(disable_fused_tiles=True, check_faults=True):
            yd_t, sd_t = metal_ssm.ops.gated_deltanet(
                q_t,
                k_t,
                v_t,
                g_t,
                b_t,
                initial_state=s0_t,
                return_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            (yd_t.sum() + 0.1 * sd_t.sum()).backward()
            assert q_t.grad is not None and s0_t.grad is not None

            q_mx = mx.array(data["q"])
            k_mx = mx.array(data["k"])
            v_mx = mx.array(data["v"])
            g_mx = mx.array(data["g"])
            b_mx = mx.array(data["beta"])
            s0_mx = mx.array(data["s0"])

            def loss_dn_hyb(qi: mx.array, vi: mx.array, s0i: mx.array) -> mx.array:
                yo, sf = metal_ssm.ops.gated_deltanet(
                    qi,
                    k_mx,
                    vi,
                    g_mx,
                    b_mx,
                    initial_state=s0i,
                    return_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
                return mx.sum(yo) + 0.1 * mx.sum(sf)

            vd_m, gd_m = mx.value_and_grad(loss_dn_hyb, argnums=(0, 1, 2))(q_mx, v_mx, s0_mx)
            mx.eval(vd_m, *gd_m)
            np.testing.assert_allclose(_torch_np(q_t.grad), _mx_np(gd_m[0]), atol=5e-3, rtol=5e-3)

        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.gated_deltanet(None, None, None, None, None)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet(q_t, k_t, v_t[:, :5], g_t, b_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet(
                q_t,
                k_t,
                v_t,
                g_t,
                b_t,
                cu_seqlens=torch.zeros((1, 2), device="mps", dtype=torch.int32),
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet(
                q_t, k_t, v_t, g_t, b_t, initial_state=torch.zeros((1, 2, 64, 64), device="mps")
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet_step(
                q_t[:, 0], k_t[:, 0, :1], v_t[:, 0], g_t[:, 0], b_t[:, 0], s0_t
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet_step(
                q_t[:, 0], k_t[:, 0], v_t[:, :2], g_t[:, 0], b_t[:, 0], s0_t
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet_step(
                q_t[:, 0], k_t[:, 0], v_t[:, 0, :3], g_t[:, 0], b_t[:, 0], s0_t
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet_step(
                q_t[:, 0], k_t[:, 0], v_t[:, 0], g_t[:, 0, :2], b_t[:, 0], s0_t
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet_step(
                q_t[:, 0], k_t[:, 0], v_t[:, 0], g_t[:, 0], b_t[:, 0, :2], s0_t
            )
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.gated_deltanet(
                torch.zeros((1, 64, 2, 576), device="mps", dtype=torch.float32),
                torch.zeros((1, 64, 2, 576), device="mps", dtype=torch.float32),
                v_t[:, :64],
                g_t[:, :64],
                b_t[:, :64],
            )

    @pytest.mark.requires_torch_mps
    @pytest.mark.requires_mlx
    def test_large_kdim_and_stage3_deltanet_quant_step_parity(self) -> None:
        import mlx.core as mx
        import torch

        from metal_ssm.exceptions import (
            InvalidInputLayoutError,
            UnsupportedConfigurationError,
        )
        from metal_ssm.reference import ref_gated_deltanet_quant_step

        # 1) head_k_dim > 256 (384, 300) backward regression (previously NaN due to DELTANET_BWD_VTILE=2)
        for v_dim, k_dim in ((64, 384), (48, 300)):
            qt = torch.randn((1, 130, 2, k_dim), device="mps", dtype=torch.float32) * 0.1
            kt = torch.randn((1, 130, 2, k_dim), device="mps", dtype=torch.float32) * 0.1
            vt = torch.randn((1, 130, 4, v_dim), device="mps", dtype=torch.float32) * 0.1
            gt = -torch.randn((1, 130, 4), device="mps", dtype=torch.float32).abs() * 0.1
            bt = torch.sigmoid(torch.randn((1, 130, 4), device="mps", dtype=torch.float32))
            s0 = torch.randn((1, 4, k_dim, v_dim), device="mps", dtype=torch.float32) * 0.1

            ar = [t.clone().requires_grad_(True) for t in (qt, kt, vt, gt, bt, s0)]
            ag = [t.clone().requires_grad_(True) for t in (qt, kt, vt, gt, bt, s0)]
            yr, sfr = ref_gated_deltanet(*ar[:5], initial_state=ar[5], return_final_state=True)
            yg, sfg = metal_ssm.ops.gated_deltanet(
                *ag[:5], initial_state=ag[5], return_final_state=True
            )
            (yr.sum() + sfr.sum()).backward()
            (yg.sum() + sfg.sum()).backward()
            for r_t, g_t in zip(ar, ag, strict=True):
                assert r_t.grad is not None and g_t.grad is not None
                np.testing.assert_allclose(
                    _torch_np(g_t.grad), _torch_np(r_t.grad), atol=2e-3, rtol=2e-3
                )

            qm, km, vm, gm, bm, s0m = [mx.array(_torch_np(t)) for t in (qt, kt, vt, gt, bt, s0)]
            gr = mx.grad(
                lambda *a: (
                    mx.sum(
                        ref_gated_deltanet(*a[:5], initial_state=a[5], return_final_state=True)[0]
                    )
                    + mx.sum(
                        ref_gated_deltanet(*a[:5], initial_state=a[5], return_final_state=True)[1]
                    )
                ),
                argnums=tuple(range(6)),
            )(qm, km, vm, gm, bm, s0m)
            gg = mx.grad(
                lambda *a: (
                    mx.sum(
                        metal_ssm.ops.gated_deltanet(
                            *a[:5], initial_state=a[5], return_final_state=True
                        )[0]
                    )
                    + mx.sum(
                        metal_ssm.ops.gated_deltanet(
                            *a[:5], initial_state=a[5], return_final_state=True
                        )[1]
                    )
                ),
                argnums=tuple(range(6)),
            )(qm, km, vm, gm, bm, s0m)
            mx.eval(*gr, *gg)
            for rm, gm_arr in zip(gr, gg, strict=True):
                np.testing.assert_allclose(_mx_np(gm_arr), _mx_np(rm), atol=2e-3, rtol=2e-3)

        # 2) Stage 3 gated_deltanet_quant_step (MLX + Torch + disabled fallback + validation)
        d_in = 128
        w_f16 = mx.random.normal((4 * 32, d_in)).astype(mx.float16) * 0.05
        wq, sc, zp = mx.quantize(w_f16, group_size=64, bits=4)
        u_m = mx.random.normal((2, d_in)).astype(mx.float16) * 0.2
        q_m = mx.random.normal((2, 2, 64)).astype(mx.float16) * 0.2
        k_m = mx.random.normal((2, 2, 64)).astype(mx.float16) * 0.2
        g_m = -mx.abs(mx.random.normal((2, 4)).astype(mx.float16) * 0.1)
        b_m = mx.sigmoid(mx.random.normal((2, 4)).astype(mx.float16))
        st_m = mx.random.normal((2, 4, 64, 32)).astype(mx.float16) * 0.1

        yr_m, sr_m = ref_gated_deltanet_quant_step(
            u_m, wq, sc, zp, q_m, k_m, g_m, b_m, st_m, use_qk_l2norm_in_kernel=True
        )
        yg_m, sg_m = metal_ssm.ops.gated_deltanet_quant_step(
            u_m, wq, sc, zp, q_m, k_m, g_m, b_m, st_m, use_qk_l2norm_in_kernel=True
        )
        with metal_ssm.override_config(
            disabled_ops=frozenset({"gated_deltanet_quant_step"}), check_faults=True
        ):
            yfb_m, _ = metal_ssm.ops.gated_deltanet_quant_step(
                u_m, wq, sc, zp, q_m, k_m, g_m, b_m, st_m, use_qk_l2norm_in_kernel=True
            )
        mx.eval(yr_m, sr_m, yg_m, sg_m, yfb_m)
        np.testing.assert_allclose(_mx_np(yg_m), _mx_np(yr_m), atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(_mx_np(sg_m), _mx_np(sr_m), atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(_mx_np(yfb_m), _mx_np(yr_m), atol=1e-4, rtol=1e-4)

        u_t = torch.tensor(_mx_np(u_m), device="mps", dtype=torch.float16)
        qw_t = torch.tensor(np.array(wq.view(mx.uint8)), device="mps", dtype=torch.uint8)
        sc_t = torch.tensor(_mx_np(sc), device="mps", dtype=torch.float16)
        zp_t = torch.tensor(_mx_np(zp), device="mps", dtype=torch.float16)
        qt_q = torch.tensor(_mx_np(q_m), device="mps", dtype=torch.float16)
        kt_q = torch.tensor(_mx_np(k_m), device="mps", dtype=torch.float16)
        gt_q = torch.tensor(_mx_np(g_m), device="mps", dtype=torch.float16)
        bt_q = torch.tensor(_mx_np(b_m), device="mps", dtype=torch.float16)
        stt_q = torch.tensor(_mx_np(st_m), device="mps", dtype=torch.float16)

        yg_t, sg_t = metal_ssm.ops.gated_deltanet_quant_step(
            u_t, qw_t, sc_t, zp_t, qt_q, kt_q, gt_q, bt_q, stt_q, use_qk_l2norm_in_kernel=True
        )
        np.testing.assert_allclose(_torch_np(yg_t), _mx_np(yr_m), atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(_torch_np(sg_t), _mx_np(sr_m), atol=2e-3, rtol=2e-3)

        yd0, _ = metal_ssm.ops.gated_deltanet_quant_step(
            u_t[:0], qw_t, sc_t, zp_t, qt_q[:0], kt_q[:0], gt_q[:0], bt_q[:0], stt_q[:0]
        )
        assert yd0.shape == (0, 4, 32)
        ymd0, _ = metal_ssm.ops.gated_deltanet_quant_step(
            u_m[:0], wq, sc, zp, q_m[:0], k_m[:0], g_m[:0], b_m[:0], st_m[:0]
        )
        assert ymd0.shape == (0, 4, 32)

        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.gated_deltanet_quant_step(
                None, qw_t, sc_t, zp_t, qt_q, kt_q, gt_q, bt_q, stt_q
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.gated_deltanet_quant_step(
                u_t, qw_t, sc_t, zp_t, qt_q, kt_q[:, :1], gt_q, bt_q, stt_q
            )


@pytest.mark.requires_torch_mps
@pytest.mark.parametrize("scale", [None, 0.3])
@pytest.mark.parametrize("l2norm", [False, True])
@pytest.mark.parametrize("seq_len", [1, 64, 150])
def test_torch_matmul_path_matches_kernels(seq_len: int, l2norm: bool, scale: float | None) -> None:
    """Dense calls run as matmuls; outputs, final state and gradients equal the kernels'."""
    import torch

    rng = np.random.default_rng(77)
    data = _sample_deltanet_np(rng, batch=2, seq_len=seq_len, h_k=2, h_v=4, k_dim=64, v_dim=128)
    names = ("q", "k", "v", "g", "beta", "s0")
    results = []
    for policy, path in ((None, True), (metal_ssm.CheckpointPolicy(), False)):
        args = [torch.tensor(data[n], device="mps", requires_grad=True) for n in names]
        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(profile_dispatch=True):
            out, state = metal_ssm.ops.gated_deltanet(
                *args[:5],
                initial_state=args[5],
                return_final_state=True,
                use_qk_l2norm_in_kernel=l2norm,
                scale=scale,
                checkpoint_policy=policy,
            )
        ran = {key[5] for key in metal_ssm.get_dispatch_telemetry()}
        assert ("matmul" in ran) is path, ran
        ((out**2).sum() + (state**2).sum()).backward()
        results.append([out, state, *(a.grad for a in args)])
    for name, got, want in zip(("out", "state", *names), *results, strict=True):
        err = float((got - want).abs().max() / want.abs().max().clamp_min(1e-12))
        assert err < 2e-5, (name, err)


@pytest.mark.requires_torch_mps
def test_torch_matmul_training_holds_no_intermediates() -> None:
    """Between forward and backward the dense path keeps little more than its output."""
    import torch

    rng = np.random.default_rng(78)
    data = _sample_deltanet_np(rng, batch=1, seq_len=1024, h_k=4, h_v=4, k_dim=64, v_dim=64)
    args = [
        torch.tensor(data[n], device="mps", requires_grad=True)
        for n in ("q", "k", "v", "g", "beta")
    ]
    metal_ssm.ops.gated_deltanet(*args).sum().backward()
    torch.mps.synchronize()
    before = torch.mps.current_allocated_memory()
    out = metal_ssm.ops.gated_deltanet(*args)
    torch.mps.synchronize()
    held = torch.mps.current_allocated_memory() - before
    assert held < 3 * out.numel() * out.element_size(), held
    out.sum().backward()
