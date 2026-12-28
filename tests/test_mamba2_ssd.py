from __future__ import annotations

import math

import numpy as np
import pytest

import metal_ssm
from metal_ssm.reference import ref_mamba2_ssd


def _softplus_np(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _np_mamba2_recurrent_ref(
    x: np.ndarray,
    dt: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray | None = None,
    z: np.ndarray | None = None,
    *,
    dt_bias: np.ndarray | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    initial_state: np.ndarray | None = None,
    return_final_state: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    x64 = x.astype(np.float64)
    dt64 = dt.astype(np.float64)
    a64 = A.astype(np.float64)
    b64 = B.astype(np.float64)
    c64 = C.astype(np.float64)

    batch, seq_len, nheads, head_dim = x64.shape
    ngroups = b64.shape[2]
    d_state = b64.shape[3]
    heads_per_group = nheads // ngroups

    if dt_bias is not None:
        dt64 = dt64 + dt_bias.astype(np.float64)[None, None, :]
    if dt_softplus:
        dt64 = _softplus_np(dt64)
    dt64 = np.clip(dt64, dt_limit[0], dt_limit[1])

    b_exp = np.repeat(b64, heads_per_group, axis=2)  # (B, L, H, N)
    c_exp = np.repeat(c64, heads_per_group, axis=2)  # (B, L, H, N)

    if initial_state is not None:
        state = initial_state.astype(np.float64).copy()
    else:
        state = np.zeros((batch, nheads, head_dim, d_state), dtype=np.float64)

    out = np.zeros((batch, seq_len, nheads, head_dim), dtype=np.float64)
    for t in range(seq_len):
        dt_t = dt64[:, t, :]  # (B, H)
        decay = np.exp(np.minimum(dt_t * a64[None, :], 0.0))  # (B, H)
        x_t = x64[:, t, :, :]  # (B, H, P)
        b_t = b_exp[:, t, :, :]  # (B, H, N)
        c_t = c_exp[:, t, :, :]  # (B, H, N)

        state = (
            decay[:, :, None, None] * state
            + (dt_t[:, :, None] * x_t)[:, :, :, None] * b_t[:, :, None, :]
        )
        y_t = np.einsum("bhpn,bhn->bhp", state, c_t)
        if D is not None:
            d64 = D.astype(np.float64)
            if d64.ndim == 1:
                y_t = y_t + d64[None, :, None] * x_t
            else:
                y_t = y_t + d64[None, :, :] * x_t
        if z is not None:
            z_t = z[:, t, :, :].astype(np.float64)
            y_t = y_t * _silu_np(z_t)
        out[:, t, :, :] = y_t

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


def _assert_ssd_parity(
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
        err_msg=f"{label} ({dtype_name}) exceeded atol={atol}, rtol={rtol}",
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


def _sample_mamba2_inputs_np(
    rng: np.random.Generator,
    *,
    batch: int,
    seq_len: int,
    nheads: int,
    ngroups: int,
    head_dim: int,
    d_state: int,
) -> dict[str, np.ndarray]:
    return {
        "x": (rng.standard_normal((batch, seq_len, nheads, head_dim)) * 0.4).astype(np.float32),
        "dt": (rng.uniform(-2.0, -0.5, size=(batch, seq_len, nheads))).astype(np.float32),
        "A": (-rng.uniform(0.2, 1.5, size=(nheads,))).astype(np.float32),
        "B": (rng.standard_normal((batch, seq_len, ngroups, d_state)) * 0.25).astype(np.float32),
        "C": (rng.standard_normal((batch, seq_len, ngroups, d_state)) * 0.25).astype(np.float32),
        "D": (rng.standard_normal((nheads,)) * 0.2).astype(np.float32),
        "z": (rng.standard_normal((batch, seq_len, nheads, head_dim)) * 0.4).astype(np.float32),
        "dt_bias": (rng.standard_normal((nheads,)) * 0.1).astype(np.float32),
        "h0": (rng.standard_normal((batch, nheads, head_dim, d_state)) * 0.2).astype(np.float32),
    }


class TestMamba2SSDForwardAndStep:
    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("ngroups", [1, 8])
    @pytest.mark.parametrize("chunk_size", [64, 256])
    def test_torch_prefill_gqa_and_chunk_subdivision(
        self,
        ngroups: int,
        chunk_size: int,
        hardware_tier_override: str,
    ) -> None:
        import torch

        rng = np.random.default_rng(2000 + ngroups + chunk_size)
        data = _sample_mamba2_inputs_np(
            rng,
            batch=1,
            seq_len=131,
            nheads=32,
            ngroups=ngroups,
            head_dim=64,
            d_state=64,
        )
        ref_out, ref_state = _np_mamba2_recurrent_ref(
            data["x"],
            data["dt"],
            data["A"],
            data["B"],
            data["C"],
            data["D"],
            data["z"],
            dt_bias=data["dt_bias"],
            dt_softplus=True,
            dt_limit=(0.0, 4.0),
            initial_state=data["h0"],
            return_final_state=True,
        )

        x_t = torch.tensor(data["x"], device="mps", dtype=torch.float32)
        dt_t = torch.tensor(data["dt"], device="mps", dtype=torch.float32)
        a_t = torch.tensor(data["A"], device="mps", dtype=torch.float32)
        b_t = torch.tensor(data["B"], device="mps", dtype=torch.float32)
        c_t = torch.tensor(data["C"], device="mps", dtype=torch.float32)
        d_t = torch.tensor(data["D"], device="mps", dtype=torch.float32)
        z_t = torch.tensor(data["z"], device="mps", dtype=torch.float32)
        dtb_t = torch.tensor(data["dt_bias"], device="mps", dtype=torch.float32)
        h0_t = torch.tensor(data["h0"], device="mps", dtype=torch.float32)

        out, fstate = metal_ssm.ops.mamba2_ssd(
            x_t,
            dt_t,
            a_t,
            b_t,
            c_t,
            D=d_t,
            z=z_t,
            dt_bias=dtb_t,
            dt_softplus=True,
            dt_limit=(0.0, 4.0),
            initial_state=h0_t,
            return_final_state=True,
            chunk_size=chunk_size,
        )
        tag = f"torch_ssd_fwd[G={ngroups},C={chunk_size},{hardware_tier_override}]"
        _assert_ssd_parity(_torch_np(out), ref_out, dtype_name="fp32", label=f"{tag}_out")
        _assert_ssd_parity(_torch_np(fstate), ref_state, dtype_name="fp32", label=f"{tag}_state")

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize("ngroups", [1, 8])
    @pytest.mark.parametrize("chunk_size", [64, 256])
    def test_mlx_prefill_gqa_and_chunk_subdivision(
        self,
        ngroups: int,
        chunk_size: int,
        hardware_tier_override: str,
    ) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(2100 + ngroups + chunk_size)
        data = _sample_mamba2_inputs_np(
            rng,
            batch=1,
            seq_len=131,
            nheads=32,
            ngroups=ngroups,
            head_dim=64,
            d_state=64,
        )
        ref_out, ref_state = _np_mamba2_recurrent_ref(
            data["x"],
            data["dt"],
            data["A"],
            data["B"],
            data["C"],
            data["D"],
            data["z"],
            dt_bias=data["dt_bias"],
            dt_softplus=True,
            dt_limit=(0.0, 4.0),
            initial_state=data["h0"],
            return_final_state=True,
        )

        out, fstate = metal_ssm.ops.mamba2_ssd(
            mx.array(data["x"]),
            mx.array(data["dt"]),
            mx.array(data["A"]),
            mx.array(data["B"]),
            mx.array(data["C"]),
            D=mx.array(data["D"]),
            z=mx.array(data["z"]),
            dt_bias=mx.array(data["dt_bias"]),
            dt_softplus=True,
            dt_limit=(0.0, 4.0),
            initial_state=mx.array(data["h0"]),
            return_final_state=True,
            chunk_size=chunk_size,
        )
        tag = f"mlx_ssd_fwd[G={ngroups},C={chunk_size},{hardware_tier_override}]"
        _assert_ssd_parity(_mx_np(out), ref_out, dtype_name="fp32", label=f"{tag}_out")
        _assert_ssd_parity(_mx_np(fstate), ref_state, dtype_name="fp32", label=f"{tag}_state")

    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    def test_torch_mamba2_step_matches_prefill_and_hybrid_vs_fused(
        self,
        dtype_name: str,
        hardware_tier_override: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import torch

        import metal_ssm.torch_backend.dispatch as torch_dispatch

        # The tensor-op forward would serve both calls on M5; this test is about the others.
        monkeypatch.setattr(torch_dispatch, "_MAMBA2_TC_ENABLED", False)

        dtype_map = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        tdtype = dtype_map[dtype_name]
        rng = np.random.default_rng(2200)
        data = _sample_mamba2_inputs_np(
            rng, batch=2, seq_len=19, nheads=8, ngroups=2, head_dim=64, d_state=64
        )

        x_t = torch.tensor(data["x"], device="mps", dtype=tdtype)
        dt_t = torch.tensor(data["dt"], device="mps", dtype=tdtype)
        a_t = torch.tensor(data["A"], device="mps", dtype=tdtype)
        b_t = torch.tensor(data["B"], device="mps", dtype=tdtype)
        c_t = torch.tensor(data["C"], device="mps", dtype=tdtype)
        d_t = torch.tensor(data["D"], device="mps", dtype=tdtype)
        z_t = torch.tensor(data["z"], device="mps", dtype=tdtype)
        dtb_t = torch.tensor(data["dt_bias"], device="mps", dtype=tdtype)
        h0_t = torch.tensor(data["h0"], device="mps", dtype=tdtype)

        with metal_ssm.override_config(disable_fused_tiles=False):
            out_fused, st_fused = metal_ssm.ops.mamba2_ssd(
                x_t,
                dt_t,
                a_t,
                b_t,
                c_t,
                D=d_t,
                z=z_t,
                dt_bias=dtb_t,
                dt_softplus=True,
                initial_state=h0_t,
                return_final_state=True,
            )

        with metal_ssm.override_config(disable_fused_tiles=True):
            out_hybrid, st_hybrid = metal_ssm.ops.mamba2_ssd(
                x_t,
                dt_t,
                a_t,
                b_t,
                c_t,
                D=d_t,
                z=z_t,
                dt_bias=dtb_t,
                dt_softplus=True,
                initial_state=h0_t,
                return_final_state=True,
            )

        _assert_ssd_parity(
            _torch_np(out_fused),
            _torch_np(out_hybrid),
            dtype_name=dtype_name,
            label=f"torch_fused_vs_hybrid[{dtype_name},{hardware_tier_override}]",
        )
        _assert_ssd_parity(
            _torch_np(st_fused),
            _torch_np(st_hybrid),
            dtype_name=dtype_name,
            label="torch_state_fused_vs_hybrid",
        )

        # Token-by-token mamba2_step equivalence
        state = h0_t.clone()
        steps = []
        for t in range(x_t.shape[1]):
            y_t, state = metal_ssm.ops.mamba2_step(
                x_t[:, t],
                dt_t[:, t],
                a_t,
                b_t[:, t],
                c_t[:, t],
                state,
                D=d_t,
                z=z_t[:, t],
                dt_bias=dtb_t,
                dt_softplus=True,
            )
            steps.append(y_t.unsqueeze(1))

        stacked = torch.cat(steps, dim=1)
        _assert_ssd_parity(
            _torch_np(stacked),
            _torch_np(out_fused),
            dtype_name=dtype_name,
            label=f"torch_step_vs_prefill[{dtype_name}]",
        )
        _assert_ssd_parity(
            _torch_np(state),
            _torch_np(st_fused),
            dtype_name=dtype_name,
            label=f"torch_step_state[{dtype_name}]",
        )

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    def test_mlx_mamba2_step_matches_prefill_and_hybrid_vs_fused(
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
        rng = np.random.default_rng(2300)
        data = _sample_mamba2_inputs_np(
            rng, batch=2, seq_len=19, nheads=8, ngroups=2, head_dim=64, d_state=64
        )

        x_mx = mx.array(data["x"]).astype(mdtype)
        dt_mx = mx.array(data["dt"]).astype(mdtype)
        a_mx = mx.array(data["A"]).astype(mdtype)
        b_mx = mx.array(data["B"]).astype(mdtype)
        c_mx = mx.array(data["C"]).astype(mdtype)
        d_mx = mx.array(data["D"]).astype(mdtype)
        z_mx = mx.array(data["z"]).astype(mdtype)
        dtb_mx = mx.array(data["dt_bias"]).astype(mdtype)
        h0_mx = mx.array(data["h0"]).astype(mdtype)

        with metal_ssm.override_config(disable_fused_tiles=False):
            out_fused, st_fused = metal_ssm.ops.mamba2_ssd(
                x_mx,
                dt_mx,
                a_mx,
                b_mx,
                c_mx,
                D=d_mx,
                z=z_mx,
                dt_bias=dtb_mx,
                dt_softplus=True,
                initial_state=h0_mx,
                return_final_state=True,
            )

        with metal_ssm.override_config(disable_fused_tiles=True):
            out_hybrid, st_hybrid = metal_ssm.ops.mamba2_ssd(
                x_mx,
                dt_mx,
                a_mx,
                b_mx,
                c_mx,
                D=d_mx,
                z=z_mx,
                dt_bias=dtb_mx,
                dt_softplus=True,
                initial_state=h0_mx,
                return_final_state=True,
            )

        _assert_ssd_parity(
            _mx_np(out_fused),
            _mx_np(out_hybrid),
            dtype_name=dtype_name,
            label=f"mlx_fused_vs_hybrid[{dtype_name},{hardware_tier_override}]",
        )
        _assert_ssd_parity(
            _mx_np(st_fused),
            _mx_np(st_hybrid),
            dtype_name=dtype_name,
            label="mlx_state_fused_vs_hybrid",
        )

        state = h0_mx
        steps = []
        for t in range(data["x"].shape[1]):
            y_t, state = metal_ssm.ops.mamba2_step(
                x_mx[:, t],
                dt_mx[:, t],
                a_mx,
                b_mx[:, t],
                c_mx[:, t],
                state,
                D=d_mx,
                z=z_mx[:, t],
                dt_bias=dtb_mx,
                dt_softplus=True,
            )
            steps.append(mx.expand_dims(y_t, axis=1))

        stacked = mx.concatenate(steps, axis=1)
        _assert_ssd_parity(
            _mx_np(stacked),
            _mx_np(out_fused),
            dtype_name=dtype_name,
            label=f"mlx_step_vs_prefill[{dtype_name}]",
        )


class TestMamba2SSDBackwardParity:
    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("seq_len", [64, 513, 4096, 32768])
    def test_torch_backward_parity_across_sequence_lengths(
        self,
        seq_len: int,
        hardware_tier_override: str,
    ) -> None:
        import torch

        rng = np.random.default_rng(2400 + seq_len)
        batch = 1
        nheads = 4
        ngroups = 2
        head_dim = 64
        d_state = 64
        tdtype = torch.bfloat16 if seq_len >= 4096 else torch.float32
        dname = "bf16" if seq_len >= 4096 else "fp32"

        data = _sample_mamba2_inputs_np(
            rng,
            batch=batch,
            seq_len=seq_len,
            nheads=nheads,
            ngroups=ngroups,
            head_dim=head_dim,
            d_state=d_state,
        )
        dout_np = (rng.standard_normal((batch, seq_len, nheads, head_dim)) * 0.05).astype(
            np.float32
        )

        def _make_vars(dtype: torch.dtype) -> list[torch.Tensor]:
            keys = ("x", "dt", "A", "B", "C", "D", "z", "h0")
            return [
                torch.tensor(data[k], device="mps", dtype=dtype, requires_grad=True) for k in keys
            ]

        vars_kern = _make_vars(tdtype)
        dout_t = torch.tensor(dout_np, device="mps", dtype=tdtype)
        out_kern = metal_ssm.ops.mamba2_ssd(
            vars_kern[0],
            vars_kern[1],
            vars_kern[2],
            vars_kern[3],
            vars_kern[4],
            D=vars_kern[5],
            z=vars_kern[6],
            dt_softplus=True,
            initial_state=vars_kern[7],
        )
        (out_kern.float() * dout_t.float()).sum().backward()

        vars_ref = [v.detach().to(torch.float32).requires_grad_(True) for v in vars_kern]
        dout_ref = dout_t.to(torch.float32)
        out_ref = ref_mamba2_ssd(
            vars_ref[0],
            vars_ref[1],
            vars_ref[2],
            vars_ref[3],
            vars_ref[4],
            D=vars_ref[5],
            z=vars_ref[6],
            dt_softplus=True,
            initial_state=vars_ref[7],
        )
        (out_ref * dout_ref).sum().backward()

        tag = f"torch_ssd_bwd[L={seq_len},{dname},{hardware_tier_override}]"
        _assert_ssd_parity(
            _torch_np(out_kern), _torch_np(out_ref), dtype_name=dname, label=f"{tag}_out"
        )
        names = ("dx", "ddt", "dA", "dB", "dC", "dD", "dz", "dh0")
        for gname, vk, vr in zip(names, vars_kern, vars_ref, strict=True):
            assert vk.grad is not None and vr.grad is not None
            _assert_ssd_parity(
                _torch_np(vk.grad), _torch_np(vr.grad), dtype_name=dname, label=f"{tag}_{gname}"
            )

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize("seq_len", [64, 513, 4096])
    @pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
    def test_mlx_backward_parity_vs_reference(
        self,
        seq_len: int,
        dtype_name: str,
        hardware_tier_override: str,
    ) -> None:
        import mlx.core as mx

        if seq_len == 4096 and dtype_name == "fp32":
            pytest.skip("4096-token sweep covered in fp16/bf16 on MLX to keep runtime fast")

        dtype_map = {
            "fp32": mx.float32,
            "fp16": mx.float16,
            "bf16": mx.bfloat16,
        }
        mdtype = dtype_map[dtype_name]
        rng = np.random.default_rng(2500 + seq_len)
        data = _sample_mamba2_inputs_np(
            rng, batch=1, seq_len=seq_len, nheads=4, ngroups=2, head_dim=64, d_state=64
        )
        dout_mx = mx.array(
            (rng.standard_normal((1, seq_len, 4, 64)) * 0.05).astype(np.float32)
        ).astype(mdtype)

        args_mx = tuple(
            mx.array(data[k]).astype(mdtype) for k in ("x", "dt", "A", "B", "C", "D", "z", "h0")
        )
        args_ref = tuple(a.astype(mx.float32) for a in args_mx)
        dout_f32 = dout_mx.astype(mx.float32)

        def loss_kern(
            xi: mx.array,
            dti: mx.array,
            ai: mx.array,
            bi: mx.array,
            ci: mx.array,
            di: mx.array,
            zi: mx.array,
            h0i: mx.array,
        ) -> mx.array:
            y = metal_ssm.ops.mamba2_ssd(
                xi, dti, ai, bi, ci, D=di, z=zi, dt_softplus=True, initial_state=h0i
            )
            return mx.sum(y.astype(mx.float32) * dout_f32)

        def loss_ref(
            xi: mx.array,
            dti: mx.array,
            ai: mx.array,
            bi: mx.array,
            ci: mx.array,
            di: mx.array,
            zi: mx.array,
            h0i: mx.array,
        ) -> mx.array:
            y = ref_mamba2_ssd(xi, dti, ai, bi, ci, D=di, z=zi, dt_softplus=True, initial_state=h0i)
            return mx.sum(y * dout_f32)

        grads_kern = mx.grad(loss_kern, argnums=tuple(range(8)))(*args_mx)
        grads_ref = mx.grad(loss_ref, argnums=tuple(range(8)))(*args_ref)
        mx.eval(*grads_kern, *grads_ref)

        names = ("dx", "ddt", "dA", "dB", "dC", "dD", "dz", "dh0")
        tag = f"mlx_ssd_bwd[L={seq_len},{dtype_name},{hardware_tier_override}]"
        for gname, gk, gr in zip(names, grads_kern, grads_ref, strict=True):
            _assert_ssd_parity(
                _mx_np(gk), _mx_np(gr), dtype_name=dtype_name, label=f"{tag}_{gname}"
            )

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize(
        ("dtype_name", "seq_len", "d_state", "head_dim", "d_mode", "use_z", "quant"),
        [
            ("fp32", 200, 64, 64, 1, True, False),
            ("fp32", 513, 128, 64, 2, False, True),
            ("fp16", 130, 64, 128, 0, True, False),
            ("bf16", 700, 64, 64, 1, True, True),
        ],
    )
    def test_mlx_tensor_op_backward_matches_recompute_kernel(
        self,
        monkeypatch: pytest.MonkeyPatch,
        dtype_name: str,
        seq_len: int,
        d_state: int,
        head_dim: int,
        d_mode: int,
        use_z: bool,
        quant: bool,
    ) -> None:
        """The Metal 4 tensor-op backward (forced on every tier) matches the recompute kernel."""
        import mlx.core as mx

        from metal_ssm import CheckpointPolicy
        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        mdtype = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}[dtype_name]
        rng = np.random.default_rng(7100 + seq_len)
        batch, nheads, ngroups = 2, 4, 2

        def rand(*shape: int, scale: float = 1.0) -> mx.array:
            return mx.array((scale * rng.standard_normal(shape)).astype(np.float32))

        x = rand(batch, seq_len, nheads, head_dim).astype(mdtype)
        dt = rand(batch, seq_len, nheads, scale=0.7).astype(mdtype)
        a_log = -mx.abs(rand(nheads)) - 0.1
        b_mat = rand(batch, seq_len, ngroups, d_state, scale=0.3).astype(mdtype)
        c_mat = rand(batch, seq_len, ngroups, d_state, scale=0.3).astype(mdtype)
        dt_bias = rand(nheads, scale=0.3)
        d_skip = {0: None, 1: rand(nheads), 2: rand(nheads, head_dim)}[d_mode]
        z = rand(batch, seq_len, nheads, head_dim).astype(mdtype) if use_z else None
        h0 = rand(batch, nheads, head_dim, d_state, scale=0.2).astype(mdtype)
        w_y = rand(batch, seq_len, nheads, head_dim)
        w_f = rand(batch, nheads, head_dim, d_state)
        policy = (
            CheckpointPolicy(quant_mode="int8_sym_g64", anchor_every_n_chunks=3) if quant else None
        )
        extras = [v for v in (d_skip, z) if v is not None]

        def loss(*args: mx.array) -> mx.array:
            xi, dti, ai, bi, ci, dtbi, h0i, *rest = args
            di = rest.pop(0) if d_skip is not None else None
            zi = rest.pop(0) if z is not None else None
            y, fin = metal_ssm.ops.mamba2_ssd(
                xi,
                dti,
                ai,
                bi,
                ci,
                D=di,
                z=zi,
                dt_bias=dtbi,
                dt_softplus=True,
                dt_limit=(0.01, 0.6),
                initial_state=h0i,
                return_final_state=True,
                checkpoint_policy=policy,
            )
            return mx.sum(y.astype(mx.float32) * w_y) + mx.sum(fin.astype(mx.float32) * w_f)

        args = [x, dt, a_log, b_mat, c_mat, dt_bias, h0, *extras]
        argnums = tuple(range(len(args)))
        all_tiers = frozenset({"TIER_M1", "TIER_M2_M4", "TIER_M5"})
        monkeypatch.setattr(mlx_dispatch, "_MLX_MAMBA2_TC_BWD_TIERS", all_tiers)
        grads_tc = mx.grad(loss, argnums=argnums)(*args)
        mx.eval(*grads_tc)
        monkeypatch.setattr(mlx_dispatch, "_MLX_MAMBA2_TC_BWD_TIERS", frozenset())
        grads_ref = mx.grad(loss, argnums=argnums)(*args)
        mx.eval(*grads_ref)

        names = ["dx", "ddt", "dA", "dB", "dC", "ddt_bias", "dh0"]
        names += [n for n, v in (("dD", d_skip), ("dz", z)) if v is not None]
        # fp32 runs the tensor ops at full precision; half types use TF32 on M5.
        tol = 1e-4 if dtype_name == "fp32" else 2e-2
        for name, g_tc, g_ref in zip(names, grads_tc, grads_ref, strict=True):
            got = _mx_np(g_tc).astype(np.float64)
            want = _mx_np(g_ref).astype(np.float64)
            rel = float(np.abs(got - want).max() / (np.abs(want).max() + 1e-20))
            assert rel < tol, f"tensor-op bwd {name} [{dtype_name}, L={seq_len}]: rel {rel:.2e}"

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize(
        ("dtype_name", "lens", "seq_len", "d_state", "head_dim", "d_mode", "use_z", "quant"),
        [
            ("fp32", (100, 0, 200, 37), 400, 64, 64, 1, True, False),
            ("fp32", (64, 128, 1), 193, 128, 64, 2, False, False),
            ("fp16", (300, 5, 0), 320, 64, 128, 0, True, False),
            ("fp32", (513, 70, 190), 773, 64, 64, 1, True, True),
        ],
    )
    def test_mlx_varlen_chunk_path_matches_varlen_kernels(
        self,
        monkeypatch: pytest.MonkeyPatch,
        dtype_name: str,
        lens: tuple[int, ...],
        seq_len: int,
        d_state: int,
        head_dim: int,
        d_mode: int,
        use_z: bool,
        quant: bool,
    ) -> None:
        """Packed cu_seqlens batches on the chunk-parallel path match the varlen kernels.

        Covers empty sequences, sequences not a multiple of the chunk size and tokens past
        ``cu_seqlens[-1]``.
        """
        import mlx.core as mx

        from metal_ssm import CheckpointPolicy
        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        mdtype = {"fp32": mx.float32, "fp16": mx.float16}[dtype_name]
        rng = np.random.default_rng(7300 + seq_len)
        nheads, ngroups, nseq = 4, 2, len(lens)

        def rand(*shape: int, scale: float = 1.0) -> mx.array:
            return mx.array((scale * rng.standard_normal(shape)).astype(np.float32))

        cu = mx.array(np.concatenate([[0], np.cumsum(lens)]).astype(np.int32))
        x = rand(1, seq_len, nheads, head_dim).astype(mdtype)
        dt = rand(1, seq_len, nheads, scale=0.7).astype(mdtype)
        a_log = -mx.abs(rand(nheads)) - 0.1
        b_mat = rand(1, seq_len, ngroups, d_state, scale=0.3).astype(mdtype)
        c_mat = rand(1, seq_len, ngroups, d_state, scale=0.3).astype(mdtype)
        dt_bias = rand(nheads, scale=0.3)
        d_skip = {0: None, 1: rand(nheads), 2: rand(nheads, head_dim)}[d_mode]
        z = rand(1, seq_len, nheads, head_dim).astype(mdtype) if use_z else None
        h0 = rand(nseq, nheads, head_dim, d_state, scale=0.2).astype(mdtype)
        w_y = rand(1, seq_len, nheads, head_dim)
        w_f = rand(nseq, nheads, head_dim, d_state)
        policy = (
            CheckpointPolicy(quant_mode="int8_sym_g64", anchor_every_n_chunks=2) if quant else None
        )
        extras = [v for v in (d_skip, z) if v is not None]

        def run(*args: mx.array) -> tuple[mx.array, mx.array]:
            xi, dti, ai, bi, ci, dtbi, h0i, *rest = args
            di = rest.pop(0) if d_skip is not None else None
            zi = rest.pop(0) if z is not None else None
            y, fin = metal_ssm.ops.mamba2_ssd(
                xi,
                dti,
                ai,
                bi,
                ci,
                D=di,
                z=zi,
                dt_bias=dtbi,
                dt_softplus=True,
                dt_limit=(0.01, 0.6),
                initial_state=h0i,
                return_final_state=True,
                checkpoint_policy=policy,
                cu_seqlens=cu,
            )
            return y, fin

        def loss(*args: mx.array) -> mx.array:
            y, fin = run(*args)
            return mx.sum(y.astype(mx.float32) * w_y) + mx.sum(fin.astype(mx.float32) * w_f)

        args = [x, dt, a_log, b_mat, c_mat, dt_bias, h0, *extras]
        argnums = tuple(range(len(args)))
        results = []
        for tiers in (frozenset({"TIER_M1", "TIER_M2_M4", "TIER_M5"}), frozenset()):
            monkeypatch.setattr(mlx_dispatch, "_MLX_MAMBA2_TC_BWD_TIERS", tiers)
            outs = (*run(*args), *mx.grad(loss, argnums=argnums)(*args))
            mx.eval(*outs)
            results.append(outs)

        names = ["y", "fin", "dx", "ddt", "dA", "dB", "dC", "ddt_bias", "dh0"]
        names += [n for n, v in (("dD", d_skip), ("dz", z)) if v is not None]
        # int8 checkpoints round at different chunks in the packed layout.
        tol = 2e-2 if (quant or dtype_name != "fp32") else 1e-4
        for name, got, want in zip(names, *results, strict=True):
            g = _mx_np(got).astype(np.float64)
            w = _mx_np(want).astype(np.float64)
            rel = float(np.abs(g - w).max() / (np.abs(w).max() + 1e-20))
            assert rel < tol, f"varlen chunk path {name} [{dtype_name}, {lens}]: rel {rel:.2e}"


# (seq_len, batch, nheads, ngroups, head_dim, d_state, d_mode, use_z, dt_limit); the grids
# are for the default MIN_THREADGROUPS = 64.
_BWD_GRID_CASES = [
    # One partial chunk; 5 heads per group, one threadgroup per head.
    (37, 1, 10, 2, 64, 64, 1, True, (0.0, math.inf)),
    # Partial tail chunk; 36 threadgroups unsplit -> uneven split (3 + 2 heads).
    (513, 2, 10, 2, 64, 64, 1, True, (0.0, math.inf)),
    # ngroups = 1, per-channel D, dt clamped on both sides.
    (200, 1, 6, 1, 64, 128, 2, False, (0.14, 0.3)),
    # One head per group: nothing to split, only the tail chunk changes path.
    (130, 3, 4, 4, 128, 64, 0, True, (0.0, math.inf)),
]


class TestMamba2SSDBackwardGrid:
    """Head splitting and the partial tail chunk of ``mamba2_recompute_bwd``.

    The loss also reads the final state: only its gradient reaches the padding of the
    tail chunk (the co-state after the last token is zero otherwise).
    """

    def test_heads_per_threadgroup_policy(self) -> None:
        from metal_ssm import _mamba2_bwd as mb

        assert mb.heads_per_threadgroup(mb.MIN_THREADGROUPS, 1, 1, 32) == (0, 1)
        assert mb.heads_per_threadgroup(1, 8, 1, 1) == (0, 1)
        assert mb.heads_per_threadgroup(1, 1, 1, 32) == (1, 32)
        assert mb.heads_per_threadgroup(9, 2, 2, 5) == (3, 2)
        for base in range(1, 2 * mb.MIN_THREADGROUPS, 7):
            for hpg in (1, 2, 5, 24, 32, 80):
                per_tg, tgs = mb.heads_per_threadgroup(base, 1, 1, hpg)
                if per_tg == 0:
                    assert tgs == 1 and (hpg == 1 or base >= mb.MIN_THREADGROUPS)
                    continue
                # Every head is covered exactly once, by a non-empty threadgroup.
                assert tgs > 1 and (tgs - 1) * per_tg < hpg <= tgs * per_tg

    @staticmethod
    def _case_data(case: tuple[object, ...]) -> dict[str, np.ndarray]:
        seq_len, batch, nheads, ngroups, head_dim, d_state, d_mode, _use_z, _dt_limit = case
        rng = np.random.default_rng(2900 + int(seq_len))  # type: ignore[call-overload]
        data = _sample_mamba2_inputs_np(
            rng,
            batch=batch,  # type: ignore[arg-type]
            seq_len=seq_len,  # type: ignore[arg-type]
            nheads=nheads,  # type: ignore[arg-type]
            ngroups=ngroups,  # type: ignore[arg-type]
            head_dim=head_dim,  # type: ignore[arg-type]
            d_state=d_state,  # type: ignore[arg-type]
        )
        if d_mode == 2:
            data["D"] = (rng.standard_normal((nheads, head_dim)) * 0.2).astype(np.float32)
        data["dout"] = (rng.standard_normal(data["x"].shape) * 0.05).astype(np.float32)
        data["dfin"] = (rng.standard_normal(data["h0"].shape) * 0.05).astype(np.float32)
        return data

    @pytest.mark.requires_mlx
    @pytest.mark.parametrize("case", _BWD_GRID_CASES, ids=lambda c: f"L{c[0]}_H{c[2]}_G{c[3]}")
    @pytest.mark.parametrize("min_tgs", [0, None, 10**9], ids=["unsplit", "default", "split"])
    def test_mlx_split_heads_and_tail_chunk_match_reference(
        self,
        monkeypatch: pytest.MonkeyPatch,
        case: tuple[object, ...],
        min_tgs: int | None,
        hardware_tier_override: str,
    ) -> None:
        import mlx.core as mx

        from metal_ssm import _mamba2_bwd as mb
        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        # Always the recompute kernel (M5 would take the tensor-op backward).
        monkeypatch.setattr(mlx_dispatch, "_MLX_MAMBA2_TC_BWD_TIERS", frozenset())
        if min_tgs is not None:
            monkeypatch.setattr(mb, "MIN_THREADGROUPS", min_tgs)
        seq_len, _batch, nheads, ngroups, _p, _n, d_mode, use_z, dt_limit = case
        data = self._case_data(case)
        keys = ["x", "dt", "A", "B", "C", "dt_bias", "h0"]
        keys += ["D"] if d_mode else []
        keys += ["z"] if use_z else []
        args = tuple(mx.array(data[k]) for k in keys)
        dout, dfin = mx.array(data["dout"]), mx.array(data["dfin"])

        def make_loss(fn: object) -> object:
            def loss(*a: mx.array) -> mx.array:
                kw = dict(zip(keys, a, strict=True))
                y, fin = fn(  # type: ignore[operator]
                    kw["x"], kw["dt"], kw["A"], kw["B"], kw["C"],
                    D=kw.get("D"), z=kw.get("z"), dt_bias=kw["dt_bias"],
                    dt_softplus=True, dt_limit=dt_limit,
                    initial_state=kw["h0"], return_final_state=True,
                )  # fmt: skip
                return mx.sum(y.astype(mx.float32) * dout) + mx.sum(fin * dfin)

            return loss

        argnums = tuple(range(len(keys)))
        g_kern = mx.grad(make_loss(metal_ssm.ops.mamba2_ssd), argnums=argnums)(*args)  # type: ignore[arg-type]
        g_ref = mx.grad(make_loss(ref_mamba2_ssd), argnums=argnums)(*args)  # type: ignore[arg-type]
        mx.eval(*g_kern, *g_ref)
        tag = f"mlx_ssd_bwd_grid[L={seq_len},H={nheads},G={ngroups},{hardware_tier_override}]"
        for key, gk, gr in zip(keys, g_kern, g_ref, strict=True):
            _assert_ssd_parity(_mx_np(gk), _mx_np(gr), dtype_name="fp32", label=f"{tag}_d{key}")

    @pytest.mark.requires_torch_mps
    @pytest.mark.parametrize("case", _BWD_GRID_CASES, ids=lambda c: f"L{c[0]}_H{c[2]}_G{c[3]}")
    @pytest.mark.parametrize("min_tgs", [0, None, 10**9], ids=["unsplit", "default", "split"])
    def test_torch_split_heads_and_tail_chunk_match_reference(
        self,
        monkeypatch: pytest.MonkeyPatch,
        case: tuple[object, ...],
        min_tgs: int | None,
        hardware_tier_override: str,
    ) -> None:
        import torch

        from metal_ssm import _mamba2_bwd as mb

        if min_tgs is not None:
            monkeypatch.setattr(mb, "MIN_THREADGROUPS", min_tgs)
        seq_len, _batch, nheads, ngroups, _p, _n, d_mode, use_z, dt_limit = case
        data = self._case_data(case)
        keys = ["x", "dt", "A", "B", "C", "dt_bias", "h0"]
        keys += ["D"] if d_mode else []
        keys += ["z"] if use_z else []
        dout = torch.tensor(data["dout"], device="mps")
        dfin = torch.tensor(data["dfin"], device="mps")

        def grads(fn: object) -> list[np.ndarray]:
            kw = {k: torch.tensor(data[k], device="mps", requires_grad=True) for k in keys}
            y, fin = fn(  # type: ignore[operator]
                kw["x"], kw["dt"], kw["A"], kw["B"], kw["C"],
                D=kw.get("D"), z=kw.get("z"), dt_bias=kw["dt_bias"],
                dt_softplus=True, dt_limit=dt_limit,
                initial_state=kw["h0"], return_final_state=True,
            )  # fmt: skip
            ((y.float() * dout).sum() + (fin.float() * dfin).sum()).backward()
            return [_torch_np(kw[k].grad) for k in keys]

        g_kern, g_ref = grads(metal_ssm.ops.mamba2_ssd), grads(ref_mamba2_ssd)
        tag = f"torch_ssd_bwd_grid[L={seq_len},H={nheads},G={ngroups},{hardware_tier_override}]"
        for key, gk, gr in zip(keys, g_kern, g_ref, strict=True):
            _assert_ssd_parity(gk, gr, dtype_name="fp32", label=f"{tag}_d{key}")


class TestMamba2SSDReferenceFallbackAndValidation:
    @pytest.mark.requires_torch_mps
    def test_torch_disabled_ops_pure_reference_and_validation(self) -> None:
        import torch

        from metal_ssm.exceptions import (
            InvalidInputLayoutError,
            UnsupportedConfigurationError,
        )

        rng = np.random.default_rng(2700)
        data = _sample_mamba2_inputs_np(
            rng, batch=1, seq_len=130, nheads=4, ngroups=2, head_dim=64, d_state=64
        )
        x_t = torch.tensor(data["x"], device="mps", dtype=torch.float32)
        dt_t = torch.tensor(data["dt"], device="mps", dtype=torch.float32)
        a_t = torch.tensor(data["A"], device="mps", dtype=torch.float32)
        b_t = torch.tensor(data["B"], device="mps", dtype=torch.float32)
        c_t = torch.tensor(data["C"], device="mps", dtype=torch.float32)
        d_2d = torch.ones((4, 64), device="mps", dtype=torch.float32) * 0.2
        z_t = torch.tensor(data["z"], device="mps", dtype=torch.float32)
        dtb_t = torch.tensor(data["dt_bias"], device="mps", dtype=torch.float32)
        h0_t = torch.tensor(data["h0"], device="mps", dtype=torch.float32)
        cu_t = torch.tensor([0, 64, 130], device="mps", dtype=torch.int32)
        seq_idx_t = torch.zeros((1, 130), device="mps", dtype=torch.int32)
        seq_idx_t[:, 64:] = 1
        h0_var = torch.randn((2, 4, 64, 64), device="mps", dtype=torch.float32) * 0.1
        pol = metal_ssm.CheckpointPolicy(quant_mode="int8_sym_g64", seed=19)

        with metal_ssm.override_config(
            disabled_ops=frozenset({"all"}),
            check_faults=True,
            profile_dispatch=True,
        ):
            y_dense, st_dense = metal_ssm.ops.mamba2_ssd(
                x_t,
                dt_t,
                a_t,
                b_t,
                c_t,
                D=d_2d,
                z=z_t,
                dt_bias=dtb_t,
                dt_softplus=True,
                dt_limit=(0.0, 5.0),
                initial_state=h0_t,
                return_final_state=True,
                checkpoint_policy=pol,
            )
            assert y_dense.shape == (1, 130, 4, 64) and st_dense.shape == (1, 4, 64, 64)

            y_cu, st_cu = metal_ssm.ops.mamba2_ssd(
                x_t,
                dt_t,
                a_t,
                b_t,
                c_t,
                D=d_2d,
                z=z_t,
                dt_bias=dtb_t,
                dt_softplus=True,
                initial_state=h0_var,
                return_final_state=True,
                cu_seqlens=cu_t,
            )
            assert y_cu.shape == (1, 130, 4, 64) and st_cu.shape == (2, 4, 64, 64)

            y_si = metal_ssm.ops.mamba2_ssd(
                x_t,
                dt_t,
                a_t,
                b_t,
                c_t,
                dt_softplus=True,
                seq_idx=seq_idx_t,
            )
            assert y_si.shape == (1, 130, 4, 64)

            y_step, next_st = metal_ssm.ops.mamba2_step(
                x_t[:, 0],
                dt_t[:, 0],
                a_t,
                b_t[:, 0],
                c_t[:, 0],
                h0_t,
                D=d_2d,
                z=z_t[:, 0],
                dt_bias=dtb_t,
                dt_softplus=True,
                dt_limit=(0.0, 5.0),
            )
            assert y_step.shape == (1, 4, 64) and next_st.shape == (1, 4, 64, 64)

        # Validation error branches
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.mamba2_ssd(x_t, dt_t, a_t, b_t, c_t, chunk_size=32)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(x_t[:, 0], dt_t, a_t, b_t, c_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(x_t, dt_t[:, :10], a_t, b_t, c_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(x_t, dt_t, a_t[:2], b_t, c_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(x_t, dt_t, a_t, b_t[:, :10], c_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(x_t, dt_t, a_t, b_t, c_t[:, :, :1])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(x_t, dt_t, a_t, b_t, c_t, cu_seqlens=cu_t, seq_idx=seq_idx_t)
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.mamba2_step(None, None, None, None, None, None)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_step(x_t[:, :2], dt_t[:, 0], a_t, b_t[:, 0], c_t[:, 0], h0_t)

    @pytest.mark.requires_mlx
    def test_mlx_disabled_ops_pure_reference_mamba2(self) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(2800)
        data = _sample_mamba2_inputs_np(
            rng, batch=1, seq_len=130, nheads=4, ngroups=2, head_dim=64, d_state=64
        )
        x_mx = mx.array(data["x"])
        dt_mx = mx.array(data["dt"])
        a_mx = mx.array(data["A"])
        b_mx = mx.array(data["B"])
        c_mx = mx.array(data["C"])
        d_2d = mx.ones((4, 64), dtype=mx.float32) * 0.2
        z_mx = mx.array(data["z"])
        dtb_mx = mx.array(data["dt_bias"])
        h0_mx = mx.array(data["h0"])
        cu_mx = mx.array([0, 64, 130], dtype=mx.int32)
        seq_idx_np = np.zeros((1, 130), dtype=np.int32)
        seq_idx_np[:, 64:] = 1
        seq_idx_mx = mx.array(seq_idx_np)
        h0_var = mx.array((rng.standard_normal((2, 4, 64, 64)) * 0.1).astype(np.float32))
        pol = metal_ssm.CheckpointPolicy(quant_mode="int8_sym_g64", seed=23)

        with metal_ssm.override_config(
            disabled_ops=frozenset({"all"}),
            check_faults=True,
            profile_dispatch=True,
        ):
            y_dense, st_dense = metal_ssm.ops.mamba2_ssd(
                x_mx,
                dt_mx,
                a_mx,
                b_mx,
                c_mx,
                D=d_2d,
                z=z_mx,
                dt_bias=dtb_mx,
                dt_softplus=True,
                dt_limit=(0.0, 5.0),
                initial_state=h0_mx,
                return_final_state=True,
                checkpoint_policy=pol,
            )
            y_cu, st_cu = metal_ssm.ops.mamba2_ssd(
                x_mx,
                dt_mx,
                a_mx,
                b_mx,
                c_mx,
                D=d_2d,
                dt_softplus=True,
                initial_state=h0_var,
                return_final_state=True,
                cu_seqlens=cu_mx,
            )
            y_si = metal_ssm.ops.mamba2_ssd(
                x_mx,
                dt_mx,
                a_mx,
                b_mx,
                c_mx,
                dt_softplus=True,
                seq_idx=seq_idx_mx,
            )
            y_step, next_st = metal_ssm.ops.mamba2_step(
                x_mx[:, 0],
                dt_mx[:, 0],
                a_mx,
                b_mx[:, 0],
                c_mx[:, 0],
                h0_mx,
                D=d_2d,
                z=z_mx[:, 0],
                dt_bias=dtb_mx,
                dt_softplus=True,
            )
            mx.eval(y_dense, st_dense, y_cu, st_cu, y_si, y_step, next_st)
            assert y_dense.shape == (1, 130, 4, 64) and st_cu.shape == (2, 4, 64, 64)
            assert y_si.shape == (1, 130, 4, 64) and y_step.shape == (1, 4, 64)

    @pytest.mark.requires_torch_mps
    @pytest.mark.requires_mlx
    def test_hybrid_unfused_fwd_bwd_and_validation_matrix(self) -> None:
        import mlx.core as mx
        import torch

        from metal_ssm.exceptions import (
            InvalidInputLayoutError,
            UnsupportedConfigurationError,
        )

        rng = np.random.default_rng(2900)
        data = _sample_mamba2_inputs_np(
            rng, batch=1, seq_len=70, nheads=4, ngroups=2, head_dim=64, d_state=64
        )

        # Hybrid (disable_fused_tiles=True) fwd + bwd parity on Torch & MLX with finite dt_limit
        x_t = torch.tensor(data["x"], device="mps", dtype=torch.float32, requires_grad=True)
        dt_t = torch.tensor(data["dt"], device="mps", dtype=torch.float32, requires_grad=True)
        a_t = torch.tensor(data["A"], device="mps", dtype=torch.float32, requires_grad=True)
        b_t = torch.tensor(data["B"], device="mps", dtype=torch.float32, requires_grad=True)
        c_t = torch.tensor(data["C"], device="mps", dtype=torch.float32, requires_grad=True)
        d_t = torch.ones((4,), device="mps", dtype=torch.float32, requires_grad=True)
        dtb_t = torch.tensor(data["dt_bias"], device="mps", dtype=torch.float32, requires_grad=True)
        h0_t = torch.tensor(data["h0"], device="mps", dtype=torch.float32, requires_grad=True)

        with metal_ssm.override_config(disable_fused_tiles=True, check_faults=True):
            yh_t, sh_t = metal_ssm.ops.mamba2_ssd(
                x_t,
                dt_t,
                a_t,
                b_t,
                c_t,
                D=d_t,
                dt_bias=dtb_t,
                dt_softplus=True,
                dt_limit=(0.01, 0.5),
                initial_state=h0_t,
                return_final_state=True,
            )
            (yh_t.sum() + 0.1 * sh_t.sum()).backward()
            assert x_t.grad is not None and h0_t.grad is not None

            x_mx = mx.array(data["x"])
            dt_mx = mx.array(data["dt"])
            a_mx = mx.array(data["A"])
            b_mx = mx.array(data["B"])
            c_mx = mx.array(data["C"])
            d_mx = mx.ones((4,), dtype=mx.float32)
            dtb_mx = mx.array(data["dt_bias"])
            h0_mx = mx.array(data["h0"])

            def loss_hyb(xi: mx.array, dti: mx.array, h0i: mx.array) -> mx.array:
                yo, sf = metal_ssm.ops.mamba2_ssd(
                    xi,
                    dti,
                    a_mx,
                    b_mx,
                    c_mx,
                    D=d_mx,
                    dt_bias=dtb_mx,
                    dt_softplus=True,
                    dt_limit=(0.01, 0.5),
                    initial_state=h0i,
                    return_final_state=True,
                )
                return mx.sum(yo) + 0.1 * mx.sum(sf)

            vh_m, gh_m = mx.value_and_grad(loss_hyb, argnums=(0, 1, 2))(x_mx, dt_mx, h0_mx)
            mx.eval(vh_m, *gh_m)
            np.testing.assert_allclose(_torch_np(x_t.grad), _mx_np(gh_m[0]), atol=2e-3, rtol=2e-3)

        # Layout & dtype validation checks on mamba2_ssd / mamba2_step
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(
                x_t, dt_t, a_t, b_t, c_t, D=torch.ones((2, 2, 2), device="mps")
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(x_t, dt_t, a_t, b_t, c_t, z=x_t[:, :5])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(x_t, dt_t, a_t, b_t, c_t, dt_bias=dtb_t[:2])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(
                x_t,
                dt_t,
                a_t,
                b_t,
                c_t,
                cu_seqlens=torch.zeros((1, 2), device="mps", dtype=torch.int32),
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(
                x_t,
                dt_t,
                a_t,
                b_t,
                c_t,
                seq_idx=torch.zeros((1, 5), device="mps", dtype=torch.int32),
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(
                x_t, dt_t, a_t, b_t, c_t, initial_state=torch.zeros((2, 4, 64, 64), device="mps")
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(
                x_t, dt_t, a_t, b_t, c_t, initial_state=torch.zeros((1, 2, 64, 64), device="mps")
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_step(x_t[:, 0], dt_t[:, :2, 0], a_t, b_t[:, 0], c_t[:, 0], h0_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_step(x_t[:, 0], dt_t[:, 0], a_t[:2], b_t[:, 0], c_t[:, 0], h0_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_step(x_t[:, 0], dt_t[:, 0], a_t, b_t[:, :2], c_t[:, 0], h0_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_step(x_t[:, 0], dt_t[:, 0], a_t, b_t[:, 0], c_t[:, 0, :1], h0_t)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_step(x_t[:, 0], dt_t[:, 0], a_t, b_t[:, 0], c_t[:, 0], h0_t[:, :2])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_step(
                x_t[:, 0], dt_t[:, 0], a_t, b_t[:, 0], c_t[:, 0], h0_t, D=dtb_t[:2]
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_step(
                x_t[:, 0], dt_t[:, 0], a_t, b_t[:, 0], c_t[:, 0], h0_t, z=x_t[:, :2]
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_step(
                x_t[:, 0], dt_t[:, 0], a_t, b_t[:, 0], c_t[:, 0], h0_t, dt_bias=dtb_t[:2]
            )
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.mamba2_ssd(
                mx.zeros((1, 8, 4, 64), dtype=mx.int32),
                dt_mx[:, :8],
                a_mx,
                b_mx[:, :8],
                c_mx[:, :8],
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_ssd(x_mx, dt_t, a_mx, b_mx, c_mx)
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.mamba2_ssd(
                x_t,
                dt_t,
                a_t,
                torch.zeros((1, int(x_t.shape[1]), 2, 576), device="mps", dtype=torch.float32),
                torch.zeros((1, int(x_t.shape[1]), 2, 576), device="mps", dtype=torch.float32),
            )

    @pytest.mark.requires_torch_mps
    @pytest.mark.requires_mlx
    def test_large_dstate_and_stage3_quant_step_parity(self) -> None:
        import mlx.core as mx
        import torch

        from metal_ssm.exceptions import (
            InvalidInputLayoutError,
            UnsupportedConfigurationError,
        )
        from metal_ssm.reference import ref_mamba2_quant_step

        # 1) D_STATE > 256 (384) and non-power-of-two (48, 300) backward regression
        for head_dim, d_state in ((64, 384), (48, 300)):
            xt = torch.randn((1, 130, 4, head_dim), device="mps", dtype=torch.float32) * 0.1
            dtt = torch.randn((1, 130, 4), device="mps", dtype=torch.float32) * 0.05 - 2.0
            at = -torch.exp(torch.randn((4,), device="mps", dtype=torch.float32) * 0.2)
            bt = torch.randn((1, 130, 2, d_state), device="mps", dtype=torch.float32) * 0.1
            ct = torch.randn((1, 130, 2, d_state), device="mps", dtype=torch.float32) * 0.1
            dt_skip = torch.randn((4,), device="mps", dtype=torch.float32) * 0.1
            h0t = torch.randn((1, 4, head_dim, d_state), device="mps", dtype=torch.float32) * 0.1

            ar = [t.clone().requires_grad_(True) for t in (xt, dtt, at, bt, ct, dt_skip, h0t)]
            ag = [t.clone().requires_grad_(True) for t in (xt, dtt, at, bt, ct, dt_skip, h0t)]
            yr, hfr = ref_mamba2_ssd(*ar[:6], initial_state=ar[6], return_final_state=True)
            yg, hfg = metal_ssm.ops.mamba2_ssd(
                *ag[:6], initial_state=ag[6], return_final_state=True
            )
            (yr.sum() + hfr.sum()).backward()
            (yg.sum() + hfg.sum()).backward()
            for r_t, g_t in zip(ar, ag, strict=True):
                assert r_t.grad is not None and g_t.grad is not None
                np.testing.assert_allclose(
                    _torch_np(g_t.grad), _torch_np(r_t.grad), atol=2e-3, rtol=2e-3
                )

            xm, dtm, am, bm, cm, dm, h0m = [
                mx.array(_torch_np(t)) for t in (xt, dtt, at, bt, ct, dt_skip, h0t)
            ]
            gr = mx.grad(
                lambda *a: (
                    mx.sum(ref_mamba2_ssd(*a[:6], initial_state=a[6], return_final_state=True)[0])
                    + mx.sum(ref_mamba2_ssd(*a[:6], initial_state=a[6], return_final_state=True)[1])
                ),
                argnums=tuple(range(7)),
            )(xm, dtm, am, bm, cm, dm, h0m)
            gg = mx.grad(
                lambda *a: (
                    mx.sum(
                        metal_ssm.ops.mamba2_ssd(
                            *a[:6], initial_state=a[6], return_final_state=True
                        )[0]
                    )
                    + mx.sum(
                        metal_ssm.ops.mamba2_ssd(
                            *a[:6], initial_state=a[6], return_final_state=True
                        )[1]
                    )
                ),
                argnums=tuple(range(7)),
            )(xm, dtm, am, bm, cm, dm, h0m)
            mx.eval(*gr, *gg)
            for rm, gm in zip(gr, gg, strict=True):
                np.testing.assert_allclose(_mx_np(gm), _mx_np(rm), atol=2e-3, rtol=2e-3)

        # 2) Stage 3 mamba2_quant_step (MLX + Torch, fused + explicit + disabled reference + validation)
        d_in = 128
        w_f16 = mx.random.normal((4 * 16 + 2 * 2 * 64 + 4, d_in)).astype(mx.float16) * 0.05
        wq, sc, zp = mx.quantize(w_f16, group_size=64, bits=4)
        u_m = mx.random.normal((2, d_in)).astype(mx.float16) * 0.2
        st_m = mx.random.normal((2, 4, 16, 64)).astype(mx.float16) * 0.1
        a_q = -mx.ones((4,), dtype=mx.float32)
        d_q = mx.ones((4,), dtype=mx.float16) * 0.5
        z_q = mx.random.normal((2, 4, 16)).astype(mx.float16) * 0.2
        dtb_q = mx.ones((4,), dtype=mx.float16) * 0.1

        yo_r, ns_r = ref_mamba2_quant_step(
            u_m, wq, sc, zp, a_q, st_m, D=d_q, z=z_q, dt_bias=dtb_q, dt_softplus=True, ngroups=2
        )
        yo_g, ns_g = metal_ssm.ops.mamba2_quant_step(
            u_m, wq, sc, zp, a_q, st_m, D=d_q, z=z_q, dt_bias=dtb_q, dt_softplus=True, ngroups=2
        )
        with metal_ssm.override_config(
            disabled_ops=frozenset({"mamba2_quant_step"}), check_faults=True
        ):
            yo_fb, _ = metal_ssm.ops.mamba2_quant_step(
                u_m, wq, sc, zp, a_q, st_m, D=d_q, z=z_q, dt_bias=dtb_q, dt_softplus=True, ngroups=2
            )
        mx.eval(yo_r, ns_r, yo_g, ns_g, yo_fb)
        np.testing.assert_allclose(_mx_np(yo_g), _mx_np(yo_r), atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(_mx_np(ns_g), _mx_np(ns_r), atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(_mx_np(yo_fb), _mx_np(yo_r), atol=1e-4, rtol=1e-4)

        u_t = torch.tensor(_mx_np(u_m), device="mps", dtype=torch.float16)
        qw_t = torch.tensor(np.array(wq.view(mx.uint8)), device="mps", dtype=torch.uint8)
        sc_t = torch.tensor(_mx_np(sc), device="mps", dtype=torch.float16)
        zp_t = torch.tensor(_mx_np(zp), device="mps", dtype=torch.float16)
        a_qt = torch.tensor(_mx_np(a_q), device="mps", dtype=torch.float32)
        st_qt = torch.tensor(_mx_np(st_m), device="mps", dtype=torch.float16)
        d_qt = torch.tensor(_mx_np(d_q), device="mps", dtype=torch.float16)
        z_qt = torch.tensor(_mx_np(z_q), device="mps", dtype=torch.float16)
        dtb_qt = torch.tensor(_mx_np(dtb_q), device="mps", dtype=torch.float16)

        yt_g, nst_g = metal_ssm.ops.mamba2_quant_step(
            u_t,
            qw_t,
            sc_t,
            zp_t,
            a_qt,
            st_qt,
            D=d_qt,
            z=z_qt,
            dt_bias=dtb_qt,
            dt_softplus=True,
            ngroups=2,
        )
        np.testing.assert_allclose(_torch_np(yt_g), _mx_np(yo_r), atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(_torch_np(nst_g), _mx_np(ns_r), atol=2e-3, rtol=2e-3)

        # Explicit dt, B, C path + batch=0 + validation errors
        dt_e = torch.randn((2, 4), device="mps", dtype=torch.float16) * 0.05
        b_e = torch.randn((2, 2, 64), device="mps", dtype=torch.float16) * 0.1
        c_e = torch.randn((2, 2, 64), device="mps", dtype=torch.float16) * 0.1
        yt_er, _ = ref_mamba2_quant_step(
            u_t, qw_t[:64], sc_t[:64], zp_t[:64], a_qt, st_qt, dt=dt_e, B=b_e, C=c_e, D=d_qt
        )
        yt_eg, _ = metal_ssm.ops.mamba2_quant_step(
            u_t, qw_t[:64], sc_t[:64], zp_t[:64], a_qt, st_qt, dt=dt_e, B=b_e, C=c_e, D=d_qt
        )
        np.testing.assert_allclose(_torch_np(yt_eg), _torch_np(yt_er), atol=2e-3, rtol=2e-3)

        y_b0, _ = metal_ssm.ops.mamba2_quant_step(
            u_t[:0], qw_t, sc_t, zp_t, a_qt, st_qt[:0], ngroups=2
        )
        assert y_b0.shape == (0, 4, 16)
        ym_b0, _ = metal_ssm.ops.mamba2_quant_step(u_m[:0], wq, sc, zp, a_q, st_m[:0], ngroups=2)
        assert ym_b0.shape == (0, 4, 16)

        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.mamba2_quant_step(None, qw_t, sc_t, zp_t, a_qt, st_qt)
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.mamba2_quant_step(u_t[:, :32], qw_t, sc_t, zp_t, a_qt, st_qt, ngroups=2)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_quant_step(
                u_t, qw_t[:64], sc_t[:64], zp_t[:64], a_qt, st_qt, dt=dt_e
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_quant_step(u_t, qw_t[:, :16], sc_t, zp_t, a_qt, st_qt, ngroups=2)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_quant_step(
                u_t[:, :, None], qw_t, sc_t, zp_t, a_qt, st_qt, ngroups=2
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_quant_step(
                u_t, qw_t[:10], sc_t[:10], zp_t[:10], a_qt, st_qt, ngroups=2
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_quant_step(u_t, qw_t, sc_t[:, :1], zp_t, a_qt, st_qt, ngroups=2)
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.mamba2_quant_step(
                u_t,
                qw_t.to(torch.float32),
                sc_t,
                zp_t,
                a_qt,
                st_qt,
                ngroups=2,
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_quant_step(u_t[:1], qw_t, sc_t, zp_t, a_qt, st_qt, ngroups=2)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_quant_step(u_t, qw_t, sc_t, zp_t, a_qt[:2], st_qt, ngroups=2)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_quant_step(
                u_t, qw_t, sc_t, zp_t, a_qt, st_qt, D=d_qt[:2], ngroups=2
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_quant_step(
                u_t, qw_t, sc_t, zp_t, a_qt, st_qt, z=z_qt[:, :2], ngroups=2
            )
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mamba2_quant_step(
                u_t, qw_t, sc_t, zp_t, a_qt, st_qt, dt_bias=dtb_qt[:2], ngroups=2
            )


def _torch_tc_forward_available() -> bool:
    import metal_ssm.torch_backend.dispatch as torch_dispatch

    return bool(torch_dispatch._torch_mamba2_use_tc(64, 64))


def _mamba2_fwd_paths() -> set[str]:
    return {
        str(key[5])
        for key in metal_ssm.get_dispatch_telemetry()
        if key[0] == "mamba2_ssd" and key[2] == "torch"
    }


@pytest.mark.requires_torch_mps
class TestMamba2SSDTensorOpForward:
    """The no-gradient forward on Metal 4 tensor ops (``mamba2_ssd_fwd_tc.metal``, M5)."""

    @pytest.mark.parametrize(
        ("nheads", "ngroups", "head_dim", "d_state", "batch", "seq_len", "variant"),
        [
            (6, 1, 64, 256, 1, 200, "full"),  # Falcon-H1 head; 16 channels per tile
            (8, 1, 64, 128, 2, 131, "full"),  # Granite 4.0 hybrid head
            (8, 2, 64, 64, 2, 128, "full"),  # 32 channels per tile, shared B / C
            (4, 4, 32, 64, 1, 37, "plain"),  # one partial chunk
            (2, 1, 24, 384, 1, 65, "d2"),  # 8 channels per tile, D per channel
            (4, 2, 48, 208, 3, 1, "plain"),  # a single token
            (3, 1, 64, 128, 1, 64, "limit"),
        ],
    )
    @pytest.mark.parametrize("dtype_name", ["fp32", "bf16", "fp16"])
    def test_matches_recurrence(
        self,
        nheads: int,
        ngroups: int,
        head_dim: int,
        d_state: int,
        batch: int,
        seq_len: int,
        variant: str,
        dtype_name: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import torch

        import metal_ssm.torch_backend.dispatch as torch_dispatch

        if not _torch_tc_forward_available():
            pytest.skip("needs the Metal 4 tensor ops (M5)")
        tdtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype_name]
        rng = np.random.default_rng(4100 + nheads + d_state + seq_len)
        data = _sample_mamba2_inputs_np(
            rng,
            batch=batch,
            seq_len=seq_len,
            nheads=nheads,
            ngroups=ngroups,
            head_dim=head_dim,
            d_state=d_state,
        )
        if variant == "d2":
            data["D"] = (rng.standard_normal((nheads, head_dim)) * 0.2).astype(np.float32)
        if variant == "limit":
            data["dt"] = rng.uniform(-3.0, 60.0, size=data["dt"].shape).astype(np.float32)
        if variant == "plain":
            # No softplus here: a negative step would be clamped to zero and leave y at zero.
            data["dt"] = rng.uniform(0.05, 0.9, size=data["dt"].shape).astype(np.float32)

        def dev(name: str, dtype: object = tdtype) -> torch.Tensor:
            return torch.tensor(data[name], device="mps", dtype=dtype)

        args = [dev("x"), dev("dt"), dev("A", torch.float32), dev("B"), dev("C")]
        kwargs: dict[str, object] = {"return_final_state": True}
        ref_kwargs: dict[str, object] = {"return_final_state": True}
        if variant != "plain":
            kwargs.update(D=dev("D", torch.float32), dt_bias=dev("dt_bias", torch.float32))
            kwargs.update(dt_softplus=True, initial_state=dev("h0"))
            ref_kwargs.update(D=data["D"], dt_bias=data["dt_bias"], dt_softplus=True)
            ref_kwargs.update(initial_state=data["h0"])
        if variant == "full":
            kwargs.update(z=dev("z"))
            ref_kwargs.update(z=data["z"])
        if variant == "limit":
            kwargs.update(dt_limit=(0.01, 30.0))
            ref_kwargs.update(dt_limit=(0.01, 30.0))
        # The reference reads what the kernel reads: the inputs rounded to the IO dtype.
        np_in = [_torch_np(t) for t in args]
        for name in ("z", "initial_state"):
            if name in kwargs:
                ref_kwargs[name] = _torch_np(kwargs[name])
        ref_out, ref_state = _np_mamba2_recurrent_ref(*np_in, **ref_kwargs)  # type: ignore[arg-type]

        with torch.no_grad(), metal_ssm.override_config(profile_dispatch=True):
            metal_ssm.reset_dispatch_telemetry()
            out, state = metal_ssm.ops.mamba2_ssd(*args, **kwargs)
            assert _mamba2_fwd_paths() == {"tensor_ops"}
            y_only = metal_ssm.ops.mamba2_ssd(*args, **{**kwargs, "return_final_state": False})
        assert out.dtype == tdtype and state.dtype == tdtype
        assert tuple(state.shape) == (batch, nheads, head_dim, d_state)
        assert torch.equal(y_only, out)
        tag = f"tc[{nheads},{ngroups},{head_dim},{d_state},{seq_len},{variant}]"
        _assert_ssd_parity(_torch_np(out), ref_out, dtype_name=dtype_name, label=f"{tag}_out")
        _assert_ssd_parity(_torch_np(state), ref_state, dtype_name=dtype_name, label=f"{tag}_state")
        scale = float(np.abs(ref_out).max())
        assert scale > 1e-2
        if dtype_name == "fp32":
            assert float(np.abs(_torch_np(out) - ref_out).max()) < 2e-5 * max(scale, 1.0)

        # The kernels the gradient path uses agree with it.
        monkeypatch.setattr(torch_dispatch, "_MAMBA2_TC_ENABLED", False)
        with torch.no_grad(), metal_ssm.override_config(profile_dispatch=True):
            metal_ssm.reset_dispatch_telemetry()
            out_old, state_old = metal_ssm.ops.mamba2_ssd(*args, **kwargs)
            assert "tensor_ops" not in _mamba2_fwd_paths()
        _assert_ssd_parity(
            _torch_np(out), _torch_np(out_old), dtype_name=dtype_name, label=f"{tag}_vs_old"
        )
        _assert_ssd_parity(
            _torch_np(state),
            _torch_np(state_old),
            dtype_name=dtype_name,
            label=f"{tag}_state_vs_old",
        )

    def test_relaxed_precision_views_and_split_prefill(self) -> None:
        import torch

        if not _torch_tc_forward_available():
            pytest.skip("needs the Metal 4 tensor ops (M5)")
        rng = np.random.default_rng(4200)
        data = _sample_mamba2_inputs_np(
            rng, batch=2, seq_len=300, nheads=6, ngroups=1, head_dim=64, d_state=256
        )
        t = {k: torch.tensor(v, device="mps") for k, v in data.items()}
        kwargs = {"D": t["D"], "dt_bias": t["dt_bias"], "dt_softplus": True}
        with torch.no_grad():
            out, state = metal_ssm.ops.mamba2_ssd(
                t["x"], t["dt"], t["A"], t["B"], t["C"], return_final_state=True, **kwargs
            )
            with metal_ssm.override_config(fp32_matmul_precision="high"):
                out_tf32 = metal_ssm.ops.mamba2_ssd(
                    t["x"], t["dt"], t["A"], t["B"], t["C"], **kwargs
                )
            # Strided views of wider tensors give the same result.
            wide_x = torch.cat([t["x"], t["x"].flip(-1)], dim=-1)
            wide_b = torch.stack([t["B"], t["C"]], dim=-1)
            out_view = metal_ssm.ops.mamba2_ssd(
                wide_x[..., :64], t["dt"], t["A"], wide_b[..., 0], wide_b[..., 1], **kwargs
            )
            # A prefill in two parts through the state.
            cut = 137
            first, mid = metal_ssm.ops.mamba2_ssd(
                t["x"][:, :cut],
                t["dt"][:, :cut],
                t["A"],
                t["B"][:, :cut],
                t["C"][:, :cut],
                return_final_state=True,
                **kwargs,
            )
            second, end = metal_ssm.ops.mamba2_ssd(
                t["x"][:, cut:],
                t["dt"][:, cut:],
                t["A"],
                t["B"][:, cut:],
                t["C"][:, cut:],
                initial_state=mid,
                return_final_state=True,
                **kwargs,
            )
        scale = float(out.abs().max())
        assert 0.0 < float((out_tf32 - out).abs().max()) < 5e-3 * scale
        assert torch.equal(out_view, out)
        assert float((torch.cat([first, second], dim=1) - out).abs().max()) < 2e-5 * scale
        assert float((end - state).abs().max()) < 2e-5 * float(state.abs().max())

    def test_other_calls_keep_their_paths(self) -> None:
        import torch

        from metal_ssm.config import CheckpointPolicy

        if not _torch_tc_forward_available():
            pytest.skip("needs the Metal 4 tensor ops (M5)")
        rng = np.random.default_rng(4300)
        data = _sample_mamba2_inputs_np(
            rng, batch=1, seq_len=96, nheads=4, ngroups=1, head_dim=64, d_state=64
        )
        data["dt"] = np.abs(data["dt"])
        t = {k: torch.tensor(v, device="mps") for k, v in data.items()}
        args = (t["x"], t["dt"], t["A"], t["B"], t["C"])

        def paths(*a: object, **k: object) -> set[str]:
            with metal_ssm.override_config(profile_dispatch=True):
                metal_ssm.reset_dispatch_telemetry()
                metal_ssm.ops.mamba2_ssd(*a, **k)
                return _mamba2_fwd_paths()

        with torch.no_grad():
            assert paths(*args) == {"tensor_ops"}
            assert "tensor_ops" not in paths(
                *args, cu_seqlens=torch.tensor([0, 40, 96], device="mps", dtype=torch.int32)
            )
            assert "tensor_ops" not in paths(
                *args, checkpoint_policy=CheckpointPolicy(quant_mode="int8_sym_g64")
            )
            with metal_ssm.override_config(force_tier="TIER_M2_M4"):
                assert "tensor_ops" not in paths(*args)
            # A head width the tiles do not divide, and a state size off the 16 grid.
            assert "tensor_ops" not in paths(t["x"][..., :40], t["dt"], t["A"], t["B"], t["C"])
            assert "tensor_ops" not in paths(
                t["x"], t["dt"], t["A"], t["B"][..., :40], t["C"][..., :40]
            )
        # Enabled gradients without a tensor that needs one still take it.
        assert paths(*args) == {"tensor_ops"}
        x_grad = t["x"].clone().requires_grad_(True)
        with metal_ssm.override_config(profile_dispatch=True):
            metal_ssm.reset_dispatch_telemetry()
            out = metal_ssm.ops.mamba2_ssd(x_grad, *args[1:])
            assert "tensor_ops" not in _mamba2_fwd_paths()
        out.sum().backward()
        assert x_grad.grad is not None and bool(torch.isfinite(x_grad.grad).all())
        with torch.no_grad():
            ref = metal_ssm.ops.mamba2_ssd(*args)
        scale = float(ref.abs().max())
        assert scale > 0.0
        assert float((out.detach() - ref).abs().max()) < 1e-4 * scale
