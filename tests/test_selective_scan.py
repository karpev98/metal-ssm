from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import metal_ssm
from metal_ssm.exceptions import InvalidInputLayoutError
from metal_ssm.reference import ref_selective_scan


def _np_scan(
    x: np.ndarray,
    dt: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray | None,
    z: np.ndarray | None,
    bias: np.ndarray | None,
    softplus: bool,
    h0: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent float64 Mamba-1 recurrence; B / C are (Bt, T, G, N)."""
    x, dt, A, B, C = (t.astype(np.float64) for t in (x, dt, A, B, C))
    batch, seq_len, d_inner = x.shape
    rep = d_inner // B.shape[2]
    delta = dt + (bias if bias is not None else 0.0)
    if softplus:
        delta = np.where(delta > 20.0, delta, np.log1p(np.exp(np.minimum(delta, 20.0))))
    Bx = np.repeat(B, rep, axis=2)
    Cx = np.repeat(C, rep, axis=2)
    h = h0.astype(np.float64).copy() if h0 is not None else np.zeros((batch, d_inner, A.shape[1]))
    y = np.zeros_like(x)
    for t in range(seq_len):
        dlt = delta[:, t, :, None]
        h = np.exp(dlt * A) * h + dlt * Bx[:, t] * x[:, t, :, None]
        y[:, t] = (h * Cx[:, t]).sum(-1)
    if D is not None:
        y = y + D * x
    if z is not None:
        y = y * z / (1.0 + np.exp(-z))
    return y, h


def _make(
    batch: int, seq_len: int, d_inner: int, d_state: int, groups: int, seed: int = 0
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = np.float32
    return {
        "x": rng.standard_normal((batch, seq_len, d_inner)).astype(f),
        "dt": (rng.standard_normal((batch, seq_len, d_inner)) * 0.5 - 1.0).astype(f),
        "A": (-np.exp(rng.standard_normal((d_inner, d_state)) * 0.5)).astype(f),
        "B": rng.standard_normal((batch, seq_len, groups, d_state)).astype(f),
        "C": rng.standard_normal((batch, seq_len, groups, d_state)).astype(f),
        "D": rng.standard_normal((d_inner,)).astype(f),
        "z": rng.standard_normal((batch, seq_len, d_inner)).astype(f),
        "bias": (rng.standard_normal((d_inner,)) * 0.1).astype(f),
        "h0": (rng.standard_normal((batch, d_inner, d_state)) * 0.5).astype(f),
    }


# (batch, seq_len, d_inner, d_state, groups, use_optional): chunk boundaries (128), padding,
# grouped B / C, d_state < 16 and the bare form without D / z / bias / initial state.
_CASES = [
    (2, 300, 40, 16, 1, True),
    (1, 129, 64, 16, 2, True),
    (2, 77, 24, 8, 1, True),
    (1, 128, 32, 16, 1, False),
    (1, 5, 8, 4, 1, True),
]


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


def _np_grads(
    p: dict[str, np.ndarray], gy: np.ndarray, gh: np.ndarray, optional: bool, eps: float = 1e-6
) -> dict[str, np.ndarray]:
    """Central-difference gradients of sum(y * gy) + sum(h * gh) in float64 (small cases only)."""
    names = ["x", "dt", "A", "B", "C"] + (["D", "z", "bias", "h0"] if optional else [])
    base = {k: v.astype(np.float64) for k, v in p.items()}

    def loss(q: dict[str, np.ndarray]) -> float:
        y, h = _np_scan(
            q["x"],
            q["dt"],
            q["A"],
            q["B"],
            q["C"],
            q["D"] if optional else None,
            q["z"] if optional else None,
            q["bias"] if optional else None,
            True,
            q["h0"] if optional else None,
        )
        return float((y * gy).sum() + (h * gh).sum())

    out = {}
    for n in names:
        g = np.zeros_like(base[n])
        it = np.nditer(base[n], flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = base[n][i]
            base[n][i] = old + eps
            lp = loss(base)
            base[n][i] = old - eps
            lm = loss(base)
            base[n][i] = old
            g[i] = (lp - lm) / (2 * eps)
        out[n] = g
    return out


@pytest.mark.requires_torch_mps
class TestSelectiveScanTorch:
    @pytest.mark.parametrize(("batch", "seq_len", "d_inner", "d_state", "groups", "opt"), _CASES)
    def test_forward_and_grads_match_reference(
        self, batch: int, seq_len: int, d_inner: int, d_state: int, groups: int, opt: bool
    ) -> None:
        import torch

        p = _make(batch, seq_len, d_inner, d_state, groups)
        t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in p.items()}
        dev = {k: torch.tensor(v, device="mps", requires_grad=True) for k, v in p.items()}

        def run(q: dict[str, Any], fn: Any = metal_ssm.ops.selective_scan) -> tuple[Any, Any]:
            b = q["B"][:, :, 0] if groups == 1 else q["B"]  # exercise the 3D form
            c = q["C"][:, :, 0] if groups == 1 else q["C"]
            return fn(
                q["x"],
                q["dt"],
                q["A"],
                b,
                c,
                q["D"] if opt else None,
                q["z"] if opt else None,
                dt_bias=q["bias"] if opt else None,
                dt_softplus=True,
                initial_state=q["h0"] if opt else None,
                return_final_state=True,
            )

        y, h = run(dev)
        y_ref, h_ref = run(t, ref_selective_scan)  # float64 reference on CPU
        y_np, h_np = _np_scan(
            p["x"],
            p["dt"],
            p["A"],
            p["B"],
            p["C"],
            p["D"] if opt else None,
            p["z"] if opt else None,
            p["bias"] if opt else None,
            True,
            p["h0"] if opt else None,
        )
        assert _rel(y_ref.detach().numpy(), y_np) < 2e-6
        assert _rel(y.detach().cpu().numpy(), y_np) < 2e-5
        assert _rel(h.detach().cpu().numpy(), h_np) < 2e-5
        assert h.dtype == torch.float32

        rng = np.random.default_rng(1)
        gy = rng.standard_normal(y_np.shape)
        gh = rng.standard_normal(h_np.shape)
        (
            (y * torch.tensor(gy, device="mps", dtype=torch.float32)).sum()
            + (h * torch.tensor(gh, device="mps", dtype=torch.float32)).sum()
        ).backward()
        ((y_ref * torch.tensor(gy)).sum() + (h_ref * torch.tensor(gh)).sum()).backward()
        names = ["x", "dt", "A", "B", "C"] + (["D", "z", "bias", "h0"] if opt else [])
        for n in names:
            g, g_ref = dev[n].grad, t[n].grad
            assert g is not None and g_ref is not None, n
            assert _rel(g.cpu().numpy(), g_ref.numpy()) < 5e-5, n

    def test_reference_grads_match_finite_differences(self) -> None:
        import torch

        p = _make(1, 6, 4, 3, 1, seed=3)
        t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in p.items()}
        y, h = ref_selective_scan(
            t["x"],
            t["dt"],
            t["A"],
            t["B"],
            t["C"],
            t["D"],
            t["z"],
            dt_bias=t["bias"],
            dt_softplus=True,
            initial_state=t["h0"],
            return_final_state=True,
        )
        rng = np.random.default_rng(2)
        gy = rng.standard_normal(tuple(y.shape))
        gh = rng.standard_normal(tuple(h.shape))
        ((y * torch.tensor(gy)).sum() + (h * torch.tensor(gh)).sum()).backward()
        fd = _np_grads(p, gy, gh, optional=True)
        for n, g in fd.items():
            grad = t[n].grad
            assert grad is not None
            assert _rel(grad.numpy(), g) < 1e-4, n

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
    def test_half_precision_io(self, dtype_name: str) -> None:
        import torch

        dtype = getattr(torch, dtype_name)
        p = _make(2, 200, 48, 16, 1)
        io = {k: torch.tensor(p[k], device="mps").to(dtype) for k in ("x", "dt", "B", "C", "z")}
        y = metal_ssm.ops.selective_scan(
            io["x"],
            io["dt"],
            torch.tensor(p["A"], device="mps"),
            io["B"],
            io["C"],
            torch.tensor(p["D"], device="mps"),
            io["z"],
            dt_bias=torch.tensor(p["bias"], device="mps"),
            dt_softplus=True,
        )
        assert y.dtype == dtype
        rounded = {k: v.float().cpu().numpy() for k, v in io.items()}
        y_np, _ = _np_scan(
            rounded["x"],
            rounded["dt"],
            p["A"],
            rounded["B"],
            rounded["C"],
            p["D"],
            rounded["z"],
            p["bias"],
            True,
            None,
        )
        assert _rel(y.float().cpu().numpy(), y_np) < 2e-2

    def test_chunked_calls_carry_state(self) -> None:
        import torch

        p = _make(2, 260, 32, 16, 1)
        q = {k: torch.tensor(v, device="mps") for k, v in p.items()}

        def run(sl: slice, h0: Any) -> tuple[Any, Any]:
            return metal_ssm.ops.selective_scan(
                q["x"][:, sl],
                q["dt"][:, sl],
                q["A"],
                q["B"][:, sl],
                q["C"][:, sl],
                q["D"],
                q["z"][:, sl],
                dt_bias=q["bias"],
                dt_softplus=True,
                initial_state=h0,
                return_final_state=True,
            )

        y_full, h_full = run(slice(None), q["h0"])
        y1, h1 = run(slice(0, 131), q["h0"])
        y2, h2 = run(slice(131, None), h1)
        torch.testing.assert_close(torch.cat([y1, y2], 1), y_full, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(h2, h_full, atol=2e-5, rtol=2e-5)

    def test_step_matches_scan(self) -> None:
        import torch

        p = _make(3, 1, 40, 16, 2)
        q = {k: torch.tensor(v, device="mps") for k, v in p.items()}
        y, h = metal_ssm.ops.selective_scan_step(
            q["x"][:, 0],
            q["dt"][:, 0],
            q["A"],
            q["B"][:, 0],
            q["C"][:, 0],
            q["h0"],
            q["D"],
            q["z"][:, 0],
            dt_bias=q["bias"],
            dt_softplus=True,
        )
        y_np, h_np = _np_scan(
            p["x"], p["dt"], p["A"], p["B"], p["C"], p["D"], p["z"], p["bias"], True, p["h0"]
        )
        assert _rel(y.cpu().numpy(), y_np[:, 0]) < 2e-5
        assert _rel(h.cpu().numpy(), h_np) < 2e-5
        assert h.dtype == torch.float32

    def test_disabled_op_and_large_state_use_reference(self) -> None:
        import torch

        p = _make(1, 40, 16, 16, 1)
        q = {k: torch.tensor(v, device="mps") for k, v in p.items()}
        y_np, _ = _np_scan(p["x"], p["dt"], p["A"], p["B"], p["C"], None, None, None, True, None)
        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(disabled_ops=("selective_scan",), profile_dispatch=True):
            y = metal_ssm.ops.selective_scan(
                q["x"], q["dt"], q["A"], q["B"], q["C"], dt_softplus=True
            )
            metal_ssm.ops.selective_scan_step(
                q["x"][:, 0], q["dt"][:, 0], q["A"], q["B"][:, 0], q["C"][:, 0], q["h0"]
            )
        paths = {k[5] for k in metal_ssm.get_dispatch_telemetry() if k[0] == "selective_scan"}
        assert _rel(y.cpu().numpy(), y_np) < 2e-5
        assert paths == {"reference"}

        big = _make(1, 20, 8, 32, 1)
        b = {k: torch.tensor(v, device="mps") for k, v in big.items()}
        y_big = metal_ssm.ops.selective_scan(
            b["x"], b["dt"], b["A"], b["B"], b["C"], dt_softplus=True
        )
        y_big_np, _ = _np_scan(
            big["x"], big["dt"], big["A"], big["B"], big["C"], None, None, None, True, None
        )
        assert _rel(y_big.cpu().numpy(), y_big_np) < 2e-5

    def test_validation(self) -> None:
        import torch

        x = torch.zeros((1, 4, 8), device="mps")
        A = torch.zeros((8, 4), device="mps")
        bc = torch.zeros((1, 4, 4), device="mps")
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.selective_scan(x, x[:, :3], A, bc, bc)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.selective_scan(x, x, A[:4], bc, bc)
        with pytest.raises(InvalidInputLayoutError):  # 3 groups do not divide 8 channels
            g3 = torch.zeros((1, 4, 3, 4), device="mps")
            metal_ssm.ops.selective_scan(x, x, A, g3, g3)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.selective_scan(x, x, A, bc, bc, D=torch.zeros((7,), device="mps"))
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.selective_scan(x, x.half(), A, bc, bc)


@pytest.mark.requires_mlx
class TestSelectiveScanMLX:
    @pytest.mark.parametrize(("batch", "seq_len", "d_inner", "d_state", "groups", "opt"), _CASES)
    def test_forward_and_grads_match_reference(
        self, batch: int, seq_len: int, d_inner: int, d_state: int, groups: int, opt: bool
    ) -> None:
        import mlx.core as mx
        import torch

        p = _make(batch, seq_len, d_inner, d_state, groups)
        names = ["x", "dt", "A", "B", "C"] + (["D", "z", "bias", "h0"] if opt else [])
        rng = np.random.default_rng(1)
        y_np, h_np = _np_scan(
            p["x"],
            p["dt"],
            p["A"],
            p["B"],
            p["C"],
            p["D"] if opt else None,
            p["z"] if opt else None,
            p["bias"] if opt else None,
            True,
            p["h0"] if opt else None,
        )
        gy = rng.standard_normal(y_np.shape).astype(np.float32)
        gh = rng.standard_normal(h_np.shape).astype(np.float32)

        def loss(*args: Any) -> Any:
            q = dict(zip(names, args, strict=True))
            y, h = metal_ssm.ops.selective_scan(
                q["x"],
                q["dt"],
                q["A"],
                q["B"],
                q["C"],
                q.get("D"),
                q.get("z"),
                dt_bias=q.get("bias"),
                dt_softplus=True,
                initial_state=q.get("h0"),
                return_final_state=True,
            )
            return (y * mx.array(gy)).sum() + (h * mx.array(gh)).sum(), y, h

        args = [mx.array(p[n]) for n in names]
        _, y, h = loss(*args)
        grads = mx.grad(lambda *a: loss(*a)[0], argnums=list(range(len(names))))(*args)
        assert _rel(np.array(y), y_np) < 2e-5
        assert _rel(np.array(h), h_np) < 2e-5

        tq = {n: torch.tensor(p[n], dtype=torch.float64, requires_grad=True) for n in names}
        y_r, h_r = ref_selective_scan(
            tq["x"],
            tq["dt"],
            tq["A"],
            tq["B"],
            tq["C"],
            tq.get("D"),
            tq.get("z"),
            dt_bias=tq.get("bias"),
            dt_softplus=True,
            initial_state=tq.get("h0"),
            return_final_state=True,
        )
        (
            (y_r * torch.tensor(gy, dtype=torch.float64)).sum()
            + (h_r * torch.tensor(gh, dtype=torch.float64)).sum()
        ).backward()
        for n, g in zip(names, grads, strict=True):
            g_ref = tq[n].grad
            assert g_ref is not None
            assert _rel(np.array(g), g_ref.numpy()) < 5e-5, n

    def test_step_and_half_precision(self) -> None:
        import mlx.core as mx

        p = _make(3, 1, 40, 16, 2)
        q = {k: mx.array(v) for k, v in p.items()}
        y, h = metal_ssm.ops.selective_scan_step(
            q["x"][:, 0],
            q["dt"][:, 0],
            q["A"],
            q["B"][:, 0],
            q["C"][:, 0],
            q["h0"],
            q["D"],
            q["z"][:, 0],
            dt_bias=q["bias"],
            dt_softplus=True,
        )
        y_np, h_np = _np_scan(
            p["x"], p["dt"], p["A"], p["B"], p["C"], p["D"], p["z"], p["bias"], True, p["h0"]
        )
        assert _rel(np.array(y), y_np[:, 0]) < 2e-5
        assert _rel(np.array(h), h_np) < 2e-5

        p = _make(2, 150, 32, 16, 1)
        io = {k: mx.array(p[k]).astype(mx.bfloat16) for k in ("x", "dt", "B", "C", "z")}
        y = metal_ssm.ops.selective_scan(
            io["x"],
            io["dt"],
            mx.array(p["A"]),
            io["B"],
            io["C"],
            mx.array(p["D"]),
            io["z"],
            dt_bias=mx.array(p["bias"]),
            dt_softplus=True,
        )
        assert y.dtype == mx.bfloat16
        r = {k: np.array(v.astype(mx.float32)) for k, v in io.items()}
        y_np, _ = _np_scan(
            r["x"], r["dt"], p["A"], r["B"], r["C"], p["D"], r["z"], p["bias"], True, None
        )
        assert _rel(np.array(y.astype(mx.float32)), y_np) < 2e-2


@pytest.mark.requires_torch_mps
class TestMambaSsmMamba1Shims:
    def test_selective_scan_fn_channel_first(self) -> None:
        import torch

        from metal_ssm.shims.mamba_ssm import selective_scan_fn

        p = _make(2, 70, 16, 8, 1)
        q = {k: torch.tensor(v, device="mps") for k, v in p.items()}
        out, last = selective_scan_fn(
            q["x"].transpose(1, 2),
            q["dt"].transpose(1, 2),
            q["A"],
            q["B"][:, :, 0].transpose(1, 2),
            q["C"][:, :, 0].transpose(1, 2),
            q["D"],
            q["z"].transpose(1, 2),
            q["bias"],
            delta_softplus=True,
            return_last_state=True,
        )
        y_np, h_np = _np_scan(
            p["x"], p["dt"], p["A"], p["B"], p["C"], p["D"], p["z"], p["bias"], True, None
        )
        assert tuple(out.shape) == (2, 16, 70)
        assert _rel(out.transpose(1, 2).cpu().numpy(), y_np) < 2e-5
        assert _rel(last.cpu().numpy(), h_np) < 2e-5

    def test_selective_state_update_mamba1_in_place(self) -> None:
        import torch

        from metal_ssm.shims.mamba_ssm import selective_state_update

        p = _make(3, 1, 24, 16, 1)
        q = {k: torch.tensor(v, device="mps") for k, v in p.items()}
        state = q["h0"].clone()
        out = selective_state_update(
            state,
            q["x"][:, 0],
            q["dt"][:, 0],
            q["A"],
            q["B"][:, 0, 0],
            q["C"][:, 0, 0],
            q["D"],
            q["z"][:, 0],
            q["bias"],
            dt_softplus=True,
        )
        y_np, h_np = _np_scan(
            p["x"], p["dt"], p["A"], p["B"], p["C"], p["D"], p["z"], p["bias"], True, p["h0"]
        )
        assert _rel(out.cpu().numpy(), y_np[:, 0]) < 2e-5
        assert _rel(state.cpu().numpy(), h_np) < 2e-5

    @pytest.mark.parametrize("rms", [False, True])
    def test_mamba_inner_fn_matches_unfused(self, rms: bool) -> None:
        import torch
        import torch.nn.functional as F

        from metal_ssm.shims.mamba_ssm import mamba_inner_fn

        torch.manual_seed(0)
        d_model, d_inner, d_state, rank, width, seq_len = 12, 24, 8, 4, 4, 50
        w = {
            "xz": torch.randn(2, 2 * d_inner, seq_len),
            "conv_w": torch.randn(d_inner, 1, width) * 0.3,
            "conv_b": torch.randn(d_inner) * 0.1,
            "x_proj": torch.randn(rank + 2 * d_state, d_inner) * 0.2,
            "dt_proj": torch.randn(d_inner, rank) * 0.3,
            "out_proj": torch.randn(d_model, d_inner) * 0.2,
            "out_b": torch.randn(d_model) * 0.1,
            "A": -torch.exp(torch.randn(d_inner, d_state) * 0.5),
            "D": torch.randn(d_inner),
            "dt_b": torch.randn(d_inner) * 0.1,
            "b_rms": torch.rand(d_state) + 0.5,
            "dt_rms": torch.rand(d_inner) + 0.5,
        }

        def unfused(v: dict[str, Any]) -> Any:
            x, z = v["xz"].chunk(2, dim=1)
            xc = F.silu(F.conv1d(x, v["conv_w"], v["conv_b"], padding=width - 1, groups=d_inner))
            xs = xc[..., :seq_len].transpose(1, 2)
            dbl = F.linear(xs, v["x_proj"])
            delta = F.linear(dbl[..., :rank], v["dt_proj"])
            b, c = dbl[..., rank : rank + d_state], dbl[..., -d_state:]

            def norm(t: Any, wt: Any) -> Any:
                return t * (t.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * wt

            if rms:
                b, c, delta = norm(b, v["b_rms"]), norm(c, v["b_rms"]), norm(delta, v["dt_rms"])
            scan = metal_ssm.ops.selective_scan if xs.device.type == "mps" else ref_selective_scan
            y = scan(
                xs,
                delta,
                v["A"],
                b,
                c,
                v["D"],
                z.transpose(1, 2),
                dt_bias=v["dt_b"],
                dt_softplus=True,
            )
            return F.linear(y, v["out_proj"], v["out_b"])

        ref_in = {k: t.double().requires_grad_() for k, t in w.items()}
        dev_in = {k: t.to("mps").requires_grad_() for k, t in w.items()}
        ref = unfused(ref_in)
        rms_kw = (
            {
                "b_rms_weight": dev_in["b_rms"],
                "c_rms_weight": dev_in["b_rms"],
                "dt_rms_weight": dev_in["dt_rms"],
            }
            if rms
            else {}
        )
        out = mamba_inner_fn(
            dev_in["xz"],
            dev_in["conv_w"],
            dev_in["conv_b"],
            dev_in["x_proj"],
            dev_in["dt_proj"],
            dev_in["out_proj"],
            dev_in["out_b"],
            dev_in["A"],
            None,
            None,
            dev_in["D"],
            delta_bias=dev_in["dt_b"],
            delta_softplus=True,
            **rms_kw,
        )
        assert tuple(out.shape) == (2, seq_len, d_model)
        assert _rel(out.detach().cpu().numpy(), ref.detach().numpy()) < 5e-5
        gy = torch.randn(out.shape)
        (out * gy.to("mps")).sum().backward()
        (ref * gy.double()).sum().backward()
        for k in ("xz", "conv_w", "x_proj", "dt_proj", "A", "D", "dt_b"):
            g, g_ref = dev_in[k].grad, ref_in[k].grad
            assert g is not None and g_ref is not None, k
            assert _rel(g.cpu().numpy(), g_ref.numpy()) < 2e-4, k
