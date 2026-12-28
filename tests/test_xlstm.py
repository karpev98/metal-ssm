from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import metal_ssm
from metal_ssm.exceptions import InvalidInputLayoutError
from metal_ssm.reference import ref_mlstm, ref_slstm

# -----------------------------------------------------------------------------
# Independent float64 recurrences (torch on CPU, so they also give the gradients).
# Both run on the true, unstabilized memory: the stabilized state the ops carry is
# the true one times e^{-m}.
# -----------------------------------------------------------------------------


def _f64_mlstm(
    q: Any, k: Any, v: Any, ig: Any, fg: Any, state: tuple[Any, Any, Any] | None, eps: float = 1e-6
) -> tuple[Any, tuple[Any, Any, Any]]:
    import torch

    batch, seq_len, heads, k_dim = q.shape
    v_dim = v.shape[-1]
    if state is None:
        c = torch.zeros((batch, heads, k_dim, v_dim), dtype=torch.float64)
        n = torch.zeros((batch, heads, k_dim), dtype=torch.float64)
        m = torch.zeros((batch, heads), dtype=torch.float64)
    else:
        m = state[2]
        c = state[0] * torch.exp(m)[..., None, None]
        n = state[1] * torch.exp(m)[..., None]
    hs = []
    for t in range(seq_len):
        f_t, i_t = torch.sigmoid(fg[:, t]), torch.exp(ig[:, t])
        m = torch.maximum(torch.log(f_t) + m, ig[:, t])
        c = f_t[..., None, None] * c + i_t[..., None, None] * (
            k[:, t, :, :, None] * v[:, t, :, None, :]
        )
        n = f_t[..., None] * n + i_t[..., None] * k[:, t]
        qs = q[:, t] * k_dim**-0.5
        num = torch.einsum("bhk,bhkv->bhv", qs, c)
        qn = (qs * n).sum(-1).abs()
        den = torch.maximum(qn, torch.ones_like(qn)) + eps * torch.exp(m)
        hs.append(num / den[..., None])
    h = torch.stack(hs, 1)
    return h, (c * torch.exp(-m)[..., None, None], n * torch.exp(-m)[..., None], m)


def _f64_slstm(x: Any, r: Any, bias: Any | None, state: Any | None) -> tuple[Any, Any]:
    import torch

    batch, seq_len, _gates, heads, dim = x.shape
    if state is None:
        y = torch.zeros((batch, heads, dim), dtype=torch.float64)
        c, n, m = torch.zeros_like(y), torch.zeros_like(y), torch.zeros_like(y)
    else:
        y, m = state[:, 0], state[:, 3]
        c, n = state[:, 1] * torch.exp(m), state[:, 2] * torch.exp(m)
    ys = []
    for t in range(seq_len):
        raw = x[:, t] + torch.einsum("ghjl,bhl->bghj", r, y)
        if bias is not None:
            raw = raw + bias
        f_t, i_t = torch.sigmoid(raw[:, 1]), torch.exp(raw[:, 0])
        m = torch.where(n == 0, raw[:, 0], torch.maximum(raw[:, 0], m + torch.log(f_t)))
        c = f_t * c + i_t * torch.tanh(raw[:, 2])
        n = f_t * n + i_t
        y = torch.sigmoid(raw[:, 3]) * c / n
        ys.append(y)
    return torch.stack(ys, 1), torch.stack([y, c * torch.exp(-m), n * torch.exp(-m), m], 1)


def _make_mlstm(
    batch: int, seq_len: int, heads: int, k_dim: int, v_dim: int, seed: int = 0
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = np.float32
    return {
        "q": rng.standard_normal((batch, seq_len, heads, k_dim)).astype(f),
        "k": rng.standard_normal((batch, seq_len, heads, k_dim)).astype(f),
        "v": rng.standard_normal((batch, seq_len, heads, v_dim)).astype(f),
        "ig": (rng.standard_normal((batch, seq_len, heads)) * 2).astype(f),
        "fg": (rng.standard_normal((batch, seq_len, heads)) * 2 + 2).astype(f),
        "c0": (rng.standard_normal((batch, heads, k_dim, v_dim)) * 0.5).astype(f),
        "n0": (rng.standard_normal((batch, heads, k_dim)) * 0.5).astype(f),
        "m0": rng.standard_normal((batch, heads)).astype(f),
    }


def _make_slstm(
    batch: int, seq_len: int, heads: int, dim: int, seed: int = 0
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = np.float32
    state = np.stack(
        [
            rng.standard_normal((batch, heads, dim)) * 0.5,
            rng.standard_normal((batch, heads, dim)) * 0.5,
            rng.random((batch, heads, dim)) + 0.5,
            rng.standard_normal((batch, heads, dim)),
        ],
        1,
    )
    return {
        "x": rng.standard_normal((batch, seq_len, 4, heads, dim)).astype(f),
        "r": (rng.standard_normal((4, heads, dim, dim)) / np.sqrt(dim)).astype(f),
        "bias": (rng.standard_normal((4, heads, dim)) * 0.3).astype(f),
        "s0": state.astype(f),
    }


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


def _t64(a: np.ndarray, *, grad: bool = False) -> Any:
    import torch

    return torch.tensor(a, dtype=torch.float64, requires_grad=grad)


def _grad_np(t: Any) -> np.ndarray:
    return t.grad.numpy() if t.grad is not None else np.zeros(tuple(t.shape))


def _grad_close(g: np.ndarray, g_ref: np.ndarray, tol: float) -> bool:
    return bool(np.abs(g - g_ref).max() <= tol * max(np.abs(g_ref).max(), 1.0))


_M_NAMES = ["q", "k", "v", "ig", "fg"]
_M_STATE = ["c0", "n0", "m0"]

# (batch, seq_len, heads, K, V, with initial state): K of one sub-head (32, 64, 128),
# several sub-heads (96, 256), zero-padded (16, 40), V != K, a single token, and
# sequences of several 128-token chunks (a whole number of them and not), and the three
# tile widths of the tensor-op kernels (K <= 96, <= 352, larger).
_M_CASES = [
    (2, 50, 3, 32, 48, False),
    (1, 37, 2, 96, 40, True),
    (2, 20, 2, 16, 16, True),
    (1, 24, 2, 256, 64, False),
    (2, 33, 1, 40, 24, True),
    (1, 30, 2, 128, 128, True),
    (3, 1, 2, 64, 32, True),
    (2, 1, 3, 24, 40, False),
    (1, 300, 2, 96, 40, True),
    (2, 256, 1, 64, 64, False),
    (1, 140, 2, 32, 32, True),
    (2, 200, 2, 64, 96, True),
    (1, 130, 2, 384, 64, False),
]

# The matrix-memory routes a test can force: the RWKV-7 kernels, chunked matmuls, and the
# Metal 4 tensor-op kernels (skipped on tiers without them).
_M_ROUTES = ("kernels", "matmul", "tensor_ops")


def _mlstm_dispatch(framework: str) -> Any:
    import importlib

    return importlib.import_module(f"metal_ssm.{framework}_backend.dispatch")


def _force_mlstm_route(monkeypatch: Any, framework: str, route: str) -> None:
    module = _mlstm_dispatch(framework)
    if route == "tensor_ops":
        if not module._mlstm_tc_available():
            pytest.skip("no Metal 4 tensor ops on this tier")
        monkeypatch.setattr(module, "_MLSTM_TC_MIN_STATE", 0)
        return
    limit = 10**9 if route == "kernels" else 0
    monkeypatch.setattr(module, "_MLSTM_TC_ENABLED", False)
    monkeypatch.setattr(module, "_MLSTM_KERNEL_MAX_STATE", limit)
    if framework == "torch":
        monkeypatch.setattr(module, "_MLSTM_KERNEL_MAX_STATE_GRAD", limit)


def _mlstm_paths() -> set[tuple[str, str]]:
    """``(op, execution path)`` of everything an mLSTM call dispatched."""
    return {(key[0], key[5]) for key in metal_ssm.get_dispatch_telemetry()}


def _extreme_mlstm() -> dict[str, np.ndarray]:
    """Gates far beyond the fp32 exp range, within a chunk and across chunk boundaries."""
    p = _make_mlstm(2, 300, 2, 64, 32)
    p["ig"][0, 5] += 200.0
    p["ig"][1, 30:] -= 150.0
    p["ig"][1, 250] += 90.0
    p["fg"][0, 20:25] -= 120.0
    p["fg"][0, 126:131] -= 60.0
    p["fg"][1, :10] += 100.0
    return p


# (batch, seq_len, heads, D, with initial state, with bias): chunk boundaries (32), one
# hidden unit, D that is not a power of two, a single token.
_S_CASES = [
    (2, 70, 3, 16, False, True),
    (1, 32, 2, 64, True, True),
    (2, 45, 1, 100, True, False),
    (3, 9, 4, 1, False, False),
    (2, 1, 2, 24, True, True),
]


def _f64_mlstm_run(
    p: dict[str, np.ndarray], with_state: bool, gy: np.ndarray, gfin: list[np.ndarray] | None
) -> tuple[np.ndarray, list[np.ndarray], dict[str, np.ndarray]]:
    names = _M_NAMES + (_M_STATE if with_state else [])
    ref = {n: _t64(p[n], grad=True) for n in names}
    h, fin = _f64_mlstm(
        *(ref[n] for n in _M_NAMES), tuple(ref[n] for n in _M_STATE) if with_state else None
    )
    loss = (h * _t64(gy)).sum()
    if gfin is not None:
        loss = loss + sum((f * _t64(g)).sum() for f, g in zip(fin, gfin, strict=True))
    loss.backward()
    return (
        h.detach().numpy(),
        [f.detach().numpy() for f in fin],
        {n: _grad_np(ref[n]) for n in names},
    )


def _f64_slstm_run(
    p: dict[str, np.ndarray], with_state: bool, with_bias: bool, gy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    names = ["x", "r"] + (["bias"] if with_bias else [])
    ref = {n: _t64(p[n], grad=True) for n in names}
    y, fin = _f64_slstm(ref["x"], ref["r"], ref.get("bias"), _t64(p["s0"]) if with_state else None)
    (y * _t64(gy)).sum().backward()
    return y.detach().numpy(), fin.detach().numpy(), {n: _grad_np(ref[n]) for n in names}


# =============================================================================
# mLSTM
# =============================================================================


@pytest.mark.requires_torch_mps
class TestMLSTMTorch:
    @pytest.mark.parametrize("route", ["default", "kernels", "matmul"])
    @pytest.mark.parametrize(
        ("batch", "seq_len", "heads", "k_dim", "v_dim", "with_state"), _M_CASES
    )
    def test_forward_and_grads_match_float64(
        self,
        monkeypatch: pytest.MonkeyPatch,
        batch: int,
        seq_len: int,
        heads: int,
        k_dim: int,
        v_dim: int,
        with_state: bool,
        route: str,
    ) -> None:
        import torch

        if route != "default":
            _force_mlstm_route(monkeypatch, "torch", route)
        p = _make_mlstm(batch, seq_len, heads, k_dim, v_dim)
        names = _M_NAMES + (_M_STATE if with_state else [])
        dev = {n: torch.tensor(p[n], device="mps", requires_grad=True) for n in names}
        h, fin = metal_ssm.ops.mlstm(
            *(dev[n] for n in _M_NAMES),
            initial_state=tuple(dev[n] for n in _M_STATE) if with_state else None,
            return_final_state=True,
        )
        rng = np.random.default_rng(1)
        gy = rng.standard_normal(tuple(h.shape))
        gfin = [rng.standard_normal(tuple(f.shape)) for f in fin]
        h_ref, fin_ref, g_ref = _f64_mlstm_run(p, with_state, gy, gfin)
        assert _rel(h.detach().cpu().numpy(), h_ref) < 1e-4
        for f, f_ref in zip(fin, fin_ref, strict=True):
            assert f.dtype == torch.float32
            assert _rel(f.detach().cpu().numpy(), f_ref) < 1e-4

        loss = (h * torch.tensor(gy, device="mps", dtype=torch.float32)).sum()
        for f, g in zip(fin, gfin, strict=True):
            loss = loss + (f * torch.tensor(g, device="mps", dtype=torch.float32)).sum()
        loss.backward()
        for n in names:
            g = dev[n].grad
            assert g is not None, n
            assert _grad_close(g.cpu().numpy(), g_ref[n], 2e-4), n

    def test_reference_matches_float64(self) -> None:
        import torch

        p = _make_mlstm(2, 40, 2, 24, 20)
        dev = {n: torch.tensor(p[n], device="mps", requires_grad=True) for n in _M_NAMES}
        h = ref_mlstm(*(dev[n] for n in _M_NAMES))
        gy = np.random.default_rng(1).standard_normal(tuple(h.shape))
        h_ref, _fin, g_ref = _f64_mlstm_run(p, False, gy, None)
        assert _rel(h.detach().cpu().numpy(), h_ref) < 1e-4
        (h * torch.tensor(gy, device="mps", dtype=torch.float32)).sum().backward()
        for n in _M_NAMES:
            assert _grad_close(dev[n].grad.cpu().numpy(), g_ref[n], 2e-4), n

    def test_routes_by_head_size(self) -> None:
        """Small heads run on the RWKV-7 kernels, large ones on chunked matmuls (sooner
        when a gradient is needed), a single token on neither."""
        import torch

        def paths(k_dim: int, v_dim: int, seq_len: int, grad: bool) -> set[tuple[str, str]]:
            p = _make_mlstm(1, seq_len, 2, k_dim, v_dim)
            d = {n: torch.tensor(p[n], device="mps", requires_grad=grad) for n in _M_NAMES}
            metal_ssm.reset_dispatch_telemetry()
            with metal_ssm.override_config(profile_dispatch=True):
                metal_ssm.ops.mlstm(*(d[n] for n in _M_NAMES))
            return _mlstm_paths()

        matmul = {("mlstm", "metal"), ("mlstm", "hybrid_matmul")}
        if _mlstm_dispatch("torch")._mlstm_tc_available():
            # Without a gradient, large heads run on the tensor-op kernels alone.
            assert paths(64, 64, 40, False) == {("mlstm", "tensor_ops")}
            assert paths(128, 128, 40, False) == {("mlstm", "tensor_ops")}
        else:
            assert {op for op, _ in paths(64, 64, 40, False)} == {"mlstm", "rwkv7"}
            assert paths(128, 128, 40, False) == matmul
        assert {op for op, _ in paths(32, 32, 40, False)} == {"mlstm", "rwkv7"}
        assert paths(64, 64, 40, True) == matmul
        assert {op for op, _ in paths(32, 32, 40, True)} == {"mlstm", "rwkv7"}
        assert paths(128, 128, 1, False) == {("mlstm", "framework")}

    @pytest.mark.parametrize("route", ["kernels", "matmul"])
    def test_extreme_gates_stay_finite(self, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
        """Gates far beyond the fp32 exp range: only the stabilized form survives them."""
        import torch

        _force_mlstm_route(monkeypatch, "torch", route)
        p = _extreme_mlstm()
        dev = {n: torch.tensor(p[n], device="mps", requires_grad=True) for n in _M_NAMES}
        h = metal_ssm.ops.mlstm(*(dev[n] for n in _M_NAMES))
        cpu = {n: torch.tensor(p[n], requires_grad=True) for n in _M_NAMES}
        h_ref = ref_mlstm(*(cpu[n] for n in _M_NAMES))
        assert bool(torch.isfinite(h).all())
        assert _rel(h.detach().cpu().numpy(), h_ref.detach().numpy()) < 2e-4
        h.sum().backward()
        h_ref.sum().backward()
        for n in _M_NAMES:
            g, g_ref = dev[n].grad, cpu[n].grad
            assert g is not None and g_ref is not None
            assert bool(torch.isfinite(g).all()), n
            assert _grad_close(g.cpu().numpy(), g_ref.numpy(), 5e-4), n

    @pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
    @pytest.mark.parametrize(
        ("batch", "seq_len", "heads", "k_dim", "v_dim", "with_state"), _M_CASES
    )
    def test_tensor_op_forward_matches_float64(
        self,
        monkeypatch: pytest.MonkeyPatch,
        batch: int,
        seq_len: int,
        heads: int,
        k_dim: int,
        v_dim: int,
        with_state: bool,
        dtype_name: str,
    ) -> None:
        """The forward without a gradient, on the tensor-op kernels where the head fits."""
        import torch

        _force_mlstm_route(monkeypatch, "torch", "tensor_ops")
        dtype = getattr(torch, dtype_name)
        p = _make_mlstm(batch, seq_len, heads, k_dim, v_dim)
        d = {n: torch.tensor(p[n], device="mps").to(dtype) for n in _M_NAMES}
        state = tuple(torch.tensor(p[n], device="mps") for n in _M_STATE) if with_state else None
        with torch.no_grad():
            h, fin = metal_ssm.ops.mlstm(
                *(d[n] for n in _M_NAMES), initial_state=state, return_final_state=True
            )
        assert h.dtype == dtype
        h_ref, fin_ref = _f64_mlstm(
            *(_t64(d[n].float().cpu().numpy()) for n in _M_NAMES),
            tuple(_t64(p[n]) for n in _M_STATE) if with_state else None,
        )
        tol = 1e-4 if dtype == torch.float32 else 1e-2
        assert _rel(h.float().cpu().numpy(), h_ref.numpy()) < tol
        for f, f_ref in zip(fin, fin_ref, strict=True):
            assert f.dtype == torch.float32
            assert _rel(f.cpu().numpy(), f_ref.numpy()) < tol

    def test_tensor_op_forward_extreme_gates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import torch

        _force_mlstm_route(monkeypatch, "torch", "tensor_ops")
        p = _extreme_mlstm()
        d = {n: torch.tensor(p[n], device="mps") for n in _M_NAMES}
        with torch.no_grad():
            h, fin = metal_ssm.ops.mlstm(*(d[n] for n in _M_NAMES), return_final_state=True)
            h_ref, fin_ref = ref_mlstm(
                *(torch.tensor(p[n]) for n in _M_NAMES), return_final_state=True
            )
        assert bool(torch.isfinite(h).all())
        assert _rel(h.cpu().numpy(), h_ref.numpy()) < 2e-4
        for f, f_ref in zip(fin, fin_ref, strict=True):
            assert _rel(f.cpu().numpy(), f_ref.numpy()) < 2e-4

    def test_chunked_calls_carry_state(self) -> None:
        import torch

        p = _make_mlstm(2, 70, 2, 96, 48)
        d = {n: torch.tensor(p[n], device="mps") for n in _M_NAMES}
        h_full, s_full = metal_ssm.ops.mlstm(*(d[n] for n in _M_NAMES), return_final_state=True)
        h1, s1 = metal_ssm.ops.mlstm(*(d[n][:, :33] for n in _M_NAMES), return_final_state=True)
        h2, s2 = metal_ssm.ops.mlstm(
            *(d[n][:, 33:] for n in _M_NAMES), initial_state=s1, return_final_state=True
        )
        torch.testing.assert_close(torch.cat([h1, h2], 1), h_full, atol=2e-4, rtol=2e-4)
        for a, b in zip(s2, s_full, strict=True):
            torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
        # token by token, as in generation
        state, steps = None, []
        for t in range(12):
            h_t, state = metal_ssm.ops.mlstm(
                *(d[n][:, t : t + 1] for n in _M_NAMES),
                initial_state=state,
                return_final_state=True,
            )
            steps.append(h_t)
        torch.testing.assert_close(torch.cat(steps, 1), h_full[:, :12], atol=2e-4, rtol=2e-4)

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
    def test_half_precision_io(self, dtype_name: str) -> None:
        import torch

        dtype = getattr(torch, dtype_name)
        p = _make_mlstm(2, 40, 2, 64, 48)
        d = {n: torch.tensor(p[n], device="mps").to(dtype) for n in _M_NAMES}
        h = metal_ssm.ops.mlstm(*(d[n] for n in _M_NAMES))
        assert h.dtype == dtype
        h_ref, _ = _f64_mlstm(*(_t64(d[n].float().cpu().numpy()) for n in _M_NAMES), None)
        assert _rel(h.float().cpu().numpy(), h_ref.numpy()) < 1e-2

    @pytest.mark.parametrize("disabled", ["mlstm", "rwkv7"])
    def test_disabled_op_uses_reference(self, disabled: str) -> None:
        import torch

        p = _make_mlstm(1, 20, 2, 32, 16)
        d = {n: torch.tensor(p[n], device="mps") for n in _M_NAMES}
        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(disabled_ops=(disabled,), profile_dispatch=True):
            h = metal_ssm.ops.mlstm(*(d[n] for n in _M_NAMES))
        paths = {key[5] for key in metal_ssm.get_dispatch_telemetry() if key[0] == "mlstm"}
        assert paths == {"reference"}
        h_ref, _ = _f64_mlstm(*(_t64(p[n]) for n in _M_NAMES), None)
        assert _rel(h.cpu().numpy(), h_ref.numpy()) < 1e-4

    def test_empty_sequence(self) -> None:
        import torch

        p = _make_mlstm(2, 0, 2, 32, 16)
        d = {n: torch.tensor(p[n], device="mps") for n in _M_NAMES + _M_STATE}
        h, fin = metal_ssm.ops.mlstm(
            *(d[n] for n in _M_NAMES),
            initial_state=tuple(d[n] for n in _M_STATE),
            return_final_state=True,
        )
        assert tuple(h.shape) == (2, 0, 2, 16)
        for f, n in zip(fin, _M_STATE, strict=True):
            torch.testing.assert_close(f, d[n])

    def test_validation(self) -> None:
        import torch

        q = torch.zeros((1, 4, 2, 32), device="mps")
        v = torch.zeros((1, 4, 2, 16), device="mps")
        g = torch.zeros((1, 4, 2), device="mps")
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mlstm(q, q[..., :16], v, g, g)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mlstm(q, q, v[:, :3], g, g)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mlstm(q, q, v, g[..., :1], g)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mlstm(q, q, v.half(), g, g)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.mlstm(q, q, v, g, g, initial_state=(v, g, g))


@pytest.mark.requires_mlx
class TestMLSTMMLX:
    @pytest.mark.parametrize("route", ["default", *_M_ROUTES])
    @pytest.mark.parametrize(
        ("batch", "seq_len", "heads", "k_dim", "v_dim", "with_state"), _M_CASES
    )
    def test_forward_and_grads_match_float64(
        self,
        monkeypatch: pytest.MonkeyPatch,
        batch: int,
        seq_len: int,
        heads: int,
        k_dim: int,
        v_dim: int,
        with_state: bool,
        route: str,
    ) -> None:
        import mlx.core as mx

        if route != "default":
            _force_mlstm_route(monkeypatch, "mlx", route)
        p = _make_mlstm(batch, seq_len, heads, k_dim, v_dim)
        names = _M_NAMES + (_M_STATE if with_state else [])
        rng = np.random.default_rng(1)
        gy = rng.standard_normal((batch, seq_len, heads, v_dim)).astype(np.float32)
        gfin = [rng.standard_normal(p[n].shape).astype(np.float32) for n in _M_STATE]

        def run(*args: Any) -> Any:
            return metal_ssm.ops.mlstm(
                *args[:5],
                initial_state=tuple(args[5:]) if with_state else None,
                return_final_state=True,
            )

        def loss(*args: Any) -> Any:
            h, fin = run(*args)
            out = (h * mx.array(gy)).sum()
            for f, g in zip(fin, gfin, strict=True):
                out = out + (f * mx.array(g)).sum()
            return out

        args = [mx.array(p[n]) for n in names]
        h, fin = run(*args)
        grads = mx.grad(loss, argnums=list(range(len(names))))(*args)
        h_ref, fin_ref, g_ref = _f64_mlstm_run(p, with_state, gy, gfin)
        assert _rel(np.array(h), h_ref) < 1e-4
        for f, f_ref in zip(fin, fin_ref, strict=True):
            assert f.dtype == mx.float32
            assert _rel(np.array(f), f_ref) < 1e-4
        for n, g in zip(names, grads, strict=True):
            assert _grad_close(np.array(g), g_ref[n], 2e-4), n

    def test_reference_matches_float64(self) -> None:
        import mlx.core as mx

        p = _make_mlstm(2, 40, 2, 24, 20)
        gy = np.random.default_rng(1).standard_normal((2, 40, 2, 20)).astype(np.float32)
        args = [mx.array(p[n]) for n in _M_NAMES]
        h = ref_mlstm(*args)
        grads = mx.grad(lambda *a: (ref_mlstm(*a) * mx.array(gy)).sum(), argnums=[0, 1, 2, 3, 4])(
            *args
        )
        h_ref, _fin, g_ref = _f64_mlstm_run(p, False, gy, None)
        assert _rel(np.array(h), h_ref) < 1e-4
        for n, g in zip(_M_NAMES, grads, strict=True):
            assert _grad_close(np.array(g), g_ref[n], 2e-4), n

    def test_routes_by_head_size(self) -> None:
        import mlx.core as mx

        def paths(k_dim: int, v_dim: int, seq_len: int) -> set[tuple[str, str]]:
            p = _make_mlstm(1, seq_len, 2, k_dim, v_dim)
            metal_ssm.reset_dispatch_telemetry()
            with metal_ssm.override_config(profile_dispatch=True):
                mx.eval(metal_ssm.ops.mlstm(*(mx.array(p[n]) for n in _M_NAMES)))
            return _mlstm_paths()

        assert {op for op, _ in paths(32, 32, 40)} == {"mlstm", "rwkv7"}
        if _mlstm_dispatch("mlx")._mlstm_tc_available():
            assert paths(64, 64, 40) == {("mlstm", "tensor_ops")}
        else:
            assert paths(64, 64, 40) == {("mlstm", "metal"), ("mlstm", "hybrid_matmul")}
        assert paths(64, 64, 1) == {("mlstm", "framework")}

    @pytest.mark.parametrize("route", _M_ROUTES)
    def test_extreme_gates_stay_finite(self, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
        """Gates far beyond the fp32 exp range: only the stabilized form survives them."""
        import mlx.core as mx
        import torch

        _force_mlstm_route(monkeypatch, "mlx", route)
        p = _extreme_mlstm()
        args = [mx.array(p[n]) for n in _M_NAMES]
        h = metal_ssm.ops.mlstm(*args)
        grads = mx.grad(lambda *a: metal_ssm.ops.mlstm(*a).sum(), argnums=[0, 1, 2, 3, 4])(*args)
        cpu = {n: torch.tensor(p[n], requires_grad=True) for n in _M_NAMES}
        h_ref = ref_mlstm(*(cpu[n] for n in _M_NAMES))
        h_ref.sum().backward()
        assert bool(mx.all(mx.isfinite(h)).item())
        assert _rel(np.array(h), h_ref.detach().numpy()) < 2e-4
        for n, g in zip(_M_NAMES, grads, strict=True):
            g_ref = cpu[n].grad
            assert g_ref is not None
            assert bool(mx.all(mx.isfinite(g)).item()), n
            assert _grad_close(np.array(g), g_ref.numpy(), 5e-4), n

    def test_chunked_calls_carry_state(self) -> None:
        import mlx.core as mx

        p = _make_mlstm(2, 70, 2, 96, 48)
        d = {n: mx.array(p[n]) for n in _M_NAMES}
        h_full, s_full = metal_ssm.ops.mlstm(*(d[n] for n in _M_NAMES), return_final_state=True)
        h1, s1 = metal_ssm.ops.mlstm(*(d[n][:, :33] for n in _M_NAMES), return_final_state=True)
        h2, s2 = metal_ssm.ops.mlstm(
            *(d[n][:, 33:] for n in _M_NAMES), initial_state=s1, return_final_state=True
        )
        np.testing.assert_allclose(
            np.array(mx.concatenate([h1, h2], axis=1)), np.array(h_full), atol=2e-4, rtol=2e-4
        )
        for a, b in zip(s2, s_full, strict=True):
            np.testing.assert_allclose(np.array(a), np.array(b), atol=2e-4, rtol=2e-4)

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
    def test_half_precision_io(self, dtype_name: str) -> None:
        import mlx.core as mx

        dtype = getattr(mx, dtype_name)
        p = _make_mlstm(2, 40, 2, 64, 48)
        d = {n: mx.array(p[n]).astype(dtype) for n in _M_NAMES}
        h = metal_ssm.ops.mlstm(*(d[n] for n in _M_NAMES))
        assert h.dtype == dtype
        h_ref, _ = _f64_mlstm(*(_t64(np.array(d[n].astype(mx.float32))) for n in _M_NAMES), None)
        assert _rel(np.array(h.astype(mx.float32)), h_ref.numpy()) < 1e-2

    def test_disabled_op_uses_reference(self) -> None:
        import mlx.core as mx

        p = _make_mlstm(1, 20, 2, 32, 16)
        d = {n: mx.array(p[n]) for n in _M_NAMES}
        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(disabled_ops=("mlstm",), profile_dispatch=True):
            h = metal_ssm.ops.mlstm(*(d[n] for n in _M_NAMES))
        paths = {key[5] for key in metal_ssm.get_dispatch_telemetry() if key[0] == "mlstm"}
        assert paths == {"reference"}
        h_ref, _ = _f64_mlstm(*(_t64(p[n]) for n in _M_NAMES), None)
        assert _rel(np.array(h), h_ref.numpy()) < 1e-4


# =============================================================================
# sLSTM
# =============================================================================


@pytest.mark.requires_torch_mps
class TestSLSTMTorch:
    @pytest.mark.parametrize(
        ("batch", "seq_len", "heads", "dim", "with_state", "with_bias"), _S_CASES
    )
    def test_forward_and_grads_match_float64(
        self, batch: int, seq_len: int, heads: int, dim: int, with_state: bool, with_bias: bool
    ) -> None:
        import torch

        p = _make_slstm(batch, seq_len, heads, dim)
        names = ["x", "r"] + (["bias"] if with_bias else [])
        dev = {n: torch.tensor(p[n], device="mps", requires_grad=True) for n in names}
        y, fin = metal_ssm.ops.slstm(
            dev["x"],
            dev["r"],
            dev.get("bias"),
            initial_state=torch.tensor(p["s0"], device="mps") if with_state else None,
            return_final_state=True,
        )
        gy = np.random.default_rng(1).standard_normal(tuple(y.shape))
        y_ref, fin_ref, g_ref = _f64_slstm_run(p, with_state, with_bias, gy)
        assert tuple(y.shape) == (batch, seq_len, heads, dim)
        assert fin.dtype == torch.float32
        assert _rel(y.detach().cpu().numpy(), y_ref) < 2e-5
        assert _rel(fin.detach().cpu().numpy(), fin_ref) < 2e-5

        (y * torch.tensor(gy, device="mps", dtype=torch.float32)).sum().backward()
        for n in names:
            g = dev[n].grad
            assert g is not None, n
            assert _grad_close(g.cpu().numpy(), g_ref[n], 5e-5), n

    def test_reference_matches_float64(self) -> None:
        import torch

        p = _make_slstm(2, 40, 2, 12)
        dev = {n: torch.tensor(p[n], device="mps", requires_grad=True) for n in ("x", "r", "bias")}
        y, fin = ref_slstm(
            dev["x"],
            dev["r"],
            dev["bias"],
            initial_state=torch.tensor(p["s0"], device="mps"),
            return_final_state=True,
        )
        gy = np.random.default_rng(1).standard_normal(tuple(y.shape))
        y_ref, fin_ref, g_ref = _f64_slstm_run(p, True, True, gy)
        assert _rel(y.detach().cpu().numpy(), y_ref) < 2e-5
        assert _rel(fin.detach().cpu().numpy(), fin_ref) < 2e-5
        (y * torch.tensor(gy, device="mps", dtype=torch.float32)).sum().backward()
        for n in ("x", "r", "bias"):
            assert _grad_close(dev[n].grad.cpu().numpy(), g_ref[n], 5e-5), n

    def test_extreme_gates_stay_finite(self) -> None:
        import torch

        p = _make_slstm(2, 70, 2, 32)
        p["x"][0, 5, 0] += 200.0
        p["x"][1, 30:, 0] -= 150.0
        p["x"][0, 20:25, 1] -= 120.0
        p["x"][1, :10, 2] += 80.0
        names = ("x", "r", "bias")
        dev = {n: torch.tensor(p[n], device="mps", requires_grad=True) for n in names}
        cpu = {n: torch.tensor(p[n], requires_grad=True) for n in names}
        y = metal_ssm.ops.slstm(*(dev[n] for n in names))
        y_ref = ref_slstm(*(cpu[n] for n in names))
        assert bool(torch.isfinite(y).all())
        assert _rel(y.detach().cpu().numpy(), y_ref.detach().numpy()) < 1e-4
        y.sum().backward()
        y_ref.sum().backward()
        for n in names:
            g, g_ref = dev[n].grad, cpu[n].grad
            assert g is not None and g_ref is not None
            assert bool(torch.isfinite(g).all()), n
            assert _grad_close(g.cpu().numpy(), g_ref.numpy(), 5e-4), n

    def test_chunked_calls_carry_state(self) -> None:
        import torch

        p = _make_slstm(2, 70, 2, 48)
        x, r, bias = (torch.tensor(p[n], device="mps") for n in ("x", "r", "bias"))
        y_full, s_full = metal_ssm.ops.slstm(x, r, bias, return_final_state=True)
        y1, s1 = metal_ssm.ops.slstm(x[:, :33], r, bias, return_final_state=True)
        y2, s2 = metal_ssm.ops.slstm(x[:, 33:], r, bias, initial_state=s1, return_final_state=True)
        torch.testing.assert_close(torch.cat([y1, y2], 1), y_full, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s2, s_full, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
    def test_half_precision_io(self, dtype_name: str) -> None:
        import torch

        dtype = getattr(torch, dtype_name)
        p = _make_slstm(2, 40, 2, 64)
        x = torch.tensor(p["x"], device="mps").to(dtype)
        r, bias = torch.tensor(p["r"], device="mps"), torch.tensor(p["bias"], device="mps")
        y = metal_ssm.ops.slstm(x, r, bias)
        assert y.dtype == dtype
        y_ref, _ = _f64_slstm(_t64(x.float().cpu().numpy()), _t64(p["r"]), _t64(p["bias"]), None)
        assert _rel(y.float().cpu().numpy(), y_ref.numpy()) < 2e-2

    def test_disabled_op_uses_reference(self) -> None:
        import torch

        p = _make_slstm(1, 20, 2, 16)
        x, r, bias = (torch.tensor(p[n], device="mps") for n in ("x", "r", "bias"))
        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(disabled_ops=("slstm",), profile_dispatch=True):
            y = metal_ssm.ops.slstm(x, r, bias)
        paths = {key[5] for key in metal_ssm.get_dispatch_telemetry() if key[0] == "slstm"}
        assert paths == {"reference"}
        y_ref, _ = _f64_slstm(_t64(p["x"]), _t64(p["r"]), _t64(p["bias"]), None)
        assert _rel(y.cpu().numpy(), y_ref.numpy()) < 2e-5

    def test_validation(self) -> None:
        import torch

        x = torch.zeros((1, 4, 4, 2, 8), device="mps")
        r = torch.zeros((4, 2, 8, 8), device="mps")
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.slstm(x[:, :, :3], r)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.slstm(x, r[:, :1])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.slstm(x, r, torch.zeros((4, 2, 4), device="mps"))
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.slstm(x, r, initial_state=torch.zeros((1, 3, 2, 8), device="mps"))


@pytest.mark.requires_mlx
class TestSLSTMMLX:
    @pytest.mark.parametrize(
        ("batch", "seq_len", "heads", "dim", "with_state", "with_bias"), _S_CASES
    )
    def test_forward_and_grads_match_float64(
        self, batch: int, seq_len: int, heads: int, dim: int, with_state: bool, with_bias: bool
    ) -> None:
        import mlx.core as mx

        p = _make_slstm(batch, seq_len, heads, dim)
        names = ["x", "r"] + (["bias"] if with_bias else [])
        gy = np.random.default_rng(1).standard_normal((batch, seq_len, heads, dim))
        gy = gy.astype(np.float32)
        s0 = mx.array(p["s0"]) if with_state else None

        def run(*args: Any) -> Any:
            return metal_ssm.ops.slstm(
                args[0],
                args[1],
                args[2] if with_bias else None,
                initial_state=s0,
                return_final_state=True,
            )

        args = [mx.array(p[n]) for n in names]
        y, fin = run(*args)
        grads = mx.grad(
            lambda *a: (run(*a)[0] * mx.array(gy)).sum(), argnums=list(range(len(names)))
        )(*args)
        y_ref, fin_ref, g_ref = _f64_slstm_run(p, with_state, with_bias, gy)
        assert fin.dtype == mx.float32
        assert _rel(np.array(y), y_ref) < 2e-5
        assert _rel(np.array(fin), fin_ref) < 2e-5
        for n, g in zip(names, grads, strict=True):
            assert _grad_close(np.array(g), g_ref[n], 5e-5), n

    def test_reference_matches_float64(self) -> None:
        import mlx.core as mx

        p = _make_slstm(2, 40, 2, 12)
        gy = np.random.default_rng(1).standard_normal((2, 40, 2, 12)).astype(np.float32)
        args = [mx.array(p[n]) for n in ("x", "r", "bias")]
        y = ref_slstm(*args)
        grads = mx.grad(lambda *a: (ref_slstm(*a) * mx.array(gy)).sum(), argnums=[0, 1, 2])(*args)
        y_ref, _fin, g_ref = _f64_slstm_run(p, False, True, gy)
        assert _rel(np.array(y), y_ref) < 2e-5
        for n, g in zip(("x", "r", "bias"), grads, strict=True):
            assert _grad_close(np.array(g), g_ref[n], 5e-5), n

    def test_chunked_calls_carry_state(self) -> None:
        import mlx.core as mx

        p = _make_slstm(2, 70, 2, 48)
        x, r, bias = (mx.array(p[n]) for n in ("x", "r", "bias"))
        y_full, s_full = metal_ssm.ops.slstm(x, r, bias, return_final_state=True)
        y1, s1 = metal_ssm.ops.slstm(x[:, :33], r, bias, return_final_state=True)
        y2, s2 = metal_ssm.ops.slstm(x[:, 33:], r, bias, initial_state=s1, return_final_state=True)
        np.testing.assert_allclose(
            np.array(mx.concatenate([y1, y2], axis=1)), np.array(y_full), atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(np.array(s2), np.array(s_full), atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
    def test_half_precision_io(self, dtype_name: str) -> None:
        import mlx.core as mx

        dtype = getattr(mx, dtype_name)
        p = _make_slstm(2, 40, 2, 64)
        x = mx.array(p["x"]).astype(dtype)
        y = metal_ssm.ops.slstm(x, mx.array(p["r"]), mx.array(p["bias"]))
        assert y.dtype == dtype
        y_ref, _ = _f64_slstm(
            _t64(np.array(x.astype(mx.float32))), _t64(p["r"]), _t64(p["bias"]), None
        )
        assert _rel(np.array(y.astype(mx.float32)), y_ref.numpy()) < 2e-2

    def test_disabled_op_uses_reference(self) -> None:
        import mlx.core as mx

        p = _make_slstm(1, 20, 2, 16)
        x, r, bias = (mx.array(p[n]) for n in ("x", "r", "bias"))
        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(disabled_ops=("slstm",), profile_dispatch=True):
            y = metal_ssm.ops.slstm(x, r, bias)
        paths = {key[5] for key in metal_ssm.get_dispatch_telemetry() if key[0] == "slstm"}
        assert paths == {"reference"}
        y_ref, _ = _f64_slstm(_t64(p["x"]), _t64(p["r"]), _t64(p["bias"]), None)
        assert _rel(np.array(y), y_ref.numpy()) < 2e-5
