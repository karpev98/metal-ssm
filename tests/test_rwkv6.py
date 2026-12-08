"""RWKV-6 / RWKV-5 (built on the RWKV-7 kernel) against a float64 NumPy recurrence."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import metal_ssm
from metal_ssm.exceptions import InvalidInputLayoutError, UnsupportedConfigurationError
from metal_ssm.reference import ref_rwkv6

_FWS = [
    pytest.param("mlx", marks=pytest.mark.requires_mlx),
    pytest.param("torch", marks=pytest.mark.requires_torch_mps),
]


def _spans(batch: int, seq_len: int, cu: list[int] | None) -> list[tuple[int, int, int]]:
    if cu is None:
        return [(i, 0, seq_len) for i in range(batch)]
    return [(0, cu[s], cu[s + 1]) for s in range(len(cu) - 1)]


def _np_rwkv6(
    r: np.ndarray,
    w: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    *,
    scale: float,
    initial_state: np.ndarray | None,
    cu_seqlens: list[int] | None,
    wy: np.ndarray | None = None,
    wf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray] | None]:
    """Float64 recurrence; returns (y, final_state, grads).

    With loss weights ``wy`` / ``wf`` it also runs the adjoint recurrence for
    ``L = sum(wy * y) + sum(wf * final)`` and returns grads for (r, w, k, v, u, S0).
    """
    r, w, k, v, u = (x.astype(np.float64) for x in (r, w, k, v, u))
    batch, seq_len, heads, k_dim = r.shape
    v_dim = v.shape[-1]
    spans = _spans(batch, seq_len, cu_seqlens)
    y = np.zeros((batch, seq_len, heads, v_dim))
    finals = []
    want_grad = wy is not None
    grads = [np.zeros_like(x) for x in (r, w, k, v, u)]
    g_s0 = []
    for z, (bi, t0, t1) in enumerate(spans):
        st = (
            initial_state[z].astype(np.float64).copy()
            if initial_state is not None
            else np.zeros((heads, k_dim, v_dim))
        )
        hist = []
        for t in range(t0, t1):
            kv = k[bi, t][:, :, None] * v[bi, t][:, None, :]
            y[bi, t] = scale * np.einsum("hk,hkv->hv", r[bi, t], st + u[:, :, None] * kv)
            hist.append(st)
            st = np.exp(w[bi, t])[:, :, None] * st + kv
        finals.append(st)
        if not want_grad:
            continue
        assert wy is not None and wf is not None
        g = wf[z].astype(np.float64).copy()
        for t in range(t1 - 1, t0 - 1, -1):
            s_prev = hist[t - t0]
            gy = wy[bi, t].astype(np.float64)
            vg = np.einsum("hv,hv->h", v[bi, t], gy)[:, None]
            dec = np.exp(w[bi, t])
            grads[0][bi, t] = scale * (np.einsum("hkv,hv->hk", s_prev, gy) + u * k[bi, t] * vg)
            grads[4] += scale * r[bi, t] * k[bi, t] * vg
            grads[2][bi, t] = scale * r[bi, t] * u * vg + np.einsum("hkv,hv->hk", g, v[bi, t])
            ruk = np.einsum("hk,hk->h", r[bi, t] * u, k[bi, t])[:, None]
            grads[3][bi, t] = scale * ruk * gy + np.einsum("hkv,hk->hv", g, k[bi, t])
            grads[1][bi, t] = dec * np.einsum("hkv,hkv->hk", g, s_prev)
            g = dec[:, :, None] * g + scale * r[bi, t][:, :, None] * gy[:, None, :]
        g_s0.append(g)
    final = np.stack(finals) if finals else np.zeros((0, heads, k_dim, v_dim))
    return y, final, ([*grads, np.stack(g_s0)] if want_grad else None)


def _make_np(
    batch: int, seq_len: int, heads: int, k_dim: int, v_dim: int, seed: int = 0
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    shp = (batch, seq_len, heads, k_dim)
    r = rng.standard_normal(shp) * 0.5
    w = -np.exp(rng.standard_normal(shp) * 0.5 - 1.0)
    k = rng.standard_normal(shp) * 0.3
    v = rng.standard_normal((batch, seq_len, heads, v_dim))
    u = rng.standard_normal((heads, k_dim)) * 0.5
    return [x.astype(np.float32) for x in (r, w, k, v, u)]


def _rel(x: Any, ref: np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64)
    return float(np.abs(xa - ref).max() / (np.abs(ref).max() + 1e-12))


def _loss_weights(shape: tuple[int, ...], phase: float = 0.0) -> np.ndarray:
    return np.cos(np.arange(int(np.prod(shape))).reshape(shape) * 0.1 + phase).astype(np.float32)


class _FW:
    """Tiny framework adapter so each test runs under MLX and PyTorch MPS."""

    def __init__(self, name: str) -> None:
        self.name = name
        if name == "mlx":
            self.mx = importlib.import_module("mlx.core")
        else:
            self.torch = importlib.import_module("torch")

    def arr(self, x: np.ndarray, dtype: str = "float32") -> Any:
        if self.name == "mlx":
            return self.mx.array(x).astype(getattr(self.mx, dtype))
        return self.torch.from_numpy(np.ascontiguousarray(x)).to("mps", getattr(self.torch, dtype))

    def cu(self, cu: list[int] | None) -> Any:
        if cu is None:
            return None
        if self.name == "mlx":
            return self.mx.array(cu, dtype=self.mx.int32)
        return self.torch.tensor(cu, dtype=self.torch.int32, device="mps")

    def np(self, x: Any) -> np.ndarray:
        if self.name == "mlx":
            return np.array(x.astype(self.mx.float32))
        return x.detach().float().cpu().numpy()

    def value_and_grad(
        self, fn: Callable[..., Any], inputs: list[np.ndarray]
    ) -> tuple[Any, list[np.ndarray]]:
        """``fn(*leaves) -> (loss, aux)``; returns (aux, grads of loss w.r.t. every leaf)."""
        if self.name == "mlx":
            leaves = [self.arr(x) for x in inputs]
            (_, aux), grads = self.mx.value_and_grad(fn, argnums=list(range(len(leaves))))(*leaves)
            return aux, [np.array(g) for g in grads]
        leaves = [self.arr(x).requires_grad_() for x in inputs]
        loss, aux = fn(*leaves)
        loss.backward()
        return aux, [leaf.grad.cpu().numpy() for leaf in leaves]


_CASES = [
    # (batch, seq_len, heads, K, V, cu_seqlens)
    (2, 100, 2, 64, 64, None),
    (1, 130, 2, 32, 100, None),
    (1, 150, 1, 128, 48, None),
    (1, 40, 2, 48, 16, None),  # K outside the kernel set: rwkv7 reference fallback
    (1, 200, 2, 64, 64, [0, 1, 5, 70, 70, 190]),  # 1-token and empty sequences, padded tail
]


@pytest.mark.parametrize("fw_name", _FWS)
class TestRWKV6:
    @pytest.mark.parametrize(("batch", "seq_len", "heads", "k_dim", "v_dim", "cu"), _CASES)
    def test_forward_state_and_grads_match_numpy(
        self,
        fw_name: str,
        batch: int,
        seq_len: int,
        heads: int,
        k_dim: int,
        v_dim: int,
        cu: list[int] | None,
    ) -> None:
        fw = _FW(fw_name)
        xs = _make_np(batch, seq_len, heads, k_dim, v_dim)
        n_states = batch if cu is None else len(cu) - 1
        s0 = np.random.default_rng(1).standard_normal((n_states, heads, k_dim, v_dim)) * 0.3
        s0 = s0.astype(np.float32)
        wy = _loss_weights((batch, seq_len, heads, v_dim))
        wf = _loss_weights((n_states, heads, k_dim, v_dim), phase=0.5) * 0.3
        y_np, fin_np, g_np = _np_rwkv6(
            *xs, scale=0.7, initial_state=s0, cu_seqlens=cu, wy=wy, wf=wf
        )
        assert g_np is not None
        cu_a = fw.cu(cu)
        wy_a, wf_a = fw.arr(wy), fw.arr(wf)

        def loss(*p: Any) -> Any:
            y, fin = metal_ssm.ops.rwkv6(
                *p[:5], scale=0.7, initial_state=p[5], return_final_state=True, cu_seqlens=cu_a
            )
            return (y * wy_a).sum() + (fin * wf_a).sum(), (y, fin)

        (y, fin), grads = fw.value_and_grad(loss, [*xs, s0])
        assert _rel(fw.np(y), y_np) < 1e-5
        assert _rel(fw.np(fin), fin_np) < 1e-5
        for name, g, gr in zip(("r", "w", "k", "v", "u", "s0"), grads, g_np, strict=True):
            assert _rel(g, gr) < 1e-5, name

    @pytest.mark.parametrize("cu", [None, [0, 30, 30, 96]])
    def test_reference_matches_numpy(self, fw_name: str, cu: list[int] | None) -> None:
        fw = _FW(fw_name)
        batch = 2 if cu is None else 1
        xs = _make_np(batch, 96, 2, 64, 32, seed=4)
        n_states = batch if cu is None else len(cu) - 1
        s0 = np.random.default_rng(2).standard_normal((n_states, 2, 64, 32)).astype(np.float32)
        y_np, fin_np, _ = _np_rwkv6(*xs, scale=0.5, initial_state=s0, cu_seqlens=cu)
        y, fin = ref_rwkv6(
            *[fw.arr(x) for x in xs],
            scale=0.5,
            initial_state=fw.arr(s0),
            return_final_state=True,
            cu_seqlens=fw.cu(cu),
        )
        assert _rel(fw.np(y), y_np) < 1e-5
        assert _rel(fw.np(fin), fin_np) < 1e-5

    def test_extreme_decay(self, fw_name: str) -> None:
        fw = _FW(fw_name)
        xs = _make_np(1, 130, 2, 64, 64, seed=8)
        rng = np.random.default_rng(9)
        xs[1] = (-np.exp(rng.uniform(-3.0, np.log(750.0), xs[1].shape))).astype(np.float32)
        xs[1][0, -1] = -750.0  # the final-state correction sees exp(-750) == 0
        wy = _loss_weights((1, 130, 2, 64))
        wf = _loss_weights((1, 2, 64, 64), phase=1.0)
        y_np, fin_np, g_np = _np_rwkv6(
            *xs, scale=1.0, initial_state=None, cu_seqlens=None, wy=wy, wf=wf
        )
        assert g_np is not None
        wy_a, wf_a = fw.arr(wy), fw.arr(wf)

        def loss(*p: Any) -> Any:
            y, fin = metal_ssm.ops.rwkv6(*p, scale=1.0, return_final_state=True)
            return (y * wy_a).sum() + (fin * wf_a).sum(), (y, fin)

        (y, fin), grads = fw.value_and_grad(loss, xs)
        assert _rel(fw.np(y), y_np) < 1e-5
        assert _rel(fw.np(fin), fin_np) < 1e-5
        for g, gr in zip(grads, g_np[:5], strict=True):
            assert np.isfinite(g).all()
            assert _rel(g, gr) < 1e-5

    @pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
    def test_half_precision_io(self, fw_name: str, dtype: str) -> None:
        fw = _FW(fw_name)
        xs = _make_np(2, 96, 2, 64, 64, seed=3)
        # Round inputs to the I/O dtype first so only the computation is compared.
        xs_h = [fw.np(fw.arr(x, dtype)) for x in xs]
        y_np, fin_np, _ = _np_rwkv6(*xs_h, scale=1.0, initial_state=None, cu_seqlens=None)
        args = [fw.arr(x, dtype) for x in xs[:4]] + [fw.arr(xs[4])]  # u stays fp32
        y, fin = metal_ssm.ops.rwkv6(*args, scale=1.0, return_final_state=True)
        assert fw.np(fin).dtype == np.float32
        assert str(y.dtype).endswith(dtype)
        tol = 1e-2 if dtype == "bfloat16" else 2e-3
        assert _rel(fw.np(y), y_np) < tol
        assert _rel(fw.np(fin), fin_np) < 1e-4

    def test_chunked_calls_carry_state(self, fw_name: str) -> None:
        fw = _FW(fw_name)
        xs = [fw.arr(x) for x in _make_np(1, 90, 2, 64, 64, seed=5)]
        u = xs[4]
        y_all, fin_all = metal_ssm.ops.rwkv6(*xs, return_final_state=True)
        y1, s1 = metal_ssm.ops.rwkv6(*[x[:, :61] for x in xs[:4]], u, return_final_state=True)
        y2, s2 = metal_ssm.ops.rwkv6(
            *[x[:, 61:] for x in xs[:4]], u, initial_state=s1, return_final_state=True
        )
        y_cat = np.concatenate([fw.np(y1), fw.np(y2)], axis=1)
        assert _rel(y_cat, fw.np(y_all).astype(np.float64)) < 1e-6
        assert _rel(fw.np(s2), fw.np(fin_all).astype(np.float64)) < 1e-6

    def test_default_scale_is_inverse_sqrt_k(self, fw_name: str) -> None:
        fw = _FW(fw_name)
        xs = _make_np(1, 20, 2, 64, 16, seed=6)
        y_np, _, _ = _np_rwkv6(*xs, scale=64**-0.5, initial_state=None, cu_seqlens=None)
        assert _rel(fw.np(metal_ssm.ops.rwkv6(*[fw.arr(x) for x in xs])), y_np) < 1e-5

    def test_rwkv5_constant_decay(self, fw_name: str) -> None:
        fw = _FW(fw_name)
        xs = _make_np(2, 70, 2, 64, 32, seed=7)
        w_hk = xs[1][0, 0]
        xs_full = [xs[0], np.broadcast_to(w_hk, xs[0].shape).copy(), *xs[2:]]
        wy = _loss_weights((2, 70, 2, 32))
        wf = _loss_weights((2, 2, 64, 32), phase=2.0)
        y_np, fin_np, g_np = _np_rwkv6(
            *xs_full, scale=1.0, initial_state=None, cu_seqlens=None, wy=wy, wf=wf
        )
        assert g_np is not None
        wy_a, wf_a = fw.arr(wy), fw.arr(wf)

        def loss(*p: Any) -> Any:
            y, fin = metal_ssm.ops.rwkv5(*p, scale=1.0, return_final_state=True)
            return (y * wy_a).sum() + (fin * wf_a).sum(), (y, fin)

        (y, fin), grads = fw.value_and_grad(loss, [xs[0], w_hk, *xs[2:]])
        assert _rel(fw.np(y), y_np) < 1e-5
        assert _rel(fw.np(fin), fin_np) < 1e-5
        assert grads[1].shape == w_hk.shape
        assert _rel(grads[1], g_np[1].sum(axis=(0, 1))) < 1e-5

    def test_fla_shim(self, fw_name: str) -> None:
        from metal_ssm.shims.transformers_patch import install_import_shims, uninstall_import_shims

        fw = _FW(fw_name)
        xs = _make_np(1, 50, 2, 64, 32, seed=10)
        r, w, k, v, u = (fw.arr(x) for x in xs)
        y_np, fin_np, _ = _np_rwkv6(*xs, scale=64**-0.5, initial_state=None, cu_seqlens=None)
        try:
            install_import_shims(overwrite=True)
            mod = importlib.import_module("fla.ops.rwkv6")
            for fn in (mod.chunk_rwkv6, mod.fused_recurrent_rwkv6):
                o, ht = fn(r, k, v, w, u, output_final_state=True)
                assert _rel(fw.np(o), y_np) < 1e-5
                assert _rel(fw.np(ht), fin_np) < 1e-5
                o, ht = fn(r, k, v, w, u)
                assert ht is None
            with pytest.raises(UnsupportedConfigurationError):
                mod.fused_recurrent_rwkv6(r, k, v, w, u, reverse=True)
            # head_first: (B, H, T, D)
            hf = [x.swapaxes(1, 2) for x in xs[:4]]
            with pytest.warns(DeprecationWarning):
                o_hf, _ = mod.chunk_rwkv6(
                    *[fw.arr(np.ascontiguousarray(x)) for x in (hf[0], hf[2], hf[3], hf[1])],
                    u,
                    head_first=True,
                    chunk_size=64,
                )
            assert _rel(fw.np(o_hf).swapaxes(1, 2), y_np) < 1e-5
        finally:
            uninstall_import_shims()

    def test_validation(self, fw_name: str) -> None:
        fw = _FW(fw_name)
        r, w, k, v, u = (fw.arr(x) for x in _make_np(2, 8, 2, 64, 32))
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv6(r, w[:, :4], k, v, u)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv6(r, w, k, v, u[:1])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv6(r, w, k, v, u, initial_state=fw.arr(np.zeros((1, 2, 64, 32))))
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv6(r, w, k, v, u, cu_seqlens=fw.cu([0, 8]))
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv5(r, w, k, v, u)
