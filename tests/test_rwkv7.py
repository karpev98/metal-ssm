from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import metal_ssm
from metal_ssm.exceptions import InvalidInputLayoutError
from metal_ssm.reference import ref_rwkv7


def _np_rwkv7(
    r: np.ndarray,
    w: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    *,
    scale: float,
    initial_state: np.ndarray | None,
    cu_seqlens: list[int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent float64 recurrence; returns (y, final_state)."""
    r64, k64, v64, a64, b64 = (x.astype(np.float64) for x in (r, k, v, a, b))
    decay = np.exp(np.clip(w.astype(np.float64), -88.0, 0.0))
    batch, seq_len, heads, k_dim = r.shape
    v_dim = v.shape[-1]
    spans = (
        [(i, 0, seq_len) for i in range(batch)]
        if cu_seqlens is None
        else [(0, cu_seqlens[s], cu_seqlens[s + 1]) for s in range(len(cu_seqlens) - 1)]
    )
    y = np.zeros((batch, seq_len, heads, v_dim))
    finals = []
    for z, (bi, t0, t1) in enumerate(spans):
        st = (
            initial_state[z].astype(np.float64).copy()
            if initial_state is not None
            else np.zeros((heads, k_dim, v_dim))
        )
        for t in range(t0, t1):
            sa = np.einsum("hk,hkv->hv", a64[bi, t], st)
            st = (
                decay[bi, t][:, :, None] * st
                + b64[bi, t][:, :, None] * sa[:, None, :]
                + k64[bi, t][:, :, None] * v64[bi, t][:, None, :]
            )
            y[bi, t] = scale * np.einsum("hk,hkv->hv", r64[bi, t], st)
        finals.append(st)
    return y, np.stack(finals) if finals else np.zeros((0, heads, k_dim, v_dim))


def _make_np(
    batch: int, seq_len: int, heads: int, k_dim: int, v_dim: int, seed: int = 0
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    shp = (batch, seq_len, heads, k_dim)
    r = rng.standard_normal(shp) * 0.5
    w = -np.exp(rng.standard_normal(shp) * 0.5 - 1.0)
    k = rng.standard_normal(shp) * 0.3
    v = rng.standard_normal((batch, seq_len, heads, v_dim))
    kk = rng.standard_normal(shp)
    kk /= np.linalg.norm(kk, axis=-1, keepdims=True)
    lr = 1.0 / (1.0 + np.exp(-rng.standard_normal(shp)))
    return [x.astype(np.float32) for x in (r, w, k, v, -kk, kk * lr)]


def _rel(x: Any, ref: np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64)
    return float(np.abs(xa - ref).max() / (np.abs(ref).max() + 1e-12))


def _half_chunk_bwd_tol(dtype_name: str) -> float:
    """Chunked vs recurrent backward tolerance for half-precision IO.

    Both paths accumulate in fp32 and round once to the IO dtype, except on M5, where
    the chunked path's tensor ops run in TF32 for half inputs (about 1e-3 relative).
    """
    tf32 = metal_ssm.get_device_info().detected_tier == "TIER_M5"
    if dtype_name == "bfloat16":
        return 1.5e-2 if tf32 else 6e-3
    return 6e-3 if tf32 else 1.5e-3


_CASES = [
    # (batch, seq_len, heads, K, V, cu_seqlens)
    (2, 100, 2, 64, 64, None),
    (1, 130, 2, 32, 100, None),
    (1, 150, 1, 128, 48, None),
    (1, 200, 2, 64, 64, [0, 5, 70, 70, 190]),
]


def _loss_weights(shape: tuple[int, ...]) -> np.ndarray:
    return np.cos(np.arange(int(np.prod(shape))).reshape(shape) * 0.1).astype(np.float32)


@pytest.mark.requires_mlx
class TestRWKV7MLX:
    @pytest.mark.parametrize(("batch", "seq_len", "heads", "k_dim", "v_dim", "cu"), _CASES)
    def test_forward_and_grads_match_reference(
        self, batch: int, seq_len: int, heads: int, k_dim: int, v_dim: int, cu: list[int] | None
    ) -> None:
        import mlx.core as mx

        xs_np = _make_np(batch, seq_len, heads, k_dim, v_dim)
        n_states = batch if cu is None else len(cu) - 1
        s0_np = np.random.default_rng(1).standard_normal((n_states, heads, k_dim, v_dim)) * 0.3
        s0_np = s0_np.astype(np.float32)
        y_np, fin_np = _np_rwkv7(*xs_np, scale=0.7, initial_state=s0_np, cu_seqlens=cu)

        xs = [mx.array(x) for x in xs_np]
        s0 = mx.array(s0_np)
        cu_a = mx.array(cu, dtype=mx.int32) if cu is not None else None
        y, fin = metal_ssm.ops.rwkv7(
            *xs, scale=0.7, initial_state=s0, return_final_state=True, cu_seqlens=cu_a
        )
        assert _rel(y, y_np) < 1e-5
        assert _rel(fin, fin_np) < 1e-5

        wy = mx.array(_loss_weights(y_np.shape))

        def _loss(fn: Any) -> Any:
            def f(*p: Any) -> Any:
                yy, ff = fn(
                    *p[:6], scale=0.7, initial_state=p[6], return_final_state=True, cu_seqlens=cu_a
                )
                return (yy * wy).sum() + (ff * 0.3).sum()

            return f

        argn = list(range(7))
        g_kernel = mx.grad(_loss(metal_ssm.ops.rwkv7), argnums=argn)(*xs, s0)
        g_ref = mx.grad(_loss(ref_rwkv7), argnums=argn)(*xs, s0)
        for gk, gr in zip(g_kernel, g_ref, strict=True):
            assert _rel(gk, np.array(gr)) < 1e-5

    @pytest.mark.parametrize(
        ("batch", "seq_len", "k_dim", "v_dim", "cu"),
        [
            (2, 150, 64, 64, None),
            (1, 200, 128, 64, None),
            (1, 130, 64, 128, None),
            (1, 260, 64, 64, [0, 5, 70, 70, 250]),
        ],
    )
    @pytest.mark.parametrize("mode", ["kernel", "tc"])
    def test_chunked_backward_matches_recurrent(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
        batch: int,
        seq_len: int,
        k_dim: int,
        v_dim: int,
        cu: list[int] | None,
    ) -> None:
        import mlx.core as mx

        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        xs = [mx.array(x) for x in _make_np(batch, seq_len, 2, k_dim, v_dim, seed=11)]
        n_states = batch if cu is None else len(cu) - 1
        s0 = mx.array(
            np.random.default_rng(2).standard_normal((n_states, 2, k_dim, v_dim)).astype(np.float32)
            * 0.3
        )
        cu_a = mx.array(cu, dtype=mx.int32) if cu is not None else None
        wy = mx.array(_loss_weights((batch, seq_len, 2, v_dim)))

        def _loss(*p: Any) -> Any:
            yy, ff = metal_ssm.ops.rwkv7(
                *p[:6], scale=0.8, initial_state=p[6], return_final_state=True, cu_seqlens=cu_a
            )
            return (yy * wy).sum() + (ff * 0.3).sum()

        argn = list(range(7))
        monkeypatch.setattr(mlx_dispatch, "_MLX_RWKV7_CHUNKED", False)
        g_rec = mx.grad(_loss, argnums=argn)(*xs, s0)
        monkeypatch.setattr(mlx_dispatch, "_MLX_RWKV7_CHUNKED", True)
        monkeypatch.setattr(mlx_dispatch, "_MLX_RWKV7_TC", mode == "tc")
        monkeypatch.setattr(
            mlx_dispatch,
            "_MLX_RWKV7_CHUNK_BWD_DIMS",
            dict.fromkeys(("TIER_M1", "TIER_M2_M4", "TIER_M5"), (64, 128)),
        )
        calls: list[str] = []
        tc_launch = mlx_dispatch._mlx_rwkv7_tc_launch

        def spy(*args: Any, **kwargs: Any) -> Any:
            calls.append("tc")
            return tc_launch(*args, **kwargs)

        monkeypatch.setattr(mlx_dispatch, "_mlx_rwkv7_tc_launch", spy)
        metal_ssm.reset_dispatch_telemetry()
        # Full fp32 tensor ops so the fused closed form can be held to 1e-5.
        with metal_ssm.override_config(profile_dispatch=True, fp32_matmul_precision="highest"):
            g_chunk = mx.grad(_loss, argnums=argn)(*xs, s0)
            mx.eval(g_chunk)
        paths = {key[5] for key in metal_ssm.get_dispatch_telemetry() if key[0] == "rwkv7"}
        assert "tensor_ops" in paths
        assert set(calls) == ({mode} if mode != "kernel" else set())
        for gc, gr in zip(g_chunk, g_rec, strict=True):
            assert _rel(gc, np.array(gr)) < 1e-5

    def test_fused_backward_falls_back_on_extreme_decay(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mlx.core as mx

        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        xs_np = _make_np(1, 192, 2, 64, 64, seed=12)
        xs_np[1] = np.full_like(xs_np[1], -3.0)  # 64 * -3 = -192 per chunk: 1/gamma overflows
        xs_np[1][:, :64] = -0.1  # the first chunk alone would be safe
        xs = [mx.array(x) for x in xs_np]
        wy = mx.array(_loss_weights((1, 192, 2, 64)))

        def _loss(*p: Any) -> Any:
            return (metal_ssm.ops.rwkv7(*p) * wy).sum()

        monkeypatch.setattr(mlx_dispatch, "_MLX_RWKV7_CHUNKED", False)
        g_rec = mx.grad(_loss, argnums=list(range(6)))(*xs)
        monkeypatch.setattr(mlx_dispatch, "_MLX_RWKV7_CHUNKED", True)
        monkeypatch.setattr(
            mlx_dispatch,
            "_MLX_RWKV7_CHUNK_BWD_DIMS",
            dict.fromkeys(("TIER_M1", "TIER_M2_M4", "TIER_M5"), (64, 128)),
        )
        monkeypatch.setattr(
            mlx_dispatch,
            "_mlx_rwkv7_tc_launch",
            lambda *a, **k: pytest.fail("fused backward used on unsafe decay"),
        )
        g_chunk = mx.grad(_loss, argnums=list(range(6)))(*xs)
        for gc, gr in zip(g_chunk, g_rec, strict=True):
            assert np.isfinite(np.array(gc)).all()
            assert _rel(gc, np.array(gr)) < 1e-5

    def test_chunk_backward_routing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        monkeypatch.setattr(mlx_dispatch, "_MLX_RWKV7_CHUNKED", True)
        use = mlx_dispatch._mlx_rwkv7_use_chunk_bwd
        assert use("TIER_M5", 64, 64, 1)
        assert use("TIER_M5", 64, 64, 16)
        assert use("TIER_M5", 128, 128, 32)
        assert not use("TIER_M5", 64, 64, 0)
        assert use("TIER_M5", 64, 128, 16)
        assert not use("TIER_M1", 64, 64, 1)  # slow to compile, no faster
        assert use("TIER_M1", 128, 128, 1)
        assert not use("TIER_M2_M4", 128, 128, 1)  # unmeasured: recurrent backward
        assert not use("TIER_M5", 32, 32, 1)
        assert not use("TIER_M1", 32, 64, 1)
        monkeypatch.setattr(mlx_dispatch, "_MLX_RWKV7_CHUNKED", False)
        assert not use("TIER_M5", 128, 128, 1)
        assert not use("TIER_M1", 128, 128, 1)

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
    @pytest.mark.parametrize(("k_dim", "cu"), [(64, None), (128, [0, 70, 70, 200])])
    def test_half_precision_chunked_backward_matches_recurrent(
        self, monkeypatch: pytest.MonkeyPatch, dtype_name: str, k_dim: int, cu: list[int] | None
    ) -> None:
        import mlx.core as mx

        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        dt = getattr(mx, dtype_name)
        batch, seq_len = (2, 150) if cu is None else (1, 200)
        xs = [mx.array(x).astype(dt) for x in _make_np(batch, seq_len, 2, k_dim, 64, seed=21)]
        cu_a = mx.array(cu, dtype=mx.int32) if cu is not None else None
        wy = mx.array(_loss_weights((batch, seq_len, 2, 64)))

        def _loss(*p: Any) -> Any:
            return (metal_ssm.ops.rwkv7(*p, cu_seqlens=cu_a).astype(mx.float32) * wy).sum()

        argn = list(range(6))
        monkeypatch.setattr(mlx_dispatch, "_MLX_RWKV7_CHUNKED", False)
        g_rec = mx.grad(_loss, argnums=argn)(*xs)
        mx.eval(g_rec)
        monkeypatch.setattr(mlx_dispatch, "_MLX_RWKV7_CHUNKED", True)
        monkeypatch.setattr(
            mlx_dispatch,
            "_MLX_RWKV7_CHUNK_BWD_DIMS",
            dict.fromkeys(("TIER_M1", "TIER_M2_M4", "TIER_M5"), (64, 128)),
        )
        calls: list[int] = []
        tc_launch = mlx_dispatch._mlx_rwkv7_tc_launch

        def spy(*args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return tc_launch(*args, **kwargs)

        monkeypatch.setattr(mlx_dispatch, "_mlx_rwkv7_tc_launch", spy)
        g_chunk = mx.grad(_loss, argnums=argn)(*xs)
        mx.eval(g_chunk)
        assert calls
        tol = _half_chunk_bwd_tol(dtype_name)
        for gc, gr in zip(g_chunk, g_rec, strict=True):
            assert gc.dtype == dt
            assert _rel(gc.astype(mx.float32), np.array(gr.astype(mx.float32))) < tol

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
    def test_half_precision_io(self, dtype_name: str) -> None:
        import mlx.core as mx

        dt = getattr(mx, dtype_name)
        xs_np = _make_np(2, 96, 2, 64, 64, seed=3)
        y_np, fin_np = _np_rwkv7(*xs_np, scale=1.0, initial_state=None, cu_seqlens=None)
        y, fin = metal_ssm.ops.rwkv7(
            *[mx.array(x).astype(dt) for x in xs_np], return_final_state=True
        )
        assert y.dtype == dt and fin.dtype == mx.float32
        tol = 2e-2 if dtype_name == "bfloat16" else 3e-3
        assert _rel(y.astype(mx.float32), y_np) < tol
        assert _rel(fin, fin_np) < tol

    def test_chunked_calls_carry_state(self) -> None:
        import mlx.core as mx

        xs = [mx.array(x) for x in _make_np(1, 90, 2, 64, 64, seed=5)]
        y_all, fin_all = metal_ssm.ops.rwkv7(*xs, return_final_state=True)
        y1, s1 = metal_ssm.ops.rwkv7(*[x[:, :89] for x in xs], return_final_state=True)
        y2, s2 = metal_ssm.ops.rwkv7(
            *[x[:, 89:] for x in xs], initial_state=s1, return_final_state=True
        )
        assert _rel(mx.concatenate([y1, y2], axis=1), np.array(y_all)) < 1e-6
        assert _rel(s2, np.array(fin_all)) < 1e-6

    def test_disabled_op_and_unsupported_k_use_reference(self) -> None:
        import mlx.core as mx

        xs_np = _make_np(1, 20, 1, 48, 16, seed=7)
        y_np, _ = _np_rwkv7(*xs_np, scale=1.0, initial_state=None, cu_seqlens=None)
        y = metal_ssm.ops.rwkv7(*[mx.array(x) for x in xs_np])
        assert _rel(y, y_np) < 1e-5

        xs64 = [mx.array(x) for x in _make_np(1, 20, 1, 64, 16, seed=7)]
        with metal_ssm.override_config(disabled_ops=frozenset({"rwkv7"})):
            metal_ssm.reset_dispatch_telemetry()
            with metal_ssm.override_config(profile_dispatch=True):
                metal_ssm.ops.rwkv7(*xs64)
            paths = {key[5] for key in metal_ssm.get_dispatch_telemetry() if key[0] == "rwkv7"}
            assert paths == {"reference"}

    def test_validation(self) -> None:
        import mlx.core as mx

        xs = [mx.array(x) for x in _make_np(2, 8, 2, 64, 32)]
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv7(xs[0], xs[1][:, :4], *xs[2:])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv7(*xs, initial_state=mx.zeros((1, 2, 64, 32)))
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv7(*xs, cu_seqlens=mx.array([0, 8], dtype=mx.int32))


@pytest.mark.requires_torch_mps
class TestRWKV7Torch:
    @pytest.mark.parametrize(("batch", "seq_len", "heads", "k_dim", "v_dim", "cu"), _CASES)
    def test_forward_and_grads_match_reference(
        self, batch: int, seq_len: int, heads: int, k_dim: int, v_dim: int, cu: list[int] | None
    ) -> None:
        import torch

        xs_np = _make_np(batch, seq_len, heads, k_dim, v_dim)
        n_states = batch if cu is None else len(cu) - 1
        s0_np = np.random.default_rng(1).standard_normal((n_states, heads, k_dim, v_dim)) * 0.3
        s0_np = s0_np.astype(np.float32)
        y_np, fin_np = _np_rwkv7(*xs_np, scale=0.7, initial_state=s0_np, cu_seqlens=cu)
        cu_t = torch.tensor(cu, dtype=torch.int32, device="mps") if cu is not None else None
        wy = torch.from_numpy(_loss_weights(y_np.shape)).to("mps")

        def _run(fn: Any) -> list[Any]:
            leaves = [torch.from_numpy(x).to("mps").requires_grad_() for x in [*xs_np, s0_np]]
            yy, ff = fn(
                *leaves[:6],
                scale=0.7,
                initial_state=leaves[6],
                return_final_state=True,
                cu_seqlens=cu_t,
            )
            ((yy * wy).sum() + (ff * 0.3).sum()).backward()
            return [yy.detach(), ff.detach()] + [leaf.grad for leaf in leaves]

        out_k = _run(metal_ssm.ops.rwkv7)
        out_r = _run(ref_rwkv7)
        assert _rel(out_k[0].cpu(), y_np) < 1e-5
        assert _rel(out_k[1].cpu(), fin_np) < 1e-5
        for gk, gr in zip(out_k[2:], out_r[2:], strict=True):
            assert _rel(gk.cpu(), gr.cpu().double().numpy()) < 1e-5

    def test_checkpoints_saved_only_for_training(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import torch

        from metal_ssm.torch_backend import dispatch as torch_dispatch

        calls: list[bool] = []
        run_fwd = torch_dispatch._run_torch_rwkv7_fwd

        def spy(*args: Any, save_ckpt: bool, **kwargs: Any) -> Any:
            calls.append(save_ckpt)
            return run_fwd(*args, save_ckpt=save_ckpt, **kwargs)

        monkeypatch.setattr(torch_dispatch, "_run_torch_rwkv7_fwd", spy)
        xs = [torch.from_numpy(x).to("mps") for x in _make_np(1, 130, 2, 64, 32, seed=5)]
        metal_ssm.ops.rwkv7(*xs)
        with torch.no_grad():
            metal_ssm.ops.rwkv7(*[x.requires_grad_() for x in xs])
        assert calls == [False, False]
        metal_ssm.ops.rwkv7(*xs).sum().backward()
        assert calls == [False, False, True]  # forward saved them; backward did not rerun

    @pytest.mark.parametrize(
        ("batch", "seq_len", "k_dim", "v_dim", "cu"),
        [
            (2, 150, 64, 64, None),
            (1, 200, 128, 64, None),
            (1, 130, 64, 128, None),
            (1, 260, 64, 64, [0, 5, 70, 70, 250]),
        ],
    )
    def test_chunked_backward_matches_recurrent(
        self,
        monkeypatch: pytest.MonkeyPatch,
        batch: int,
        seq_len: int,
        k_dim: int,
        v_dim: int,
        cu: list[int] | None,
    ) -> None:
        import torch

        from metal_ssm.torch_backend import dispatch as torch_dispatch

        xs_np = _make_np(batch, seq_len, 2, k_dim, v_dim, seed=11)
        n_states = batch if cu is None else len(cu) - 1
        s0_np = (
            np.random.default_rng(2).standard_normal((n_states, 2, k_dim, v_dim)).astype(np.float32)
            * 0.3
        )
        cu_t = torch.tensor(cu, dtype=torch.int32, device="mps") if cu is not None else None
        wy = torch.from_numpy(_loss_weights((batch, seq_len, 2, v_dim))).to("mps")
        monkeypatch.setattr(
            torch_dispatch,
            "_TORCH_RWKV7_CHUNK_BWD_DIMS",
            dict.fromkeys(("TIER_M1", "TIER_M2_M4", "TIER_M5"), (64, 128)),
        )
        calls: list[int] = []
        chunk_bwd = torch_dispatch._run_torch_rwkv7_chunk_bwd

        def spy(*args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return chunk_bwd(*args, **kwargs)

        monkeypatch.setattr(torch_dispatch, "_run_torch_rwkv7_chunk_bwd", spy)

        def grads(chunked: bool) -> list[Any]:
            monkeypatch.setattr(torch_dispatch, "_TORCH_RWKV7_CHUNKED", chunked)
            ps = [torch.from_numpy(x).to("mps").requires_grad_() for x in [*xs_np, s0_np]]
            # fp32-exact tensor ops so the chunked form can be held to 1e-5.
            with metal_ssm.override_config(fp32_matmul_precision="highest"):
                y, fin = metal_ssm.ops.rwkv7(
                    *ps[:6],
                    scale=0.8,
                    initial_state=ps[6],
                    return_final_state=True,
                    cu_seqlens=cu_t,
                )
                ((y * wy).sum() + (fin * 0.3).sum()).backward()
            return [p.grad.cpu().numpy() for p in ps]

        g_rec = grads(False)
        assert not calls
        g_chunk = grads(True)
        assert calls
        for gc, gr in zip(g_chunk, g_rec, strict=True):
            assert _rel(gc, gr) < 1e-5

    def test_chunk_backward_routing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import torch

        from metal_ssm.torch_backend import dispatch as torch_dispatch

        use = torch_dispatch._torch_rwkv7_use_chunk_bwd
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            assert use("TIER_M5", dt, 64, 128, 4)
            assert use("TIER_M1", dt, 128, 128, 1)
            assert not use("TIER_M1", dt, 64, 64, 1)  # slow to compile, no faster
            assert not use("TIER_M2_M4", dt, 64, 64, 1)  # unmeasured: recurrent backward
        assert not use("TIER_M1", torch.float32, 32, 64, 1)
        assert not use("TIER_M5", torch.float32, 64, 64, 0)
        monkeypatch.setattr(torch_dispatch, "_TORCH_RWKV7_CHUNKED", False)
        assert not use("TIER_M1", torch.float32, 128, 128, 1)

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
    @pytest.mark.parametrize(("k_dim", "cu"), [(64, None), (128, [0, 70, 70, 200])])
    def test_half_precision_chunked_backward_matches_recurrent(
        self, monkeypatch: pytest.MonkeyPatch, dtype_name: str, k_dim: int, cu: list[int] | None
    ) -> None:
        import torch

        from metal_ssm.torch_backend import dispatch as torch_dispatch

        dt = getattr(torch, dtype_name)
        batch, seq_len = (2, 150) if cu is None else (1, 200)
        xs_np = _make_np(batch, seq_len, 2, k_dim, 64, seed=21)
        cu_t = torch.tensor(cu, dtype=torch.int32, device="mps") if cu is not None else None
        wy = torch.from_numpy(_loss_weights((batch, seq_len, 2, 64))).to("mps")
        monkeypatch.setattr(
            torch_dispatch,
            "_TORCH_RWKV7_CHUNK_BWD_DIMS",
            dict.fromkeys(("TIER_M1", "TIER_M2_M4", "TIER_M5"), (64, 128)),
        )
        calls: list[int] = []
        chunk_bwd = torch_dispatch._run_torch_rwkv7_chunk_bwd

        def spy(*args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return chunk_bwd(*args, **kwargs)

        monkeypatch.setattr(torch_dispatch, "_run_torch_rwkv7_chunk_bwd", spy)

        def grads(chunked: bool) -> list[Any]:
            monkeypatch.setattr(torch_dispatch, "_TORCH_RWKV7_CHUNKED", chunked)
            ps = [torch.from_numpy(x).to("mps", dt).requires_grad_() for x in xs_np]
            (metal_ssm.ops.rwkv7(*ps, cu_seqlens=cu_t).float() * wy).sum().backward()
            assert all(p.grad.dtype == dt for p in ps)
            return [p.grad.float().cpu().numpy() for p in ps]

        g_rec = grads(False)
        assert not calls
        g_chunk = grads(True)
        assert calls
        tol = _half_chunk_bwd_tol(dtype_name)
        for gc, gr in zip(g_chunk, g_rec, strict=True):
            assert _rel(gc, gr) < tol

    def test_chunked_backward_falls_back_on_extreme_decay(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import torch

        from metal_ssm.torch_backend import dispatch as torch_dispatch

        xs_np = _make_np(1, 192, 2, 64, 64, seed=12)
        xs_np[1] = np.full_like(xs_np[1], -3.0)  # 64 * -3 = -192 per chunk: 1/gamma overflows
        xs_np[1][:, :64] = -0.1
        wy = torch.from_numpy(_loss_weights((1, 192, 2, 64))).to("mps")
        monkeypatch.setattr(
            torch_dispatch,
            "_TORCH_RWKV7_CHUNK_BWD_DIMS",
            dict.fromkeys(("TIER_M1", "TIER_M2_M4", "TIER_M5"), (64, 128)),
        )
        monkeypatch.setattr(
            torch_dispatch,
            "_run_torch_rwkv7_chunk_bwd",
            lambda *a, **k: pytest.fail("chunked backward used on unsafe decay"),
        )
        grads = []
        for chunked in (False, True):
            monkeypatch.setattr(torch_dispatch, "_TORCH_RWKV7_CHUNKED", chunked)
            xs = [torch.from_numpy(x).to("mps").requires_grad_() for x in xs_np]
            (metal_ssm.ops.rwkv7(*xs) * wy).sum().backward()
            grads.append([x.grad.cpu().numpy() for x in xs])
        for gc, gr in zip(*grads, strict=True):
            assert np.isfinite(gc).all()
            assert _rel(gc, gr) < 1e-6

    def test_backward_recomputes_missing_checkpoints(self) -> None:
        import torch

        from metal_ssm.torch_backend import dispatch as torch_dispatch

        xs_np = _make_np(2, 130, 2, 64, 32, seed=6)
        grads = []
        for save_ckpt in (True, False):
            xs = [torch.from_numpy(x).to("mps").requires_grad_() for x in xs_np]
            y, fin, _ckpt = torch_dispatch._rwkv7_fwd_op(*xs, None, None, 2, 0.5, save_ckpt)
            (y.sum() + fin.sum()).backward()
            grads.append([x.grad.cpu() for x in xs])
        for g_saved, g_recomputed in zip(*grads, strict=True):
            assert torch.equal(g_saved, g_recomputed)

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
    def test_half_precision_io(self, dtype_name: str) -> None:
        import torch

        dt = getattr(torch, dtype_name)
        xs_np = _make_np(2, 96, 2, 64, 64, seed=3)
        y_np, fin_np = _np_rwkv7(*xs_np, scale=1.0, initial_state=None, cu_seqlens=None)
        y, fin = metal_ssm.ops.rwkv7(
            *[torch.from_numpy(x).to("mps", dt) for x in xs_np], return_final_state=True
        )
        assert y.dtype == dt and fin.dtype == torch.float32
        tol = 2e-2 if dtype_name == "bfloat16" else 3e-3
        assert _rel(y.float().cpu(), y_np) < tol
        assert _rel(fin.cpu(), fin_np) < tol
