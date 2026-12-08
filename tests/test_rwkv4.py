from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import metal_ssm
from metal_ssm.exceptions import InvalidInputLayoutError
from metal_ssm.reference import ref_rwkv4


def _np_wkv(
    td: np.ndarray, tf: np.ndarray, k: np.ndarray, v: np.ndarray, s0: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Independent float64 RWKV-4 recurrence on the true (unscaled) A, B states.

    Returns ``y`` and the true final ``(A, B)`` stacked as ``(Bt, 2, C)``.
    """
    w = -np.exp(td.astype(np.float64))
    u = tf.astype(np.float64)
    k, v = k.astype(np.float64), v.astype(np.float64)
    batch, seq_len, channels = k.shape
    if s0 is None:
        A = np.zeros((batch, channels))
        B = np.zeros((batch, channels))
    else:
        A = s0[:, 0] * np.exp(s0[:, 2].astype(np.float64))
        B = s0[:, 1] * np.exp(s0[:, 2].astype(np.float64))
    y = np.zeros_like(k)
    for t in range(seq_len):
        eu = np.exp(u + k[:, t])
        y[:, t] = (A + eu * v[:, t]) / (B + eu)
        ek = np.exp(k[:, t])
        A = np.exp(w) * A + ek * v[:, t]
        B = np.exp(w) * B + ek
    return y, np.stack([A, B], 1)


def _make(batch: int, seq_len: int, channels: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = np.float32
    return {
        "td": (rng.standard_normal(channels) * 0.5).astype(f),
        "tf": (rng.standard_normal(channels) * 0.5).astype(f),
        "k": (rng.standard_normal((batch, seq_len, channels)) * 2).astype(f),
        "v": rng.standard_normal((batch, seq_len, channels)).astype(f),
        "s0": np.stack(
            [
                rng.standard_normal((batch, channels)),
                rng.random((batch, channels)) + 0.5,
                rng.standard_normal((batch, channels)),
            ],
            1,
        ).astype(f),
    }


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


def _grad_np(t: Any) -> np.ndarray:
    """A float64 reference leaf's gradient; ``None`` (input unused, e.g. ``time_decay``
    with a single token) counts as zero."""
    return t.grad.numpy() if t.grad is not None else np.zeros(tuple(t.shape))


def _true_state(s: np.ndarray) -> np.ndarray:
    """(num, den, max) -> true (A, B)."""
    s = s.astype(np.float64)
    return np.stack([s[:, 0] * np.exp(s[:, 2]), s[:, 1] * np.exp(s[:, 2])], 1)


# (batch, seq_len, channels, with initial state): chunk boundaries (16), C not a multiple
# of the 256-thread group, a single token.
_CASES = [
    (2, 50, 40, False),
    (1, 37, 300, True),
    (2, 16, 8, True),
    (3, 1, 24, True),
]


@pytest.mark.requires_torch_mps
class TestRWKV4Torch:
    @pytest.mark.parametrize(("batch", "seq_len", "channels", "with_state"), _CASES)
    def test_forward_and_grads_match_reference(
        self, batch: int, seq_len: int, channels: int, with_state: bool
    ) -> None:
        import torch

        p = _make(batch, seq_len, channels)
        s0 = p["s0"] if with_state else None
        names = ["td", "tf", "k", "v"]
        dev = {n: torch.tensor(p[n], device="mps", requires_grad=True) for n in names}
        ref = {n: torch.tensor(p[n], dtype=torch.float64, requires_grad=True) for n in names}
        y, fs = metal_ssm.ops.rwkv4(
            *(dev[n] for n in names),
            initial_state=torch.tensor(s0, device="mps") if s0 is not None else None,
            return_final_state=True,
        )
        y_np, st_np = _np_wkv(p["td"], p["tf"], p["k"], p["v"], s0)
        assert _rel(y.detach().cpu().numpy(), y_np) < 2e-5
        assert _rel(_true_state(fs.detach().cpu().numpy()), st_np) < 2e-5
        assert fs.dtype == torch.float32

        gy = np.random.default_rng(1).standard_normal(y_np.shape)
        (y * torch.tensor(gy, device="mps", dtype=torch.float32)).sum().backward()
        y_r = ref_rwkv4(
            *(ref[n] for n in names),
            initial_state=torch.tensor(s0, dtype=torch.float64) if s0 is not None else None,
        )
        (y_r * torch.tensor(gy)).sum().backward()
        for n in names:
            g = dev[n].grad
            assert g is not None, n
            assert np.abs(g.cpu().numpy() - _grad_np(ref[n])).max() <= 5e-5 * max(
                np.abs(_grad_np(ref[n])).max(), 1.0
            ), n

    def test_large_keys_stay_finite(self) -> None:
        """Keys far beyond fp32 exp range exercise the max-tracked state and adjoint."""
        import torch

        p = _make(2, 60, 32)
        p["k"][0, 3] += 150.0
        p["k"][1, 40:] -= 120.0
        names = ["td", "tf", "k", "v"]
        dev = {n: torch.tensor(p[n], device="mps", requires_grad=True) for n in names}
        ref = {n: torch.tensor(p[n], dtype=torch.float64, requires_grad=True) for n in names}
        y = metal_ssm.ops.rwkv4(*(dev[n] for n in names))
        y_r = ref_rwkv4(*(ref[n] for n in names))
        assert _rel(y.detach().cpu().numpy(), y_r.detach().numpy()) < 2e-5
        y.sum().backward()
        y_r.sum().backward()
        for n in names:
            g, g_ref = dev[n].grad, ref[n].grad
            assert g is not None and g_ref is not None
            assert bool(torch.isfinite(g).all()), n
            assert _rel(g.cpu().numpy(), g_ref.numpy()) < 5e-5, n

    def test_chunked_calls_carry_state(self) -> None:
        import torch

        p = _make(2, 70, 48)
        q = {n: torch.tensor(p[n], device="mps") for n in ("td", "tf", "k", "v")}
        y_full, s_full = metal_ssm.ops.rwkv4(
            q["td"], q["tf"], q["k"], q["v"], return_final_state=True
        )
        y1, s1 = metal_ssm.ops.rwkv4(
            q["td"], q["tf"], q["k"][:, :33], q["v"][:, :33], return_final_state=True
        )
        y2, s2 = metal_ssm.ops.rwkv4(
            q["td"],
            q["tf"],
            q["k"][:, 33:],
            q["v"][:, 33:],
            initial_state=s1,
            return_final_state=True,
        )
        torch.testing.assert_close(torch.cat([y1, y2], 1), y_full, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s2, s_full, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
    def test_half_precision_io(self, dtype_name: str) -> None:
        import torch

        dtype = getattr(torch, dtype_name)
        p = _make(2, 40, 64)
        k = torch.tensor(p["k"], device="mps").to(dtype)
        v = torch.tensor(p["v"], device="mps").to(dtype)
        y = metal_ssm.ops.rwkv4(
            torch.tensor(p["td"], device="mps"), torch.tensor(p["tf"], device="mps"), k, v
        )
        assert y.dtype == dtype
        y_np, _ = _np_wkv(p["td"], p["tf"], k.float().cpu().numpy(), v.float().cpu().numpy(), None)
        assert _rel(y.float().cpu().numpy(), y_np) < 1e-2

    def test_disabled_op_uses_reference(self) -> None:
        import torch

        p = _make(1, 20, 16)
        q = {n: torch.tensor(p[n], device="mps") for n in ("td", "tf", "k", "v")}
        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(disabled_ops=("rwkv4",), profile_dispatch=True):
            y = metal_ssm.ops.rwkv4(q["td"], q["tf"], q["k"], q["v"])
        paths = {key[5] for key in metal_ssm.get_dispatch_telemetry() if key[0] == "rwkv4"}
        assert paths == {"reference"}
        y_np, _ = _np_wkv(p["td"], p["tf"], p["k"], p["v"], None)
        assert _rel(y.cpu().numpy(), y_np) < 2e-5

    def test_validation(self) -> None:
        import torch

        k = torch.zeros((1, 4, 8), device="mps")
        c8 = torch.zeros((8,), device="mps")
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv4(c8, c8, k, k[:, :3])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv4(c8[:4], c8, k, k)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv4(c8, c8, k, k, initial_state=torch.zeros((1, 2, 8), device="mps"))
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rwkv4(c8, c8, k, k.half())


@pytest.mark.requires_mlx
class TestRWKV4MLX:
    @pytest.mark.parametrize(("batch", "seq_len", "channels", "with_state"), _CASES)
    def test_forward_and_grads_match_reference(
        self, batch: int, seq_len: int, channels: int, with_state: bool
    ) -> None:
        import mlx.core as mx
        import torch

        p = _make(batch, seq_len, channels)
        s0 = p["s0"] if with_state else None
        names = ["td", "tf", "k", "v"]
        y_np, st_np = _np_wkv(p["td"], p["tf"], p["k"], p["v"], s0)
        gy = np.random.default_rng(1).standard_normal(y_np.shape).astype(np.float32)

        def loss(*args: Any) -> Any:
            y, fs = metal_ssm.ops.rwkv4(
                *args,
                initial_state=mx.array(s0) if s0 is not None else None,
                return_final_state=True,
            )
            return (y * mx.array(gy)).sum(), y, fs

        args = [mx.array(p[n]) for n in names]
        _, y, fs = loss(*args)
        grads = mx.grad(lambda *a: loss(*a)[0], argnums=[0, 1, 2, 3])(*args)
        assert _rel(np.array(y), y_np) < 1e-4
        assert _rel(_true_state(np.array(fs)), st_np) < 1e-4

        ref = {n: torch.tensor(p[n], dtype=torch.float64, requires_grad=True) for n in names}
        y_r = ref_rwkv4(
            *(ref[n] for n in names),
            initial_state=torch.tensor(s0, dtype=torch.float64) if s0 is not None else None,
        )
        (y_r * torch.tensor(gy, dtype=torch.float64)).sum().backward()
        for n, g in zip(names, grads, strict=True):
            g_ref = _grad_np(ref[n])
            assert np.abs(np.array(g) - g_ref).max() <= 2e-4 * max(np.abs(g_ref).max(), 1.0), n

    def test_bfloat16_io(self) -> None:
        import mlx.core as mx

        p = _make(2, 40, 64)
        k = mx.array(p["k"]).astype(mx.bfloat16)
        v = mx.array(p["v"]).astype(mx.bfloat16)
        y = metal_ssm.ops.rwkv4(mx.array(p["td"]), mx.array(p["tf"]), k, v)
        assert y.dtype == mx.bfloat16
        y_np, _ = _np_wkv(
            p["td"], p["tf"], np.array(k.astype(mx.float32)), np.array(v.astype(mx.float32)), None
        )
        assert _rel(np.array(y.astype(mx.float32)), y_np) < 1e-2
