"""``metal_ssm.ops.linear``: the dense layer, and its tensor-op (TF32) route on M5."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest

import metal_ssm
from metal_ssm.exceptions import InvalidInputLayoutError


def _data(shape: tuple[int, ...], in_dim: int, out_dim: int, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {
        "x": rng.standard_normal((*shape, in_dim)).astype(np.float32),
        "weight": (rng.standard_normal((out_dim, in_dim)) / in_dim**0.5).astype(np.float32),
        "bias": rng.standard_normal((out_dim,)).astype(np.float32),
    }


def _f64(d: dict[str, Any], bias: bool = True) -> Any:
    y = d["x"].astype(np.float64) @ d["weight"].astype(np.float64).T
    return y + d["bias"].astype(np.float64) if bias else y


def _err(got: Any, want: Any) -> float:
    return float(np.linalg.norm(np.asarray(got, dtype=np.float64) - want) / np.linalg.norm(want))


def _paths() -> set[str]:
    return {key[5] for key in metal_ssm.get_dispatch_telemetry() if key[0] == "linear"}


@pytest.mark.requires_torch_mps
class TestTorchLinear:
    @staticmethod
    def _dispatch() -> Any:
        return importlib.import_module("metal_ssm.torch_backend.dispatch")

    def _tc(self) -> bool:
        module = self._dispatch()
        with metal_ssm.override_config(fp32_matmul_precision="high"):
            _, tier = module.resolve_tier("torch", metal_ssm.get_config())
            return tier in module._TORCH_LINEAR_TC_TIERS and module._linear_tc_verify()

    def _run(self, d: dict[str, Any], bias: bool = True, **cfg: Any) -> tuple[Any, set[str]]:
        import torch

        t = {n: torch.tensor(a, device="mps") for n, a in d.items()}
        metal_ssm.reset_dispatch_telemetry()
        with torch.no_grad(), metal_ssm.override_config(profile_dispatch=True, **cfg):
            y = metal_ssm.ops.linear(t["x"], t["weight"], t["bias"] if bias else None)
        return y.cpu().numpy(), _paths()

    def test_default_precision_is_the_framework_product(self) -> None:
        import torch

        d = _data((2, 300), 256, 1536)
        got, paths = self._run(d)
        assert paths == {"framework"}
        t = {n: torch.tensor(a, device="mps") for n, a in d.items()}
        want = torch.nn.functional.linear(t["x"], t["weight"], t["bias"]).cpu().numpy()
        assert np.array_equal(got, want)
        assert got.shape == (2, 300, 1536)
        assert _err(got, _f64(d)) < 1e-5

    @pytest.mark.parametrize(
        ("shape", "in_dim", "out_dim", "bias"),
        [
            ((1, 600), 256, 1536, True),  # whole tiles and a partial one in both directions
            ((2, 3, 97), 1024, 1000, False),  # leading dimensions, O not a multiple of 32
            ((191,), 4096, 129, True),  # one row short of a tile, one column over
            ((193,), 2048, 255, False),
            ((2100,), 496, 130, True),  # two row blocks; I a multiple of 16 only
            ((16,), 4096, 4096, True),  # the fewest rows that take this route
        ],
    )
    def test_high_precision_runs_on_tensor_ops(
        self, shape: tuple[int, ...], in_dim: int, out_dim: int, bias: bool
    ) -> None:
        if not self._tc():
            pytest.skip("needs Metal 4 tensor ops (M5)")
        d = _data(shape, in_dim, out_dim)
        got, paths = self._run(d, bias=bias, fp32_matmul_precision="high")
        assert paths == {"tensor_ops"}
        assert got.shape == (*shape, out_dim)
        assert np.isfinite(got).all()
        # TF32 products, fp32 accumulation
        assert 1e-6 < _err(got, _f64(d, bias)) < 3e-3

    def test_high_precision_layouts(self) -> None:
        """Non-contiguous inputs and a weight view give the same result as contiguous ones."""
        import torch

        if not self._tc():
            pytest.skip("needs Metal 4 tensor ops (M5)")
        d = _data((300,), 256, 1536)
        x = torch.tensor(d["x"].T.copy(), device="mps").T
        w = torch.tensor(d["weight"].T.copy(), device="mps").T
        b = torch.tensor(np.stack([d["bias"], d["bias"]], 1).copy(), device="mps")[:, 0]
        assert not x.is_contiguous() and not w.is_contiguous() and not b.is_contiguous()
        metal_ssm.reset_dispatch_telemetry()
        with (
            torch.no_grad(),
            metal_ssm.override_config(profile_dispatch=True, fp32_matmul_precision="high"),
        ):
            got = metal_ssm.ops.linear(x, w, b).cpu().numpy()
        assert _paths() == {"tensor_ops"}
        want, _ = self._run(d, fp32_matmul_precision="high")
        assert np.array_equal(got, want)

    def test_high_precision_fallbacks(self) -> None:
        """Small or oddly shaped layers, other dtypes and training stay on PyTorch."""
        import torch

        for shape, in_dim, out_dim in (
            ((8,), 4096, 4096),  # few rows (a decode step)
            ((300,), 250, 1536),  # I not a multiple of 16
            ((300,), 4096, 8),  # a gate projection
            ((32,), 64, 64),  # too little work
        ):
            d = _data(shape, in_dim, out_dim)
            got, paths = self._run(d, fp32_matmul_precision="high")
            assert paths == {"framework"}, (shape, in_dim, out_dim)
            assert _err(got, _f64(d)) < 1e-5

        d = _data((300,), 256, 1536)
        t = {n: torch.tensor(a, device="mps", dtype=torch.bfloat16) for n, a in d.items()}
        metal_ssm.reset_dispatch_telemetry()
        with (
            torch.no_grad(),
            metal_ssm.override_config(profile_dispatch=True, fp32_matmul_precision="high"),
        ):
            y = metal_ssm.ops.linear(t["x"], t["weight"], t["bias"])
        assert _paths() == {"framework"} and y.dtype == torch.bfloat16

        t = {n: torch.tensor(a, device="mps", requires_grad=True) for n, a in d.items()}
        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(profile_dispatch=True, fp32_matmul_precision="high"):
            y = metal_ssm.ops.linear(t["x"], t["weight"], t["bias"])
            assert _paths() == {"framework"}
            y.square().sum().backward()
            # the same tensors under no_grad need no gradient
            if self._tc():
                metal_ssm.reset_dispatch_telemetry()
                with torch.no_grad():
                    metal_ssm.ops.linear(t["x"], t["weight"], t["bias"])
                assert _paths() == {"tensor_ops"}
        y64 = _f64(d)
        assert _err(t["x"].grad.cpu().numpy(), 2 * y64 @ d["weight"].astype(np.float64)) < 1e-4
        assert _err(t["weight"].grad.cpu().numpy(), 2 * y64.T @ d["x"].astype(np.float64)) < 1e-4
        assert _err(t["bias"].grad.cpu().numpy(), 2 * y64.sum(0)) < 1e-4

    def test_disabled_op_and_lower_tiers(self) -> None:
        d = _data((300,), 256, 1536)
        got, paths = self._run(d, fp32_matmul_precision="high", disabled_ops={"linear"})
        assert paths == {"reference"}
        assert _err(got, _f64(d)) < 1e-5
        got, paths = self._run(d, fp32_matmul_precision="high", force_tier="TIER_M1")
        assert paths == {"framework"}
        assert _err(got, _f64(d)) < 1e-5

    def test_failed_self_check_keeps_the_framework(self, monkeypatch: pytest.MonkeyPatch) -> None:
        module = self._dispatch()
        monkeypatch.setattr(module, "_linear_tc_verified", False)
        d = _data((300,), 256, 1536)
        got, paths = self._run(d, fp32_matmul_precision="high")
        assert paths == {"framework"}
        assert _err(got, _f64(d)) < 1e-5

    def test_frozen_cache_is_not_a_failed_self_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from metal_ssm import shader_cache
        from metal_ssm.exceptions import ShaderCacheFrozenError

        if not self._tc():
            pytest.skip("needs Metal 4 tensor ops (M5)")
        module = self._dispatch()
        monkeypatch.setattr(module, "_linear_tc_verified", None)
        shader_cache.clear_shader_cache()
        d = _data((300,), 256, 1536)
        with pytest.raises(ShaderCacheFrozenError):
            self._run(d, fp32_matmul_precision="high", freeze_cache=True)
        assert module._linear_tc_verified is None
        _, paths = self._run(d, fp32_matmul_precision="high")
        assert paths == {"tensor_ops"}

    def test_invalid_inputs(self) -> None:
        import torch

        x = torch.zeros((4, 32), device="mps")
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.linear(x, torch.zeros((8, 16), device="mps"))
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.linear(x, torch.zeros((8, 32, 1), device="mps"))
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.linear(
                x, torch.zeros((8, 32), device="mps"), torch.zeros((7,), device="mps")
            )


@pytest.mark.requires_mlx
class TestMlxLinear:
    @pytest.mark.parametrize("precision", ["highest", "high"])
    def test_matches_float64(self, precision: str) -> None:
        import mlx.core as mx

        d = _data((2, 300), 256, 1536)
        t = {n: mx.array(a) for n, a in d.items()}
        with metal_ssm.override_config(fp32_matmul_precision=precision):
            y = metal_ssm.ops.linear(t["x"], t["weight"], t["bias"])
            y_nobias = metal_ssm.ops.linear(t["x"], t["weight"])
            mx.eval(y, y_nobias)
        assert y.shape == (2, 300, 1536) and y.dtype == mx.float32
        # "high" lets MLX use its TF32 matmul where the GPU has one
        tol = 1e-5 if precision == "highest" else 3e-3
        assert _err(np.array(y), _f64(d)) < tol
        assert _err(np.array(y_nobias), _f64(d, bias=False)) < tol

    def test_gradient_and_disabled_op(self) -> None:
        import mlx.core as mx

        d = _data((40,), 64, 96)
        t = {n: mx.array(a) for n, a in d.items()}

        def loss(x: Any, w: Any, b: Any) -> Any:
            return metal_ssm.ops.linear(x, w, b).square().sum()

        gx, gw, gb = mx.grad(loss, argnums=(0, 1, 2))(t["x"], t["weight"], t["bias"])
        y64 = _f64(d)
        assert _err(np.array(gx), 2 * y64 @ d["weight"].astype(np.float64)) < 1e-4
        assert _err(np.array(gw), 2 * y64.T @ d["x"].astype(np.float64)) < 1e-4
        assert _err(np.array(gb), 2 * y64.sum(0)) < 1e-4

        metal_ssm.reset_dispatch_telemetry()
        with metal_ssm.override_config(profile_dispatch=True, disabled_ops={"linear"}):
            y = metal_ssm.ops.linear(t["x"], t["weight"], t["bias"])
            mx.eval(y)
        assert _paths() == {"reference"}
        # MLX's own fp32 matmul, which is TF32 on GPUs with tensor ops
        assert _err(np.array(y), y64) < 3e-3
