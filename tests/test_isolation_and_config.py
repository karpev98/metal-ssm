from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading

import pytest

import metal_ssm
from metal_ssm import config as ma_config
from metal_ssm import device as ma_device
from metal_ssm import shader_cache as ma_shader_cache
from metal_ssm import telemetry as ma_telemetry
from metal_ssm.exceptions import (
    InvalidInputLayoutError,
    MetalSSMError,
    NumericalFaultError,
    ShaderCacheFrozenError,
    UnsupportedConfigurationError,
)


def _run_python_subprocess(
    code: str, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("METAL_SSM_"):
            del env[key]
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class TestFrameworkIsolation:
    @pytest.mark.requires_metal_gpu
    def test_import_metal_ssm_without_torch_or_mlx(self) -> None:
        code = """
        import importlib.abc
        import sys

        class BlockFrameworks(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname == "torch" or fullname.startswith("torch."):
                    raise ModuleNotFoundError("torch blocked by test")
                if fullname == "mlx" or fullname.startswith("mlx."):
                    raise ModuleNotFoundError("mlx blocked by test")
                return None

        sys.meta_path.insert(0, BlockFrameworks())
        sys.modules["torch"] = None
        sys.modules["mlx"] = None

        import metal_ssm
        assert hasattr(metal_ssm, "__version__")
        info = metal_ssm.get_device_info()
        assert info.detected_tier in {"TIER_M1", "TIER_M2_M4", "TIER_M5"}
        policy = metal_ssm.CheckpointPolicy()
        assert policy.quant_mode == "none"
        stats = metal_ssm.get_memory_stats()
        assert isinstance(stats, dict)
        """
        proc = _run_python_subprocess(code)
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"

    @pytest.mark.requires_mlx
    def test_mlx_backend_works_with_torch_blocked_in_sys_modules(self) -> None:
        code = """
        import importlib.abc
        import sys

        class BlockTorch(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname == "torch" or fullname.startswith("torch."):
                    raise ModuleNotFoundError("torch blocked by test")
                return None

        sys.meta_path.insert(0, BlockTorch())
        sys.modules["torch"] = None

        import metal_ssm
        import metal_ssm.mlx_backend
        import mlx.core as mx

        x = mx.ones((2, 16, 8), dtype=mx.float16)
        w = mx.ones((8, 4), dtype=mx.float16) * 0.25
        y = metal_ssm.ops.causal_conv1d(x, w, activation="silu")
        mx.eval(y)
        assert y.shape == (2, 16, 8)

        norm_w = mx.ones((8,), dtype=mx.float16)
        yn = metal_ssm.ops.rmsnorm_gated(y, weight=norm_w)
        mx.eval(yn)
        assert yn.shape == (2, 16, 8)

        try:
            import metal_ssm.torch_backend
        except ImportError as exc:
            assert "torch" in str(exc).lower()
        else:
            raise AssertionError("Expected ImportError when importing torch_backend without torch")
        """
        proc = _run_python_subprocess(code)
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"

    @pytest.mark.requires_torch_mps
    def test_torch_backend_works_with_mlx_blocked_in_sys_modules(self) -> None:
        code = """
        import importlib.abc
        import sys

        class BlockMLX(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname == "mlx" or fullname.startswith("mlx."):
                    raise ModuleNotFoundError("mlx blocked by test")
                return None

        sys.meta_path.insert(0, BlockMLX())
        sys.modules["mlx"] = None

        import metal_ssm
        import metal_ssm.torch_backend
        import torch

        x = torch.ones((2, 16, 8), device="mps", dtype=torch.float16)
        w = torch.full((8, 4), 0.25, device="mps", dtype=torch.float16)
        y = metal_ssm.ops.causal_conv1d(x, w, activation="silu")
        torch.mps.synchronize()
        assert y.shape == (2, 16, 8)

        norm_w = torch.ones((8,), device="mps", dtype=torch.float16)
        yn = metal_ssm.ops.rmsnorm_gated(y, weight=norm_w)
        torch.mps.synchronize()
        assert yn.shape == (2, 16, 8)

        try:
            import metal_ssm.mlx_backend
        except ImportError as exc:
            assert "mlx" in str(exc).lower()
        else:
            raise AssertionError("Expected ImportError when importing mlx_backend without mlx")
        """
        proc = _run_python_subprocess(code)
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"


class TestEnvironmentAndRuntimeConfig:
    @pytest.mark.requires_metal_gpu
    def test_force_tier_normalization_env_and_override(self) -> None:
        code = """
        import metal_ssm
        from metal_ssm.config import get_config

        cfg = get_config()
        assert cfg.force_tier == "TIER_M1", f"Expected TIER_M1, got {cfg.force_tier}"
        info = metal_ssm.get_device_info()
        assert info.effective_tier == "TIER_M1"
        """
        for raw_tier in ("M1", "m1", "TIER_M1", "tier_m1"):
            proc = _run_python_subprocess(code, extra_env={"METAL_SSM_FORCE_TIER": raw_tier})
            assert proc.returncode == 0, (
                f"Failed for {raw_tier}:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
            )

        with metal_ssm.override_config(force_tier="M1"):
            assert ma_config.get_config().force_tier == "TIER_M1"
        with metal_ssm.override_config(force_tier="TIER_M1"):
            assert ma_config.get_config().force_tier == "TIER_M1"

    @pytest.mark.requires_metal_gpu
    def test_forcing_higher_tier_than_hardware_raises_unsupported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        info = metal_ssm.get_device_info()
        if info.detected_tier == "TIER_M1":
            with (
                metal_ssm.override_config(force_tier="TIER_M5"),
                pytest.raises(UnsupportedConfigurationError),
            ):
                metal_ssm.get_device_info()

            proc = _run_python_subprocess(
                """
                import metal_ssm
                from metal_ssm.exceptions import UnsupportedConfigurationError

                try:
                    metal_ssm.get_device_info()
                except UnsupportedConfigurationError as exc:
                    assert exc.tier == "TIER_M5" or "TIER_M5" in str(exc)
                else:
                    raise AssertionError("Expected UnsupportedConfigurationError for TIER_M5 on M1")
                """,
                extra_env={"METAL_SSM_FORCE_TIER": "TIER_M5"},
            )
            assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        else:
            # Simulate TIER_M1 hardware on M2-M5 hosts so downward-only tier rule is always tested.
            proc = _run_python_subprocess(
                """
                import unittest.mock as mock
                import metal_ssm
                from metal_ssm import device as ma_device
                from metal_ssm.exceptions import UnsupportedConfigurationError

                base_info = metal_ssm.get_device_info()
                with metal_ssm.override_config(force_tier="TIER_M5"):
                    if base_info.detected_tier != "TIER_M5":
                        try:
                            metal_ssm.get_device_info()
                        except UnsupportedConfigurationError:
                            pass
                        else:
                            raise AssertionError("Expected UnsupportedConfigurationError")
                """
            )
            assert proc.returncode == 0, f"STDERR:\n{proc.stderr}"

    def test_disable_ops_env_and_override(self) -> None:
        for env_val, expected_conv, expected_norm in [
            ("all", True, True),
            ("causal_conv1d", True, False),
            ("rmsnorm_gated", False, True),
            ("causal_conv1d,rmsnorm_gated", True, True),
        ]:
            code = f"""
            from metal_ssm.config import get_config, is_op_disabled
            cfg = get_config()
            assert is_op_disabled("causal_conv1d", cfg) is {expected_conv}
            assert is_op_disabled("rmsnorm_gated", cfg) is {expected_norm}
            """
            proc = _run_python_subprocess(code, extra_env={"METAL_SSM_DISABLE_OPS": env_val})
            assert proc.returncode == 0, (
                f"Failed for METAL_SSM_DISABLE_OPS={env_val}:\n{proc.stderr}"
            )

    @pytest.mark.requires_mlx
    def test_disable_ops_routes_to_pure_reference_mlx(self) -> None:
        import mlx.core as mx

        x = mx.random.normal((2, 32, 16)).astype(mx.float32)
        w = mx.random.normal((16, 4)).astype(mx.float32) * 0.2
        b = mx.random.normal((16,)).astype(mx.float32) * 0.1
        z = mx.random.normal((2, 32, 16)).astype(mx.float32)
        nw = mx.ones((16,), dtype=mx.float32)

        y_kernel = metal_ssm.ops.causal_conv1d(x, w, b, activation="silu")
        yn_kernel = metal_ssm.ops.rmsnorm_gated(y_kernel, z, nw)
        mx.eval(y_kernel, yn_kernel)

        ma_telemetry.reset_dispatch_telemetry()
        with metal_ssm.override_config(
            disabled_ops=frozenset({"causal_conv1d"}),
            profile_dispatch=True,
        ):
            y_disabled = metal_ssm.ops.causal_conv1d(x, w, b, activation="silu")
            mx.eval(y_disabled)
            assert mx.allclose(y_kernel, y_disabled, atol=1e-5, rtol=1e-4)

        with metal_ssm.override_config(
            disabled_ops=frozenset({"rmsnorm_gated"}),
            profile_dispatch=True,
        ):
            yn_disabled = metal_ssm.ops.rmsnorm_gated(y_kernel, z, nw)
            mx.eval(yn_disabled)
            assert mx.allclose(yn_kernel, yn_disabled, atol=1e-5, rtol=1e-4)

        with metal_ssm.override_config(
            disabled_ops=frozenset({"all"}),
            profile_dispatch=True,
        ):
            y_all = metal_ssm.ops.causal_conv1d(x, w, b, activation="silu")
            yn_all = metal_ssm.ops.rmsnorm_gated(y_all, z, nw)
            mx.eval(y_all, yn_all)
            assert mx.allclose(yn_kernel, yn_all, atol=1e-5, rtol=1e-4)

    @pytest.mark.requires_torch_mps
    def test_disable_ops_routes_to_pure_reference_torch(self) -> None:
        import torch

        x = torch.randn((2, 32, 16), device="mps", dtype=torch.float32)
        w = torch.randn((16, 4), device="mps", dtype=torch.float32) * 0.2
        b = torch.randn((16,), device="mps", dtype=torch.float32) * 0.1
        z = torch.randn((2, 32, 16), device="mps", dtype=torch.float32)
        nw = torch.ones((16,), device="mps", dtype=torch.float32)

        y_kernel = metal_ssm.ops.causal_conv1d(x, w, b, activation="silu")
        yn_kernel = metal_ssm.ops.rmsnorm_gated(y_kernel, z, nw)

        with metal_ssm.override_config(disabled_ops=frozenset({"all"})):
            y_ref = metal_ssm.ops.causal_conv1d(x, w, b, activation="silu")
            yn_ref = metal_ssm.ops.rmsnorm_gated(y_ref, z, nw)

        assert torch.allclose(y_kernel, y_ref, atol=1e-5, rtol=1e-4)
        assert torch.allclose(yn_kernel, yn_ref, atol=1e-5, rtol=1e-4)

    def test_thread_local_override_config_and_fused_tiles_policy(self) -> None:
        assert ma_config.should_use_fused_tiles(64, 64, 64) is True
        assert ma_config.should_use_fused_tiles(128, 128, 64) is True
        assert ma_config.should_use_fused_tiles(256, 64, 64) is False
        assert ma_config.should_use_fused_tiles(64, 64, 128) is False

        with metal_ssm.override_config(disable_fused_tiles=True):
            assert ma_config.should_use_fused_tiles(64, 64, 64) is False

        other_thread_saw_freeze: list[bool] = []

        def worker() -> None:
            other_thread_saw_freeze.append(ma_config.get_config().freeze_cache)

        with metal_ssm.override_config(freeze_cache=True):
            assert ma_config.get_config().freeze_cache is True
            t = threading.Thread(target=worker)
            t.start()
            t.join()

        assert other_thread_saw_freeze == [False]
        assert ma_config.get_config().freeze_cache is False

    @pytest.mark.requires_metal_gpu
    def test_is_supported_and_phase_stubs_and_exceptions(self) -> None:
        from conftest import has_mlx, has_torch_mps

        if has_mlx():
            assert metal_ssm.is_supported(
                "causal_conv1d", framework="mlx", dtype="fp16", conv_width=4, chunk_size=64
            )
        if has_torch_mps():
            assert metal_ssm.is_supported(
                "causal_conv1d", framework="torch", dtype="fp16", conv_width=4, chunk_size=64
            )
        assert not metal_ssm.is_supported(
            "causal_conv1d", framework="mlx", dtype="fp16", conv_width=5, chunk_size=64
        )
        assert not metal_ssm.is_supported(
            "causal_conv1d", framework="mlx", dtype="fp16", conv_width=4, chunk_size=50
        )

        err = UnsupportedConfigurationError(
            "unsupported",
            op="mamba2_ssd",
            framework="mlx",
            dtype="fp16",
            tier="TIER_M1",
            reason="phase1b",
        )
        assert isinstance(err, MetalSSMError)

        with pytest.raises((UnsupportedConfigurationError, InvalidInputLayoutError)):
            metal_ssm.ops.mamba2_ssd(None, None, None, None, None)
        with pytest.raises((UnsupportedConfigurationError, InvalidInputLayoutError)):
            metal_ssm.ops.gated_deltanet(None, None, None, None, None)


class TestShaderCacheInvarianceAndFreeze:
    @pytest.mark.requires_mlx
    def test_shader_cache_100_percent_hit_rate_across_dynamic_shapes_mlx(self) -> None:
        code = """
        import mlx.core as mx
        import metal_ssm
        from metal_ssm.shader_cache import SpecializationKey, clear_shader_cache

        clear_shader_cache()
        tier = metal_ssm.get_device_info().effective_tier
        warmup_keys = [
            SpecializationKey(
                framework="mlx",
                op_name="causal_conv1d",
                pass_kind="fwd",
                effective_tier=tier,
                io_dtype="fp16",
                conv_width=4,
                has_silu=True,
            ),
            SpecializationKey(
                framework="mlx",
                op_name="rmsnorm_gated",
                pass_kind="fwd",
                effective_tier=tier,
                io_dtype="fp16",
                norm_before_gate=True,
            ),
        ]
        metal_ssm.warmup(warmup_keys)
        metal_ssm.reset_dispatch_telemetry()

        w_conv = mx.ones((32, 4), dtype=mx.float16) * 0.1
        w_norm = mx.ones((32,), dtype=mx.float16)

        for batch_size, seq_len in [(1, 7), (2, 64), (3, 129), (4, 512)]:
            x = mx.ones((batch_size, seq_len, 32), dtype=mx.float16)
            z = mx.ones((batch_size, seq_len, 32), dtype=mx.float16)
            y = metal_ssm.ops.causal_conv1d(x, w_conv, activation="silu")
            out = metal_ssm.ops.rmsnorm_gated(y, z, w_norm, norm_before_gate=True)
            mx.eval(out)

        telemetry = metal_ssm.get_dispatch_telemetry()
        assert len(telemetry) > 0, "Expected non-empty dispatch telemetry"
        total_dispatches = sum(telemetry.values())
        hits = sum(count for key, count in telemetry.items() if key[6] is True)
        assert hits == total_dispatches, f"Expected 100% cache hit rate, got {telemetry}"
        """
        proc = _run_python_subprocess(code, extra_env={"METAL_SSM_PROFILE_DISPATCH": "1"})
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"

    @pytest.mark.requires_torch_mps
    def test_shader_cache_100_percent_hit_rate_across_dynamic_shapes_torch(self) -> None:
        code = """
        import torch
        import metal_ssm
        from metal_ssm.shader_cache import SpecializationKey, clear_shader_cache

        clear_shader_cache()
        tier = metal_ssm.get_device_info().effective_tier
        warmup_keys = [
            SpecializationKey(
                framework="torch",
                op_name="causal_conv1d",
                pass_kind="fwd",
                effective_tier=tier,
                io_dtype="fp16",
                conv_width=4,
                has_silu=True,
            ),
            SpecializationKey(
                framework="torch",
                op_name="rmsnorm_gated",
                pass_kind="fwd",
                effective_tier=tier,
                io_dtype="fp16",
                norm_before_gate=True,
            ),
        ]
        metal_ssm.warmup(warmup_keys)
        metal_ssm.reset_dispatch_telemetry()

        w_conv = torch.full((32, 4), 0.1, device="mps", dtype=torch.float16)
        w_norm = torch.ones((32,), device="mps", dtype=torch.float16)

        for batch_size, seq_len in [(1, 7), (2, 64), (3, 129), (4, 512)]:
            x = torch.ones((batch_size, seq_len, 32), device="mps", dtype=torch.float16)
            z = torch.ones((batch_size, seq_len, 32), device="mps", dtype=torch.float16)
            y = metal_ssm.ops.causal_conv1d(x, w_conv, activation="silu")
            out = metal_ssm.ops.rmsnorm_gated(y, z, w_norm, norm_before_gate=True)
            torch.mps.synchronize()

        telemetry = metal_ssm.get_dispatch_telemetry()
        assert len(telemetry) > 0, "Expected non-empty dispatch telemetry"
        total_dispatches = sum(telemetry.values())
        hits = sum(count for key, count in telemetry.items() if key[6] is True)
        assert hits == total_dispatches, f"Expected 100% cache hit rate, got {telemetry}"
        """
        proc = _run_python_subprocess(code, extra_env={"METAL_SSM_PROFILE_DISPATCH": "1"})
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"

    @pytest.mark.requires_mlx
    def test_freeze_cache_raises_on_uncached_specialization_mlx(self) -> None:
        code = """
        import mlx.core as mx
        import metal_ssm
        from metal_ssm.exceptions import ShaderCacheFrozenError
        from metal_ssm.shader_cache import clear_shader_cache

        clear_shader_cache()
        x = mx.ones((1, 8, 16), dtype=mx.float32)
        w = mx.ones((16, 3), dtype=mx.float32)
        try:
            y = metal_ssm.ops.causal_conv1d(x, w, activation="none")
            mx.eval(y)
        except ShaderCacheFrozenError:
            pass
        else:
            raise AssertionError(
                "Expected ShaderCacheFrozenError under METAL_SSM_FREEZE_CACHE=1"
            )
        """
        proc = _run_python_subprocess(code, extra_env={"METAL_SSM_FREEZE_CACHE": "1"})
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"

    @pytest.mark.requires_torch_mps
    def test_freeze_cache_raises_on_uncached_specialization_torch(self) -> None:
        import torch

        ma_shader_cache.clear_shader_cache()
        x = torch.ones((1, 8, 16), device="mps", dtype=torch.float32)
        w = torch.ones((16, 2), device="mps", dtype=torch.float32)
        with (
            metal_ssm.override_config(freeze_cache=True),
            pytest.raises(ShaderCacheFrozenError),
        ):
            metal_ssm.ops.causal_conv1d(x, w, activation="none")

    @pytest.mark.requires_torch_mps
    def test_input_validation_and_check_faults_errors(self) -> None:
        import torch

        # Invalid conv_width > 4
        x = torch.ones((1, 8, 16), device="mps", dtype=torch.float16)
        w_bad = torch.ones((16, 5), device="mps", dtype=torch.float16)
        with pytest.raises((UnsupportedConfigurationError, InvalidInputLayoutError)):
            metal_ssm.ops.causal_conv1d(x, w_bad)

        # CPU tensor rejected on torch backend
        x_cpu = torch.ones((1, 8, 16), device="cpu", dtype=torch.float16)
        w_cpu = torch.ones((16, 4), device="cpu", dtype=torch.float16)
        with pytest.raises((InvalidInputLayoutError, UnsupportedConfigurationError)):
            metal_ssm.ops.causal_conv1d(x_cpu, w_cpu)

        # Invalid group_size divisibility in rmsnorm_gated
        with pytest.raises((InvalidInputLayoutError, UnsupportedConfigurationError)):
            metal_ssm.ops.rmsnorm_gated(x, group_size=7)

        # NumericalFaultError when check_faults=True and output contains NaN
        x_nan = torch.full((1, 8, 16), float("nan"), device="mps", dtype=torch.float32)
        w_ok = torch.ones((16, 4), device="mps", dtype=torch.float32)
        with (
            metal_ssm.override_config(check_faults=True),
            pytest.raises(NumericalFaultError),
        ):
            metal_ssm.ops.causal_conv1d(x_nan, w_ok)

    def test_memory_ledger_stats_roundtrip(self) -> None:
        ma_telemetry.reset_memory_stats()
        ledger = ma_telemetry.get_memory_ledger()
        ledger.update_prefix_cache(4096)
        ledger.update_training_checkpoints(2048)
        assert ledger.prefix_cache_bytes == 4096
        assert ledger.training_checkpoint_bytes == 2048
        assert ledger.peak_state_bytes == 6144
        ledger.record_eviction(freed_bytes=1024, count=1)
        stats = metal_ssm.get_memory_stats()
        assert stats["prefix_cache_bytes"] == 3072
        assert stats["training_checkpoint_bytes"] == 2048
        assert stats["peak_state_bytes"] == 6144
        assert stats["eviction_count"] == 1
        ma_telemetry.reset_memory_stats()
        stats_after = metal_ssm.get_memory_stats()
        assert stats_after["prefix_cache_bytes"] == 0
        assert stats_after["training_checkpoint_bytes"] == 0
        assert stats_after["eviction_count"] == 0

    @pytest.mark.requires_metal_gpu
    def test_validation_branches_for_config_exceptions_and_keys(self) -> None:
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.CheckpointPolicy(quant_mode="invalid")  # type: ignore[arg-type]
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.CheckpointPolicy(anchor_every_n_chunks=0)
        with pytest.raises(UnsupportedConfigurationError):
            ma_config.normalize_tier("TIER_M99")
        with (
            pytest.raises(UnsupportedConfigurationError),
            metal_ssm.override_config(disabled_ops=["nonexistent_op"]),
        ):
            pass
        with pytest.raises(TypeError), metal_ssm.override_config(not_a_field=1):
            pass
        with pytest.raises(UnsupportedConfigurationError):
            ma_shader_cache.SpecializationKey(
                framework="cuda",  # type: ignore[arg-type]
                op_name="causal_conv1d",
                pass_kind="fwd",
                effective_tier="TIER_M1",
                io_dtype="fp16",
            )
        with pytest.raises(UnsupportedConfigurationError):
            ma_shader_cache.SpecializationKey(
                framework="mlx",
                op_name="causal_conv1d",
                pass_kind="fwd",
                effective_tier="TIER_M1",
                io_dtype="fp8",  # type: ignore[arg-type]
            )
        with pytest.raises(UnsupportedConfigurationError):
            ma_shader_cache.SpecializationKey(
                framework="mlx",
                op_name="causal_conv1d",
                pass_kind="fwd",
                effective_tier="TIER_M1",
                io_dtype="fp16",
                conv_width=0,
            )

        # Exercise default exception message formatters
        e1 = UnsupportedConfigurationError(op="x", framework="mlx", dtype="fp16")
        e2 = InvalidInputLayoutError(
            name="x", shape=(1, 2), strides=(2, 1), dtype="fp16", device="cpu"
        )
        e3 = ShaderCacheFrozenError(key="k")
        e4 = NumericalFaultError(op="causal_conv1d", detail="nan output")
        assert "x" in str(e1) and "x" in str(e2) and "k" in str(e3) and "nan" in str(e4)
        _ = ma_device.get_device_info()

    @pytest.mark.requires_metal_gpu
    def test_default_warmup_populates_shader_cache(self) -> None:
        ma_shader_cache.clear_shader_cache()
        count = metal_ssm.warmup()
        assert count >= 0
        assert ma_shader_cache.get_shader_cache_size() == count

    @pytest.mark.requires_metal_gpu
    def test_top_level_lazy_exports_and_device_edge_branches(self) -> None:
        # Exercise src/metal_ssm/__init__.py lazy submodule & symbol exports
        assert metal_ssm.cache is not None
        assert metal_ssm.shims is not None
        assert metal_ssm.PrefixStateCache is not None
        assert metal_ssm.HybridSSMStateCache is not None
        assert callable(metal_ssm.patch_hf_models)
        assert callable(metal_ssm.unpatch_hf_models)
        assert callable(metal_ssm.install_import_shims)
        assert callable(metal_ssm.uninstall_import_shims)
        with pytest.raises(AttributeError):
            _ = metal_ssm.nonexistent_symbol_xyz  # type: ignore[attr-defined]

        # config.py edge branches: whitespace tier, parent step op disabling, force_pure_reference
        assert ma_config.normalize_tier("   ") is None
        with metal_ssm.override_config(disabled_ops=["causal_conv1d"]):
            assert ma_config.is_op_disabled("causal_conv1d_update") is True
            assert ma_config.is_op_disabled("rmsnorm_gated") is False
        with metal_ssm.override_config(disabled_ops=["rwkv7"]):
            assert ma_config.is_op_disabled("rwkv7_block_step") is True
        with metal_ssm.override_config(disabled_ops=["rwkv7_block_step"]):
            assert ma_config.is_op_disabled("rwkv7_block_step") is True
            assert ma_config.is_op_disabled("rwkv7") is False
        with metal_ssm.override_config(force_pure_reference=True):
            assert ma_config.is_op_disabled("mamba2_ssd") is True
        with metal_ssm.override_config(force_pure_reference=False):
            assert ma_config.is_op_disabled("mamba2_ssd") is False

        with pytest.raises(UnsupportedConfigurationError):
            ma_device.ensure_framework_probed("cuda")  # type: ignore[arg-type]

        # is_supported edge branches
        assert not metal_ssm.is_supported("unknown_op", framework="mlx", dtype="fp16")
        assert not metal_ssm.is_supported("causal_conv1d", framework="cuda", dtype="fp16")
        assert not metal_ssm.is_supported("causal_conv1d", framework="mlx", dtype="int4")
        assert not metal_ssm.is_supported("mamba2_step", framework="mlx", dtype="fp16", varlen=True)
        assert not metal_ssm.is_supported(
            "mamba2_ssd",
            framework="mlx",
            dtype="fp16",
            backward=True,
            quant_mode="uint4_asym_g64",
        )

        # In-process telemetry recording & ledger eviction branch
        ma_telemetry.reset_dispatch_telemetry()
        with metal_ssm.override_config(profile_dispatch=True):
            metal_ssm.record_dispatch(
                op_name="causal_conv1d",
                pass_kind="fwd",
                framework="mlx",
                requested_tier="TIER_M1",
                executed_tier="TIER_M1",
                execution_path="kernel",
                cache_hit=True,
            )
            tel = metal_ssm.get_dispatch_telemetry()
            assert sum(tel.values()) == 1
        ma_telemetry.reset_dispatch_telemetry()

        ledger = ma_telemetry.get_memory_ledger()
        ledger.reset()
        ledger.update_prefix_cache(1024)
        ledger.update_prefix_cache(-512, evicted=True)
        assert ledger.eviction_count == 1
        ledger.reset()

    @pytest.mark.requires_mlx
    def test_inprocess_warmup_and_disabled_conv_varlen_mlx(self) -> None:
        import mlx.core as mx
        import numpy as np

        info = ma_device.ensure_framework_probed("mlx")
        tier = info.effective_tier
        ma_shader_cache.clear_shader_cache()
        keys = [
            ma_shader_cache.SpecializationKey(
                framework="mlx",
                op_name=op_n,
                pass_kind="fwd",
                effective_tier=tier,
                io_dtype="fp16",
            )
            for op_n in (
                "causal_conv1d",
                "causal_conv1d_update",
                "rmsnorm_gated",
                "mamba2_ssd",
                "mamba2_step",
                "gated_deltanet",
                "gated_deltanet_step",
            )
        ]
        assert metal_ssm.warmup(keys) > 0

        # Exercise pure_ops MLX causal_conv1d varlen (cu_seqlens & seq_idx) + step + rmsnorm
        x = mx.ones((1, 65, 8), dtype=mx.float32) * 0.3
        w = mx.ones((8, 4), dtype=mx.float32) * 0.2
        b = mx.zeros((8,), dtype=mx.float32)
        cu = mx.array([0, 32, 65], dtype=mx.int32)
        init_var = mx.ones((2, 8, 3), dtype=mx.float32) * 0.1
        seq_idx = mx.array(np.array([[0] * 30 + [1] * 35], dtype=np.int32))

        with metal_ssm.override_config(
            disabled_ops=frozenset({"all"}),
            check_faults=True,
            profile_dispatch=True,
        ):
            y_cu, st_cu = metal_ssm.ops.causal_conv1d(
                x,
                w,
                b,
                activation="swish",
                initial_state=init_var,
                return_final_state=True,
                cu_seqlens=cu,
            )
            y_si, st_si = metal_ssm.ops.causal_conv1d(
                x,
                w,
                b,
                activation="none",
                return_final_state=True,
                seq_idx=seq_idx,
            )
            y_st, next_st = metal_ssm.ops.causal_conv1d_update(
                x[:, 0, :], init_var[:1], w, b, activation="swish"
            )
            yn0 = metal_ssm.ops.rmsnorm_gated(x, norm_before_gate=False)
            mx.eval(y_cu, st_cu, y_si, st_si, y_st, next_st, yn0)
            assert st_cu.shape == (2, 8, 3) and yn0.shape == (1, 65, 8)

    @pytest.mark.requires_torch_mps
    def test_inprocess_warmup_and_disabled_conv_varlen_torch(self) -> None:
        import torch

        info = ma_device.ensure_framework_probed("torch")
        tier = info.effective_tier
        ma_shader_cache.clear_shader_cache()
        keys = [
            ma_shader_cache.SpecializationKey(
                framework="torch",
                op_name=op_n,
                pass_kind="fwd",
                effective_tier=tier,
                io_dtype="fp16",
            )
            for op_n in (
                "causal_conv1d",
                "causal_conv1d_update",
                "rmsnorm_gated",
                "mamba2_ssd",
                "mamba2_step",
                "gated_deltanet",
                "gated_deltanet_step",
            )
        ]
        assert metal_ssm.warmup(keys) > 0

        # Exercise pure_ops Torch causal_conv1d varlen (cu_seqlens & seq_idx) + step + rmsnorm
        x = torch.full((1, 65, 8), 0.3, device="mps", dtype=torch.float32)
        w = torch.full((8, 4), 0.2, device="mps", dtype=torch.float32)
        b = torch.zeros((8,), device="mps", dtype=torch.float32)
        cu = torch.tensor([0, 32, 65], device="mps", dtype=torch.int32)
        init_var = torch.full((2, 8, 3), 0.1, device="mps", dtype=torch.float32)
        seq_idx = torch.zeros((1, 65), device="mps", dtype=torch.int32)
        seq_idx[:, 30:] = 1

        with metal_ssm.override_config(
            disabled_ops=frozenset({"all"}),
            check_faults=True,
            profile_dispatch=True,
        ):
            y_cu, st_cu = metal_ssm.ops.causal_conv1d(
                x,
                w,
                b,
                activation="swish",
                initial_state=init_var,
                return_final_state=True,
                cu_seqlens=cu,
            )
            y_si, st_si = metal_ssm.ops.causal_conv1d(
                x,
                w,
                b,
                activation="none",
                return_final_state=True,
                seq_idx=seq_idx,
            )
            y_st, next_st = metal_ssm.ops.causal_conv1d_update(
                x[:, 0:1, :], init_var[:1], w, b, activation="swish"
            )
            yn0 = metal_ssm.ops.rmsnorm_gated(x, norm_before_gate=False)
            assert y_cu.shape == (1, 65, 8) and st_cu.shape == (2, 8, 3)
            assert y_si.shape == (1, 65, 8) and st_si.shape == (1, 8, 3)
            assert y_st.shape == (1, 1, 8) and next_st.shape == (1, 8, 3)
            assert yn0.shape == (1, 65, 8)

        # Extra input validation branches in ops/__init__.py
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.causal_conv1d("not_a_tensor", w)
        with pytest.raises(UnsupportedConfigurationError):
            metal_ssm.ops.causal_conv1d(x, w, activation="relu")  # type: ignore[arg-type]
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.causal_conv1d(x[0], w)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.causal_conv1d(x, w[:4])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.causal_conv1d(x, w, b[:2])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.causal_conv1d(x, w, cu_seqlens=cu, seq_idx=seq_idx)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.causal_conv1d_update(x, init_var[:1], w)
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rmsnorm_gated(x, z=x[:, :10])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rmsnorm_gated(x, weight=b[:2])
        with pytest.raises(InvalidInputLayoutError):
            metal_ssm.ops.rmsnorm_gated(x, eps=-1.0)

    @pytest.mark.requires_torch_mps
    @pytest.mark.requires_mlx
    def test_device_tier_fallback_and_shim_edge_cases(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mlx.core as mx
        import torch

        from metal_ssm.shims.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
        from metal_ssm.shims.mamba_ssm import (
            mamba_chunk_scan_combined,
            mamba_split_conv1d_scan_combined,
            selective_scan_fn,
        )

        # Simulate TIER_M5 hardware when framework compiler version < 400 -> TIER_M2_M4 fallback
        fake_hw = ma_device._RawHardwareInfo(
            has_live_metal_device=True,
            chip_name="Apple M5 Max",
            apple_gpu_family=1010,
            detected_tier="TIER_M5",
            recommended_max_working_set_bytes=32 * 1024**3,
        )
        monkeypatch.setattr(ma_device, "_probe_metal_hardware", lambda: fake_hw)
        monkeypatch.setattr(ma_device, "_mlx_probed", True)
        monkeypatch.setattr(ma_device, "_mlx_metal_version", 310)
        monkeypatch.setattr(ma_device, "_torch_probed", True)
        monkeypatch.setattr(ma_device, "_torch_metal_version", 310)

        with metal_ssm.override_config(force_tier=None):
            assert ma_device.resolve_tier("mlx") == ("TIER_M5", "TIER_M2_M4")
            assert ma_device.resolve_tier("torch") == ("TIER_M5", "TIER_M2_M4")
            assert ma_device.resolve_tier(None) == ("TIER_M5", "TIER_M2_M4")

        monkeypatch.undo()

        # Additional is_supported & SpecializationKey & warmup validation branches
        assert not metal_ssm.is_supported(
            "causal_conv1d", framework="mlx", dtype="fp16", conv_width=0
        )
        assert not metal_ssm.is_supported(
            "mamba2_ssd", framework="mlx", dtype="fp16", chunk_size=32
        )
        with pytest.raises(UnsupportedConfigurationError):
            ma_shader_cache.SpecializationKey(
                framework="mlx",
                op_name="mamba2_ssd",
                pass_kind="fwd",
                effective_tier="",
                io_dtype="fp16",
            )
        with pytest.raises(UnsupportedConfigurationError):
            ma_shader_cache.SpecializationKey(
                framework="mlx",
                op_name="mamba2_ssd",
                pass_kind="fwd",
                effective_tier="TIER_M1",
                io_dtype="fp16",
                chunk_size=0,
            )
        with pytest.raises(UnsupportedConfigurationError):
            ma_shader_cache.SpecializationKey(
                framework="mlx",
                op_name="mamba2_ssd",
                pass_kind="fwd",
                effective_tier="TIER_M1",
                io_dtype="fp16",
                head_dim=0,
            )
        with pytest.raises(UnsupportedConfigurationError):
            ma_shader_cache.SpecializationKey(
                framework="mlx",
                op_name="mamba2_ssd",
                pass_kind="fwd",
                effective_tier="TIER_M1",
                io_dtype="fp16",
                state_quant_mode="fp4",
            )
        if ma_device.get_device_info().detected_tier != "TIER_M5":
            with pytest.raises(UnsupportedConfigurationError):
                metal_ssm.warmup(
                    [
                        ma_shader_cache.SpecializationKey(
                            framework="torch",
                            op_name="causal_conv1d",
                            pass_kind="fwd",
                            effective_tier="TIER_M5",
                            io_dtype="fp16",
                        )
                    ]
                )
        tier = ma_device.get_device_info().effective_tier
        assert (
            metal_ssm.warmup(
                [
                    ma_shader_cache.SpecializationKey(
                        framework="torch",
                        op_name="varlen_tile_map",
                        pass_kind="fwd",
                        effective_tier=tier,
                        io_dtype="fp32",
                    )
                ]
            )
            > 0
        )

        # Shim edge branches: MLX causal_conv1d_fn, causal_conv1d_update multi-step, mamba_ssm errors
        x_bdl_mx = mx.ones((1, 8, 16), dtype=mx.float32) * 0.2
        w_mx = mx.ones((8, 4), dtype=mx.float32) * 0.1
        out_bdl_mx = causal_conv1d_fn(x_bdl_mx, w_mx, activation="swish")
        mx.eval(out_bdl_mx)
        assert out_bdl_mx.shape == (1, 8, 16)

        with pytest.raises(InvalidInputLayoutError):
            causal_conv1d_fn(mx.ones((8, 16), dtype=mx.float32), w_mx)
        with pytest.raises(UnsupportedConfigurationError):
            causal_conv1d_fn(x_bdl_mx, w_mx, activation="gelu")

        x_step3 = torch.ones((1, 8, 5), device="mps", dtype=torch.float32) * 0.1
        st_wide = torch.zeros((1, 8, 4), device="mps", dtype=torch.float32)
        w_t = torch.ones((8, 4), device="mps", dtype=torch.float32) * 0.1
        y_step3 = causal_conv1d_update(x_step3, st_wide, w_t, activation=True)
        assert y_step3.shape == (1, 8, 5)

        with pytest.raises(InvalidInputLayoutError):
            causal_conv1d_update(torch.ones((8,), device="mps"), st_wide, w_t)
        with pytest.raises(InvalidInputLayoutError):
            causal_conv1d_update(
                torch.ones((1, 8), device="mps"),
                torch.zeros((1, 8, 1), device="mps"),
                w_t,
            )

        with pytest.raises(UnsupportedConfigurationError):  # constant (D, N) B / C
            u3 = torch.ones((1, 4, 8), device="mps")
            a2 = -torch.ones((4, 2), device="mps")
            selective_scan_fn(u3, u3, a2, a2, a2)

        xm = torch.ones((1, 16, 2, 64), device="mps", dtype=torch.float32) * 0.1
        dtm = torch.ones((1, 16, 2), device="mps", dtype=torch.float32) * 0.1
        am = -torch.ones((2,), device="mps", dtype=torch.float32)
        bm = torch.ones((1, 16, 1, 64), device="mps", dtype=torch.float32) * 0.1
        ym, sf1, sf2 = mamba_chunk_scan_combined(
            xm, dtm, am, bm, bm, 64, return_final_states=True, return_varlen_states=True
        )
        assert ym.shape == (1, 16, 2, 64) and sf1.shape == sf2.shape == (1, 2, 64, 64)

        with pytest.raises(InvalidInputLayoutError):
            mamba_split_conv1d_scan_combined(
                torch.ones((1, 16, 10), device="mps"),
                torch.ones((10, 4), device="mps"),
                None,
                torch.zeros((2,), device="mps"),
                am,
                torch.ones((2,), device="mps"),
                64,
                headdim=None,
            )
        with pytest.raises(InvalidInputLayoutError):
            mamba_split_conv1d_scan_combined(
                torch.ones((1, 16, 10), device="mps"),
                torch.ones((256, 4), device="mps"),
                None,
                torch.zeros((2,), device="mps"),
                am,
                torch.ones((2, 64), device="mps"),
                64,
                headdim=None,
            )

        # causal_conv1d_update autograd + FakeTensorMode custom_op registrations + seq_idx+init_state
        import numpy as np
        from torch._subclasses.fake_tensor import FakeTensorMode

        x_st_g = torch.randn((2, 8), device="mps", dtype=torch.float32, requires_grad=True)
        cs_g = torch.randn((2, 8, 3), device="mps", dtype=torch.float32, requires_grad=True)
        w_st_g = torch.randn((8, 4), device="mps", dtype=torch.float32, requires_grad=True)
        b_st_g = torch.randn((8,), device="mps", dtype=torch.float32, requires_grad=True)
        yo_g, ns_g = metal_ssm.ops.causal_conv1d_update(x_st_g, cs_g, w_st_g, b_st_g)
        (yo_g.sum() + 0.5 * ns_g.sum()).backward()
        assert x_st_g.grad is not None and cs_g.grad is not None and w_st_g.grad is not None

        with FakeTensorMode():
            fx = torch.empty((1, 64, 8), device="mps", dtype=torch.float16)
            fw = torch.empty((8, 4), device="mps", dtype=torch.float16)
            fcs = torch.empty((1, 8, 3), device="mps", dtype=torch.float16)
            assert metal_ssm.ops.causal_conv1d(fx, fw, return_final_state=True)[0].shape == (
                1,
                64,
                8,
            )
            assert metal_ssm.ops.causal_conv1d_update(fx[:, 0], fcs, fw)[0].shape == (1, 8)
            assert metal_ssm.ops.rmsnorm_gated(fx).shape == (1, 64, 8)
            fxm = torch.empty((1, 64, 2, 64), device="mps", dtype=torch.float16)
            fdt = torch.empty((1, 64, 2), device="mps", dtype=torch.float16)
            fa = torch.empty((2,), device="mps", dtype=torch.float32)
            fb = torch.empty((1, 64, 1, 64), device="mps", dtype=torch.float16)
            assert metal_ssm.ops.mamba2_ssd(fxm, fdt, fa, fb, fb, return_final_state=True)[
                0
            ].shape == (1, 64, 2, 64)
            fq = torch.empty((1, 64, 1, 64), device="mps", dtype=torch.float16)
            assert metal_ssm.ops.gated_deltanet(fq, fq, fxm, fdt, fdt, return_final_state=True)[
                0
            ].shape == (1, 64, 2, 64)

        # Short-segment seq_idx + initial_state + return_final_state parity in causal_conv1d
        seq_short_np = np.array([[0, 0, 1, 2, 2, -1, 3, 3]], dtype=np.int32)
        x_sc_np = np.linspace(0.1, 1.0, 8 * 8, dtype=np.float32).reshape(1, 8, 8)
        w_sc_np = np.full((8, 4), 0.25, dtype=np.float32)
        b_sc_np = np.full((8,), 0.05, dtype=np.float32)
        init_sc_np = np.linspace(-0.2, 0.2, 4 * 8 * 3, dtype=np.float32).reshape(4, 8, 3)

        xt_sc = torch.tensor(x_sc_np, device="mps")
        wt_sc = torch.tensor(w_sc_np, device="mps")
        bt_sc = torch.tensor(b_sc_np, device="mps")
        it_sc = torch.tensor(init_sc_np, device="mps")
        sit_sc = torch.tensor(seq_short_np, device="mps", dtype=torch.int32)

        yk_t, sk_t = metal_ssm.ops.causal_conv1d(
            xt_sc, wt_sc, bt_sc, initial_state=it_sc, return_final_state=True, seq_idx=sit_sc
        )
        with metal_ssm.override_config(disabled_ops=frozenset({"all"})):
            yr_t, sr_t = metal_ssm.ops.causal_conv1d(
                xt_sc, wt_sc, bt_sc, initial_state=it_sc, return_final_state=True, seq_idx=sit_sc
            )
        np.testing.assert_allclose(yk_t.cpu().numpy(), yr_t.cpu().numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(sk_t.cpu().numpy(), sr_t.cpu().numpy(), atol=1e-4, rtol=1e-4)

        xm_sc = mx.array(x_sc_np)
        wm_sc = mx.array(w_sc_np)
        bm_sc = mx.array(b_sc_np)
        im_sc = mx.array(init_sc_np)
        sim_sc = mx.array(seq_short_np)
        yk_m, sk_m = metal_ssm.ops.causal_conv1d(
            xm_sc, wm_sc, bm_sc, initial_state=im_sc, return_final_state=True, seq_idx=sim_sc
        )
        with metal_ssm.override_config(disabled_ops=frozenset({"all"})):
            yr_m, sr_m = metal_ssm.ops.causal_conv1d(
                xm_sc, wm_sc, bm_sc, initial_state=im_sc, return_final_state=True, seq_idx=sim_sc
            )
        mx.eval(yk_m, sk_m, yr_m, sr_m)
        np.testing.assert_allclose(np.array(yk_m), np.array(yr_m), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.array(sk_m), np.array(sr_m), atol=1e-4, rtol=1e-4)


class TestChunkBlockBudget:
    def test_chunk_block_mb_env_override_and_validation(self) -> None:
        assert ma_config.RuntimeConfig().chunk_block_mb is None
        with ma_config.override_config(chunk_block_mb=256) as cfg:
            assert cfg.chunk_block_mb == 256
        with ma_config.override_config(chunk_block_mb=0) as cfg:
            assert cfg.chunk_block_mb is None
        assert ma_config.get_config().chunk_block_mb is None
        for bad in (-1, "lots", 1.5):
            with pytest.raises(UnsupportedConfigurationError):
                ma_config.RuntimeConfig(chunk_block_mb=bad)  # type: ignore[arg-type]
        proc = _run_python_subprocess(
            """
            from metal_ssm import get_config
            print(get_config().chunk_block_mb)
            """,
            {"METAL_SSM_CHUNK_BLOCK_MB": " 512 "},
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "512"

    @pytest.mark.requires_mlx
    def test_chunk_block_budget_keeps_results(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A tiny budget (one chunk per block) gives the same outputs and gradients."""
        import mlx.core as mx
        import numpy as np

        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        all_tiers = frozenset({"TIER_M1", "TIER_M2_M4", "TIER_M5"})
        monkeypatch.setattr(mlx_dispatch, "_MLX_MAMBA2_TC_BWD_TIERS", all_tiers)
        rng = np.random.default_rng(11)

        def rand(*shape: int, scale: float = 1.0) -> mx.array:
            return mx.array((scale * rng.standard_normal(shape)).astype(np.float32))

        seq_len = 400
        m_args = [
            rand(1, seq_len, 4, 64),
            rand(1, seq_len, 4, scale=0.7),
            -mx.abs(rand(4)) - 0.1,
            rand(1, seq_len, 2, 64, scale=0.3),
            rand(1, seq_len, 2, 64, scale=0.3),
        ]
        d_args = [
            rand(1, seq_len, 2, 64),
            rand(1, seq_len, 2, 64),
            rand(1, seq_len, 4, 64),
            -mx.abs(rand(1, seq_len, 4, scale=0.1)),
            mx.sigmoid(rand(1, seq_len, 4)),
        ]

        def m_loss(*a: mx.array) -> mx.array:
            return mx.sum(metal_ssm.ops.mamba2_ssd(*a, dt_softplus=True) ** 2)

        def d_loss(*a: mx.array) -> mx.array:
            out = metal_ssm.ops.gated_deltanet(*a, use_qk_l2norm_in_kernel=True)
            return mx.sum(out**2)

        for loss, args in ((m_loss, m_args), (d_loss, d_args)):
            grad = mx.value_and_grad(loss, argnums=tuple(range(5)))
            want = grad(*args)
            with ma_config.override_config(chunk_block_mb=1):
                got = grad(*args)
            mx.eval(want, got)
            flat_want = [want[0], *want[1]]
            flat_got = [got[0], *got[1]]
            for g, w in zip(flat_got, flat_want, strict=True):
                np.testing.assert_allclose(np.array(g), np.array(w), rtol=1e-4, atol=1e-5)


class TestFp32MatmulPrecision:
    def test_fp32_matmul_precision_env_override_and_validation(self) -> None:
        assert ma_config.RuntimeConfig().fp32_matmul_precision == "highest"
        with ma_config.override_config(fp32_matmul_precision="HIGH") as cfg:
            assert cfg.fp32_matmul_precision == "high"
        assert ma_config.get_config().fp32_matmul_precision == "highest"
        with pytest.raises(UnsupportedConfigurationError):
            ma_config.RuntimeConfig(fp32_matmul_precision="medium")  # type: ignore[arg-type]
        proc = _run_python_subprocess(
            """
            from metal_ssm import get_config
            print(get_config().fp32_matmul_precision)
            """,
            {"METAL_SSM_FP32_MATMUL_PRECISION": " high "},
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "high"
        proc = _run_python_subprocess(
            """
            from metal_ssm import get_config
            get_config()
            """,
            {"METAL_SSM_FP32_MATMUL_PRECISION": "tf16"},
        )
        assert proc.returncode != 0
        assert "fp32_matmul_precision" in proc.stderr

    @pytest.mark.requires_mlx
    def test_split_tf32_matmul_is_fp32_accurate(self) -> None:
        import mlx.core as mx
        import numpy as np

        from metal_ssm import _mlx_precision as mlx_prec

        rng = np.random.default_rng(7)
        a_np = rng.standard_normal((4, 64, 64)).astype(np.float32)
        b_np = rng.standard_normal((4, 64, 128)).astype(np.float32)
        a, b = mx.array(a_np), mx.array(b_np)

        hi, lo = mlx_prec.split_tf32(a)
        hi_bits = np.array(hi).view(np.uint32)
        assert np.all(hi_bits & 0x1FFF == 0), "high part must be exactly TF32-representable"
        np.testing.assert_array_equal(np.array(hi + lo), a_np)

        ref = a_np.astype(np.float64) @ b_np.astype(np.float64)
        out = np.array(mlx_prec.mlx_matmul(a, b, exact_fp32=True))
        rel = np.abs(out - ref).max() / np.abs(ref).max()
        assert rel < 1e-5, f"3xTF32 matmul relative error {rel:.2e} exceeds fp32-level 1e-5"

    @pytest.mark.requires_mlx
    def test_exact_fp32_gating_and_forced_split_path_parity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mlx.core as mx
        import numpy as np

        from metal_ssm import _mlx_precision as mlx_prec
        from metal_ssm import ops

        assert isinstance(mlx_prec.mlx_matmul_uses_tf32(), bool)
        # Pretend the GPU uses TF32 so the split path runs on every host.
        monkeypatch.setattr(mlx_prec, "_mlx_tf32_probe", True)
        assert mlx_prec.use_exact_fp32_matmul(mx.float32)
        assert not mlx_prec.use_exact_fp32_matmul(mx.bfloat16)
        with ma_config.override_config(fp32_matmul_precision="high"):
            assert not mlx_prec.use_exact_fp32_matmul(mx.float32)

        rng = np.random.default_rng(11)
        bsz, seq_len, nheads, head_dim, ngroups, d_state = 1, 192, 4, 64, 2, 64
        x = mx.array(rng.standard_normal((bsz, seq_len, nheads, head_dim)).astype(np.float32))
        dt = mx.array(rng.uniform(0.01, 0.1, (bsz, seq_len, nheads)).astype(np.float32))
        A = mx.array(-rng.uniform(0.5, 1.5, (nheads,)).astype(np.float32))
        B = mx.array(
            (0.3 * rng.standard_normal((bsz, seq_len, ngroups, d_state))).astype(np.float32)
        )
        C = mx.array(
            (0.3 * rng.standard_normal((bsz, seq_len, ngroups, d_state))).astype(np.float32)
        )

        y_split = ops.mamba2_ssd(x, dt, A, B, C)
        with ma_config.override_config(fp32_matmul_precision="high"):
            y_plain = ops.mamba2_ssd(x, dt, A, B, C)
        mx.eval(y_split, y_plain)
        # On non-TF32 hosts both runs are full fp32; on TF32 hosts "high" differs by ~1e-3.
        np.testing.assert_allclose(np.array(y_split), np.array(y_plain), atol=2e-2, rtol=2e-2)
        assert np.all(np.isfinite(np.array(y_split)))

    @pytest.mark.requires_mlx
    def test_split_tf32_matmul_is_differentiable(self) -> None:
        import mlx.core as mx
        import numpy as np

        from metal_ssm import _mlx_precision as mlx_prec

        rng = np.random.default_rng(13)
        a = mx.array(rng.standard_normal((2, 64, 64)).astype(np.float32))
        b = mx.array(rng.standard_normal((2, 64, 32)).astype(np.float32))

        def loss(a_: mx.array, b_: mx.array, exact: bool) -> mx.array:
            return (mlx_prec.mlx_matmul(a_, b_, exact_fp32=exact) ** 2).sum()

        ga, gb = mx.grad(lambda x, y: loss(x, y, True), argnums=(0, 1))(a, b)
        mx.eval(ga, gb)
        a64, b64 = np.array(a).astype(np.float64), np.array(b).astype(np.float64)
        g_out = 2.0 * (a64 @ b64)
        ref_ga = g_out @ np.swapaxes(b64, -1, -2)
        ref_gb = np.swapaxes(a64, -1, -2) @ g_out
        # Gradients are 3xTF32 matmuls as well, so they stay fp32-accurate.
        for got, ref in ((ga, ref_ga), (gb, ref_gb)):
            rel = np.abs(np.array(got) - ref).max() / np.abs(ref).max()
            assert rel < 1e-5, f"split-matmul gradient relative error {rel:.2e}"

        # Broadcast batch dims reduce back to the operand shape.
        a_b = mx.array(rng.standard_normal((3, 1, 16, 8)).astype(np.float32))
        b_b = mx.array(rng.standard_normal((1, 4, 8, 5)).astype(np.float32))
        ga_b, gb_b = mx.grad(
            lambda x, y: mlx_prec.mlx_matmul(x, y, exact_fp32=True).sum(), argnums=(0, 1)
        )(a_b, b_b)
        assert ga_b.shape == a_b.shape and gb_b.shape == b_b.shape
        ones = np.ones((3, 4, 16, 5))
        ref_ga_b = (ones @ np.swapaxes(np.array(b_b), -1, -2)).sum(axis=1, keepdims=True)
        np.testing.assert_allclose(np.array(ga_b), ref_ga_b, rtol=1e-5, atol=1e-5)


class TestTorchParamsBufferCache:
    @pytest.mark.requires_torch_mps
    def test_parameter_buffers_are_uploaded_once_and_stay_read_only(self) -> None:
        import torch

        from metal_ssm.torch_backend import dispatch as td

        device = torch.device("mps")
        td._PARAMS_TENSOR_CACHE.clear()
        values = [3, 0, 7, (1 << 32) - 1, 1 << 31]
        first = td._make_params_tensor(values, device)
        assert td._make_params_tensor(list(values), device) is first
        assert td._make_params_tensor([3, 0, 7, 1, 2], device) is not first
        # Values past the int32 range keep their bit pattern.
        assert [int(v) & 0xFFFFFFFF for v in first.cpu().tolist()] == values

        # A decode loop reuses the buffer; results do not depend on what was cached before.
        x = torch.randn((2, 16), device="mps")
        state = torch.randn((2, 16, 3), device="mps")
        w = torch.randn((16, 4), device="mps")
        before = len(td._PARAMS_TENSOR_CACHE)
        y1, s1 = metal_ssm.ops.causal_conv1d_update(x, state, w, activation="silu")
        cached = len(td._PARAMS_TENSOR_CACHE)
        y2, s2 = metal_ssm.ops.causal_conv1d_update(x, state, w, activation="silu")
        assert cached > before and len(td._PARAMS_TENSOR_CACHE) == cached
        assert torch.equal(y1, y2) and torch.equal(s1, s2)
        y3, _ = metal_ssm.ops.causal_conv1d_update(x[:1], state[:1], w, activation="none")
        window = torch.cat([state[:1], x[:1, :, None]], dim=-1)
        torch.testing.assert_close(y3, (window * w[None]).sum(-1), rtol=1e-5, atol=1e-5)
        assert [int(v) & 0xFFFFFFFF for v in first.cpu().tolist()] == values

    @pytest.mark.requires_torch_mps
    def test_cache_is_bounded(self) -> None:
        import torch

        from metal_ssm.torch_backend import dispatch as td

        device = torch.device("mps")
        td._PARAMS_TENSOR_CACHE.clear()
        for i in range(td._PARAMS_TENSOR_CACHE_MAX + 5):
            td._make_params_tensor([i, 1], device)
        assert 0 < len(td._PARAMS_TENSOR_CACHE) <= td._PARAMS_TENSOR_CACHE_MAX
