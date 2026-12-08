from __future__ import annotations

import ctypes
import importlib.util
import os
import random
import sys
from collections.abc import Iterator
from functools import lru_cache

import pytest


@lru_cache(maxsize=1)
def _has_live_metal_device() -> bool:
    # CI runners expose a paravirtual Metal device without the GPU features the kernels
    # need: METAL_SSM_TEST_NO_GPU=1 skips every MLX / PyTorch MPS test.
    if os.environ.get("METAL_SSM_TEST_NO_GPU", "").strip() not in ("", "0"):
        return False
    if sys.platform != "darwin":
        return False
    try:
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.argtypes = []
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        dev = metal.MTLCreateSystemDefaultDevice()
        if not dev:
            return False
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        msg_send_addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        if msg_send_addr:
            rel = objc.sel_registerName(b"release")
            send_void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(msg_send_addr)
            send_void(dev, rel)
        return True
    except OSError:
        return False


@lru_cache(maxsize=1)
def has_mlx() -> bool:
    if not _has_live_metal_device() or importlib.util.find_spec("mlx") is None:
        return False
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except (ImportError, OSError, RuntimeError, AttributeError):
        # Prevent nanobind abort if a failed mlx.core C++ init is re-imported in headless/sandbox mode
        sys.modules.setdefault("mlx.core", None)  # type: ignore[arg-type]
        return False


@lru_cache(maxsize=1)
def has_torch_mps() -> bool:
    if not _has_live_metal_device() or importlib.util.find_spec("torch") is None:
        return False
    try:
        import torch

        return bool(torch.backends.mps.is_available())
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "requires_mlx: mark test as requiring MLX with Metal GPU support.",
    )
    config.addinivalue_line(
        "markers",
        "requires_torch_mps: mark test as requiring PyTorch with MPS GPU support.",
    )
    config.addinivalue_line(
        "markers",
        "requires_metal_gpu: mark test as requiring an Apple-silicon Metal GPU (M1 or newer).",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    mlx_ok = has_mlx()
    torch_ok = has_torch_mps()
    skip_mlx = pytest.mark.skip(reason="MLX with Metal support is not available")
    skip_torch = pytest.mark.skip(reason="PyTorch MPS backend is not available")
    gpu_ok = _has_live_metal_device()
    skip_gpu = pytest.mark.skip(reason="Apple-silicon Metal GPU is not available")

    for item in items:
        if "requires_mlx" in item.keywords and not mlx_ok:
            item.add_marker(skip_mlx)
        if "requires_torch_mps" in item.keywords and not torch_ok:
            item.add_marker(skip_torch)
        if "requires_metal_gpu" in item.keywords and not gpu_ok:
            item.add_marker(skip_gpu)


def _supported_tiers_for_host() -> list[str]:
    try:
        import metal_ssm

        info = metal_ssm.get_device_info()
        detected = info.detected_tier
    except (ImportError, OSError, RuntimeError):
        return ["TIER_M1"]

    if detected == "TIER_M5":
        return ["TIER_M5", "TIER_M2_M4", "TIER_M1"]
    if detected == "TIER_M2_M4":
        return ["TIER_M2_M4", "TIER_M1"]
    return ["TIER_M1"]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "hardware_tier_override" in metafunc.fixturenames:
        tiers = _supported_tiers_for_host()
        metafunc.parametrize("hardware_tier_override", tiers, indirect=True)


@pytest.fixture(autouse=True)
def deterministic_seeds() -> None:
    seed = 20261205
    random.seed(seed)
    if importlib.util.find_spec("numpy") is not None:
        import numpy as np

        np.random.seed(seed)
    if has_mlx():
        import mlx.core as mx

        mx.random.seed(seed)
    if has_torch_mps():
        import torch

        torch.manual_seed(seed)


@pytest.fixture
def hardware_tier_override(request: pytest.FixtureRequest) -> Iterator[str]:
    import metal_ssm

    tier = str(request.param)
    with metal_ssm.override_config(force_tier=tier):
        yield tier
