"""Pure-Python and Metal Shading Language (MSL) kernel library for Apple Silicon."""

from __future__ import annotations

import importlib
from typing import Any

from metal_ssm.config import (
    CheckpointPolicy,
    RuntimeConfig,
    get_config,
    is_op_disabled,
    override_config,
    should_use_fused_tiles,
)
from metal_ssm.device import DeviceInfo, get_device_info, is_supported
from metal_ssm.exceptions import (
    InvalidInputLayoutError,
    MetalSSMError,
    NumericalFaultError,
    ShaderCacheFrozenError,
    UnsupportedConfigurationError,
)
from metal_ssm.shader_cache import SpecializationKey, clear_shader_cache, warmup
from metal_ssm.telemetry import (
    MemoryLedger,
    get_dispatch_telemetry,
    get_memory_stats,
    record_dispatch,
    reset_dispatch_telemetry,
    reset_memory_stats,
)

__version__ = "0.2.0"

__all__ = [
    "CheckpointPolicy",
    "DeviceInfo",
    "HybridSSMStateCache",
    "InvalidInputLayoutError",
    "MemoryLedger",
    "MetalSSMError",
    "NumericalFaultError",
    "PrefixStateCache",
    "RuntimeConfig",
    "ShaderCacheFrozenError",
    "SpecializationKey",
    "UnsupportedConfigurationError",
    "__version__",
    "cache",
    "clear_shader_cache",
    "get_config",
    "get_device_info",
    "get_dispatch_telemetry",
    "get_memory_stats",
    "install_import_shims",
    "is_op_disabled",
    "is_supported",
    "ops",
    "override_config",
    "patch_hf_models",
    "patch_transformers",
    "record_dispatch",
    "reset_dispatch_telemetry",
    "reset_memory_stats",
    "shims",
    "should_use_fused_tiles",
    "uninstall_import_shims",
    "unpatch_hf_models",
    "unpatch_transformers",
    "warmup",
]

_LAZY_SUBMODULES: dict[str, str] = {
    "ops": "metal_ssm.ops",
    "cache": "metal_ssm.cache",
    "shims": "metal_ssm.shims",
}

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "PrefixStateCache": ("metal_ssm.cache", "PrefixStateCache"),
    "HybridSSMStateCache": ("metal_ssm.cache", "HybridSSMStateCache"),
    "patch_hf_models": ("metal_ssm.shims", "patch_hf_models"),
    "unpatch_hf_models": ("metal_ssm.shims", "unpatch_hf_models"),
    "patch_transformers": ("metal_ssm.shims", "patch_transformers"),
    "unpatch_transformers": ("metal_ssm.shims", "unpatch_transformers"),
    "install_import_shims": ("metal_ssm.shims", "install_import_shims"),
    "uninstall_import_shims": ("metal_ssm.shims", "uninstall_import_shims"),
}


def __getattr__(name: str) -> Any:
    submod_path = _LAZY_SUBMODULES.get(name)
    if submod_path is not None:
        mod = importlib.import_module(submod_path)
        globals()[name] = mod
        return mod

    lazy_target = _LAZY_ATTRS.get(name)
    if lazy_target is not None:
        mod_path, attr_name = lazy_target
        mod = importlib.import_module(mod_path)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
