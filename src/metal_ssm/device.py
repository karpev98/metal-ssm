"""Apple Silicon Metal capability introspection and tier dispatch resolution."""

from __future__ import annotations

import ctypes
import importlib
import sys
import threading
from dataclasses import dataclass
from typing import Any, Literal

from metal_ssm.config import RuntimeConfig, TierName, get_config, normalize_tier
from metal_ssm.exceptions import UnsupportedConfigurationError

__all__ = [
    "TIER_RANK",
    "DeviceInfo",
    "ensure_framework_probed",
    "get_device_info",
    "has_live_metal_device",
    "is_supported",
    "resolve_tier",
]

TIER_RANK: dict[str, int] = {
    "TIER_M1": 1,
    "TIER_M2_M4": 2,
    "TIER_M5": 3,
}

# MTLGPUFamily enum values from <Metal/MTLDevice.h>
_MTL_GPU_FAMILY_APPLE7 = 1007
_MTL_GPU_FAMILY_APPLE8 = 1008
_MTL_GPU_FAMILY_APPLE9 = 1009
_MTL_GPU_FAMILY_APPLE10 = 1010

_SUPPORTED_OPS: frozenset[str] = frozenset(
    {
        "causal_conv1d",
        "causal_conv1d_update",
        "rmsnorm_gated",
        "mamba2_ssd",
        "mamba2_step",
        "gated_deltanet",
        "gated_deltanet_step",
        "mlstm",
        "rwkv4",
        "rwkv7",
        "selective_scan",
        "selective_scan_step",
        "slstm",
    }
)

_STEP_OPS: frozenset[str] = frozenset(
    {
        "causal_conv1d_update",
        "mamba2_step",
        "gated_deltanet_step",
        "selective_scan_step",
    }
)

_DTYPE_ALIASES: dict[str, str] = {
    "fp16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "torch.float16": "fp16",
    "mlx.core.float16": "fp16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "torch.bfloat16": "bf16",
    "mlx.core.bfloat16": "bf16",
    "fp32": "fp32",
    "float32": "fp32",
    "float": "fp32",
    "torch.float32": "fp32",
    "mlx.core.float32": "fp32",
}


@dataclass(frozen=True)
class _RawHardwareInfo:
    chip_name: str
    apple_gpu_family: int
    detected_tier: TierName
    recommended_max_working_set_bytes: int
    has_live_metal_device: bool = True


@dataclass(frozen=True)
class DeviceInfo:
    """Introspected Apple GPU capabilities and active shader tier configuration."""

    chip_name: str
    apple_gpu_family: int
    detected_tier: TierName
    effective_tier: str
    mlx_metal_version: int | None
    torch_metal_version: int | None
    torch_applies_storage_offset: bool
    supports_native_bf16: bool
    supports_metal4_tensor_ops: bool
    recommended_max_working_set_bytes: int


_probe_lock = threading.RLock()
_raw_hw_info: _RawHardwareInfo | None = None
_mlx_probed: bool = False
_mlx_metal_version: int | None = None
_torch_probed: bool = False
_torch_metal_version: int | None = None
_torch_applies_storage_offset: bool = True


def _fallback_sysctl_apple_silicon() -> _RawHardwareInfo | None:  # pragma: no cover
    """Fallback ``sysctlbyname`` probe when headless/Seatbelt environments block IOKit Metal."""
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        sysctlbyname = libc.sysctlbyname
        sysctlbyname.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        sysctlbyname.restype = ctypes.c_int

        brand_len = ctypes.c_size_t(256)
        brand_buf = ctypes.create_string_buffer(256)
        if (
            sysctlbyname(b"machdep.cpu.brand_string", brand_buf, ctypes.byref(brand_len), None, 0)
            != 0
        ):
            return None
        chip_name = brand_buf.value.decode("utf-8", errors="replace").strip()
        upper = chip_name.upper()
        if "APPLE" not in upper:
            return None

        if "M5" in upper:
            fam_num, tier = 10, "TIER_M5"
        elif "M4" in upper or "M3" in upper:
            fam_num, tier = 9, "TIER_M2_M4"
        elif "M2" in upper:
            fam_num, tier = 8, "TIER_M2_M4"
        elif "M1" in upper:
            fam_num, tier = 7, "TIER_M1"
        else:
            return None

        mem_val = ctypes.c_uint64(0)
        mem_len = ctypes.c_size_t(ctypes.sizeof(mem_val))
        max_ws = 0
        if sysctlbyname(b"hw.memsize", ctypes.byref(mem_val), ctypes.byref(mem_len), None, 0) == 0:
            max_ws = int((mem_val.value * 3) // 4)

        return _RawHardwareInfo(
            chip_name=chip_name,
            apple_gpu_family=fam_num,
            detected_tier=tier,  # type: ignore[arg-type]
            recommended_max_working_set_bytes=max_ws,
            has_live_metal_device=False,
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _probe_metal_hardware() -> _RawHardwareInfo:
    """Query ``MTLCreateSystemDefaultDevice()`` via ``ctypes`` without ``pyobjc``."""
    global _raw_hw_info
    if _raw_hw_info is not None:
        return _raw_hw_info

    with _probe_lock:
        if _raw_hw_info is not None:
            return _raw_hw_info

        if sys.platform != "darwin":  # pragma: no cover
            raise UnsupportedConfigurationError(
                f"metal_ssm requires macOS on Apple Silicon (detected platform={sys.platform!r}).",
                reason="non_macos_platform",
            )

        try:
            objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        except OSError as exc:  # pragma: no cover
            raise UnsupportedConfigurationError(
                f"Failed to load macOS Metal.framework via ctypes: {exc}",
                reason="metal_framework_missing",
            ) from exc

        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p

        metal.MTLCreateSystemDefaultDevice.argtypes = []
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p

        msg_send_addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        if not msg_send_addr:  # pragma: no cover
            raise UnsupportedConfigurationError(
                "Failed to resolve objc_msgSend address from libobjc.A.dylib.",
                reason="objc_msgsend_missing",
            )

        send_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            msg_send_addr
        )
        send_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(
            msg_send_addr
        )
        send_supports_family = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long
        )(msg_send_addr)
        send_u64 = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
            msg_send_addr
        )
        send_void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(msg_send_addr)

        sel_name = objc.sel_registerName(b"name")
        sel_utf8 = objc.sel_registerName(b"UTF8String")
        sel_supports = objc.sel_registerName(b"supportsFamily:")
        sel_max_ws = objc.sel_registerName(b"recommendedMaxWorkingSetSize")
        sel_release = objc.sel_registerName(b"release")

        dev = metal.MTLCreateSystemDefaultDevice()
        if not dev:  # pragma: no cover
            fallback_hw = _fallback_sysctl_apple_silicon()
            if fallback_hw is not None:
                _raw_hw_info = fallback_hw
                return _raw_hw_info
            raise UnsupportedConfigurationError(
                "MTLCreateSystemDefaultDevice() returned NULL; no Metal GPU is available.",
                reason="no_metal_device",
            )

        try:
            ns_name = send_ptr(dev, sel_name)
            raw_cstr = send_cstr(ns_name, sel_utf8) if ns_name else None
            chip_name = raw_cstr.decode("utf-8", errors="replace") if raw_cstr else "Apple GPU"

            detected_tier: TierName | None = None
            apple_family_num = 0
            for fam_enum, fam_num, tier in (
                (_MTL_GPU_FAMILY_APPLE10, 10, "TIER_M5"),
                (_MTL_GPU_FAMILY_APPLE9, 9, "TIER_M2_M4"),
                (_MTL_GPU_FAMILY_APPLE8, 8, "TIER_M2_M4"),
                (_MTL_GPU_FAMILY_APPLE7, 7, "TIER_M1"),
            ):
                if send_supports_family(dev, sel_supports, fam_enum):
                    detected_tier = tier  # type: ignore[assignment]
                    apple_family_num = fam_num
                    break

            if detected_tier is None:  # pragma: no cover
                raise UnsupportedConfigurationError(
                    f"GPU {chip_name!r} does not support MTLGPUFamilyApple7 (M1) or newer.",
                    reason="unsupported_gpu_family",
                )

            max_ws_bytes = int(send_u64(dev, sel_max_ws))
        finally:
            send_void(dev, sel_release)

        _raw_hw_info = _RawHardwareInfo(
            chip_name=chip_name,
            apple_gpu_family=apple_family_num,
            detected_tier=detected_tier,
            recommended_max_working_set_bytes=max_ws_bytes,
            has_live_metal_device=True,
        )
        return _raw_hw_info


def has_live_metal_device() -> bool:
    """Return ``True`` iff ``MTLCreateSystemDefaultDevice()`` returned a live GPU handle."""
    return _probe_metal_hardware().has_live_metal_device


def _is_module_blocked(mod_name: str) -> bool:
    return mod_name in sys.modules and sys.modules[mod_name] is None


def _probe_mlx_once(*, import_if_needed: bool = False) -> int | None:
    global _mlx_probed, _mlx_metal_version
    if _mlx_probed:
        return _mlx_metal_version

    if not _probe_metal_hardware().has_live_metal_device:
        return None

    if _is_module_blocked("mlx") or _is_module_blocked("mlx.core"):
        return None

    mx: Any = sys.modules.get("mlx.core")
    if mx is None:
        if not import_if_needed:
            return None
        try:
            mx = importlib.import_module("mlx.core")
        except ImportError:
            return None

    with _probe_lock:
        if _mlx_probed:
            return _mlx_metal_version
        try:
            if not mx.metal.is_available():
                _mlx_probed = True
                _mlx_metal_version = None
                return None
            kernel = mx.fast.metal_kernel(
                name="metal_ssm_probe_mlx_version",
                input_names=["dummy"],
                output_names=["out"],
                source="out[0] = uint(__METAL_VERSION__);",
                header="",
            )
            dummy = mx.zeros((1,), dtype=mx.uint32)
            outputs = kernel(
                inputs=[dummy],
                grid=(1, 1, 1),
                threadgroup=(1, 1, 1),
                output_shapes=[(1,)],
                output_dtypes=[mx.uint32],
            )
            mx.eval(outputs[0])
            _mlx_metal_version = int(outputs[0].item())
        except (RuntimeError, ValueError, TypeError, AttributeError, OSError):
            _mlx_metal_version = None
        finally:
            _mlx_probed = True
        return _mlx_metal_version


_TORCH_PROBE_MSL = """
#include <metal_stdlib>
using namespace metal;

kernel void metal_ssm_probe_torch(
    const device int* sliced_in [[buffer(0)]],
    device int* out [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        out[0] = int(__METAL_VERSION__);
        out[1] = sliced_in[0];
    }
}
"""


def _probe_torch_once(*, import_if_needed: bool = False) -> tuple[int | None, bool]:
    global _torch_probed, _torch_metal_version, _torch_applies_storage_offset
    if _torch_probed:
        return _torch_metal_version, _torch_applies_storage_offset

    if not _probe_metal_hardware().has_live_metal_device:
        return None, _torch_applies_storage_offset

    if _is_module_blocked("torch"):
        return None, _torch_applies_storage_offset

    torch_mod: Any = sys.modules.get("torch")
    if torch_mod is None:
        if not import_if_needed:
            return None, _torch_applies_storage_offset
        try:
            torch_mod = importlib.import_module("torch")
        except ImportError:
            return None, _torch_applies_storage_offset

    with _probe_lock:
        if _torch_probed:
            return _torch_metal_version, _torch_applies_storage_offset
        try:
            if not torch_mod.backends.mps.is_available():
                _torch_probed = True
                _torch_metal_version = None
                return None, _torch_applies_storage_offset
            lib = torch_mod.mps.compile_shader(_TORCH_PROBE_MSL)
            base = torch_mod.tensor([111, 222, 333], dtype=torch_mod.int32, device="mps")
            sliced = base[1:]
            out = torch_mod.zeros((2,), dtype=torch_mod.int32, device="mps")
            lib.metal_ssm_probe_torch(sliced, out, threads=(1, 1, 1), group_size=(1, 1, 1))
            vals = out.cpu().tolist()
            _torch_metal_version = int(vals[0])
            _torch_applies_storage_offset = int(vals[1]) == 222
        except (RuntimeError, ValueError, TypeError, AttributeError, OSError):
            _torch_metal_version = None
        finally:
            _torch_probed = True
        return _torch_metal_version, _torch_applies_storage_offset


def resolve_tier(
    framework: str | None = None,
    config: RuntimeConfig | None = None,
) -> tuple[TierName, TierName]:
    """Return ``(requested_tier, effective_tier)``, validating ``force_tier <= detected_tier``."""
    cfg = config if config is not None else get_config()
    hw = _probe_metal_hardware()

    if cfg.force_tier is not None:
        forced = normalize_tier(cfg.force_tier)
        assert forced is not None
        if TIER_RANK[forced] > TIER_RANK[hw.detected_tier]:
            raise UnsupportedConfigurationError(
                f"METAL_SSM_FORCE_TIER={forced!r} exceeds host GPU capability "
                f"{hw.detected_tier!r} ({hw.chip_name}).",
                framework=framework or "",
                tier=forced,
                reason="force_tier_exceeds_detected_tier",
            )
        requested_tier: TierName = forced
    else:
        requested_tier = hw.detected_tier

    effective_tier: TierName = requested_tier
    if requested_tier == "TIER_M5":
        fw = framework.strip().lower() if framework else ""
        if fw == "mlx":
            mlx_ver = _probe_mlx_once(import_if_needed=True)
            if mlx_ver is not None and mlx_ver < 400:
                effective_tier = "TIER_M2_M4"
        elif fw == "torch":
            torch_ver, _ = _probe_torch_once(import_if_needed=True)
            if torch_ver is not None and torch_ver < 400:
                effective_tier = "TIER_M2_M4"
        else:
            mlx_ver = _probe_mlx_once(import_if_needed=False)
            torch_ver, _ = _probe_torch_once(import_if_needed=False)
            known_versions = [v for v in (mlx_ver, torch_ver) if v is not None]
            if known_versions and max(known_versions) < 400:
                effective_tier = "TIER_M2_M4"

    return requested_tier, effective_tier


def ensure_framework_probed(framework: Literal["mlx", "torch"]) -> DeviceInfo:
    """Run the one-time shader compiler probe for ``framework`` and return ``DeviceInfo``."""
    if framework == "mlx":
        _probe_mlx_once(import_if_needed=True)
    elif framework == "torch":
        _probe_torch_once(import_if_needed=True)
    else:
        raise UnsupportedConfigurationError(
            f"Unknown framework {framework!r}; expected 'mlx' or 'torch'.",
            framework=framework,
            reason="unknown_framework",
        )
    return get_device_info()


def get_device_info() -> DeviceInfo:
    """Return ``DeviceInfo`` for the system Metal GPU without eagerly importing frameworks."""
    hw = _probe_metal_hardware()
    mlx_ver = _probe_mlx_once(import_if_needed=False)
    torch_ver, torch_offset_ok = _probe_torch_once(import_if_needed=False)
    _, effective_tier = resolve_tier(framework=None)

    known_versions = [v for v in (mlx_ver, torch_ver) if v is not None]
    compiler_supports_bf16 = all(v >= 310 for v in known_versions) if known_versions else True
    compiler_supports_m4 = any(v >= 400 for v in known_versions) if known_versions else True

    supports_native_bf16 = effective_tier in ("TIER_M2_M4", "TIER_M5") and compiler_supports_bf16
    supports_metal4_tensor_ops = effective_tier == "TIER_M5" and compiler_supports_m4

    return DeviceInfo(
        chip_name=hw.chip_name,
        apple_gpu_family=hw.apple_gpu_family,
        detected_tier=hw.detected_tier,
        effective_tier=effective_tier,
        mlx_metal_version=mlx_ver,
        torch_metal_version=torch_ver,
        torch_applies_storage_offset=torch_offset_ok,
        supports_native_bf16=supports_native_bf16,
        supports_metal4_tensor_ops=supports_metal4_tensor_ops,
        recommended_max_working_set_bytes=hw.recommended_max_working_set_bytes,
    )


def _is_framework_available(framework: str) -> bool:
    if not _probe_metal_hardware().has_live_metal_device:
        return False
    if framework == "mlx":
        if _is_module_blocked("mlx") or _is_module_blocked("mlx.core"):
            return False
        try:
            mx = importlib.import_module("mlx.core")
            return bool(mx.metal.is_available())
        except (ImportError, AttributeError, RuntimeError, OSError):
            return False
    if framework == "torch":
        if _is_module_blocked("torch"):
            return False
        try:
            torch_mod = importlib.import_module("torch")
            return bool(torch_mod.backends.mps.is_available())
        except (ImportError, AttributeError, RuntimeError, OSError):
            return False
    return False


def is_supported(
    op: str,
    *,
    framework: str,
    dtype: str,
    backward: bool = False,
    varlen: bool = False,
    quant_mode: str = "none",
    conv_width: int = 4,
    chunk_size: int = 64,
) -> bool:
    """Check whether an operator configuration is supported on the current Apple GPU."""
    # Always validate force_tier <= detected_tier first (raises UnsupportedConfigurationError).
    fw_norm = framework.strip().lower()
    resolve_tier(framework=fw_norm if fw_norm in ("mlx", "torch") else None)

    op_norm = op.strip().lower()
    if op_norm not in _SUPPORTED_OPS:
        return False

    if fw_norm not in ("mlx", "torch"):
        return False

    if not _is_framework_available(fw_norm):
        return False

    dtype_norm = _DTYPE_ALIASES.get(dtype.strip().lower())
    if dtype_norm is None:
        return False

    if conv_width < 1 or conv_width > 4:
        return False

    if chunk_size < 64 or chunk_size % 64 != 0:
        return False

    if varlen and op_norm in _STEP_OPS:
        return False

    valid_quant_modes = (
        {"none", "int8_sym_g64"} if backward else {"none", "int8_sym_g64", "uint4_asym_g64"}
    )
    return quant_mode in valid_quant_modes
