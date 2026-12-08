"""Unified-memory prefix-state cache, quantization codecs, and ``safetensors`` serializer."""

from __future__ import annotations

import importlib
import json
import math
import os
import struct
import sys
from array import array
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

from metal_ssm.config import get_config
from metal_ssm.device import has_live_metal_device
from metal_ssm.exceptions import InvalidInputLayoutError, UnsupportedConfigurationError
from metal_ssm.telemetry import get_memory_ledger

__all__ = [
    "CacheQuantMode",
    "HybridSSMStateCache",
    "PrefixStateCache",
    "decode_state_array",
    "dumps_safetensors",
    "encode_state_array",
    "loads_safetensors",
    "make_prompt_cache",
    "philox4x32_10_uniform",
]

CacheQuantMode = Literal["none", "int8_sym_g64", "uint4_asym_g64"]
TargetFramework = Literal["mlx", "torch", "numpy", "python"]

_GROUP_SIZE = 64
_VALID_CACHE_QUANT_MODES: frozenset[str] = frozenset({"none", "int8_sym_g64", "uint4_asym_g64"})

_DTYPE_NORM: dict[str, str] = {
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
    "float64": "fp32",
}

_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "I64": 8,
}


def _is_module_blocked(name: str) -> bool:
    return name in sys.modules and sys.modules[name] is None


# ---------------------------------------------------------------------------
# IEEE-754 fp16 / bf16 <-> fp32 helpers & Philox-4x32-10 PRNG (pure stdlib)
# ---------------------------------------------------------------------------


def _f32_to_bf16_u16(val: float) -> int:
    raw = int(struct.unpack("<I", struct.pack("<f", val))[0])
    if not math.isnan(val):
        raw = (raw + 0x7FFF + ((raw >> 16) & 1)) & 0xFFFFFFFF
    return (raw >> 16) & 0xFFFF


def _bf16_u16_to_f32(bits16: int) -> float:
    raw32 = (bits16 & 0xFFFF) << 16
    val: float = struct.unpack("<f", struct.pack("<I", raw32))[0]
    return val


def _f32_list_to_f16_bytes(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def _f16_bytes_to_f32_list(buf: bytes) -> list[float]:
    count = len(buf) // 2
    if count == 0:
        return []
    return list(struct.unpack(f"<{count}e", buf))


def _f32_list_to_bf16_bytes(vals: Sequence[float]) -> bytes:
    u16_arr = array("H", (_f32_to_bf16_u16(v) for v in vals))
    if sys.byteorder != "little":  # pragma: no cover
        u16_arr.byteswap()
    return u16_arr.tobytes()


def _bf16_bytes_to_f32_list(buf: bytes) -> list[float]:
    u16_arr = array("H")
    u16_arr.frombytes(buf)
    if sys.byteorder != "little":  # pragma: no cover
        u16_arr.byteswap()
    return [_bf16_u16_to_f32(v) for v in u16_arr]


def _f32_list_to_f32_bytes(vals: Sequence[float]) -> bytes:
    f_arr = array("f", vals)
    if sys.byteorder != "little":  # pragma: no cover
        f_arr.byteswap()
    return f_arr.tobytes()


def _f32_bytes_to_f32_list(buf: bytes) -> list[float]:
    f_arr = array("f")
    f_arr.frombytes(buf)
    if sys.byteorder != "little":  # pragma: no cover
        f_arr.byteswap()
    return list(f_arr)


def _rne_int(x: float) -> int:
    """Round-to-nearest-even integer matching MSL ``rint(x)``."""
    return round(x)


def philox4x32_10_uniform(
    seed: int, subsequence: int, offset: int
) -> tuple[float, float, float, float]:
    """Deterministic Philox-4x32-10 PRNG matching ``common/state_codec.h``."""
    m0 = 0xD2511F53
    m1 = 0xCD9E8D57
    w0 = 0x9E3779B9
    w1 = 0xBB67AE85

    c0 = offset & 0xFFFFFFFF
    c1 = (offset >> 32) & 0xFFFFFFFF
    c2 = subsequence & 0xFFFFFFFF
    c3 = (subsequence >> 32) & 0xFFFFFFFF
    k0 = seed & 0xFFFFFFFF
    k1 = (seed >> 32) & 0xFFFFFFFF

    for _ in range(10):
        p0 = m0 * c0
        lo0 = p0 & 0xFFFFFFFF
        hi0 = (p0 >> 32) & 0xFFFFFFFF

        p1 = m1 * c2
        lo1 = p1 & 0xFFFFFFFF
        hi1 = (p1 >> 32) & 0xFFFFFFFF

        c0, c1, c2, c3 = (
            hi1 ^ c1 ^ k0,
            lo1,
            hi0 ^ c3 ^ k1,
            lo0,
        )
        k0 = (k0 + w0) & 0xFFFFFFFF
        k1 = (k1 + w1) & 0xFFFFFFFF

    inv_2p32 = 1.0 / 4294967296.0
    return (
        ((c0 + 0.5) * inv_2p32),
        ((c1 + 0.5) * inv_2p32),
        ((c2 + 0.5) * inv_2p32),
        ((c3 + 0.5) * inv_2p32),
    )


# ---------------------------------------------------------------------------
# Pure-stdlib + safetensors-compatible wire serializer / deserializer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawSafeTensor:
    """In-memory unswizzled little-endian buffer entry for ``safetensors`` serialization."""

    dtype: str  # "F32", "F16", "BF16", "I8", "U8"
    shape: tuple[int, ...]
    data: bytes


def dumps_safetensors(
    tensors: Mapping[str, RawSafeTensor],
    metadata: Mapping[str, str] | None = None,
) -> bytes:
    """Serialize ``RawSafeTensor`` buffers into canonical ``safetensors`` binary wire format."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offset = 0
    payload_chunks: list[bytes] = []
    for name in sorted(tensors.keys()):
        entry = tensors[name]
        elem_bytes = _SAFETENSORS_DTYPE_BYTES.get(entry.dtype)
        if elem_bytes is None:
            raise UnsupportedConfigurationError(
                f"Unsupported safetensors dtype {entry.dtype!r} for tensor {name!r}.",
                dtype=entry.dtype,
                reason="unsupported_safetensors_dtype",
            )
        expected_len = math.prod(entry.shape) * elem_bytes
        if len(entry.data) != expected_len:
            raise InvalidInputLayoutError(
                f"Byte length mismatch for {name!r}: "
                f"got {len(entry.data)}, expected {expected_len}.",
                name=name,
                shape=entry.shape,
                dtype=entry.dtype,
            )
        end_offset = offset + expected_len
        header[name] = {
            "dtype": entry.dtype,
            "shape": list(entry.shape),
            "data_offsets": [offset, end_offset],
        }
        payload_chunks.append(entry.data)
        offset = end_offset

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (8 - (len(header_bytes) % 8)) % 8
    if pad_len:
        header_bytes += b" " * pad_len

    prefix = struct.pack("<Q", len(header_bytes))
    return prefix + header_bytes + b"".join(payload_chunks)


def loads_safetensors(
    blob: bytes | bytearray | memoryview,
) -> tuple[dict[str, RawSafeTensor], dict[str, str]]:
    """Parse canonical ``safetensors`` binary wire format into ``(tensors, metadata)``."""
    mv = memoryview(blob)
    if len(mv) < 8:
        raise InvalidInputLayoutError("Invalid safetensors payload: fewer than 8 bytes.")
    header_len = struct.unpack("<Q", mv[:8])[0]
    header_end = 8 + header_len
    if header_end > len(mv):
        raise InvalidInputLayoutError(
            f"Corrupt safetensors header length {header_len} exceeding payload size {len(mv)}."
        )
    raw_header = json.loads(bytes(mv[8:header_end]).decode("utf-8"))
    if not isinstance(raw_header, dict):
        raise InvalidInputLayoutError("Invalid safetensors JSON header: expected JSON object.")

    metadata_raw = raw_header.get("__metadata__", {})
    metadata: dict[str, str] = (
        {str(k): str(v) for k, v in metadata_raw.items()} if isinstance(metadata_raw, dict) else {}
    )

    body = mv[header_end:]
    tensors: dict[str, RawSafeTensor] = {}
    for name, desc in raw_header.items():
        if name == "__metadata__":
            continue
        if not isinstance(desc, dict):
            raise InvalidInputLayoutError(f"Invalid tensor descriptor for {name!r}.")
        dtype = str(desc["dtype"])
        shape = tuple(int(d) for d in desc["shape"])
        start, end = int(desc["data_offsets"][0]), int(desc["data_offsets"][1])
        if start < 0 or end < start or end > len(body):
            raise InvalidInputLayoutError(
                f"Out-of-bounds safetensors data_offsets={[start, end]} for {name!r}."
            )
        tensors[name] = RawSafeTensor(dtype=dtype, shape=shape, data=bytes(body[start:end]))

    return tensors, metadata


# ---------------------------------------------------------------------------
# Framework-agnostic tensor extraction & reconstruction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ExtractedArray:
    values_f32: list[float]
    orig_shape: tuple[int, ...]
    orig_dtype: str
    source_framework: TargetFramework


def _flatten_nested(obj: Any) -> tuple[list[float], tuple[int, ...]]:
    if not isinstance(obj, (list, tuple)):
        return [float(obj)], ()
    if len(obj) == 0:
        return [], (0,)
    sub_vals: list[float] = []
    first_shape: tuple[int, ...] | None = None
    for item in obj:
        vals, sub_shape = _flatten_nested(item)
        if first_shape is None:
            first_shape = sub_shape
        elif sub_shape != first_shape:
            raise InvalidInputLayoutError("Ragged nested sequence cannot be cached as a tensor.")
        sub_vals.extend(vals)
    assert first_shape is not None
    return sub_vals, (len(obj),) + first_shape


def _reshape_nested(flat: Sequence[float], shape: tuple[int, ...]) -> Any:
    if len(shape) == 0:
        return float(flat[0])
    if len(shape) == 1:
        return [float(v) for v in flat[: shape[0]]]
    stride = math.prod(shape[1:])
    return [
        _reshape_nested(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])
    ]


def _extract_array(tensor: Any) -> _ExtractedArray:
    cls_mod = type(tensor).__module__
    if cls_mod.startswith("torch"):
        torch_mod = sys.modules["torch"]
        orig_dt = _DTYPE_NORM.get(str(tensor.dtype), "fp32")
        shape = tuple(int(d) for d in tensor.shape)
        flat_f32 = tensor.detach().to(device="cpu", dtype=torch_mod.float32).contiguous().view(-1)
        return _ExtractedArray(
            values_f32=[float(v) for v in flat_f32.tolist()],
            orig_shape=shape,
            orig_dtype=orig_dt,
            source_framework="torch",
        )

    if cls_mod.startswith("mlx"):
        mx = sys.modules["mlx.core"]
        orig_dt = _DTYPE_NORM.get(str(tensor.dtype), "fp32")
        shape = tuple(int(d) for d in tensor.shape)
        flat_mx = mx.reshape(tensor.astype(mx.float32), (-1,))
        mx.eval(flat_mx)
        return _ExtractedArray(
            values_f32=[float(v) for v in flat_mx.tolist()],
            orig_shape=shape,
            orig_dtype=orig_dt,
            source_framework="mlx",
        )

    if cls_mod.startswith("numpy"):
        np = sys.modules["numpy"]
        orig_dt = _DTYPE_NORM.get(str(tensor.dtype), "fp32")
        shape = tuple(int(d) for d in tensor.shape)
        flat_np = np.asarray(tensor, dtype=np.float32).reshape(-1)
        return _ExtractedArray(
            values_f32=[float(v) for v in flat_np.tolist()],
            orig_shape=shape,
            orig_dtype=orig_dt,
            source_framework="numpy",
        )

    if isinstance(tensor, (list, tuple, int, float)):
        vals, shape = _flatten_nested(tensor)
        return _ExtractedArray(
            values_f32=vals,
            orig_shape=shape,
            orig_dtype="fp32",
            source_framework="python",
        )

    raise InvalidInputLayoutError(
        f"Unsupported state object type {type(tensor)!r} in PrefixStateCache."
    )


def _materialize_array(
    values_f32: list[float],
    shape: tuple[int, ...],
    *,
    target_framework: TargetFramework,
    target_dtype: str,
) -> Any:
    norm_dt = _DTYPE_NORM.get(str(target_dtype).strip().lower(), "fp32")

    # Simulate dtype rounding accurately even on pure-Python / numpy targets
    if norm_dt == "bf16":
        rounded_vals = [_bf16_u16_to_f32(_f32_to_bf16_u16(v)) for v in values_f32]
    elif norm_dt == "fp16":
        rounded_vals = _f16_bytes_to_f32_list(_f32_list_to_f16_bytes(values_f32))
    else:
        rounded_vals = values_f32

    if target_framework == "mlx":
        if _is_module_blocked("mlx") or _is_module_blocked("mlx.core"):
            raise ImportError("Install MLX support via `pip install metal-ssm[mlx]`")
        mx = importlib.import_module("mlx.core")
        mx_dt_map = {"fp16": mx.float16, "bf16": mx.bfloat16, "fp32": mx.float32}
        arr = mx.array(rounded_vals, dtype=mx.float32)
        if shape:
            arr = mx.reshape(arr, shape)
        else:
            arr = mx.reshape(arr, ())
        return arr.astype(mx_dt_map[norm_dt])

    if target_framework == "torch":
        if _is_module_blocked("torch"):
            raise ImportError("Install PyTorch support via `pip install metal-ssm[torch]`")
        torch_mod = importlib.import_module("torch")
        t_dt_map = {
            "fp16": torch_mod.float16,
            "bf16": torch_mod.bfloat16,
            "fp32": torch_mod.float32,
        }
        dev = (
            "mps" if (has_live_metal_device() and torch_mod.backends.mps.is_available()) else "cpu"
        )
        t = torch_mod.tensor(rounded_vals, dtype=torch_mod.float32, device=dev)
        t = t.reshape(shape)
        return t.to(dtype=t_dt_map[norm_dt])

    if target_framework == "numpy":
        if _is_module_blocked("numpy"):
            raise ImportError("numpy is required for target_framework='numpy'")
        np = importlib.import_module("numpy")
        np_dt = np.float16 if norm_dt == "fp16" else np.float32
        return np.asarray(rounded_vals, dtype=np_dt).reshape(shape)

    if target_framework == "python":
        return _reshape_nested(rounded_vals, shape)

    raise UnsupportedConfigurationError(
        f"Unsupported target_framework={target_framework!r}; "
        "expected 'mlx', 'torch', 'numpy', or 'python'.",
        framework=str(target_framework),
        reason="invalid_target_framework",
    )


# ---------------------------------------------------------------------------
# Row-major group-64 state quantization codec (none / int8_sym_g64 / uint4_asym_g64)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EncodedStateEntry:
    """Encoded unswizzled state buffers and metadata for one ``(layer, kind)`` tensor."""

    quant_mode: CacheQuantMode
    orig_dtype: str
    orig_shape: tuple[int, ...]
    source_framework: TargetFramework
    qdata: RawSafeTensor
    scales: RawSafeTensor | None = None
    zero_points: RawSafeTensor | None = None

    @property
    def nbytes(self) -> int:
        total = len(self.qdata.data)
        if self.scales is not None:
            total += len(self.scales.data)
        if self.zero_points is not None:
            total += len(self.zero_points.data)
        return total


def encode_state_array(
    tensor: Any,
    *,
    quant_mode: CacheQuantMode = "int8_sym_g64",
    stochastic: bool = False,
    seed: int = 0,
    subsequence: int = 0,
) -> EncodedStateEntry:
    """Encode a state tensor in unswizzled row-major layout."""
    if quant_mode not in _VALID_CACHE_QUANT_MODES:
        raise UnsupportedConfigurationError(
            f"Unsupported state quant_mode={quant_mode!r}; "
            f"expected one of {sorted(_VALID_CACHE_QUANT_MODES)}.",
            reason="invalid_cache_quant_mode",
        )

    ext = _extract_array(tensor)
    numel = len(ext.values_f32)

    if quant_mode == "none" or numel == 0:
        if ext.orig_dtype == "fp16":
            raw_bytes = _f32_list_to_f16_bytes(ext.values_f32)
            st_dt = "F16"
        elif ext.orig_dtype == "bf16":
            raw_bytes = _f32_list_to_bf16_bytes(ext.values_f32)
            st_dt = "BF16"
        else:
            raw_bytes = _f32_list_to_f32_bytes(ext.values_f32)
            st_dt = "F32"
        return EncodedStateEntry(
            quant_mode="none",
            orig_dtype=ext.orig_dtype,
            orig_shape=ext.orig_shape,
            source_framework=ext.source_framework,
            qdata=RawSafeTensor(dtype=st_dt, shape=ext.orig_shape, data=raw_bytes),
        )

    num_groups = (numel + _GROUP_SIZE - 1) // _GROUP_SIZE
    padded_len = num_groups * _GROUP_SIZE
    padded = list(ext.values_f32)
    if padded_len > numel:
        padded.extend([0.0] * (padded_len - numel))

    if quant_mode == "int8_sym_g64":
        q_i8 = array("b", [0] * padded_len)
        scales_f32: list[float] = []
        for g in range(num_groups):
            base = g * _GROUP_SIZE
            grp = padded[base : base + _GROUP_SIZE]
            amax = max(abs(v) for v in grp)
            scale_raw = (amax / 127.0) if amax > 1e-30 else (1.0 / 127.0)
            # Round scale through fp16 so encoder & decoder use the exact stored fp16 scale!
            scale_f16 = _f16_bytes_to_f32_list(_f32_list_to_f16_bytes([scale_raw]))[0]
            if scale_f16 <= 0.0 or not math.isfinite(scale_f16):
                scale_f16 = 6.103515625e-5
            scales_f32.append(scale_f16)
            inv_scale = 1.0 / scale_f16

            for j in range(_GROUP_SIZE):
                scaled = grp[j] * inv_scale
                if stochastic:
                    rnd4 = philox4x32_10_uniform(seed, subsequence, (base + j) // 4)
                    noise = rnd4[(base + j) & 3] - 0.5
                    q_val = _rne_int(scaled + noise)
                else:
                    q_val = _rne_int(scaled)
                q_i8[base + j] = max(-127, min(127, q_val))

        scales_bytes = _f32_list_to_f16_bytes(scales_f32)
        return EncodedStateEntry(
            quant_mode="int8_sym_g64",
            orig_dtype=ext.orig_dtype,
            orig_shape=ext.orig_shape,
            source_framework=ext.source_framework,
            qdata=RawSafeTensor(
                dtype="I8",
                shape=(num_groups, _GROUP_SIZE),
                data=q_i8.tobytes(),
            ),
            scales=RawSafeTensor(dtype="F16", shape=(num_groups,), data=scales_bytes),
        )

    # uint4_asym_g64: low-nibble-first byte packing (2 uint4 values per byte)
    packed_u8 = bytearray(padded_len // 2)
    scales_u4: list[float] = []
    zeros_u4: list[float] = []
    for g in range(num_groups):
        base = g * _GROUP_SIZE
        grp = padded[base : base + _GROUP_SIZE]
        vmin = min(grp)
        vmax = max(grp)
        span = vmax - vmin
        scale_raw = (span / 15.0) if span > 1e-30 else (1.0 / 15.0)
        scale_f16, zp_f16 = _f16_bytes_to_f32_list(_f32_list_to_f16_bytes([scale_raw, vmin]))
        if scale_f16 <= 0.0 or not math.isfinite(scale_f16):
            scale_f16 = 6.103515625e-5
        scales_u4.append(scale_f16)
        zeros_u4.append(zp_f16)
        inv_scale = 1.0 / scale_f16

        byte_base = base // 2
        for pair_idx in range(_GROUP_SIZE // 2):
            v0 = grp[2 * pair_idx]
            v1 = grp[2 * pair_idx + 1]
            q0 = max(0, min(15, _rne_int((v0 - zp_f16) * inv_scale)))
            q1 = max(0, min(15, _rne_int((v1 - zp_f16) * inv_scale)))
            packed_u8[byte_base + pair_idx] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)

    return EncodedStateEntry(
        quant_mode="uint4_asym_g64",
        orig_dtype=ext.orig_dtype,
        orig_shape=ext.orig_shape,
        source_framework=ext.source_framework,
        qdata=RawSafeTensor(
            dtype="U8",
            shape=(num_groups, _GROUP_SIZE // 2),
            data=bytes(packed_u8),
        ),
        scales=RawSafeTensor(
            dtype="F16",
            shape=(num_groups,),
            data=_f32_list_to_f16_bytes(scales_u4),
        ),
        zero_points=RawSafeTensor(
            dtype="F16",
            shape=(num_groups,),
            data=_f32_list_to_f16_bytes(zeros_u4),
        ),
    )


def decode_state_array(
    entry: EncodedStateEntry,
    *,
    target_framework: TargetFramework | None = None,
    target_dtype: str | None = None,
) -> Any:
    """Decode an ``EncodedStateEntry`` into ``target_framework`` and ``target_dtype``."""
    fw = target_framework if target_framework is not None else entry.source_framework
    dt = target_dtype if target_dtype is not None else entry.orig_dtype
    numel = math.prod(entry.orig_shape)

    if entry.quant_mode == "none" or numel == 0:
        if entry.qdata.dtype == "F16":
            vals = _f16_bytes_to_f32_list(entry.qdata.data)
        elif entry.qdata.dtype == "BF16":
            vals = _bf16_bytes_to_f32_list(entry.qdata.data)
        elif entry.qdata.dtype == "F32":
            vals = _f32_bytes_to_f32_list(entry.qdata.data)
        else:
            raise InvalidInputLayoutError(
                f"Unexpected unquantized qdata dtype {entry.qdata.dtype!r}."
            )
        return _materialize_array(
            vals[:numel],
            entry.orig_shape,
            target_framework=fw,
            target_dtype=dt,
        )

    if entry.quant_mode == "int8_sym_g64":
        if entry.scales is None:
            raise InvalidInputLayoutError("Missing scales buffer for int8_sym_g64 state entry.")
        scales = _f16_bytes_to_f32_list(entry.scales.data)
        q_i8 = array("b")
        q_i8.frombytes(entry.qdata.data)
        num_groups = len(scales)
        decoded: list[float] = [0.0] * (num_groups * _GROUP_SIZE)
        for g in range(num_groups):
            sc = scales[g]
            base = g * _GROUP_SIZE
            for j in range(_GROUP_SIZE):
                decoded[base + j] = float(q_i8[base + j]) * sc
        return _materialize_array(
            decoded[:numel],
            entry.orig_shape,
            target_framework=fw,
            target_dtype=dt,
        )

    if entry.quant_mode == "uint4_asym_g64":
        if entry.scales is None or entry.zero_points is None:
            raise InvalidInputLayoutError(
                "Missing scales or zero_points buffer for uint4_asym_g64 state entry."
            )
        scales = _f16_bytes_to_f32_list(entry.scales.data)
        zeros = _f16_bytes_to_f32_list(entry.zero_points.data)
        packed = entry.qdata.data
        num_groups = len(scales)
        decoded_u4: list[float] = [0.0] * (num_groups * _GROUP_SIZE)
        for g in range(num_groups):
            sc = scales[g]
            zp = zeros[g]
            base = g * _GROUP_SIZE
            byte_base = base // 2
            for pair_idx in range(_GROUP_SIZE // 2):
                bval = packed[byte_base + pair_idx]
                q0 = bval & 0x0F
                q1 = (bval >> 4) & 0x0F
                decoded_u4[base + 2 * pair_idx] = float(q0) * sc + zp
                decoded_u4[base + 2 * pair_idx + 1] = float(q1) * sc + zp
        return _materialize_array(
            decoded_u4[:numel],
            entry.orig_shape,
            target_framework=fw,
            target_dtype=dt,
        )

    raise UnsupportedConfigurationError(
        f"Unsupported encoded quant_mode={entry.quant_mode!r}.",
        reason="unknown_encoded_quant_mode",
    )


# ---------------------------------------------------------------------------
# mlx-lm compatible HybridSSMStateCache & PrefixStateCache
# ---------------------------------------------------------------------------


class HybridSSMStateCache:
    """``mlx-lm``-compatible recurrent prompt cache holding ``[conv_state, ssm_state]``."""

    offset: int

    def __init__(
        self,
        conv_state: Any = None,
        ssm_state: Any = None,
        *,
        offset: int = 0,
    ) -> None:
        self._state: list[Any] = [conv_state, ssm_state]
        self.offset = int(offset)

    @property
    def state(self) -> list[Any]:
        return self._state

    @state.setter
    def state(self, value: Sequence[Any]) -> None:
        items = list(value)
        if len(items) != 2:
            raise InvalidInputLayoutError(
                f"HybridSSMStateCache.state expects 2 elements [conv_state, ssm_state], "
                f"got {len(items)}."
            )
        self._state = items

    @property
    def conv_state(self) -> Any:
        return self._state[0]

    @conv_state.setter
    def conv_state(self, value: Any) -> None:
        self._state[0] = value

    @property
    def ssm_state(self) -> Any:
        return self._state[1]

    @ssm_state.setter
    def ssm_state(self, value: Any) -> None:
        self._state[1] = value

    def is_trimmable(self) -> bool:
        """Recurrent SSM/DeltaNet states cannot be token-trimmed backwards."""
        return False

    def trim(self, n: int) -> int:
        """No-op trim returning ``0`` tokens trimmed per ``mlx-lm`` protocol."""
        _ = n
        return 0

    def empty(self) -> bool:
        return self._state[0] is None and self._state[1] is None

    def reset(self) -> None:
        self._state = [None, None]
        self.offset = 0


def make_prompt_cache(model: Any) -> list[HybridSSMStateCache]:
    """Create a per-layer list of ``HybridSSMStateCache`` objects for ``model``."""
    layers: Any = getattr(model, "layers", None)
    if layers is None and hasattr(model, "model"):
        layers = getattr(model.model, "layers", None)
    if layers is None:
        num_layers = int(getattr(model, "num_hidden_layers", 1))
        return [HybridSSMStateCache() for _ in range(max(1, num_layers))]
    return [HybridSSMStateCache() for _ in layers]


@dataclass
class _CachedPromptRecord:
    layers: list[dict[str, EncodedStateEntry]]
    layout_kind: Literal["dict_list", "tuple_list", "hybrid_list", "single_dict"]
    nbytes: int


class PrefixStateCache:
    """Unified-memory multi-layer recurrent prefix cache with ``safetensors`` portability."""

    def __init__(
        self,
        max_bytes: int | None = None,
        quant_mode: CacheQuantMode = "int8_sym_g64",
    ) -> None:
        if max_bytes is not None and max_bytes < 0:
            raise UnsupportedConfigurationError(
                f"max_bytes must be >= 0 or None, got {max_bytes}.",
                reason="invalid_max_bytes",
            )
        if quant_mode not in _VALID_CACHE_QUANT_MODES:
            raise UnsupportedConfigurationError(
                f"Unsupported PrefixStateCache quant_mode={quant_mode!r}; "
                f"expected one of {sorted(_VALID_CACHE_QUANT_MODES)}.",
                reason="invalid_cache_quant_mode",
            )
        self.max_bytes = max_bytes
        self.quant_mode: CacheQuantMode = quant_mode
        self._records: OrderedDict[str, _CachedPromptRecord] = OrderedDict()
        self._current_bytes: int = 0

    @property
    def current_bytes(self) -> int:
        return self._current_bytes

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, key: object) -> bool:
        return key in self._records

    def _effective_quant_mode(self) -> CacheQuantMode:
        if get_config().disable_state_quant:
            return "none"
        return self.quant_mode

    def _normalize_input_layers(
        self, layer_states: Any
    ) -> tuple[
        list[dict[str, Any]],
        Literal["dict_list", "tuple_list", "hybrid_list", "single_dict"],
    ]:
        if isinstance(layer_states, HybridSSMStateCache):
            return (
                [{"conv": layer_states.conv_state, "ssm": layer_states.ssm_state}],
                "hybrid_list",
            )

        if isinstance(layer_states, Mapping):
            return [dict(layer_states)], "single_dict"

        if isinstance(layer_states, Sequence) and not isinstance(layer_states, (str, bytes)):
            items = list(layer_states)
            if not items:
                return [], "dict_list"
            first = items[0]
            if isinstance(first, HybridSSMStateCache):
                return (
                    [{"conv": it.conv_state, "ssm": it.ssm_state} for it in items],
                    "hybrid_list",
                )
            if isinstance(first, Mapping):
                norm_dicts: list[dict[str, Any]] = []
                for it in items:
                    d: dict[str, Any] = {}
                    if "conv" in it or "conv_state" in it:
                        d["conv"] = it.get("conv", it.get("conv_state"))
                    if "ssm" in it or "ssm_state" in it:
                        d["ssm"] = it.get("ssm", it.get("ssm_state"))
                    for extra_k, extra_v in it.items():
                        if extra_k not in ("conv", "conv_state", "ssm", "ssm_state"):
                            d[str(extra_k)] = extra_v
                    norm_dicts.append(d)
                return norm_dicts, "dict_list"
            if isinstance(first, (tuple, list)) and len(first) == 2:
                return (
                    [{"conv": it[0], "ssm": it[1]} for it in items],
                    "tuple_list",
                )

        raise InvalidInputLayoutError(
            "layer_states must be a sequence of {'conv': ..., 'ssm': ...} dicts, "
            "(conv_state, ssm_state) tuples, or HybridSSMStateCache instances."
        )

    def evict_lru(self) -> str | None:
        """Evict the least-recently-used prefix entry and return its key (or ``None``)."""
        if not self._records:
            return None
        evicted_key, evicted_rec = self._records.popitem(last=False)
        self._current_bytes = max(0, self._current_bytes - evicted_rec.nbytes)
        get_memory_ledger().record_eviction(evicted_rec.nbytes, count=1)
        return evicted_key

    def delete(self, key: str) -> bool:
        """Remove ``key`` from the cache without counting as an eviction."""
        rec = self._records.pop(key, None)
        if rec is None:
            return False
        self._current_bytes = max(0, self._current_bytes - rec.nbytes)
        get_memory_ledger().update_prefix_cache(-rec.nbytes, evicted=False)
        return True

    def clear(self) -> None:
        """Remove all entries from this ``PrefixStateCache``."""
        if self._current_bytes > 0:
            get_memory_ledger().update_prefix_cache(-self._current_bytes, evicted=False)
        self._records.clear()
        self._current_bytes = 0

    def put(self, key: str, layer_states: Any) -> int:
        """Encode and store ``layer_states`` under ``key``, enforcing ``max_bytes`` via LRU."""
        raw_layers, layout_kind = self._normalize_input_layers(layer_states)
        eff_qmode = self._effective_quant_mode()

        encoded_layers: list[dict[str, EncodedStateEntry]] = []
        total_bytes = 0
        for layer_dict in raw_layers:
            enc_dict: dict[str, EncodedStateEntry] = {}
            for slot_name, tensor in layer_dict.items():
                if tensor is None:
                    continue
                slot_key = (
                    "conv"
                    if slot_name in ("conv", "conv_state")
                    else ("ssm" if slot_name in ("ssm", "ssm_state") else slot_name)
                )
                enc_entry = encode_state_array(tensor, quant_mode=eff_qmode)
                enc_dict[slot_key] = enc_entry
                total_bytes += enc_entry.nbytes
            encoded_layers.append(enc_dict)

        if self.max_bytes is not None and total_bytes > self.max_bytes:
            raise UnsupportedConfigurationError(
                f"Single prefix entry ({total_bytes} B) exceeds PrefixStateCache "
                f"max_bytes={self.max_bytes}.",
                reason="entry_exceeds_max_bytes",
            )

        if key in self._records:
            self.delete(key)

        while self.max_bytes is not None and (self._current_bytes + total_bytes) > self.max_bytes:
            if self.evict_lru() is None:
                break

        self._records[key] = _CachedPromptRecord(
            layers=encoded_layers,
            layout_kind=layout_kind,
            nbytes=total_bytes,
        )
        self._records.move_to_end(key, last=True)
        self._current_bytes += total_bytes
        get_memory_ledger().update_prefix_cache(total_bytes)
        return total_bytes

    def get(
        self,
        key: str,
        target_framework: TargetFramework | None = None,
        target_dtype: str | Any | None = None,
    ) -> Any:
        """Decode and return cached states for ``key`` (refreshing LRU recency)."""
        rec = self._records.get(key)
        if rec is None:
            raise KeyError(f"PrefixStateCache key {key!r} not found.")
        self._records.move_to_end(key, last=True)

        dt_str: str | None = str(target_dtype) if target_dtype is not None else None
        decoded_layers: list[dict[str, Any]] = []
        for enc_dict in rec.layers:
            dec_dict: dict[str, Any] = {}
            for slot_name, enc_entry in enc_dict.items():
                dec_dict[slot_name] = decode_state_array(
                    enc_entry,
                    target_framework=target_framework,
                    target_dtype=dt_str,
                )
            decoded_layers.append(dec_dict)

        if rec.layout_kind == "single_dict":
            return decoded_layers[0] if decoded_layers else {}
        if rec.layout_kind == "tuple_list":
            return [(d.get("conv"), d.get("ssm")) for d in decoded_layers]
        if rec.layout_kind == "hybrid_list":
            return [
                HybridSSMStateCache(conv_state=d.get("conv"), ssm_state=d.get("ssm"))
                for d in decoded_layers
            ]
        return decoded_layers

    def save_safetensors(
        self,
        key: str,
        path_or_bytes: str | os.PathLike[str] | BinaryIO | None = None,
    ) -> bytes:
        """Serialize cached ``key`` to ``safetensors`` bytes (and optionally write to a path)."""
        rec = self._records.get(key)
        if rec is None:
            raise KeyError(f"PrefixStateCache key {key!r} not found.")

        st_tensors: dict[str, RawSafeTensor] = {}
        first_entry: EncodedStateEntry | None = None
        for idx, enc_dict in enumerate(rec.layers):
            for slot_name, enc_entry in enc_dict.items():
                if first_entry is None:
                    first_entry = enc_entry
                prefix = f"layer.{idx}.{slot_name}"
                st_tensors[f"{prefix}.qdata"] = enc_entry.qdata
                if enc_entry.scales is not None:
                    st_tensors[f"{prefix}.scales"] = enc_entry.scales
                if enc_entry.zero_points is not None:
                    st_tensors[f"{prefix}.zero_points"] = enc_entry.zero_points

        eff_qmode = (
            first_entry.quant_mode if first_entry is not None else self._effective_quant_mode()
        )
        orig_dtype = first_entry.orig_dtype if first_entry is not None else "bf16"
        orig_shape = json.dumps(list(first_entry.orig_shape)) if first_entry is not None else "[]"

        metadata: dict[str, str] = {
            "schema_version": "1",
            "quant_mode": eff_qmode,
            "orig_dtype": orig_dtype,
            "orig_shape": orig_shape,
            "group_size": str(_GROUP_SIZE),
            "num_layers": str(len(rec.layers)),
            "layout_kind": rec.layout_kind,
        }
        for idx, enc_dict in enumerate(rec.layers):
            for slot_name, enc_entry in enc_dict.items():
                prefix = f"layer.{idx}.{slot_name}"
                metadata[f"{prefix}.quant_mode"] = enc_entry.quant_mode
                metadata[f"{prefix}.orig_dtype"] = enc_entry.orig_dtype
                metadata[f"{prefix}.orig_shape"] = json.dumps(list(enc_entry.orig_shape))
                metadata[f"{prefix}.source_framework"] = enc_entry.source_framework

        payload = dumps_safetensors(st_tensors, metadata=metadata)
        if path_or_bytes is None:
            return payload
        if isinstance(path_or_bytes, (str, os.PathLike)):
            Path(path_or_bytes).write_bytes(payload)
            return payload
        path_or_bytes.write(payload)
        return payload

    def load_safetensors(
        self,
        key: str,
        path_or_bytes: str | os.PathLike[str] | bytes | bytearray | memoryview | BinaryIO,
    ) -> dict[str, str]:
        """Load a ``safetensors`` prefix-state payload into ``key`` and return file metadata."""
        if isinstance(path_or_bytes, (str, os.PathLike)):
            raw_bytes: bytes | bytearray | memoryview = Path(path_or_bytes).read_bytes()
        elif isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
            raw_bytes = path_or_bytes
        else:
            raw_bytes = path_or_bytes.read()

        st_tensors, metadata = loads_safetensors(raw_bytes)
        schema_ver = metadata.get("schema_version")
        if schema_ver != "1":
            raise InvalidInputLayoutError(
                f"Unsupported PrefixStateCache safetensors schema_version={schema_ver!r}; "
                "expected '1'."
            )
        global_qmode = metadata.get("quant_mode", "none")
        if global_qmode not in _VALID_CACHE_QUANT_MODES:
            raise UnsupportedConfigurationError(
                f"Unsupported safetensors quant_mode={global_qmode!r}.",
                reason="invalid_safetensors_quant_mode",
            )

        num_layers = int(metadata.get("num_layers", "0"))
        layout_raw = metadata.get("layout_kind", "dict_list")
        layout_kind: Literal["dict_list", "tuple_list", "hybrid_list", "single_dict"] = (
            layout_raw  # type: ignore[assignment]
            if layout_raw in ("dict_list", "tuple_list", "hybrid_list", "single_dict")
            else "dict_list"
        )

        # Discover layer indices and slots from tensor names if num_layers was omitted
        discovered_slots: dict[int, set[str]] = {}
        for tname in st_tensors:
            parts = tname.split(".")
            if len(parts) >= 4 and parts[0] == "layer" and parts[1].isdigit():
                l_idx = int(parts[1])
                slot = parts[2]
                discovered_slots.setdefault(l_idx, set()).add(slot)
                num_layers = max(num_layers, l_idx + 1)

        disable_quant = get_config().disable_state_quant
        encoded_layers: list[dict[str, EncodedStateEntry]] = []
        total_bytes = 0

        for idx in range(num_layers):
            enc_dict: dict[str, EncodedStateEntry] = {}
            slots = sorted(discovered_slots.get(idx, set()))
            for slot_name in slots:
                prefix = f"layer.{idx}.{slot_name}"
                qdata = st_tensors.get(f"{prefix}.qdata") or st_tensors.get(f"{prefix}.data")
                if qdata is None:
                    continue
                scales = st_tensors.get(f"{prefix}.scales")
                zeros = st_tensors.get(f"{prefix}.zero_points")

                slot_qmode_str = metadata.get(f"{prefix}.quant_mode", global_qmode)
                if slot_qmode_str not in _VALID_CACHE_QUANT_MODES:
                    raise UnsupportedConfigurationError(
                        f"Invalid slot quant_mode={slot_qmode_str!r} for {prefix}."
                    )
                slot_qmode: CacheQuantMode = slot_qmode_str  # type: ignore[assignment]
                slot_dtype = metadata.get(
                    f"{prefix}.orig_dtype", metadata.get("orig_dtype", "bf16")
                )
                shape_json = metadata.get(f"{prefix}.orig_shape", metadata.get("orig_shape", "[]"))
                slot_shape = tuple(int(d) for d in json.loads(shape_json))
                fw_raw = metadata.get(f"{prefix}.source_framework", "python")
                slot_fw: TargetFramework = (
                    fw_raw  # type: ignore[assignment]
                    if fw_raw in ("mlx", "torch", "numpy", "python")
                    else "python"
                )

                entry = EncodedStateEntry(
                    quant_mode=slot_qmode,
                    orig_dtype=slot_dtype,
                    orig_shape=slot_shape,
                    source_framework=slot_fw,
                    qdata=qdata,
                    scales=scales,
                    zero_points=zeros,
                )

                if disable_quant and entry.quant_mode != "none":
                    dec_py = decode_state_array(
                        entry,
                        target_framework="python",
                        target_dtype=slot_dtype,
                    )
                    reencoded = encode_state_array(dec_py, quant_mode="none")
                    entry = EncodedStateEntry(
                        quant_mode="none",
                        orig_dtype=slot_dtype,
                        orig_shape=slot_shape,
                        source_framework=slot_fw,
                        qdata=reencoded.qdata,
                    )

                enc_dict[slot_name] = entry
                total_bytes += entry.nbytes
            encoded_layers.append(enc_dict)

        if self.max_bytes is not None and total_bytes > self.max_bytes:
            raise UnsupportedConfigurationError(
                f"Loaded safetensors prefix entry ({total_bytes} B) exceeds "
                f"PrefixStateCache max_bytes={self.max_bytes}.",
                reason="entry_exceeds_max_bytes",
            )

        if key in self._records:
            self.delete(key)

        while self.max_bytes is not None and (self._current_bytes + total_bytes) > self.max_bytes:
            if self.evict_lru() is None:
                break

        self._records[key] = _CachedPromptRecord(
            layers=encoded_layers,
            layout_kind=layout_kind,
            nbytes=total_bytes,
        )
        self._records.move_to_end(key, last=True)
        self._current_bytes += total_bytes
        get_memory_ledger().update_prefix_cache(total_bytes)
        return metadata
