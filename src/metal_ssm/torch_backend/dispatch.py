"""PyTorch MPS Metal kernel dispatcher, custom_op, and register_autograd bindings."""

from __future__ import annotations

import contextlib
import math
import struct
import sys
import threading
import warnings
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Literal, cast

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as torch_checkpoint
except ImportError as exc:
    raise ImportError("Install PyTorch support via `pip install metal-ssm[torch]`") from exc

from metal_ssm import _mamba2_bwd as mamba2_bwd
from metal_ssm import _rwkv7_tc as rwkv7_tc
from metal_ssm.config import RuntimeConfig, get_config, should_use_fused_tiles
from metal_ssm.device import ensure_framework_probed, resolve_tier
from metal_ssm.exceptions import (
    InvalidInputLayoutError,
    NumericalFaultError,
    ShaderCacheFrozenError,
    UnsupportedConfigurationError,
)
from metal_ssm.shader_cache import (
    IODtypeName,
    SpecializationKey,
    get_or_compile_shader,
)
from metal_ssm.telemetry import get_memory_ledger, record_dispatch

if TYPE_CHECKING:
    from metal_ssm.config import CheckpointPolicy

ActivationMode = Literal["none", "silu", "swish"]

_CONV1D_SEQ_TILE = 256
_CONV1D_CHAN_TILE = 4
_RMSNORM_TG_SIZE = 256
_RMSNORM_BWD_ROWS_PER_TILE = 16
_MAX_U32 = (1 << 32) - 1

_mps_dtype_lock = threading.Lock()
_mps_bf16_storage_dtype: torch.dtype | None = None
_mps_u32_param_dtype: torch.dtype | None = None


@contextlib.contextmanager
def _trace_cpp_autograd_thread() -> Iterator[None]:
    """Propagate active thread trace hooks onto PyTorch's C++ MPS autograd worker thread."""
    installed = False
    if sys.gettrace() is None:
        hook = threading.gettrace()
        if hook is not None:
            sys.settrace(hook)
            installed = True
    try:
        yield
    finally:
        if installed:
            sys.settrace(None)


_MPS_STORAGE_PROBE_MSL = """
#include <metal_stdlib>
using namespace metal;
kernel void ma_probe_u16_u32(
    const device ushort* in_u16 [[buffer(0)]],
    const device uint* params [[buffer(1)]],
    device ushort* out_u16 [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        out_u16[0] = ushort(uint(in_u16[0]) + params[0]);
    }
}
"""


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _f32_to_u32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _ensure_mps_tensor(t: torch.Tensor, name: str) -> None:
    if t.device.type != "mps":
        raise InvalidInputLayoutError(
            f"Tensor {name!r} must reside on 'mps' device, got device={str(t.device)!r}.",
            name=name,
            shape=tuple(int(d) for d in t.shape),
            strides=tuple(int(s) for s in t.stride()),
            dtype=str(t.dtype),
            device=str(t.device),
        )


def _torch_dtype_to_io_name(dtype: torch.dtype, op_name: str) -> IODtypeName:
    if dtype == torch.float16:
        return "fp16"
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float32:
        return "fp32"
    raise UnsupportedConfigurationError(
        f"Unsupported PyTorch dtype {dtype!r} for {op_name}; "
        "expected float16, bfloat16, or float32.",
        op=op_name,
        framework="torch",
        dtype=str(dtype),
        reason="unsupported_dtype",
    )


def _get_mps_storage_dtypes() -> tuple[torch.dtype, torch.dtype]:
    """Probe once whether PyTorch MPS compile_shader accepts uint16/uint32 or int16/int32."""
    global _mps_bf16_storage_dtype, _mps_u32_param_dtype
    if _mps_bf16_storage_dtype is not None and _mps_u32_param_dtype is not None:
        return _mps_bf16_storage_dtype, _mps_u32_param_dtype

    with _mps_dtype_lock:
        if _mps_bf16_storage_dtype is not None and _mps_u32_param_dtype is not None:
            return _mps_bf16_storage_dtype, _mps_u32_param_dtype

        lib = torch.mps.compile_shader(_MPS_STORAGE_PROBE_MSL)
        u16_candidates = [getattr(torch, "uint16", torch.int16), torch.int16]
        u32_candidates = [getattr(torch, "uint32", torch.int32), torch.int32]

        chosen_16 = torch.int16
        chosen_32 = torch.int32
        found = False
        for dt16 in u16_candidates:
            for dt32 in u32_candidates:
                try:
                    a = torch.zeros((1,), dtype=dt16, device="mps")
                    p = torch.tensor([1], dtype=dt32, device="mps")
                    o = torch.zeros((1,), dtype=dt16, device="mps")
                    lib.ma_probe_u16_u32(a, p, o, threads=(1, 1, 1), group_size=(1, 1, 1))
                    chosen_16 = dt16
                    chosen_32 = dt32
                    found = True
                    break
                except (RuntimeError, TypeError, ValueError):
                    found = False
            if found:
                break

        _mps_bf16_storage_dtype = chosen_16
        _mps_u32_param_dtype = chosen_32
        return chosen_16, chosen_32


# Uploading a host tensor to MPS flushes the pending command buffer and costs about 0.2 ms,
# more than a whole decode-step kernel. Parameter buffers are small, read-only kernel inputs
# and a decode loop asks for the same one every token, so they are uploaded once and shared.
_PARAMS_TENSOR_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_PARAMS_TENSOR_CACHE_MAX = 512


def _make_params_tensor(values: list[int], device: torch.device) -> torch.Tensor:
    """Read-only uint32 parameter buffer for a kernel; callers must not write to it."""
    key = (str(device), *values)
    cached = _PARAMS_TENSOR_CACHE.get(key)
    if cached is not None:
        return cached
    _, param_dtype = _get_mps_storage_dtypes()
    if param_dtype == torch.int32:
        signed_vals = [(v - (1 << 32)) if v >= (1 << 31) else int(v) for v in values]
        params = torch.tensor(signed_vals, dtype=torch.int32, device=device)
    else:
        params = torch.tensor(values, dtype=param_dtype, device=device)
    if len(_PARAMS_TENSOR_CACHE) >= _PARAMS_TENSOR_CACHE_MAX:
        _PARAMS_TENSOR_CACHE.clear()
    _PARAMS_TENSOR_CACHE[key] = params
    return params


def _needs_bf16_bitcast(io_dtype: IODtypeName, effective_tier: str) -> bool:
    if io_dtype != "bf16":
        return False
    if effective_tier == "TIER_M1":
        return True
    dev_info = ensure_framework_probed("torch")
    return dev_info.torch_metal_version is not None and dev_info.torch_metal_version < 310


def _prepare_strided_view(t: torch.Tensor) -> torch.Tensor:
    dev_info = ensure_framework_probed("torch")
    if not dev_info.torch_applies_storage_offset and t.storage_offset() != 0:
        return t.contiguous()
    if any(s < 0 or s > _MAX_U32 for s in t.stride()):
        return t.contiguous()
    return t


def _to_kernel_io(t: torch.Tensor, *, bitcast_bf16: bool, force_contiguous: bool) -> torch.Tensor:
    target = t.contiguous() if force_contiguous else _prepare_strided_view(t)
    if not bitcast_bf16:
        return target
    bf16_storage_dt, _ = _get_mps_storage_dtypes()
    return target.view(bf16_storage_dt)


def _alloc_kernel_io(
    shape: tuple[int, ...],
    *,
    orig_dtype: torch.dtype,
    bitcast_bf16: bool,
    device: torch.device,
    zero_init: bool = False,
) -> torch.Tensor:
    if bitcast_bf16:
        bf16_storage_dt, _ = _get_mps_storage_dtypes()
        return (
            torch.zeros(shape, dtype=bf16_storage_dt, device=device)
            if zero_init
            else torch.empty(shape, dtype=bf16_storage_dt, device=device)
        )
    return (
        torch.zeros(shape, dtype=orig_dtype, device=device)
        if zero_init
        else torch.empty(shape, dtype=orig_dtype, device=device)
    )


def _from_kernel_io(
    t: torch.Tensor, *, orig_dtype: torch.dtype, bitcast_bf16: bool
) -> torch.Tensor:
    if bitcast_bf16:
        return t.view(torch.bfloat16)
    return t if t.dtype == orig_dtype else t.to(orig_dtype)


def _check_torch_finite(tensors: tuple[torch.Tensor | None, ...], op_name: str) -> None:
    torch.mps.synchronize()
    for t in tensors:
        if t is not None and t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
            raise NumericalFaultError(
                op=op_name,
                detail="Non-finite values (NaN or Inf) detected in PyTorch MPS output.",
            )


def _check_cu_seqlens_faults_torch(cu_seqlens: torch.Tensor, seq_len: int, op_name: str) -> None:
    cu_i64 = cu_seqlens.to(torch.int64).contiguous()
    num_seqs = int(cu_i64.shape[0]) - 1
    if num_seqs < 0 or cu_i64.numel() == 0:
        raise NumericalFaultError(op=op_name, detail="Empty cu_seqlens.")
    if num_seqs == 0:
        torch.mps.synchronize()
        if int(cu_i64[0].item()) != 0:
            raise NumericalFaultError(op=op_name, detail="cu_seqlens[0] != 0.")
        return
    valid = (cu_i64[0] == 0) & torch.all(cu_i64[1:] >= cu_i64[:-1]) & (cu_i64[-1] <= seq_len)
    torch.mps.synchronize()
    if not bool(valid.item()):
        raise NumericalFaultError(
            op=op_name,
            detail="cu_seqlens failed monotonicity or total_tokens bounds check.",
        )


def _get_torch_shader(
    op_name: str,
    pass_kind: str,
    shader_file: str,
    entry_name: str,
    *,
    effective_tier: str,
    io_dtype: IODtypeName,
    head_dim: int = 64,
    d_state: int = 64,
    conv_width: int = 4,
    state_quant_mode: str = "none",
    has_varlen: bool = False,
    has_silu: bool = True,
    norm_before_gate: bool = True,
) -> tuple[Any, bool]:
    key = SpecializationKey(
        framework="torch",
        op_name=op_name,
        pass_kind=pass_kind,
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
        d_state=d_state,
        chunk_size=64,
        conv_width=conv_width,
        state_quant_mode=state_quant_mode,
        has_varlen=has_varlen,
        has_silu=has_silu,
        norm_before_gate=norm_before_gate,
    )
    return get_or_compile_shader(
        key,
        shader_file=shader_file,
        entry_name=entry_name,
        compiler_fn=lambda msl_src, _entry: torch.mps.compile_shader(msl_src),
    )


def _run_torch_varlen_tile_map(
    cu_seqlens: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    *,
    batch: int,
    seq_len: int,
    t_pad: int,
    num_chunks: int,
    init_state: torch.Tensor | None,
    device: torch.device,
    effective_tier: str,
    requested_tier: str,
    check_faults: bool,
    op_name: str,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    if cu_seqlens is None and seq_idx is None:
        return None, None, batch

    if cu_seqlens is not None:
        _ensure_mps_tensor(cu_seqlens, "cu_seqlens")
        if batch != 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens requires batch == 1, got batch={batch}",
                name="x",
                shape=(batch, seq_len),
                device=str(device),
            )
        if check_faults:
            _check_cu_seqlens_faults_torch(cu_seqlens, seq_len, op_name)
        num_seqs = max(int(cu_seqlens.shape[0]) - 1, 0)
        mode = 1 if cu_seqlens.dtype == torch.int64 else 0
        buf_in = (
            cu_seqlens.contiguous().view(torch.int32)
            if cu_seqlens.dtype == torch.int64
            else cu_seqlens.to(torch.int32).contiguous()
        )
    else:
        assert seq_idx is not None
        _ensure_mps_tensor(seq_idx, "seq_idx")
        num_seqs = int(init_state.shape[0]) if init_state is not None else 0
        mode = 2
        buf_in = _sanitize_torch_seq_idx(seq_idx, num_seqs)

    state_seqs = num_seqs if cu_seqlens is not None else max(num_seqs, batch)
    if num_chunks == 0 or t_pad == 0:
        return (
            torch.empty((batch, 0), dtype=torch.int32, device=device),
            torch.empty((batch, 0), dtype=torch.uint8, device=device),
            state_seqs,
        )

    with torch.autograd.profiler.record_function("metal_ssm::varlen_tile_map"):
        lib, cache_hit = _get_torch_shader(
            "varlen_tile_map",
            "fwd",
            "varlen_tile_map.metal",
            "build_varlen_tile_map",
            effective_tier=effective_tier,
            io_dtype="fp32",
        )
        record_dispatch(
            op_name="varlen_tile_map",
            pass_kind="fwd",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )
        seq_id_out = torch.empty((batch, t_pad), dtype=torch.int32, device=device)
        bndry_out = torch.empty((batch, num_chunks), dtype=torch.uint8, device=device)
        params = _make_params_tensor(
            [mode, batch, num_seqs, seq_len, t_pad, num_chunks], device=device
        )
        lib.build_varlen_tile_map(
            buf_in,
            params,
            seq_id_out,
            bndry_out,
            threads=(num_chunks * 64, batch, 1),
            group_size=(64, 1, 1),
        )
    return seq_id_out, bndry_out, state_seqs


def _sanitize_torch_seq_idx(seq_idx: torch.Tensor, max_seqs: int) -> torch.Tensor:
    if seq_idx.dtype == torch.int64:
        upper = max_seqs - 1 if max_seqs > 0 else 0x7FFFFFFF
        valid = (seq_idx >= 0) & (seq_idx <= upper)
        return torch.where(
            valid,
            seq_idx.clamp(0, 0x7FFFFFFF).to(torch.int32),
            torch.full_like(seq_idx, -1, dtype=torch.int32),
        ).contiguous()
    s32 = seq_idx.to(torch.int32)
    if max_seqs > 0:
        s32 = torch.where((s32 >= 0) & (s32 < max_seqs), s32, torch.full_like(s32, -1))
    return s32.contiguous()


def _compute_torch_varlen_passthrough_mask(
    cu_seqlens: torch.Tensor | None,
    seq_id: torch.Tensor | None,
    *,
    seq_len: int,
    state_batch: int,
    per_batch_state: bool,
    device: torch.device,
) -> torch.Tensor | None:
    if (cu_seqlens is None and seq_id is None) or per_batch_state or state_batch <= 0:
        return None
    if cu_seqlens is not None:
        cu_i64 = cu_seqlens.to(torch.int64)
        starts = cu_i64[:-1]
        ends = cu_i64[1:]
        valid_cu = (cu_i64[0] == 0) & torch.all(ends >= starts) & (cu_i64[-1] <= seq_len)
        return (valid_cu & (ends == starts)).contiguous()
    assert seq_id is not None
    visited = torch.zeros((state_batch + 1,), dtype=torch.bool, device=device)
    active_slice = seq_id[:, :seq_len]
    if active_slice.numel() > 0:
        idx = (active_slice + 1).reshape(-1).clamp(0, state_batch).to(torch.int64)
        visited.scatter_(0, idx, True)
    return (~visited[1:]).contiguous()


def _apply_torch_state_passthrough(
    tensor: torch.Tensor,
    fallback: torch.Tensor,
    passthrough_mask: torch.Tensor | None,
) -> torch.Tensor:
    if passthrough_mask is None or tensor.numel() == 0:
        return tensor
    pm = passthrough_mask.view(-1, *([1] * (tensor.ndim - 1)))
    return torch.where(pm, fallback.to(tensor.dtype), tensor)


# =============================================================================
# 1. causal_conv1d & causal_conv1d_update
# =============================================================================


def _build_torch_conv_seq_id(
    cu_seqlens: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    batch: int,
    seq_len: int,
    device: torch.device,
    *,
    init_state: torch.Tensor | None = None,
    check_faults: bool,
    op_name: str,
) -> tuple[torch.Tensor | None, int]:
    if cu_seqlens is None and seq_idx is None:
        return None, batch

    if cu_seqlens is not None:
        _ensure_mps_tensor(cu_seqlens, "cu_seqlens")
        if batch != 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens requires batch == 1, got batch={batch}",
                name="x",
                shape=(batch, seq_len),
                device=str(device),
            )
        if check_faults:
            _check_cu_seqlens_faults_torch(cu_seqlens, seq_len, op_name)
        num_seqs = max(int(cu_seqlens.shape[0]) - 1, 0)
        if num_seqs == 0 or seq_len == 0:
            return torch.full((1, seq_len), -1, dtype=torch.int32, device=device), num_seqs

        cu_i64 = cu_seqlens.to(torch.int64).contiguous()
        starts = cu_i64[:-1]
        ends = cu_i64[1:]
        valid_cu = (cu_i64[0] == 0) & torch.all(ends >= starts) & (cu_i64[-1] <= seq_len)
        tok = torch.arange(seq_len, dtype=torch.int64, device=device)
        raw_sid = torch.searchsorted(ends, tok, right=True).to(torch.int32)
        in_span = valid_cu & (tok < cu_i64[-1])
        sid_1d = torch.where(
            in_span,
            raw_sid,
            torch.full((seq_len,), -1, dtype=torch.int32, device=device),
        )
        return sid_1d.unsqueeze(0).contiguous(), num_seqs

    assert seq_idx is not None
    _ensure_mps_tensor(seq_idx, "seq_idx")
    max_seqs = int(init_state.shape[0]) if init_state is not None else 0
    return _sanitize_torch_seq_idx(seq_idx, max_seqs), batch


def _run_torch_conv_fwd_raw(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    seq_id: torch.Tensor | None,
    passthrough_mask: torch.Tensor | None = None,
    *,
    num_state_seqs: int,
    per_batch_state: bool = False,
    has_silu: bool,
    return_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = get_config()
    orig_dtype = x.dtype
    device = x.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "causal_conv1d")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, seq_len, channels = (int(d) for d in x.shape)
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)
    has_varlen = seq_id is not None
    has_bias = bias is not None
    has_init = initial_state is not None
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs

    with torch.autograd.profiler.record_function("metal_ssm::causal_conv1d_fwd"):
        lib, cache_hit = _get_torch_shader(
            "causal_conv1d",
            "fwd",
            "causal_conv1d.metal",
            "causal_conv1d_fwd",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            conv_width=conv_width,
            has_varlen=has_varlen,
            has_silu=has_silu,
        )
        record_dispatch(
            op_name="causal_conv1d",
            pass_kind="fwd",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

        if batch == 0 or seq_len == 0 or channels == 0:
            empty_out = torch.empty((batch, seq_len, channels), dtype=orig_dtype, device=device)
            if return_final_state:
                empty_fin = (
                    initial_state.clone()
                    if (initial_state is not None and seq_len == 0)
                    else torch.zeros(
                        (state_batch, channels, state_len),
                        dtype=orig_dtype,
                        device=device,
                    )
                )
                return empty_out, empty_fin
            return empty_out, torch.empty((0,), dtype=orig_dtype, device=device)

        x_k = _to_kernel_io(x, bitcast_bf16=bitcast_bf16, force_contiguous=False)
        x_sb, x_sl, x_sc = (int(s) for s in x_k.stride())

        out_k = _alloc_kernel_io(
            (batch, seq_len, channels),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )
        o_sb, o_sl, o_sc = (int(s) for s in out_k.stride())

        dummy_io = _alloc_kernel_io(
            (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
        )
        w_k = _to_kernel_io(weight, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        b_k = (
            _to_kernel_io(bias, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if bias is not None
            else dummy_io
        )
        init_k = (
            _to_kernel_io(initial_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if initial_state is not None
            else dummy_io
        )
        seq_k = (
            seq_id.contiguous()
            if seq_id is not None
            else torch.empty((1,), dtype=torch.int32, device=device)
        )

        if return_final_state and state_len > 0 and state_batch > 0:
            fin_k = _alloc_kernel_io(
                (state_batch, channels, state_len),
                orig_dtype=orig_dtype,
                bitcast_bf16=bitcast_bf16,
                device=device,
                zero_init=has_varlen,
            )
        else:
            fin_k = dummy_io

        num_seq_tiles = max(1, _ceil_div(seq_len, _CONV1D_SEQ_TILE))
        params = _make_params_tensor(
            [
                batch,
                seq_len,
                channels,
                conv_width,
                x_sb,
                x_sl,
                x_sc,
                o_sb,
                o_sl,
                o_sc,
                1 if has_bias else 0,
                1 if has_init else 0,
                1 if return_final_state else 0,
                num_seq_tiles,
                state_batch,
                1 if per_batch_state else 0,
            ],
            device=device,
        )

        threads = (
            _ceil_div(channels, _CONV1D_CHAN_TILE) * 32,
            num_seq_tiles * 4,
            batch,
        )
        lib.causal_conv1d_fwd(
            x_k,
            w_k,
            b_k,
            init_k,
            seq_k,
            params,
            out_k,
            fin_k,
            threads=threads,
            group_size=(32, 4, 1),
        )

        out = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        if return_final_state:
            fin = (
                torch.zeros((state_batch, channels, state_len), dtype=orig_dtype, device=device)
                if (state_len == 0 or state_batch == 0)
                else _from_kernel_io(fin_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
            )
            if has_varlen and initial_state is not None:
                fin = _apply_torch_state_passthrough(fin, initial_state, passthrough_mask)
        else:
            fin = torch.empty((0,), dtype=orig_dtype, device=device)

        if cfg.check_faults:
            _check_torch_finite((out, fin) if return_final_state else (out,), "causal_conv1d")
        return out, fin


def _run_torch_conv_bwd_raw(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    dout: torch.Tensor,
    dfinal_state: torch.Tensor | None,
    seq_id: torch.Tensor | None,
    passthrough_mask: torch.Tensor | None = None,
    *,
    num_state_seqs: int = 0,
    per_batch_state: bool = False,
    has_silu: bool,
    return_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    cfg = get_config()
    orig_dtype = x.dtype
    device = x.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "causal_conv1d")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, seq_len, channels = (int(d) for d in x.shape)
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)
    has_varlen = seq_id is not None
    has_bias = bias is not None
    has_init = initial_state is not None

    with torch.autograd.profiler.record_function("metal_ssm::causal_conv1d_bwd"):
        lib, cache_hit = _get_torch_shader(
            "causal_conv1d",
            "bwd",
            "causal_conv1d.metal",
            "causal_conv1d_bwd_dx_dw",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            conv_width=conv_width,
            has_varlen=has_varlen,
            has_silu=has_silu,
        )
        record_dispatch(
            op_name="causal_conv1d",
            pass_kind="bwd",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

        if batch == 0 or seq_len == 0 or channels == 0:
            dx_z = torch.zeros_like(x)
            dw_z = torch.zeros_like(weight)
            db_z = torch.zeros_like(bias) if bias is not None else None
            if initial_state is not None:
                if return_final_state and dfinal_state is not None and seq_len == 0:
                    di_z = (
                        _apply_torch_state_passthrough(
                            torch.zeros_like(initial_state), dfinal_state, passthrough_mask
                        )
                        if has_varlen
                        else dfinal_state.to(initial_state.dtype)
                    )
                else:
                    di_z = torch.zeros_like(initial_state)
            else:
                di_z = None
            return dx_z, dw_z, db_z, di_z

        x_k = _to_kernel_io(x, bitcast_bf16=bitcast_bf16, force_contiguous=False)
        x_sb, x_sl, x_sc = (int(s) for s in x_k.stride())

        dout_k = _to_kernel_io(dout, bitcast_bf16=bitcast_bf16, force_contiguous=False)
        do_sb, do_sl, do_sc = (int(s) for s in dout_k.stride())

        dummy_io = _alloc_kernel_io(
            (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
        )
        w_k = _to_kernel_io(weight, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        b_k = (
            _to_kernel_io(bias, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if bias is not None
            else dummy_io
        )
        init_k = (
            _to_kernel_io(initial_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if initial_state is not None
            else dummy_io
        )
        dfin_k = (
            _to_kernel_io(dfinal_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if (return_final_state and dfinal_state is not None and state_len > 0)
            else dummy_io
        )
        seq_k = (
            seq_id.contiguous()
            if seq_id is not None
            else torch.empty((1,), dtype=torch.int32, device=device)
        )

        state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs
        num_seq_tiles = max(1, _ceil_div(seq_len, _CONV1D_SEQ_TILE))
        params = _make_params_tensor(
            [
                batch,
                seq_len,
                channels,
                conv_width,
                x_sb,
                x_sl,
                x_sc,
                do_sb,
                do_sl,
                do_sc,
                1 if has_bias else 0,
                1 if has_init else 0,
                1 if return_final_state else 0,
                num_seq_tiles,
                state_batch,
                1 if per_batch_state else 0,
            ],
            device=device,
        )

        dx_k = _alloc_kernel_io(
            (batch, seq_len, channels),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )
        dw_partial = torch.empty(
            (num_seq_tiles, channels, conv_width), dtype=torch.float32, device=device
        )
        dbias_partial = torch.empty((num_seq_tiles, channels), dtype=torch.float32, device=device)
        if initial_state is not None and state_len > 0 and initial_state.numel() > 0:
            dinit_f32 = (
                torch.zeros(initial_state.shape, dtype=torch.float32, device=device)
                if has_varlen
                else torch.empty(initial_state.shape, dtype=torch.float32, device=device)
            )
        else:
            dinit_f32 = torch.empty((1,), dtype=torch.float32, device=device)

        lib.causal_conv1d_bwd_dx_dw(
            x_k,
            w_k,
            b_k,
            init_k,
            dout_k,
            dfin_k,
            seq_k,
            params,
            dx_k,
            dw_partial,
            dbias_partial,
            dinit_f32,
            threads=(_ceil_div(channels, _CONV1D_CHAN_TILE) * 32, num_seq_tiles * 4, 1),
            group_size=(32, 4, 1),
        )

        dx = _from_kernel_io(dx_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        dw = dw_partial.sum(dim=0).to(weight.dtype)
        dbias = dbias_partial.sum(dim=0).to(bias.dtype) if bias is not None else None
        if initial_state is not None:
            if state_len == 0:
                if return_final_state and dfinal_state is not None:
                    dinit = (
                        _apply_torch_state_passthrough(
                            torch.zeros_like(initial_state), dfinal_state, passthrough_mask
                        )
                        if has_varlen
                        else dfinal_state.to(initial_state.dtype)
                    )
                else:
                    dinit = torch.zeros_like(initial_state)
            elif initial_state.numel() == 0:
                dinit = torch.zeros_like(initial_state)
            else:
                dinit = dinit_f32.to(initial_state.dtype)
                if has_varlen and return_final_state and dfinal_state is not None:
                    dinit = _apply_torch_state_passthrough(dinit, dfinal_state, passthrough_mask)
        else:
            dinit = None

        if cfg.check_faults:
            _check_torch_finite((dx, dw, dbias, dinit), "causal_conv1d_bwd")
        return dx, dw, dbias, dinit


def _causal_conv1d_fwd_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    seq_id: torch.Tensor | None,
    passthrough_mask: torch.Tensor | None,
    num_state_seqs: int,
    per_batch_state: bool,
    has_silu: bool,
    return_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_torch_conv_fwd_raw(
        x,
        weight,
        bias,
        initial_state,
        seq_id,
        passthrough_mask,
        num_state_seqs=num_state_seqs,
        per_batch_state=per_batch_state,
        has_silu=has_silu,
        return_final_state=return_final_state,
    )


def _causal_conv1d_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    seq_id: torch.Tensor | None,
    passthrough_mask: torch.Tensor | None,
    num_state_seqs: int,
    per_batch_state: bool,
    has_silu: bool,
    return_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del bias, seq_id, passthrough_mask, per_batch_state, has_silu
    batch, seq_len, channels = (int(d) for d in x.shape)
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs
    out = torch.empty((batch, seq_len, channels), dtype=x.dtype, device=x.device)
    fin = (
        torch.empty((state_batch, channels, state_len), dtype=x.dtype, device=x.device)
        if return_final_state
        else torch.empty((0,), dtype=x.dtype, device=x.device)
    )
    return out, fin


_causal_conv1d_fwd_op: Any = torch.library.custom_op(
    "metal_ssm::_causal_conv1d_fwd", mutates_args=()
)(_causal_conv1d_fwd_impl)
_causal_conv1d_fwd_op.register_fake(_causal_conv1d_fwd_fake)


def _causal_conv1d_setup_ctx(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]
) -> None:
    (
        x,
        weight,
        bias,
        initial_state,
        seq_id,
        passthrough_mask,
        num_seqs,
        per_batch_state,
        has_silu,
        return_final_state,
    ) = inputs
    out, fin = output
    ctx.save_for_backward(x, weight, bias, initial_state, seq_id, passthrough_mask)
    ctx.num_state_seqs = int(num_seqs)
    ctx.per_batch_state = bool(per_batch_state)
    ctx.has_silu = bool(has_silu)
    ctx.return_final_state = bool(return_final_state)
    ctx.out_shape = tuple(int(d) for d in out.shape)
    ctx.fin_shape = tuple(int(d) for d in fin.shape)
    ctx.orig_dtype = x.dtype
    ctx.device = x.device


def _causal_conv1d_autograd_bwd_impl(
    ctx: Any,
    grad_out: torch.Tensor | None,
    grad_fin: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    x, weight, bias, initial_state, seq_id, passthrough_mask = ctx.saved_tensors
    dout = (
        grad_out
        if grad_out is not None
        else torch.zeros(ctx.out_shape, dtype=ctx.orig_dtype, device=ctx.device)
    )
    dfin = (
        grad_fin
        if (ctx.return_final_state and grad_fin is not None)
        else (
            torch.zeros(ctx.fin_shape, dtype=ctx.orig_dtype, device=ctx.device)
            if ctx.return_final_state
            else None
        )
    )
    dx, dw, dbias, dinit = _run_torch_conv_bwd_raw(
        x,
        weight,
        bias,
        initial_state,
        dout,
        dfin,
        seq_id,
        passthrough_mask,
        num_state_seqs=ctx.num_state_seqs,
        per_batch_state=ctx.per_batch_state,
        has_silu=ctx.has_silu,
        return_final_state=ctx.return_final_state,
    )
    return (
        dx if ctx.needs_input_grad[0] else None,
        dw if ctx.needs_input_grad[1] else None,
        dbias if (bias is not None and ctx.needs_input_grad[2]) else None,
        dinit if (initial_state is not None and ctx.needs_input_grad[3]) else None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def _causal_conv1d_autograd_bwd(
    ctx: Any,
    grad_out: torch.Tensor | None,
    grad_fin: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    with _trace_cpp_autograd_thread():
        return _causal_conv1d_autograd_bwd_impl(ctx, grad_out, grad_fin)


_causal_conv1d_fwd_op.register_autograd(
    _causal_conv1d_autograd_bwd, setup_context=_causal_conv1d_setup_ctx
)


def _causal_conv1d_step_impl(
    x_2d: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    has_silu: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = get_config()
    orig_dtype = x_2d.dtype
    device = x_2d.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "causal_conv1d_update")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, channels = int(x_2d.shape[0]), int(x_2d.shape[1])
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)

    with torch.autograd.profiler.record_function("metal_ssm::causal_conv1d_step"):
        lib, cache_hit = _get_torch_shader(
            "causal_conv1d",
            "step",
            "causal_conv1d.metal",
            "causal_conv1d_step",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            conv_width=conv_width,
            has_varlen=False,
            has_silu=has_silu,
        )
        record_dispatch(
            op_name="causal_conv1d_update",
            pass_kind="step",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

        if batch == 0 or channels == 0:
            return (
                torch.empty((batch, channels), dtype=orig_dtype, device=device),
                torch.empty((batch, channels, state_len), dtype=orig_dtype, device=device),
            )

        x_k = _to_kernel_io(x_2d, bitcast_bf16=bitcast_bf16, force_contiguous=False)
        x_sb, x_sc = (int(s) for s in x_k.stride())

        out_k = _alloc_kernel_io(
            (batch, channels),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )
        o_sb, o_sc = (int(s) for s in out_k.stride())

        dummy_io = _alloc_kernel_io(
            (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
        )
        st_k = (
            _to_kernel_io(conv_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if state_len > 0
            else dummy_io
        )
        w_k = _to_kernel_io(weight, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        b_k = (
            _to_kernel_io(bias, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if bias is not None
            else dummy_io
        )
        next_k = (
            _alloc_kernel_io(
                (batch, channels, state_len),
                orig_dtype=orig_dtype,
                bitcast_bf16=bitcast_bf16,
                device=device,
            )
            if state_len > 0
            else dummy_io
        )

        params = _make_params_tensor(
            [
                batch,
                1,
                channels,
                conv_width,
                x_sb,
                channels,
                x_sc,
                o_sb,
                channels,
                o_sc,
                1 if bias is not None else 0,
                1,
                1,
                1,
            ],
            device=device,
        )

        lib.causal_conv1d_step(
            x_k,
            st_k,
            w_k,
            b_k,
            params,
            out_k,
            next_k,
            threads=(_ceil_div(channels, 256) * 256, batch, 1),
            group_size=(256, 1, 1),
        )

        out_2d = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        next_state = (
            _from_kernel_io(next_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
            if state_len > 0
            else torch.empty((batch, channels, 0), dtype=orig_dtype, device=device)
        )

        if cfg.check_faults:
            _check_torch_finite((out_2d, next_state), "causal_conv1d_update")
        return out_2d, next_state


def _causal_conv1d_step_fake(
    x_2d: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    has_silu: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del bias, has_silu
    batch, channels = int(x_2d.shape[0]), int(x_2d.shape[1])
    state_len = max(int(weight.shape[1]) - 1, 0)
    return (
        torch.empty((batch, channels), dtype=x_2d.dtype, device=x_2d.device),
        torch.empty((batch, channels, state_len), dtype=conv_state.dtype, device=x_2d.device),
    )


_causal_conv1d_step_op: Any = torch.library.custom_op(
    "metal_ssm::_causal_conv1d_step", mutates_args=()
)(_causal_conv1d_step_impl)
_causal_conv1d_step_op.register_fake(_causal_conv1d_step_fake)


def _causal_conv1d_step_setup_ctx(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]
) -> None:
    x_2d, conv_state, weight, bias, has_silu = inputs
    out_2d, next_state = output
    ctx.save_for_backward(x_2d, conv_state, weight, bias)
    ctx.has_silu = bool(has_silu)
    ctx.out_shape = tuple(int(d) for d in out_2d.shape)
    ctx.st_shape = tuple(int(d) for d in next_state.shape)
    ctx.orig_dtype = x_2d.dtype
    ctx.device = x_2d.device


def _causal_conv1d_step_autograd_bwd_impl(
    ctx: Any,
    grad_out_2d: torch.Tensor | None,
    grad_next_state: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    x_2d, conv_state, weight, bias = ctx.saved_tensors
    dout_2d = (
        grad_out_2d
        if grad_out_2d is not None
        else torch.zeros(ctx.out_shape, dtype=ctx.orig_dtype, device=ctx.device)
    )
    dfin = (
        grad_next_state
        if grad_next_state is not None
        else torch.zeros(ctx.st_shape, dtype=ctx.orig_dtype, device=ctx.device)
    )
    dx_3d, dw, dbias, dst = _run_torch_conv_bwd_raw(
        x_2d.unsqueeze(1),
        weight,
        bias,
        conv_state,
        dout_2d.unsqueeze(1),
        dfin,
        None,
        has_silu=ctx.has_silu,
        return_final_state=True,
    )
    return (
        dx_3d[:, 0, :] if ctx.needs_input_grad[0] else None,
        dst if ctx.needs_input_grad[1] else None,
        dw if ctx.needs_input_grad[2] else None,
        dbias if (bias is not None and ctx.needs_input_grad[3]) else None,
        None,
    )


def _causal_conv1d_step_autograd_bwd(
    ctx: Any,
    grad_out_2d: torch.Tensor | None,
    grad_next_state: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    with _trace_cpp_autograd_thread():
        return _causal_conv1d_step_autograd_bwd_impl(ctx, grad_out_2d, grad_next_state)


_causal_conv1d_step_op.register_autograd(
    _causal_conv1d_step_autograd_bwd, setup_context=_causal_conv1d_step_setup_ctx
)


def torch_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    activation: ActivationMode = "silu",
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch depthwise causal_conv1d on PyTorch MPS."""
    _ensure_mps_tensor(x, "x")
    _ensure_mps_tensor(weight, "weight")
    if bias is not None:
        _ensure_mps_tensor(bias, "bias")
    if initial_state is not None:
        _ensure_mps_tensor(initial_state, "initial_state")

    cfg = get_config()
    batch, seq_len, _ = (int(d) for d in x.shape)
    seq_id, num_state_seqs = _build_torch_conv_seq_id(
        cu_seqlens,
        seq_idx,
        batch,
        seq_len,
        x.device,
        init_state=initial_state,
        check_faults=cfg.check_faults,
        op_name="causal_conv1d",
    )
    has_silu = activation in ("silu", "swish")
    per_batch_state = seq_idx is not None and initial_state is None
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs
    passthrough_mask = _compute_torch_varlen_passthrough_mask(
        cu_seqlens,
        seq_id,
        seq_len=seq_len,
        state_batch=state_batch,
        per_batch_state=per_batch_state,
        device=x.device,
    )
    out, fin = cast(
        tuple[torch.Tensor, torch.Tensor],
        _causal_conv1d_fwd_op(
            x,
            weight,
            bias,
            initial_state,
            seq_id,
            passthrough_mask,
            num_state_seqs,
            per_batch_state,
            has_silu,
            return_final_state,
        ),
    )
    if return_final_state:
        return out, fin
    return out


def torch_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    activation: ActivationMode = "silu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch L=1 rolling causal_conv1d_update on PyTorch MPS."""
    _ensure_mps_tensor(x, "x")
    _ensure_mps_tensor(conv_state, "conv_state")
    _ensure_mps_tensor(weight, "weight")
    if bias is not None:
        _ensure_mps_tensor(bias, "bias")

    squeeze_seq = x.ndim == 3
    x_2d = x[:, 0, :] if squeeze_seq else x
    has_silu = activation in ("silu", "swish")
    out_2d, next_state = cast(
        tuple[torch.Tensor, torch.Tensor],
        _causal_conv1d_step_op(x_2d, conv_state, weight, bias, has_silu),
    )
    out = out_2d.unsqueeze(1) if squeeze_seq else out_2d
    return out, next_state


# =============================================================================
# 2. rmsnorm_gated
# =============================================================================


def _run_torch_rmsnorm_fwd_raw(
    x_2d: torch.Tensor,
    z_2d: torch.Tensor | None,
    weight: torch.Tensor | None,
    *,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = get_config()
    orig_dtype = x_2d.dtype
    device = x_2d.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "rmsnorm_gated")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    rows, cols = int(x_2d.shape[0]), int(x_2d.shape[1])
    num_groups = cols // group_size

    with torch.autograd.profiler.record_function("metal_ssm::rmsnorm_gated_fwd"):
        lib, cache_hit = _get_torch_shader(
            "rmsnorm_gated",
            "fwd",
            "rmsnorm_gated.metal",
            "rmsnorm_gated_fwd",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            norm_before_gate=norm_before_gate,
        )
        record_dispatch(
            op_name="rmsnorm_gated",
            pass_kind="fwd",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

        if rows == 0 or cols == 0:
            return (
                torch.empty((rows, cols), dtype=orig_dtype, device=device),
                torch.empty((rows, max(num_groups, 1)), dtype=torch.float32, device=device),
            )

        dummy_io = _alloc_kernel_io(
            (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
        )
        x_k = _to_kernel_io(x_2d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        z_k = (
            _to_kernel_io(z_2d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if z_2d is not None
            else dummy_io
        )
        w_k = (
            _to_kernel_io(weight, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if weight is not None
            else dummy_io
        )
        out_k = _alloc_kernel_io(
            (rows, cols),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )
        rstd = torch.empty((rows, num_groups), dtype=torch.float32, device=device)

        params = _make_params_tensor(
            [
                rows,
                cols,
                group_size,
                _f32_to_u32_bits(eps),
                1 if z_2d is not None else 0,
                1 if weight is not None else 0,
            ],
            device=device,
        )

        lib.rmsnorm_gated_fwd(
            x_k,
            z_k,
            w_k,
            params,
            out_k,
            rstd,
            threads=(num_groups * _RMSNORM_TG_SIZE, rows, 1),
            group_size=(_RMSNORM_TG_SIZE, 1, 1),
        )

        out_2d = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        if cfg.check_faults:
            _check_torch_finite((out_2d,), "rmsnorm_gated")
        return out_2d, rstd


def _run_torch_rmsnorm_bwd_raw(
    x_2d: torch.Tensor,
    z_2d: torch.Tensor | None,
    weight: torch.Tensor | None,
    dout_2d: torch.Tensor,
    rstd: torch.Tensor,
    *,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    cfg = get_config()
    orig_dtype = x_2d.dtype
    device = x_2d.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "rmsnorm_gated")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    rows, cols = int(x_2d.shape[0]), int(x_2d.shape[1])
    num_groups = cols // group_size
    has_z = z_2d is not None
    has_weight = weight is not None

    with torch.autograd.profiler.record_function("metal_ssm::rmsnorm_gated_bwd"):
        lib, cache_hit = _get_torch_shader(
            "rmsnorm_gated",
            "bwd",
            "rmsnorm_gated.metal",
            "rmsnorm_gated_bwd",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            norm_before_gate=norm_before_gate,
        )
        record_dispatch(
            op_name="rmsnorm_gated",
            pass_kind="bwd",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

        if rows == 0 or cols == 0:
            return (
                torch.zeros_like(x_2d),
                torch.zeros_like(z_2d) if z_2d is not None else None,
                torch.zeros_like(weight) if weight is not None else None,
            )

        row_tiles = max(1, _ceil_div(rows, _RMSNORM_BWD_ROWS_PER_TILE))
        dummy_io = _alloc_kernel_io(
            (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
        )
        x_k = _to_kernel_io(x_2d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        z_k = (
            _to_kernel_io(z_2d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if z_2d is not None
            else dummy_io
        )
        w_k = (
            _to_kernel_io(weight, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if weight is not None
            else dummy_io
        )
        dout_k = _to_kernel_io(dout_2d, bitcast_bf16=bitcast_bf16, force_contiguous=True)

        dx_k = _alloc_kernel_io(
            (rows, cols),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )
        dz_k = (
            _alloc_kernel_io(
                (rows, cols),
                orig_dtype=orig_dtype,
                bitcast_bf16=bitcast_bf16,
                device=device,
            )
            if has_z
            else dummy_io
        )
        dw_partial = (
            torch.empty((row_tiles, cols), dtype=torch.float32, device=device)
            if has_weight
            else torch.empty((1,), dtype=torch.float32, device=device)
        )

        params = _make_params_tensor(
            [
                rows,
                cols,
                group_size,
                _f32_to_u32_bits(eps),
                1 if has_z else 0,
                1 if has_weight else 0,
            ],
            device=device,
        )

        lib.rmsnorm_gated_bwd(
            x_k,
            z_k,
            w_k,
            dout_k,
            rstd.contiguous(),
            params,
            dx_k,
            dz_k,
            dw_partial,
            threads=(num_groups * _RMSNORM_TG_SIZE, row_tiles, 1),
            group_size=(_RMSNORM_TG_SIZE, 1, 1),
        )

        dx_2d = _from_kernel_io(dx_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        dz_2d = (
            _from_kernel_io(dz_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
            if has_z
            else None
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype) if weight is not None else None

        if cfg.check_faults:
            _check_torch_finite((dx_2d, dz_2d, dw), "rmsnorm_gated_bwd")
        return dx_2d, dz_2d, dw


def _rmsnorm_gated_fwd_impl(
    x_2d: torch.Tensor,
    z_2d: torch.Tensor | None,
    weight: torch.Tensor | None,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_torch_rmsnorm_fwd_raw(
        x_2d,
        z_2d,
        weight,
        eps=eps,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
    )


def _rmsnorm_gated_fwd_fake(
    x_2d: torch.Tensor,
    z_2d: torch.Tensor | None,
    weight: torch.Tensor | None,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del z_2d, weight, eps, norm_before_gate
    rows, cols = int(x_2d.shape[0]), int(x_2d.shape[1])
    num_groups = max(1, cols // group_size)
    return (
        torch.empty((rows, cols), dtype=x_2d.dtype, device=x_2d.device),
        torch.empty((rows, num_groups), dtype=torch.float32, device=x_2d.device),
    )


_rmsnorm_gated_fwd_op: Any = torch.library.custom_op(
    "metal_ssm::_rmsnorm_gated_fwd", mutates_args=()
)(_rmsnorm_gated_fwd_impl)
_rmsnorm_gated_fwd_op.register_fake(_rmsnorm_gated_fwd_fake)


def _rmsnorm_gated_setup_ctx(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]
) -> None:
    x_2d, z_2d, weight, eps, group_size, norm_before_gate = inputs
    out_2d, rstd = output
    ctx.save_for_backward(x_2d, z_2d, weight, rstd)
    ctx.eps = float(eps)
    ctx.group_size = int(group_size)
    ctx.norm_before_gate = bool(norm_before_gate)
    ctx.out_shape = tuple(int(d) for d in out_2d.shape)
    ctx.orig_dtype = x_2d.dtype
    ctx.device = x_2d.device


def _rmsnorm_gated_autograd_bwd_impl(
    ctx: Any,
    grad_out_2d: torch.Tensor | None,
    _grad_rstd: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    x_2d, z_2d, weight, rstd = ctx.saved_tensors
    dout_2d = (
        grad_out_2d
        if grad_out_2d is not None
        else torch.zeros(ctx.out_shape, dtype=ctx.orig_dtype, device=ctx.device)
    )
    dx_2d, dz_2d, dw = _run_torch_rmsnorm_bwd_raw(
        x_2d,
        z_2d,
        weight,
        dout_2d,
        rstd,
        eps=ctx.eps,
        group_size=ctx.group_size,
        norm_before_gate=ctx.norm_before_gate,
    )
    return (
        dx_2d if ctx.needs_input_grad[0] else None,
        dz_2d if (z_2d is not None and ctx.needs_input_grad[1]) else None,
        dw if (weight is not None and ctx.needs_input_grad[2]) else None,
        None,
        None,
        None,
    )


def _rmsnorm_gated_autograd_bwd(
    ctx: Any,
    grad_out_2d: torch.Tensor | None,
    _grad_rstd: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    with _trace_cpp_autograd_thread():
        return _rmsnorm_gated_autograd_bwd_impl(ctx, grad_out_2d, _grad_rstd)


_rmsnorm_gated_fwd_op.register_autograd(
    _rmsnorm_gated_autograd_bwd, setup_context=_rmsnorm_gated_setup_ctx
)


def torch_rmsnorm_gated(
    x: torch.Tensor,
    z: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    *,
    eps: float = 1e-5,
    group_size: int | None = None,
    norm_before_gate: bool = True,
) -> torch.Tensor:
    """Dispatch fused RMSNormGated on PyTorch MPS."""
    _ensure_mps_tensor(x, "x")
    if z is not None:
        _ensure_mps_tensor(z, "z")
    if weight is not None:
        _ensure_mps_tensor(weight, "weight")

    orig_shape = tuple(int(d) for d in x.shape)
    cols = orig_shape[-1]
    rows = math.prod(orig_shape[:-1]) if len(orig_shape) > 1 else 1
    eff_group_size = cols if group_size is None else int(group_size)

    x_2d = x.contiguous().view(rows, cols)
    z_2d = z.contiguous().view(rows, cols) if z is not None else None
    out_2d, _rstd = cast(
        tuple[torch.Tensor, torch.Tensor],
        _rmsnorm_gated_fwd_op(
            x_2d,
            z_2d,
            weight,
            float(eps),
            eff_group_size,
            bool(norm_before_gate),
        ),
    )
    return out_2d.view(orig_shape)


# =============================================================================
# 3. Mamba-2 Chunked SSD & Decode Step
# =============================================================================


def _resolve_ckpt_mode_torch(
    quant_mode_req: str,
    anchor_every_req: int,
    seed_req: int,
    d_contract: int,
    disable_state_quant: bool,
) -> tuple[str, int, int]:
    if (
        quant_mode_req == "int8_sym_g64"
        and not disable_state_quant
        and d_contract >= 64
        and d_contract % 64 == 0
    ):
        return "int8_sym_g64", max(1, int(anchor_every_req)), int(seed_req) & 0xFFFFFFFF
    return "none", 8, 0


def _compute_torch_mamba2_y_diag(
    x_pad: torch.Tensor,
    dt_pad: torch.Tensor,
    A_f32: torch.Tensor,
    B_pad: torch.Tensor,
    C_pad: torch.Tensor,
    dt_bias_f32: torch.Tensor | None,
    *,
    seq_len: int,
    t_pad: int,
    num_chunks: int,
    dt_softplus: bool,
    dt_min: float,
    dt_max: float,
) -> torch.Tensor:
    bsz, _tp, nheads, head_dim = (int(d) for d in x_pad.shape)
    ngroups, d_state = int(B_pad.shape[2]), int(B_pad.shape[3])
    heads_per_group = nheads // ngroups

    dt_f32 = dt_pad.to(torch.float32)
    if dt_bias_f32 is not None:
        dt_f32 = dt_f32 + dt_bias_f32.view(1, 1, nheads)
    if dt_softplus:
        dt_f32 = F.softplus(dt_f32)
    min_v = dt_min if math.isfinite(dt_min) else None
    max_v = dt_max if math.isfinite(dt_max) else None
    if min_v is not None or max_v is not None:
        dt_f32 = torch.clamp(dt_f32, min=min_v, max=max_v)
    if seq_len < t_pad:
        valid_mask = (torch.arange(t_pad, device=x_pad.device) < seq_len).view(1, t_pad, 1)
        dt_f32 = torch.where(valid_mask, dt_f32, torch.zeros_like(dt_f32))

    x_c = x_pad.to(torch.float32).view(bsz, num_chunks, 64, nheads, head_dim).permute(0, 1, 3, 2, 4)
    dt_c = dt_f32.view(bsz, num_chunks, 64, nheads).permute(0, 1, 3, 2)
    B_c = B_pad.to(torch.float32).view(bsz, num_chunks, 64, ngroups, d_state).permute(0, 1, 3, 2, 4)
    C_c = C_pad.to(torch.float32).view(bsz, num_chunks, 64, ngroups, d_state).permute(0, 1, 3, 2, 4)

    CB = torch.matmul(C_c, B_c.transpose(-1, -2))
    if heads_per_group > 1:
        CB = CB.repeat_interleave(heads_per_group, dim=2)

    gamma = torch.cumsum(dt_c * A_f32.view(1, 1, nheads, 1), dim=-1)
    tril_mask = torch.tril(torch.ones((64, 64), dtype=torch.bool, device=x_pad.device))
    diff = torch.where(
        tril_mask,
        gamma.unsqueeze(-1) - gamma.unsqueeze(-2),
        torch.zeros((1,), dtype=torch.float32, device=x_pad.device),
    )
    L_decay = torch.exp(torch.clamp(diff, min=-88.0, max=0.0)) * tril_mask.to(torch.float32)
    y_intra = torch.matmul(CB * L_decay, dt_c.unsqueeze(-1) * x_c)
    return y_intra.permute(0, 1, 3, 2, 4).reshape(bsz, t_pad, nheads, head_dim).contiguous()


def _mamba2_ssd_fwd_impl(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    seq_id: torch.Tensor | None,
    chunk_has_boundary: torch.Tensor | None,
    passthrough_mask: torch.Tensor | None,
    num_state_seqs: int,
    per_batch_state: bool,
    dt_softplus: bool,
    dt_min: float,
    dt_max: float,
    return_final_state: bool,
    quant_mode_req: str,
    anchor_every_req: int,
    seed_req: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cfg = get_config()
    orig_dtype = x.dtype
    device = x.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "mamba2_ssd")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, seq_len, nheads, head_dim = (int(d) for d in x.shape)
    ngroups, d_state = int(B.shape[2]), int(B.shape[3])
    heads_per_group = nheads // ngroups
    has_varlen = seq_id is not None
    d_mode = 0 if D is None else (1 if int(D.ndim) == 1 else 2)
    has_z = z is not None
    has_dt_bias = dt_bias is not None
    has_init = initial_state is not None
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs

    if batch == 0 or seq_len == 0:
        empty_out = torch.empty_like(x)
        if return_final_state:
            if initial_state is not None and seq_len == 0:
                fin_e = (
                    _apply_torch_state_passthrough(
                        torch.zeros_like(initial_state), initial_state, passthrough_mask
                    )
                    if has_varlen
                    else initial_state.clone()
                )
            else:
                fin_e = torch.zeros(
                    (state_batch, nheads, head_dim, d_state),
                    dtype=orig_dtype,
                    device=device,
                )
        else:
            fin_e = torch.empty((0,), dtype=orig_dtype, device=device)
        return (
            empty_out,
            fin_e,
            torch.empty((1,), dtype=torch.uint8, device=device),
            torch.empty((1,), dtype=torch.float16, device=device),
            torch.empty((1,), dtype=torch.float32, device=device),
        )

    pad_len = (64 - (seq_len % 64)) % 64
    t_pad = seq_len + pad_len
    num_chunks = t_pad // 64
    quant_mode, anchor_every, seed_u32 = _resolve_ckpt_mode_torch(
        quant_mode_req, anchor_every_req, seed_req, d_state, cfg.disable_state_quant
    )
    use_fused = should_use_fused_tiles(head_dim, d_state, 64, cfg)

    x_p = F.pad(x, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else x
    dt_p = F.pad(dt, (0, 0, 0, pad_len)) if pad_len > 0 else dt
    B_p = F.pad(B, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else B
    C_p = F.pad(C, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else C
    z_p = (F.pad(z, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else z) if z is not None else None

    A_f32 = A.to(torch.float32).contiguous()
    D_f32 = (
        D.to(torch.float32).contiguous()
        if D is not None
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    dtb_f32 = (
        dt_bias.to(torch.float32).contiguous()
        if dt_bias is not None
        else torch.empty((1,), dtype=torch.float32, device=device)
    )

    dummy_io = _alloc_kernel_io(
        (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
    )
    x_k = _to_kernel_io(x_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    dt_k = _to_kernel_io(dt_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    B_k = _to_kernel_io(B_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    C_k = _to_kernel_io(C_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    z_k = (
        _to_kernel_io(z_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if z_p is not None
        else dummy_io
    )
    init_k = (
        _to_kernel_io(initial_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if initial_state is not None
        else dummy_io
    )
    seq_k = (
        seq_id.contiguous()
        if seq_id is not None
        else torch.empty((1,), dtype=torch.int32, device=device)
    )
    bnd_k = (
        chunk_has_boundary.contiguous()
        if chunk_has_boundary is not None
        else torch.empty((1,), dtype=torch.uint8, device=device)
    )

    out_k = _alloc_kernel_io(
        (batch, t_pad, nheads, head_dim),
        orig_dtype=orig_dtype,
        bitcast_bf16=bitcast_bf16,
        device=device,
    )
    if return_final_state and state_batch > 0:
        fin_k = _alloc_kernel_io(
            (state_batch, nheads, head_dim, d_state),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
            zero_init=has_varlen,
        )
    else:
        fin_k = dummy_io

    ckpt_elems = batch * num_chunks * nheads * head_dim * d_state
    if quant_mode == "int8_sym_g64":
        ckpt_state = torch.empty((ckpt_elems,), dtype=torch.uint8, device=device)
        ckpt_scales = torch.empty(
            (batch, num_chunks, nheads, head_dim, d_state // 64),
            dtype=torch.float16,
            device=device,
        )
        num_anchors = _ceil_div(num_chunks, anchor_every)
        ckpt_anchors = torch.empty(
            (batch, num_anchors, nheads, head_dim, d_state),
            dtype=torch.float32,
            device=device,
        )
        ckpt_bytes = ckpt_elems + ckpt_scales.numel() * 2 + ckpt_anchors.numel() * 4
    else:
        elem_b = 4 if io_dtype == "fp32" else 2
        ckpt_state = torch.empty((ckpt_elems * elem_b,), dtype=torch.uint8, device=device)
        ckpt_scales = torch.empty((1,), dtype=torch.float16, device=device)
        ckpt_anchors = torch.empty((1,), dtype=torch.float32, device=device)
        ckpt_bytes = ckpt_elems * elem_b

    get_memory_ledger().update_training_checkpoints(ckpt_bytes)

    params = _make_params_tensor(
        [
            batch,
            seq_len,
            t_pad,
            num_chunks,
            nheads,
            heads_per_group,
            d_mode,
            1 if has_z else 0,
            1 if has_dt_bias else 0,
            1 if dt_softplus else 0,
            _f32_to_u32_bits(dt_min),
            _f32_to_u32_bits(dt_max),
            1 if has_init else 0,
            1 if return_final_state else 0,
            anchor_every,
            seed_u32,
            state_batch,
            1 if per_batch_state else 0,
        ],
        device=device,
    )

    with torch.autograd.profiler.record_function("metal_ssm::mamba2_ssd_fwd"):
        if use_fused:
            fused_bout = min(min(head_dim, max(1, 2048 // d_state)), 32)
            lib, cache_hit = _get_torch_shader(
                "mamba2_ssd",
                "fused_fwd",
                "mamba2_ssd.metal",
                "mamba2_fused_chunk_fwd",
                effective_tier=effective_tier,
                io_dtype=io_dtype,
                head_dim=head_dim,
                d_state=d_state,
                state_quant_mode=quant_mode,
                has_varlen=has_varlen,
            )
            record_dispatch(
                op_name="mamba2_ssd",
                pass_kind="fused_fwd",
                framework="torch",
                requested_tier=requested_tier,
                executed_tier=effective_tier,
                execution_path="fused_tiles",
                cache_hit=cache_hit,
            )
            lib.mamba2_fused_chunk_fwd(
                x_k,
                dt_k,
                A_f32,
                B_k,
                C_k,
                D_f32,
                z_k,
                dtb_f32,
                init_k,
                seq_k,
                bnd_k,
                params,
                out_k,
                fin_k,
                ckpt_state,
                ckpt_scales,
                ckpt_anchors,
                threads=(_ceil_div(head_dim, fused_bout) * 128, nheads, batch),
                group_size=(128, 1, 1),
            )
        else:
            y_diag = _compute_torch_mamba2_y_diag(
                x_p,
                dt_p,
                A_f32,
                B_p,
                C_p,
                dtb_f32 if has_dt_bias else None,
                seq_len=seq_len,
                t_pad=t_pad,
                num_chunks=num_chunks,
                dt_softplus=dt_softplus,
                dt_min=dt_min,
                dt_max=dt_max,
            )
            b_out = min(head_dim, max(1, 2048 // d_state))
            lib, cache_hit = _get_torch_shader(
                "mamba2_ssd",
                "inter_chunk_fwd",
                "mamba2_ssd.metal",
                "mamba2_inter_chunk_scan_fwd",
                effective_tier=effective_tier,
                io_dtype=io_dtype,
                head_dim=head_dim,
                d_state=d_state,
                state_quant_mode=quant_mode,
                has_varlen=has_varlen,
            )
            record_dispatch(
                op_name="mamba2_ssd",
                pass_kind="inter_chunk_fwd",
                framework="torch",
                requested_tier=requested_tier,
                executed_tier=effective_tier,
                execution_path="hybrid_matmul",
                cache_hit=cache_hit,
            )
            lib.mamba2_inter_chunk_scan_fwd(
                x_k,
                dt_k,
                A_f32,
                B_k,
                C_k,
                D_f32,
                z_k,
                dtb_f32,
                init_k,
                y_diag,
                seq_k,
                bnd_k,
                params,
                out_k,
                fin_k,
                ckpt_state,
                ckpt_scales,
                ckpt_anchors,
                threads=(_ceil_div(head_dim, b_out) * 128, nheads, batch),
                group_size=(128, 1, 1),
            )

        out = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)[
            :, :seq_len, :, :
        ]
        if return_final_state:
            fin = (
                torch.zeros(
                    (state_batch, nheads, head_dim, d_state),
                    dtype=orig_dtype,
                    device=device,
                )
                if state_batch == 0
                else _from_kernel_io(fin_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
            )
            if has_varlen and initial_state is not None:
                fin = _apply_torch_state_passthrough(fin, initial_state, passthrough_mask)
        else:
            fin = torch.empty((0,), dtype=orig_dtype, device=device)

        if cfg.check_faults:
            _check_torch_finite((out, fin) if return_final_state else (out,), "mamba2_ssd")
        return out, fin, ckpt_state, ckpt_scales, ckpt_anchors


def _mamba2_ssd_fwd_fake(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    seq_id: torch.Tensor | None,
    chunk_has_boundary: torch.Tensor | None,
    passthrough_mask: torch.Tensor | None,
    num_state_seqs: int,
    per_batch_state: bool,
    dt_softplus: bool,
    dt_min: float,
    dt_max: float,
    return_final_state: bool,
    quant_mode_req: str,
    anchor_every_req: int,
    seed_req: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        dt,
        A,
        C,
        D,
        z,
        dt_bias,
        seq_id,
        chunk_has_boundary,
        passthrough_mask,
        per_batch_state,
        dt_softplus,
        dt_min,
        dt_max,
        quant_mode_req,
        anchor_every_req,
        seed_req,
    )
    batch, seq_len, nheads, head_dim = (int(d) for d in x.shape)
    d_state = int(B.shape[3])
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs
    out = torch.empty((batch, seq_len, nheads, head_dim), dtype=x.dtype, device=x.device)
    fin = (
        torch.empty((state_batch, nheads, head_dim, d_state), dtype=x.dtype, device=x.device)
        if return_final_state
        else torch.empty((0,), dtype=x.dtype, device=x.device)
    )
    return (
        out,
        fin,
        torch.empty((1,), dtype=torch.uint8, device=x.device),
        torch.empty((1,), dtype=torch.float16, device=x.device),
        torch.empty((1,), dtype=torch.float32, device=x.device),
    )


_mamba2_ssd_fwd_op: Any = torch.library.custom_op("metal_ssm::_mamba2_ssd_fwd", mutates_args=())(
    _mamba2_ssd_fwd_impl
)
_mamba2_ssd_fwd_op.register_fake(_mamba2_ssd_fwd_fake)


def _mamba2_ssd_setup_ctx(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    (
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        dt_bias,
        initial_state,
        seq_id,
        chunk_has_boundary,
        passthrough_mask,
        num_seqs,
        per_batch_state,
        dt_softplus,
        dt_min,
        dt_max,
        return_final_state,
        quant_mode_req,
        anchor_every_req,
        seed_req,
    ) = inputs
    out, fin, ckpt_state, ckpt_scales, ckpt_anchors = output
    ctx.save_for_backward(
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        dt_bias,
        initial_state,
        seq_id,
        chunk_has_boundary,
        passthrough_mask,
        ckpt_state,
        ckpt_scales,
        ckpt_anchors,
    )
    ctx.num_state_seqs = int(num_seqs)
    ctx.per_batch_state = bool(per_batch_state)
    ctx.dt_softplus = bool(dt_softplus)
    ctx.dt_min = float(dt_min)
    ctx.dt_max = float(dt_max)
    ctx.return_final_state = bool(return_final_state)
    ctx.quant_mode_req = str(quant_mode_req)
    ctx.anchor_every_req = int(anchor_every_req)
    ctx.seed_req = int(seed_req)
    ctx.out_shape = tuple(int(d) for d in out.shape)
    ctx.fin_shape = tuple(int(d) for d in fin.shape)
    ctx.orig_dtype = x.dtype
    ctx.device = x.device


def _mamba2_ssd_autograd_bwd_impl(
    ctx: Any,
    grad_out: torch.Tensor | None,
    grad_fin: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    (
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        dt_bias,
        initial_state,
        seq_id,
        chunk_has_boundary,
        passthrough_mask,
        ckpt_state,
        ckpt_scales,
        ckpt_anchors,
    ) = ctx.saved_tensors

    cfg = get_config()
    orig_dtype = x.dtype
    device = x.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "mamba2_ssd")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, seq_len, nheads, head_dim = (int(d) for d in x.shape)
    ngroups, d_state = int(B.shape[2]), int(B.shape[3])
    heads_per_group = nheads // ngroups
    has_varlen = seq_id is not None
    d_mode = 0 if D is None else (1 if int(D.ndim) == 1 else 2)
    has_z = z is not None
    has_dt_bias = dt_bias is not None
    has_init = initial_state is not None

    if batch == 0 or seq_len == 0:
        return (
            torch.zeros_like(x) if ctx.needs_input_grad[0] else None,
            torch.zeros_like(dt) if ctx.needs_input_grad[1] else None,
            torch.zeros_like(A) if ctx.needs_input_grad[2] else None,
            torch.zeros_like(B) if ctx.needs_input_grad[3] else None,
            torch.zeros_like(C) if ctx.needs_input_grad[4] else None,
            torch.zeros_like(D) if (D is not None and ctx.needs_input_grad[5]) else None,
            torch.zeros_like(z) if (z is not None and ctx.needs_input_grad[6]) else None,
            torch.zeros_like(dt_bias)
            if (dt_bias is not None and ctx.needs_input_grad[7])
            else None,
            (
                (
                    _apply_torch_state_passthrough(
                        torch.zeros_like(initial_state), grad_fin, passthrough_mask
                    )
                    if has_varlen
                    else grad_fin.to(initial_state.dtype)
                )
                if (
                    initial_state is not None
                    and ctx.needs_input_grad[8]
                    and ctx.return_final_state
                    and grad_fin is not None
                    and seq_len == 0
                )
                else (
                    torch.zeros_like(initial_state)
                    if (initial_state is not None and ctx.needs_input_grad[8])
                    else None
                )
            ),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    dout = (
        grad_out
        if grad_out is not None
        else torch.zeros(ctx.out_shape, dtype=orig_dtype, device=device)
    )
    dfin = (
        grad_fin
        if (ctx.return_final_state and grad_fin is not None)
        else (
            torch.zeros(ctx.fin_shape, dtype=orig_dtype, device=device)
            if ctx.return_final_state
            else None
        )
    )

    pad_len = (64 - (seq_len % 64)) % 64
    t_pad = seq_len + pad_len
    num_chunks = t_pad // 64
    quant_mode, anchor_every, seed_u32 = _resolve_ckpt_mode_torch(
        ctx.quant_mode_req,
        ctx.anchor_every_req,
        ctx.seed_req,
        d_state,
        cfg.disable_state_quant,
    )

    x_p = F.pad(x, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else x
    dt_p = F.pad(dt, (0, 0, 0, pad_len)) if pad_len > 0 else dt
    B_p = F.pad(B, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else B
    C_p = F.pad(C, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else C
    z_p = (F.pad(z, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else z) if z is not None else None
    dout_p = F.pad(dout, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else dout

    A_f32 = A.to(torch.float32).contiguous()
    D_f32 = (
        D.to(torch.float32).contiguous()
        if D is not None
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    dtb_f32 = (
        dt_bias.to(torch.float32).contiguous()
        if dt_bias is not None
        else torch.empty((1,), dtype=torch.float32, device=device)
    )

    dummy_io = _alloc_kernel_io(
        (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
    )
    x_k = _to_kernel_io(x_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    dt_k = _to_kernel_io(dt_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    B_k = _to_kernel_io(B_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    C_k = _to_kernel_io(C_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    z_k = (
        _to_kernel_io(z_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if z_p is not None
        else dummy_io
    )
    init_k = (
        _to_kernel_io(initial_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if initial_state is not None
        else dummy_io
    )
    dout_k = _to_kernel_io(dout_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    dfin_k = (
        _to_kernel_io(dfin, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if (ctx.return_final_state and dfin is not None)
        else dummy_io
    )
    seq_k = (
        seq_id.contiguous()
        if seq_id is not None
        else torch.empty((1,), dtype=torch.int32, device=device)
    )
    bnd_k = (
        chunk_has_boundary.contiguous()
        if chunk_has_boundary is not None
        else torch.empty((1,), dtype=torch.uint8, device=device)
    )

    dx_k = _alloc_kernel_io(
        (batch, t_pad, nheads, head_dim),
        orig_dtype=orig_dtype,
        bitcast_bf16=bitcast_bf16,
        device=device,
        zero_init=True,
    )
    ddt_f32 = torch.zeros((batch, t_pad, nheads), dtype=torch.float32, device=device)
    dA_f32 = torch.zeros((nheads,), dtype=torch.float32, device=device)
    dB_f32 = torch.zeros((batch, t_pad, ngroups, d_state), dtype=torch.float32, device=device)
    dC_f32 = torch.zeros((batch, t_pad, ngroups, d_state), dtype=torch.float32, device=device)
    dD_shape = (nheads,) if d_mode == 1 else ((nheads, head_dim) if d_mode == 2 else (1,))
    dD_f32 = torch.zeros(dD_shape, dtype=torch.float32, device=device)
    dz_k = (
        _alloc_kernel_io(
            (batch, t_pad, nheads, head_dim),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
            zero_init=True,
        )
        if has_z
        else dummy_io
    )
    ddtb_f32 = torch.zeros((nheads,) if has_dt_bias else (1,), dtype=torch.float32, device=device)
    dinit_f32 = (
        torch.zeros(initial_state.shape, dtype=torch.float32, device=device)
        if (initial_state is not None and initial_state.numel() > 0)
        else torch.zeros((1,), dtype=torch.float32, device=device)
    )

    state_batch = (
        int(initial_state.shape[0]) if initial_state is not None else int(ctx.num_state_seqs)
    )
    # Short batches: split each group's heads over more threadgroups (params[18]).
    bwd_heads_per_tg, bwd_tg_per_group = mamba2_bwd.heads_per_threadgroup(
        num_chunks, ngroups, batch, heads_per_group
    )
    params = _make_params_tensor(
        [
            batch,
            seq_len,
            t_pad,
            num_chunks,
            nheads,
            heads_per_group,
            d_mode,
            1 if has_z else 0,
            1 if has_dt_bias else 0,
            1 if ctx.dt_softplus else 0,
            _f32_to_u32_bits(ctx.dt_min),
            _f32_to_u32_bits(ctx.dt_max),
            1 if has_init else 0,
            1 if ctx.return_final_state else 0,
            anchor_every,
            seed_u32,
            state_batch,
            1 if ctx.per_batch_state else 0,
            bwd_heads_per_tg,
        ],
        device=device,
    )

    with torch.autograd.profiler.record_function("metal_ssm::mamba2_ssd_bwd"):
        dh_lib, dh_hit = _get_torch_shader(
            "mamba2_ssd",
            "bwd_dh_scan",
            "mamba2_ssd.metal",
            "mamba2_bwd_dh_scan",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            head_dim=head_dim,
            d_state=d_state,
            state_quant_mode=quant_mode,
            has_varlen=has_varlen,
        )
        record_dispatch(
            op_name="mamba2_ssd",
            pass_kind="bwd_dh_scan",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=dh_hit,
        )
        bwd_ptile = 4 if d_state <= 64 else (2 if d_state <= 128 else 1)
        bwd_threads = 32 * bwd_ptile
        num_ptiles = _ceil_div(head_dim, bwd_ptile)
        dh_chunk_end = torch.empty(
            (batch, num_chunks, nheads, head_dim, d_state),
            dtype=torch.float32,
            device=device,
        )
        dh_lib.mamba2_bwd_dh_scan(
            dt_k,
            A_f32,
            C_k,
            z_k,
            dtb_f32,
            dout_k,
            dfin_k,
            seq_k,
            bnd_k,
            params,
            dh_chunk_end,
            dinit_f32,
            threads=(num_ptiles * bwd_threads, nheads, batch),
            group_size=(bwd_threads, 1, 1),
        )

        lib, cache_hit = _get_torch_shader(
            "mamba2_ssd",
            "bwd",
            "mamba2_ssd.metal",
            "mamba2_recompute_bwd",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            head_dim=head_dim,
            d_state=d_state,
            state_quant_mode=quant_mode,
            has_varlen=has_varlen,
        )
        record_dispatch(
            op_name="mamba2_ssd",
            pass_kind="bwd",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )
        lib.mamba2_recompute_bwd(
            x_k,
            dt_k,
            A_f32,
            B_k,
            C_k,
            D_f32,
            z_k,
            dtb_f32,
            init_k,
            dout_k,
            dfin_k,
            ckpt_state,
            ckpt_scales,
            ckpt_anchors,
            dh_chunk_end,
            seq_k,
            bnd_k,
            params,
            dx_k,
            ddt_f32,
            dA_f32,
            dB_f32,
            dC_f32,
            dD_f32,
            dz_k,
            ddtb_f32,
            threads=(num_chunks * 128, ngroups * bwd_tg_per_group, batch),
            group_size=(128, 1, 1),
        )

    dx = _from_kernel_io(dx_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)[:, :seq_len, :, :]
    ddt = ddt_f32[:, :seq_len, :].to(dt.dtype)
    dA = dA_f32.to(A.dtype)
    dB = dB_f32[:, :seq_len, :, :].to(B.dtype)
    dC = dC_f32[:, :seq_len, :, :].to(C.dtype)
    dD = dD_f32.to(D.dtype) if D is not None else None
    dz = (
        _from_kernel_io(dz_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)[:, :seq_len, :, :]
        if z is not None
        else None
    )
    ddtb = ddtb_f32.to(dt_bias.dtype) if dt_bias is not None else None
    if initial_state is not None:
        if initial_state.numel() == 0:
            dinit = torch.zeros_like(initial_state)
        else:
            dinit = dinit_f32.to(initial_state.dtype)
            if has_varlen and ctx.return_final_state and dfin is not None:
                dinit = _apply_torch_state_passthrough(dinit, dfin, passthrough_mask)
    else:
        dinit = None

    if cfg.check_faults:
        _check_torch_finite((dx, ddt, dA, dB, dC, dD, dz, ddtb, dinit), "mamba2_ssd_bwd")

    return (
        dx if ctx.needs_input_grad[0] else None,
        ddt if ctx.needs_input_grad[1] else None,
        dA if ctx.needs_input_grad[2] else None,
        dB if ctx.needs_input_grad[3] else None,
        dC if ctx.needs_input_grad[4] else None,
        dD if (D is not None and ctx.needs_input_grad[5]) else None,
        dz if (z is not None and ctx.needs_input_grad[6]) else None,
        ddtb if (dt_bias is not None and ctx.needs_input_grad[7]) else None,
        dinit if (initial_state is not None and ctx.needs_input_grad[8]) else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def _mamba2_ssd_autograd_bwd(
    ctx: Any,
    grad_out: torch.Tensor | None,
    grad_fin: torch.Tensor | None,
    _g_cs: torch.Tensor | None,
    _g_csc: torch.Tensor | None,
    _g_can: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    with _trace_cpp_autograd_thread():
        return _mamba2_ssd_autograd_bwd_impl(ctx, grad_out, grad_fin)


_mamba2_ssd_fwd_op.register_autograd(_mamba2_ssd_autograd_bwd, setup_context=_mamba2_ssd_setup_ctx)


# Chunk-parallel forward on Metal 4 tensor ops (mamba2_ssd_fwd_tc.metal): one kernel
# forms C B^T per chunk and group, one the 64 x 64 chunk maps of every head, one walks the
# chunks per tile of head channels with the state tile in threadgroup memory.  It has no
# backward and writes no checkpoints, so it serves the calls that need no gradient.
_TORCH_MAMBA2_TC_TIERS: frozenset[str] = frozenset({"TIER_M5"})
_MAMBA2_TC_ENABLED = True


def _mamba2_tc_vt(d_state: int) -> int:
    """Head channels per scan threadgroup (``SCAN_VT`` in ``mamba2_ssd_fwd_tc.metal``)."""
    return 32 if d_state <= 96 else (16 if d_state <= 352 else 8)


def _torch_mamba2_use_tc(head_dim: int, d_state: int) -> bool:
    # The tensor-op matmul wants its contraction length (the state size) in multiples of 16.
    if not _MAMBA2_TC_ENABLED or d_state % 16 != 0 or head_dim % _mamba2_tc_vt(d_state) != 0:
        return False
    _, tier = resolve_tier("torch", get_config())
    return tier in _TORCH_MAMBA2_TC_TIERS


def _torch_mamba2_tc_fwd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    *,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense forward on the tensor-op kernels (no gradient); returns ``(y, fp32 final state)``."""
    f32 = torch.float32
    device = x.device
    cfg = get_config()
    requested_tier, tier = resolve_tier("torch", cfg)
    io_dtype = _torch_dtype_to_io_name(x.dtype, "mamba2_ssd")
    batch, seq_len, nheads, head_dim = (int(d) for d in x.shape)
    ngroups, d_state = int(B.shape[2]), int(B.shape[3])
    # fp32 inputs get full fp32 products unless "high" is set; half inputs are TF32 anyway.
    suf = "r1" if (io_dtype != "fp32" or cfg.fp32_matmul_precision == "high") else "r0"
    lib, cache_hit = _get_torch_shader(
        "mamba2_ssd",
        "tc_fwd",
        "mamba2_ssd_fwd_tc.metal",
        "mamba2_tc_prep",
        effective_tier=tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
        d_state=d_state,
    )
    record_dispatch(
        op_name="mamba2_ssd",
        pass_kind="tc_fwd",
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=tier,
        execution_path="tensor_ops",
        cache_hit=cache_hit,
    )
    vt = _mamba2_tc_vt(d_state)
    n_chunks = _ceil_div(seq_len, 64)
    rem = seq_len % 64
    with torch.no_grad(), torch.autograd.profiler.record_function("metal_ssm::mamba2_ssd_tc"):
        x, dt, B, C = x.contiguous(), dt.contiguous(), B.contiguous(), C.contiguous()
        if rem:
            start = seq_len - rem

            def _tail(t: torch.Tensor) -> torch.Tensor:
                widths = [0, 0] * (t.dim() - 2) + [0, 64 - rem]
                return F.pad(t[:, start:], widths).contiguous()

            x_t, dt_t, b_t, c_t = _tail(x), _tail(dt), _tail(B), _tail(C)
        else:
            x_t, dt_t, b_t, c_t = x, dt, B, C
        d_mode = 0 if D is None else (1 if int(D.ndim) == 1 else 2)
        params = _make_params_tensor(
            [
                batch,
                seq_len,
                nheads,
                nheads // ngroups,
                d_mode,
                1 if z is not None else 0,
                1 if dt_bias is not None else 0,
                1 if dt_softplus else 0,
                _f32_to_u32_bits(float(dt_limit[0])),
                _f32_to_u32_bits(float(dt_limit[1])),
                1 if initial_state is not None else 0,
                n_chunks,
            ],
            device=device,
        )

        def empty(*shape: int) -> torch.Tensor:
            return torch.empty(shape, dtype=f32, device=device)

        zero = torch.zeros((1,), dtype=f32, device=device)
        cb = empty(batch, n_chunks, ngroups, 64, 64)
        getattr(lib, f"mamba2_tc_cb_{suf}")(
            B,
            C,
            b_t,
            c_t,
            params,
            cb,
            threads=(n_chunks * 128, ngroups, batch),
            group_size=(128, 1, 1),
        )
        maps, gv = empty(batch, n_chunks, nheads, 64, 64), empty(batch, n_chunks, nheads, 2, 64)
        lib.mamba2_tc_prep(
            dt,
            dt_t,
            A.to(f32).contiguous(),
            dt_bias.to(f32).contiguous() if dt_bias is not None else zero,
            cb,
            params,
            maps,
            gv,
            threads=(n_chunks * 64, nheads, batch),
            group_size=(64, 1, 1),
        )
        y = torch.empty_like(x)
        fin = empty(batch, nheads, head_dim, d_state)
        getattr(lib, f"mamba2_tc_scan_{suf}")(
            x,
            B,
            C,
            x_t,
            b_t,
            c_t,
            z.contiguous() if z is not None else x,
            D.to(f32).contiguous() if D is not None else zero,
            maps,
            gv,
            initial_state.to(f32).contiguous() if initial_state is not None else zero,
            params,
            y,
            fin,
            threads=((head_dim // vt) * 128, nheads, batch),
            group_size=(128, 1, 1),
        )
    return y, fin


def torch_mamba2_ssd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    *,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    chunk_size: int = 64,
    cu_seqlens: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    checkpoint_policy: CheckpointPolicy | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch Mamba-2 Chunked SSD on PyTorch MPS."""
    del chunk_size
    for name, t in (
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B", B),
        ("C", C),
        ("D", D),
        ("z", z),
        ("dt_bias", dt_bias),
        ("initial_state", initial_state),
    ):
        if t is not None:
            _ensure_mps_tensor(t, name)

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    batch, seq_len = int(x.shape[0]), int(x.shape[1])

    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, dt, A, B, C, D, z, dt_bias, initial_state)
    )
    if (
        not needs_grad
        and cu_seqlens is None
        and seq_idx is None
        and batch > 0
        and seq_len > 0
        and (checkpoint_policy is None or checkpoint_policy.quant_mode == "none")
        and _torch_mamba2_use_tc(int(x.shape[3]), int(B.shape[3]))
    ):
        out, fin = _torch_mamba2_tc_fwd(
            x,
            dt,
            A,
            B,
            C,
            D,
            z,
            dt_bias,
            initial_state,
            dt_softplus=bool(dt_softplus),
            dt_limit=dt_limit,
        )
        if cfg.check_faults:
            _check_torch_finite((out, fin) if return_final_state else (out,), "mamba2_ssd")
        if not return_final_state:
            return out
        return out, fin.to(initial_state.dtype if initial_state is not None else x.dtype)

    pad_len = (64 - (seq_len % 64)) % 64
    t_pad = seq_len + pad_len
    num_chunks = t_pad // 64

    seq_id, bndry, num_state_seqs = _run_torch_varlen_tile_map(
        cu_seqlens,
        seq_idx,
        batch=batch,
        seq_len=seq_len,
        t_pad=t_pad,
        num_chunks=num_chunks,
        init_state=initial_state,
        device=x.device,
        effective_tier=effective_tier,
        requested_tier=requested_tier,
        check_faults=cfg.check_faults,
        op_name="mamba2_ssd",
    )

    q_mode = checkpoint_policy.quant_mode if checkpoint_policy is not None else "none"
    anc = checkpoint_policy.anchor_every_n_chunks if checkpoint_policy is not None else 8
    sd = checkpoint_policy.seed if checkpoint_policy is not None else 0
    per_batch_state = seq_idx is not None and initial_state is None
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs
    passthrough_mask = _compute_torch_varlen_passthrough_mask(
        cu_seqlens,
        seq_id,
        seq_len=seq_len,
        state_batch=state_batch,
        per_batch_state=per_batch_state,
        device=x.device,
    )

    out, fin, _cs, _csc, _can = cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        _mamba2_ssd_fwd_op(
            x,
            dt,
            A,
            B,
            C,
            D,
            z,
            dt_bias,
            initial_state,
            seq_id,
            bndry,
            passthrough_mask,
            num_state_seqs,
            per_batch_state,
            bool(dt_softplus),
            float(dt_limit[0]),
            float(dt_limit[1]),
            bool(return_final_state),
            q_mode,
            int(anc),
            int(sd),
        ),
    )
    if return_final_state:
        return out, fin
    return out


def torch_mamba2_step(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    state: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    *,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch single-step L=1 Mamba-2 decode update on PyTorch MPS."""
    for name, t in (
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B", B),
        ("C", C),
        ("state", state),
        ("D", D),
        ("z", z),
        ("dt_bias", dt_bias),
    ):
        if t is not None:
            _ensure_mps_tensor(t, name)

    cfg = get_config()
    orig_dtype = x.dtype
    device = x.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "mamba2_step")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    squeeze_seq = int(x.ndim) == 4
    x_3d = x[:, 0] if squeeze_seq else x
    dt_2d = dt[:, 0] if int(dt.ndim) == 3 else dt
    B_3d = B[:, 0] if int(B.ndim) == 4 else B
    C_3d = C[:, 0] if int(C.ndim) == 4 else C
    z_3d = (z[:, 0] if int(z.ndim) == 4 else z) if z is not None else None

    batch, nheads, head_dim = (int(d) for d in x_3d.shape)
    ngroups, d_state = int(B_3d.shape[1]), int(B_3d.shape[2])
    heads_per_group = nheads // ngroups
    d_mode = 0 if D is None else (1 if int(D.ndim) == 1 else 2)

    with torch.autograd.profiler.record_function("metal_ssm::mamba2_step"):
        lib, cache_hit = _get_torch_shader(
            "mamba2_ssd",
            "step",
            "mamba2_ssd.metal",
            "mamba2_decode_step",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            head_dim=head_dim,
            d_state=d_state,
        )
        record_dispatch(
            op_name="mamba2_step",
            pass_kind="step",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

        if batch == 0:
            empty_o = torch.empty((0, nheads, head_dim), dtype=orig_dtype, device=device)
            return (empty_o.unsqueeze(1) if squeeze_seq else empty_o), state.clone()

        dummy_io = _alloc_kernel_io(
            (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
        )
        x_k = _to_kernel_io(x_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        dt_k = _to_kernel_io(dt_2d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        A_f32 = A.to(torch.float32).contiguous()
        B_k = _to_kernel_io(B_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        C_k = _to_kernel_io(C_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        st_k = _to_kernel_io(state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        D_f32 = (
            D.to(torch.float32).contiguous()
            if D is not None
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        z_k = (
            _to_kernel_io(z_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if z_3d is not None
            else dummy_io
        )
        dtb_f32 = (
            dt_bias.to(torch.float32).contiguous()
            if dt_bias is not None
            else torch.empty((1,), dtype=torch.float32, device=device)
        )

        out_k = _alloc_kernel_io(
            (batch, nheads, head_dim),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )
        next_k = _alloc_kernel_io(
            (batch, nheads, head_dim, d_state),
            orig_dtype=state.dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )

        params = _make_params_tensor(
            [
                batch,
                1,
                1,
                1,
                nheads,
                heads_per_group,
                d_mode,
                1 if z_3d is not None else 0,
                1 if dt_bias is not None else 0,
                1 if dt_softplus else 0,
                _f32_to_u32_bits(dt_limit[0]),
                _f32_to_u32_bits(dt_limit[1]),
                1,
                1,
                8,
                0,
            ],
            device=device,
        )

        lib.mamba2_decode_step(
            x_k,
            dt_k,
            A_f32,
            B_k,
            C_k,
            st_k,
            D_f32,
            z_k,
            dtb_f32,
            params,
            out_k,
            next_k,
            threads=(_ceil_div(head_dim, 8) * 32, nheads * 8, batch),
            group_size=(32, 8, 1),
        )

        out_3d = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        next_st = _from_kernel_io(next_k, orig_dtype=state.dtype, bitcast_bf16=bitcast_bf16)
        if cfg.check_faults:
            _check_torch_finite((out_3d, next_st), "mamba2_step")
        return (out_3d.unsqueeze(1) if squeeze_seq else out_3d), next_st


# Parameter buffers of the fused block step, keyed by everything that goes into them. A decode
# loop calls the op with the same configuration every token, so the buffer is uploaded once.
_TORCH_BLOCK_STEP_PARAMS: dict[tuple[Any, ...], torch.Tensor] = {}


def torch_mamba2_block_step(
    zxbcdt: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    A: torch.Tensor,
    D: torch.Tensor | None = None,
    *,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    conv_activation: str = "silu",
    rmsnorm: bool = True,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-5,
    norm_group_size: int | None = None,
    norm_before_gate: bool = False,
    cfg: RuntimeConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch the fused Mamba-2 block decode step (conv update + SSD step + gate) on MPS.

    One kernel replaces ``causal_conv1d_update`` + ``mamba2_step`` and the ``SiLU(z)`` gate;
    the group RMSNorm is a handful of framework ops, because its reduction spans threadgroups.
    """
    for name, t in (
        ("zxbcdt", zxbcdt),
        ("conv_state", conv_state),
        ("ssm_state", ssm_state),
        ("conv_weight", conv_weight),
        ("conv_bias", conv_bias),
        ("A", A),
        ("D", D),
        ("dt_bias", dt_bias),
        ("norm_weight", norm_weight),
    ):
        if t is not None and t.device.type != "mps":
            _ensure_mps_tensor(t, name)

    if cfg is None:
        cfg = get_config()
    orig_dtype = zxbcdt.dtype
    device = zxbcdt.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "mamba2_block_step")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, nheads, head_dim, d_state = (int(d) for d in ssm_state.shape)
    d_inner = nheads * head_dim
    conv_ch, conv_width = int(conv_weight.shape[0]), int(conv_weight.shape[1])
    ngroups = (conv_ch - d_inner) // (2 * d_state)
    d_mode = 0 if D is None else (1 if int(D.ndim) == 1 else 2)
    gate_in_kernel = not (rmsnorm and norm_before_gate)

    lib, cache_hit = _get_torch_shader(
        "mamba2_ssd",
        "block_step",
        "mamba2_ssd.metal",
        "mamba2_block_decode_step",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
        d_state=d_state,
    )
    if cfg.profile_dispatch:
        record_dispatch(
            op_name="mamba2_block_step",
            pass_kind="block_step",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

    if batch == 0:
        return (
            torch.empty((0, d_inner), dtype=orig_dtype, device=device),
            conv_state.clone(),
            ssm_state.clone(),
        )

    params_key = (
        device,
        batch,
        conv_width,
        conv_bias is not None,
        conv_activation != "none",
        nheads,
        ngroups,
        d_mode,
        gate_in_kernel,
        dt_bias is not None,
        dt_softplus,
        dt_limit,
    )
    params = _TORCH_BLOCK_STEP_PARAMS.get(params_key)
    if params is None:
        params = _make_params_tensor(
            [
                batch,
                conv_width,
                1 if conv_bias is not None else 0,
                1 if conv_activation != "none" else 0,
                nheads,
                nheads // ngroups,
                d_mode,
                1 if gate_in_kernel else 0,
                1 if dt_bias is not None else 0,
                1 if dt_softplus else 0,
                _f32_to_u32_bits(dt_limit[0]),
                _f32_to_u32_bits(dt_limit[1]),
            ],
            device=device,
        )
        if len(_TORCH_BLOCK_STEP_PARAMS) >= 64:
            _TORCH_BLOCK_STEP_PARAMS.clear()
        _TORCH_BLOCK_STEP_PARAMS[params_key] = params

    f32 = torch.float32
    with torch.no_grad():
        zx_k = _to_kernel_io(zxbcdt, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        cs_k = _to_kernel_io(conv_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        cw_k = _to_kernel_io(conv_weight, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        cb_k = (
            _to_kernel_io(conv_bias, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if conv_bias is not None
            else _alloc_kernel_io(
                (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
            )
        )
        st_k = _to_kernel_io(ssm_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        A_f32 = A.to(f32).contiguous()
        D_f32 = (
            D.to(f32).contiguous() if D is not None else torch.empty((1,), dtype=f32, device=device)
        )
        dtb_f32 = (
            dt_bias.to(f32).contiguous()
            if dt_bias is not None
            else torch.empty((1,), dtype=f32, device=device)
        )

        out_k = _alloc_kernel_io(
            (batch, d_inner), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
        )
        conv_k = _alloc_kernel_io(
            (batch, conv_ch, conv_width - 1),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )
        next_k = _alloc_kernel_io(
            (batch, nheads, head_dim, d_state),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )

        lib.mamba2_block_decode_step(
            zx_k,
            cs_k,
            cw_k,
            cb_k,
            A_f32,
            st_k,
            D_f32,
            dtb_f32,
            params,
            out_k,
            conv_k,
            next_k,
            threads=(_ceil_div(head_dim, 8) * 32, nheads * 8, batch),
            group_size=(32, 8, 1),
        )

        y = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        next_conv = _from_kernel_io(conv_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        next_state = _from_kernel_io(next_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)

        if rmsnorm:
            y_f32 = y.to(f32)
            group = d_inner if norm_group_size is None else int(norm_group_size)
            u = y_f32 if group == d_inner else y_f32.view(batch, d_inner // group, group)
            y_f32 = u * torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + norm_eps)
            if group != d_inner:
                y_f32 = y_f32.view(batch, d_inner)
            if norm_weight is not None:
                y_f32 = y_f32 * norm_weight.to(f32)
            if norm_before_gate:
                y_f32 = y_f32 * torch.nn.functional.silu(zxbcdt[:, :d_inner].to(f32))
            y = y_f32.to(orig_dtype)

    if cfg.check_faults:
        _check_torch_finite((y, next_state), "mamba2_block_step")
    return y, next_conv, next_state


# =============================================================================
# 4. Gated DeltaNet Chunked WY & Decode Step
# =============================================================================


def _compute_torch_deltanet_hybrid_intra(
    q_p: torch.Tensor,
    k_p: torch.Tensor,
    gamma_out: torch.Tensor,
    v_new_out: torch.Tensor,
    out_inter: torch.Tensor,
    *,
    eff_scale: float,
    num_chunks: int,
    h_v: int,
    h_k: int,
) -> torch.Tensor:
    bsz, t_pad, _, k_dim = (int(d) for d in q_p.shape)
    v_dim = int(v_new_out.shape[3])
    heads_per_group = h_v // h_k

    Q_c = (
        (q_p.to(torch.float32) * eff_scale)
        .view(bsz, num_chunks, 64, h_k, k_dim)
        .permute(0, 1, 3, 2, 4)
    )
    K_c = k_p.to(torch.float32).view(bsz, num_chunks, 64, h_k, k_dim).permute(0, 1, 3, 2, 4)
    QK = torch.matmul(Q_c, K_c.transpose(-1, -2))
    if heads_per_group > 1:
        QK = QK.repeat_interleave(heads_per_group, dim=2)

    gam_c = gamma_out.view(bsz, num_chunks, 64, h_v).permute(0, 1, 3, 2)
    incl_mask = torch.tril(torch.ones((64, 64), dtype=torch.bool, device=q_p.device))
    diff = torch.where(
        incl_mask,
        gam_c.unsqueeze(-1) - gam_c.unsqueeze(-2),
        torch.zeros((1,), dtype=torch.float32, device=q_p.device),
    )
    decay_incl = torch.exp(torch.clamp(diff, min=-88.0, max=0.0)) * incl_mask.to(torch.float32)

    v_new_c = v_new_out.view(bsz, num_chunks, 64, h_v, v_dim).permute(0, 1, 3, 2, 4)
    intra_c = torch.matmul(QK * decay_incl, v_new_c)
    intra_flat = intra_c.permute(0, 1, 3, 2, 4).reshape(bsz, t_pad, h_v, v_dim)
    return out_inter + intra_flat


def _gated_deltanet_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_io: torch.Tensor,
    beta_io: torch.Tensor,
    initial_state: torch.Tensor | None,
    seq_id: torch.Tensor | None,
    chunk_has_boundary: torch.Tensor | None,
    passthrough_mask: torch.Tensor | None,
    num_state_seqs: int,
    eff_scale: float,
    return_final_state: bool,
    quant_mode_req: str,
    anchor_every_req: int,
    seed_req: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cfg = get_config()
    orig_dtype = v.dtype
    device = v.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "gated_deltanet")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, seq_len, h_k, k_dim = (int(d) for d in q.shape)
    h_v, v_dim = int(v.shape[2]), int(v.shape[3])
    heads_per_group = h_v // h_k
    has_varlen = seq_id is not None
    has_init = initial_state is not None
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs

    if batch == 0 or seq_len == 0:
        empty_out = torch.empty_like(v)
        if return_final_state:
            if initial_state is not None and seq_len == 0:
                fin_e = (
                    _apply_torch_state_passthrough(
                        torch.zeros_like(initial_state), initial_state, passthrough_mask
                    )
                    if has_varlen
                    else initial_state.clone()
                )
            else:
                fin_e = torch.zeros(
                    (state_batch, h_v, k_dim, v_dim), dtype=orig_dtype, device=device
                )
        else:
            fin_e = torch.empty((0,), dtype=orig_dtype, device=device)
        return (
            empty_out,
            fin_e,
            torch.empty((1,), dtype=torch.uint8, device=device),
            torch.empty((1,), dtype=torch.float16, device=device),
            torch.empty((1,), dtype=torch.float32, device=device),
        )

    pad_len = (64 - (seq_len % 64)) % 64
    t_pad = seq_len + pad_len
    num_chunks = t_pad // 64
    quant_mode, anchor_every, seed_u32 = _resolve_ckpt_mode_torch(
        quant_mode_req, anchor_every_req, seed_req, k_dim, cfg.disable_state_quant
    )
    use_fused = should_use_fused_tiles(v_dim, k_dim, 64, cfg)

    q_p = F.pad(q, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else q
    k_p = F.pad(k, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else k
    v_p = F.pad(v, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else v
    g_p = F.pad(g_io, (0, 0, 0, pad_len)) if pad_len > 0 else g_io
    beta_p = F.pad(beta_io, (0, 0, 0, pad_len)) if pad_len > 0 else beta_io

    dummy_io = _alloc_kernel_io(
        (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
    )
    q_k = _to_kernel_io(q_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    k_k = _to_kernel_io(k_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    v_k = _to_kernel_io(v_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    g_k = _to_kernel_io(g_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    b_k = _to_kernel_io(beta_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    init_k = (
        _to_kernel_io(initial_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if initial_state is not None
        else dummy_io
    )
    seq_k = (
        seq_id.contiguous()
        if seq_id is not None
        else torch.empty((1,), dtype=torch.int32, device=device)
    )
    bnd_k = (
        chunk_has_boundary.contiguous()
        if chunk_has_boundary is not None
        else torch.empty((1,), dtype=torch.uint8, device=device)
    )

    if return_final_state and state_batch > 0:
        fin_k = _alloc_kernel_io(
            (state_batch, h_v, k_dim, v_dim),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
            zero_init=has_varlen,
        )
    else:
        fin_k = dummy_io

    ckpt_elems = batch * num_chunks * h_v * v_dim * k_dim
    if quant_mode == "int8_sym_g64":
        ckpt_state = torch.empty((ckpt_elems,), dtype=torch.uint8, device=device)
        ckpt_scales = torch.empty(
            (batch, num_chunks, h_v, v_dim, k_dim // 64),
            dtype=torch.float16,
            device=device,
        )
        num_anchors = _ceil_div(num_chunks, anchor_every)
        ckpt_anchors = torch.empty(
            (batch, num_anchors, h_v, v_dim, k_dim),
            dtype=torch.float32,
            device=device,
        )
        ckpt_bytes = ckpt_elems + ckpt_scales.numel() * 2 + ckpt_anchors.numel() * 4
    else:
        elem_b = 4 if io_dtype == "fp32" else 2
        ckpt_state = torch.empty((ckpt_elems * elem_b,), dtype=torch.uint8, device=device)
        ckpt_scales = torch.empty((1,), dtype=torch.float16, device=device)
        ckpt_anchors = torch.empty((1,), dtype=torch.float32, device=device)
        ckpt_bytes = ckpt_elems * elem_b

    get_memory_ledger().update_training_checkpoints(ckpt_bytes)

    params = _make_params_tensor(
        [
            batch,
            seq_len,
            t_pad,
            num_chunks,
            h_v,
            heads_per_group,
            _f32_to_u32_bits(eff_scale),
            0,
            1 if has_init else 0,
            1 if return_final_state else 0,
            anchor_every,
            seed_u32,
        ],
        device=device,
    )

    with torch.autograd.profiler.record_function("metal_ssm::gated_deltanet_fwd"):
        wy_lib, wy_hit = _get_torch_shader(
            "gated_deltanet",
            "wy_solve_fwd",
            "gated_deltanet.metal",
            "deltanet_wy_solve_fwd",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            head_dim=v_dim,
            d_state=k_dim,
            state_quant_mode=quant_mode,
            has_varlen=has_varlen,
        )
        record_dispatch(
            op_name="gated_deltanet",
            pass_kind="wy_solve_fwd",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=wy_hit,
        )
        W_out = torch.empty((batch, t_pad, h_v, k_dim), dtype=torch.float32, device=device)
        U_out = torch.empty((batch, t_pad, h_v, v_dim), dtype=torch.float32, device=device)
        gamma_out = torch.empty((batch, t_pad, h_v), dtype=torch.float32, device=device)
        wy_lib.deltanet_wy_solve_fwd(
            k_k,
            v_k,
            g_k,
            b_k,
            seq_k,
            params,
            W_out,
            U_out,
            gamma_out,
            threads=(num_chunks * 128, h_v, batch),
            group_size=(128, 1, 1),
        )

        if use_fused:
            fused_bout = min(min(v_dim, max(1, 2048 // k_dim)), 32)
            f_lib, f_hit = _get_torch_shader(
                "gated_deltanet",
                "fused_fwd",
                "gated_deltanet.metal",
                "deltanet_fused_chunk_fwd",
                effective_tier=effective_tier,
                io_dtype=io_dtype,
                head_dim=v_dim,
                d_state=k_dim,
                state_quant_mode=quant_mode,
                has_varlen=has_varlen,
            )
            record_dispatch(
                op_name="gated_deltanet",
                pass_kind="fused_fwd",
                framework="torch",
                requested_tier=requested_tier,
                executed_tier=effective_tier,
                execution_path="fused_tiles",
                cache_hit=f_hit,
            )
            out_k = _alloc_kernel_io(
                (batch, t_pad, h_v, v_dim),
                orig_dtype=orig_dtype,
                bitcast_bf16=bitcast_bf16,
                device=device,
            )
            f_lib.deltanet_fused_chunk_fwd(
                q_k,
                k_k,
                v_k,
                g_k,
                b_k,
                W_out,
                U_out,
                gamma_out,
                init_k,
                seq_k,
                bnd_k,
                params,
                out_k,
                fin_k,
                ckpt_state,
                ckpt_scales,
                ckpt_anchors,
                threads=(_ceil_div(v_dim, fused_bout) * 128, h_v, batch),
                group_size=(128, 1, 1),
            )
            out = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)[
                :, :seq_len, :, :
            ]
        else:
            b_out = min(v_dim, max(1, 2048 // k_dim))
            ic_lib, ic_hit = _get_torch_shader(
                "gated_deltanet",
                "inter_chunk_fwd",
                "gated_deltanet.metal",
                "deltanet_inter_chunk_fwd",
                effective_tier=effective_tier,
                io_dtype=io_dtype,
                head_dim=v_dim,
                d_state=k_dim,
                state_quant_mode=quant_mode,
                has_varlen=has_varlen,
            )
            record_dispatch(
                op_name="gated_deltanet",
                pass_kind="inter_chunk_fwd",
                framework="torch",
                requested_tier=requested_tier,
                executed_tier=effective_tier,
                execution_path="hybrid_matmul",
                cache_hit=ic_hit,
            )
            v_new_out = torch.empty((batch, t_pad, h_v, v_dim), dtype=torch.float32, device=device)
            out_inter = torch.empty((batch, t_pad, h_v, v_dim), dtype=torch.float32, device=device)
            ic_lib.deltanet_inter_chunk_fwd(
                q_k,
                k_k,
                v_k,
                g_k,
                b_k,
                W_out,
                U_out,
                gamma_out,
                init_k,
                seq_k,
                bnd_k,
                params,
                v_new_out,
                out_inter,
                fin_k,
                ckpt_state,
                ckpt_scales,
                ckpt_anchors,
                threads=(_ceil_div(v_dim, b_out) * 128, h_v, batch),
                group_size=(128, 1, 1),
            )
            out_f32 = _compute_torch_deltanet_hybrid_intra(
                q_p,
                k_p,
                gamma_out,
                v_new_out,
                out_inter,
                eff_scale=eff_scale,
                num_chunks=num_chunks,
                h_v=h_v,
                h_k=h_k,
            )
            out = out_f32[:, :seq_len, :, :].to(orig_dtype)

        if return_final_state:
            fin = (
                torch.zeros((state_batch, h_v, k_dim, v_dim), dtype=orig_dtype, device=device)
                if state_batch == 0
                else _from_kernel_io(fin_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
            )
            if has_varlen and initial_state is not None:
                fin = _apply_torch_state_passthrough(fin, initial_state, passthrough_mask)
        else:
            fin = torch.empty((0,), dtype=orig_dtype, device=device)

        if cfg.check_faults:
            _check_torch_finite((out, fin) if return_final_state else (out,), "gated_deltanet")
        return out, fin, ckpt_state, ckpt_scales, ckpt_anchors


def _gated_deltanet_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_io: torch.Tensor,
    beta_io: torch.Tensor,
    initial_state: torch.Tensor | None,
    seq_id: torch.Tensor | None,
    chunk_has_boundary: torch.Tensor | None,
    passthrough_mask: torch.Tensor | None,
    num_state_seqs: int,
    eff_scale: float,
    return_final_state: bool,
    quant_mode_req: str,
    anchor_every_req: int,
    seed_req: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        k,
        g_io,
        beta_io,
        seq_id,
        chunk_has_boundary,
        passthrough_mask,
        eff_scale,
        quant_mode_req,
        anchor_every_req,
        seed_req,
    )
    batch, seq_len, h_v, v_dim = (int(d) for d in v.shape)
    k_dim = int(q.shape[3])
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs
    out = torch.empty((batch, seq_len, h_v, v_dim), dtype=v.dtype, device=v.device)
    fin = (
        torch.empty((state_batch, h_v, k_dim, v_dim), dtype=v.dtype, device=v.device)
        if return_final_state
        else torch.empty((0,), dtype=v.dtype, device=v.device)
    )
    return (
        out,
        fin,
        torch.empty((1,), dtype=torch.uint8, device=v.device),
        torch.empty((1,), dtype=torch.float16, device=v.device),
        torch.empty((1,), dtype=torch.float32, device=v.device),
    )


_gated_deltanet_fwd_op: Any = torch.library.custom_op(
    "metal_ssm::_gated_deltanet_fwd", mutates_args=()
)(_gated_deltanet_fwd_impl)
_gated_deltanet_fwd_op.register_fake(_gated_deltanet_fwd_fake)


def _gated_deltanet_setup_ctx(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    (
        q,
        k,
        v,
        g_io,
        beta_io,
        initial_state,
        seq_id,
        chunk_has_boundary,
        passthrough_mask,
        _num_seqs,
        eff_scale,
        return_final_state,
        quant_mode_req,
        anchor_every_req,
        seed_req,
    ) = inputs
    out, fin, ckpt_state, ckpt_scales, ckpt_anchors = output
    ctx.save_for_backward(
        q,
        k,
        v,
        g_io,
        beta_io,
        initial_state,
        seq_id,
        chunk_has_boundary,
        passthrough_mask,
        ckpt_state,
        ckpt_scales,
        ckpt_anchors,
    )
    ctx.eff_scale = float(eff_scale)
    ctx.return_final_state = bool(return_final_state)
    ctx.quant_mode_req = str(quant_mode_req)
    ctx.anchor_every_req = int(anchor_every_req)
    ctx.seed_req = int(seed_req)
    ctx.out_shape = tuple(int(d) for d in out.shape)
    ctx.fin_shape = tuple(int(d) for d in fin.shape)
    ctx.orig_dtype = v.dtype
    ctx.device = v.device


def _gated_deltanet_autograd_bwd_impl(
    ctx: Any,
    grad_out: torch.Tensor | None,
    grad_fin: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    (
        q,
        k,
        v,
        g_io,
        beta_io,
        initial_state,
        seq_id,
        chunk_has_boundary,
        passthrough_mask,
        ckpt_state,
        ckpt_scales,
        ckpt_anchors,
    ) = ctx.saved_tensors

    cfg = get_config()
    orig_dtype = v.dtype
    device = v.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "gated_deltanet")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, seq_len, h_k, k_dim = (int(d) for d in q.shape)
    h_v, v_dim = int(v.shape[2]), int(v.shape[3])
    heads_per_group = h_v // h_k
    has_varlen = seq_id is not None
    has_init = initial_state is not None

    if batch == 0 or seq_len == 0:
        return (
            torch.zeros_like(q) if ctx.needs_input_grad[0] else None,
            torch.zeros_like(k) if ctx.needs_input_grad[1] else None,
            torch.zeros_like(v) if ctx.needs_input_grad[2] else None,
            torch.zeros_like(g_io) if ctx.needs_input_grad[3] else None,
            torch.zeros_like(beta_io) if ctx.needs_input_grad[4] else None,
            (
                (
                    _apply_torch_state_passthrough(
                        torch.zeros_like(initial_state), grad_fin, passthrough_mask
                    )
                    if has_varlen
                    else grad_fin.to(initial_state.dtype)
                )
                if (
                    initial_state is not None
                    and ctx.needs_input_grad[5]
                    and ctx.return_final_state
                    and grad_fin is not None
                    and seq_len == 0
                )
                else (
                    torch.zeros_like(initial_state)
                    if (initial_state is not None and ctx.needs_input_grad[5])
                    else None
                )
            ),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    dout = (
        grad_out
        if grad_out is not None
        else torch.zeros(ctx.out_shape, dtype=orig_dtype, device=device)
    )
    dfin = (
        grad_fin
        if (ctx.return_final_state and grad_fin is not None)
        else (
            torch.zeros(ctx.fin_shape, dtype=orig_dtype, device=device)
            if ctx.return_final_state
            else None
        )
    )

    pad_len = (64 - (seq_len % 64)) % 64
    t_pad = seq_len + pad_len
    num_chunks = t_pad // 64
    quant_mode, anchor_every, seed_u32 = _resolve_ckpt_mode_torch(
        ctx.quant_mode_req,
        ctx.anchor_every_req,
        ctx.seed_req,
        k_dim,
        cfg.disable_state_quant,
    )

    q_p = F.pad(q, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else q
    k_p = F.pad(k, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else k
    v_p = F.pad(v, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else v
    g_p = F.pad(g_io, (0, 0, 0, pad_len)) if pad_len > 0 else g_io
    beta_p = F.pad(beta_io, (0, 0, 0, pad_len)) if pad_len > 0 else beta_io
    dout_p = F.pad(dout, (0, 0, 0, 0, 0, pad_len)) if pad_len > 0 else dout

    dummy_io = _alloc_kernel_io(
        (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
    )
    q_k = _to_kernel_io(q_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    k_k = _to_kernel_io(k_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    v_k = _to_kernel_io(v_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    g_k = _to_kernel_io(g_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    b_k = _to_kernel_io(beta_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    init_k = (
        _to_kernel_io(initial_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if initial_state is not None
        else dummy_io
    )
    dout_k = _to_kernel_io(dout_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    dfin_k = (
        _to_kernel_io(dfin, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if (ctx.return_final_state and dfin is not None)
        else dummy_io
    )
    seq_k = (
        seq_id.contiguous()
        if seq_id is not None
        else torch.empty((1,), dtype=torch.int32, device=device)
    )
    bnd_k = (
        chunk_has_boundary.contiguous()
        if chunk_has_boundary is not None
        else torch.empty((1,), dtype=torch.uint8, device=device)
    )

    dq_f32 = torch.zeros((batch, t_pad, h_k, k_dim), dtype=torch.float32, device=device)
    dk_f32 = torch.zeros((batch, t_pad, h_k, k_dim), dtype=torch.float32, device=device)
    dv_k = _alloc_kernel_io(
        (batch, t_pad, h_v, v_dim),
        orig_dtype=orig_dtype,
        bitcast_bf16=bitcast_bf16,
        device=device,
        zero_init=True,
    )
    dg_f32 = torch.zeros((batch, t_pad, h_v), dtype=torch.float32, device=device)
    dbeta_f32 = torch.zeros((batch, t_pad, h_v), dtype=torch.float32, device=device)
    dinit_f32 = (
        torch.zeros(initial_state.shape, dtype=torch.float32, device=device)
        if (initial_state is not None and initial_state.numel() > 0)
        else torch.zeros((1,), dtype=torch.float32, device=device)
    )

    params = _make_params_tensor(
        [
            batch,
            seq_len,
            t_pad,
            num_chunks,
            h_v,
            heads_per_group,
            _f32_to_u32_bits(ctx.eff_scale),
            0,
            1 if has_init else 0,
            1 if ctx.return_final_state else 0,
            anchor_every,
            seed_u32,
        ],
        device=device,
    )

    with torch.autograd.profiler.record_function("metal_ssm::gated_deltanet_bwd"):
        bwd_lib, bwd_hit = _get_torch_shader(
            "gated_deltanet",
            "bwd",
            "gated_deltanet.metal",
            "deltanet_recompute_bwd",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            head_dim=v_dim,
            d_state=k_dim,
            state_quant_mode=quant_mode,
            has_varlen=has_varlen,
        )
        record_dispatch(
            op_name="gated_deltanet",
            pass_kind="bwd",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=bwd_hit,
        )
        bwd_vtile = 8 if k_dim <= 64 else (4 if k_dim <= 128 else (2 if k_dim <= 256 else 1))
        bwd_lib.deltanet_recompute_bwd(
            q_k,
            k_k,
            v_k,
            g_k,
            b_k,
            init_k,
            dout_k,
            dfin_k,
            ckpt_state,
            ckpt_scales,
            ckpt_anchors,
            seq_k,
            bnd_k,
            params,
            dq_f32,
            dk_f32,
            dv_k,
            dg_f32,
            dbeta_f32,
            dinit_f32,
            threads=(_ceil_div(v_dim, bwd_vtile) * 256, h_v, batch),
            group_size=(256, 1, 1),
        )

    dq = dq_f32[:, :seq_len, :, :].to(q.dtype)
    dk = dk_f32[:, :seq_len, :, :].to(k.dtype)
    dv = _from_kernel_io(dv_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)[:, :seq_len, :, :]
    dg = dg_f32[:, :seq_len, :].to(g_io.dtype)
    dbeta = dbeta_f32[:, :seq_len, :].to(beta_io.dtype)
    if initial_state is not None:
        if initial_state.numel() == 0:
            dinit = torch.zeros_like(initial_state)
        else:
            dinit = dinit_f32.to(initial_state.dtype)
            if has_varlen and ctx.return_final_state and dfin is not None:
                dinit = _apply_torch_state_passthrough(dinit, dfin, passthrough_mask)
    else:
        dinit = None

    if cfg.check_faults:
        _check_torch_finite((dq, dk, dv, dg, dbeta, dinit), "gated_deltanet_bwd")

    return (
        dq if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        dv if ctx.needs_input_grad[2] else None,
        dg if ctx.needs_input_grad[3] else None,
        dbeta if ctx.needs_input_grad[4] else None,
        dinit if (initial_state is not None and ctx.needs_input_grad[5]) else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def _gated_deltanet_autograd_bwd(
    ctx: Any,
    grad_out: torch.Tensor | None,
    grad_fin: torch.Tensor | None,
    _g_cs: torch.Tensor | None,
    _g_csc: torch.Tensor | None,
    _g_can: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    with _trace_cpp_autograd_thread():
        return _gated_deltanet_autograd_bwd_impl(ctx, grad_out, grad_fin)


_gated_deltanet_fwd_op.register_autograd(
    _gated_deltanet_autograd_bwd, setup_context=_gated_deltanet_setup_ctx
)


def _delta_chunk_scan(
    w_v: torch.Tensor,
    w_k: torch.Tensor,
    q_in: torch.Tensor,
    k_out: torch.Tensor,
    intra: torch.Tensor,
    carry: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Carry the state ``(B, H, K, V)`` of a delta rule from chunk to chunk (dim 2).

    ``w_v`` and ``w_k`` are the solved values and keys, ``q_in`` the queries that read the
    incoming state, ``k_out`` the keys as they enter the outgoing one, ``intra`` the
    query-key products inside a chunk and ``carry`` the decay of the state over it.
    """
    outs = []
    for wv, wk, qi, ko, att, c in zip(
        w_v.unbind(2),
        w_k.unbind(2),
        q_in.unbind(2),
        k_out.transpose(-1, -2).unbind(2),
        intra.unbind(2),
        carry.unbind(2),
        strict=True,
    ):
        new = wv - wk @ state
        outs.append(qi @ state + att @ new)
        state = state * c + ko @ new
    return torch.cat(outs, dim=2), state


def _gated_deltanet_matmul(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    eff_scale: float,
    l2norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense Gated DeltaNet from matmuls and a triangular solve, in fp32.

    Each chunk of 64 tokens solves ``(I + L) W = [beta * v, beta * decayed k]`` with
    ``L_ij = beta_i <k_i, k_j> decay_ij`` (``i > j``), for all chunks at once; only the state
    then goes from chunk to chunk.  Autograd differentiates the ops themselves.
    """
    f32 = torch.float32
    batch, seq_len, h_k, k_dim = (int(d) for d in q.shape)
    h_v, v_dim = int(v.shape[2]), int(v.shape[3])
    groups = h_v // h_k
    pad = -seq_len % 64

    def chunked(t: torch.Tensor) -> torch.Tensor:
        """(B, L, H, D) -> (B, H, chunks, 64, D)"""
        t = F.pad(t.to(f32), (0, 0, 0, 0, 0, pad))
        return t.reshape(batch, -1, 64, t.shape[2], t.shape[3]).permute(0, 3, 1, 2, 4)

    def per_value_head(t: torch.Tensor) -> torch.Tensor:
        return t.repeat_interleave(groups, dim=1) if groups > 1 else t

    qc, kc, vc = chunked(q), chunked(k), chunked(v)
    if l2norm:
        qc = qc * torch.rsqrt(qc.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        kc = kc * torch.rsqrt(kc.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    qc = qc * eff_scale
    bc = chunked(beta.unsqueeze(-1))
    cum = chunked(g.unsqueeze(-1)).cumsum(dim=3)

    upper = torch.ones((64, 64), dtype=torch.bool, device=q.device).triu(1)
    decay = (cum - cum.transpose(-1, -2)).masked_fill(upper, float("-inf")).exp()
    kt = kc.transpose(-1, -2)
    system = per_value_head(kc @ kt) * decay * bc
    intra = per_value_head(qc @ kt) * decay
    qc, kc = per_value_head(qc), per_value_head(kc)
    cum_exp = cum.exp()
    solved = torch.linalg.solve_triangular(
        system, torch.cat((vc * bc, kc * (bc * cum_exp)), dim=-1), upper=False, unitriangular=True
    )
    w_v, w_k = solved.split((v_dim, k_dim), dim=-1)

    state = (
        torch.zeros((batch, h_v, k_dim, v_dim), dtype=f32, device=q.device)
        if initial_state is None
        else initial_state.to(f32)
    )
    out, state = _delta_chunk_scan(
        w_v,
        w_k,
        qc * cum_exp,
        kc * (cum[..., -1:, :] - cum).exp(),
        intra,
        cum_exp[..., -1:, :],
        state,
    )
    out = out[:, :, :seq_len].transpose(1, 2)
    return out.to(v.dtype, memory_format=torch.contiguous_format), state.to(v.dtype)


def torch_gated_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    chunk_size: int = 64,
    cu_seqlens: torch.Tensor | None = None,
    checkpoint_policy: CheckpointPolicy | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch Chunked Gated DeltaNet on PyTorch MPS."""
    del chunk_size
    for name, t in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("g", g),
        ("beta", beta),
        ("initial_state", initial_state),
    ):
        if t is not None:
            _ensure_mps_tensor(t, name)

    cfg = get_config()
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    orig_dtype = v.dtype
    batch, seq_len, _hk, k_dim = (int(d) for d in q.shape)
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    # Dense sequences are faster as matmuls.  The kernels take packed ones, and calls that
    # set how training checkpoints the state.
    if (
        cu_seqlens is None
        and checkpoint_policy is None
        and not cfg.disable_fused_tiles
        and batch > 0
        and seq_len > 0
    ):
        record_dispatch(
            op_name="gated_deltanet",
            pass_kind="fwd",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="matmul",
            cache_hit=True,
        )
        with torch.autograd.profiler.record_function("metal_ssm::gated_deltanet_matmul"):
            args = (q, k, v, g, beta, initial_state, eff_scale, use_qk_l2norm_in_kernel)
            if torch.is_grad_enabled() and any(
                t is not None and t.requires_grad for t in (q, k, v, g, beta, initial_state)
            ):
                # The intermediates take about 5 times the memory of the inputs: the backward
                # recomputes them, so that a model holds those of one layer at a time.
                y, final = torch_checkpoint(
                    _gated_deltanet_matmul, *args, use_reentrant=False, preserve_rng_state=False
                )
            else:
                y, final = _gated_deltanet_matmul(*args)
        if cfg.check_faults:
            _check_torch_finite((y, final), "gated_deltanet")
        return (y, final) if return_final_state else y

    if use_qk_l2norm_in_kernel:
        qf = q.to(torch.float32)
        kf = k.to(torch.float32)
        q_prep = (qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)).to(orig_dtype)
        k_prep = (kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)).to(orig_dtype)
    else:
        q_prep = q
        k_prep = k

    g_io = g.to(orig_dtype) if g.dtype != orig_dtype else g
    beta_io = beta.to(orig_dtype) if beta.dtype != orig_dtype else beta

    pad_len = (64 - (seq_len % 64)) % 64
    t_pad = seq_len + pad_len
    num_chunks = t_pad // 64

    seq_id, bndry, num_state_seqs = _run_torch_varlen_tile_map(
        cu_seqlens,
        None,
        batch=batch,
        seq_len=seq_len,
        t_pad=t_pad,
        num_chunks=num_chunks,
        init_state=initial_state,
        device=v.device,
        effective_tier=effective_tier,
        requested_tier=requested_tier,
        check_faults=cfg.check_faults,
        op_name="gated_deltanet",
    )

    q_mode = checkpoint_policy.quant_mode if checkpoint_policy is not None else "none"
    anc = checkpoint_policy.anchor_every_n_chunks if checkpoint_policy is not None else 8
    sd = checkpoint_policy.seed if checkpoint_policy is not None else 0
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs
    passthrough_mask = _compute_torch_varlen_passthrough_mask(
        cu_seqlens,
        seq_id,
        seq_len=seq_len,
        state_batch=state_batch,
        per_batch_state=False,
        device=v.device,
    )

    out, fin, _cs, _csc, _can = cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        _gated_deltanet_fwd_op(
            q_prep,
            k_prep,
            v,
            g_io,
            beta_io,
            initial_state,
            seq_id,
            bndry,
            passthrough_mask,
            num_state_seqs,
            eff_scale,
            bool(return_final_state),
            q_mode,
            int(anc),
            int(sd),
        ),
    )
    if return_final_state:
        return out, fin
    return out


def torch_gated_deltanet_block_step(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_state: torch.Tensor,
    state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    *,
    A: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    beta_sigmoid: bool = True,
    beta_scale: float = 1.0,
    conv_activation: str = "silu",
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    rmsnorm: bool = True,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-5,
    cfg: RuntimeConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch the fused Gated DeltaNet block decode step on MPS.

    One kernel replaces the ``causal_conv1d_update`` over ``[q | k | v]``, the decay / beta
    activations and ``gated_deltanet_step``; the per-head gated RMSNorm is a handful of
    framework ops, because its reduction spans threadgroups.
    """
    for name, t in (
        ("qkv", qkv),
        ("a", a),
        ("b", b),
        ("conv_state", conv_state),
        ("state", state),
        ("conv_weight", conv_weight),
        ("conv_bias", conv_bias),
        ("gate", gate),
        ("A", A),
        ("dt_bias", dt_bias),
        ("norm_weight", norm_weight),
    ):
        if t is not None and t.device.type != "mps":
            _ensure_mps_tensor(t, name)

    if cfg is None:
        cfg = get_config()
    orig_dtype = qkv.dtype
    device = qkv.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "gated_deltanet_block_step")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, h_v, k_dim, v_dim = (int(d) for d in state.shape)
    val_dim = h_v * v_dim
    conv_ch, conv_width = int(conv_weight.shape[0]), int(conv_weight.shape[1])
    h_k = (conv_ch - val_dim) // (2 * k_dim)
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    lib, cache_hit = _get_torch_shader(
        "gated_deltanet",
        "block_step",
        "gated_deltanet.metal",
        "deltanet_block_decode_step",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=v_dim,
        d_state=k_dim,
    )
    if cfg.profile_dispatch:
        record_dispatch(
            op_name="gated_deltanet_block_step",
            pass_kind="block_step",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

    if batch == 0:
        return (
            torch.empty((0, val_dim), dtype=orig_dtype, device=device),
            conv_state.clone(),
            state.clone(),
        )

    params_key = (
        "gdn",
        device,
        batch,
        conv_width,
        conv_bias is not None,
        conv_activation != "none",
        h_v,
        h_k,
        eff_scale,
        use_qk_l2norm_in_kernel,
        A is not None,
        dt_bias is not None,
        beta_sigmoid,
        beta_scale,
    )
    params = _TORCH_BLOCK_STEP_PARAMS.get(params_key)
    if params is None:
        params = _make_params_tensor(
            [
                batch,
                conv_width,
                1 if conv_bias is not None else 0,
                1 if conv_activation != "none" else 0,
                h_v,
                h_v // h_k,
                _f32_to_u32_bits(eff_scale),
                1 if use_qk_l2norm_in_kernel else 0,
                1 if A is not None else 0,
                1 if (A is not None and dt_bias is not None) else 0,
                1 if beta_sigmoid else 0,
                _f32_to_u32_bits(beta_scale),
            ],
            device=device,
        )
        if len(_TORCH_BLOCK_STEP_PARAMS) >= 64:
            _TORCH_BLOCK_STEP_PARAMS.clear()
        _TORCH_BLOCK_STEP_PARAMS[params_key] = params

    f32 = torch.float32
    with torch.no_grad():
        qkv_k = _to_kernel_io(qkv, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        a_k = _to_kernel_io(a.to(orig_dtype), bitcast_bf16=bitcast_bf16, force_contiguous=True)
        b_k = _to_kernel_io(b.to(orig_dtype), bitcast_bf16=bitcast_bf16, force_contiguous=True)
        cs_k = _to_kernel_io(conv_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        cw_k = _to_kernel_io(conv_weight, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        cb_k = (
            _to_kernel_io(conv_bias, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if conv_bias is not None
            else _alloc_kernel_io(
                (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
            )
        )
        st_k = _to_kernel_io(state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        A_f32 = (
            A.to(f32).contiguous() if A is not None else torch.empty((1,), dtype=f32, device=device)
        )
        dtb_f32 = (
            dt_bias.to(f32).contiguous()
            if (A is not None and dt_bias is not None)
            else torch.empty((1,), dtype=f32, device=device)
        )

        out_k = _alloc_kernel_io(
            (batch, val_dim), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
        )
        conv_k = _alloc_kernel_io(
            (batch, conv_ch, conv_width - 1),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )
        next_k = _alloc_kernel_io(
            (batch, h_v, k_dim, v_dim),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )

        lib.deltanet_block_decode_step(
            qkv_k,
            a_k,
            b_k,
            cs_k,
            cw_k,
            cb_k,
            A_f32,
            dtb_f32,
            st_k,
            params,
            out_k,
            conv_k,
            next_k,
            threads=(_ceil_div(v_dim, 8) * 32, h_v * 8, batch),
            group_size=(32, 8, 1),
        )

        out = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        next_conv = _from_kernel_io(conv_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        next_state = _from_kernel_io(next_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)

        if rmsnorm or gate is not None:
            o_f32 = out.to(f32)
            if rmsnorm:
                u = o_f32.view(batch, h_v, v_dim)
                u = u * torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + norm_eps)
                if norm_weight is not None and int(norm_weight.shape[0]) == v_dim:
                    u = u * norm_weight.to(f32)
                o_f32 = u.view(batch, val_dim)
                if norm_weight is not None and int(norm_weight.shape[0]) != v_dim:
                    o_f32 = o_f32 * norm_weight.to(f32)
            if gate is not None:
                o_f32 = o_f32 * torch.nn.functional.silu(gate.to(f32))
            out = o_f32.to(orig_dtype)

    if cfg.check_faults:
        _check_torch_finite((out, next_state), "gated_deltanet_block_step")
    return out, next_conv, next_state


def torch_gated_deltanet_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    *,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch single-step L=1 Gated DeltaNet decode update on PyTorch MPS."""
    for name, t in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("g", g),
        ("beta", beta),
        ("state", state),
    ):
        _ensure_mps_tensor(t, name)

    cfg = get_config()
    orig_dtype = v.dtype
    device = v.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "gated_deltanet_step")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    squeeze_seq = int(q.ndim) == 4
    q_3d = q[:, 0] if squeeze_seq else q
    k_3d = k[:, 0] if int(k.ndim) == 4 else k
    v_3d = v[:, 0] if int(v.ndim) == 4 else v
    g_2d = g[:, 0] if int(g.ndim) == 3 else g
    beta_2d = beta[:, 0] if int(beta.ndim) == 3 else beta

    batch, h_k, k_dim = (int(d) for d in q_3d.shape)
    h_v, v_dim = int(v_3d.shape[1]), int(v_3d.shape[2])
    heads_per_group = h_v // h_k
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    with torch.autograd.profiler.record_function("metal_ssm::gated_deltanet_step"):
        lib, cache_hit = _get_torch_shader(
            "gated_deltanet",
            "step",
            "gated_deltanet.metal",
            "deltanet_decode_step",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            head_dim=v_dim,
            d_state=k_dim,
        )
        record_dispatch(
            op_name="gated_deltanet_step",
            pass_kind="step",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

        if batch == 0:
            empty_o = torch.empty((0, h_v, v_dim), dtype=orig_dtype, device=device)
            return (empty_o.unsqueeze(1) if squeeze_seq else empty_o), state.clone()

        g_io = g_2d.to(orig_dtype) if g_2d.dtype != orig_dtype else g_2d
        beta_io = beta_2d.to(orig_dtype) if beta_2d.dtype != orig_dtype else beta_2d

        q_k = _to_kernel_io(q_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        k_k = _to_kernel_io(k_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        v_k = _to_kernel_io(v_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        g_k = _to_kernel_io(g_io, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        b_k = _to_kernel_io(beta_io, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        st_k = _to_kernel_io(state, bitcast_bf16=bitcast_bf16, force_contiguous=True)

        out_k = _alloc_kernel_io(
            (batch, h_v, v_dim),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )
        next_k = _alloc_kernel_io(
            (batch, h_v, k_dim, v_dim),
            orig_dtype=state.dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )

        params = _make_params_tensor(
            [
                batch,
                1,
                1,
                1,
                h_v,
                heads_per_group,
                _f32_to_u32_bits(eff_scale),
                1 if use_qk_l2norm_in_kernel else 0,
                1,
                1,
                8,
                0,
            ],
            device=device,
        )

        lib.deltanet_decode_step(
            q_k,
            k_k,
            v_k,
            g_k,
            b_k,
            st_k,
            params,
            out_k,
            next_k,
            threads=(_ceil_div(v_dim, 8) * 32, h_v * 8, batch),
            group_size=(32, 8, 1),
        )

        out_3d = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        next_st = _from_kernel_io(next_k, orig_dtype=state.dtype, bitcast_bf16=bitcast_bf16)
        if cfg.check_faults:
            _check_torch_finite((out_3d, next_st), "gated_deltanet_step")
        return (out_3d.unsqueeze(1) if squeeze_seq else out_3d), next_st


def torch_mamba2_quant_step(
    u_in: torch.Tensor,
    qweight: torch.Tensor,
    w_scales: torch.Tensor,
    w_zeros: torch.Tensor,
    A: torch.Tensor,
    state: torch.Tensor,
    *,
    dt: torch.Tensor | None = None,
    B: torch.Tensor | None = None,
    C: torch.Tensor | None = None,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    ngroups: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch Stage 3 fused group-64 uint4_asym_g64 GEMV + Mamba-2 L=1 step on PyTorch MPS."""
    for name, t in (
        ("u_in", u_in),
        ("qweight", qweight),
        ("w_scales", w_scales),
        ("w_zeros", w_zeros),
        ("A", A),
        ("state", state),
        ("dt", dt),
        ("B", B),
        ("C", C),
        ("D", D),
        ("z", z),
        ("dt_bias", dt_bias),
    ):
        if t is not None:
            _ensure_mps_tensor(t, name)

    cfg = get_config()
    orig_dtype = u_in.dtype
    device = u_in.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "mamba2_quant_step")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, d_in = int(u_in.shape[0]), int(u_in.shape[1])
    _, nheads, head_dim, d_state = (int(d) for d in state.shape)
    fused_bc_dt = dt is None and B is None and C is None
    eff_ngroups = ngroups if fused_bc_dt else int(B.shape[1])  # type: ignore[union-attr]
    heads_per_group = nheads // eff_ngroups
    d_mode = 0 if D is None else (1 if int(D.ndim) == 1 else 2)

    with torch.autograd.profiler.record_function("metal_ssm::mamba2_quant_step"):
        lib, cache_hit = _get_torch_shader(
            "mamba2_quant_step",
            "quant_step",
            "mamba2_ssd.metal",
            "mamba2_quant_decode_step",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            head_dim=head_dim,
            d_state=d_state,
        )
        record_dispatch(
            op_name="mamba2_quant_step",
            pass_kind="quant_step",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

        if batch == 0:
            return (
                torch.empty((0, nheads, head_dim), dtype=orig_dtype, device=device),
                state.clone(),
            )

        dummy_io = _alloc_kernel_io(
            (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
        )
        u_k = _to_kernel_io(u_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        qw_u8 = qweight.contiguous().view(torch.uint8)
        sc_h = w_scales.to(torch.float16).contiguous()
        zp_h = w_zeros.to(torch.float16).contiguous()
        A_f32 = A.to(torch.float32).contiguous()
        st_k = _to_kernel_io(state, bitcast_bf16=bitcast_bf16, force_contiguous=True)

        dt_k = (
            _to_kernel_io(dt, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if dt is not None
            else dummy_io
        )
        B_k = (
            _to_kernel_io(B, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if B is not None
            else dummy_io
        )
        C_k = (
            _to_kernel_io(C, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if C is not None
            else dummy_io
        )
        D_f32 = (
            D.to(torch.float32).contiguous()
            if D is not None
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        z_k = (
            _to_kernel_io(z, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if z is not None
            else dummy_io
        )
        dtb_f32 = (
            dt_bias.to(torch.float32).contiguous()
            if dt_bias is not None
            else torch.empty((1,), dtype=torch.float32, device=device)
        )

        out_k = _alloc_kernel_io(
            (batch, nheads, head_dim),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )
        next_k = _alloc_kernel_io(
            (batch, nheads, head_dim, d_state),
            orig_dtype=state.dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )

        params = _make_params_tensor(
            [
                batch,
                1,
                1,
                1,
                nheads,
                heads_per_group,
                d_mode,
                1 if z is not None else 0,
                1 if dt_bias is not None else 0,
                1 if dt_softplus else 0,
                _f32_to_u32_bits(dt_limit[0]),
                _f32_to_u32_bits(dt_limit[1]),
                1 if fused_bc_dt else 0,
                1,
                8,
                d_in,
            ],
            device=device,
        )

        threads = (
            (32, nheads * 8, batch)
            if fused_bc_dt
            else (_ceil_div(head_dim, 8) * 32, nheads * 8, batch)
        )
        lib.mamba2_quant_decode_step(
            u_k,
            qw_u8,
            sc_h,
            zp_h,
            dt_k,
            A_f32,
            B_k,
            C_k,
            st_k,
            D_f32,
            z_k,
            dtb_f32,
            params,
            out_k,
            next_k,
            threads=threads,
            group_size=(32, 8, 1),
        )

        out_3d = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        next_st = _from_kernel_io(next_k, orig_dtype=state.dtype, bitcast_bf16=bitcast_bf16)
        if cfg.check_faults:
            _check_torch_finite((out_3d, next_st), "mamba2_quant_step")
        return out_3d, next_st


def torch_gated_deltanet_quant_step(
    u_in: torch.Tensor,
    qweight: torch.Tensor,
    w_scales: torch.Tensor,
    w_zeros: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    *,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch Stage 3 fused group-64 uint4_asym_g64 GEMV + Gated DeltaNet L=1 step on PyTorch MPS."""
    for name, t in (
        ("u_in", u_in),
        ("qweight", qweight),
        ("w_scales", w_scales),
        ("w_zeros", w_zeros),
        ("q", q),
        ("k", k),
        ("g", g),
        ("beta", beta),
        ("state", state),
    ):
        _ensure_mps_tensor(t, name)

    cfg = get_config()
    orig_dtype = u_in.dtype
    device = u_in.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "gated_deltanet_quant_step")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, d_in = int(u_in.shape[0]), int(u_in.shape[1])
    _, h_k, k_dim = (int(d) for d in q.shape)
    _, h_v, _, v_dim = (int(d) for d in state.shape)
    heads_per_group = h_v // h_k
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    with torch.autograd.profiler.record_function("metal_ssm::gated_deltanet_quant_step"):
        lib, cache_hit = _get_torch_shader(
            "gated_deltanet_quant_step",
            "quant_step",
            "gated_deltanet.metal",
            "deltanet_quant_decode_step",
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            head_dim=v_dim,
            d_state=k_dim,
        )
        record_dispatch(
            op_name="gated_deltanet_quant_step",
            pass_kind="quant_step",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

        if batch == 0:
            return (
                torch.empty((0, h_v, v_dim), dtype=orig_dtype, device=device),
                state.clone(),
            )

        g_io = g.to(orig_dtype) if g.dtype != orig_dtype else g
        beta_io = beta.to(orig_dtype) if beta.dtype != orig_dtype else beta

        u_k = _to_kernel_io(u_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        qw_u8 = qweight.contiguous().view(torch.uint8)
        sc_h = w_scales.to(torch.float16).contiguous()
        zp_h = w_zeros.to(torch.float16).contiguous()
        q_k = _to_kernel_io(q, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        k_k = _to_kernel_io(k, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        g_k = _to_kernel_io(g_io, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        b_k = _to_kernel_io(beta_io, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        st_k = _to_kernel_io(state, bitcast_bf16=bitcast_bf16, force_contiguous=True)

        out_k = _alloc_kernel_io(
            (batch, h_v, v_dim),
            orig_dtype=orig_dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )
        next_k = _alloc_kernel_io(
            (batch, h_v, k_dim, v_dim),
            orig_dtype=state.dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
        )

        params = _make_params_tensor(
            [
                batch,
                1,
                1,
                1,
                h_v,
                heads_per_group,
                _f32_to_u32_bits(eff_scale),
                1 if use_qk_l2norm_in_kernel else 0,
                1,
                1,
                8,
                d_in,
            ],
            device=device,
        )

        lib.deltanet_quant_decode_step(
            u_k,
            qw_u8,
            sc_h,
            zp_h,
            q_k,
            k_k,
            g_k,
            b_k,
            st_k,
            params,
            out_k,
            next_k,
            threads=(_ceil_div(v_dim, 8) * 32, h_v * 8, batch),
            group_size=(32, 8, 1),
        )

        out_3d = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        next_st = _from_kernel_io(next_k, orig_dtype=state.dtype, bitcast_bf16=bitcast_bf16)
        if cfg.check_faults:
            _check_torch_finite((out_3d, next_st), "gated_deltanet_quant_step")
        return out_3d, next_st


# =============================================================================
# 6. RWKV-7 generalized delta rule
# =============================================================================

_RWKV7_CKPT_LEN = 64
# Forward tiling per head size: (columns per threadgroup, lanes per column).
# Keep in sync with RWKV7_FWD_TILE_* in rwkv7.metal.
_RWKV7_FWD_TILING: dict[int, tuple[int, int]] = {32: (32, 8), 64: (32, 8), 128: (32, 8)}


def _rwkv7_fwd_launch(k_dim: int, v_dim: int) -> tuple[int, int]:
    """Return ``(threads along x, threadgroup size)`` for the forward kernel."""
    cols, lanes = _RWKV7_FWD_TILING[k_dim]
    return _ceil_div(v_dim, cols) * cols * lanes, cols * lanes


# Backward tiling: simdgroups per threadgroup x state columns per simdgroup.
# Keep in sync with RWKV7_BWD_SG_CFG / RWKV7_BWD_SG_COLS_CFG in rwkv7.metal.
# 4 x 4 won the M5 sweep for K = 64 and 128 (recurrent backward ~1.35x over 8 x 8);
# 8 x 8 stays ~5% faster on M1.  Keep in sync with the TIER_ID switch in rwkv7.metal.
_RWKV7_BWD_TILING_DEFAULT = (8, 8)
_RWKV7_BWD_TILING: dict[str, tuple[int, int]] = {"TIER_M5": (4, 4)}


def _rwkv7_bwd_tiling(tier: str) -> tuple[int, int]:
    """Return ``(simdgroups per threadgroup, columns per simdgroup)`` for ``tier``."""
    return _RWKV7_BWD_TILING.get(tier, _RWKV7_BWD_TILING_DEFAULT)


def _rwkv7_bwd_cols(tier: str) -> int:
    sgs, cols = _rwkv7_bwd_tiling(tier)
    return sgs * cols


# Backward threadgroups in the persistent grid (each owns one scratch replay buffer).
_RWKV7_BWD_MAX_TGS = 256


def _rwkv7_ckpt_slots(batch: int, seq_len: int, num_seqs: int) -> int:
    if num_seqs > 0:
        return seq_len // _RWKV7_CKPT_LEN + num_seqs + 1
    return batch * _ceil_div(seq_len, _RWKV7_CKPT_LEN)


def _rwkv7_scratch_per_group(k_dim: int, tier: str) -> int:
    # per step: simdgroups x (K/32 rows x columns + 1 sa) x 32 lanes
    sgs, cols = _rwkv7_bwd_tiling(tier)
    return _RWKV7_CKPT_LEN * sgs * ((k_dim // 32) * cols + 1) * 32


def _rwkv7_bwd_sgs(v_dim: int, tier: str) -> int:
    sgs, cols = _rwkv7_bwd_tiling(tier)
    return max(1, min(sgs, _ceil_div(min(v_dim, sgs * cols), cols)))


def _torch_rwkv7_setup(r: torch.Tensor, pass_kind: str) -> tuple[Any, bool, str]:
    cfg = get_config()
    io_dtype = _torch_dtype_to_io_name(r.dtype, "rwkv7")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    lib, cache_hit = _get_torch_shader(
        "rwkv7",
        pass_kind,
        "rwkv7.metal",
        f"rwkv7_{pass_kind}",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=int(r.shape[-1]),
    )
    record_dispatch(
        op_name="rwkv7",
        pass_kind=pass_kind,
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )
    return lib, bitcast_bf16, effective_tier


def _run_torch_rwkv7_fwd(
    inputs: tuple[torch.Tensor, ...],
    init_f32: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    *,
    num_states: int,
    scale: float,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the forward kernel; returns (y, final_state fp32, ckpt fp32 or dummy)."""
    r, v = inputs[0], inputs[3]
    device = r.device
    batch, seq_len, heads, k_dim = (int(d) for d in r.shape)
    v_dim = int(v.shape[-1])
    num_seqs = num_states if cu_seqlens is not None else 0
    with torch.autograd.profiler.record_function("metal_ssm::rwkv7_fwd"):
        lib, bitcast_bf16, _tier = _torch_rwkv7_setup(r, "fwd")
        ins = [_to_kernel_io(x, bitcast_bf16=bitcast_bf16, force_contiguous=True) for x in inputs]
        init_k = (
            init_f32.contiguous()
            if init_f32 is not None
            else torch.zeros((1,), dtype=torch.float32, device=device)
        )
        cu_k = (
            cu_seqlens.to(torch.int32).contiguous()
            if cu_seqlens is not None
            else torch.zeros((1,), dtype=torch.int32, device=device)
        )
        y_k = _alloc_kernel_io(
            (batch, seq_len, heads, v_dim),
            orig_dtype=r.dtype,
            bitcast_bf16=bitcast_bf16,
            device=device,
            zero_init=cu_seqlens is not None,
        )
        final_state = torch.empty(
            (num_states, heads, k_dim, v_dim), dtype=torch.float32, device=device
        )
        ckpt_shape = (
            (_rwkv7_ckpt_slots(batch, seq_len, num_seqs), heads, k_dim, v_dim)
            if save_ckpt
            else (1,)
        )
        ckpt = torch.empty(ckpt_shape, dtype=torch.float32, device=device)
        params = _make_params_tensor(
            [
                batch,
                seq_len,
                heads,
                v_dim,
                num_seqs,
                1 if init_f32 is not None else 0,
                1 if save_ckpt else 0,
                _f32_to_u32_bits(scale),
                0,
                0,
            ],
            device=device,
        )
        if num_states > 0:
            fwd_x, fwd_tg = _rwkv7_fwd_launch(k_dim, v_dim)
            lib.rwkv7_fwd(
                *ins,
                init_k,
                cu_k,
                params,
                y_k,
                torch.zeros((1,), dtype=torch.float32, device=device),
                final_state,
                ckpt,
                threads=(fwd_x, heads, num_states),
                group_size=(fwd_tg, 1, 1),
            )
        y = _from_kernel_io(y_k, orig_dtype=r.dtype, bitcast_bf16=bitcast_bf16)
    return y, final_state, ckpt


def _run_torch_rwkv7_bwd(
    inputs: tuple[torch.Tensor, ...],
    dy: torch.Tensor,
    dfinal: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    ckpt: torch.Tensor,
    *,
    num_states: int,
    scale: float,
) -> tuple[torch.Tensor, ...]:
    """Run the backward kernel; returns fp32 (dr, dw, dk, dv, da, db, dinit)."""
    r, v = inputs[0], inputs[3]
    device = r.device
    batch, seq_len, heads, k_dim = (int(d) for d in r.shape)
    v_dim = int(v.shape[-1])
    num_seqs = num_states if cu_seqlens is not None else 0
    with torch.autograd.profiler.record_function("metal_ssm::rwkv7_bwd"):
        lib, bitcast_bf16, tier = _torch_rwkv7_setup(r, "bwd")
        col_blocks = _ceil_div(v_dim, _rwkv7_bwd_cols(tier))
        ins = [
            _to_kernel_io(x, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            for x in (*inputs, dy.to(r.dtype))
        ]
        df_k = (
            dfinal.to(torch.float32).contiguous()
            if dfinal is not None
            else torch.zeros((1,), dtype=torch.float32, device=device)
        )
        cu_k = (
            cu_seqlens.to(torch.int32).contiguous()
            if cu_seqlens is not None
            else torch.zeros((1,), dtype=torch.int32, device=device)
        )
        alloc = torch.zeros if cu_seqlens is not None else torch.empty
        dparts = (torch.zeros if col_blocks > 1 else alloc)(
            (5, batch, seq_len, heads, k_dim), dtype=torch.float32, device=device
        )
        dv = alloc((batch, seq_len, heads, v_dim), dtype=torch.float32, device=device)
        dinit = torch.empty((num_states, heads, k_dim, v_dim), dtype=torch.float32, device=device)
        groups = num_states * heads * col_blocks
        ntg = max(1, min(groups, _RWKV7_BWD_MAX_TGS))
        scratch = torch.empty(
            (max(1, ntg * _rwkv7_scratch_per_group(k_dim, tier)),),
            dtype=torch.float32,
            device=device,
        )
        params = _make_params_tensor(
            [
                batch,
                seq_len,
                heads,
                v_dim,
                num_seqs,
                1 if dfinal is not None else 0,
                col_blocks,
                _f32_to_u32_bits(scale),
                ntg,
                0,
            ],
            device=device,
        )
        nsg = _rwkv7_bwd_sgs(v_dim, tier)
        if num_states > 0:
            lib.rwkv7_bwd(
                *ins,
                df_k,
                cu_k,
                ckpt,
                params,
                dparts,
                dv,
                dinit,
                scratch,
                threads=(ntg * nsg * 32, 1, 1),
                group_size=(nsg * 32, 1, 1),
            )
        grads = dparts
    return grads[0], grads[1], grads[2], dv, grads[3], grads[4], dinit


# Chunk-parallel backward on Metal 4 tensor ops (rwkv7_tc.metal), as on MLX: per 64-token
# chunk a fused kernel builds the chunk maps, the Gated DeltaNet tensor-op scans carry the
# state and co-state across chunks, and a fused kernel computes the gradients.  The kernels
# read the caller's token layout through a chunk table (no packing).  The forward then
# skips the recurrent backward's checkpoints.  If a chunk's summed log decay is below
# rwkv7_tc.MIN_LOG_DECAY (1 / gamma would overflow fp32) the recurrent backward runs,
# recomputing its checkpoints.  M1 Pro, 8K tokens, forward + backward, recurrent vs
# chunked: bf16 16 heads x 128: 430 vs 207 ms (0.91 vs 0.88 GB live peak); bf16 32 heads x
# 64: about equal at 155-170 ms (0.75 vs 0.65 GB); fp32 32 x 64: 159 vs 171 ms (0.97 vs
# 1.08 GB).  So the chunked backward only pays off in time for 128-wide heads here.
# M2-M4 are unmeasured and stay on the recurrent backward.
_TORCH_RWKV7_CHUNKED = True
# On M1 its kernels also take about 50 s to compile the first time (1 s for the recurrent
# one), so 64-wide heads stay on the recurrent backward there.
_TORCH_RWKV7_CHUNK_BWD_DIMS: dict[str, tuple[int, ...]] = {
    "TIER_M1": (128,),
    "TIER_M5": rwkv7_tc.DIMS,
}


def _torch_rwkv7_use_chunk_bwd(
    tier: str, dtype: torch.dtype, k_dim: int, v_dim: int, num_states: int
) -> bool:
    del dtype  # every IO dtype works: bfloat16 is read as its bits where it is not native
    dims = _TORCH_RWKV7_CHUNK_BWD_DIMS.get(tier, ())
    return _TORCH_RWKV7_CHUNKED and k_dim in dims and v_dim in dims and num_states > 0


def _torch_rwkv7_chunk_layout(
    batch: int, seq_len: int, cu_seqlens: torch.Tensor | None, device: torch.device
) -> dict[str, Any]:
    """Chunks of 64 tokens per sequence: chunk table and scan layout (no host sync).

    ``ctab`` (int32, ``2 * n_chunks + 2``): first token and length of every chunk in the
    flattened ``(batch * seq_len)`` tokens, then the first token past the last sequence and
    the token count.  Packed sequences (``cu_seqlens``) get ``ceil(seq_len / 64) + num_seqs``
    chunks, sequence ``s`` owning ``[seq_chunks[s], seq_chunks[s + 1])`` and the last one
    also the spare chunks at the end (length 0).
    """
    i32 = torch.int32
    if cu_seqlens is None:
        nc = _ceil_div(seq_len, 64)
        c = torch.arange(nc, dtype=i32, device=device) * 64
        start = (torch.arange(batch, dtype=i32, device=device)[:, None] * seq_len + c).reshape(-1)
        length = torch.clamp(seq_len - c, max=64).repeat(batch)
        n_tok = batch * seq_len
        tail = torch.tensor([n_tok, n_tok], dtype=i32, device=device)
        seq_chunks = torch.zeros((1,), dtype=i32, device=device)
        sb, lanes, nseq = batch, batch, 0
    else:
        cu = cu_seqlens.to(i32)
        nseq = int(cu.shape[0]) - 1
        nc = _ceil_div(seq_len, 64) + nseq
        lens = cu[1:] - cu[:-1]
        cpc = (lens + 63) // 64
        starts = torch.cumsum(cpc, 0).to(i32) - cpc
        real_end = cpc.sum().to(i32).reshape(1)
        seq_chunks = torch.cat(
            [starts, torch.tensor([nc], dtype=i32, device=device), real_end]
        ).contiguous()
        chunk = torch.arange(nc, dtype=i32, device=device)
        owner = torch.searchsorted(starts[1:].contiguous(), chunk, right=True)
        off = (chunk - starts[owner]) * 64
        start = torch.clamp(cu[owner] + off, max=seq_len)
        length = torch.clamp(lens[owner] - off, min=0, max=64)
        tail = torch.cat([cu[nseq:], torch.tensor([seq_len], dtype=i32, device=device)])
        sb, lanes = 1, nseq
    ctab = torch.cat([torch.stack([start, length], dim=1).reshape(-1), tail]).to(i32)
    return {
        "ctab": ctab.contiguous(),
        "nc": nc,
        "sb": sb,
        "lanes": lanes,
        "nseq": nseq,
        "seq_chunks": seq_chunks,
        "start": start,
        "length": length,
    }


def _torch_rwkv7_decay_safe(w: torch.Tensor, layout: dict[str, Any]) -> bool:
    """True when every chunk's summed (clamped) log decay is at least the fp32 limit."""
    if bool(w.min() >= rwkv7_tc.MIN_LOG_DECAY / rwkv7_tc.CHUNK):
        return True
    heads, k_dim = int(w.shape[2]), int(w.shape[3])
    flat = torch.clamp(w.reshape(-1, heads, k_dim).to(torch.float32), -88.0, 0.0)
    csum = torch.cat([flat.new_zeros((1, heads, k_dim)), torch.cumsum(flat, 0)])
    start, length = layout["start"].long(), layout["length"].long()
    total = csum[start + length] - csum[start]
    return bool(total.min() >= rwkv7_tc.MIN_LOG_DECAY)


def _run_torch_rwkv7_chunk_bwd(
    inputs: tuple[torch.Tensor, ...],
    dy: torch.Tensor,
    dfinal: torch.Tensor | None,
    init_f32: torch.Tensor | None,
    layout: dict[str, Any],
    *,
    scale: float,
) -> tuple[torch.Tensor, ...]:
    """Chunk-parallel backward; returns (dr, dw, dk, dv, da, db) in the input dtype, dinit fp32."""
    r, v = inputs[0], inputs[3]
    device = r.device
    batch, seq_len, heads, k_dim = (int(d) for d in r.shape)
    v_dim = int(v.shape[-1])
    f32 = torch.float32
    cfg = get_config()
    requested_tier, tier = resolve_tier("torch", cfg)
    io_dtype = _torch_dtype_to_io_name(r.dtype, "rwkv7")
    lib, cache_hit = _get_torch_shader(
        "rwkv7",
        "bwd_tc",
        "rwkv7_tc.metal",
        "rwkv7_tc_prep_r1",
        effective_tier=tier,
        io_dtype=io_dtype,
        head_dim=v_dim,
        d_state=k_dim,
    )
    # The scans keep their checkpoints in the IO dtype: build them for fp32 so the
    # chunk start states stay exact.
    scan_lib, _ = _get_torch_shader(
        "rwkv7",
        "bwd_tc_scan",
        "rwkv7_tc.metal",
        "rwkv7_tc_fwd_scan_r1",
        effective_tier=tier,
        io_dtype="fp32",
        head_dim=v_dim,
        d_state=k_dim,
    )
    record_dispatch(
        op_name="rwkv7",
        pass_kind="bwd",
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=tier,
        execution_path="tensor_ops",
        cache_hit=cache_hit,
    )
    relaxed = not (r.dtype == torch.float32 and cfg.fp32_matmul_precision == "highest")
    suf = "r1" if relaxed else "r0"
    nc, sb, lanes, nseq = layout["nc"], layout["sb"], layout["lanes"], layout["nseq"]
    n_chunks = sb * nc
    n_tok = batch * seq_len
    ctab, seq_chunks = layout["ctab"], layout["seq_chunks"]
    bitcast = _needs_bf16_bitcast(io_dtype, tier)
    with torch.autograd.profiler.record_function("metal_ssm::rwkv7_bwd_tc"):
        # Tokens in the IO dtype (bfloat16 as its bits where it is not native).
        flat = [
            _to_kernel_io(x, bitcast_bf16=bitcast, force_contiguous=True).view(
                1, n_tok, heads, int(x.shape[-1])
            )
            for x in (*inputs, dy.to(r.dtype))
        ]
        ntg = max(1, min(n_chunks * heads, rwkv7_tc.THREADGROUPS))
        tc_params = _make_params_tensor(
            [n_chunks, heads, _f32_to_u32_bits(scale), ntg], device=device
        )
        scratch = torch.empty((ntg * rwkv7_tc.slot_floats(k_dim, v_dim),), dtype=f32, device=device)
        launch = {"threads": (ntg * 128, 1, 1), "group_size": (128, 1, 1)}

        def empty(*shape: int, dtype: torch.dtype = f32) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=device)

        zero = torch.zeros((1,), dtype=f32, device=device)
        mf, rf = empty(n_chunks, heads, k_dim, k_dim), empty(n_chunks, heads, k_dim, v_dim)
        rc = empty(n_chunks, heads, k_dim, v_dim)
        getattr(lib, f"rwkv7_tc_prep_{suf}")(*flat, ctab, tc_params, mf, rf, rc, scratch, **launch)
        scan_grid = ((v_dim // 32) * 128, heads, lanes)
        ck = empty(sb, nc, heads, v_dim, k_dim)
        # State-only scan: the chunk start states (its checkpoints) are all the backward needs.
        getattr(scan_lib, f"rwkv7_tc_fwd_scan_{suf}")(
            mf,
            rf,
            init_f32.contiguous() if init_f32 is not None else zero,
            zero,
            seq_chunks,
            _make_params_tensor(
                [sb, nc * 64, nc, heads, 1 if init_f32 is not None else 0, 0, 8, 0, nseq],
                device=device,
            ),
            empty(lanes, heads, k_dim, v_dim),
            ck,
            threads=scan_grid,
            group_size=(128, 1, 1),
        )
        # Drop each chunk map after its last kernel is queued, so the gradients below
        # reuse that memory instead of adding to the peak.
        del rf
        mf_t = mf.transpose(-1, -2).contiguous()
        del mf
        g_end, dinit = empty(sb, nc, heads, k_dim, v_dim), empty(lanes, heads, k_dim, v_dim)
        getattr(scan_lib, f"rwkv7_tc_costate_{suf}")(
            mf_t,
            rc,
            dfinal.to(f32).contiguous() if dfinal is not None else zero,
            zero,
            seq_chunks,
            _make_params_tensor(
                [sb, nc, heads, 1 if dfinal is not None else 0, nseq, 0], device=device
            ),
            g_end,
            dinit,
            threads=scan_grid,
            group_size=(128, 1, 1),
        )
        del mf_t, rc
        grads = [empty(1, n_tok, heads, k_dim, dtype=flat[0].dtype) for _ in range(6)]
        grads[3] = empty(1, n_tok, heads, v_dim, dtype=flat[0].dtype)
        getattr(lib, f"rwkv7_tc_grad_{suf}")(
            *flat, ck, g_end, ctab, tc_params, *grads, scratch, **launch
        )
    out = [
        _from_kernel_io(g, orig_dtype=r.dtype, bitcast_bf16=bitcast).view(p.shape)
        for g, p in zip(grads, inputs, strict=True)
    ]
    return (*out, dinit)


def _rwkv7_fwd_impl(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    num_states: int,
    scale: float,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    init_f32 = initial_state.to(torch.float32) if initial_state is not None else None
    y, final_state, ckpt = _run_torch_rwkv7_fwd(
        (r, w, k, v, a, b),
        init_f32,
        cu_seqlens,
        num_states=num_states,
        scale=scale,
        save_ckpt=save_ckpt,
    )
    return y, final_state, ckpt


def _rwkv7_fwd_fake(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    num_states: int,
    scale: float,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del w, k, a, b, initial_state, scale
    batch, seq_len, heads, k_dim = (int(d) for d in r.shape)
    v_dim = int(v.shape[-1])
    num_seqs = num_states if cu_seqlens is not None else 0
    ckpt_shape = (
        (_rwkv7_ckpt_slots(batch, seq_len, num_seqs), heads, k_dim, v_dim) if save_ckpt else (1,)
    )
    return (
        torch.empty(tuple(r.shape[:3]) + (v_dim,), dtype=r.dtype, device=r.device),
        torch.empty((num_states, heads, k_dim, v_dim), dtype=torch.float32, device=r.device),
        torch.empty(ckpt_shape, dtype=torch.float32, device=r.device),
    )


_rwkv7_fwd_op: Any = torch.library.custom_op("metal_ssm::_rwkv7_fwd", mutates_args=())(
    _rwkv7_fwd_impl
)
_rwkv7_fwd_op.register_fake(_rwkv7_fwd_fake)


def _rwkv7_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    r, w, k, v, a, b, initial_state, cu_seqlens, num_states, scale, save_ckpt = inputs
    ctx.save_for_backward(r, w, k, v, a, b, initial_state, cu_seqlens, output[2])
    ctx.num_states = int(num_states)
    ctx.scale = float(scale)
    ctx.has_ckpt = bool(save_ckpt)


def _rwkv7_autograd_bwd_impl(
    ctx: Any,
    grad_y: torch.Tensor | None,
    grad_final: torch.Tensor | None,
    grad_ckpt: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    del grad_ckpt
    r, w, k, v, a, b, initial_state, cu_seqlens, ckpt = ctx.saved_tensors
    ins = (r, w, k, v, a, b)
    dy = (
        grad_y
        if grad_y is not None
        else torch.zeros(tuple(r.shape[:3]) + (int(v.shape[-1]),), dtype=r.dtype, device=r.device)
    )
    dinit_out: torch.Tensor | None
    tier = resolve_tier("torch", get_config())[1]
    if not ctx.has_ckpt and _torch_rwkv7_use_chunk_bwd(
        tier, r.dtype, int(r.shape[-1]), int(v.shape[-1]), ctx.num_states
    ):
        layout = _torch_rwkv7_chunk_layout(int(r.shape[0]), int(r.shape[1]), cu_seqlens, r.device)
        if _torch_rwkv7_decay_safe(w, layout):
            init_f32 = initial_state.to(torch.float32) if initial_state is not None else None
            *tc_grads, dinit = _run_torch_rwkv7_chunk_bwd(
                ins, dy, grad_final, init_f32, layout, scale=ctx.scale
            )
            dinit_out = dinit.to(initial_state.dtype) if initial_state is not None else None
            return (*tc_grads, dinit_out, None, None, None, None)
    if not ctx.has_ckpt:
        # The forward ran without grad tracking (e.g. under autograd.functional or
        # a later requires_grad_); recompute the checkpoints.
        init_f32 = initial_state.to(torch.float32) if initial_state is not None else None
        _y, _fin, ckpt = _run_torch_rwkv7_fwd(
            ins,
            init_f32,
            cu_seqlens,
            num_states=ctx.num_states,
            scale=ctx.scale,
            save_ckpt=True,
        )
    dr, dw, dk, dv, da, db, dinit = _run_torch_rwkv7_bwd(
        ins,
        dy,
        grad_final,
        cu_seqlens,
        ckpt,
        num_states=ctx.num_states,
        scale=ctx.scale,
    )
    grads = [g.to(p.dtype) for g, p in zip((dr, dw, dk, dv, da, db), ins, strict=True)]
    dinit_out = dinit.to(initial_state.dtype) if initial_state is not None else None
    return (*grads, dinit_out, None, None, None, None)


def _rwkv7_autograd_bwd(
    ctx: Any,
    grad_y: torch.Tensor | None,
    grad_final: torch.Tensor | None,
    grad_ckpt: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    with _trace_cpp_autograd_thread():
        return _rwkv7_autograd_bwd_impl(ctx, grad_y, grad_final, grad_ckpt)


_rwkv7_fwd_op.register_autograd(_rwkv7_autograd_bwd, setup_context=_rwkv7_setup_ctx)


def torch_rwkv7(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    scale: float = 1.0,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
) -> Any:
    """Dispatch the RWKV-7 recurrence on PyTorch MPS."""
    for name, t in (("r", r), ("w", w), ("k", k), ("v", v), ("a", a), ("b", b)):
        _ensure_mps_tensor(t, name)
    if initial_state is not None:
        _ensure_mps_tensor(initial_state, "initial_state")
    if cu_seqlens is not None:
        _ensure_mps_tensor(cu_seqlens, "cu_seqlens")
    num_states = int(cu_seqlens.shape[0]) - 1 if cu_seqlens is not None else int(r.shape[0])
    # Write the backward's checkpoints in the forward only when autograd will need them.
    save_ckpt = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (r, w, k, v, a, b, initial_state)
    )
    if save_ckpt and _torch_rwkv7_use_chunk_bwd(
        resolve_tier("torch", get_config())[1],
        r.dtype,
        int(r.shape[-1]),
        int(v.shape[-1]),
        num_states,
    ):
        save_ckpt = False  # the chunk-parallel backward does not read them
    y, final_state, _ckpt = cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        _rwkv7_fwd_op(
            r, w, k, v, a, b, initial_state, cu_seqlens, num_states, float(scale), save_ckpt
        ),
    )
    if get_config().check_faults:
        _check_torch_finite((y, final_state), "rwkv7")
    return (y, final_state) if return_final_state else y


# Simdgroups per (batch, head) threadgroup of the fused block step: simdgroup s owns the
# state columns s, s + nsg, ...
_RWKV7_BLOCK_STEP_MAX_SG = 16


def torch_rwkv7_block_step(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    state: torch.Tensor,
    k_k: torch.Tensor,
    k_a: torch.Tensor,
    r_k: torch.Tensor,
    gate: torch.Tensor | None = None,
    *,
    v_first: torch.Tensor | None = None,
    v_gate: torch.Tensor | None = None,
    w_scale: float = -0.6065306597126334,
    groupnorm: bool = True,
    norm_weight: torch.Tensor | None = None,
    norm_bias: torch.Tensor | None = None,
    norm_eps: float = 1e-5,
    cfg: RuntimeConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch the fused RWKV-7 time-mixing decode step on PyTorch MPS.

    One kernel replaces the decay / learning-rate / value-mix activations, the key
    normalization, ``rwkv7`` with ``T = 1``, the per-head GroupNorm, the output correction
    and the gate.
    """
    for name, t in (
        ("r", r),
        ("w", w),
        ("k", k),
        ("v", v),
        ("a", a),
        ("state", state),
        ("k_k", k_k),
        ("k_a", k_a),
        ("r_k", r_k),
        ("gate", gate),
        ("v_first", v_first),
        ("v_gate", v_gate),
        ("norm_weight", norm_weight),
        ("norm_bias", norm_bias),
    ):
        if t is not None and t.device.type != "mps":
            _ensure_mps_tensor(t, name)

    if cfg is None:
        cfg = get_config()
    orig_dtype = r.dtype
    device = r.device
    io_dtype = _torch_dtype_to_io_name(orig_dtype, "rwkv7_block_step")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)

    batch, heads, k_dim, v_dim = (int(d) for d in state.shape)
    val_dim = heads * v_dim

    lib, cache_hit = _get_torch_shader(
        "rwkv7",
        "block_step",
        "rwkv7.metal",
        "rwkv7_block_decode_step",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=k_dim,
    )
    if cfg.profile_dispatch:
        record_dispatch(
            op_name="rwkv7_block_step",
            pass_kind="block_step",
            framework="torch",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

    f32 = torch.float32
    if batch == 0:
        return (
            torch.empty((0, val_dim), dtype=orig_dtype, device=device),
            torch.empty(state.shape, dtype=f32, device=device),
        )

    has_vmix = v_first is not None and v_gate is not None
    use_norm_w = groupnorm and norm_weight is not None
    use_norm_b = groupnorm and norm_bias is not None
    # Parameters kept in fp32 under half-precision IO are read as fp32 by the kernel.
    f32_mask = 0
    if orig_dtype != f32:
        for bit, t in enumerate((k_k, k_a, r_k, norm_weight, norm_bias)):
            if t is not None and t.dtype == f32:
                f32_mask |= 1 << bit
    params_key = (
        "rwkv7",
        device,
        batch,
        heads,
        v_dim,
        w_scale,
        has_vmix,
        groupnorm,
        use_norm_w,
        use_norm_b,
        norm_eps,
        gate is not None,
        f32_mask,
    )
    params = _TORCH_BLOCK_STEP_PARAMS.get(params_key)
    if params is None:
        params = _make_params_tensor(
            [
                batch,
                heads,
                v_dim,
                _f32_to_u32_bits(w_scale),
                1 if has_vmix else 0,
                1 if groupnorm else 0,
                1 if use_norm_w else 0,
                1 if use_norm_b else 0,
                _f32_to_u32_bits(norm_eps),
                1 if gate is not None else 0,
                f32_mask,
            ],
            device=device,
        )
        if len(_TORCH_BLOCK_STEP_PARAMS) >= 64:
            _TORCH_BLOCK_STEP_PARAMS.clear()
        _TORCH_BLOCK_STEP_PARAMS[params_key] = params

    with torch.no_grad():
        dummy: torch.Tensor | None = None

        def _io(t: torch.Tensor | None) -> torch.Tensor:
            nonlocal dummy
            if t is None:
                if dummy is None:
                    dummy = _alloc_kernel_io(
                        (1,), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
                    )
                return dummy
            if t.dtype != orig_dtype:
                return t.contiguous()
            return _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True)

        out_k = _alloc_kernel_io(
            (batch, val_dim), orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16, device=device
        )
        next_state = torch.empty((batch, heads, k_dim, v_dim), dtype=f32, device=device)
        nsg = max(1, min(_RWKV7_BLOCK_STEP_MAX_SG, v_dim))
        lib.rwkv7_block_decode_step(
            _io(r),
            _io(w),
            _io(k),
            _io(v),
            _io(a),
            _io(gate),
            _io(v_first if has_vmix else None),
            _io(v_gate if has_vmix else None),
            (state if state.dtype == f32 else state.to(f32)).contiguous(),
            _io(k_k),
            _io(k_a),
            _io(r_k),
            _io(norm_weight if use_norm_w else None),
            _io(norm_bias if use_norm_b else None),
            params,
            out_k,
            next_state,
            threads=(32 * nsg, heads, batch),
            group_size=(32 * nsg, 1, 1),
        )
        out = _from_kernel_io(out_k, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
    if cfg.check_faults:
        _check_torch_finite((out, next_state), "rwkv7_block_step")
    return out, next_state


# -----------------------------------------------------------------------------
# Mamba-1 selective scan (selective_scan.metal)
# -----------------------------------------------------------------------------

# Keep in sync with SS_CHUNK / SS_MAX_SGS in selective_scan.metal.
_SS_CHUNK = 128
_SS_MAX_SGS = 8
# dB / dC partial buffers: up to this many bytes, so few channels share an atomic target.
_SS_SLOT_BUDGET_BYTES = 32 << 20
_SS_STEP_THREADS = 128
# d_state is a compile-time register array and sizes the threadgroup staging.
_SS_MAX_D_STATE = 16

_SS_HAS_D = 1
_SS_HAS_Z = 2
_SS_HAS_BIAS = 4
_SS_SOFTPLUS = 8
_SS_HAS_STATE = 16
_SS_SAVE_CKPT = 32


def _ss_sgs(d_inner: int, groups: int) -> int:
    """Channels (simdgroups) per threadgroup: all of one group, dividing Dm / G."""
    per_group = d_inner // groups
    for nsg in (_SS_MAX_SGS, 4, 2, 1):
        if per_group % nsg == 0:
            return nsg
    return 1


def _ss_slots(batch: int, seq_len: int, groups: int, d_state: int, n_tgs: int) -> int:
    per_slot = max(1, batch * seq_len * groups * d_state * 4)
    return max(1, min(n_tgs, _SS_SLOT_BUDGET_BYTES // per_slot))


def _ss_flags(
    *, has_d: bool, has_z: bool, has_bias: bool, softplus: bool, has_state: bool, save_ckpt: bool
) -> int:
    return (
        (_SS_HAS_D if has_d else 0)
        | (_SS_HAS_Z if has_z else 0)
        | (_SS_HAS_BIAS if has_bias else 0)
        | (_SS_SOFTPLUS if softplus else 0)
        | (_SS_HAS_STATE if has_state else 0)
        | (_SS_SAVE_CKPT if save_ckpt else 0)
    )


def _torch_ss_setup(x: torch.Tensor, pass_kind: str, d_state: int) -> tuple[Any, bool]:
    cfg = get_config()
    io_dtype = _torch_dtype_to_io_name(x.dtype, "selective_scan")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    lib, cache_hit = _get_torch_shader(
        "selective_scan",
        pass_kind,
        "selective_scan.metal",
        f"selective_scan_{pass_kind}",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        d_state=d_state,
    )
    record_dispatch(
        op_name="selective_scan",
        pass_kind=pass_kind,
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )
    return lib, bitcast_bf16


def _f32_or_dummy(t: torch.Tensor | None, device: torch.device) -> torch.Tensor:
    if t is None:
        return torch.zeros((1,), dtype=torch.float32, device=device)
    return t.to(torch.float32).contiguous()


def _run_torch_ss_fwd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    *,
    dt_softplus: bool,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward kernel; returns (y, final_state fp32, ckpt fp32 or dummy)."""
    batch, seq_len, d_inner = (int(v) for v in x.shape)
    groups, d_state = int(B.shape[2]), int(B.shape[3])
    device = x.device
    n_chunks = _ceil_div(seq_len, _SS_CHUNK)
    with torch.autograd.profiler.record_function("metal_ssm::selective_scan_fwd"):
        lib, bitcast_bf16 = _torch_ss_setup(x, "fwd", d_state)
        io = [
            _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            for t in (x, dt, B, C, z if z is not None else x)
        ]
        y_k = _alloc_kernel_io(
            (batch, seq_len, d_inner), orig_dtype=x.dtype, bitcast_bf16=bitcast_bf16, device=device
        )
        final_state = torch.empty((batch, d_inner, d_state), dtype=torch.float32, device=device)
        ckpt = torch.empty(
            (batch, n_chunks, d_inner, d_state) if save_ckpt else (1,),
            dtype=torch.float32,
            device=device,
        )
        flags = _ss_flags(
            has_d=D is not None,
            has_z=z is not None,
            has_bias=dt_bias is not None,
            softplus=dt_softplus,
            has_state=initial_state is not None,
            save_ckpt=save_ckpt,
        )
        params = _make_params_tensor(
            [batch, seq_len, d_inner, groups, flags, n_chunks, 1], device=device
        )
        if batch > 0 and d_inner > 0:
            lib.selective_scan_fwd(
                *io,
                A.to(torch.float32).contiguous(),
                _f32_or_dummy(D, device),
                _f32_or_dummy(dt_bias, device),
                _f32_or_dummy(initial_state, device),
                params,
                y_k,
                final_state,
                ckpt,
                threads=(d_inner * 32, batch, 1),
                group_size=(_ss_sgs(d_inner, groups) * 32, 1, 1),
            )
        y = _from_kernel_io(y_k, orig_dtype=x.dtype, bitcast_bf16=bitcast_bf16)
    return y, final_state, ckpt


def _run_torch_ss_bwd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    dy: torch.Tensor,
    dfinal: torch.Tensor | None,
    ckpt: torch.Tensor,
    *,
    dt_softplus: bool,
) -> tuple[torch.Tensor, ...]:
    """Backward kernel; returns fp32 (dx, ddt, dA, dB, dC, dD, dz, dbias, dinit)."""
    batch, seq_len, d_inner = (int(v) for v in x.shape)
    groups, d_state = int(B.shape[2]), int(B.shape[3])
    device = x.device
    f32 = torch.float32
    n_chunks = _ceil_div(seq_len, _SS_CHUNK)
    with torch.autograd.profiler.record_function("metal_ssm::selective_scan_bwd"):
        lib, bitcast_bf16 = _torch_ss_setup(x, "bwd", d_state)
        io = [
            _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            for t in (x, dt, B, C, z if z is not None else x, dy.to(x.dtype))
        ]
        dx = torch.empty((batch, seq_len, d_inner), dtype=f32, device=device)
        ddt = torch.empty_like(dx)
        dz = torch.empty_like(dx)
        nsg = _ss_sgs(d_inner, groups)
        slots = _ss_slots(batch, seq_len, groups, d_state, d_inner // nsg)
        dB = torch.zeros((slots, batch, seq_len, groups, d_state), dtype=f32, device=device)
        dC = torch.zeros_like(dB)
        dA_part = torch.empty((batch, d_inner, d_state), dtype=f32, device=device)
        dD_part = torch.empty((batch, d_inner), dtype=f32, device=device)
        dbias_part = torch.empty_like(dD_part)
        dinit = torch.empty_like(dA_part)
        flags = _ss_flags(
            has_d=D is not None,
            has_z=z is not None,
            has_bias=dt_bias is not None,
            softplus=dt_softplus,
            has_state=dfinal is not None,
            save_ckpt=False,
        )
        params = _make_params_tensor(
            [batch, seq_len, d_inner, groups, flags, n_chunks, slots], device=device
        )
        if batch > 0 and d_inner > 0 and seq_len > 0:
            lib.selective_scan_bwd(
                *io,
                A.to(f32).contiguous(),
                _f32_or_dummy(D, device),
                _f32_or_dummy(dt_bias, device),
                _f32_or_dummy(dfinal, device),
                ckpt,
                params,
                dx,
                ddt,
                dz,
                dB,
                dC,
                dA_part,
                dD_part,
                dbias_part,
                dinit,
                threads=(d_inner * 32, batch, 1),
                group_size=(nsg * 32, 1, 1),
            )
        else:
            for t in (dx, ddt, dz, dA_part, dD_part, dbias_part):
                t.zero_()
            if dfinal is not None:
                dinit.copy_(dfinal.to(f32))
            else:
                dinit.zero_()
    return (
        dx,
        ddt,
        dA_part.sum(0),
        dB.sum(0),
        dC.sum(0),
        dD_part.sum(0),
        dz,
        dbias_part.sum(0),
        dinit,
    )


def _ss_fwd_impl(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    dt_softplus: bool,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_torch_ss_fwd(
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        dt_bias,
        initial_state,
        dt_softplus=dt_softplus,
        save_ckpt=save_ckpt,
    )


def _ss_fwd_fake(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    dt_softplus: bool,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del dt, A, C, D, z, dt_bias, initial_state, dt_softplus
    batch, seq_len, d_inner = (int(v) for v in x.shape)
    d_state = int(B.shape[3])
    ckpt_shape = (batch, _ceil_div(seq_len, _SS_CHUNK), d_inner, d_state) if save_ckpt else (1,)
    return (
        torch.empty_like(x),
        torch.empty((batch, d_inner, d_state), dtype=torch.float32, device=x.device),
        torch.empty(ckpt_shape, dtype=torch.float32, device=x.device),
    )


_ss_fwd_op: Any = torch.library.custom_op("metal_ssm::_selective_scan_fwd", mutates_args=())(
    _ss_fwd_impl
)
_ss_fwd_op.register_fake(_ss_fwd_fake)


def _ss_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, dt, A, B, C, D, z, dt_bias, initial_state, dt_softplus, save_ckpt = inputs
    ctx.save_for_backward(x, dt, A, B, C, D, z, dt_bias, initial_state, output[2])
    ctx.dt_softplus = bool(dt_softplus)
    ctx.has_ckpt = bool(save_ckpt)


def _ss_autograd_bwd_impl(
    ctx: Any,
    grad_y: torch.Tensor | None,
    grad_final: torch.Tensor | None,
    grad_ckpt: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    del grad_ckpt
    x, dt, A, B, C, D, z, dt_bias, initial_state, ckpt = ctx.saved_tensors
    dy = grad_y if grad_y is not None else torch.zeros_like(x)
    if not ctx.has_ckpt:
        _y, _fin, ckpt = _run_torch_ss_fwd(
            x,
            dt,
            A,
            B,
            C,
            D,
            z,
            dt_bias,
            initial_state,
            dt_softplus=ctx.dt_softplus,
            save_ckpt=True,
        )
    dx, ddt, dA, dB, dC, dD, dz, dbias, dinit = _run_torch_ss_bwd(
        x, dt, A, B, C, D, z, dt_bias, dy, grad_final, ckpt, dt_softplus=ctx.dt_softplus
    )

    def _cast(g: torch.Tensor, p: torch.Tensor | None) -> torch.Tensor | None:
        return g.to(p.dtype) if p is not None else None

    return (
        _cast(dx, x),
        _cast(ddt, dt),
        _cast(dA, A),
        _cast(dB, B),
        _cast(dC, C),
        _cast(dD, D),
        _cast(dz, z),
        _cast(dbias, dt_bias),
        _cast(dinit, initial_state),
        None,
        None,
    )


def _ss_autograd_bwd(
    ctx: Any,
    grad_y: torch.Tensor | None,
    grad_final: torch.Tensor | None,
    grad_ckpt: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    with _trace_cpp_autograd_thread():
        return _ss_autograd_bwd_impl(ctx, grad_y, grad_final, grad_ckpt)


_ss_fwd_op.register_autograd(_ss_autograd_bwd, setup_context=_ss_setup_ctx)


def torch_selective_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    *,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
) -> Any:
    """Dispatch the Mamba-1 selective scan on PyTorch MPS (B, C already 4D)."""
    for name, t in (("x", x), ("dt", dt), ("A", A), ("B", B), ("C", C)):
        _ensure_mps_tensor(t, name)
    optional = (("D", D), ("z", z), ("dt_bias", dt_bias), ("initial_state", initial_state))
    for name, opt in optional:
        if opt is not None:
            _ensure_mps_tensor(opt, name)
    save_ckpt = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, dt, A, B, C, D, z, dt_bias, initial_state)
    )
    y, final_state, _ckpt = cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        _ss_fwd_op(x, dt, A, B, C, D, z, dt_bias, initial_state, bool(dt_softplus), save_ckpt),
    )
    if get_config().check_faults:
        _check_torch_finite((y, final_state), "selective_scan")
    return (y, final_state) if return_final_state else y


def torch_selective_scan_step(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    state: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    *,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One decode step: x, dt, z (Bt, Dm); B, C (Bt, G, N); state (Bt, Dm, N).

    Returns ``(y, new_state)`` with ``new_state`` fp32; ``state`` is not modified.
    """
    for name, t in (("x", x), ("dt", dt), ("A", A), ("B", B), ("C", C), ("state", state)):
        _ensure_mps_tensor(t, name)
    batch, d_inner = (int(v) for v in x.shape)
    groups, d_state = int(B.shape[1]), int(B.shape[2])
    device = x.device
    lib, bitcast_bf16 = _torch_ss_setup(x, "step", d_state)
    io = [
        _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        for t in (x, dt, B, C, z if z is not None else x)
    ]
    y_k = _alloc_kernel_io(
        (batch, d_inner), orig_dtype=x.dtype, bitcast_bf16=bitcast_bf16, device=device
    )
    new_state = torch.empty((batch, d_inner, d_state), dtype=torch.float32, device=device)
    flags = _ss_flags(
        has_d=D is not None,
        has_z=z is not None,
        has_bias=dt_bias is not None,
        softplus=dt_softplus,
        has_state=True,
        save_ckpt=False,
    )
    params = _make_params_tensor([batch, 1, d_inner, groups, flags, 1, 1], device=device)
    total = batch * d_inner
    if total > 0:
        lib.selective_scan_step(
            *io,
            A.to(torch.float32).contiguous(),
            _f32_or_dummy(D, device),
            _f32_or_dummy(dt_bias, device),
            state.to(torch.float32).contiguous(),
            params,
            y_k,
            new_state,
            threads=(total, 1, 1),
            group_size=(min(_SS_STEP_THREADS, total), 1, 1),
        )
    y = _from_kernel_io(y_k, orig_dtype=x.dtype, bitcast_bf16=bitcast_bf16)
    if get_config().check_faults:
        _check_torch_finite((y, new_state), "selective_scan_step")
    return y, new_state


# =============================================================================
# RWKV-4 WKV (one thread per (batch, channel), sequential in time)
# =============================================================================

_RK4_CHUNK = 16
_RK4_THREADS = 256
_RK4_HAS_STATE = 1
_RK4_SAVE_CKPT = 2


def _torch_rk4_setup(k: torch.Tensor, pass_kind: str) -> tuple[Any, bool]:
    cfg = get_config()
    io_dtype = _torch_dtype_to_io_name(k.dtype, "rwkv4")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    lib, cache_hit = _get_torch_shader(
        "rwkv4",
        pass_kind,
        "rwkv4.metal",
        f"rwkv4_{pass_kind}",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
    )
    record_dispatch(
        op_name="rwkv4",
        pass_kind=pass_kind,
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )
    return lib, bitcast_bf16


def _rk4_grid(channels: int, batch: int) -> dict[str, tuple[int, int, int]]:
    return {
        "threads": (channels, batch, 1),
        "group_size": (min(_RK4_THREADS, channels), 1, 1),
    }


def _run_torch_rk4_fwd(
    time_decay: torch.Tensor,
    time_first: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor | None,
    *,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq_len, channels = (int(s) for s in k.shape)
    device = k.device
    n_chunks = _ceil_div(seq_len, _RK4_CHUNK)
    lib, bitcast_bf16 = _torch_rk4_setup(k, "fwd")
    k_io, v_io = (
        _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True) for t in (k, v)
    )
    y_k = _alloc_kernel_io(
        (batch, seq_len, channels), orig_dtype=k.dtype, bitcast_bf16=bitcast_bf16, device=device
    )
    final_state = torch.empty((batch, 3, channels), dtype=torch.float32, device=device)
    ckpt = (
        torch.empty((batch, n_chunks, 3, channels), dtype=torch.float32, device=device)
        if save_ckpt
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    flags = (_RK4_HAS_STATE if initial_state is not None else 0) | (
        _RK4_SAVE_CKPT if save_ckpt else 0
    )
    params = _make_params_tensor([batch, seq_len, channels, flags, n_chunks], device=device)
    if batch * channels > 0:
        lib.rwkv4_fwd(
            k_io,
            v_io,
            time_decay.to(torch.float32).contiguous(),
            time_first.to(torch.float32).contiguous(),
            _f32_or_dummy(initial_state, device),
            params,
            y_k,
            final_state,
            ckpt,
            **_rk4_grid(channels, batch),
        )
    y = _from_kernel_io(y_k, orig_dtype=k.dtype, bitcast_bf16=bitcast_bf16)
    return y, final_state, ckpt


def _run_torch_rk4_bwd(
    time_decay: torch.Tensor,
    time_first: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dy: torch.Tensor,
    ckpt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns fp32 (d_time_decay, d_time_first, dk, dv)."""
    batch, seq_len, channels = (int(s) for s in k.shape)
    device = k.device
    n_chunks = _ceil_div(seq_len, _RK4_CHUNK)
    lib, bitcast_bf16 = _torch_rk4_setup(k, "bwd")
    k_io, v_io, dy_io = (
        _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        for t in (k, v, dy.to(k.dtype))
    )
    f32 = torch.float32
    dk = torch.empty((batch, seq_len, channels), dtype=f32, device=device)
    dv = torch.empty_like(dk)
    dtd = torch.zeros((batch, channels), dtype=f32, device=device)
    dtf = torch.zeros_like(dtd)
    params = _make_params_tensor([batch, seq_len, channels, 0, n_chunks], device=device)
    if batch * channels > 0 and seq_len > 0:
        lib.rwkv4_bwd(
            k_io,
            v_io,
            dy_io,
            time_decay.to(f32).contiguous(),
            time_first.to(f32).contiguous(),
            ckpt,
            params,
            dk,
            dv,
            dtd,
            dtf,
            **_rk4_grid(channels, batch),
        )
    else:
        dk.zero_()
        dv.zero_()
    return dtd.sum(0), dtf.sum(0), dk, dv


def _rk4_fwd_impl(
    time_decay: torch.Tensor,
    time_first: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor | None,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_torch_rk4_fwd(time_decay, time_first, k, v, initial_state, save_ckpt=save_ckpt)


def _rk4_fwd_fake(
    time_decay: torch.Tensor,
    time_first: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor | None,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del time_decay, time_first, v, initial_state
    batch, seq_len, channels = (int(s) for s in k.shape)
    ckpt_shape = (batch, _ceil_div(seq_len, _RK4_CHUNK), 3, channels) if save_ckpt else (1,)
    return (
        torch.empty_like(k),
        torch.empty((batch, 3, channels), dtype=torch.float32, device=k.device),
        torch.empty(ckpt_shape, dtype=torch.float32, device=k.device),
    )


_rk4_fwd_op: Any = torch.library.custom_op("metal_ssm::_rwkv4_fwd", mutates_args=())(_rk4_fwd_impl)
_rk4_fwd_op.register_fake(_rk4_fwd_fake)


def _rk4_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    time_decay, time_first, k, v, initial_state, save_ckpt = inputs
    ctx.save_for_backward(time_decay, time_first, k, v, initial_state, output[2])
    ctx.has_ckpt = bool(save_ckpt)


def _rk4_autograd_bwd_impl(
    ctx: Any,
    grad_y: torch.Tensor | None,
    grad_final: torch.Tensor | None,
    grad_ckpt: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    del grad_final, grad_ckpt
    time_decay, time_first, k, v, initial_state, ckpt = ctx.saved_tensors
    dy = grad_y if grad_y is not None else torch.zeros_like(k)
    if not ctx.has_ckpt:
        _y, _fin, ckpt = _run_torch_rk4_fwd(
            time_decay, time_first, k, v, initial_state, save_ckpt=True
        )
    dtd, dtf, dk, dv = _run_torch_rk4_bwd(time_decay, time_first, k, v, dy, ckpt)
    return (
        dtd.to(time_decay.dtype),
        dtf.to(time_first.dtype),
        dk.to(k.dtype),
        dv.to(v.dtype),
        None,
        None,
    )


def _rk4_autograd_bwd(
    ctx: Any,
    grad_y: torch.Tensor | None,
    grad_final: torch.Tensor | None,
    grad_ckpt: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    with _trace_cpp_autograd_thread():
        return _rk4_autograd_bwd_impl(ctx, grad_y, grad_final, grad_ckpt)


_rk4_fwd_op.register_autograd(_rk4_autograd_bwd, setup_context=_rk4_setup_ctx)


def torch_rwkv4(
    time_decay: torch.Tensor,
    time_first: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
) -> Any:
    """Dispatch the RWKV-4 WKV recurrence on PyTorch MPS."""
    for name, t in (("time_decay", time_decay), ("time_first", time_first), ("k", k), ("v", v)):
        _ensure_mps_tensor(t, name)
    if initial_state is not None:
        _ensure_mps_tensor(initial_state, "initial_state")
    save_ckpt = torch.is_grad_enabled() and any(
        t.requires_grad for t in (time_decay, time_first, k, v)
    )
    state = initial_state.to(torch.float32).contiguous() if initial_state is not None else None
    y, final_state, _ckpt = cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        _rk4_fwd_op(time_decay, time_first, k, v, state, save_ckpt),
    )
    if get_config().check_faults:
        _check_torch_finite((y, final_state), "rwkv4")
    return (y, final_state) if return_final_state else y


# =============================================================================
# xLSTM mLSTM (stabilizer scan kernel + the RWKV-7 kernels)
# =============================================================================

_MLSTM_SCAN_THREADS = 256


def _mlstm_subheads(k_dim: int) -> tuple[int, int]:
    """``(padded K, sub-head K)``: K zero-padded to a multiple of 32, split for the RWKV-7 kernels."""
    k_pad = _ceil_div(k_dim, 32) * 32
    for k_sub in (128, 64, 32):
        if k_pad % k_sub == 0:
            return k_pad, k_sub
    raise AssertionError("unreachable")


def _torch_mlstm_scan_lib(pass_kind: str) -> Any:
    cfg = get_config()
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    lib, cache_hit = _get_torch_shader(
        "mlstm",
        f"scan_{pass_kind}",
        "mlstm.metal",
        f"mlstm_scan_{pass_kind}",
        effective_tier=effective_tier,
        io_dtype="fp32",
    )
    record_dispatch(
        op_name="mlstm",
        pass_kind=pass_kind,
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )
    return lib


def _mlstm_scan_grid(heads: int, batch: int) -> dict[str, tuple[int, int, int]]:
    return {
        "threads": (heads, batch, 1),
        "group_size": (min(_MLSTM_SCAN_THREADS, heads), 1, 1),
    }


def _mlstm_scan_impl(lf: torch.Tensor, ig: torch.Tensor, m0: torch.Tensor | None) -> torch.Tensor:
    """``m_t = max(lf_t + m_{t-1}, ig_t)`` over fp32 ``(B, T, H)``; ``m0`` is ``(B, H)``."""
    batch, seq_len, heads = (int(s) for s in lf.shape)
    m = torch.empty((batch, seq_len, heads), dtype=torch.float32, device=lf.device)
    if batch * seq_len * heads > 0:
        params = _make_params_tensor(
            [batch, seq_len, heads, 1 if m0 is not None else 0], device=lf.device
        )
        _torch_mlstm_scan_lib("fwd").mlstm_scan_fwd(
            lf.contiguous(),
            ig.contiguous(),
            _f32_or_dummy(m0, lf.device),
            params,
            m,
            **_mlstm_scan_grid(heads, batch),
        )
    return m


def _mlstm_scan_fake(lf: torch.Tensor, ig: torch.Tensor, m0: torch.Tensor | None) -> torch.Tensor:
    del ig, m0
    return torch.empty_like(lf)


_mlstm_scan_op: Any = torch.library.custom_op("metal_ssm::_mlstm_scan", mutates_args=())(
    _mlstm_scan_impl
)
_mlstm_scan_op.register_fake(_mlstm_scan_fake)


def _mlstm_scan_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    lf, ig, m0 = inputs
    ctx.save_for_backward(lf, ig, m0, output)


def _mlstm_scan_autograd_bwd_impl(
    ctx: Any, grad_m: torch.Tensor | None
) -> tuple[torch.Tensor | None, ...]:
    lf, ig, m0, m = ctx.saved_tensors
    if grad_m is None:
        return None, None, None
    batch, seq_len, heads = (int(s) for s in lf.shape)
    f32 = torch.float32
    dlf = torch.zeros((batch, seq_len, heads), dtype=f32, device=lf.device)
    dig = torch.zeros_like(dlf)
    dm0 = torch.zeros((batch, heads), dtype=f32, device=lf.device)
    if batch * seq_len * heads > 0:
        params = _make_params_tensor(
            [batch, seq_len, heads, 1 if m0 is not None else 0], device=lf.device
        )
        _torch_mlstm_scan_lib("bwd").mlstm_scan_bwd(
            lf.contiguous(),
            ig.contiguous(),
            _f32_or_dummy(m0, lf.device),
            m.contiguous(),
            grad_m.to(f32).contiguous(),
            params,
            dlf,
            dig,
            dm0,
            **_mlstm_scan_grid(heads, batch),
        )
    else:
        dm0 = grad_m.to(f32).sum(1) if seq_len > 0 else dm0
    return dlf, dig, (dm0 if m0 is not None else None)


def _mlstm_scan_autograd_bwd(
    ctx: Any, grad_m: torch.Tensor | None
) -> tuple[torch.Tensor | None, ...]:
    with _trace_cpp_autograd_thread():
        return _mlstm_scan_autograd_bwd_impl(ctx, grad_m)


_mlstm_scan_op.register_autograd(_mlstm_scan_autograd_bwd, setup_context=_mlstm_scan_setup_ctx)


# Chunk length of the chunk-parallel path, and the largest per-head state ``K * (V + 1)``
# that still goes to the sequential RWKV-7 kernels (measured on an M1 Pro: those win for
# small heads, the matmul path for large ones and, by a wider margin, in the backward).
_MLSTM_CHUNK = 128
_MLSTM_KERNEL_MAX_STATE = 8192
_MLSTM_KERNEL_MAX_STATE_GRAD = 2048


def _mlstm_record(pass_kind: str, execution_path: str) -> None:
    cfg = get_config()
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    record_dispatch(
        op_name="mlstm",
        pass_kind=pass_kind,
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path=execution_path,
        cache_hit=False,
    )


def _torch_mlstm_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    i32: torch.Tensor,
    lf: torch.Tensor,
    state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    eps: float,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """One token (decoding): the recurrence itself, on fp32 inputs of one token.
    Returns ``h`` ``(B, 1, H, V)`` in fp32 and the new state."""
    lf_m, ig = lf[:, 0], i32[:, 0]
    if state is not None:
        lf_m = lf_m + state[2]
    m = torch.maximum(lf_m, ig)
    n = torch.exp(ig - m)[..., None] * k[:, 0]
    c = n[..., None] * v[:, 0, :, None, :]
    if state is not None:
        keep = torch.exp(lf_m - m)
        c = c + keep[..., None, None] * state[0]
        n = n + keep[..., None] * state[1]
    qs = q[:, 0] * int(q.shape[-1]) ** -0.5
    num = (qs[:, :, None, :] @ c)[:, :, 0]
    denom = torch.maximum((qs * n).sum(-1).abs(), torch.exp(-m)) + eps
    return (num / denom[..., None])[:, None], (c, n, m)


def _torch_mlstm_kernels(
    q: torch.Tensor,
    k: torch.Tensor,
    v_aug: torch.Tensor,
    i32: torch.Tensor,
    lf: torch.Tensor,
    m: torch.Tensor,
    state: torch.Tensor | None,
    m0: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The matrix memory on the RWKV-7 kernels (fp32): decay ``lf_t + m_{t-1} - m_t``, keys
    ``e^{i_t - m_t} k_t``.  ``m`` enters as a constant: the memory only depends on it
    through the overall factor ``e^{-m_t}``, whose gradient ``corr`` adds back exactly.
    """
    batch, seq_len, heads, k_dim = (int(s) for s in q.shape)
    v_cols = int(v_aug.shape[-1])
    m_sg = m.detach()
    m_first = m0[:, None] if m0 is not None else torch.zeros_like(m_sg[:, :1])
    w = lf + torch.cat([m_first, m_sg[:, :-1]], dim=1) - m_sg
    gain = torch.exp(i32 - m_sg)

    k_pad, k_sub = _mlstm_subheads(k_dim)
    subs = k_pad // k_sub
    sub_shape = (batch, seq_len, heads * subs, k_sub)

    def _split(t: torch.Tensor) -> torch.Tensor:
        if k_pad != k_dim:
            t = F.pad(t, (0, k_pad - k_dim))
        return t.reshape(sub_shape)

    w_s = w[..., None, None].expand(batch, seq_len, heads, subs, k_sub).reshape(sub_shape)
    v_s = (
        v_aug[:, :, :, None]
        .expand(batch, seq_len, heads, subs, v_cols)
        .reshape(batch, seq_len, heads * subs, v_cols)
    )
    zeros = torch.zeros(sub_shape, dtype=torch.float32, device=q.device)
    if state is not None:
        if k_pad != k_dim:
            state = F.pad(state, (0, 0, 0, k_pad - k_dim))
        state = state.reshape(batch, heads * subs, k_sub, v_cols)
    y_s, fin_s = torch_rwkv7(
        _split(q),
        w_s,
        _split(k * gain[..., None]),
        v_s,
        zeros,
        zeros,
        scale=k_dim**-0.5,
        initial_state=state,
        return_final_state=True,
    )
    corr = torch.exp(m_sg - m)  # == 1; restores d/dm of the e^{-m_t} factor of the memory
    y = y_s.reshape(batch, seq_len, heads, subs, v_cols).sum(3) * corr[..., None]
    fin = fin_s.reshape(batch, heads, k_pad, v_cols)[:, :, :k_dim]
    return y, fin * corr[:, -1, :, None, None]


def _torch_mlstm_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v_aug: torch.Tensor,
    i32: torch.Tensor,
    lf: torch.Tensor,
    m: torch.Tensor,
    state: torch.Tensor | None,
    m0: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The matrix memory in chunks of ``_MLSTM_CHUNK`` tokens, on batched matmuls (fp32).

    With ``w_t = lf_t + m_{t-1} - m_t`` and ``g_t = i_t - m_t`` (both ``<= 0`` by the
    definition of ``m``, so nothing overflows), token ``t`` of a chunk sees the state
    before the chunk with weight ``exp(sum_{r <= t} w_r)`` and token ``u <= t`` of the
    chunk with ``D[t, u] = exp(sum_{u < r <= t} w_r + g_u)``.  Each range sum is
    accumulated from its own start rather than taken as a difference of prefix sums,
    which would cancel after a strong forget.  Only the chunk-boundary states are formed
    (the last row of ``D`` weights a chunk's own tokens).
    """
    batch, seq_len, heads, k_dim = (int(s) for s in q.shape)
    v_cols = int(v_aug.shape[-1])
    f32, device = torch.float32, q.device
    length = min(_MLSTM_CHUNK, seq_len)
    n_chunks = _ceil_div(seq_len, length)
    pad = n_chunks * length - seq_len

    def _chunks(t: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        """``(B, T, H, ...)`` -> ``(B, H, n_chunks, length, ...)``"""
        if pad:
            t = F.pad(t, (0, 0) * (t.ndim - 2) + (0, pad), value=fill)
        t = t.reshape(batch, n_chunks, length, heads, *t.shape[3:])
        return t.permute(0, 3, 1, 2, *range(4, t.ndim))

    m_first = m0[:, None] if m0 is not None else torch.zeros_like(m[:, :1])
    # Padding tokens: no decay (w = 0) and no input (g = -inf), so the state stays put.
    w_c = _chunks(lf + torch.cat([m_first, m[:, :-1]], dim=1) - m)
    g_c = _chunks(i32 - m, -1e30)
    q_c, k_c, v_c = _chunks(q) * k_dim**-0.5, _chunks(k), _chunks(v_aug)
    w_prev = torch.exp(torch.cumsum(w_c, dim=-1))
    causal = torch.ones((length, length), dtype=torch.bool, device=device).tril()
    below = causal.tril(-1).to(f32)
    log_d = torch.cumsum(w_c[..., :, None] * below, dim=-2) + g_c[..., None, :]
    d = torch.exp(log_d.masked_fill(~causal, -1e30))

    local = (k_c * d[..., -1, :, None]).transpose(-1, -2) @ v_c
    decay = w_prev[..., -1]
    if state is None:
        state = torch.zeros((batch, heads, k_dim, v_cols), dtype=f32, device=device)
    before = []
    for c in range(n_chunks):
        before.append(state)
        state = state * decay[:, :, c, None, None] + local[:, :, c]
    y = (q_c @ torch.stack(before, dim=2)) * w_prev[..., None]
    y = y + ((q_c @ k_c.transpose(-1, -2)) * d) @ v_c
    y = y.permute(0, 2, 3, 1, 4).reshape(batch, n_chunks * length, heads, v_cols)
    return (y[:, :seq_len] if pad else y), state


# Chunk-parallel forward for large heads on Metal 4 tensor ops (mlstm_tc.metal), as on
# MLX: one kernel builds the 64 x 64 chunk maps for all chunks at once, one walks the
# chunks per tile of value columns with the state tile in threadgroup memory.  It has no
# backward, so it serves the calls that need no gradient.
_TORCH_MLSTM_TC_TIERS: frozenset[str] = frozenset({"TIER_M5"})
_MLSTM_TC_ENABLED = True
_MLSTM_TC_MAX_K = 832
_MLSTM_TC_MIN_STATE = 2048


def _mlstm_tc_vt(k_dim: int) -> int:
    """Value columns per scan threadgroup (``SCAN_VT`` in ``mlstm_tc.metal``)."""
    return 32 if k_dim <= 96 else (16 if k_dim <= 352 else 8)


def _mlstm_tc_available() -> bool:
    _, tier = resolve_tier("torch", get_config())
    return _MLSTM_TC_ENABLED and tier in _TORCH_MLSTM_TC_TIERS


def _torch_mlstm_use_tc(k_dim: int, v_dim: int) -> bool:
    return (
        k_dim * (v_dim + 1) > _MLSTM_TC_MIN_STATE
        and k_dim % 8 == 0
        and k_dim <= _MLSTM_TC_MAX_K
        and v_dim % _mlstm_tc_vt(k_dim) == 0
        and _mlstm_tc_available()
    )


def _torch_mlstm_tc_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    i32: torch.Tensor,
    lf: torch.Tensor,
    state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    *,
    eps: float,
    relaxed: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Large-head forward on the tensor-op kernels (fp32 inputs, no gradient)."""
    f32 = torch.float32
    device = q.device
    batch, seq_len, heads, k_dim = (int(s) for s in q.shape)
    v_dim = int(v.shape[-1])
    cfg = get_config()
    requested_tier, tier = resolve_tier("torch", cfg)
    suf = "r1" if relaxed else "r0"
    lib, cache_hit = _get_torch_shader(
        "mlstm",
        "tc",
        "mlstm_tc.metal",
        "mlstm_tc_prep_r0",
        effective_tier=tier,
        io_dtype="fp32",
        head_dim=v_dim,
        d_state=k_dim,
    )
    record_dispatch(
        op_name="mlstm",
        pass_kind="fwd",
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=tier,
        execution_path="tensor_ops",
        cache_hit=cache_hit,
    )
    vt = _mlstm_tc_vt(k_dim)
    n_chunks = _ceil_div(seq_len, 64)
    rem = seq_len % 64
    with torch.no_grad(), torch.autograd.profiler.record_function("metal_ssm::mlstm_tc"):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        lf, i32 = lf.contiguous(), i32.contiguous()
        if rem:
            start = seq_len - rem

            def _tail(t: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
                widths = [0, 0] * (t.dim() - 2) + [0, 64 - rem]
                return F.pad(t[:, start:], widths, value=fill).contiguous()

            q_t, k_t, v_t = _tail(q), _tail(k), _tail(v)
            lf_t, ig_t = _tail(lf), _tail(i32, -1e30)
        else:
            q_t, k_t, v_t, lf_t, ig_t = q, k, v, lf, i32
        params = _make_params_tensor(
            [
                batch,
                seq_len,
                heads,
                1 if state is not None else 0,
                _f32_to_u32_bits(k_dim**-0.5),
                _f32_to_u32_bits(eps),
                n_chunks,
                0,
            ],
            device=device,
        )

        def empty(*shape: int) -> torch.Tensor:
            return torch.empty(shape, dtype=f32, device=device)

        p_maps, gv = empty(batch, n_chunks, heads, 64, 64), empty(batch, n_chunks, heads, 4, 64)
        getattr(lib, f"mlstm_tc_prep_{suf}")(
            q,
            k,
            lf,
            i32,
            q_t,
            k_t,
            lf_t,
            ig_t,
            params,
            p_maps,
            gv,
            threads=(n_chunks * 128, heads, batch),
            group_size=(128, 1, 1),
        )
        zero = torch.zeros((1,), dtype=f32, device=device)
        c0, n0, m0 = (t.contiguous() for t in state) if state is not None else (zero, zero, zero)
        y, rden = empty(batch, seq_len, heads, v_dim), empty(batch, seq_len, heads)
        c_fin, n_fin = empty(batch, heads, k_dim, v_dim), empty(batch, heads, k_dim)
        m_fin = empty(batch, heads)
        getattr(lib, f"mlstm_tc_scan_{suf}")(
            q,
            k,
            v,
            q_t,
            k_t,
            v_t,
            p_maps,
            gv,
            c0,
            n0,
            m0,
            params,
            y,
            rden,
            c_fin,
            n_fin,
            m_fin,
            threads=((v_dim // vt + 1) * 128, heads, batch),
            group_size=(128, 1, 1),
        )
        y.mul_(rden[..., None])
    return y, (c_fin, n_fin, m_fin)


def torch_mlstm(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    *,
    eps: float = 1e-6,
    initial_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    return_final_state: bool = False,
) -> Any:
    """Dispatch the xLSTM mLSTM recurrence on PyTorch MPS.

    The stabilizer ``m`` is scanned by ``mlstm.metal`` (exact, sequential, fp32).  The
    matrix memory, with one extra value column of ones that carries the normalizer ``n``,
    then runs on the RWKV-7 kernels for small heads and on chunked batched matmuls for
    large ones; a single token is computed directly.  On tiers with Metal 4 tensor ops,
    a large-head forward that needs no gradient runs on the chunk-parallel kernels of
    ``mlstm_tc.metal`` instead.
    """
    for name, t in (("q", q), ("k", k), ("v", v), ("igate", igate), ("fgate", fgate)):
        _ensure_mps_tensor(t, name)
    f32 = torch.float32
    batch, seq_len, heads, k_dim = (int(s) for s in q.shape)
    v_dim = int(v.shape[-1])
    device = q.device
    c0 = n0 = m0 = None
    if initial_state is not None:
        c0, n0, m0 = (t.to(f32) for t in initial_state)

    if seq_len == 0 or batch * heads == 0:
        h = torch.zeros((batch, seq_len, heads, v_dim), dtype=v.dtype, device=device)
        if not return_final_state:
            return h
        if c0 is None or n0 is None or m0 is None:
            c0 = torch.zeros((batch, heads, k_dim, v_dim), dtype=f32, device=device)
            n0 = torch.zeros((batch, heads, k_dim), dtype=f32, device=device)
            m0 = torch.zeros((batch, heads), dtype=f32, device=device)
        return h, (c0, n0, m0)

    q32, k32, i32 = q.to(f32), k.to(f32), igate.to(f32)
    lf = F.logsigmoid(fgate.to(f32))
    if seq_len == 1:
        _mlstm_record("step", "framework")
        step_state = (c0, n0, m0) if c0 is not None and n0 is not None and m0 is not None else None
        h, fin_state = _torch_mlstm_step(q32, k32, v.to(f32), i32, lf, step_state, eps)
        h = h.to(v.dtype)
        if get_config().check_faults:
            _check_torch_finite((h,), "mlstm")
        return (h, fin_state) if return_final_state else h

    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, igate, fgate, c0, n0, m0)
    )
    if not needs_grad and _torch_mlstm_use_tc(k_dim, v_dim):
        tc_state = (c0, n0, m0) if c0 is not None and n0 is not None and m0 is not None else None
        relaxed = not (v.dtype == torch.float32 and get_config().fp32_matmul_precision == "highest")
        h, fin_state = _torch_mlstm_tc_fwd(
            q32, k32, v.to(f32), i32, lf, tc_state, eps=eps, relaxed=relaxed
        )
        h = h.to(v.dtype)
        if get_config().check_faults:
            _check_torch_finite((h,), "mlstm")
        return (h, fin_state) if return_final_state else h

    v_aug = torch.cat(
        [v.to(f32), torch.ones((batch, seq_len, heads, 1), dtype=f32, device=device)], dim=-1
    )
    state = torch.cat([c0, n0[..., None]], dim=-1) if c0 is not None and n0 is not None else None
    limit = _MLSTM_KERNEL_MAX_STATE_GRAD if needs_grad else _MLSTM_KERNEL_MAX_STATE
    m = cast(torch.Tensor, _mlstm_scan_op(lf, i32, m0))
    if k_dim * (v_dim + 1) <= limit:
        y, fin = _torch_mlstm_kernels(q32, k32, v_aug, i32, lf, m, state, m0)
    else:
        _mlstm_record("fwd", "hybrid_matmul")
        y, fin = _torch_mlstm_chunked(q32, k32, v_aug, i32, lf, m, state, m0)
    denom = torch.maximum(y[..., v_dim].abs(), torch.exp(-m)) + eps
    h = (y[..., :v_dim] / denom[..., None]).to(v.dtype)
    if get_config().check_faults:
        _check_torch_finite((h,), "mlstm")
    if not return_final_state:
        return h
    return h, (fin[..., :v_dim], fin[..., v_dim], m[:, -1])


# =============================================================================
# xLSTM sLSTM (one threadgroup per (batch, head), one thread per hidden unit)
# =============================================================================

_SLSTM_CHUNK = 32
_SLSTM_SCR = 7
_SLSTM_HAS_STATE = 1
_SLSTM_SAVE_CKPT = 2
_SLSTM_HAS_BIAS = 4


def _torch_slstm_setup(x: torch.Tensor, pass_kind: str, head_dim: int) -> tuple[Any, bool]:
    cfg = get_config()
    io_dtype = _torch_dtype_to_io_name(x.dtype, "slstm")
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    lib, cache_hit = _get_torch_shader(
        "slstm",
        pass_kind,
        "slstm.metal",
        f"slstm_{pass_kind}",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
    )
    record_dispatch(
        op_name="slstm",
        pass_kind=pass_kind,
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )
    return lib, bitcast_bf16


def _slstm_grid(heads: int, head_dim: int, batch: int) -> dict[str, tuple[int, int, int]]:
    return {"threads": (head_dim * heads, batch, 1), "group_size": (head_dim, 1, 1)}


def _slstm_flags(initial_state: Any | None, bias: Any | None, save_ckpt: bool) -> int:
    return (
        (_SLSTM_HAS_STATE if initial_state is not None else 0)
        | (_SLSTM_SAVE_CKPT if save_ckpt else 0)
        | (_SLSTM_HAS_BIAS if bias is not None else 0)
    )


def _run_torch_slstm_fwd(
    x: torch.Tensor,
    r: torch.Tensor,
    bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    *,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq_len, _gates, heads, head_dim = (int(s) for s in x.shape)
    device = x.device
    f32 = torch.float32
    n_chunks = max(1, _ceil_div(seq_len, _SLSTM_CHUNK))
    lib, bitcast_bf16 = _torch_slstm_setup(x, "fwd", head_dim)
    y_k = _alloc_kernel_io(
        (batch, seq_len, heads, head_dim),
        orig_dtype=x.dtype,
        bitcast_bf16=bitcast_bf16,
        device=device,
    )
    final_state = torch.empty((batch, 4, heads, head_dim), dtype=f32, device=device)
    ckpt = (
        torch.empty((batch, n_chunks, 4, heads, head_dim), dtype=f32, device=device)
        if save_ckpt
        else torch.empty((1,), dtype=f32, device=device)
    )
    params = _make_params_tensor(
        [batch, seq_len, heads, _slstm_flags(initial_state, bias, save_ckpt), n_chunks],
        device=device,
    )
    if batch * heads > 0:
        lib.slstm_fwd(
            _to_kernel_io(x, bitcast_bf16=bitcast_bf16, force_contiguous=True),
            r.to(f32).permute(1, 2, 3, 0).contiguous(),
            _f32_or_dummy(bias, device),
            _f32_or_dummy(initial_state, device),
            params,
            y_k,
            final_state,
            ckpt,
            **_slstm_grid(heads, head_dim, batch),
        )
    y = _from_kernel_io(y_k, orig_dtype=x.dtype, bitcast_bf16=bitcast_bf16)
    return y, final_state, ckpt


def _run_torch_slstm_bwd(
    x: torch.Tensor,
    r: torch.Tensor,
    bias: torch.Tensor | None,
    dy: torch.Tensor,
    ckpt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns fp32 ``(dx, dr, dbias)``."""
    batch, seq_len, _gates, heads, head_dim = (int(s) for s in x.shape)
    device = x.device
    f32 = torch.float32
    delta = torch.zeros((batch, seq_len, 4, heads, head_dim), dtype=f32, device=device)
    if batch * heads == 0 or seq_len == 0:
        return delta, torch.zeros(r.shape, dtype=f32, device=device), delta.sum((0, 1))
    n_chunks = _ceil_div(seq_len, _SLSTM_CHUNK)
    lib, bitcast_bf16 = _torch_slstm_setup(x, "bwd", head_dim)
    x_io, dy_io = (
        _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        for t in (x, dy.to(x.dtype))
    )
    r32 = r.to(f32)
    hprev = torch.empty((batch, seq_len, heads, head_dim), dtype=f32, device=device)
    scratch = torch.empty(
        (batch * heads * _SLSTM_CHUNK * head_dim * _SLSTM_SCR,), dtype=f32, device=device
    )
    params = _make_params_tensor(
        [batch, seq_len, heads, _slstm_flags(None, bias, False), n_chunks], device=device
    )
    lib.slstm_bwd(
        x_io,
        dy_io,
        r32.permute(1, 2, 3, 0).contiguous(),
        r32.permute(1, 3, 2, 0).contiguous(),
        _f32_or_dummy(bias, device),
        ckpt,
        params,
        delta,
        hprev,
        scratch,
        **_slstm_grid(heads, head_dim, batch),
    )
    # dR[g, h, j, l] = sum_{b, t} delta[b, t, g, h, j] * y_{t-1}[b, t, h, l]
    d_rows = delta.permute(3, 2, 4, 0, 1).reshape(heads, 4 * head_dim, batch * seq_len)
    h_cols = hprev.permute(2, 0, 1, 3).reshape(heads, batch * seq_len, head_dim)
    dr = torch.bmm(d_rows, h_cols).reshape(heads, 4, head_dim, head_dim).permute(1, 0, 2, 3)
    return delta, dr, delta.sum((0, 1))


def _slstm_fwd_impl(
    x: torch.Tensor,
    r: torch.Tensor,
    bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_torch_slstm_fwd(x, r, bias, initial_state, save_ckpt=save_ckpt)


def _slstm_fwd_fake(
    x: torch.Tensor,
    r: torch.Tensor,
    bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del r, bias, initial_state
    batch, seq_len, _gates, heads, head_dim = (int(s) for s in x.shape)
    n_chunks = max(1, _ceil_div(seq_len, _SLSTM_CHUNK))
    ckpt_shape = (batch, n_chunks, 4, heads, head_dim) if save_ckpt else (1,)
    return (
        torch.empty((batch, seq_len, heads, head_dim), dtype=x.dtype, device=x.device),
        torch.empty((batch, 4, heads, head_dim), dtype=torch.float32, device=x.device),
        torch.empty(ckpt_shape, dtype=torch.float32, device=x.device),
    )


_slstm_fwd_op: Any = torch.library.custom_op("metal_ssm::_slstm_fwd", mutates_args=())(
    _slstm_fwd_impl
)
_slstm_fwd_op.register_fake(_slstm_fwd_fake)


def _slstm_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, r, bias, initial_state, save_ckpt = inputs
    ctx.save_for_backward(x, r, bias, initial_state, output[2])
    ctx.has_ckpt = bool(save_ckpt)


def _slstm_autograd_bwd_impl(
    ctx: Any,
    grad_y: torch.Tensor | None,
    grad_final: torch.Tensor | None,
    grad_ckpt: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    del grad_final, grad_ckpt
    x, r, bias, initial_state, ckpt = ctx.saved_tensors
    if grad_y is None:
        grad_y = torch.zeros(
            (x.shape[0], x.shape[1], x.shape[3], x.shape[4]), dtype=x.dtype, device=x.device
        )
    if not ctx.has_ckpt:
        _y, _fin, ckpt = _run_torch_slstm_fwd(x, r, bias, initial_state, save_ckpt=True)
    dx, dr, dbias = _run_torch_slstm_bwd(x, r, bias, grad_y, ckpt)
    return (
        dx.to(x.dtype),
        dr.to(r.dtype),
        dbias.to(bias.dtype) if bias is not None else None,
        None,
        None,
    )


def _slstm_autograd_bwd(
    ctx: Any,
    grad_y: torch.Tensor | None,
    grad_final: torch.Tensor | None,
    grad_ckpt: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    with _trace_cpp_autograd_thread():
        return _slstm_autograd_bwd_impl(ctx, grad_y, grad_final, grad_ckpt)


_slstm_fwd_op.register_autograd(_slstm_autograd_bwd, setup_context=_slstm_setup_ctx)


def torch_slstm(
    x: torch.Tensor,
    r: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
) -> Any:
    """Dispatch the xLSTM sLSTM recurrence on PyTorch MPS."""
    for name, t in (("x", x), ("r", r), ("bias", bias), ("initial_state", initial_state)):
        if t is not None:
            _ensure_mps_tensor(t, name)
    save_ckpt = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, r, bias)
    )
    state = initial_state.to(torch.float32).contiguous() if initial_state is not None else None
    y, final_state, _ckpt = cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        _slstm_fwd_op(x, r, bias, state, save_ckpt),
    )
    if get_config().check_faults:
        _check_torch_finite((y, final_state), "slstm")
    return (y, final_state) if return_final_state else y


# =============================================================================
# Dense layer: fp32 on Metal 4 tensor ops (linear_tc.metal), else the framework's
# =============================================================================

_TORCH_LINEAR_TC_TIERS: frozenset[str] = frozenset({"TIER_M5"})
_LINEAR_TC_ENABLED = True
# Launch geometry of ``linear_tc.metal``: a threadgroup is 4 x 4 simdgroups of 48 x 32.
_LINEAR_TC_TILE_ROWS = 192
_LINEAR_TC_TILE_COLS = 128
_LINEAR_TC_THREADS = 512
# Rows per launch: one launch over many more rows loses the kernel's cache sharing.
_LINEAR_TC_ROW_BLOCK = 1920
# Below these the framework's matmul is as fast (few rows are bound by reading W).
_LINEAR_TC_MIN_ROWS = 16
_LINEAR_TC_MIN_OUT = 64
_LINEAR_TC_MIN_WORK = 1 << 26
_linear_tc_verified: bool | None = None


def _linear_record(execution_path: str, cache_hit: bool = False) -> None:
    cfg = get_config()
    if not cfg.profile_dispatch:
        return
    requested_tier, effective_tier = resolve_tier("torch", cfg)
    record_dispatch(
        op_name="linear",
        pass_kind="fwd",
        framework="torch",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path=execution_path,
        cache_hit=cache_hit,
    )


def _run_torch_linear_tc(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> tuple[torch.Tensor, bool]:
    """``x (R, I) @ weight (O, I)^T + bias`` on the tensor-op kernel; fp32, contiguous."""
    rows, in_dim = (int(s) for s in x.shape)
    out_dim = int(weight.shape[0])
    device = x.device
    _, tier = resolve_tier("torch", get_config())
    lib, cache_hit = _get_torch_shader(
        "linear",
        "tc",
        "linear_tc.metal",
        "linear_tc_fwd",
        effective_tier=tier,
        io_dtype="fp32",
    )
    y = torch.empty((rows, out_dim), dtype=torch.float32, device=device)
    b = bias if bias is not None else torch.zeros((1,), dtype=torch.float32, device=device)
    n_blocks = _ceil_div(rows, _LINEAR_TC_ROW_BLOCK)
    block = _ceil_div(_ceil_div(rows, n_blocks), _LINEAR_TC_TILE_ROWS) * _LINEAR_TC_TILE_ROWS
    groups_x = _ceil_div(out_dim, _LINEAR_TC_TILE_COLS)
    for first in range(0, rows, block):
        end = min(rows, first + block)
        params = _make_params_tensor(
            [rows, in_dim, out_dim, first, end, 1 if bias is not None else 0, 0, 0],
            device=device,
        )
        lib.linear_tc_fwd(
            x,
            weight,
            b,
            params,
            y,
            threads=(
                groups_x * _LINEAR_TC_THREADS,
                _ceil_div(end - first, _LINEAR_TC_TILE_ROWS),
                1,
            ),
            group_size=(_LINEAR_TC_THREADS, 1, 1),
        )
    return y, cache_hit


def _linear_tc_verify() -> bool:
    """Check the kernel once against the framework's matmul (see ``linear_tc.metal``).

    The kernel reads its fragments assuming a layout of the tensor-op registers that the
    Metal API does not promise; if a system lays them out differently the result is far
    off, and the dense layers stay on the framework's matmul.
    """
    global _linear_tc_verified
    if _linear_tc_verified is None:
        ok = False
        try:
            with torch.no_grad():
                gen = torch.Generator().manual_seed(0)
                x = torch.randn((200, 48), generator=gen).to("mps")
                w = torch.randn((150, 48), generator=gen).to("mps")
                b = torch.randn((150,), generator=gen).to("mps")
                got, _ = _run_torch_linear_tc(x, w, b)
                want = F.linear(x, w, b)
                err = float((got - want).norm() / want.norm())
                ok = math.isfinite(err) and err < 1e-2
        except ShaderCacheFrozenError:  # not a verdict on the kernel
            raise
        except (RuntimeError, SyntaxError, OSError):  # compiler or runtime: keep the framework
            ok = False
        if not ok:
            warnings.warn(
                "metal_ssm: the tensor-op dense kernel failed its self-check on this system; "
                "fp32 dense layers stay on PyTorch's matmul.",
                RuntimeWarning,
                stacklevel=2,
            )
        _linear_tc_verified = ok
    return _linear_tc_verified


def _torch_linear_use_tc(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> bool:
    if not _LINEAR_TC_ENABLED or x.dtype != torch.float32 or weight.dtype != torch.float32:
        return False
    out_dim, in_dim = (int(s) for s in weight.shape)
    if in_dim == 0 or in_dim % 16 != 0 or out_dim < _LINEAR_TC_MIN_OUT:
        return False
    rows = x.numel() // in_dim
    if rows < _LINEAR_TC_MIN_ROWS or rows * in_dim * out_dim < _LINEAR_TC_MIN_WORK:
        return False
    if bias is not None and bias.dtype != torch.float32:
        return False
    cfg = get_config()
    if cfg.fp32_matmul_precision != "high":
        return False
    if torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    ):
        return False
    _, tier = resolve_tier("torch", cfg)
    return tier in _TORCH_LINEAR_TC_TIERS and _linear_tc_verify()


def torch_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Dense layer ``x @ weight.T + bias`` on PyTorch MPS.

    PyTorch's own fp32 matmul does not use the Metal 4 tensor ops.  With
    ``fp32_matmul_precision="high"``, large fp32 layers that need no gradient run on
    ``linear_tc.metal`` instead: TF32 products (about 5e-4 relative error) accumulated
    in fp32.  Everything else -- the default precision, other dtypes, training, a few
    rows -- is ``torch.nn.functional.linear``.
    """
    for name, t in (("x", x), ("weight", weight), ("bias", bias)):
        if t is not None:
            _ensure_mps_tensor(t, name)
    if not _torch_linear_use_tc(x, weight, bias):
        _linear_record("framework")
        return F.linear(x, weight, bias)
    out_dim, in_dim = (int(s) for s in weight.shape)
    with torch.no_grad(), torch.autograd.profiler.record_function("metal_ssm::linear_tc"):
        y, cache_hit = _run_torch_linear_tc(
            x.reshape(-1, in_dim).contiguous(),
            weight.contiguous(),
            bias.contiguous() if bias is not None else None,
        )
        y = y.view(*x.shape[:-1], out_dim)
    _linear_record("tensor_ops", cache_hit)
    if get_config().check_faults:
        _check_torch_finite((y,), "linear")
    return y


__all__ = [
    "torch_causal_conv1d",
    "torch_causal_conv1d_update",
    "torch_gated_deltanet",
    "torch_gated_deltanet_block_step",
    "torch_gated_deltanet_quant_step",
    "torch_gated_deltanet_step",
    "torch_linear",
    "torch_mamba2_block_step",
    "torch_mamba2_quant_step",
    "torch_mamba2_ssd",
    "torch_mamba2_step",
    "torch_mlstm",
    "torch_rmsnorm_gated",
    "torch_rwkv4",
    "torch_rwkv7",
    "torch_rwkv7_block_step",
    "torch_selective_scan",
    "torch_selective_scan_step",
    "torch_slstm",
]
