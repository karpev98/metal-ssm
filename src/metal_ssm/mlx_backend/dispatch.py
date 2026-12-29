"""MLX Metal kernel dispatcher and @mx.custom_function (.vjp) registrations."""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

try:
    import mlx.core as mx
except ImportError as exc:
    raise ImportError("Install MLX support via `pip install metal-ssm[mlx]`") from exc

from metal_ssm import _mamba2_bwd as mamba2_bwd
from metal_ssm import _rwkv7_tc as rwkv7_tc
from metal_ssm._mlx_precision import mlx_matmul as _mlx_matmul
from metal_ssm._mlx_precision import use_exact_fp32_matmul as _use_exact_fp32_matmul
from metal_ssm.config import RuntimeConfig, get_config, should_use_fused_tiles
from metal_ssm.device import ensure_framework_probed, resolve_tier
from metal_ssm.exceptions import (
    InvalidInputLayoutError,
    NumericalFaultError,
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

# -----------------------------------------------------------------------------
# MLX Kernel Body Snippets (literal Metal attributes & *_strides for MLX parser)
# -----------------------------------------------------------------------------

_MLX_CONV_FWD_BODY = """
threadgroup float _ma_smem_x[4][136];
threadgroup int _ma_smem_seq[136];
causal_conv1d_fwd_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(weight), MA_IO_CONST_PTR(bias),
    MA_IO_CONST_PTR(init_state), MA_CONST_PTR(int, seq_id), MA_CONST_PTR(uint, params),
    MA_IO_PTR(out), MA_IO_PTR(final_state),
    threadgroup_position_in_grid, thread_position_in_threadgroup,
    _ma_smem_x, _ma_smem_seq,
    true,
    ulong3(ulong(x_strides[0]), ulong(x_strides[1]), ulong(x_strides[2])),
    ulong3(ulong(params[7]), ulong(params[8]), ulong(params[9])));
"""

_MLX_CONV_STEP_BODY = """
causal_conv1d_step_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(conv_state), MA_IO_CONST_PTR(weight),
    MA_IO_CONST_PTR(bias), MA_CONST_PTR(uint, params),
    MA_IO_PTR(out), MA_IO_PTR(next_state),
    uint2(thread_position_in_grid.x, thread_position_in_grid.y),
    true,
    ulong3(ulong(x_strides[0]), 0ul, ulong(x_strides[1])),
    ulong3(ulong(params[7]), 0ul, ulong(params[9])));
"""

_MLX_CONV_BWD_BODY = """
threadgroup float _ma_smem[4][160];
threadgroup int _ma_smem_seq[136];
causal_conv1d_bwd_dx_dw_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(weight), MA_IO_CONST_PTR(bias),
    MA_IO_CONST_PTR(init_state), MA_IO_CONST_PTR(dout), MA_IO_CONST_PTR(dfinal_state),
    MA_CONST_PTR(int, seq_id), MA_CONST_PTR(uint, params),
    MA_IO_PTR(dx), (device float*)(dw_partial), (device float*)(dbias_partial),
    (device float*)(dinit_state_f32),
    threadgroup_position_in_grid, thread_position_in_threadgroup,
    _ma_smem, _ma_smem_seq,
    true,
    ulong3(ulong(x_strides[0]), ulong(x_strides[1]), ulong(x_strides[2])),
    ulong3(ulong(dout_strides[0]), ulong(dout_strides[1]), ulong(dout_strides[2])));
"""

_MLX_RMSNORM_FWD_BODY = """
threadgroup float _ma_shared_sum[32];
rmsnorm_gated_fwd_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(z), MA_IO_CONST_PTR(weight),
    MA_CONST_PTR(uint, params), MA_IO_PTR(out), (device float*)(rstd),
    threadgroup_position_in_grid, thread_position_in_threadgroup,
    thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
    _ma_shared_sum, threads_per_threadgroup.x);
"""

_MLX_RMSNORM_BWD_BODY = """
threadgroup float _ma_shared_sum[32];
rmsnorm_gated_bwd_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(z), MA_IO_CONST_PTR(weight),
    MA_IO_CONST_PTR(dout), MA_CONST_PTR(float, rstd), MA_CONST_PTR(uint, params),
    MA_IO_PTR(dx), MA_IO_PTR(dz), (device float*)(dw_partial),
    threadgroup_position_in_grid, thread_position_in_threadgroup,
    thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
    _ma_shared_sum, (threads_per_grid.y / threads_per_threadgroup.y),
    threads_per_threadgroup.x);
"""

_MLX_VARLEN_MAP_BODY = """
threadgroup int _ma_tg_seq_id[64];
threadgroup uint _ma_tg_flags[4];
build_varlen_tile_map_impl(
    MA_CONST_PTR(void, cu_or_seq),
    MA_CONST_PTR(uint, params),
    (device int*)(seq_id_out),
    (device uchar*)(chunk_has_boundary_out),
    threadgroup_position_in_grid,
    thread_position_in_threadgroup,
    _ma_tg_seq_id,
    _ma_tg_flags);
"""

_MLX_MAMBA2_INTER_FWD_BODY = """
threadgroup float _ma_s_state[B_OUT * D_STATE];
threadgroup float _ma_s_bc[2 * D_STATE];
threadgroup float _ma_s_dt_gamma[128];
mamba2_inter_chunk_scan_fwd_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A),
    MA_IO_CONST_PTR(B_mat), MA_IO_CONST_PTR(C_mat), MA_CONST_PTR(float, D_ptr),
    MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias), MA_IO_CONST_PTR(init_state),
    MA_CONST_PTR(float, y_diag), MA_CONST_PTR(int, seq_id),
    MA_CONST_PTR(uchar, chunk_has_boundary), MA_CONST_PTR(uint, params),
    MA_IO_PTR(out), MA_IO_PTR(final_state), (device void*)(ckpt_state),
    (device half*)(ckpt_scales), (device float*)(ckpt_anchors),
    threadgroup_position_in_grid, thread_position_in_threadgroup,
    _ma_s_state, _ma_s_bc, _ma_s_dt_gamma);
"""

_MLX_MAMBA2_FUSED_FWD_BODY = """
threadgroup float _ma_s_state[MAMBA2_FUSED_BOUT * D_STATE];
threadgroup float _ma_s_cb_scores[1024];
threadgroup float _ma_s_x_sub[1024];
threadgroup float _ma_s_bc[2 * D_STATE];
threadgroup float _ma_s_dt_gamma[128];
threadgroup float _ma_s_bounce[256];
mamba2_fused_chunk_fwd_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A),
    MA_IO_CONST_PTR(B_mat), MA_IO_CONST_PTR(C_mat), MA_CONST_PTR(float, D_ptr),
    MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias), MA_IO_CONST_PTR(init_state),
    MA_CONST_PTR(int, seq_id), MA_CONST_PTR(uchar, chunk_has_boundary),
    MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(final_state),
    (device void*)(ckpt_state), (device half*)(ckpt_scales), (device float*)(ckpt_anchors),
    threadgroup_position_in_grid, thread_position_in_threadgroup,
    thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
    _ma_s_state, _ma_s_cb_scores, _ma_s_x_sub, _ma_s_bc, _ma_s_dt_gamma, _ma_s_bounce);
"""

_MLX_MAMBA2_STATE_SCAN_BODY = """
threadgroup float _ma_s_state[MAMBA2_SCAN_ROWS * D_STATE];
mamba2_chunk_state_scan_impl(
    MA_CONST_PTR(float, dh), MA_CONST_PTR(float, dec), MA_IO_CONST_PTR(init_state),
    MA_CONST_PTR(float, carry_in), MA_CONST_PTR(int, seq_chunks), MA_CONST_PTR(uint, params),
    (device float*)(s_prev), (device float*)(carry_out),
    (device void*)(ckpt_state), (device half*)(ckpt_scales), (device float*)(ckpt_anchors),
    threadgroup_position_in_grid, thread_position_in_threadgroup, _ma_s_state);
"""

_MLX_MAMBA2_COSTATE_SCAN_BODY = """
mamba2_chunk_costate_scan_impl(
    MA_CONST_PTR(float, ds), MA_CONST_PTR(float, dec), MA_IO_CONST_PTR(dfinal_state),
    MA_CONST_PTR(float, carry_in), MA_CONST_PTR(int, seq_chunks), MA_CONST_PTR(uint, params),
    (device float*)(dh_chunk_end), (device float*)(carry_out), thread_position_in_grid);
"""

_MLX_MAMBA2_STEP_BODY = """
mamba2_decode_step_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A),
    MA_IO_CONST_PTR(B_mat), MA_IO_CONST_PTR(C_mat), MA_IO_CONST_PTR(state_in),
    MA_CONST_PTR(float, D_ptr), MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias),
    MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(next_state),
    threadgroup_position_in_grid, thread_position_in_threadgroup);
"""

_MLX_MAMBA2_BLOCK_STEP_BODY = """
threadgroup float _ma_s_blk_bc[2 * D_STATE + 2];
mamba2_block_decode_step_impl(
    MA_IO_CONST_PTR(zxbcdt), MA_IO_CONST_PTR(conv_state), MA_IO_CONST_PTR(conv_weight),
    MA_IO_CONST_PTR(conv_bias), MA_CONST_PTR(float, A), MA_IO_CONST_PTR(state_in),
    MA_CONST_PTR(float, D_ptr), MA_CONST_PTR(float, dt_bias), MA_CONST_PTR(uint, params),
    MA_IO_PTR(out), MA_IO_PTR(next_conv), MA_IO_PTR(next_state),
    threadgroup_position_in_grid, thread_position_in_threadgroup, _ma_s_blk_bc);
"""

_MLX_MAMBA2_BWD_DH_BODY = """
mamba2_bwd_dh_scan_impl(
    MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A), MA_IO_CONST_PTR(C_mat),
    MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias), MA_IO_CONST_PTR(dout),
    MA_IO_CONST_PTR(dfinal_state), MA_CONST_PTR(int, seq_id),
    MA_CONST_PTR(uchar, chunk_has_boundary), MA_CONST_PTR(uint, params),
    (device float*)(dh_chunk_end), (device float*)(dinit_state_f32),
    threadgroup_position_in_grid, thread_index_in_simdgroup, simdgroup_index_in_threadgroup);
"""

_MLX_MAMBA2_BWD_BODY = """
threadgroup float _ma_s_work[MAMBA2_BWD_WORK_FLOATS];
threadgroup float _ma_s_vec_p[256];
threadgroup float _ma_s_red[MAMBA2_BWD_RED_FLOATS];
mamba2_recompute_bwd_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A),
    MA_IO_CONST_PTR(B_mat), MA_IO_CONST_PTR(C_mat), MA_CONST_PTR(float, D_ptr),
    MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias), MA_IO_CONST_PTR(init_state),
    MA_IO_CONST_PTR(dout), MA_IO_CONST_PTR(dfinal_state),
    MA_CONST_PTR(void, ckpt_state), MA_CONST_PTR(half, ckpt_scales),
    MA_CONST_PTR(float, ckpt_anchors), MA_CONST_PTR(float, dh_chunk_end),
    MA_CONST_PTR(int, seq_id), MA_CONST_PTR(uchar, chunk_has_boundary),
    MA_CONST_PTR(uint, params),
    MA_IO_PTR(dx), (device float*)(ddt_f32), (device float*)(dA_f32),
    (device float*)(dB_f32), (device float*)(dC_f32), (device float*)(dD_f32),
    MA_IO_PTR(dz), (device float*)(ddt_bias_f32),
    threadgroup_position_in_grid, thread_position_in_threadgroup,
    thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
    _ma_s_work, _ma_s_vec_p, _ma_s_red);
"""

_MLX_DELTANET_WY_BODY = """
threadgroup float _ma_s_A[4096];
deltanet_wy_solve_fwd_impl(
    MA_IO_CONST_PTR(k_in), MA_IO_CONST_PTR(v_in), MA_IO_CONST_PTR(g_in),
    MA_IO_CONST_PTR(beta_in), MA_CONST_PTR(int, seq_id), MA_CONST_PTR(uint, params),
    (device float*)(W_out), (device float*)(U_out), (device float*)(gamma_out),
    threadgroup_position_in_grid, thread_position_in_threadgroup, _ma_s_A);
"""

_MLX_DELTANET_INTER_FWD_BODY = """
threadgroup float _ma_s_state_vk[B_OUT * D_STATE];
threadgroup float _ma_s_qk[2 * D_STATE];
threadgroup float _ma_s_gamma[128];
deltanet_inter_chunk_fwd_impl(
    MA_IO_CONST_PTR(q_in), MA_IO_CONST_PTR(k_in), MA_IO_CONST_PTR(v_in),
    MA_IO_CONST_PTR(g_in), MA_IO_CONST_PTR(beta_in), MA_CONST_PTR(float, W_in),
    MA_CONST_PTR(float, U_in), MA_CONST_PTR(float, gamma_in),
    MA_IO_CONST_PTR(init_state), MA_CONST_PTR(int, seq_id),
    MA_CONST_PTR(uchar, chunk_has_boundary), MA_CONST_PTR(uint, params),
    (device float*)(v_new_out), (device float*)(out_inter), MA_IO_PTR(final_state),
    (device void*)(ckpt_state), (device half*)(ckpt_scales), (device float*)(ckpt_anchors),
    threadgroup_position_in_grid, thread_position_in_threadgroup,
    _ma_s_state_vk, _ma_s_qk, _ma_s_gamma);
"""

_MLX_DELTANET_FUSED_FWD_BODY = """
threadgroup float _ma_s_state_vk[DELTANET_FUSED_BOUT * D_STATE];
threadgroup float _ma_s_qk_scores[1024];
threadgroup float _ma_s_vnew_sub[1024];
threadgroup float _ma_s_qk_vec[2 * D_STATE];
threadgroup float _ma_s_gamma[128];
threadgroup float _ma_s_bounce[256];
deltanet_fused_chunk_fwd_impl(
    MA_IO_CONST_PTR(q_in), MA_IO_CONST_PTR(k_in), MA_IO_CONST_PTR(v_in),
    MA_IO_CONST_PTR(g_in), MA_IO_CONST_PTR(beta_in), MA_CONST_PTR(float, W_in),
    MA_CONST_PTR(float, U_in), MA_CONST_PTR(float, gamma_in),
    MA_IO_CONST_PTR(init_state), MA_CONST_PTR(int, seq_id),
    MA_CONST_PTR(uchar, chunk_has_boundary), MA_CONST_PTR(uint, params),
    MA_IO_PTR(out), MA_IO_PTR(final_state),
    (device void*)(ckpt_state), (device half*)(ckpt_scales), (device float*)(ckpt_anchors),
    threadgroup_position_in_grid, thread_position_in_threadgroup,
    thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
    _ma_s_state_vk, _ma_s_qk_scores, _ma_s_vnew_sub, _ma_s_qk_vec, _ma_s_gamma, _ma_s_bounce);
"""

_MLX_DELTANET_STEP_BODY = """
deltanet_decode_step_impl(
    MA_IO_CONST_PTR(q_in), MA_IO_CONST_PTR(k_in), MA_IO_CONST_PTR(v_in),
    MA_IO_CONST_PTR(g_in), MA_IO_CONST_PTR(beta_in), MA_IO_CONST_PTR(state_in),
    MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(next_state),
    threadgroup_position_in_grid, thread_position_in_threadgroup);
"""

_MLX_DELTANET_BLOCK_STEP_BODY = """
threadgroup float _ma_s_blk_qk[2 * D_STATE + 2];
deltanet_block_decode_step_impl(
    MA_IO_CONST_PTR(qkv), MA_IO_CONST_PTR(a_in), MA_IO_CONST_PTR(b_in),
    MA_IO_CONST_PTR(conv_state), MA_IO_CONST_PTR(conv_weight), MA_IO_CONST_PTR(conv_bias),
    MA_CONST_PTR(float, A), MA_CONST_PTR(float, dt_bias), MA_IO_CONST_PTR(state_in),
    MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(next_conv), MA_IO_PTR(next_state),
    threadgroup_position_in_grid, thread_position_in_threadgroup, _ma_s_blk_qk);
"""

_MLX_DELTANET_BWD_BODY = """
threadgroup float _ma_s_sub_ckpt[8 * DELTANET_BWD_VTILE * D_STATE];
threadgroup float _ma_s_qk[2 * D_STATE];
threadgroup float _ma_s_vec_v[32];
threadgroup float _ma_s_red[512];
deltanet_recompute_bwd_impl(
    MA_IO_CONST_PTR(q_in), MA_IO_CONST_PTR(k_in), MA_IO_CONST_PTR(v_in),
    MA_IO_CONST_PTR(g_in), MA_IO_CONST_PTR(beta_in), MA_IO_CONST_PTR(init_state),
    MA_IO_CONST_PTR(dout), MA_IO_CONST_PTR(dfinal_state),
    MA_CONST_PTR(void, ckpt_state), MA_CONST_PTR(half, ckpt_scales),
    MA_CONST_PTR(float, ckpt_anchors), MA_CONST_PTR(int, seq_id),
    MA_CONST_PTR(uchar, chunk_has_boundary), MA_CONST_PTR(uint, params),
    (device float*)(dq_f32), (device float*)(dk_f32), MA_IO_PTR(dv),
    (device float*)(dg_f32), (device float*)(dbeta_f32), (device float*)(dinit_state_f32),
    threadgroup_position_in_grid, thread_position_in_threadgroup,
    thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
    _ma_s_sub_ckpt, _ma_s_qk, _ma_s_vec_v, _ma_s_red);
"""

_MLX_MAMBA2_QUANT_STEP_BODY = """
threadgroup float _ma_s_bc_dt[2 * D_STATE + 4];
mamba2_quant_decode_step_impl(
    MA_IO_CONST_PTR(u_in), MA_CONST_PTR(uchar, qweight), MA_CONST_PTR(half, w_scales),
    MA_CONST_PTR(half, w_zeros), MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A),
    MA_IO_CONST_PTR(B_mat), MA_IO_CONST_PTR(C_mat), MA_IO_CONST_PTR(state_in),
    MA_CONST_PTR(float, D_ptr), MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias),
    MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(next_state),
    threadgroup_position_in_grid, thread_position_in_threadgroup, _ma_s_bc_dt);
"""

_MLX_DELTANET_QUANT_STEP_BODY = """
deltanet_quant_decode_step_impl(
    MA_IO_CONST_PTR(u_in), MA_CONST_PTR(uchar, qweight), MA_CONST_PTR(half, w_scales),
    MA_CONST_PTR(half, w_zeros), MA_IO_CONST_PTR(q_in), MA_IO_CONST_PTR(k_in),
    MA_IO_CONST_PTR(g_in), MA_IO_CONST_PTR(beta_in), MA_IO_CONST_PTR(state_in),
    MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(next_state),
    threadgroup_position_in_grid, thread_position_in_threadgroup);
"""


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _f32_to_u32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _mlx_dtype_to_io_name(dtype: Any, op_name: str) -> IODtypeName:
    if dtype == mx.float16:
        return "fp16"
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float32:
        return "fp32"
    raise UnsupportedConfigurationError(
        f"Unsupported MLX dtype {dtype!r} for {op_name}; expected float16, bfloat16, or float32.",
        op=op_name,
        framework="mlx",
        dtype=str(dtype),
        reason="unsupported_dtype",
    )


def _needs_bf16_bitcast(io_dtype: IODtypeName, effective_tier: str) -> bool:
    if io_dtype != "bf16":
        return False
    if effective_tier == "TIER_M1":
        return True
    dev_info = ensure_framework_probed("mlx")
    return dev_info.mlx_metal_version is not None and dev_info.mlx_metal_version < 310


def _to_kernel_io(arr: Any, *, bitcast_bf16: bool, force_contiguous: bool) -> Any:
    target = mx.contiguous(arr) if force_contiguous else arr
    if not bitcast_bf16:
        return target
    try:
        return target.view(mx.uint16)
    except (ValueError, RuntimeError):
        return mx.contiguous(target).view(mx.uint16)


def _from_kernel_io(arr: Any, *, orig_dtype: Any, bitcast_bf16: bool) -> Any:
    if bitcast_bf16:
        return arr.view(mx.bfloat16)
    return arr if arr.dtype == orig_dtype else arr.astype(orig_dtype)


def _check_mlx_finite(arrays: tuple[Any, ...], op_name: str) -> None:
    non_empty = [a for a in arrays if a is not None and int(a.size) > 0]
    if not non_empty:
        return
    mx.eval(*non_empty)
    for arr in non_empty:
        if not bool(mx.all(mx.isfinite(arr.astype(mx.float32))).item()):
            raise NumericalFaultError(
                op=op_name,
                detail="Non-finite values (NaN or Inf) detected in MLX kernel output.",
            )


def _mlx_softplus_f32(x: Any) -> Any:
    return mx.maximum(x, 0.0) + mx.log1p(mx.exp(-mx.abs(x)))


def _check_cu_seqlens_faults_mlx(cu_seqlens: Any, seq_len: int, op_name: str) -> None:
    cu_i64 = cu_seqlens.astype(mx.int64)
    num_seqs = int(cu_i64.shape[0]) - 1
    if num_seqs < 0 or int(cu_i64.shape[0]) == 0:
        raise NumericalFaultError(op=op_name, detail="Empty cu_seqlens.")
    if num_seqs == 0:
        mx.eval(cu_i64)
        if int(cu_i64[0].item()) != 0:
            raise NumericalFaultError(op=op_name, detail="cu_seqlens[0] != 0.")
        return
    valid = (cu_i64[0] == 0) & mx.all(cu_i64[1:] >= cu_i64[:-1]) & (cu_i64[-1] <= seq_len)
    mx.eval(valid)
    if not bool(valid.item()):
        raise NumericalFaultError(
            op=op_name,
            detail="cu_seqlens failed monotonicity or total_tokens bounds check.",
        )


def _run_mlx_varlen_tile_map(
    cu_seqlens: Any | None,
    seq_idx: Any | None,
    *,
    batch: int,
    seq_len: int,
    t_pad: int,
    num_chunks: int,
    init_state: Any | None,
    effective_tier: str,
    requested_tier: str,
    check_faults: bool,
    op_name: str,
) -> tuple[Any | None, Any | None, int]:
    """Build GPU-resident seq_id[batch, t_pad] & chunk_has_boundary[batch, num_chunks]."""
    if cu_seqlens is None and seq_idx is None:
        return None, None, batch

    if cu_seqlens is not None:
        if batch != 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens requires batch == 1, got batch={batch}",
                name="x",
                shape=(batch, seq_len),
            )
        if check_faults:
            _check_cu_seqlens_faults_mlx(cu_seqlens, seq_len, op_name)
        num_seqs = max(int(cu_seqlens.shape[0]) - 1, 0)
        if cu_seqlens.dtype == mx.int64:
            mode = 1
            buf_in = mx.contiguous(cu_seqlens).view(mx.int32)
        else:
            mode = 0
            buf_in = mx.contiguous(cu_seqlens.astype(mx.int32))
    else:
        assert seq_idx is not None
        num_seqs = int(init_state.shape[0]) if init_state is not None else 0
        mode = 2
        buf_in = _sanitize_mlx_seq_idx(seq_idx, num_seqs)

    if num_chunks == 0 or t_pad == 0:
        return (
            mx.zeros((batch, 0), dtype=mx.int32),
            mx.zeros((batch, 0), dtype=mx.uint8),
            num_seqs if cu_seqlens is not None else max(num_seqs, batch),
        )

    key = SpecializationKey(
        framework="mlx",
        op_name="varlen_tile_map",
        pass_kind="fwd",
        effective_tier=effective_tier,
        io_dtype="fp32",
    )

    def _compile(header_src: str, body_src: str) -> Any:
        return mx.fast.metal_kernel(
            name=f"ma_varlen_tile_map_{effective_tier.lower()}",
            input_names=["cu_or_seq", "params"],
            output_names=["seq_id_out", "chunk_has_boundary_out"],
            source=body_src,
            header=header_src,
            ensure_row_contiguous=True,
        )

    kernel, cache_hit = get_or_compile_shader(
        key,
        shader_file="varlen_tile_map.metal",
        entry_name="build_varlen_tile_map",
        compiler_fn=_compile,
        mlx_body=_MLX_VARLEN_MAP_BODY,
    )
    record_dispatch(
        op_name="varlen_tile_map",
        pass_kind="fwd",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )

    params = mx.array([mode, batch, num_seqs, seq_len, t_pad, num_chunks], dtype=mx.uint32)
    seq_id_out, bndry_out = kernel(
        inputs=[buf_in, params],
        grid=(num_chunks * 64, batch, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(batch, t_pad), (batch, num_chunks)],
        output_dtypes=[mx.int32, mx.uint8],
    )
    state_seqs = num_seqs if cu_seqlens is not None else max(num_seqs, batch)
    return seq_id_out, bndry_out, state_seqs


# =============================================================================
# 1. causal_conv1d & causal_conv1d_update
# =============================================================================


def _sanitize_mlx_seq_idx(seq_idx: Any, max_seqs: int) -> Any:
    if seq_idx.dtype == mx.int64:
        upper = max_seqs - 1 if max_seqs > 0 else 0x7FFFFFFF
        valid = (seq_idx >= 0) & (seq_idx <= upper)
        clamped = mx.clip(seq_idx, 0, 0x7FFFFFFF).astype(mx.int32)
        return mx.contiguous(mx.where(valid, clamped, mx.array(-1, dtype=mx.int32)))
    s32 = seq_idx.astype(mx.int32)
    if max_seqs > 0:
        s32 = mx.where((s32 >= 0) & (s32 < max_seqs), s32, mx.array(-1, dtype=mx.int32))
    return mx.contiguous(s32)


def _compute_mlx_varlen_passthrough_mask(
    cu_seqlens: Any | None,
    seq_id: Any | None,
    *,
    seq_len: int,
    state_batch: int,
    per_batch_state: bool,
) -> Any | None:
    if (cu_seqlens is None and seq_id is None) or per_batch_state or state_batch <= 0:
        return None
    if cu_seqlens is not None:
        cu_i64 = cu_seqlens.astype(mx.int64)
        starts = cu_i64[:-1]
        ends = cu_i64[1:]
        valid_cu = (cu_i64[0] == 0) & mx.all(ends >= starts) & (cu_i64[-1] <= seq_len)
        return mx.stop_gradient(valid_cu & (ends == starts))
    assert seq_id is not None
    active_slice = seq_id[:, :seq_len]
    if int(active_slice.size) == 0:
        return mx.ones((state_batch,), dtype=mx.bool_)
    idx = mx.clip(active_slice + 1, 0, state_batch).reshape(-1)
    counts = mx.zeros((state_batch + 1,), dtype=mx.int32).at[idx].add(1)
    return mx.stop_gradient(counts[1:] == 0)


def _apply_mlx_state_passthrough(
    arr: Any,
    fallback: Any,
    passthrough_mask: Any | None,
) -> Any:
    if passthrough_mask is None or int(arr.size) == 0:
        return arr
    pm = passthrough_mask.reshape((-1,) + (1,) * (int(arr.ndim) - 1))
    return mx.where(pm, fallback.astype(arr.dtype), arr)


def _build_mlx_conv_seq_id(
    cu_seqlens: Any | None,
    seq_idx: Any | None,
    batch: int,
    seq_len: int,
    *,
    init_state: Any | None = None,
    check_faults: bool,
    op_name: str,
) -> tuple[Any | None, int]:
    if cu_seqlens is None and seq_idx is None:
        return None, batch

    if cu_seqlens is not None:
        if batch != 1:
            raise InvalidInputLayoutError(
                f"cu_seqlens requires batch == 1, got batch={batch}",
                name="x",
                shape=(batch, seq_len),
            )
        if check_faults:
            _check_cu_seqlens_faults_mlx(cu_seqlens, seq_len, op_name)
        num_seqs = max(int(cu_seqlens.shape[0]) - 1, 0)
        if num_seqs == 0 or seq_len == 0:
            return mx.full((1, seq_len), -1, dtype=mx.int32), num_seqs

        cu_i64 = cu_seqlens.astype(mx.int64)
        starts = cu_i64[:-1]
        ends = cu_i64[1:]
        valid_cu = (cu_i64[0] == 0) & mx.all(ends >= starts) & (cu_i64[-1] <= seq_len)
        tok = mx.arange(seq_len, dtype=mx.int64)
        raw_sid = mx.sum(tok[:, None] >= ends[None, :], axis=-1).astype(mx.int32)
        in_span = valid_cu & (tok < cu_i64[-1])
        sid_1d = mx.where(in_span, raw_sid, mx.array(-1, dtype=mx.int32))
        return mx.contiguous(mx.expand_dims(sid_1d, axis=0)), num_seqs

    assert seq_idx is not None
    max_seqs = int(init_state.shape[0]) if init_state is not None else 0
    return _sanitize_mlx_seq_idx(seq_idx, max_seqs), batch


def _get_conv_fwd_kernel(
    effective_tier: str,
    io_dtype: IODtypeName,
    conv_width: int,
    has_varlen: bool,
    has_silu: bool,
) -> tuple[Any, bool]:
    key = SpecializationKey(
        framework="mlx",
        op_name="causal_conv1d",
        pass_kind="fwd",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        conv_width=conv_width,
        has_varlen=has_varlen,
        has_silu=has_silu,
    )

    def _compile(header_src: str, body_src: str) -> Any:
        tier_tag = effective_tier.lower()
        kname = (
            f"ma_conv1d_fwd_{tier_tag}_{io_dtype}_k{conv_width}_v{int(has_varlen)}_s{int(has_silu)}"
        )
        return mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "weight", "bias", "init_state", "seq_id", "params"],
            output_names=["out", "final_state"],
            source=body_src,
            header=header_src,
            ensure_row_contiguous=False,
        )

    return get_or_compile_shader(
        key,
        shader_file="causal_conv1d.metal",
        entry_name="causal_conv1d_fwd",
        compiler_fn=_compile,
        mlx_body=_MLX_CONV_FWD_BODY,
    )


def _get_conv_step_kernel(
    effective_tier: str,
    io_dtype: IODtypeName,
    conv_width: int,
    has_silu: bool,
) -> tuple[Any, bool]:
    key = SpecializationKey(
        framework="mlx",
        op_name="causal_conv1d",
        pass_kind="step",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        conv_width=conv_width,
        has_varlen=False,
        has_silu=has_silu,
    )

    def _compile(header_src: str, body_src: str) -> Any:
        kname = f"ma_conv1d_step_{effective_tier.lower()}_{io_dtype}_k{conv_width}_s{int(has_silu)}"
        return mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "conv_state", "weight", "bias", "params"],
            output_names=["out", "next_state"],
            source=body_src,
            header=header_src,
            ensure_row_contiguous=False,
        )

    return get_or_compile_shader(
        key,
        shader_file="causal_conv1d.metal",
        entry_name="causal_conv1d_step",
        compiler_fn=_compile,
        mlx_body=_MLX_CONV_STEP_BODY,
    )


def _get_conv_bwd_kernel(
    effective_tier: str,
    io_dtype: IODtypeName,
    conv_width: int,
    has_varlen: bool,
    has_silu: bool,
) -> tuple[Any, bool]:
    key = SpecializationKey(
        framework="mlx",
        op_name="causal_conv1d",
        pass_kind="bwd",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        conv_width=conv_width,
        has_varlen=has_varlen,
        has_silu=has_silu,
    )

    def _compile(header_src: str, body_src: str) -> Any:
        tier_tag = effective_tier.lower()
        kname = (
            f"ma_conv1d_bwd_{tier_tag}_{io_dtype}_k{conv_width}_v{int(has_varlen)}_s{int(has_silu)}"
        )
        return mx.fast.metal_kernel(
            name=kname,
            input_names=[
                "x",
                "weight",
                "bias",
                "init_state",
                "dout",
                "dfinal_state",
                "seq_id",
                "params",
            ],
            output_names=["dx", "dw_partial", "dbias_partial", "dinit_state_f32"],
            source=body_src,
            header=header_src,
            ensure_row_contiguous=False,
        )

    return get_or_compile_shader(
        key,
        shader_file="causal_conv1d.metal",
        entry_name="causal_conv1d_bwd_dx_dw",
        compiler_fn=_compile,
        mlx_body=_MLX_CONV_BWD_BODY,
    )


def _run_mlx_conv_fwd_raw(
    x: Any,
    weight: Any,
    bias: Any | None,
    init_state: Any | None,
    seq_id: Any | None,
    *,
    num_state_seqs: int,
    per_batch_state: bool,
    has_silu: bool,
    return_final_state: bool,
) -> tuple[Any, Any]:
    cfg = get_config()
    orig_dtype = x.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "causal_conv1d")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    batch, seq_len, channels = (int(d) for d in x.shape)
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)
    has_varlen = seq_id is not None
    has_bias = bias is not None
    has_init = init_state is not None

    kernel, cache_hit = _get_conv_fwd_kernel(
        effective_tier, io_dtype, conv_width, has_varlen, has_silu
    )
    record_dispatch(
        op_name="causal_conv1d",
        pass_kind="fwd",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )

    state_batch = int(init_state.shape[0]) if init_state is not None else num_state_seqs
    final_shape = (
        (state_batch, channels, state_len)
        if (return_final_state and state_len > 0 and state_batch > 0)
        else (1,)
    )

    if batch == 0 or seq_len == 0 or channels == 0:
        empty_out = mx.zeros((batch, seq_len, channels), dtype=orig_dtype)
        if return_final_state:
            empty_fin = (
                init_state
                if (init_state is not None and seq_len == 0)
                else mx.zeros((state_batch, channels, state_len), dtype=orig_dtype)
            )
            return empty_out, empty_fin
        return empty_out, mx.zeros((1,), dtype=orig_dtype)

    num_seq_tiles = max(1, _ceil_div(seq_len, _CONV1D_SEQ_TILE))
    out_stride_b = seq_len * channels
    out_stride_l = channels
    out_stride_c = 1

    params = mx.array(
        [
            batch,
            seq_len,
            channels,
            conv_width,
            out_stride_b,
            out_stride_l,
            out_stride_c,
            out_stride_b,
            out_stride_l,
            out_stride_c,
            1 if has_bias else 0,
            1 if has_init else 0,
            1 if return_final_state else 0,
            num_seq_tiles,
            state_batch,
            1 if per_batch_state else 0,
        ],
        dtype=mx.uint32,
    )

    dummy_io = mx.zeros((1,), dtype=kernel_dtype)
    x_k = _to_kernel_io(x, bitcast_bf16=bitcast_bf16, force_contiguous=False)
    w_k = _to_kernel_io(weight, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    b_k = (
        _to_kernel_io(bias, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if bias is not None
        else dummy_io
    )
    init_k = (
        _to_kernel_io(init_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if init_state is not None
        else dummy_io
    )
    seq_k = seq_id if seq_id is not None else mx.zeros((1,), dtype=mx.int32)

    grid = (_ceil_div(channels, _CONV1D_CHAN_TILE) * 32, num_seq_tiles * 4, batch)
    tg = (32, 4, 1)

    launch_kwargs: dict[str, Any] = {
        "inputs": [x_k, w_k, b_k, init_k, seq_k, params],
        "grid": grid,
        "threadgroup": tg,
        "output_shapes": [(batch, seq_len, channels), final_shape],
        "output_dtypes": [kernel_dtype, kernel_dtype],
    }
    if has_varlen and return_final_state:
        launch_kwargs["init_value"] = 0

    raw_out, raw_fin = kernel(**launch_kwargs)
    out = _from_kernel_io(raw_out, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)

    if return_final_state:
        fin = (
            mx.zeros((state_batch, channels, state_len), dtype=orig_dtype)
            if (state_len == 0 or state_batch == 0)
            else _from_kernel_io(raw_fin, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        )
    else:
        fin = mx.zeros((1,), dtype=orig_dtype)

    if cfg.check_faults:
        _check_mlx_finite((out, fin) if return_final_state else (out,), "causal_conv1d")

    return out, fin


def _run_mlx_conv_bwd_raw(
    x: Any,
    weight: Any,
    bias: Any | None,
    init_state: Any | None,
    dout: Any,
    dfinal_state: Any | None,
    seq_id: Any | None,
    *,
    num_state_seqs: int = 0,
    per_batch_state: bool = False,
    has_silu: bool,
    return_final_state: bool,
) -> tuple[Any, Any, Any | None, Any | None]:
    cfg = get_config()
    orig_dtype = x.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "causal_conv1d")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    batch, seq_len, channels = (int(d) for d in x.shape)
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)
    has_varlen = seq_id is not None
    has_bias = bias is not None
    has_init = init_state is not None

    kernel, cache_hit = _get_conv_bwd_kernel(
        effective_tier, io_dtype, conv_width, has_varlen, has_silu
    )
    record_dispatch(
        op_name="causal_conv1d",
        pass_kind="bwd",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )

    if batch == 0 or seq_len == 0 or channels == 0:
        dx_z = mx.zeros_like(x)
        dw_z = mx.zeros_like(weight)
        db_z = mx.zeros_like(bias) if bias is not None else None
        if init_state is not None:
            di_z = (
                dfinal_state.astype(init_state.dtype)
                if (return_final_state and dfinal_state is not None and seq_len == 0)
                else mx.zeros_like(init_state)
            )
        else:
            di_z = None
        return dx_z, dw_z, db_z, di_z

    num_seq_tiles = max(1, _ceil_div(seq_len, _CONV1D_SEQ_TILE))
    def_stride_b = seq_len * channels
    def_stride_l = channels
    def_stride_c = 1

    state_batch = int(init_state.shape[0]) if init_state is not None else num_state_seqs
    params = mx.array(
        [
            batch,
            seq_len,
            channels,
            conv_width,
            def_stride_b,
            def_stride_l,
            def_stride_c,
            def_stride_b,
            def_stride_l,
            def_stride_c,
            1 if has_bias else 0,
            1 if has_init else 0,
            1 if return_final_state else 0,
            num_seq_tiles,
            state_batch,
            1 if per_batch_state else 0,
        ],
        dtype=mx.uint32,
    )

    dummy_io = mx.zeros((1,), dtype=kernel_dtype)
    x_k = _to_kernel_io(x, bitcast_bf16=bitcast_bf16, force_contiguous=False)
    w_k = _to_kernel_io(weight, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    b_k = (
        _to_kernel_io(bias, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if bias is not None
        else dummy_io
    )
    init_k = (
        _to_kernel_io(init_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if init_state is not None
        else dummy_io
    )
    dout_k = _to_kernel_io(dout, bitcast_bf16=bitcast_bf16, force_contiguous=False)
    dfin_k = (
        _to_kernel_io(dfinal_state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if (return_final_state and dfinal_state is not None and state_len > 0)
        else dummy_io
    )
    seq_k = seq_id if seq_id is not None else mx.zeros((1,), dtype=mx.int32)

    dinit_shape = (
        tuple(int(d) for d in init_state.shape)
        if (init_state is not None and state_len > 0 and int(init_state.size) > 0)
        else (1,)
    )

    grid = (_ceil_div(channels, _CONV1D_CHAN_TILE) * 32, num_seq_tiles * 4, 1)
    tg = (32, 4, 1)

    launch_kwargs: dict[str, Any] = {
        "inputs": [x_k, w_k, b_k, init_k, dout_k, dfin_k, seq_k, params],
        "grid": grid,
        "threadgroup": tg,
        "output_shapes": [
            (batch, seq_len, channels),
            (num_seq_tiles, channels, conv_width),
            (num_seq_tiles, channels),
            dinit_shape,
        ],
        "output_dtypes": [kernel_dtype, mx.float32, mx.float32, mx.float32],
    }
    if has_varlen and has_init:
        launch_kwargs["init_value"] = 0.0

    raw_dx, dw_partial, dbias_partial, dinit_f32 = kernel(**launch_kwargs)
    dx = _from_kernel_io(raw_dx, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
    dw = mx.sum(dw_partial, axis=0).astype(weight.dtype)
    dbias = mx.sum(dbias_partial, axis=0).astype(bias.dtype) if bias is not None else None

    if init_state is not None:
        dinit = (
            mx.zeros_like(init_state)
            if (state_len == 0 or int(init_state.size) == 0)
            else dinit_f32.astype(init_state.dtype)
        )
    else:
        dinit = None

    if cfg.check_faults:
        _check_mlx_finite((dx, dw, dbias, dinit), "causal_conv1d_bwd")

    return dx, dw, dbias, dinit


def mlx_causal_conv1d(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    *,
    activation: ActivationMode = "silu",
    initial_state: Any | None = None,
    return_final_state: bool = False,
    cu_seqlens: Any | None = None,
    seq_idx: Any | None = None,
) -> Any:
    """Dispatch depthwise causal_conv1d on MLX with @mx.custom_function + .vjp."""
    cfg = get_config()
    has_silu = activation in ("silu", "swish")
    batch, seq_len, _ = (int(d) for d in x.shape)
    seq_id, num_state_seqs = _build_mlx_conv_seq_id(
        cu_seqlens,
        seq_idx,
        batch,
        seq_len,
        init_state=initial_state,
        check_faults=cfg.check_faults,
        op_name="causal_conv1d",
    )

    has_bias = bias is not None
    has_init = initial_state is not None
    has_varlen = seq_id is not None
    per_batch_state = seq_idx is not None and initial_state is None
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs
    passthrough_mask = _compute_mlx_varlen_passthrough_mask(
        cu_seqlens,
        seq_id,
        seq_len=seq_len,
        state_batch=state_batch,
        per_batch_state=per_batch_state,
    )

    def _fn_general_impl(*primals: Any) -> Any:
        x_in = primals[0]
        w_in = primals[1]
        idx = 2
        b_in = primals[idx] if has_bias else None
        if has_bias:
            idx += 1
        init_in = primals[idx] if has_init else None

        out, fin = _run_mlx_conv_fwd_raw(
            x_in,
            w_in,
            b_in,
            init_in,
            seq_id,
            num_state_seqs=num_state_seqs,
            per_batch_state=per_batch_state,
            has_silu=has_silu,
            return_final_state=return_final_state,
        )
        if return_final_state:
            if has_varlen and init_in is not None:
                if seq_len == 0:
                    fin = _apply_mlx_state_passthrough(
                        mx.zeros_like(init_in), init_in, passthrough_mask
                    )
                else:
                    fin = _apply_mlx_state_passthrough(fin, init_in, passthrough_mask)
            return out, fin
        return out

    def _fn_general_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        x_in = primals[0]
        w_in = primals[1]
        idx = 2
        b_in = primals[idx] if has_bias else None
        if has_bias:
            idx += 1
        init_in = primals[idx] if has_init else None

        if return_final_state:
            c_out, c_fin = cotangents
            o_out, o_fin = outputs
            dout = c_out if c_out is not None else mx.zeros_like(o_out)
            dfin = c_fin if c_fin is not None else mx.zeros_like(o_fin)
        else:
            dout = cotangents
            dfin = None

        dx, dw, db, dinit = _run_mlx_conv_bwd_raw(
            x_in,
            w_in,
            b_in,
            init_in,
            dout,
            dfin,
            seq_id,
            num_state_seqs=num_state_seqs,
            per_batch_state=per_batch_state,
            has_silu=has_silu,
            return_final_state=return_final_state,
        )
        if has_varlen and init_in is not None and dinit is not None:
            if seq_len == 0:
                dinit = (
                    _apply_mlx_state_passthrough(mx.zeros_like(init_in), dfin, passthrough_mask)
                    if (return_final_state and dfin is not None)
                    else mx.zeros_like(init_in)
                )
            elif return_final_state and dfin is not None:
                dinit = _apply_mlx_state_passthrough(dinit, dfin, passthrough_mask)
        grads: list[Any] = [dx, dw]
        if has_bias:
            grads.append(db)
        if has_init:
            grads.append(dinit)
        return tuple(grads)

    _fn_general: Any = mx.custom_function(_fn_general_impl)
    _fn_general.vjp(_fn_general_vjp)

    args: list[Any] = [x, weight]
    if bias is not None:
        args.append(bias)
    if initial_state is not None:
        args.append(initial_state)
    return _fn_general(*args)


def mlx_causal_conv1d_update(
    x: Any,
    conv_state: Any,
    weight: Any,
    bias: Any | None = None,
    *,
    activation: ActivationMode = "silu",
) -> tuple[Any, Any]:
    """Dispatch L=1 rolling causal_conv1d_update on MLX."""
    cfg = get_config()
    orig_dtype = x.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "causal_conv1d_update")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    squeeze_seq = x.ndim == 3
    x_2d = x[:, 0, :] if squeeze_seq else x
    batch, channels = int(x_2d.shape[0]), int(x_2d.shape[1])
    conv_width = int(weight.shape[1])
    state_len = max(conv_width - 1, 0)
    has_silu = activation in ("silu", "swish")
    has_bias = bias is not None

    def _step_fwd_raw(x2_in: Any, st_in: Any, w_in: Any, b_in: Any | None) -> tuple[Any, Any]:
        kernel, cache_hit = _get_conv_step_kernel(effective_tier, io_dtype, conv_width, has_silu)
        record_dispatch(
            op_name="causal_conv1d_update",
            pass_kind="step",
            framework="mlx",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

        if batch == 0 or channels == 0:
            return (
                mx.zeros((batch, channels), dtype=orig_dtype),
                mx.zeros((batch, channels, state_len), dtype=orig_dtype),
            )

        params = mx.array(
            [
                batch,
                1,
                channels,
                conv_width,
                channels,
                channels,
                1,
                channels,
                channels,
                1,
                1 if b_in is not None else 0,
                1,
                1,
                1,
            ],
            dtype=mx.uint32,
        )
        dummy_io = mx.zeros((1,), dtype=kernel_dtype)
        x_k = _to_kernel_io(x2_in, bitcast_bf16=bitcast_bf16, force_contiguous=False)
        st_k = (
            _to_kernel_io(st_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if state_len > 0
            else dummy_io
        )
        w_k = _to_kernel_io(w_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        b_k = (
            _to_kernel_io(b_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if b_in is not None
            else dummy_io
        )

        next_st_shape = (batch, channels, state_len) if state_len > 0 else (1,)
        grid = (_ceil_div(channels, 256) * 256, batch, 1)
        tg = (256, 1, 1)

        raw_out, raw_next = kernel(
            inputs=[x_k, st_k, w_k, b_k, params],
            grid=grid,
            threadgroup=tg,
            output_shapes=[(batch, channels), next_st_shape],
            output_dtypes=[kernel_dtype, kernel_dtype],
        )
        out_2d = _from_kernel_io(raw_out, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
        next_st = (
            _from_kernel_io(raw_next, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
            if state_len > 0
            else mx.zeros((batch, channels, 0), dtype=orig_dtype)
        )
        if cfg.check_faults:
            _check_mlx_finite((out_2d, next_st), "causal_conv1d_update")
        return out_2d, next_st

    def _step_fn_impl(*primals: Any) -> Any:
        x2_in, st_in, w_in = primals[0], primals[1], primals[2]
        b_in = primals[3] if has_bias else None
        return _step_fwd_raw(x2_in, st_in, w_in, b_in)

    def _step_fn_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        x2_in, st_in, w_in = primals[0], primals[1], primals[2]
        b_in = primals[3] if has_bias else None
        c_out, c_st = cotangents
        o_out, o_st = outputs
        dout_2d = c_out if c_out is not None else mx.zeros_like(o_out)
        dfin = c_st if c_st is not None else mx.zeros_like(o_st)
        dx_3d, dw, db, dst = _run_mlx_conv_bwd_raw(
            mx.expand_dims(x2_in, axis=1),
            w_in,
            b_in,
            st_in,
            mx.expand_dims(dout_2d, axis=1),
            dfin,
            None,
            has_silu=has_silu,
            return_final_state=True,
        )
        dx_2d = dx_3d[:, 0, :]
        if has_bias:
            return dx_2d, dst, dw, db
        return dx_2d, dst, dw

    _step_fn: Any = mx.custom_function(_step_fn_impl)
    _step_fn.vjp(_step_fn_vjp)

    step_args: list[Any] = [x_2d, conv_state, weight]
    if bias is not None:
        step_args.append(bias)
    out_2d, next_state = _step_fn(*step_args)
    out = mx.expand_dims(out_2d, axis=1) if squeeze_seq else out_2d
    return out, next_state


# =============================================================================
# 2. rmsnorm_gated
# =============================================================================


def _get_rmsnorm_fwd_kernel(
    effective_tier: str,
    io_dtype: IODtypeName,
    norm_before_gate: bool,
) -> tuple[Any, bool]:
    key = SpecializationKey(
        framework="mlx",
        op_name="rmsnorm_gated",
        pass_kind="fwd",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        norm_before_gate=norm_before_gate,
    )

    def _compile(header_src: str, body_src: str) -> Any:
        kname = f"ma_rmsnorm_fwd_{effective_tier.lower()}_{io_dtype}_nbg{int(norm_before_gate)}"
        return mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "z", "weight", "params"],
            output_names=["out", "rstd"],
            source=body_src,
            header=header_src,
            ensure_row_contiguous=True,
        )

    return get_or_compile_shader(
        key,
        shader_file="rmsnorm_gated.metal",
        entry_name="rmsnorm_gated_fwd",
        compiler_fn=_compile,
        mlx_body=_MLX_RMSNORM_FWD_BODY,
    )


def _get_rmsnorm_bwd_kernel(
    effective_tier: str,
    io_dtype: IODtypeName,
    norm_before_gate: bool,
) -> tuple[Any, bool]:
    key = SpecializationKey(
        framework="mlx",
        op_name="rmsnorm_gated",
        pass_kind="bwd",
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        norm_before_gate=norm_before_gate,
    )

    def _compile(header_src: str, body_src: str) -> Any:
        kname = f"ma_rmsnorm_bwd_{effective_tier.lower()}_{io_dtype}_nbg{int(norm_before_gate)}"
        return mx.fast.metal_kernel(
            name=kname,
            input_names=["x", "z", "weight", "dout", "rstd", "params"],
            output_names=["dx", "dz", "dw_partial"],
            source=body_src,
            header=header_src,
            ensure_row_contiguous=True,
        )

    return get_or_compile_shader(
        key,
        shader_file="rmsnorm_gated.metal",
        entry_name="rmsnorm_gated_bwd",
        compiler_fn=_compile,
        mlx_body=_MLX_RMSNORM_BWD_BODY,
    )


def _run_mlx_rmsnorm_fwd_raw(
    x_2d: Any,
    z_2d: Any | None,
    weight: Any | None,
    *,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
) -> tuple[Any, Any]:
    cfg = get_config()
    orig_dtype = x_2d.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "rmsnorm_gated")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    rows, cols = int(x_2d.shape[0]), int(x_2d.shape[1])
    num_groups = cols // group_size

    kernel, cache_hit = _get_rmsnorm_fwd_kernel(effective_tier, io_dtype, norm_before_gate)
    record_dispatch(
        op_name="rmsnorm_gated",
        pass_kind="fwd",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )

    if rows == 0 or cols == 0:
        return (
            mx.zeros((rows, cols), dtype=orig_dtype),
            mx.zeros((rows, max(num_groups, 1)), dtype=mx.float32),
        )

    eps_bits = _f32_to_u32_bits(eps)
    params = mx.array(
        [
            rows,
            cols,
            group_size,
            eps_bits,
            1 if z_2d is not None else 0,
            1 if weight is not None else 0,
        ],
        dtype=mx.uint32,
    )

    dummy_io = mx.zeros((1,), dtype=kernel_dtype)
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

    grid = (num_groups * _RMSNORM_TG_SIZE, rows, 1)
    tg = (_RMSNORM_TG_SIZE, 1, 1)

    raw_out, rstd = kernel(
        inputs=[x_k, z_k, w_k, params],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, cols), (rows, num_groups)],
        output_dtypes=[kernel_dtype, mx.float32],
    )
    out_2d = _from_kernel_io(raw_out, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
    if cfg.check_faults:
        _check_mlx_finite((out_2d,), "rmsnorm_gated")
    return out_2d, rstd


def _run_mlx_rmsnorm_bwd_raw(
    x_2d: Any,
    z_2d: Any | None,
    weight: Any | None,
    dout_2d: Any,
    rstd: Any,
    *,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
) -> tuple[Any, Any | None, Any | None]:
    cfg = get_config()
    orig_dtype = x_2d.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "rmsnorm_gated")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    rows, cols = int(x_2d.shape[0]), int(x_2d.shape[1])
    num_groups = cols // group_size
    has_z = z_2d is not None
    has_weight = weight is not None

    kernel, cache_hit = _get_rmsnorm_bwd_kernel(effective_tier, io_dtype, norm_before_gate)
    record_dispatch(
        op_name="rmsnorm_gated",
        pass_kind="bwd",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )

    if rows == 0 or cols == 0:
        dx_z = mx.zeros_like(x_2d)
        dz_z = mx.zeros_like(z_2d) if z_2d is not None else None
        dw_z = mx.zeros_like(weight) if weight is not None else None
        return dx_z, dz_z, dw_z

    row_tiles = max(1, _ceil_div(rows, _RMSNORM_BWD_ROWS_PER_TILE))
    eps_bits = _f32_to_u32_bits(eps)
    params = mx.array(
        [
            rows,
            cols,
            group_size,
            eps_bits,
            1 if has_z else 0,
            1 if has_weight else 0,
        ],
        dtype=mx.uint32,
    )

    dummy_io = mx.zeros((1,), dtype=kernel_dtype)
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

    dz_shape = (rows, cols) if has_z else (1,)
    dw_shape = (row_tiles, cols) if has_weight else (1,)
    grid = (num_groups * _RMSNORM_TG_SIZE, row_tiles, 1)
    tg = (_RMSNORM_TG_SIZE, 1, 1)

    raw_dx, raw_dz, dw_partial = kernel(
        inputs=[x_k, z_k, w_k, dout_k, mx.contiguous(rstd), params],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, cols), dz_shape, dw_shape],
        output_dtypes=[kernel_dtype, kernel_dtype, mx.float32],
    )
    dx_2d = _from_kernel_io(raw_dx, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
    dz_2d = (
        _from_kernel_io(raw_dz, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16) if has_z else None
    )
    dw = mx.sum(dw_partial, axis=0).astype(weight.dtype) if weight is not None else None

    if cfg.check_faults:
        _check_mlx_finite((dx_2d, dz_2d, dw), "rmsnorm_gated_bwd")

    return dx_2d, dz_2d, dw


def mlx_rmsnorm_gated(
    x: Any,
    z: Any | None = None,
    weight: Any | None = None,
    *,
    eps: float = 1e-5,
    group_size: int | None = None,
    norm_before_gate: bool = True,
) -> Any:
    """Dispatch fused RMSNormGated on MLX with @mx.custom_function + .vjp."""
    orig_shape = tuple(int(d) for d in x.shape)
    cols = orig_shape[-1]
    rows = math.prod(orig_shape[:-1]) if len(orig_shape) > 1 else 1
    eff_group_size = cols if group_size is None else int(group_size)

    x_2d = x.reshape(rows, cols)
    z_2d = z.reshape(rows, cols) if z is not None else None
    has_z = z_2d is not None
    has_weight = weight is not None

    def _norm_fn_impl(*primals: Any) -> Any:
        x_in = primals[0]
        idx = 1
        z_in = primals[idx] if has_z else None
        if has_z:
            idx += 1
        w_in = primals[idx] if has_weight else None
        out_2d, rstd = _run_mlx_rmsnorm_fwd_raw(
            x_in,
            z_in,
            w_in,
            eps=eps,
            group_size=eff_group_size,
            norm_before_gate=norm_before_gate,
        )
        return out_2d, mx.stop_gradient(rstd)

    def _norm_fn_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        if isinstance(primals, (tuple, list)):
            x_in = primals[0]
            idx = 1
            z_in = primals[idx] if has_z else None
            if has_z:
                idx += 1
            w_in = primals[idx] if has_weight else None
        else:
            x_in = primals
            z_in = None
            w_in = None

        c_out = cotangents[0] if isinstance(cotangents, (tuple, list)) else cotangents
        o_out, rstd = outputs
        dout_2d = c_out if c_out is not None else mx.zeros_like(o_out)

        dx_2d, dz_2d, dw = _run_mlx_rmsnorm_bwd_raw(
            x_in,
            z_in,
            w_in,
            dout_2d,
            rstd,
            eps=eps,
            group_size=eff_group_size,
            norm_before_gate=norm_before_gate,
        )
        if not isinstance(primals, (tuple, list)):
            return dx_2d
        grads: list[Any] = [dx_2d]
        if has_z:
            grads.append(dz_2d)
        if has_weight:
            grads.append(dw)
        return tuple(grads)

    _norm_fn: Any = mx.custom_function(_norm_fn_impl)
    _norm_fn.vjp(_norm_fn_vjp)

    norm_args: list[Any] = [x_2d]
    if z_2d is not None:
        norm_args.append(z_2d)
    if weight is not None:
        norm_args.append(weight)

    out_2d, _rstd = _norm_fn(*norm_args)
    return out_2d.reshape(orig_shape)


# =============================================================================
# 3. Mamba-2 Chunked SSD & Decode Step
# =============================================================================


def _resolve_ckpt_mode(
    checkpoint_policy: CheckpointPolicy | None,
    d_contract: int,
    disable_state_quant: bool,
) -> tuple[str, int, int]:
    if (
        checkpoint_policy is not None
        and checkpoint_policy.quant_mode == "int8_sym_g64"
        and not disable_state_quant
        and d_contract >= 64
        and d_contract % 64 == 0
    ):
        return (
            "int8_sym_g64",
            int(checkpoint_policy.anchor_every_n_chunks),
            int(checkpoint_policy.seed) & 0xFFFFFFFF,
        )
    return "none", 8, 0


def _process_mlx_mamba2_dt(
    dt_pad: Any,
    dt_bias_f32: Any | None,
    *,
    nheads: int,
    seq_len: int,
    t_pad: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    valid: Any | None = None,
) -> Any:
    """Apply dt_bias, softplus, dt_limit clamp, and zero padded tokens (fp32).

    ``valid`` (bool ``(1, t_pad, 1)``) marks the real tokens of a packed varlen layout;
    by default they are the first ``seq_len``.
    """
    dt_f32 = dt_pad.astype(mx.float32)
    if dt_bias_f32 is not None:
        dt_f32 = dt_f32 + dt_bias_f32.reshape(1, 1, nheads)
    if dt_softplus:
        dt_f32 = _mlx_softplus_f32(dt_f32)
    dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])
    if math.isfinite(dt_min):
        dt_f32 = mx.maximum(dt_f32, dt_min)
    if math.isfinite(dt_max):
        dt_f32 = mx.minimum(dt_f32, dt_max)
    if valid is not None:
        dt_f32 = mx.where(valid, dt_f32, 0.0)
    elif seq_len < t_pad:
        valid_mask = (mx.arange(t_pad) < seq_len).reshape(1, t_pad, 1)
        dt_f32 = mx.where(valid_mask, dt_f32, 0.0)
    return dt_f32


def _compute_mlx_mamba2_chunk_terms(
    x_pad: Any,
    dt_pad: Any,
    A_f32: Any,
    B_pad: Any,
    C_pad: Any,
    dt_bias_f32: Any | None,
    *,
    seq_len: int,
    t_pad: int,
    num_chunks: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    exact_fp32: bool = False,
    valid: Any | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Chunk-parallel SSD terms as batched fp32 native matmuls (dense inputs only).

    Heads are kept as ``(G, heads_per_group)`` so B/C broadcast without repeats.
    Returns ``(y_intra, dS, chunk_decay, exp_gamma, C_g)`` with shapes
    ``(b, nc, G, hpg, 64, P)``, ``(b, nc, H, P, N)``, ``(b, nc, H)``,
    ``(b, nc, G, hpg, 64, 1)``, ``(b, nc, G, 1, 64, N)``.
    """
    bsz, _tp, nheads, head_dim = (int(d) for d in x_pad.shape)
    ngroups, d_state = int(B_pad.shape[2]), int(B_pad.shape[3])
    hpg = nheads // ngroups
    nc = num_chunks

    dt_f32 = _process_mlx_mamba2_dt(
        dt_pad,
        dt_bias_f32,
        nheads=nheads,
        seq_len=seq_len,
        t_pad=t_pad,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        valid=valid,
    )
    # (b, nc, G, hpg, 64, P)
    x_c = mx.transpose(
        x_pad.astype(mx.float32).reshape(bsz, nc, 64, ngroups, hpg, head_dim),
        (0, 1, 3, 4, 2, 5),
    )
    # (b, nc, G, hpg, 64)
    dt_c = mx.transpose(dt_f32.reshape(bsz, nc, 64, ngroups, hpg), (0, 1, 3, 4, 2))
    # (b, nc, G, 1, 64, N)
    B_g = mx.expand_dims(
        mx.transpose(
            B_pad.astype(mx.float32).reshape(bsz, nc, 64, ngroups, d_state), (0, 1, 3, 2, 4)
        ),
        3,
    )
    C_g = mx.expand_dims(
        mx.transpose(
            C_pad.astype(mx.float32).reshape(bsz, nc, 64, ngroups, d_state), (0, 1, 3, 2, 4)
        ),
        3,
    )

    gamma = mx.cumsum(dt_c * A_f32.reshape(1, 1, ngroups, hpg, 1), axis=-1)
    gamma_end = gamma[..., -1:]
    idx = mx.arange(64)
    tril_mask = idx[:, None] >= idx[None, :]
    diff = mx.where(tril_mask, gamma[..., :, None] - gamma[..., None, :], 0.0)
    L_decay = mx.exp(mx.clip(diff, -88.0, 0.0)) * tril_mask.astype(mx.float32)

    xs = mx.expand_dims(dt_c, -1) * x_c
    CB = _mlx_matmul(C_g, mx.swapaxes(B_g, -1, -2), exact_fp32=exact_fp32)
    y_intra = _mlx_matmul(CB * L_decay, xs, exact_fp32=exact_fp32)

    decay_to_end = mx.exp(mx.clip(gamma_end - gamma, -88.0, 0.0))
    dS = _mlx_matmul(
        mx.swapaxes(mx.expand_dims(decay_to_end, -1) * xs, -1, -2), B_g, exact_fp32=exact_fp32
    )
    dS = mx.contiguous(dS.reshape(bsz, nc, nheads, head_dim, d_state))
    chunk_decay = mx.contiguous(
        mx.exp(mx.clip(gamma_end[..., 0], -88.0, 0.0)).reshape(bsz, nc, nheads)
    )
    exp_gamma = mx.expand_dims(mx.exp(mx.clip(gamma, -88.0, 0.0)), -1)
    return y_intra, dS, chunk_decay, exp_gamma, C_g


def _compute_mlx_mamba2_costate_terms(
    dt_pad: Any,
    A_f32: Any,
    C_pad: Any,
    dout_pad: Any,
    z_pad: Any | None,
    dt_bias_f32: Any | None,
    *,
    seq_len: int,
    t_pad: int,
    num_chunks: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    exact_fp32: bool = False,
    valid: Any | None = None,
) -> tuple[Any, Any]:
    """Per-chunk co-state deltas for the chunk-parallel backward scan.

    Returns ``dS`` ``(b, nc, H, P, N)`` with ``dS_c = (exp(gamma) * dy)^T @ C_c`` and the
    per-chunk decay ``(b, nc, H)``, where ``dy = dout * silu(z)``.
    """
    bsz, _tp, nheads, head_dim = (int(d) for d in dout_pad.shape)
    ngroups, d_state = int(C_pad.shape[2]), int(C_pad.shape[3])
    hpg = nheads // ngroups
    nc = num_chunks

    dt_f32 = _process_mlx_mamba2_dt(
        dt_pad,
        dt_bias_f32,
        nheads=nheads,
        seq_len=seq_len,
        t_pad=t_pad,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        valid=valid,
    )
    dy = dout_pad.astype(mx.float32)
    if z_pad is not None:
        z_f32 = z_pad.astype(mx.float32)
        dy = dy * (z_f32 * mx.sigmoid(z_f32))
    # (b, nc, G, hpg, 64, P)
    dy_c = mx.transpose(dy.reshape(bsz, nc, 64, ngroups, hpg, head_dim), (0, 1, 3, 4, 2, 5))
    dt_c = mx.transpose(dt_f32.reshape(bsz, nc, 64, ngroups, hpg), (0, 1, 3, 4, 2))
    C_g = mx.expand_dims(
        mx.transpose(
            C_pad.astype(mx.float32).reshape(bsz, nc, 64, ngroups, d_state), (0, 1, 3, 2, 4)
        ),
        3,
    )
    gamma = mx.cumsum(dt_c * A_f32.reshape(1, 1, ngroups, hpg, 1), axis=-1)
    w = mx.expand_dims(mx.exp(mx.clip(gamma, -88.0, 0.0)), -1) * dy_c
    dS = _mlx_matmul(mx.swapaxes(w, -1, -2), C_g, exact_fp32=exact_fp32)
    dS = mx.contiguous(dS.reshape(bsz, nc, nheads, head_dim, d_state))
    dec = mx.contiguous(mx.exp(mx.clip(gamma[..., -1], -88.0, 0.0)).reshape(bsz, nc, nheads))
    return dS, dec


def _use_full_fp32_tensor_ops(orig_dtype: Any) -> bool:
    """Tensor ops run in TF32 (``relaxed_precision``) unless fp32 inputs ask for "highest"."""
    return orig_dtype == mx.float32 and get_config().fp32_matmul_precision == "highest"


def _decode_mlx_mamba2_ckpt(
    ckpt_st: Any,
    ckpt_sc: Any,
    ckpt_an: Any,
    *,
    quant_mode: str,
    anchor_every: int,
    orig_dtype: Any,
    bitcast_bf16: bool,
) -> Any:
    """Decode chunk-start state checkpoints ``S_{c-1}`` to fp32 ``(b, nc, H, P, N)``."""
    if quant_mode != "int8_sym_g64":
        return _from_kernel_io(ckpt_st, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16).astype(
            mx.float32
        )
    nc = int(ckpt_st.shape[1])
    safe_anchor = anchor_every if anchor_every > 0 else 8
    deq = ckpt_st.astype(mx.float32) * mx.repeat(ckpt_sc.astype(mx.float32), 64, axis=-1)
    chunk_idx = mx.arange(nc)
    anchors = mx.take(ckpt_an, chunk_idx // safe_anchor, axis=1)
    is_anchor = ((chunk_idx % safe_anchor) == 0).reshape(1, nc, 1, 1, 1)
    return mx.where(is_anchor, anchors, deq)


_MLX_MAMBA2_TC_BWD_BODY = """
threadgroup float _tc_tile[64 * 64];
threadgroup float _tc_vec[8 * 64 + HEAD_DIM + 1];
ma_tc::mamba2_tc_bwd_impl<{relaxed}, {has_z}>(
    x, dt_eff, A, Bm, Cm, D, z, dout, gy, S0, dh, params,
    dx, dz, ddt_eff, dA_part, dD_part, dB, dC, dxs, ypre,
    threadgroup_position_in_grid, thread_index_in_threadgroup, _tc_tile, _tc_vec);
"""

# Dense MLX backward on Metal 4 tensor ops (mamba2_ssd_tc.metal) instead of the
# mamba2_recompute_bwd kernel. Enabled on TIER_M5, whose matrix units run it in TF32.
_MLX_MAMBA2_TC_BWD_TIERS: frozenset[str] = frozenset({"TIER_M5"})


def _mlx_mamba2_dt_fwd_and_grad_scale(
    dt_pad: Any,
    dt_bias_f32: Any | None,
    valid: Any,
    *,
    nheads: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
) -> tuple[Any, Any]:
    """Return fp32 ``(dt_eff, d dt_eff / d dt_raw)`` matching ``_mamba2_eval_dt``."""
    raw = dt_pad.astype(mx.float32)
    if dt_bias_f32 is not None:
        raw = raw + dt_bias_f32.reshape(1, 1, nheads)
    sp = _mlx_softplus_f32(raw) if dt_softplus else raw
    dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])
    dt_eff = sp
    if math.isfinite(dt_min):
        dt_eff = mx.maximum(dt_eff, dt_min)
    if math.isfinite(dt_max):
        dt_eff = mx.minimum(dt_eff, dt_max)
    dt_eff = mx.where(valid, dt_eff, 0.0)
    scale = mx.where((sp >= dt_min) & (sp <= dt_max) & valid, 1.0, 0.0)
    if dt_softplus:
        scale = scale * mx.where(raw > 20.0, 1.0, mx.sigmoid(raw))
    return dt_eff, scale


def _run_mlx_mamba2_tc_bwd(
    x_pad: Any,
    dt_pad: Any,
    A_f32: Any,
    B_pad: Any,
    C_pad: Any,
    D_f32: Any,
    z_pad: Any | None,
    dt_bias_f32: Any | None,
    dout_pad: Any,
    s0: Any,
    dh_end: Any,
    *,
    seq_len: int,
    d_mode: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    relaxed: bool,
    effective_tier: str,
    io_dtype: IODtypeName,
    requested_tier: str,
    valid: Any | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any | None, Any]:
    """Tensor-op Mamba-2 backward.

    Returns ``(dx, ddt, dA, dB, dC, dD, dz, ddt_bias)``; ``dx`` / ``dz`` come back in the
    IO dtype, the rest in fp32. ``s0`` holds the chunk-start states ``(b, nc, H, P, N)``
    in the IO dtype or fp32.
    """
    bsz, t_pad, nheads, head_dim = (int(d) for d in x_pad.shape)
    ngroups, d_state = int(B_pad.shape[2]), int(B_pad.shape[3])
    nc = t_pad // 64
    io = x_pad.dtype
    if valid is None:
        valid = (mx.arange(t_pad) < seq_len).reshape(1, t_pad, 1)
    dt_eff, dt_scale = _mlx_mamba2_dt_fwd_and_grad_scale(
        dt_pad,
        dt_bias_f32,
        valid,
        nheads=nheads,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )
    has_z = z_pad is not None
    if z_pad is not None:
        z_f32 = z_pad.astype(mx.float32)
        gy = dout_pad.astype(mx.float32) * (z_f32 * mx.sigmoid(z_f32))
        z_k = z_pad
    else:
        gy = dout_pad
        z_k = mx.zeros((1,), dtype=io)
    d_k = D_f32 if d_mode != 0 else mx.zeros((1,), dtype=mx.float32)

    kernel, cache_hit = _get_mlx_mamba2_kernel(
        f"tc_bwd_r{int(relaxed)}_z{int(has_z)}",
        f"mamba2_tc_bwd_r{int(relaxed)}_z{int(has_z)}",
        _MLX_MAMBA2_TC_BWD_BODY.format(
            relaxed="true" if relaxed else "false", has_z="true" if has_z else "false"
        ),
        ["x", "dt_eff", "A", "Bm", "Cm", "D", "z", "dout", "gy", "S0", "dh", "params"],
        ["dx", "dz", "ddt_eff", "dA_part", "dD_part", "dB", "dC", "dxs", "ypre"],
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
        d_state=d_state,
        state_quant_mode="none",
        has_varlen=False,
        shader_file="mamba2_ssd_tc.metal",
    )
    record_dispatch(
        op_name="mamba2_ssd",
        pass_kind="bwd",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="tensor_ops",
        cache_hit=cache_hit,
    )
    params = mx.array([bsz, t_pad, nc, nheads, ngroups, d_mode], dtype=mx.uint32)
    tok_p = (bsz, t_pad, nheads, head_dim)
    tok_n = (bsz, t_pad, ngroups, d_state)
    dD_shape = (
        (bsz, nc, nheads) if d_mode == 1 else ((bsz, nc, nheads, head_dim) if d_mode == 2 else (1,))
    )
    dx, dz, ddt_eff, dA_part, dD_part, dB, dC, _dxs, _ypre = kernel(
        inputs=[x_pad, dt_eff, A_f32, B_pad, C_pad, d_k, z_k, dout_pad, gy, s0, dh_end, params],
        grid=(nc * 128, ngroups, bsz),
        threadgroup=(128, 1, 1),
        output_shapes=[
            tok_p,
            tok_p if has_z else (1,),
            (bsz, t_pad, nheads),
            (bsz, nc, nheads),
            dD_shape,
            tok_n,
            tok_n,
            tok_p,
            tok_p if has_z else (1,),
        ],
        output_dtypes=[io, io] + [mx.float32] * 7,
    )

    ddt = ddt_eff * dt_scale
    ddt_bias = mx.sum(ddt, axis=(0, 1))
    dA = mx.sum(dA_part, axis=(0, 1))
    dD = mx.sum(dD_part, axis=(0, 1)) if d_mode != 0 else mx.zeros((1,), dtype=mx.float32)
    # New arrays, so the returned gradients do not keep the dxs / ypre scratch outputs
    # (kernel siblings) alive.
    return dx * 1, ddt, dA, dB * 1.0, dC * 1.0, dD, (dz * 1 if has_z else None), ddt_bias


# Optional cap on the fp32 intermediates of the chunk-parallel Mamba-2 path (chunk
# terms, scans, tensor-op backward scratch): with a budget they are produced and consumed
# block by block of chunks, each block waiting on the previous one. ``None`` (default)
# runs all chunks as one block, which is fastest; ``chunk_block_mb`` sets a budget for
# both this and the DeltaNet kernels. Blocks trade speed for memory because
# they leave the GPU underfilled (the tensor-op backward runs one threadgroup per chunk
# and group): at 32K tokens a 1 GiB budget cut the fwd+bwd peak by ~40% for ~1.2x the
# time, 128 MiB by ~55% for ~4x.
_MLX_MAMBA2_BLOCK_BYTES: int | None = None


def _mlx_after(arrays: list[Any], deps: list[Any]) -> list[Any]:
    """``arrays`` made to wait on ``deps`` (``mx.depends``; a no-op on MLX without it)."""
    depends = getattr(mx, "depends", None)
    if depends is None or not deps:
        return arrays
    return list(depends(arrays, deps))


def _mlx_mamba2_blocks(nc: int, per_chunk: int, align: int) -> list[tuple[int, int]]:
    budget = _mlx_chunk_block_bytes(_MLX_MAMBA2_BLOCK_BYTES)
    nb = nc if budget is None else max(1, budget // max(per_chunk, 1))
    if align > 1:
        nb = max(align, (nb // align) * align)
    nb = min(nc, nb)
    return [(c0, min(nc, c0 + nb)) for c0 in range(0, nc, nb)]


def _run_mlx_mamba2_chunk_fwd(
    x_p: Any,
    dt_p: Any,
    A_f32: Any,
    B_p: Any,
    C_p: Any,
    D_f32: Any,
    z_p: Any | None,
    dtb_f32: Any | None,
    init_k: Any | None,
    valid: Any,
    *,
    seq_chunks: Any | None,
    d_mode: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    exact_fp32: bool,
    quant_mode: str,
    anchor_every: int,
    seed: int,
    kernel_dtype: Any,
    orig_dtype: Any,
    effective_tier: str,
    io_dtype: IODtypeName,
    requested_tier: str,
) -> tuple[Any, Any, Any, Any, Any]:
    """Blocked chunk-parallel Mamba-2 forward on padded (or packed varlen) inputs.

    ``valid`` (bool ``(1, t_pad, 1)``) marks real tokens; ``init_k`` is the initial state
    in the kernel IO dtype or ``None``. With ``seq_chunks`` (``b = 1`` packed batch, see
    ``_mlx_varlen_chunk_layout``) states are per sequence. Returns ``(y, state, ckpt_state,
    ckpt_scales, ckpt_anchors)``: ``y`` in ``orig_dtype``, the final state fp32.
    """
    bsz, t_pad, nheads, head_dim = (int(d) for d in x_p.shape)
    ngroups, d_state = int(B_p.shape[2]), int(B_p.shape[3])
    hpg = nheads // ngroups
    nc = t_pad // 64
    f32 = mx.float32
    nseq = int(seq_chunks.shape[0]) - 2 if seq_chunks is not None else 0
    lanes = nseq if seq_chunks is not None else bsz
    seq_k = seq_chunks if seq_chunks is not None else mx.zeros((1,), dtype=mx.int32)
    int8 = quant_mode == "int8_sym_g64"
    safe_anchor = anchor_every if anchor_every > 0 else 8

    kernel, cache_hit = _get_mlx_mamba2_kernel(
        "state_scan",
        "mamba2_chunk_state_scan",
        _MLX_MAMBA2_STATE_SCAN_BODY,
        ["dh", "dec", "init_state", "carry_in", "seq_chunks", "params"],
        ["s_prev", "carry_out", "ckpt_state", "ckpt_scales", "ckpt_anchors"],
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
        d_state=d_state,
        state_quant_mode=quant_mode,
        has_varlen=False,
    )
    record_dispatch(
        op_name="mamba2_ssd",
        pass_kind="state_scan",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="chunk_parallel",
        cache_hit=cache_hit,
    )
    st_full = (bsz, nc, nheads, head_dim, d_state)
    if int8:
        ck_bytes = (
            math.prod(st_full)
            + math.prod(st_full) // 64 * 2
            + bsz * _ceil_div(nc, safe_anchor) * nheads * head_dim * d_state * 4
        )
    else:
        ck_bytes = math.prod(st_full) * (4 if io_dtype == "fp32" else 2)
    get_memory_ledger().update_training_checkpoints(ck_bytes)

    pn = head_dim * d_state
    per_chunk = 4 * bsz * (3 * nheads * pn + 6 * nheads * 64 * head_dim + 3 * nheads * 4096)
    scan_rows = 1 if d_state >= 128 else max(1, 128 // d_state)
    zero = mx.zeros((1,), dtype=f32)
    dummy_io = mx.zeros((1,), dtype=kernel_dtype)
    carry: Any | None = None
    ys: list[Any] = []
    cks: list[tuple[Any, Any, Any]] = []
    for c0, c1 in _mlx_mamba2_blocks(nc, per_chunk, safe_anchor if int8 else 1):
        nbk = c1 - c0
        t0, t1 = c0 * 64, c1 * 64
        parts = [x_p[:, t0:t1], dt_p[:, t0:t1], B_p[:, t0:t1], C_p[:, t0:t1]]
        if z_p is not None:
            parts.append(z_p[:, t0:t1])
        parts = _mlx_after(parts, [carry] if carry is not None else [])
        x_b, dt_b, B_b, C_b = parts[:4]
        z_b = parts[4] if z_p is not None else None
        y_intra, dS, chunk_decay, exp_gamma, C_g = _compute_mlx_mamba2_chunk_terms(
            x_b,
            dt_b,
            A_f32,
            B_b,
            C_b,
            dtb_f32,
            seq_len=nbk * 64,
            t_pad=nbk * 64,
            num_chunks=nbk,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            exact_fp32=exact_fp32,
            valid=valid[:, t0:t1],
        )
        blk = (bsz, nbk, nheads, head_dim, d_state)
        if int8:
            sc_shape: tuple[int, ...] = (bsz, nbk, nheads, head_dim, d_state // 64)
            an_shape: tuple[int, ...] = (
                bsz,
                _ceil_div(nbk, safe_anchor),
                nheads,
                head_dim,
                d_state,
            )
            st_dt = mx.int8
        else:
            sc_shape, an_shape, st_dt = (1,), (1,), kernel_dtype
        s_prev, carry, ck_st, ck_sc, ck_an = kernel(
            inputs=[
                dS,
                chunk_decay,
                init_k if init_k is not None else dummy_io,
                carry if carry is not None else zero,
                seq_k,
                mx.array(
                    [
                        bsz,
                        nbk,
                        nheads,
                        1 if init_k is not None else 0,
                        0,
                        anchor_every,
                        seed,
                        nseq,
                        c0,
                    ],
                    dtype=mx.uint32,
                ),
            ],
            grid=(_ceil_div(head_dim, scan_rows) * 128, nheads, lanes),
            threadgroup=(128, 1, 1),
            output_shapes=[blk, (lanes, nheads, head_dim, d_state), blk, sc_shape, an_shape],
            output_dtypes=[f32, f32, st_dt, mx.float16, f32],
        )
        S_g = s_prev.reshape(bsz, nbk, ngroups, hpg, head_dim, d_state)
        y_c = y_intra + exp_gamma * _mlx_matmul(
            C_g, mx.swapaxes(S_g, -1, -2), exact_fp32=exact_fp32
        )
        y = mx.transpose(y_c, (0, 1, 4, 2, 3, 5)).reshape(bsz, nbk * 64, nheads, head_dim)
        if d_mode != 0:
            y = y + D_f32.reshape(1, 1, nheads, 1 if d_mode == 1 else head_dim) * x_b.astype(f32)
        if z_b is not None:
            z_f32 = z_b.astype(f32)
            y = y * (z_f32 * mx.sigmoid(z_f32))
        ys.append(y.astype(orig_dtype))
        cks.append((ck_st, ck_sc, ck_an))

    def cat(parts: list[Any]) -> Any:
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)

    ckpt_st = cat([c[0] for c in cks])
    ckpt_sc = cat([c[1] for c in cks]) if int8 else cks[0][1]
    ckpt_an = cat([c[2] for c in cks]) if int8 else cks[0][2]
    return cat(ys), carry, ckpt_st, ckpt_sc, ckpt_an


def _run_mlx_mamba2_chunk_bwd(
    x_p: Any,
    dt_p: Any,
    A_f32: Any,
    B_p: Any,
    C_p: Any,
    D_f32: Any,
    z_p: Any | None,
    dtb_f32: Any | None,
    dout_p: Any,
    dfin_k: Any | None,
    s0_block: Any,
    valid: Any,
    *,
    seq_chunks: Any | None,
    d_mode: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    exact_fp32: bool,
    relaxed: bool,
    align: int,
    effective_tier: str,
    io_dtype: IODtypeName,
    quant_mode: str,
    requested_tier: str,
) -> tuple[Any, Any, Any, Any, Any, Any, Any | None, Any, Any]:
    """Blocked chunk-parallel Mamba-2 backward (co-state scan + tensor-op gradients).

    Walks blocks of chunks in reverse: co-state terms and scan of the block, then its
    gradients, before the previous block starts. ``s0_block(c0, c1)`` returns the
    chunk-start states of chunks ``[c0, c1)``. Returns ``(dx, ddt, dA, dB, dC, dD, dz,
    ddt_bias, dinit)`` on the padded length; ``dinit`` is the fp32 co-state at the start
    (per sequence with ``seq_chunks``).
    """
    bsz, t_pad, nheads, head_dim = (int(d) for d in x_p.shape)
    d_state = int(B_p.shape[3])
    nc = t_pad // 64
    f32 = mx.float32
    nseq = int(seq_chunks.shape[0]) - 2 if seq_chunks is not None else 0
    lanes = nseq if seq_chunks is not None else bsz
    seq_k = seq_chunks if seq_chunks is not None else mx.zeros((1,), dtype=mx.int32)
    cs_kernel, cs_hit = _get_mlx_mamba2_kernel(
        "costate_scan",
        "mamba2_chunk_costate_scan",
        _MLX_MAMBA2_COSTATE_SCAN_BODY,
        ["ds", "dec", "dfinal_state", "carry_in", "seq_chunks", "params"],
        ["dh_chunk_end", "carry_out"],
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
        d_state=d_state,
        state_quant_mode=quant_mode,
        has_varlen=False,
    )
    record_dispatch(
        op_name="mamba2_ssd",
        pass_kind="bwd_dh_scan",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="chunk_parallel",
        cache_hit=cs_hit,
    )
    pn = head_dim * d_state
    per_chunk = 4 * bsz * (4 * nheads * pn + 8 * nheads * 64 * head_dim + 2 * nheads * 4096)
    zero = mx.zeros((1,), dtype=f32)
    carry: Any | None = None
    dep: list[Any] = []
    blocks: list[tuple[Any, ...]] = []
    dA = dD = ddtb = None
    for c0, c1 in reversed(_mlx_mamba2_blocks(nc, per_chunk, align)):
        nbk = c1 - c0
        t0, t1 = c0 * 64, c1 * 64
        parts = [x_p[:, t0:t1], dt_p[:, t0:t1], B_p[:, t0:t1], C_p[:, t0:t1], dout_p[:, t0:t1]]
        if z_p is not None:
            parts.append(z_p[:, t0:t1])
        parts = _mlx_after(parts, dep)
        x_b, dt_b, B_b, C_b, do_b = parts[:5]
        z_b = parts[5] if z_p is not None else None
        v_b = valid[:, t0:t1]
        ds_b, dec_b = _compute_mlx_mamba2_costate_terms(
            dt_b,
            A_f32,
            C_b,
            do_b,
            z_b,
            dtb_f32,
            seq_len=nbk * 64,
            t_pad=nbk * 64,
            num_chunks=nbk,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            exact_fp32=exact_fp32,
            valid=v_b,
        )
        dh_b, carry = cs_kernel(
            inputs=[
                ds_b,
                dec_b,
                dfin_k if dfin_k is not None else zero,
                carry if carry is not None else zero,
                seq_k,
                mx.array(
                    [bsz, nbk, nheads, 0, int(dfin_k is not None), nseq, c0, nc],
                    dtype=mx.uint32,
                ),
            ],
            grid=(_ceil_div(pn, 256) * 256, nheads, lanes),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (bsz, nbk, nheads, head_dim, d_state),
                (lanes, nheads, head_dim, d_state),
            ],
            output_dtypes=[f32, f32],
        )
        dx, ddt, dA_b, dB, dC, dD_b, dz, ddtb_b = _run_mlx_mamba2_tc_bwd(
            x_b,
            dt_b,
            A_f32,
            B_b,
            C_b,
            D_f32,
            z_b,
            dtb_f32,
            do_b,
            s0_block(c0, c1),
            dh_b,
            seq_len=nbk * 64,
            d_mode=d_mode,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            relaxed=relaxed,
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            requested_tier=requested_tier,
            valid=v_b,
        )
        blocks.append((dx, ddt, dB, dC, dz))
        dA = dA_b if dA is None else dA + dA_b
        dD = dD_b if dD is None else dD + dD_b
        ddtb = ddtb_b if ddtb is None else ddtb + ddtb_b
        dep = [ddt]

    def cat(i: int) -> Any:
        if blocks[0][i] is None:
            return None
        parts = [blk[i] for blk in blocks[::-1]]
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)

    return cat(0), cat(1), dA, cat(2), cat(3), dD, cat(4), ddtb, carry


def _compute_mlx_mamba2_y_diag(
    x_pad: Any,
    dt_pad: Any,
    A_f32: Any,
    B_pad: Any,
    C_pad: Any,
    dt_bias_f32: Any | None,
    *,
    seq_len: int,
    t_pad: int,
    num_chunks: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    exact_fp32: bool = False,
) -> Any:
    bsz, _tp, nheads, head_dim = (int(d) for d in x_pad.shape)
    ngroups, d_state = int(B_pad.shape[2]), int(B_pad.shape[3])
    heads_per_group = nheads // ngroups

    dt_f32 = _process_mlx_mamba2_dt(
        dt_pad,
        dt_bias_f32,
        nheads=nheads,
        seq_len=seq_len,
        t_pad=t_pad,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )

    x_c = mx.transpose(
        x_pad.astype(mx.float32).reshape(bsz, num_chunks, 64, nheads, head_dim),
        (0, 1, 3, 2, 4),
    )
    dt_c = mx.transpose(dt_f32.reshape(bsz, num_chunks, 64, nheads), (0, 1, 3, 2))
    B_c = mx.transpose(
        B_pad.astype(mx.float32).reshape(bsz, num_chunks, 64, ngroups, d_state),
        (0, 1, 3, 2, 4),
    )
    C_c = mx.transpose(
        C_pad.astype(mx.float32).reshape(bsz, num_chunks, 64, ngroups, d_state),
        (0, 1, 3, 2, 4),
    )

    CB = _mlx_matmul(C_c, mx.swapaxes(B_c, -1, -2), exact_fp32=exact_fp32)
    if heads_per_group > 1:
        CB = mx.repeat(CB, heads_per_group, axis=2)

    gamma = mx.cumsum(dt_c * A_f32.reshape(1, 1, nheads, 1), axis=-1)
    idx = mx.arange(64)
    tril_mask = idx[:, None] >= idx[None, :]
    diff = mx.where(tril_mask, gamma[..., :, None] - gamma[..., None, :], 0.0)
    L_decay = mx.exp(mx.clip(diff, -88.0, 0.0)) * tril_mask.astype(mx.float32)

    y_intra = _mlx_matmul(CB * L_decay, mx.expand_dims(dt_c, -1) * x_c, exact_fp32=exact_fp32)
    return mx.contiguous(
        mx.transpose(y_intra, (0, 1, 3, 2, 4)).reshape(bsz, t_pad, nheads, head_dim)
    )


def _get_mlx_mamba2_kernel(
    pass_kind: str,
    entry_name: str,
    body: str,
    input_names: list[str],
    output_names: list[str],
    *,
    effective_tier: str,
    io_dtype: IODtypeName,
    head_dim: int,
    d_state: int,
    state_quant_mode: str,
    has_varlen: bool,
    shader_file: str = "mamba2_ssd.metal",
) -> tuple[Any, bool]:
    key = SpecializationKey(
        framework="mlx",
        op_name="mamba2_ssd",
        pass_kind=pass_kind,
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
        d_state=d_state,
        chunk_size=64,
        state_quant_mode=state_quant_mode,
        has_varlen=has_varlen,
    )

    def _compile(header_src: str, body_src: str) -> Any:
        kname = (
            f"ma_{entry_name}_{effective_tier.lower()}_{io_dtype}"
            f"_p{head_dim}_n{d_state}_q{state_quant_mode}_v{int(has_varlen)}"
        )
        return mx.fast.metal_kernel(
            name=kname,
            input_names=input_names,
            output_names=output_names,
            source=body_src,
            header=header_src,
            ensure_row_contiguous=True,
        )

    return get_or_compile_shader(
        key,
        shader_file=shader_file,
        entry_name=entry_name,
        compiler_fn=_compile,
        mlx_body=body,
    )


def mlx_mamba2_ssd(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    initial_state: Any | None = None,
    return_final_state: bool = False,
    chunk_size: int = 64,
    cu_seqlens: Any | None = None,
    seq_idx: Any | None = None,
    checkpoint_policy: CheckpointPolicy | None = None,
) -> Any:
    """Dispatch Mamba-2 Chunked SSD on MLX with @mx.custom_function + .vjp."""
    del chunk_size  # subdivided to hw_chunk_size = 64
    cfg = get_config()
    orig_dtype = x.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "mamba2_ssd")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    batch, seq_len, nheads, head_dim = (int(d) for d in x.shape)
    ngroups, d_state = int(B.shape[2]), int(B.shape[3])
    heads_per_group = nheads // ngroups
    has_varlen = cu_seqlens is not None or seq_idx is not None
    has_D = D is not None
    d_mode = 0 if D is None else (1 if int(D.ndim) == 1 else 2)
    has_z = z is not None
    has_dt_bias = dt_bias is not None
    has_init = initial_state is not None

    if batch == 0 or seq_len == 0:
        if cu_seqlens is not None and cfg.check_faults:
            _check_cu_seqlens_faults_mlx(cu_seqlens, seq_len, "mamba2_ssd")
        empty_out = mx.zeros_like(x)
        if return_final_state:
            sb = (
                int(initial_state.shape[0])
                if initial_state is not None
                else (max(int(cu_seqlens.shape[0]) - 1, 0) if cu_seqlens is not None else batch)
            )
            if initial_state is not None and seq_len == 0:
                pm0 = _compute_mlx_varlen_passthrough_mask(
                    cu_seqlens,
                    seq_idx,
                    seq_len=0,
                    state_batch=sb,
                    per_batch_state=False,
                )
                fin_e = (
                    _apply_mlx_state_passthrough(mx.zeros_like(initial_state), initial_state, pm0)
                    if has_varlen
                    else initial_state
                )
            else:
                fin_e = mx.zeros((sb, nheads, head_dim, d_state), dtype=orig_dtype)
            return empty_out, fin_e
        return empty_out

    pad_len = (64 - (seq_len % 64)) % 64
    t_pad = seq_len + pad_len
    num_chunks = t_pad // 64

    seq_id_arr, bndry_arr, num_state_seqs = _run_mlx_varlen_tile_map(
        cu_seqlens,
        seq_idx,
        batch=batch,
        seq_len=seq_len,
        t_pad=t_pad,
        num_chunks=num_chunks,
        init_state=initial_state,
        effective_tier=effective_tier,
        requested_tier=requested_tier,
        check_faults=cfg.check_faults,
        op_name="mamba2_ssd",
    )
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs
    per_batch_state = seq_idx is not None and initial_state is None
    passthrough_mask = _compute_mlx_varlen_passthrough_mask(
        cu_seqlens,
        seq_id_arr,
        seq_len=seq_len,
        state_batch=state_batch,
        per_batch_state=per_batch_state,
    )
    quant_mode, anchor_every, seed_u32 = _resolve_ckpt_mode(
        checkpoint_policy, d_state, cfg.disable_state_quant
    )
    use_fused = should_use_fused_tiles(head_dim, d_state, 64, cfg)
    dt_min_bits = _f32_to_u32_bits(dt_limit[0])
    dt_max_bits = _f32_to_u32_bits(dt_limit[1])

    def _pad_seq_4d(arr: Any) -> Any:
        if pad_len == 0:
            return arr
        return mx.pad(arr, [(0, 0), (0, pad_len), (0, 0), (0, 0)])

    def _pad_seq_3d(arr: Any) -> Any:
        if pad_len == 0:
            return arr
        return mx.pad(arr, [(0, 0), (0, pad_len), (0, 0)])

    num_seqs = int(cu_seqlens.shape[0]) - 1 if cu_seqlens is not None else 0
    # cu_seqlens batches on the chunk-parallel path: each sequence packed into whole
    # chunks (dt = 0 padding), per-sequence scans, and the tensor-op backward, which is
    # the only backward that reads the packed checkpoints.
    use_varlen_chunks = (
        cu_seqlens is not None
        and seq_idx is None
        and num_seqs > 0
        and (initial_state is None or int(initial_state.shape[0]) == num_seqs)
        and not bitcast_bf16
        and effective_tier in _MLX_MAMBA2_TC_BWD_TIERS
        and head_dim in (64, 128)
        and d_state in (64, 128)
    )
    vl = _mlx_varlen_chunk_layout(cu_seqlens, seq_len) if use_varlen_chunks else None

    def _f32_or_dummy(a: Any | None) -> Any:
        return mx.contiguous(a.astype(mx.float32)) if a is not None else mx.zeros((1,), mx.float32)

    def _ssd_fwd_varlen(
        x_in: Any,
        dt_in: Any,
        A_in: Any,
        B_in: Any,
        C_in: Any,
        D_in: Any | None,
        z_in: Any | None,
        dtb_in: Any | None,
        init_in: Any | None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        assert vl is not None
        tpv = int(vl["num_chunks"]) * 64
        src, ok = vl["src"], vl["src_ok"]
        x_p, dt_p, B_p, C_p = (_mlx_varlen_gather(a, src, ok) for a in (x_in, dt_in, B_in, C_in))
        z_p = _mlx_varlen_gather(z_in, src, ok) if z_in is not None else None
        A_f32, D_f32, dtb_f32 = (_f32_or_dummy(a) for a in (A_in, D_in, dtb_in))
        y, carry, ckpt_st, ckpt_sc, ckpt_an = _run_mlx_mamba2_chunk_fwd(
            x_p,
            dt_p,
            A_f32,
            B_p,
            C_p,
            D_f32,
            z_p,
            dtb_f32 if has_dt_bias else None,
            _to_kernel_io(init_in, bitcast_bf16=False, force_contiguous=True)
            if init_in is not None
            else None,
            ok.reshape(1, tpv, 1),
            seq_chunks=vl["seq_chunks"],
            d_mode=d_mode,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            exact_fp32=_use_exact_fp32_matmul(orig_dtype),
            quant_mode=quant_mode,
            anchor_every=anchor_every,
            seed=seed_u32,
            kernel_dtype=kernel_dtype,
            orig_dtype=orig_dtype,
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            requested_tier=requested_tier,
        )
        out = _mlx_varlen_gather(y, vl["pos"], vl["pos_ok"])
        fin = carry.astype(orig_dtype) if return_final_state else mx.zeros((1,), dtype=orig_dtype)
        if cfg.check_faults:
            _check_mlx_finite((out, fin) if return_final_state else (out,), "mamba2_ssd")
        return out, fin, ckpt_st, ckpt_sc, ckpt_an

    def _mlx_s0_block(
        ckpt_st: Any,
        ckpt_sc: Any,
        ckpt_an: Any,
        init_in: Any | None,
    ) -> Any:
        """``s0_block(c0, c1)``: chunk-start states of chunks ``[c0, c1)`` for the backward."""
        int8 = quant_mode == "int8_sym_g64"
        safe_anchor = anchor_every if anchor_every > 0 else 8

        def s0_block(c0: int, c1: int) -> Any:
            if not int8:
                return ckpt_st[:, c0:c1]
            s0 = _decode_mlx_mamba2_ckpt(
                ckpt_st[:, c0:c1],
                ckpt_sc[:, c0:c1],
                ckpt_an[:, c0 // safe_anchor : _ceil_div(c1, safe_anchor)],
                quant_mode=quant_mode,
                anchor_every=anchor_every,
                orig_dtype=orig_dtype,
                bitcast_bf16=False,
            )
            if vl is not None:
                # A sequence's first chunk starts from its exact initial state (the
                # forward did not round it), not from the int8 checkpoint.
                first = vl["chunk_first"][c0:c1].reshape(1, -1, 1, 1, 1)
                s_first = (
                    init_in.astype(mx.float32)[vl["chunk_seq"][c0:c1]][None]
                    if init_in is not None
                    else mx.zeros((1,), dtype=mx.float32)
                )
                s0 = mx.where(first, s_first, s0)
            return s0

        return s0_block

    def _ssd_bwd_chunk(
        x_p: Any,
        dt_p: Any,
        A_in: Any,
        B_p: Any,
        C_p: Any,
        D_in: Any | None,
        z_p: Any | None,
        dtb_in: Any | None,
        init_in: Any | None,
        dout_p: Any,
        dfin_in: Any | None,
        ckpt: tuple[Any, Any, Any],
        valid: Any,
    ) -> tuple[Any, ...]:
        """Blocked tensor-op backward on padded / packed inputs (padded-length grads)."""
        A_f32, D_f32, dtb_f32 = (_f32_or_dummy(a) for a in (A_in, D_in, dtb_in))
        has_df = return_final_state and dfin_in is not None
        safe_anchor = anchor_every if anchor_every > 0 else 8
        return _run_mlx_mamba2_chunk_bwd(
            x_p,
            dt_p,
            A_f32,
            B_p,
            C_p,
            D_f32,
            z_p,
            dtb_f32 if has_dt_bias else None,
            dout_p,
            _to_kernel_io(dfin_in, bitcast_bf16=False, force_contiguous=True) if has_df else None,
            _mlx_s0_block(*ckpt, init_in),
            valid,
            seq_chunks=vl["seq_chunks"] if vl is not None else None,
            d_mode=d_mode,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            exact_fp32=_use_exact_fp32_matmul(orig_dtype),
            relaxed=not _use_full_fp32_tensor_ops(orig_dtype),
            align=safe_anchor if quant_mode == "int8_sym_g64" else 1,
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            quant_mode=quant_mode,
            requested_tier=requested_tier,
        )

    def _ssd_grads(
        raw: tuple[Any, ...],
        unpack: Any,
        x_in: Any,
        dt_in: Any,
        A_in: Any,
        B_in: Any,
        C_in: Any,
        D_in: Any | None,
        z_in: Any | None,
        dtb_in: Any | None,
        init_in: Any | None,
    ) -> tuple[Any, ...]:
        dx_f, ddt_f, dA_f, dB_f, dC_f, dD_f, dz_f, ddtb_f, dinit_f = raw
        grads: list[Any] = [
            unpack(dx_f).astype(x_in.dtype),
            unpack(ddt_f).astype(dt_in.dtype),
            dA_f.astype(A_in.dtype),
            unpack(dB_f).astype(B_in.dtype),
            unpack(dC_f).astype(C_in.dtype),
        ]
        if D_in is not None:
            grads.append(dD_f.astype(D_in.dtype))
        if z_in is not None:
            assert dz_f is not None
            grads.append(unpack(dz_f).astype(z_in.dtype))
        if dtb_in is not None:
            grads.append(ddtb_f.astype(dtb_in.dtype))
        if init_in is not None:
            grads.append(
                mx.zeros_like(init_in) if int(init_in.size) == 0 else dinit_f.astype(init_in.dtype)
            )
        if cfg.check_faults:
            _check_mlx_finite(tuple(grads), "mamba2_ssd_bwd")
        return tuple(grads)

    def _ssd_bwd_varlen(
        x_in: Any,
        dt_in: Any,
        A_in: Any,
        B_in: Any,
        C_in: Any,
        D_in: Any | None,
        z_in: Any | None,
        dtb_in: Any | None,
        init_in: Any | None,
        dout_in: Any,
        dfin_in: Any | None,
        ckpt_st: Any,
        ckpt_sc: Any,
        ckpt_an: Any,
    ) -> tuple[Any, ...]:
        assert vl is not None
        tpv = int(vl["num_chunks"]) * 64
        src, ok = vl["src"], vl["src_ok"]
        x_p, dt_p, B_p, C_p, dout_p = (
            _mlx_varlen_gather(a, src, ok) for a in (x_in, dt_in, B_in, C_in, dout_in)
        )
        z_p = _mlx_varlen_gather(z_in, src, ok) if z_in is not None else None
        raw = _ssd_bwd_chunk(
            x_p,
            dt_p,
            A_in,
            B_p,
            C_p,
            D_in,
            z_p,
            dtb_in,
            init_in,
            dout_p,
            dfin_in,
            (ckpt_st, ckpt_sc, ckpt_an),
            ok.reshape(1, tpv, 1),
        )
        pos, pos_ok = vl["pos"], vl["pos_ok"]
        return _ssd_grads(
            raw,
            lambda a: _mlx_varlen_gather(a, pos, pos_ok),
            x_in,
            dt_in,
            A_in,
            B_in,
            C_in,
            D_in,
            z_in,
            dtb_in,
            init_in,
        )

    def _ssd_fwd_raw(
        x_in: Any,
        dt_in: Any,
        A_in: Any,
        B_in: Any,
        C_in: Any,
        D_in: Any | None,
        z_in: Any | None,
        dtb_in: Any | None,
        init_in: Any | None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        if vl is not None:
            return _ssd_fwd_varlen(x_in, dt_in, A_in, B_in, C_in, D_in, z_in, dtb_in, init_in)
        x_p = _pad_seq_4d(x_in)
        dt_p = _pad_seq_3d(dt_in)
        B_p = _pad_seq_4d(B_in)
        C_p = _pad_seq_4d(C_in)
        z_p = _pad_seq_4d(z_in) if z_in is not None else None
        A_f32 = mx.contiguous(A_in.astype(mx.float32))
        D_f32 = (
            mx.contiguous(D_in.astype(mx.float32))
            if D_in is not None
            else mx.zeros((1,), dtype=mx.float32)
        )
        dtb_f32 = (
            mx.contiguous(dtb_in.astype(mx.float32))
            if dtb_in is not None
            else mx.zeros((1,), dtype=mx.float32)
        )

        dummy_io = mx.zeros((1,), dtype=kernel_dtype)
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
            _to_kernel_io(init_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if init_in is not None
            else dummy_io
        )
        seq_k = seq_id_arr if seq_id_arr is not None else mx.zeros((1,), dtype=mx.int32)
        bnd_k = bndry_arr if bndry_arr is not None else mx.zeros((1,), dtype=mx.uint8)

        params = mx.array(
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
                dt_min_bits,
                dt_max_bits,
                1 if has_init else 0,
                1 if return_final_state else 0,
                anchor_every,
                seed_u32,
                state_batch,
                1 if per_batch_state else 0,
            ],
            dtype=mx.uint32,
        )

        fin_shape = (
            (state_batch, nheads, head_dim, d_state)
            if (return_final_state and state_batch > 0)
            else (1,)
        )
        ckpt_st_shape: tuple[int, ...]
        ckpt_sc_shape: tuple[int, ...]
        ckpt_an_shape: tuple[int, ...]
        if quant_mode == "int8_sym_g64":
            ckpt_st_shape = (batch, num_chunks, nheads, head_dim, d_state)
            ckpt_st_dt = mx.int8
            ckpt_sc_shape = (batch, num_chunks, nheads, head_dim, d_state // 64)
            num_anchors = _ceil_div(num_chunks, max(anchor_every, 1))
            ckpt_an_shape = (batch, num_anchors, nheads, head_dim, d_state)
            ckpt_bytes = (
                math.prod(ckpt_st_shape)
                + math.prod(ckpt_sc_shape) * 2
                + math.prod(ckpt_an_shape) * 4
            )
        else:
            ckpt_st_shape = (batch, num_chunks, nheads, head_dim, d_state)
            ckpt_st_dt = kernel_dtype
            ckpt_sc_shape = (1,)
            ckpt_an_shape = (1,)
            elem_b = 4 if io_dtype == "fp32" else 2
            ckpt_bytes = math.prod(ckpt_st_shape) * elem_b

        if has_varlen:
            # The chunk-parallel runner records its own checkpoints.
            get_memory_ledger().update_training_checkpoints(ckpt_bytes)

        if not has_varlen:
            # Dense inputs: chunk-parallel SSD, in blocks of chunks. Only the elementwise
            # inter-chunk recurrence is serial (custom scan kernel); everything else is
            # batched native matmuls across the chunks of a block.
            y, carry, ckpt_st, ckpt_sc, ckpt_an = _run_mlx_mamba2_chunk_fwd(
                x_p,
                dt_p,
                A_f32,
                B_p,
                C_p,
                D_f32,
                z_p,
                dtb_f32 if has_dt_bias else None,
                init_k if init_in is not None else None,
                (mx.arange(t_pad) < seq_len).reshape(1, t_pad, 1),
                seq_chunks=None,
                d_mode=d_mode,
                dt_softplus=dt_softplus,
                dt_limit=dt_limit,
                exact_fp32=_use_exact_fp32_matmul(orig_dtype),
                quant_mode=quant_mode,
                anchor_every=anchor_every,
                seed=seed_u32,
                kernel_dtype=kernel_dtype,
                orig_dtype=orig_dtype,
                effective_tier=effective_tier,
                io_dtype=io_dtype,
                requested_tier=requested_tier,
            )
            raw_out = _to_kernel_io(y, bitcast_bf16=bitcast_bf16, force_contiguous=False)
            raw_fin = (
                _to_kernel_io(
                    carry.astype(orig_dtype), bitcast_bf16=bitcast_bf16, force_contiguous=False
                )
                if return_final_state
                else dummy_io
            )
        elif use_fused:
            fused_bout = min(min(head_dim, max(1, 2048 // d_state)), 32)
            kernel, cache_hit = _get_mlx_mamba2_kernel(
                "fused_fwd",
                "mamba2_fused_chunk_fwd",
                _MLX_MAMBA2_FUSED_FWD_BODY,
                [
                    "x",
                    "dt_in",
                    "A",
                    "B_mat",
                    "C_mat",
                    "D_ptr",
                    "z_in",
                    "dt_bias",
                    "init_state",
                    "seq_id",
                    "chunk_has_boundary",
                    "params",
                ],
                ["out", "final_state", "ckpt_state", "ckpt_scales", "ckpt_anchors"],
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
                framework="mlx",
                requested_tier=requested_tier,
                executed_tier=effective_tier,
                execution_path="fused_tiles",
                cache_hit=cache_hit,
            )
            grid = (_ceil_div(head_dim, fused_bout) * 128, nheads, batch)
            lk: dict[str, Any] = {
                "inputs": [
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
                ],
                "grid": grid,
                "threadgroup": (128, 1, 1),
                "output_shapes": [
                    (batch, t_pad, nheads, head_dim),
                    fin_shape,
                    ckpt_st_shape,
                    ckpt_sc_shape,
                    ckpt_an_shape,
                ],
                "output_dtypes": [
                    kernel_dtype,
                    kernel_dtype,
                    ckpt_st_dt,
                    mx.float16,
                    mx.float32,
                ],
            }
            if has_varlen and return_final_state:
                lk["init_value"] = 0
            raw_out, raw_fin, ckpt_st, ckpt_sc, ckpt_an = kernel(**lk)
        else:
            y_diag = _compute_mlx_mamba2_y_diag(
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
                dt_limit=dt_limit,
                exact_fp32=_use_exact_fp32_matmul(orig_dtype),
            )
            b_out = min(head_dim, max(1, 2048 // d_state))
            kernel, cache_hit = _get_mlx_mamba2_kernel(
                "inter_chunk_fwd",
                "mamba2_inter_chunk_scan_fwd",
                _MLX_MAMBA2_INTER_FWD_BODY,
                [
                    "x",
                    "dt_in",
                    "A",
                    "B_mat",
                    "C_mat",
                    "D_ptr",
                    "z_in",
                    "dt_bias",
                    "init_state",
                    "y_diag",
                    "seq_id",
                    "chunk_has_boundary",
                    "params",
                ],
                ["out", "final_state", "ckpt_state", "ckpt_scales", "ckpt_anchors"],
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
                framework="mlx",
                requested_tier=requested_tier,
                executed_tier=effective_tier,
                execution_path="hybrid_matmul",
                cache_hit=cache_hit,
            )
            grid = (_ceil_div(head_dim, b_out) * 128, nheads, batch)
            lk = {
                "inputs": [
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
                ],
                "grid": grid,
                "threadgroup": (128, 1, 1),
                "output_shapes": [
                    (batch, t_pad, nheads, head_dim),
                    fin_shape,
                    ckpt_st_shape,
                    ckpt_sc_shape,
                    ckpt_an_shape,
                ],
                "output_dtypes": [
                    kernel_dtype,
                    kernel_dtype,
                    ckpt_st_dt,
                    mx.float16,
                    mx.float32,
                ],
            }
            if has_varlen and return_final_state:
                lk["init_value"] = 0
            raw_out, raw_fin, ckpt_st, ckpt_sc, ckpt_an = kernel(**lk)

        out = _from_kernel_io(raw_out, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)[
            :, :seq_len, :, :
        ]
        if return_final_state:
            fin = (
                mx.zeros((state_batch, nheads, head_dim, d_state), dtype=orig_dtype)
                if state_batch == 0
                else _from_kernel_io(raw_fin, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
            )
            if has_varlen and init_in is not None:
                fin = _apply_mlx_state_passthrough(fin, init_in, passthrough_mask)
        else:
            fin = mx.zeros((1,), dtype=orig_dtype)

        if cfg.check_faults:
            _check_mlx_finite((out, fin) if return_final_state else (out,), "mamba2_ssd")
        return out, fin, ckpt_st, ckpt_sc, ckpt_an

    def _ssd_bwd_raw(
        x_in: Any,
        dt_in: Any,
        A_in: Any,
        B_in: Any,
        C_in: Any,
        D_in: Any | None,
        z_in: Any | None,
        dtb_in: Any | None,
        init_in: Any | None,
        dout_in: Any,
        dfin_in: Any | None,
        ckpt_st: Any,
        ckpt_sc: Any,
        ckpt_an: Any,
    ) -> tuple[Any, ...]:
        if vl is not None:
            return _ssd_bwd_varlen(
                x_in,
                dt_in,
                A_in,
                B_in,
                C_in,
                D_in,
                z_in,
                dtb_in,
                init_in,
                dout_in,
                dfin_in,
                ckpt_st,
                ckpt_sc,
                ckpt_an,
            )
        x_p = _pad_seq_4d(x_in)
        dt_p = _pad_seq_3d(dt_in)
        B_p = _pad_seq_4d(B_in)
        C_p = _pad_seq_4d(C_in)
        z_p = _pad_seq_4d(z_in) if z_in is not None else None
        dout_p = _pad_seq_4d(dout_in)

        use_tc_bwd = (
            not has_varlen
            and not bitcast_bf16
            and effective_tier in _MLX_MAMBA2_TC_BWD_TIERS
            and head_dim in (64, 128)
            and d_state in (64, 128)
        )
        if use_tc_bwd:
            raw = _ssd_bwd_chunk(
                x_p,
                dt_p,
                A_in,
                B_p,
                C_p,
                D_in,
                z_p,
                dtb_in,
                init_in,
                dout_p,
                dfin_in,
                (ckpt_st, ckpt_sc, ckpt_an),
                (mx.arange(t_pad) < seq_len).reshape(1, t_pad, 1),
            )
            return _ssd_grads(
                raw,
                lambda a: a[:, :seq_len],
                x_in,
                dt_in,
                A_in,
                B_in,
                C_in,
                D_in,
                z_in,
                dtb_in,
                init_in,
            )

        A_f32 = mx.contiguous(A_in.astype(mx.float32))
        D_f32 = (
            mx.contiguous(D_in.astype(mx.float32))
            if D_in is not None
            else mx.zeros((1,), dtype=mx.float32)
        )
        dtb_f32 = (
            mx.contiguous(dtb_in.astype(mx.float32))
            if dtb_in is not None
            else mx.zeros((1,), dtype=mx.float32)
        )

        dummy_io = mx.zeros((1,), dtype=kernel_dtype)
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
            _to_kernel_io(init_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if init_in is not None
            else dummy_io
        )
        dout_k = _to_kernel_io(dout_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        dfin_k = (
            _to_kernel_io(dfin_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if (return_final_state and dfin_in is not None)
            else dummy_io
        )
        seq_k = seq_id_arr if seq_id_arr is not None else mx.zeros((1,), dtype=mx.int32)
        bnd_k = bndry_arr if bndry_arr is not None else mx.zeros((1,), dtype=mx.uint8)

        # Short batches: split each group's heads over more threadgroups (params[18]).
        bwd_heads_per_tg, bwd_tg_per_group = mamba2_bwd.heads_per_threadgroup(
            num_chunks, ngroups, batch, heads_per_group
        )
        params = mx.array(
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
                dt_min_bits,
                dt_max_bits,
                1 if has_init else 0,
                1 if return_final_state else 0,
                anchor_every,
                seed_u32,
                state_batch,
                1 if per_batch_state else 0,
                bwd_heads_per_tg,
            ],
            dtype=mx.uint32,
        )

        dinit_shape = (
            tuple(int(d) for d in init_in.shape)
            if (init_in is not None and int(init_in.size) > 0)
            else (1,)
        )
        if not has_varlen:
            # Chunk-parallel co-state: per-chunk deltas as one batched matmul (TF32 matrix
            # hardware on M5), then an elementwise reverse recurrence over chunks.
            ds_chunks, dec_chunks = _compute_mlx_mamba2_costate_terms(
                dt_p,
                A_f32,
                C_p,
                dout_p,
                z_p,
                dtb_f32 if has_dt_bias else None,
                seq_len=seq_len,
                t_pad=t_pad,
                num_chunks=num_chunks,
                dt_softplus=dt_softplus,
                dt_limit=dt_limit,
                exact_fp32=_use_exact_fp32_matmul(orig_dtype),
            )
            cs_kernel, cs_hit = _get_mlx_mamba2_kernel(
                "costate_scan",
                "mamba2_chunk_costate_scan",
                _MLX_MAMBA2_COSTATE_SCAN_BODY,
                ["ds", "dec", "dfinal_state", "carry_in", "seq_chunks", "params"],
                ["dh_chunk_end", "carry_out"],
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
                framework="mlx",
                requested_tier=requested_tier,
                executed_tier=effective_tier,
                execution_path="chunk_parallel",
                cache_hit=cs_hit,
            )
            cs_params = mx.array(
                [
                    batch,
                    num_chunks,
                    nheads,
                    0,
                    1 if (return_final_state and dfin_in is not None) else 0,
                    0,
                    0,
                    num_chunks,
                ],
                dtype=mx.uint32,
            )
            pn = head_dim * d_state
            dh_chunk_end, dinit_f32 = cs_kernel(
                inputs=[
                    ds_chunks,
                    dec_chunks,
                    dfin_k,
                    mx.zeros((1,), dtype=mx.float32),
                    mx.zeros((1,), dtype=mx.int32),
                    cs_params,
                ],
                grid=(_ceil_div(pn, 256) * 256, nheads, batch),
                threadgroup=(256, 1, 1),
                output_shapes=[
                    (batch, num_chunks, nheads, head_dim, d_state),
                    (batch, nheads, head_dim, d_state),
                ],
                output_dtypes=[mx.float32, mx.float32],
            )
        else:
            dh_kernel, dh_hit = _get_mlx_mamba2_kernel(
                "bwd_dh_scan",
                "mamba2_bwd_dh_scan",
                _MLX_MAMBA2_BWD_DH_BODY,
                [
                    "dt_in",
                    "A",
                    "C_mat",
                    "z_in",
                    "dt_bias",
                    "dout",
                    "dfinal_state",
                    "seq_id",
                    "chunk_has_boundary",
                    "params",
                ],
                ["dh_chunk_end", "dinit_state_f32"],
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
                framework="mlx",
                requested_tier=requested_tier,
                executed_tier=effective_tier,
                execution_path="metal",
                cache_hit=dh_hit,
            )

            bwd_ptile = 4 if d_state <= 64 else (2 if d_state <= 128 else 1)
            bwd_threads = 32 * bwd_ptile
            num_ptiles = _ceil_div(head_dim, bwd_ptile)
            dh_scan_kwargs: dict[str, Any] = {
                "inputs": [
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
                ],
                "grid": (num_ptiles * bwd_threads, nheads, batch),
                "threadgroup": (bwd_threads, 1, 1),
                "output_shapes": [
                    (batch, num_chunks, nheads, head_dim, d_state),
                    dinit_shape,
                ],
                "output_dtypes": [mx.float32, mx.float32],
            }
            if has_varlen and has_init:
                dh_scan_kwargs["init_value"] = 0
            dh_chunk_end, dinit_f32 = dh_kernel(**dh_scan_kwargs)

        kernel, cache_hit = _get_mlx_mamba2_kernel(
            "bwd",
            "mamba2_recompute_bwd",
            _MLX_MAMBA2_BWD_BODY,
            [
                "x",
                "dt_in",
                "A",
                "B_mat",
                "C_mat",
                "D_ptr",
                "z_in",
                "dt_bias",
                "init_state",
                "dout",
                "dfinal_state",
                "ckpt_state",
                "ckpt_scales",
                "ckpt_anchors",
                "dh_chunk_end",
                "seq_id",
                "chunk_has_boundary",
                "params",
            ],
            [
                "dx",
                "ddt_f32",
                "dA_f32",
                "dB_f32",
                "dC_f32",
                "dD_f32",
                "dz",
                "ddt_bias_f32",
            ],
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
            framework="mlx",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

        grid = (num_chunks * 128, ngroups * bwd_tg_per_group, batch)
        dD_shape = (nheads,) if d_mode == 1 else ((nheads, head_dim) if d_mode == 2 else (1,))
        dz_shape = (batch, t_pad, nheads, head_dim) if has_z else (1,)
        ddtb_shape = (nheads,) if has_dt_bias else (1,)

        (
            raw_dx,
            ddt_f32,
            dA_f32,
            dB_f32,
            dC_f32,
            dD_f32,
            raw_dz,
            ddtb_f32,
        ) = kernel(
            inputs=[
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
                mx.contiguous(ckpt_st),
                mx.contiguous(ckpt_sc),
                mx.contiguous(ckpt_an),
                dh_chunk_end,
                seq_k,
                bnd_k,
                params,
            ],
            grid=grid,
            threadgroup=(128, 1, 1),
            output_shapes=[
                (batch, t_pad, nheads, head_dim),
                (batch, t_pad, nheads),
                (nheads,),
                (batch, t_pad, ngroups, d_state),
                (batch, t_pad, ngroups, d_state),
                dD_shape,
                dz_shape,
                ddtb_shape,
            ],
            output_dtypes=[
                kernel_dtype,
                mx.float32,
                mx.float32,
                mx.float32,
                mx.float32,
                mx.float32,
                kernel_dtype,
                mx.float32,
            ],
            init_value=0,
        )

        dx = _from_kernel_io(raw_dx, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)[
            :, :seq_len, :, :
        ]
        ddt = ddt_f32[:, :seq_len, :].astype(dt_in.dtype)
        dA = dA_f32.astype(A_in.dtype)
        dB = dB_f32[:, :seq_len, :, :].astype(B_in.dtype)
        dC = dC_f32[:, :seq_len, :, :].astype(C_in.dtype)

        grads: list[Any] = [dx, ddt, dA, dB, dC]
        if D_in is not None:
            grads.append(dD_f32.astype(D_in.dtype))
        if z_in is not None:
            dz = _from_kernel_io(raw_dz, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)[
                :, :seq_len, :, :
            ]
            grads.append(dz)
        if dtb_in is not None:
            grads.append(ddtb_f32.astype(dtb_in.dtype))
        if init_in is not None:
            if int(init_in.size) == 0:
                dinit = mx.zeros_like(init_in)
            else:
                dinit = dinit_f32.astype(init_in.dtype)
                if has_varlen and return_final_state and dfin_in is not None:
                    dinit = _apply_mlx_state_passthrough(dinit, dfin_in, passthrough_mask)
            grads.append(dinit)

        if cfg.check_faults:
            _check_mlx_finite(tuple(grads), "mamba2_ssd_bwd")
        return tuple(grads)

    def _unpack_primals(
        primals: tuple[Any, ...],
    ) -> tuple[Any, Any, Any, Any, Any, Any | None, Any | None, Any | None, Any | None]:
        x_i, dt_i, A_i, B_i, C_i = primals[:5]
        idx = 5
        D_i = primals[idx] if has_D else None
        if has_D:
            idx += 1
        z_i = primals[idx] if has_z else None
        if has_z:
            idx += 1
        dtb_i = primals[idx] if has_dt_bias else None
        if has_dt_bias:
            idx += 1
        init_i = primals[idx] if has_init else None
        return x_i, dt_i, A_i, B_i, C_i, D_i, z_i, dtb_i, init_i

    def _ssd_fn_impl(*primals: Any) -> Any:
        x_i, dt_i, A_i, B_i, C_i, D_i, z_i, dtb_i, init_i = _unpack_primals(primals)
        out, fin, ckpt_st, ckpt_sc, ckpt_an = _ssd_fwd_raw(
            x_i, dt_i, A_i, B_i, C_i, D_i, z_i, dtb_i, init_i
        )
        return (
            out,
            fin,
            mx.stop_gradient(ckpt_st),
            mx.stop_gradient(ckpt_sc),
            mx.stop_gradient(ckpt_an),
        )

    def _ssd_fn_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        x_i, dt_i, A_i, B_i, C_i, D_i, z_i, dtb_i, init_i = _unpack_primals(primals)
        c_out, c_fin = cotangents[0], cotangents[1]
        o_out, o_fin, ckpt_st, ckpt_sc, ckpt_an = outputs
        dout = c_out if c_out is not None else mx.zeros_like(o_out)
        dfin = (
            (c_fin if c_fin is not None else mx.zeros_like(o_fin)) if return_final_state else None
        )
        return _ssd_bwd_raw(
            x_i,
            dt_i,
            A_i,
            B_i,
            C_i,
            D_i,
            z_i,
            dtb_i,
            init_i,
            dout,
            dfin,
            ckpt_st,
            ckpt_sc,
            ckpt_an,
        )

    _ssd_fn: Any = mx.custom_function(_ssd_fn_impl)
    _ssd_fn.vjp(_ssd_fn_vjp)

    call_args: list[Any] = [x, dt, A, B, C]
    if D is not None:
        call_args.append(D)
    if z is not None:
        call_args.append(z)
    if dt_bias is not None:
        call_args.append(dt_bias)
    if initial_state is not None:
        call_args.append(initial_state)

    out_f, fin_f, _cs, _csc, _can = _ssd_fn(*call_args)
    if return_final_state:
        return out_f, fin_f
    return out_f


def mlx_mamba2_step(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    state: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
) -> tuple[Any, Any]:
    """Dispatch single-step L=1 Mamba-2 decode update on MLX."""
    cfg = get_config()
    orig_dtype = x.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "mamba2_step")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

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
    has_z = z_3d is not None
    has_dt_bias = dt_bias is not None

    kernel, cache_hit = _get_mlx_mamba2_kernel(
        "step",
        "mamba2_decode_step",
        _MLX_MAMBA2_STEP_BODY,
        [
            "x",
            "dt_in",
            "A",
            "B_mat",
            "C_mat",
            "state_in",
            "D_ptr",
            "z_in",
            "dt_bias",
            "params",
        ],
        ["out", "next_state"],
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
        d_state=d_state,
        state_quant_mode="none",
        has_varlen=False,
    )
    record_dispatch(
        op_name="mamba2_step",
        pass_kind="step",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )

    if batch == 0:
        empty_o = mx.zeros((0, nheads, head_dim), dtype=orig_dtype)
        return (mx.expand_dims(empty_o, axis=1) if squeeze_seq else empty_o), mx.zeros_like(state)

    dummy_io = mx.zeros((1,), dtype=kernel_dtype)
    x_k = _to_kernel_io(x_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    dt_k = _to_kernel_io(dt_2d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    A_f32 = mx.contiguous(A.astype(mx.float32))
    B_k = _to_kernel_io(B_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    C_k = _to_kernel_io(C_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    st_k = _to_kernel_io(state, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    D_f32 = (
        mx.contiguous(D.astype(mx.float32)) if D is not None else mx.zeros((1,), dtype=mx.float32)
    )
    z_k = (
        _to_kernel_io(z_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if z_3d is not None
        else dummy_io
    )
    dtb_f32 = (
        mx.contiguous(dt_bias.astype(mx.float32))
        if dt_bias is not None
        else mx.zeros((1,), dtype=mx.float32)
    )

    params = mx.array(
        [
            batch,
            1,
            1,
            1,
            nheads,
            heads_per_group,
            d_mode,
            1 if has_z else 0,
            1 if has_dt_bias else 0,
            1 if dt_softplus else 0,
            _f32_to_u32_bits(dt_limit[0]),
            _f32_to_u32_bits(dt_limit[1]),
            1,
            1,
            8,
            0,
        ],
        dtype=mx.uint32,
    )

    raw_out, raw_next = kernel(
        inputs=[x_k, dt_k, A_f32, B_k, C_k, st_k, D_f32, z_k, dtb_f32, params],
        grid=(_ceil_div(head_dim, 8) * 32, nheads * 8, batch),
        threadgroup=(32, 8, 1),
        output_shapes=[(batch, nheads, head_dim), (batch, nheads, head_dim, d_state)],
        output_dtypes=[kernel_dtype, kernel_dtype],
    )
    out_3d = _from_kernel_io(raw_out, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
    next_st = _from_kernel_io(raw_next, orig_dtype=state.dtype, bitcast_bf16=bitcast_bf16)
    if cfg.check_faults:
        _check_mlx_finite((out_3d, next_st), "mamba2_step")
    return (mx.expand_dims(out_3d, axis=1) if squeeze_seq else out_3d), next_st


_MLX_MAMBA2_BLOCK_STEP_INPUTS = [
    "zxbcdt",
    "conv_state",
    "conv_weight",
    "conv_bias",
    "A",
    "state_in",
    "D_ptr",
    "dt_bias",
    "params",
]

# Parameter buffers of the fused block step, keyed by everything that goes into them. A decode
# loop calls the op with the same configuration every token, so the buffer is built once.
_MLX_BLOCK_STEP_PARAMS: dict[tuple[Any, ...], Any] = {}


def mlx_mamba2_block_step(
    zxbcdt: Any,
    conv_state: Any,
    ssm_state: Any,
    conv_weight: Any,
    conv_bias: Any | None,
    A: Any,
    D: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    conv_activation: str = "silu",
    rmsnorm: bool = True,
    norm_weight: Any | None = None,
    norm_eps: float = 1e-5,
    norm_group_size: int | None = None,
    norm_before_gate: bool = False,
    cfg: RuntimeConfig | None = None,
) -> tuple[Any, Any, Any]:
    """Dispatch the fused Mamba-2 block decode step (conv update + SSD step + gate) on MLX.

    One kernel replaces ``causal_conv1d_update`` + ``mamba2_step`` and the ``SiLU(z)`` gate;
    the group RMSNorm follows as a second dispatch in the same call.
    """
    if cfg is None:
        cfg = get_config()
    orig_dtype = zxbcdt.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "mamba2_block_step")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    batch, nheads, head_dim, d_state = (int(d) for d in ssm_state.shape)
    d_inner = nheads * head_dim
    conv_ch, conv_width = int(conv_weight.shape[0]), int(conv_weight.shape[1])
    ngroups = (conv_ch - d_inner) // (2 * d_state)
    d_mode = 0 if D is None else (1 if int(D.ndim) == 1 else 2)
    gate_in_kernel = not (rmsnorm and norm_before_gate)

    kernel, cache_hit = _get_mlx_mamba2_kernel(
        "block_step",
        "mamba2_block_decode_step",
        _MLX_MAMBA2_BLOCK_STEP_BODY,
        _MLX_MAMBA2_BLOCK_STEP_INPUTS,
        ["out", "next_conv", "next_state"],
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
        d_state=d_state,
        state_quant_mode="none",
        has_varlen=False,
    )
    if cfg.profile_dispatch:
        record_dispatch(
            op_name="mamba2_block_step",
            pass_kind="block_step",
            framework="mlx",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

    if batch == 0:
        return (
            mx.zeros((0, d_inner), dtype=orig_dtype),
            mx.zeros_like(conv_state),
            mx.zeros_like(ssm_state),
        )

    params_key = (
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
    params = _MLX_BLOCK_STEP_PARAMS.get(params_key)
    if params is None:
        params = mx.array(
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
            dtype=mx.uint32,
        )
        mx.eval(params)
        if len(_MLX_BLOCK_STEP_PARAMS) >= 64:
            _MLX_BLOCK_STEP_PARAMS.clear()
        _MLX_BLOCK_STEP_PARAMS[params_key] = params

    f32 = mx.float32
    if bitcast_bf16:
        zx_k = _to_kernel_io(zxbcdt, bitcast_bf16=True, force_contiguous=True)
        cs_k = _to_kernel_io(conv_state, bitcast_bf16=True, force_contiguous=True)
        cw_k = _to_kernel_io(conv_weight, bitcast_bf16=True, force_contiguous=True)
        cb_k = (
            _to_kernel_io(conv_bias, bitcast_bf16=True, force_contiguous=True)
            if conv_bias is not None
            else mx.zeros((1,), dtype=kernel_dtype)
        )
        st_k = _to_kernel_io(ssm_state, bitcast_bf16=True, force_contiguous=True)
    else:
        # The kernel is built with ensure_row_contiguous, so views are compacted by MLX.
        zx_k, cs_k, cw_k, st_k = zxbcdt, conv_state, conv_weight, ssm_state
        cb_k = conv_bias if conv_bias is not None else mx.zeros((1,), dtype=kernel_dtype)
    A_f32 = A if A.dtype == f32 else A.astype(f32)
    if D is None:
        D_f32 = mx.zeros((1,), dtype=f32)
    else:
        D_f32 = D if D.dtype == f32 else D.astype(f32)
    if dt_bias is None:
        dtb_f32 = mx.zeros((1,), dtype=f32)
    else:
        dtb_f32 = dt_bias if dt_bias.dtype == f32 else dt_bias.astype(f32)

    raw_out, raw_conv, raw_state = kernel(
        inputs=[zx_k, cs_k, cw_k, cb_k, A_f32, st_k, D_f32, dtb_f32, params],
        grid=(_ceil_div(head_dim, 8) * 32, nheads * 8, batch),
        threadgroup=(32, 8, 1),
        output_shapes=[
            (batch, d_inner),
            (batch, conv_ch, conv_width - 1),
            (batch, nheads, head_dim, d_state),
        ],
        output_dtypes=[kernel_dtype, kernel_dtype, kernel_dtype],
    )
    if rmsnorm:
        # The norm reduces over a whole group, which spans threadgroups of the step kernel,
        # so it runs as a second dispatch of the rmsnorm_gated forward kernel.
        group = d_inner if norm_group_size is None else int(norm_group_size)
        norm_kernel, _ = _get_rmsnorm_fwd_kernel(effective_tier, io_dtype, norm_before_gate)
        norm_key = ("norm", batch, d_inner, group, norm_eps, norm_before_gate, norm_weight is None)
        norm_params = _MLX_BLOCK_STEP_PARAMS.get(norm_key)
        if norm_params is None:
            norm_params = mx.array(
                [
                    batch,
                    d_inner,
                    group,
                    _f32_to_u32_bits(norm_eps),
                    1 if norm_before_gate else 0,
                    1 if norm_weight is not None else 0,
                ],
                dtype=mx.uint32,
            )
            mx.eval(norm_params)
            _MLX_BLOCK_STEP_PARAMS[norm_key] = norm_params
        dummy_io = mx.zeros((1,), dtype=kernel_dtype)
        if norm_before_gate:
            z_k = _to_kernel_io(
                zxbcdt[:, :d_inner], bitcast_bf16=bitcast_bf16, force_contiguous=True
            )
        else:
            z_k = dummy_io  # already gated by the step kernel
        if norm_weight is None:
            w_k = dummy_io
        else:
            w_io = (
                norm_weight if norm_weight.dtype == orig_dtype else norm_weight.astype(orig_dtype)
            )
            w_k = w_io.view(mx.uint16) if bitcast_bf16 else w_io
        raw_out, _rstd = norm_kernel(
            inputs=[raw_out, z_k, w_k, norm_params],
            grid=((d_inner // group) * _RMSNORM_TG_SIZE, batch, 1),
            threadgroup=(_RMSNORM_TG_SIZE, 1, 1),
            output_shapes=[(batch, d_inner), (batch, d_inner // group)],
            output_dtypes=[kernel_dtype, mx.float32],
        )

    if bitcast_bf16:
        y = raw_out.view(mx.bfloat16)
        next_conv = raw_conv.view(mx.bfloat16)
        next_state = raw_state.view(mx.bfloat16)
    else:
        y, next_conv, next_state = raw_out, raw_conv, raw_state

    if cfg.check_faults:
        _check_mlx_finite((y, next_state), "mamba2_block_step")
    return y, next_conv, next_state


# =============================================================================
# 4. Gated DeltaNet Chunked WY & Decode Step
# =============================================================================


def _get_mlx_deltanet_kernel(
    pass_kind: str,
    entry_name: str,
    body: str,
    input_names: list[str],
    output_names: list[str],
    *,
    effective_tier: str,
    io_dtype: IODtypeName,
    v_dim: int,
    k_dim: int,
    state_quant_mode: str,
    has_varlen: bool,
    shader_file: str = "gated_deltanet.metal",
) -> tuple[Any, bool]:
    key = SpecializationKey(
        framework="mlx",
        op_name="gated_deltanet",
        pass_kind=pass_kind,
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=v_dim,
        d_state=k_dim,
        chunk_size=64,
        state_quant_mode=state_quant_mode,
        has_varlen=has_varlen,
    )

    def _compile(header_src: str, body_src: str) -> Any:
        kname = (
            f"ma_{entry_name}_{effective_tier.lower()}_{io_dtype}"
            f"_v{v_dim}_k{k_dim}_q{state_quant_mode}_vl{int(has_varlen)}"
        )
        return mx.fast.metal_kernel(
            name=kname,
            input_names=input_names,
            output_names=output_names,
            source=body_src,
            header=header_src,
            ensure_row_contiguous=True,
        )

    return get_or_compile_shader(
        key,
        shader_file=shader_file,
        entry_name=entry_name,
        compiler_fn=_compile,
        mlx_body=body,
    )


# Optional cap on the per-chunk fp32 intermediates of the tensor-op DeltaNet kernels:
# with a budget they are produced and consumed block by block (each block's prep waits on
# the previous block's scan). ``None`` (default) runs all chunks as one block, which is
# fastest. The user-facing setting is ``chunk_block_mb`` (see ``_mlx_chunk_block_bytes``).
_MLX_DELTANET_TC_BLOCK_BYTES: int | None = None


def _mlx_chunk_block_bytes(default: int | None) -> int | None:
    """Block budget: ``chunk_block_mb`` (``METAL_SSM_CHUNK_BLOCK_MB``) or ``default``."""
    mb = get_config().chunk_block_mb
    return mb * 1024 * 1024 if mb is not None else default


def _mlx_deltanet_block_chunks(num_chunks: int, bytes_per_chunk: int, align: int) -> int:
    """Chunks per block: within the byte budget, a multiple of ``align``, at least one."""
    budget = _mlx_chunk_block_bytes(_MLX_DELTANET_TC_BLOCK_BYTES)
    if budget is None:
        return num_chunks
    nb = max(1, budget // max(bytes_per_chunk, 1))
    if align > 1:
        nb = max(align, (nb // align) * align)
    return min(num_chunks, nb)


def _mlx_block_starts(num_chunks: int, nb: int) -> list[tuple[int, int]]:
    return [(c0, min(num_chunks, c0 + nb)) for c0 in range(0, num_chunks, nb)]


def _mlx_varlen_chunk_layout(cu_seqlens: Any, seq_len: int) -> dict[str, Any]:
    """Index maps that pack a ``cu_seqlens`` batch into whole 64-token chunks per sequence.

    Sequence ``s`` gets the packed chunks ``[seq_chunks[s], seq_chunks[s + 1])``: its
    tokens, then zero padding up to the next chunk boundary. The packed length is a static
    upper bound (``ceil(seq_len / 64) + num_seqs`` chunks); the last sequence also owns the
    spare chunks at the end. Built on the GPU without a host sync.

    Keys: ``num_chunks`` (int), ``seq_chunks`` (int32, ``num_seqs + 2``: the chunk
    offsets, then the end of the real chunks before the spare ones), ``src`` /
    ``src_ok`` (packed position -> token), ``pos`` / ``pos_ok`` (token -> packed position;
    tokens past ``cu_seqlens[-1]`` belong to no sequence), ``chunk_seq`` (owning sequence
    of each packed chunk) and ``chunk_first`` (the chunk starts its sequence).
    """
    nseq = int(cu_seqlens.shape[0]) - 1
    nc = _ceil_div(seq_len, 64) + nseq
    i32 = mx.int32
    cu = cu_seqlens.astype(i32)
    lens = cu[1:] - cu[:-1]
    cpc = (lens + 63) // 64
    starts = mx.concatenate([mx.zeros((1,), dtype=i32), mx.cumsum(cpc)[:-1].astype(i32)])
    real_end = mx.sum(cpc).astype(i32).reshape(1)
    seq_chunks = mx.concatenate([starts, mx.array([nc], dtype=i32), real_end])

    def owner(bounds: Any, n: int) -> Any:
        # owner[i] = number of interior bounds <= i, i.e. the sequence index of slot i.
        marks = mx.zeros((n + 1,), dtype=i32)
        if nseq > 1:
            marks = marks.at[mx.minimum(bounds[1:nseq], n)].add(1)
        return mx.cumsum(marks)[:n]

    t = mx.arange(seq_len, dtype=i32)
    s_t = owner(cu, seq_len)
    pos = starts[s_t] * 64 + (t - cu[s_t])
    pos_ok = t < cu[nseq]
    p = mx.arange(nc * 64, dtype=i32)
    chunk_seq = owner(seq_chunks, nc)
    chunk_first = mx.arange(nc, dtype=i32) == seq_chunks[chunk_seq]
    s_p = chunk_seq[p // 64]
    off = p - seq_chunks[s_p] * 64
    src_ok = off < lens[s_p]
    src = mx.clip(cu[s_p] + off, 0, max(seq_len - 1, 0))
    return {
        "num_chunks": nc,
        "seq_chunks": mx.stop_gradient(seq_chunks),
        "src": mx.stop_gradient(src),
        "src_ok": mx.stop_gradient(src_ok),
        "pos": mx.stop_gradient(mx.where(pos_ok, pos, 0)),
        "pos_ok": mx.stop_gradient(pos_ok),
        "chunk_seq": mx.stop_gradient(chunk_seq),
        "chunk_first": mx.stop_gradient(chunk_first),
    }


def _mlx_varlen_gather(x: Any, idx: Any, ok: Any) -> Any:
    """``x[:, idx]`` along the time axis, zero where ``ok`` is false."""
    y = mx.take(x, idx, axis=1)
    mask = ok.reshape((1, -1) + (1,) * (int(x.ndim) - 2))
    return mx.where(mask, y, mx.zeros((1,), dtype=x.dtype))


_MLX_DELTANET_TC_PREP_BODY = """
threadgroup float _tc_tile[64 * 64];
threadgroup float _tc_vec[12 * 64];
ma_dn_tc::bwd_prep_impl<{relaxed}>(
    q, k, g, beta, dout, params, Mo, Ro, Ts, Xs,
    threadgroup_position_in_grid, thread_index_in_threadgroup, _tc_tile, _tc_vec);
"""

_MLX_DELTANET_TC_COSTATE_BODY = """
threadgroup float _cs_S[D_STATE * ma_dn_tc::COSTATE_VT];
ma_dn_tc::costate_scan_impl<{relaxed}>(
    M, R, dfinal, carry, seq_chunks, params, dS_end, dinit,
    threadgroup_position_in_grid, thread_index_in_threadgroup, _cs_S);
"""

_MLX_DELTANET_TC_GRAD_BODY = """
threadgroup float _tc_tile[64 * 64];
threadgroup float _tc_vec[12 * 64];
ma_dn_tc::bwd_grad_impl<{relaxed}>(
    q, k, v, g, beta, dout, S0, dS1, params,
    dq, dk, dv, dg, dbeta, scT, scW, scU, scVN, scDVN, scDW,
    threadgroup_position_in_grid, thread_index_in_threadgroup, _tc_tile, _tc_vec);
"""

# Chunk-parallel Gated DeltaNet backward on Metal 4 tensor ops (gated_deltanet_tc.metal)
# instead of the token-sequential deltanet_recompute_bwd kernel.
_MLX_DELTANET_CHUNK_BWD_TIERS: frozenset[str] = frozenset({"TIER_M1", "TIER_M2_M4", "TIER_M5"})


def _run_mlx_deltanet_chunk_bwd(
    q_p: Any,
    k_p: Any,
    v_p: Any,
    g_p: Any,
    beta_p: Any,
    dout_p: Any,
    dfin: Any | None,
    s0: Any,
    *,
    eff_scale: float,
    relaxed: bool,
    effective_tier: str,
    io_dtype: IODtypeName,
    requested_tier: str,
    seq_chunks: Any | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Chunk-parallel Gated DeltaNet backward on padded inputs.

    ``s0`` holds the chunk-start states ``(b, nc, H_v, V, K)`` (checkpoint layout) in the
    IO dtype or fp32. Returns ``(dq, dk, dv, dg, dbeta, dinit)`` on the padded length:
    ``dv`` in the IO dtype, the rest fp32; ``dq`` / ``dk`` are summed over the value
    heads of each key head. With ``seq_chunks`` (packed ``b = 1`` varlen batch, see
    ``_mlx_varlen_chunk_layout``), ``dfin`` and
    ``dinit`` are per sequence.
    """
    bsz, t_pad, h_k, k_dim = (int(d) for d in q_p.shape)
    h_v, v_dim = int(v_p.shape[2]), int(v_p.shape[3])
    nc = t_pad // 64
    io = v_p.dtype
    f32 = mx.float32
    rtag = "true" if relaxed else "false"

    def get(pass_kind: str, entry: str, body: str, ins: list[str], outs: list[str]) -> Any:
        kern, hit = _get_mlx_deltanet_kernel(
            f"{pass_kind}_r{int(relaxed)}",
            f"{entry}_r{int(relaxed)}",
            body.format(relaxed=rtag),
            ins,
            outs,
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            v_dim=v_dim,
            k_dim=k_dim,
            state_quant_mode="none",
            has_varlen=False,
            shader_file="gated_deltanet_tc.metal",
        )
        record_dispatch(
            op_name="gated_deltanet",
            pass_kind="bwd",
            framework="mlx",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="tensor_ops",
            cache_hit=hit,
        )
        return kern

    prep = get(
        "tc_bwd_prep",
        "deltanet_tc_bwd_prep",
        _MLX_DELTANET_TC_PREP_BODY,
        ["q", "k", "g", "beta", "dout", "dep", "params"],
        ["Mo", "Ro", "Ts", "Xs"],
    )
    scan = get(
        "tc_costate",
        "deltanet_tc_costate_scan",
        _MLX_DELTANET_TC_COSTATE_BODY,
        ["M", "R", "dfinal", "carry", "seq_chunks", "params"],
        ["dS_end", "dinit"],
    )
    grad = get(
        "tc_bwd_grad",
        "deltanet_tc_bwd_grad",
        _MLX_DELTANET_TC_GRAD_BODY,
        ["q", "k", "v", "g", "beta", "dout", "S0", "dS1", "params"],
        ["dq", "dk", "dv", "dg", "dbeta", "scT", "scW", "scU", "scVN", "scDVN", "scDW"],
    )
    vt = 32
    # fp32 bytes per chunk held by one block: prep's M, R, T, X; the co-states; the grad
    # scratch (T, W, U, v_new, dv_new, dW) and its outputs.
    per_chunk = (
        4
        * bsz
        * (
            h_v * (k_dim * k_dim + 2 * k_dim * v_dim + 64 * (v_dim + 2))
            + h_k * (2 * 4096 + 64 * (4 * k_dim + 3 * v_dim))
        )
    )
    nb = _mlx_deltanet_block_chunks(nc, per_chunk, 1)
    nseq = int(seq_chunks.shape[0]) - 2 if seq_chunks is not None else 0
    lanes = nseq if seq_chunks is not None else bsz
    seq_k = seq_chunks if seq_chunks is not None else mx.zeros((1,), dtype=mx.int32)
    dfin_f = dfin.astype(f32) if dfin is not None else None
    # Dense: each block starts from the previous block's co-state (passed as dfinal).
    # Varlen: dfinal stays the per-sequence input and the previous block's co-state is
    # the carry.
    ds_next = dfin_f
    dep: Any = ds_next if ds_next is not None else mx.zeros((1,), dtype=f32)
    blocks: list[tuple[Any, Any, Any, Any, Any]] = []
    # Reverse over blocks: co-state scan of the block, then its gradients, before the
    # next (earlier) block starts, so only one block's intermediates are alive at a time.
    for c0, c1 in reversed(_mlx_block_starts(nc, nb)):
        nbk = c1 - c0
        t0, t1 = c0 * 64, c1 * 64
        blk_params = mx.array(
            [bsz, nbk * 64, nbk, h_v, h_k, _f32_to_u32_bits(eff_scale)], dtype=mx.uint32
        )
        q_b, k_b, g_b, beta_b, dout_b = (x[:, t0:t1] for x in (q_p, k_p, g_p, beta_p, dout_p))
        m_mat, r_mat, _ts, _xs = prep(
            inputs=[q_b, k_b, g_b, beta_b, dout_b, dep, blk_params],
            grid=(nbk * 128, h_k, bsz),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (bsz, nbk, h_v, k_dim, k_dim),
                (bsz, nbk, h_v, k_dim, v_dim),
                (bsz, nbk, h_k, 64, 64),
                (bsz, nbk, h_k, 64, k_dim),
            ],
            output_dtypes=[f32] * 4,
        )
        zero = mx.zeros((1,), dtype=f32)
        if seq_chunks is not None:
            df_in, carry_in, has_df = dfin_f, ds_next, dfin_f is not None
        else:
            df_in, carry_in, has_df = ds_next, None, ds_next is not None
        ds_end, ds_next = scan(
            inputs=[
                m_mat,
                r_mat,
                df_in if df_in is not None else zero,
                carry_in if carry_in is not None else zero,
                seq_k,
                mx.array([bsz, nbk, h_v, int(has_df), nseq, c0], dtype=mx.uint32),
            ],
            grid=((v_dim // vt) * 128, h_v, lanes),
            threadgroup=(128, 1, 1),
            output_shapes=[(bsz, nbk, h_v, k_dim, v_dim), (lanes, h_v, k_dim, v_dim)],
            output_dtypes=[io, f32],
        )
        dq, dk, dv, dg, dbeta, *_scratch = grad(
            inputs=[q_b, k_b, v_p[:, t0:t1], g_b, beta_b, dout_b, s0[:, c0:c1], ds_end, blk_params],
            grid=(nbk * 128, h_k, bsz),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (bsz, nbk * 64, h_k, k_dim),
                (bsz, nbk * 64, h_k, k_dim),
                (bsz, nbk * 64, h_v, v_dim),
                (bsz, nbk * 64, h_v),
                (bsz, nbk * 64, h_v),
                (bsz, nbk, h_k, 64, 64),
                (bsz, nbk, h_k, 64, k_dim),
                (bsz, nbk, h_k, 64, v_dim),
                (bsz, nbk, h_k, 64, v_dim),
                (bsz, nbk, h_k, 64, v_dim),
                (bsz, nbk, h_k, 64, k_dim),
            ],
            output_dtypes=[f32, f32, io, f32, f32] + [f32] * 6,
        )
        # New arrays, so the returned gradients do not keep the scratch outputs (kernel
        # siblings) alive.
        blk = (dq * eff_scale, dk * 1.0, dv * 1, dg * 1.0, dbeta * 1.0)
        blocks.append(blk)
        dep = blk[4]
    dinit = ds_next
    if len(blocks) == 1:
        dq, dk, dv, dg, dbeta = blocks[0]
    else:
        dq, dk, dv, dg, dbeta = (
            mx.concatenate([blk[i] for blk in blocks[::-1]], axis=1) for i in range(5)
        )
    return dq, dk, dv, dg, dbeta, dinit


_MLX_DELTANET_TC_FWD_PREP_BODY = """
threadgroup float _tc_tile[64 * 64];
threadgroup float _tc_vec[12 * 64];
ma_dn_tc::fwd_prep_impl<{relaxed}>(
    q, k, v, g, beta, params, Mf, Rf, Eo, PUo, Ts, scW, scU,
    threadgroup_position_in_grid, thread_index_in_threadgroup, _tc_tile, _tc_vec);
"""

_MLX_DELTANET_TC_FWD_SCAN_BODY = """
threadgroup float _cs_S[D_STATE * ma_dn_tc::COSTATE_VT];
ma_dn_tc::fwd_scan_impl<{relaxed}>(
    Mf, Rf, Eo, PUo, init_state, carry, seq_chunks, params, out, final_state, ckpt_state, ckpt_scales,
    ckpt_anchors, threadgroup_position_in_grid, thread_index_in_threadgroup, _cs_S);
"""

# Chunk-parallel Gated DeltaNet forward on Metal 4 tensor ops (gated_deltanet_tc.metal)
# instead of the wy_solve + token-stepping chunk kernels.
_MLX_DELTANET_CHUNK_FWD_TIERS: frozenset[str] = frozenset({"TIER_M1", "TIER_M2_M4", "TIER_M5"})


def _run_mlx_deltanet_chunk_fwd(
    q_p: Any,
    k_p: Any,
    v_p: Any,
    g_p: Any,
    beta_p: Any,
    init_f32: Any | None,
    *,
    eff_scale: float,
    quant_mode: str,
    anchor_every: int,
    seed: int,
    kernel_dtype: Any,
    upcast: bool,
    relaxed: bool,
    effective_tier: str,
    io_dtype: IODtypeName,
    requested_tier: str,
    seq_chunks: Any | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Chunk-parallel Gated DeltaNet forward on padded inputs.

    Returns ``(out, final_state, ckpt_state, ckpt_scales, ckpt_anchors)``: ``out`` in the
    kernel IO dtype, ``final_state`` fp32 ``(b, H, K, V)``, checkpoints in the layout the
    backward kernels decode. ``init_f32`` is the fp32 initial state or ``None``. With
    ``seq_chunks`` (packed ``b = 1`` varlen batch), initial / final states are per
    sequence.
    """
    bsz, t_pad, h_k, k_dim = (int(d) for d in q_p.shape)
    h_v, v_dim = int(v_p.shape[2]), int(v_p.shape[3])
    nc = t_pad // 64
    f32 = mx.float32
    rtag = "true" if relaxed else "false"
    ins = [q_p, k_p, v_p, g_p, beta_p]
    if upcast:
        # Shaders without native bfloat: run the tensor-op prep in fp32.
        ins = [a.astype(f32) for a in ins]

    def get(
        pass_kind: str, entry: str, body: str, names_in: list[str], names_out: list[str], quant: str
    ) -> Any:
        kern, hit = _get_mlx_deltanet_kernel(
            f"{pass_kind}_r{int(relaxed)}",
            f"{entry}_r{int(relaxed)}",
            body.format(relaxed=rtag),
            names_in,
            names_out,
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            v_dim=v_dim,
            k_dim=k_dim,
            state_quant_mode=quant,
            has_varlen=False,
            shader_file="gated_deltanet_tc.metal",
        )
        record_dispatch(
            op_name="gated_deltanet",
            pass_kind="fwd",
            framework="mlx",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="tensor_ops",
            cache_hit=hit,
        )
        return kern

    prep = get(
        "tc_fwd_prep",
        "deltanet_tc_fwd_prep",
        _MLX_DELTANET_TC_FWD_PREP_BODY,
        ["q", "k", "v", "g", "beta", "dep", "params"],
        ["Mf", "Rf", "Eo", "PUo", "Ts", "scW", "scU"],
        "none",
    )
    scan = get(
        "tc_fwd_scan",
        "deltanet_tc_fwd_scan",
        _MLX_DELTANET_TC_FWD_SCAN_BODY,
        ["Mf", "Rf", "Eo", "PUo", "init_state", "carry", "seq_chunks", "params"],
        ["out", "final_state", "ckpt_state", "ckpt_scales", "ckpt_anchors"],
        quant_mode,
    )
    int8 = quant_mode == "int8_sym_g64"
    safe_anchor = anchor_every if anchor_every > 0 else 8
    if int8:
        num_anchors = _ceil_div(nc, safe_anchor)
        ckpt_bytes = (
            bsz * nc * h_v * v_dim * k_dim
            + bsz * nc * h_v * v_dim * (k_dim // 64) * 2
            + bsz * num_anchors * h_v * v_dim * k_dim * 4
        )
    else:
        ckpt_bytes = bsz * nc * h_v * v_dim * k_dim * (4 if io_dtype == "fp32" else 2)
    get_memory_ledger().update_training_checkpoints(ckpt_bytes)

    vt = 32
    per_chunk = (
        4
        * bsz
        * (
            h_v * (k_dim * k_dim + k_dim * v_dim + 64 * k_dim + 64 * v_dim)
            + h_k * (4096 + 64 * k_dim + 64 * v_dim)
        )
    )
    nb = _mlx_deltanet_block_chunks(nc, per_chunk, safe_anchor if int8 else 1)
    nseq = int(seq_chunks.shape[0]) - 2 if seq_chunks is not None else 0
    lanes = nseq if seq_chunks is not None else bsz
    seq_k = seq_chunks if seq_chunks is not None else mx.zeros((1,), dtype=mx.int32)
    zero = mx.zeros((1,), dtype=f32)
    # Dense: each block starts from the previous block's final state (passed as init).
    # Varlen: init stays the per-sequence input and the previous final state is the carry.
    state = init_f32
    outs: list[Any] = []
    cks: list[tuple[Any, Any, Any]] = []
    for c0, c1 in _mlx_block_starts(nc, nb):
        nbk = c1 - c0
        t0, t1 = c0 * 64, c1 * 64
        blk_params = mx.array(
            [bsz, nbk * 64, nbk, h_v, h_k, _f32_to_u32_bits(eff_scale)], dtype=mx.uint32
        )
        dep = state if state is not None else mx.zeros((1,), dtype=f32)
        m_f, r_f, e_o, pu_o, *_scratch = prep(
            inputs=[*(a[:, t0:t1] for a in ins), dep, blk_params],
            grid=(nbk * 128, h_k, bsz),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (bsz, nbk, h_v, k_dim, k_dim),
                (bsz, nbk, h_v, k_dim, v_dim),
                (bsz, nbk, h_v, 64, k_dim),
                (bsz, nbk, h_v, 64, v_dim),
                (bsz, nbk, h_k, 64, 64),
                (bsz, nbk, h_k, 64, k_dim),
                (bsz, nbk, h_k, 64, v_dim),
            ],
            output_dtypes=[f32] * 7,
        )
        if int8:
            st_shape: tuple[int, ...] = (bsz, nbk, h_v, v_dim, k_dim)
            st_dt = mx.int8
            sc_shape: tuple[int, ...] = (bsz, nbk, h_v, v_dim, k_dim // 64)
            an_shape: tuple[int, ...] = (bsz, _ceil_div(nbk, safe_anchor), h_v, v_dim, k_dim)
        else:
            st_shape, st_dt, sc_shape, an_shape = (
                (bsz, nbk, h_v, v_dim, k_dim),
                kernel_dtype,
                (1,),
                (1,),
            )
        if seq_chunks is not None:
            init_in, carry_in = init_f32, state
        else:
            init_in, carry_in = state, None
        scan_params = mx.array(
            [
                bsz,
                nbk * 64,
                nbk,
                h_v,
                1 if init_in is not None else 0,
                c0,
                anchor_every,
                seed,
                nseq,
            ],
            dtype=mx.uint32,
        )
        out_b, state, ck_st, ck_sc, ck_an = scan(
            inputs=[
                m_f,
                r_f,
                e_o,
                pu_o,
                init_in if init_in is not None else zero,
                carry_in if carry_in is not None else zero,
                seq_k,
                scan_params,
            ],
            grid=((v_dim // vt) * 128, h_v, lanes),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (bsz, nbk * 64, h_v, v_dim),
                (lanes, h_v, k_dim, v_dim),
                st_shape,
                sc_shape,
                an_shape,
            ],
            output_dtypes=[kernel_dtype, f32, st_dt, mx.float16, f32],
        )
        outs.append(out_b)
        cks.append((ck_st, ck_sc, ck_an))

    def cat(parts: list[Any]) -> Any:
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)

    out = cat(outs)
    ckpt_st = cat([c[0] for c in cks])
    ckpt_sc = cks[0][1] if not int8 else cat([c[1] for c in cks])
    ckpt_an = cks[0][2] if not int8 else cat([c[2] for c in cks])
    fin = state
    return out, fin, ckpt_st, ckpt_sc, ckpt_an


def _compute_mlx_deltanet_hybrid_intra(
    q_p: Any,
    k_p: Any,
    gamma_out: Any,
    v_new_out: Any,
    out_inter: Any,
    *,
    eff_scale: float,
    num_chunks: int,
    h_v: int,
    h_k: int,
    exact_fp32: bool = False,
) -> Any:
    bsz, t_pad, _, k_dim = (int(d) for d in q_p.shape)
    v_dim = int(v_new_out.shape[3])
    heads_per_group = h_v // h_k

    Q_c = mx.transpose(
        (q_p.astype(mx.float32) * eff_scale).reshape(bsz, num_chunks, 64, h_k, k_dim),
        (0, 1, 3, 2, 4),
    )
    K_c = mx.transpose(
        k_p.astype(mx.float32).reshape(bsz, num_chunks, 64, h_k, k_dim),
        (0, 1, 3, 2, 4),
    )
    QK = _mlx_matmul(Q_c, mx.swapaxes(K_c, -1, -2), exact_fp32=exact_fp32)
    if heads_per_group > 1:
        QK = mx.repeat(QK, heads_per_group, axis=2)

    gam_c = mx.transpose(gamma_out.reshape(bsz, num_chunks, 64, h_v), (0, 1, 3, 2))
    idx = mx.arange(64)
    incl_mask = idx[:, None] >= idx[None, :]
    diff = mx.where(incl_mask, gam_c[..., :, None] - gam_c[..., None, :], 0.0)
    decay_incl = mx.exp(mx.clip(diff, -88.0, 0.0)) * incl_mask.astype(mx.float32)

    v_new_c = mx.transpose(v_new_out.reshape(bsz, num_chunks, 64, h_v, v_dim), (0, 1, 3, 2, 4))
    intra_c = _mlx_matmul(QK * decay_incl, v_new_c, exact_fp32=exact_fp32)
    intra_flat = mx.transpose(intra_c, (0, 1, 3, 2, 4)).reshape(bsz, t_pad, h_v, v_dim)
    return out_inter + intra_flat


def mlx_gated_deltanet(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    scale: float | None = None,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    chunk_size: int = 64,
    cu_seqlens: Any | None = None,
    checkpoint_policy: CheckpointPolicy | None = None,
) -> Any:
    """Dispatch Chunked Gated DeltaNet on MLX with @mx.custom_function + .vjp."""
    del chunk_size
    cfg = get_config()
    orig_dtype = v.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "gated_deltanet")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    batch, seq_len, h_k, k_dim = (int(d) for d in q.shape)
    h_v, v_dim = int(v.shape[2]), int(v.shape[3])
    heads_per_group = h_v // h_k
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)
    scale_bits = _f32_to_u32_bits(eff_scale)
    has_varlen = cu_seqlens is not None
    has_init = initial_state is not None

    if batch == 0 or seq_len == 0:
        if cu_seqlens is not None and cfg.check_faults:
            _check_cu_seqlens_faults_mlx(cu_seqlens, seq_len, "gated_deltanet")
        empty_out = mx.zeros_like(v)
        if return_final_state:
            sb = (
                int(initial_state.shape[0])
                if initial_state is not None
                else (max(int(cu_seqlens.shape[0]) - 1, 0) if cu_seqlens is not None else batch)
            )
            if initial_state is not None and seq_len == 0:
                pm0 = _compute_mlx_varlen_passthrough_mask(
                    cu_seqlens,
                    None,
                    seq_len=0,
                    state_batch=sb,
                    per_batch_state=False,
                )
                fin_e = (
                    _apply_mlx_state_passthrough(mx.zeros_like(initial_state), initial_state, pm0)
                    if has_varlen
                    else initial_state
                )
            else:
                fin_e = mx.zeros((sb, h_v, k_dim, v_dim), dtype=orig_dtype)
            return empty_out, fin_e
        return empty_out

    # Differentiable fp32 Q/K L2-normalization prior to custom_function
    if use_qk_l2norm_in_kernel:
        qf = q.astype(mx.float32)
        kf = k.astype(mx.float32)
        q_prep = (qf * mx.rsqrt(mx.sum(qf * qf, axis=-1, keepdims=True) + 1e-6)).astype(orig_dtype)
        k_prep = (kf * mx.rsqrt(mx.sum(kf * kf, axis=-1, keepdims=True) + 1e-6)).astype(orig_dtype)
    else:
        q_prep = q
        k_prep = k

    g_io = g.astype(orig_dtype) if g.dtype != orig_dtype else g
    beta_io = beta.astype(orig_dtype) if beta.dtype != orig_dtype else beta

    pad_len = (64 - (seq_len % 64)) % 64
    t_pad = seq_len + pad_len
    num_chunks = t_pad // 64

    seq_id_arr, bndry_arr, num_state_seqs = _run_mlx_varlen_tile_map(
        cu_seqlens,
        None,
        batch=batch,
        seq_len=seq_len,
        t_pad=t_pad,
        num_chunks=num_chunks,
        init_state=initial_state,
        effective_tier=effective_tier,
        requested_tier=requested_tier,
        check_faults=cfg.check_faults,
        op_name="gated_deltanet",
    )
    state_batch = int(initial_state.shape[0]) if initial_state is not None else num_state_seqs
    passthrough_mask = _compute_mlx_varlen_passthrough_mask(
        cu_seqlens,
        seq_id_arr,
        seq_len=seq_len,
        state_batch=state_batch,
        per_batch_state=False,
    )
    quant_mode, anchor_every, seed_u32 = _resolve_ckpt_mode(
        checkpoint_policy, k_dim, cfg.disable_state_quant
    )
    use_fused = should_use_fused_tiles(v_dim, k_dim, 64, cfg)
    tc_dims = k_dim in (64, 128) and v_dim in (64, 128)
    num_seqs = int(cu_seqlens.shape[0]) - 1 if cu_seqlens is not None else 0
    # Varlen batches run the tensor-op kernels on a packed layout (each sequence padded
    # to whole chunks), whose checkpoints only the tensor-op backward reads, so both
    # directions must take it.
    use_tc_varlen = (
        has_varlen
        and tc_dims
        and num_seqs > 0
        and (initial_state is None or int(initial_state.shape[0]) == num_seqs)
        and effective_tier in _MLX_DELTANET_CHUNK_FWD_TIERS
        and effective_tier in _MLX_DELTANET_CHUNK_BWD_TIERS
    )
    use_tc_fwd = use_tc_varlen or (
        not has_varlen and effective_tier in _MLX_DELTANET_CHUNK_FWD_TIERS and tc_dims
    )
    vl = _mlx_varlen_chunk_layout(cu_seqlens, seq_len) if use_tc_varlen else None

    def _pad_4d(arr: Any) -> Any:
        return arr if pad_len == 0 else mx.pad(arr, [(0, 0), (0, pad_len), (0, 0), (0, 0)])

    def _pad_3d(arr: Any) -> Any:
        return arr if pad_len == 0 else mx.pad(arr, [(0, 0), (0, pad_len), (0, 0)])

    def _dn_fwd_raw(
        q_in: Any,
        k_in: Any,
        v_in: Any,
        g_in: Any,
        beta_in: Any,
        init_in: Any | None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        q_p = _pad_4d(q_in)
        k_p = _pad_4d(k_in)
        v_p = _pad_4d(v_in)
        g_p = _pad_3d(g_in)
        beta_p = _pad_3d(beta_in)

        dummy_io = mx.zeros((1,), dtype=kernel_dtype)
        q_k = _to_kernel_io(q_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        k_k = _to_kernel_io(k_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        v_k = _to_kernel_io(v_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        g_k = _to_kernel_io(g_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        b_k = _to_kernel_io(beta_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        init_k = (
            _to_kernel_io(init_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if init_in is not None
            else dummy_io
        )
        seq_k = seq_id_arr if seq_id_arr is not None else mx.zeros((1,), dtype=mx.int32)
        bnd_k = bndry_arr if bndry_arr is not None else mx.zeros((1,), dtype=mx.uint8)

        params = mx.array(
            [
                batch,
                seq_len,
                t_pad,
                num_chunks,
                h_v,
                heads_per_group,
                scale_bits,
                0,
                1 if has_init else 0,
                1 if return_final_state else 0,
                anchor_every,
                seed_u32,
            ],
            dtype=mx.uint32,
        )

        if use_tc_fwd:
            if vl is not None:
                q_p, k_p, v_p, g_p, beta_p = (
                    _mlx_varlen_gather(a, vl["src"], vl["src_ok"])
                    for a in (q_in, k_in, v_in, g_in, beta_in)
                )
            out, raw_fin, ckpt_st, ckpt_sc, ckpt_an = _run_mlx_deltanet_chunk_fwd(
                q_p,
                k_p,
                v_p,
                g_p,
                beta_p,
                init_in.astype(mx.float32) if init_in is not None else None,
                eff_scale=eff_scale,
                quant_mode=quant_mode,
                anchor_every=anchor_every,
                seed=seed_u32,
                kernel_dtype=kernel_dtype,
                upcast=bitcast_bf16,
                relaxed=not _use_full_fp32_tensor_ops(orig_dtype),
                effective_tier=effective_tier,
                io_dtype=io_dtype,
                requested_tier=requested_tier,
                seq_chunks=vl["seq_chunks"] if vl is not None else None,
            )
            out = _from_kernel_io(out, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
            if vl is not None:
                out = _mlx_varlen_gather(out, vl["pos"], vl["pos_ok"])
            else:
                out = out[:, :seq_len, :, :]
            if return_final_state:
                fin = raw_fin.astype(orig_dtype)
            else:
                fin = mx.zeros((1,), dtype=orig_dtype)
            if cfg.check_faults:
                _check_mlx_finite((out, fin) if return_final_state else (out,), "gated_deltanet")
            return out, fin, ckpt_st, ckpt_sc, ckpt_an

        # Stage 1: WY Solve
        wy_kernel, wy_hit = _get_mlx_deltanet_kernel(
            "wy_solve_fwd",
            "deltanet_wy_solve_fwd",
            _MLX_DELTANET_WY_BODY,
            ["k_in", "v_in", "g_in", "beta_in", "seq_id", "params"],
            ["W_out", "U_out", "gamma_out"],
            effective_tier=effective_tier,
            io_dtype=io_dtype,
            v_dim=v_dim,
            k_dim=k_dim,
            state_quant_mode=quant_mode,
            has_varlen=has_varlen,
        )
        record_dispatch(
            op_name="gated_deltanet",
            pass_kind="wy_solve_fwd",
            framework="mlx",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=wy_hit,
        )
        W_out, U_out, gamma_out = wy_kernel(
            inputs=[k_k, v_k, g_k, b_k, seq_k, params],
            grid=(num_chunks * 128, h_v, batch),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (batch, t_pad, h_v, k_dim),
                (batch, t_pad, h_v, v_dim),
                (batch, t_pad, h_v),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )

        fin_shape = (
            (state_batch, h_v, k_dim, v_dim) if (return_final_state and state_batch > 0) else (1,)
        )
        ckpt_st_shape: tuple[int, ...]
        ckpt_sc_shape: tuple[int, ...]
        ckpt_an_shape: tuple[int, ...]
        if quant_mode == "int8_sym_g64":
            ckpt_st_shape = (batch, num_chunks, h_v, v_dim, k_dim)
            ckpt_st_dt = mx.int8
            ckpt_sc_shape = (batch, num_chunks, h_v, v_dim, k_dim // 64)
            num_anchors = _ceil_div(num_chunks, max(anchor_every, 1))
            ckpt_an_shape = (batch, num_anchors, h_v, v_dim, k_dim)
            ckpt_bytes = (
                math.prod(ckpt_st_shape)
                + math.prod(ckpt_sc_shape) * 2
                + math.prod(ckpt_an_shape) * 4
            )
        else:
            ckpt_st_shape = (batch, num_chunks, h_v, v_dim, k_dim)
            ckpt_st_dt = kernel_dtype
            ckpt_sc_shape = (1,)
            ckpt_an_shape = (1,)
            elem_b = 4 if io_dtype == "fp32" else 2
            ckpt_bytes = math.prod(ckpt_st_shape) * elem_b

        get_memory_ledger().update_training_checkpoints(ckpt_bytes)

        if use_fused:
            fused_bout = min(min(v_dim, max(1, 2048 // k_dim)), 32)
            f_kernel, f_hit = _get_mlx_deltanet_kernel(
                "fused_fwd",
                "deltanet_fused_chunk_fwd",
                _MLX_DELTANET_FUSED_FWD_BODY,
                [
                    "q_in",
                    "k_in",
                    "v_in",
                    "g_in",
                    "beta_in",
                    "W_in",
                    "U_in",
                    "gamma_in",
                    "init_state",
                    "seq_id",
                    "chunk_has_boundary",
                    "params",
                ],
                ["out", "final_state", "ckpt_state", "ckpt_scales", "ckpt_anchors"],
                effective_tier=effective_tier,
                io_dtype=io_dtype,
                v_dim=v_dim,
                k_dim=k_dim,
                state_quant_mode=quant_mode,
                has_varlen=has_varlen,
            )
            record_dispatch(
                op_name="gated_deltanet",
                pass_kind="fused_fwd",
                framework="mlx",
                requested_tier=requested_tier,
                executed_tier=effective_tier,
                execution_path="fused_tiles",
                cache_hit=f_hit,
            )
            lk: dict[str, Any] = {
                "inputs": [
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
                ],
                "grid": (_ceil_div(v_dim, fused_bout) * 128, h_v, batch),
                "threadgroup": (128, 1, 1),
                "output_shapes": [
                    (batch, t_pad, h_v, v_dim),
                    fin_shape,
                    ckpt_st_shape,
                    ckpt_sc_shape,
                    ckpt_an_shape,
                ],
                "output_dtypes": [
                    kernel_dtype,
                    kernel_dtype,
                    ckpt_st_dt,
                    mx.float16,
                    mx.float32,
                ],
            }
            if has_varlen and return_final_state:
                lk["init_value"] = 0
            raw_out, raw_fin, ckpt_st, ckpt_sc, ckpt_an = f_kernel(**lk)
            out = _from_kernel_io(raw_out, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)[
                :, :seq_len, :, :
            ]
        else:
            b_out = min(v_dim, max(1, 2048 // k_dim))
            ic_kernel, ic_hit = _get_mlx_deltanet_kernel(
                "inter_chunk_fwd",
                "deltanet_inter_chunk_fwd",
                _MLX_DELTANET_INTER_FWD_BODY,
                [
                    "q_in",
                    "k_in",
                    "v_in",
                    "g_in",
                    "beta_in",
                    "W_in",
                    "U_in",
                    "gamma_in",
                    "init_state",
                    "seq_id",
                    "chunk_has_boundary",
                    "params",
                ],
                [
                    "v_new_out",
                    "out_inter",
                    "final_state",
                    "ckpt_state",
                    "ckpt_scales",
                    "ckpt_anchors",
                ],
                effective_tier=effective_tier,
                io_dtype=io_dtype,
                v_dim=v_dim,
                k_dim=k_dim,
                state_quant_mode=quant_mode,
                has_varlen=has_varlen,
            )
            record_dispatch(
                op_name="gated_deltanet",
                pass_kind="inter_chunk_fwd",
                framework="mlx",
                requested_tier=requested_tier,
                executed_tier=effective_tier,
                execution_path="hybrid_matmul",
                cache_hit=ic_hit,
            )
            lk = {
                "inputs": [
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
                ],
                "grid": (_ceil_div(v_dim, b_out) * 128, h_v, batch),
                "threadgroup": (128, 1, 1),
                "output_shapes": [
                    (batch, t_pad, h_v, v_dim),
                    (batch, t_pad, h_v, v_dim),
                    fin_shape,
                    ckpt_st_shape,
                    ckpt_sc_shape,
                    ckpt_an_shape,
                ],
                "output_dtypes": [
                    mx.float32,
                    mx.float32,
                    kernel_dtype,
                    ckpt_st_dt,
                    mx.float16,
                    mx.float32,
                ],
            }
            if has_varlen and return_final_state:
                lk["init_value"] = 0
            v_new_out, out_inter, raw_fin, ckpt_st, ckpt_sc, ckpt_an = ic_kernel(**lk)
            out_f32 = _compute_mlx_deltanet_hybrid_intra(
                q_p,
                k_p,
                gamma_out,
                v_new_out,
                out_inter,
                eff_scale=eff_scale,
                num_chunks=num_chunks,
                h_v=h_v,
                h_k=h_k,
                exact_fp32=_use_exact_fp32_matmul(orig_dtype),
            )
            out = out_f32[:, :seq_len, :, :].astype(orig_dtype)

        if return_final_state:
            fin = (
                mx.zeros((state_batch, h_v, k_dim, v_dim), dtype=orig_dtype)
                if state_batch == 0
                else _from_kernel_io(raw_fin, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
            )
            if has_varlen and init_in is not None:
                fin = _apply_mlx_state_passthrough(fin, init_in, passthrough_mask)
        else:
            fin = mx.zeros((1,), dtype=orig_dtype)

        if cfg.check_faults:
            _check_mlx_finite((out, fin) if return_final_state else (out,), "gated_deltanet")
        return out, fin, ckpt_st, ckpt_sc, ckpt_an

    def _dn_bwd_raw(
        q_in: Any,
        k_in: Any,
        v_in: Any,
        g_in: Any,
        beta_in: Any,
        init_in: Any | None,
        dout_in: Any,
        dfin_in: Any | None,
        ckpt_st: Any,
        ckpt_sc: Any,
        ckpt_an: Any,
    ) -> tuple[Any, ...]:
        q_p = _pad_4d(q_in)
        k_p = _pad_4d(k_in)
        v_p = _pad_4d(v_in)
        g_p = _pad_3d(g_in)
        beta_p = _pad_3d(beta_in)
        dout_p = _pad_4d(dout_in)

        dummy_io = mx.zeros((1,), dtype=kernel_dtype)
        q_k = _to_kernel_io(q_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        k_k = _to_kernel_io(k_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        v_k = _to_kernel_io(v_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        g_k = _to_kernel_io(g_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        b_k = _to_kernel_io(beta_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        init_k = (
            _to_kernel_io(init_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if init_in is not None
            else dummy_io
        )
        dout_k = _to_kernel_io(dout_p, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        dfin_k = (
            _to_kernel_io(dfin_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
            if (return_final_state and dfin_in is not None)
            else dummy_io
        )
        seq_k = seq_id_arr if seq_id_arr is not None else mx.zeros((1,), dtype=mx.int32)
        bnd_k = bndry_arr if bndry_arr is not None else mx.zeros((1,), dtype=mx.uint8)

        params = mx.array(
            [
                batch,
                seq_len,
                t_pad,
                num_chunks,
                h_v,
                heads_per_group,
                scale_bits,
                0,
                1 if has_init else 0,
                1 if return_final_state else 0,
                anchor_every,
                seed_u32,
            ],
            dtype=mx.uint32,
        )

        use_chunk_bwd = use_tc_varlen or (
            not has_varlen and effective_tier in _MLX_DELTANET_CHUNK_BWD_TIERS and tc_dims
        )
        if use_chunk_bwd:
            if vl is not None:
                q_p, k_p, v_p, g_p, beta_p, dout_p = (
                    _mlx_varlen_gather(a, vl["src"], vl["src_ok"])
                    for a in (q_in, k_in, v_in, g_in, beta_in, dout_in)
                )
            s0 = (
                _from_kernel_io(ckpt_st, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
                if quant_mode != "int8_sym_g64"
                else _decode_mlx_mamba2_ckpt(
                    ckpt_st,
                    ckpt_sc,
                    ckpt_an,
                    quant_mode=quant_mode,
                    anchor_every=anchor_every,
                    orig_dtype=orig_dtype,
                    bitcast_bf16=bitcast_bf16,
                )
            )
            if vl is not None and quant_mode == "int8_sym_g64":
                # A sequence's first chunk starts from its exact initial state (the forward
                # did not round it), not from the int8 checkpoint.
                first = vl["chunk_first"].reshape(1, -1, 1, 1, 1)
                if init_in is not None:
                    s_first = mx.swapaxes(init_in.astype(s0.dtype), -1, -2)[vl["chunk_seq"]][None]
                else:
                    s_first = mx.zeros((1,), dtype=s0.dtype)
                s0 = mx.where(first, s_first, s0)
            dfin_c = dfin_in if (return_final_state and dfin_in is not None) else None
            tc_in = [q_p, k_p, v_p, g_p, beta_p, dout_p, s0]
            tc_io: IODtypeName = io_dtype
            if bitcast_bf16:
                # Shaders without native bfloat: run the tensor-op backward in fp32.
                tc_in = [a.astype(mx.float32) for a in tc_in]
                dfin_c = dfin_c.astype(mx.float32) if dfin_c is not None else None
                tc_io = "fp32"
            q_t, k_t, v_t, g_t, b_t, do_t, s0_t = tc_in
            dq_f32, dk_f32, dv_f32, dg_f32, dbeta_f32, dinit_f32 = _run_mlx_deltanet_chunk_bwd(
                q_t,
                k_t,
                v_t,
                g_t,
                b_t,
                do_t,
                dfin_c,
                s0_t,
                eff_scale=eff_scale,
                relaxed=not _use_full_fp32_tensor_ops(orig_dtype),
                effective_tier=effective_tier,
                io_dtype=tc_io,
                requested_tier=requested_tier,
                seq_chunks=vl["seq_chunks"] if vl is not None else None,
            )
            if vl is not None:
                dq_f32, dk_f32, dv_f32, dg_f32, dbeta_f32 = (
                    _mlx_varlen_gather(a, vl["pos"], vl["pos_ok"])
                    for a in (dq_f32, dk_f32, dv_f32, dg_f32, dbeta_f32)
                )
            dv_full = dv_f32.astype(orig_dtype)
        else:
            bwd_kernel, bwd_hit = _get_mlx_deltanet_kernel(
                "bwd",
                "deltanet_recompute_bwd",
                _MLX_DELTANET_BWD_BODY,
                [
                    "q_in",
                    "k_in",
                    "v_in",
                    "g_in",
                    "beta_in",
                    "init_state",
                    "dout",
                    "dfinal_state",
                    "ckpt_state",
                    "ckpt_scales",
                    "ckpt_anchors",
                    "seq_id",
                    "chunk_has_boundary",
                    "params",
                ],
                [
                    "dq_f32",
                    "dk_f32",
                    "dv",
                    "dg_f32",
                    "dbeta_f32",
                    "dinit_state_f32",
                ],
                effective_tier=effective_tier,
                io_dtype=io_dtype,
                v_dim=v_dim,
                k_dim=k_dim,
                state_quant_mode=quant_mode,
                has_varlen=has_varlen,
            )
            record_dispatch(
                op_name="gated_deltanet",
                pass_kind="bwd",
                framework="mlx",
                requested_tier=requested_tier,
                executed_tier=effective_tier,
                execution_path="metal",
                cache_hit=bwd_hit,
            )

            bwd_vtile = 8 if k_dim <= 64 else (4 if k_dim <= 128 else (2 if k_dim <= 256 else 1))
            dinit_shape = (
                tuple(int(d) for d in init_in.shape)
                if (init_in is not None and int(init_in.size) > 0)
                else (1,)
            )

            dq_f32, dk_f32, raw_dv, dg_f32, dbeta_f32, dinit_f32 = bwd_kernel(
                inputs=[
                    q_k,
                    k_k,
                    v_k,
                    g_k,
                    b_k,
                    init_k,
                    dout_k,
                    dfin_k,
                    mx.contiguous(ckpt_st),
                    mx.contiguous(ckpt_sc),
                    mx.contiguous(ckpt_an),
                    seq_k,
                    bnd_k,
                    params,
                ],
                grid=(_ceil_div(v_dim, bwd_vtile) * 256, h_v, batch),
                threadgroup=(256, 1, 1),
                output_shapes=[
                    (batch, t_pad, h_k, k_dim),
                    (batch, t_pad, h_k, k_dim),
                    (batch, t_pad, h_v, v_dim),
                    (batch, t_pad, h_v),
                    (batch, t_pad, h_v),
                    dinit_shape,
                ],
                output_dtypes=[
                    mx.float32,
                    mx.float32,
                    kernel_dtype,
                    mx.float32,
                    mx.float32,
                    mx.float32,
                ],
                init_value=0,
            )
            dv_full = _from_kernel_io(raw_dv, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)

        dq = dq_f32[:, :seq_len, :, :].astype(q_in.dtype)
        dk = dk_f32[:, :seq_len, :, :].astype(k_in.dtype)
        dv = dv_full[:, :seq_len, :, :]
        dg = dg_f32[:, :seq_len, :].astype(g_in.dtype)
        dbeta = dbeta_f32[:, :seq_len, :].astype(beta_in.dtype)

        grads: list[Any] = [dq, dk, dv, dg, dbeta]
        if init_in is not None:
            if int(init_in.size) == 0:
                dinit = mx.zeros_like(init_in)
            else:
                dinit = dinit_f32.astype(init_in.dtype)
                if has_varlen and return_final_state and dfin_in is not None:
                    dinit = _apply_mlx_state_passthrough(dinit, dfin_in, passthrough_mask)
            grads.append(dinit)

        if cfg.check_faults:
            _check_mlx_finite(tuple(grads), "gated_deltanet_bwd")
        return tuple(grads)

    def _dn_fn_impl(*primals: Any) -> Any:
        q_i, k_i, v_i, g_i, b_i = primals[:5]
        init_i = primals[5] if has_init else None
        out, fin, ckpt_st, ckpt_sc, ckpt_an = _dn_fwd_raw(q_i, k_i, v_i, g_i, b_i, init_i)
        return (
            out,
            fin,
            mx.stop_gradient(ckpt_st),
            mx.stop_gradient(ckpt_sc),
            mx.stop_gradient(ckpt_an),
        )

    def _dn_fn_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        q_i, k_i, v_i, g_i, b_i = primals[:5]
        init_i = primals[5] if has_init else None
        c_out, c_fin = cotangents[0], cotangents[1]
        o_out, o_fin, ckpt_st, ckpt_sc, ckpt_an = outputs
        dout = c_out if c_out is not None else mx.zeros_like(o_out)
        dfin = (
            (c_fin if c_fin is not None else mx.zeros_like(o_fin)) if return_final_state else None
        )
        return _dn_bwd_raw(q_i, k_i, v_i, g_i, b_i, init_i, dout, dfin, ckpt_st, ckpt_sc, ckpt_an)

    _dn_fn: Any = mx.custom_function(_dn_fn_impl)
    _dn_fn.vjp(_dn_fn_vjp)

    dn_args: list[Any] = [q_prep, k_prep, v, g_io, beta_io]
    if initial_state is not None:
        dn_args.append(initial_state)

    out_f, fin_f, _cs, _csc, _can = _dn_fn(*dn_args)
    if return_final_state:
        return out_f, fin_f
    return out_f


def mlx_gated_deltanet_step(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    state: Any,
    *,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Any, Any]:
    """Dispatch single-step L=1 Gated DeltaNet decode update on MLX."""
    cfg = get_config()
    orig_dtype = v.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "gated_deltanet_step")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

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

    kernel, cache_hit = _get_mlx_deltanet_kernel(
        "step",
        "deltanet_decode_step",
        _MLX_DELTANET_STEP_BODY,
        ["q_in", "k_in", "v_in", "g_in", "beta_in", "state_in", "params"],
        ["out", "next_state"],
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        v_dim=v_dim,
        k_dim=k_dim,
        state_quant_mode="none",
        has_varlen=False,
    )
    record_dispatch(
        op_name="gated_deltanet_step",
        pass_kind="step",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )

    if batch == 0:
        empty_o = mx.zeros((0, h_v, v_dim), dtype=orig_dtype)
        return (mx.expand_dims(empty_o, axis=1) if squeeze_seq else empty_o), mx.zeros_like(state)

    g_io = g_2d.astype(orig_dtype) if g_2d.dtype != orig_dtype else g_2d
    beta_io = beta_2d.astype(orig_dtype) if beta_2d.dtype != orig_dtype else beta_2d

    q_k = _to_kernel_io(q_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    k_k = _to_kernel_io(k_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    v_k = _to_kernel_io(v_3d, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    g_k = _to_kernel_io(g_io, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    b_k = _to_kernel_io(beta_io, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    st_k = _to_kernel_io(state, bitcast_bf16=bitcast_bf16, force_contiguous=True)

    params = mx.array(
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
        dtype=mx.uint32,
    )

    raw_out, raw_next = kernel(
        inputs=[q_k, k_k, v_k, g_k, b_k, st_k, params],
        grid=(_ceil_div(v_dim, 8) * 32, h_v * 8, batch),
        threadgroup=(32, 8, 1),
        output_shapes=[(batch, h_v, v_dim), (batch, h_v, k_dim, v_dim)],
        output_dtypes=[kernel_dtype, kernel_dtype],
    )
    out_3d = _from_kernel_io(raw_out, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
    next_st = _from_kernel_io(raw_next, orig_dtype=state.dtype, bitcast_bf16=bitcast_bf16)
    if cfg.check_faults:
        _check_mlx_finite((out_3d, next_st), "gated_deltanet_step")
    return (mx.expand_dims(out_3d, axis=1) if squeeze_seq else out_3d), next_st


_MLX_DELTANET_BLOCK_STEP_INPUTS = [
    "qkv",
    "a_in",
    "b_in",
    "conv_state",
    "conv_weight",
    "conv_bias",
    "A",
    "dt_bias",
    "state_in",
    "params",
]


def mlx_gated_deltanet_block_step(
    qkv: Any,
    a: Any,
    b: Any,
    conv_state: Any,
    state: Any,
    conv_weight: Any,
    conv_bias: Any | None = None,
    gate: Any | None = None,
    *,
    A: Any | None = None,
    dt_bias: Any | None = None,
    beta_sigmoid: bool = True,
    beta_scale: float = 1.0,
    conv_activation: str = "silu",
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    rmsnorm: bool = True,
    norm_weight: Any | None = None,
    norm_eps: float = 1e-5,
    cfg: RuntimeConfig | None = None,
) -> tuple[Any, Any, Any]:
    """Dispatch the fused Gated DeltaNet block decode step on MLX.

    One kernel replaces the ``causal_conv1d_update`` over ``[q | k | v]``, the decay / beta
    activations and ``gated_deltanet_step``; the per-head gated RMSNorm follows as a second
    dispatch in the same call.
    """
    if cfg is None:
        cfg = get_config()
    orig_dtype = qkv.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "gated_deltanet_block_step")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    batch, h_v, k_dim, v_dim = (int(d) for d in state.shape)
    val_dim = h_v * v_dim
    conv_ch, conv_width = int(conv_weight.shape[0]), int(conv_weight.shape[1])
    h_k = (conv_ch - val_dim) // (2 * k_dim)
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    kernel, cache_hit = _get_mlx_deltanet_kernel(
        "block_step",
        "deltanet_block_decode_step",
        _MLX_DELTANET_BLOCK_STEP_BODY,
        _MLX_DELTANET_BLOCK_STEP_INPUTS,
        ["out", "next_conv", "next_state"],
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        v_dim=v_dim,
        k_dim=k_dim,
        state_quant_mode="none",
        has_varlen=False,
    )
    if cfg.profile_dispatch:
        record_dispatch(
            op_name="gated_deltanet_block_step",
            pass_kind="block_step",
            framework="mlx",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

    if batch == 0:
        return (
            mx.zeros((0, val_dim), dtype=orig_dtype),
            mx.zeros_like(conv_state),
            mx.zeros_like(state),
        )

    params_key = (
        "gdn",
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
    params = _MLX_BLOCK_STEP_PARAMS.get(params_key)
    if params is None:
        params = mx.array(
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
            dtype=mx.uint32,
        )
        mx.eval(params)
        if len(_MLX_BLOCK_STEP_PARAMS) >= 64:
            _MLX_BLOCK_STEP_PARAMS.clear()
        _MLX_BLOCK_STEP_PARAMS[params_key] = params

    f32 = mx.float32
    a_io = a if a.dtype == orig_dtype else a.astype(orig_dtype)
    b_io = b if b.dtype == orig_dtype else b.astype(orig_dtype)
    dummy_io = mx.zeros((1,), dtype=kernel_dtype)
    if bitcast_bf16:
        qkv_k = _to_kernel_io(qkv, bitcast_bf16=True, force_contiguous=True)
        a_k = _to_kernel_io(a_io, bitcast_bf16=True, force_contiguous=True)
        b_k = _to_kernel_io(b_io, bitcast_bf16=True, force_contiguous=True)
        cs_k = _to_kernel_io(conv_state, bitcast_bf16=True, force_contiguous=True)
        cw_k = _to_kernel_io(conv_weight, bitcast_bf16=True, force_contiguous=True)
        cb_k = (
            _to_kernel_io(conv_bias, bitcast_bf16=True, force_contiguous=True)
            if conv_bias is not None
            else dummy_io
        )
        st_k = _to_kernel_io(state, bitcast_bf16=True, force_contiguous=True)
    else:
        # The kernel is built with ensure_row_contiguous, so views are compacted by MLX.
        qkv_k, a_k, b_k, cs_k, cw_k, st_k = qkv, a_io, b_io, conv_state, conv_weight, state
        cb_k = conv_bias if conv_bias is not None else dummy_io
    if A is None:
        A_f32 = mx.zeros((1,), dtype=f32)
    else:
        A_f32 = A if A.dtype == f32 else A.astype(f32)
    if A is None or dt_bias is None:
        dtb_f32 = mx.zeros((1,), dtype=f32)
    else:
        dtb_f32 = dt_bias if dt_bias.dtype == f32 else dt_bias.astype(f32)

    raw_out, raw_conv, raw_state = kernel(
        inputs=[qkv_k, a_k, b_k, cs_k, cw_k, cb_k, A_f32, dtb_f32, st_k, params],
        grid=(_ceil_div(v_dim, 8) * 32, h_v * 8, batch),
        threadgroup=(32, 8, 1),
        output_shapes=[
            (batch, val_dim),
            (batch, conv_ch, conv_width - 1),
            (batch, h_v, k_dim, v_dim),
        ],
        output_dtypes=[kernel_dtype, kernel_dtype, kernel_dtype],
    )
    if rmsnorm:
        # The norm reduces over a head, which spans threadgroups of the step kernel, so it
        # runs as a second dispatch of the rmsnorm_gated forward kernel. A weight shared by
        # all heads is addressed by treating every head as a row.
        shared_w = norm_weight is not None and int(norm_weight.shape[0]) == v_dim
        rows, cols = (batch * h_v, v_dim) if shared_w else (batch, val_dim)
        norm_kernel, _ = _get_rmsnorm_fwd_kernel(effective_tier, io_dtype, True)
        norm_key = ("gdn_norm", rows, cols, v_dim, norm_eps, gate is None, norm_weight is None)
        norm_params = _MLX_BLOCK_STEP_PARAMS.get(norm_key)
        if norm_params is None:
            norm_params = mx.array(
                [
                    rows,
                    cols,
                    v_dim,
                    _f32_to_u32_bits(norm_eps),
                    1 if gate is not None else 0,
                    1 if norm_weight is not None else 0,
                ],
                dtype=mx.uint32,
            )
            mx.eval(norm_params)
            _MLX_BLOCK_STEP_PARAMS[norm_key] = norm_params
        if gate is None:
            z_k = dummy_io
        else:
            gate_io = gate if gate.dtype == orig_dtype else gate.astype(orig_dtype)
            z_k = _to_kernel_io(gate_io, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if norm_weight is None:
            w_k = dummy_io
        else:
            w_io = (
                norm_weight if norm_weight.dtype == orig_dtype else norm_weight.astype(orig_dtype)
            )
            w_k = w_io.view(mx.uint16) if bitcast_bf16 else w_io
        raw_out, _rstd = norm_kernel(
            inputs=[raw_out, z_k, w_k, norm_params],
            grid=((cols // v_dim) * _RMSNORM_TG_SIZE, rows, 1),
            threadgroup=(_RMSNORM_TG_SIZE, 1, 1),
            output_shapes=[(batch, val_dim), (rows, cols // v_dim)],
            output_dtypes=[kernel_dtype, mx.float32],
        )

    if bitcast_bf16:
        out = raw_out.view(mx.bfloat16)
        next_conv = raw_conv.view(mx.bfloat16)
        next_state = raw_state.view(mx.bfloat16)
    else:
        out, next_conv, next_state = raw_out, raw_conv, raw_state
    if not rmsnorm and gate is not None:
        gate_f32 = gate.astype(f32)
        out = (out.astype(f32) * gate_f32 * mx.sigmoid(gate_f32)).astype(orig_dtype)

    if cfg.check_faults:
        _check_mlx_finite((out, next_state), "gated_deltanet_block_step")
    return out, next_conv, next_state


def mlx_mamba2_quant_step(
    u_in: Any,
    qweight: Any,
    w_scales: Any,
    w_zeros: Any,
    A: Any,
    state: Any,
    *,
    dt: Any | None = None,
    B: Any | None = None,
    C: Any | None = None,
    D: Any | None = None,
    z: Any | None = None,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, math.inf),
    ngroups: int = 8,
) -> tuple[Any, Any]:
    """Dispatch Stage 3 fused group-64 uint4_asym_g64 GEMV + Mamba-2 L=1 step on MLX."""
    cfg = get_config()
    orig_dtype = u_in.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "mamba2_quant_step")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    batch, d_in = int(u_in.shape[0]), int(u_in.shape[1])
    _, nheads, head_dim, d_state = (int(d) for d in state.shape)
    fused_bc_dt = dt is None and B is None and C is None
    eff_ngroups = ngroups if fused_bc_dt else int(B.shape[1])  # type: ignore[union-attr]
    heads_per_group = nheads // eff_ngroups
    d_mode = 0 if D is None else (1 if int(D.ndim) == 1 else 2)

    kernel, cache_hit = _get_mlx_mamba2_kernel(
        "quant_step",
        "mamba2_quant_decode_step",
        _MLX_MAMBA2_QUANT_STEP_BODY,
        [
            "u_in",
            "qweight",
            "w_scales",
            "w_zeros",
            "dt_in",
            "A",
            "B_mat",
            "C_mat",
            "state_in",
            "D_ptr",
            "z_in",
            "dt_bias",
            "params",
        ],
        ["out", "next_state"],
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
        d_state=d_state,
        state_quant_mode="none",
        has_varlen=False,
    )
    record_dispatch(
        op_name="mamba2_quant_step",
        pass_kind="quant_step",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )

    if batch == 0:
        return mx.zeros((0, nheads, head_dim), dtype=orig_dtype), mx.zeros_like(state)

    dummy_io = mx.zeros((1,), dtype=kernel_dtype)
    u_k = _to_kernel_io(u_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    qw_u8 = mx.contiguous(qweight).view(mx.uint8)
    sc_h = mx.contiguous(w_scales.astype(mx.float16))
    zp_h = mx.contiguous(w_zeros.astype(mx.float16))
    A_f32 = mx.contiguous(A.astype(mx.float32))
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
        mx.contiguous(D.astype(mx.float32)) if D is not None else mx.zeros((1,), dtype=mx.float32)
    )
    z_k = (
        _to_kernel_io(z, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        if z is not None
        else dummy_io
    )
    dtb_f32 = (
        mx.contiguous(dt_bias.astype(mx.float32))
        if dt_bias is not None
        else mx.zeros((1,), dtype=mx.float32)
    )

    params = mx.array(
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
        dtype=mx.uint32,
    )

    grid = (
        (32, nheads * 8, batch) if fused_bc_dt else (_ceil_div(head_dim, 8) * 32, nheads * 8, batch)
    )
    raw_out, raw_next = kernel(
        inputs=[u_k, qw_u8, sc_h, zp_h, dt_k, A_f32, B_k, C_k, st_k, D_f32, z_k, dtb_f32, params],
        grid=grid,
        threadgroup=(32, 8, 1),
        output_shapes=[(batch, nheads, head_dim), (batch, nheads, head_dim, d_state)],
        output_dtypes=[kernel_dtype, kernel_dtype],
    )
    out_3d = _from_kernel_io(raw_out, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
    next_st = _from_kernel_io(raw_next, orig_dtype=state.dtype, bitcast_bf16=bitcast_bf16)
    if cfg.check_faults:
        _check_mlx_finite((out_3d, next_st), "mamba2_quant_step")
    return out_3d, next_st


def mlx_gated_deltanet_quant_step(
    u_in: Any,
    qweight: Any,
    w_scales: Any,
    w_zeros: Any,
    q: Any,
    k: Any,
    g: Any,
    beta: Any,
    state: Any,
    *,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Any, Any]:
    """Dispatch Stage 3 fused group-64 uint4_asym_g64 GEMV + Gated DeltaNet L=1 step on MLX."""
    cfg = get_config()
    orig_dtype = u_in.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "gated_deltanet_quant_step")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    batch, d_in = int(u_in.shape[0]), int(u_in.shape[1])
    _, h_k, k_dim = (int(d) for d in q.shape)
    _, h_v, _, v_dim = (int(d) for d in state.shape)
    heads_per_group = h_v // h_k
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    kernel, cache_hit = _get_mlx_deltanet_kernel(
        "quant_step",
        "deltanet_quant_decode_step",
        _MLX_DELTANET_QUANT_STEP_BODY,
        [
            "u_in",
            "qweight",
            "w_scales",
            "w_zeros",
            "q_in",
            "k_in",
            "g_in",
            "beta_in",
            "state_in",
            "params",
        ],
        ["out", "next_state"],
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        v_dim=v_dim,
        k_dim=k_dim,
        state_quant_mode="none",
        has_varlen=False,
    )
    record_dispatch(
        op_name="gated_deltanet_quant_step",
        pass_kind="quant_step",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )

    if batch == 0:
        return mx.zeros((0, h_v, v_dim), dtype=orig_dtype), mx.zeros_like(state)

    g_io = g.astype(orig_dtype) if g.dtype != orig_dtype else g
    beta_io = beta.astype(orig_dtype) if beta.dtype != orig_dtype else beta

    u_k = _to_kernel_io(u_in, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    qw_u8 = mx.contiguous(qweight).view(mx.uint8)
    sc_h = mx.contiguous(w_scales.astype(mx.float16))
    zp_h = mx.contiguous(w_zeros.astype(mx.float16))
    q_k = _to_kernel_io(q, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    k_k = _to_kernel_io(k, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    g_k = _to_kernel_io(g_io, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    b_k = _to_kernel_io(beta_io, bitcast_bf16=bitcast_bf16, force_contiguous=True)
    st_k = _to_kernel_io(state, bitcast_bf16=bitcast_bf16, force_contiguous=True)

    params = mx.array(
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
        dtype=mx.uint32,
    )

    raw_out, raw_next = kernel(
        inputs=[u_k, qw_u8, sc_h, zp_h, q_k, k_k, g_k, b_k, st_k, params],
        grid=(_ceil_div(v_dim, 8) * 32, h_v * 8, batch),
        threadgroup=(32, 8, 1),
        output_shapes=[(batch, h_v, v_dim), (batch, h_v, k_dim, v_dim)],
        output_dtypes=[kernel_dtype, kernel_dtype],
    )
    out_3d = _from_kernel_io(raw_out, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
    next_st = _from_kernel_io(raw_next, orig_dtype=state.dtype, bitcast_bf16=bitcast_bf16)
    if cfg.check_faults:
        _check_mlx_finite((out_3d, next_st), "gated_deltanet_quant_step")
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
_RWKV7_HEAD_DIMS = (32, 64, 128)

_MLX_RWKV7_FWD_BODY = """
threadgroup float _ma_s_r[RWKV7_FWD_TT * RWKV7_K];
threadgroup float _ma_s_w[RWKV7_FWD_TT * RWKV7_K];
threadgroup float _ma_s_k[RWKV7_FWD_TT * RWKV7_K];
threadgroup float _ma_s_a[RWKV7_FWD_TT * RWKV7_K];
threadgroup float _ma_s_b[RWKV7_FWD_TT * RWKV7_K];
threadgroup float _ma_s_v[RWKV7_FWD_TT * RWKV7_FWD_COLS];
rwkv7_fwd_impl(
    MA_IO_CONST_PTR(r), MA_IO_CONST_PTR(w), MA_IO_CONST_PTR(k), MA_IO_CONST_PTR(v),
    MA_IO_CONST_PTR(a), MA_IO_CONST_PTR(b), MA_CONST_PTR(float, init_state),
    MA_CONST_PTR(int, cu_seqlens), MA_CONST_PTR(uint, params),
    MA_IO_PTR(y), (device float*)(y_f32), (device float*)(final_state), (device float*)(ckpt),
    threadgroup_position_in_grid, thread_position_in_threadgroup.x,
    _ma_s_r, _ma_s_w, _ma_s_k, _ma_s_a, _ma_s_b, _ma_s_v);
"""

_MLX_RWKV7_BLOCK_STEP_BODY = """
threadgroup float _ma_s_vec[RWKV7_BLK_VEC];
threadgroup float _ma_s_y[RWKV7_BLK_MAX_V];
threadgroup float _ma_s_v[RWKV7_BLK_MAX_V];
rwkv7_block_decode_step_impl(
    MA_IO_CONST_PTR(r), MA_IO_CONST_PTR(w_in), MA_IO_CONST_PTR(k), MA_IO_CONST_PTR(v),
    MA_IO_CONST_PTR(a_in), MA_IO_CONST_PTR(g), MA_IO_CONST_PTR(v_first),
    MA_IO_CONST_PTR(v_gate), MA_CONST_PTR(float, state_in), MA_IO_CONST_PTR(k_k),
    MA_IO_CONST_PTR(k_a), MA_IO_CONST_PTR(r_k), MA_IO_CONST_PTR(norm_weight),
    MA_IO_CONST_PTR(norm_bias), MA_CONST_PTR(uint, params),
    MA_IO_PTR(out), (device float*)(next_state),
    threadgroup_position_in_grid, thread_index_in_simdgroup,
    simdgroup_index_in_threadgroup, threads_per_threadgroup.x / 32u,
    _ma_s_vec, _ma_s_y, _ma_s_v);
"""

_MLX_RWKV7_BLOCK_STEP_INPUTS = [
    "r", "w_in", "k", "v", "a_in", "g", "v_first", "v_gate", "state_in",
    "k_k", "k_a", "r_k", "norm_weight", "norm_bias", "params",
]  # fmt: skip

# Simdgroups per (batch, head) threadgroup of the fused block step: simdgroup s owns the
# state columns s, s + nsg, ...
_RWKV7_BLOCK_STEP_MAX_SG = 16


def _rwkv7_block_step_sgs(v_dim: int) -> int:
    return max(1, min(_RWKV7_BLOCK_STEP_MAX_SG, v_dim))


_MLX_RWKV7_BWD_BODY = """
threadgroup float _ma_red[RWKV7_RED_SIZE];
rwkv7_bwd_impl(
    MA_IO_CONST_PTR(r), MA_IO_CONST_PTR(w), MA_IO_CONST_PTR(k), MA_IO_CONST_PTR(v),
    MA_IO_CONST_PTR(a), MA_IO_CONST_PTR(b), MA_IO_CONST_PTR(dy),
    MA_CONST_PTR(float, dfinal), MA_CONST_PTR(int, cu_seqlens), MA_CONST_PTR(float, ckpt),
    MA_CONST_PTR(uint, params),
    (device float*)(dparts), (device float*)(dv), (device float*)(dinit),
    (device float*)(scratch),
    threadgroup_position_in_grid, thread_index_in_simdgroup,
    simdgroup_index_in_threadgroup, threads_per_threadgroup.x / 32u, _ma_red);
"""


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


def _get_mlx_rwkv7_kernel(
    pass_kind: Literal["fwd", "bwd", "block_step"],
    effective_tier: str,
    io_dtype: IODtypeName,
    k_dim: int,
) -> tuple[Any, bool]:
    key = SpecializationKey(
        framework="mlx",
        op_name="rwkv7",
        pass_kind=pass_kind,
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=k_dim,
    )
    if pass_kind == "fwd":
        inputs = ["r", "w", "k", "v", "a", "b", "init_state", "cu_seqlens", "params"]
        outputs = ["y", "y_f32", "final_state", "ckpt"]
        body = _MLX_RWKV7_FWD_BODY
    elif pass_kind == "block_step":
        inputs = _MLX_RWKV7_BLOCK_STEP_INPUTS
        outputs = ["out", "next_state"]
        body = _MLX_RWKV7_BLOCK_STEP_BODY
    else:
        inputs = ["r", "w", "k", "v", "a", "b", "dy", "dfinal", "cu_seqlens", "ckpt", "params"]
        outputs = ["dparts", "dv", "dinit", "scratch"]
        body = _MLX_RWKV7_BWD_BODY

    def _compile(header_src: str, body_src: str) -> Any:
        kname = f"ma_rwkv7_{pass_kind}_{effective_tier.lower()}_{io_dtype}_k{k_dim}"
        return mx.fast.metal_kernel(
            name=kname,
            input_names=inputs,
            output_names=outputs,
            source=body_src,
            header=header_src,
            ensure_row_contiguous=True,
        )

    return get_or_compile_shader(
        key,
        shader_file="rwkv7.metal",
        entry_name="rwkv7_block_decode_step" if pass_kind == "block_step" else f"rwkv7_{pass_kind}",
        compiler_fn=_compile,
        mlx_body=body,
    )


def _mlx_rwkv7_setup(r: Any, pass_kind: Literal["fwd", "bwd"]) -> tuple[Any, bool, Any, str]:
    cfg = get_config()
    io_dtype = _mlx_dtype_to_io_name(r.dtype, "rwkv7")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel, cache_hit = _get_mlx_rwkv7_kernel(pass_kind, effective_tier, io_dtype, int(r.shape[-1]))
    record_dispatch(
        op_name="rwkv7",
        pass_kind=pass_kind,
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )
    return kernel, bitcast_bf16, mx.uint16 if bitcast_bf16 else r.dtype, effective_tier


def _run_mlx_rwkv7_fwd(
    inputs: tuple[Any, ...],
    init_f32: Any | None,
    cu_seqlens: Any | None,
    *,
    num_states: int,
    scale: float,
    save_ckpt: bool,
    aug: int = 0,
) -> tuple[Any, Any, Any]:
    """Run the forward kernel; returns (y, final_state fp32, ckpt fp32 or dummy).

    With ``aug`` > 0 the state gets ``aug`` identity columns in front (see the shader):
    ``y`` is then fp32 ``(..., aug + V)`` and the final state ``(N, H, K, aug + V)``.
    """
    r = inputs[0]
    v = inputs[3]
    kernel, bitcast_bf16, kernel_dtype, _tier = _mlx_rwkv7_setup(r, "fwd")
    batch, seq_len, heads, k_dim = (int(d) for d in r.shape)
    v_in = int(v.shape[-1])
    v_dim = v_in + aug
    out_f32 = aug > 0
    num_seqs = num_states if cu_seqlens is not None else 0
    params = mx.array(
        [
            batch,
            seq_len,
            heads,
            v_dim,
            num_seqs,
            1 if init_f32 is not None else 0,
            1 if save_ckpt else 0,
            _f32_to_u32_bits(scale),
            aug,
            1 if out_f32 else 0,
        ],
        dtype=mx.uint32,
    )
    ins = [_to_kernel_io(x, bitcast_bf16=bitcast_bf16, force_contiguous=True) for x in inputs]
    init_k = mx.contiguous(init_f32) if init_f32 is not None else mx.zeros((1,), dtype=mx.float32)
    cu_k = cu_seqlens.astype(mx.int32) if cu_seqlens is not None else mx.zeros((1,), mx.int32)
    ckpt_shape = (
        (_rwkv7_ckpt_slots(batch, seq_len, num_seqs), heads, k_dim, v_dim) if save_ckpt else (1,)
    )
    if num_states == 0:
        return (
            mx.zeros((batch, seq_len, heads, v_dim), dtype=r.dtype),
            mx.zeros((0, heads, k_dim, v_dim), dtype=mx.float32),
            mx.zeros(ckpt_shape, dtype=mx.float32),
        )
    launch: dict[str, Any] = {}
    if cu_seqlens is not None:
        launch["init_value"] = 0
    y_shape = (batch, seq_len, heads, v_dim)
    fwd_x, fwd_tg = _rwkv7_fwd_launch(k_dim, v_dim)
    raw_y, y_f32, final_state, ckpt = kernel(
        inputs=[*ins, init_k, cu_k, params],
        grid=(fwd_x, heads, num_states),
        threadgroup=(fwd_tg, 1, 1),
        output_shapes=[
            (1,) if out_f32 else y_shape,
            y_shape if out_f32 else (1,),
            (num_states, heads, k_dim, v_dim),
            ckpt_shape,
        ],
        output_dtypes=[kernel_dtype, mx.float32, mx.float32, mx.float32],
        **launch,
    )
    if out_f32:
        return y_f32, final_state, ckpt
    y = _from_kernel_io(raw_y, orig_dtype=r.dtype, bitcast_bf16=bitcast_bf16)
    return y, final_state, ckpt


def _run_mlx_rwkv7_bwd(
    inputs: tuple[Any, ...],
    dy: Any,
    dfinal: Any | None,
    cu_seqlens: Any | None,
    ckpt: Any,
    *,
    num_states: int,
    scale: float,
    ckpt_by_seq: bool = False,
) -> tuple[Any, ...]:
    """Run the backward kernel; returns fp32 (dr, dw, dk, dv, da, db, dinit).

    ``ckpt_by_seq``: ``ckpt`` is one start state per sequence ``(N, H, K, V)``; valid
    when every sequence fits in one 64-token checkpoint segment (chunked path).
    """
    r = inputs[0]
    v = inputs[3]
    kernel, bitcast_bf16, _kernel_dtype, tier = _mlx_rwkv7_setup(r, "bwd")
    batch, seq_len, heads, k_dim = (int(d) for d in r.shape)
    v_dim = int(v.shape[-1])
    num_seqs = num_states if cu_seqlens is not None else 0
    col_blocks = _ceil_div(v_dim, _rwkv7_bwd_cols(tier))
    groups = num_states * heads * col_blocks
    ntg = max(1, min(groups, _RWKV7_BWD_MAX_TGS))
    params = mx.array(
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
            1 if ckpt_by_seq else 0,
        ],
        dtype=mx.uint32,
    )
    ins = [
        _to_kernel_io(x, bitcast_bf16=bitcast_bf16, force_contiguous=True) for x in (*inputs, dy)
    ]
    df_k = (
        mx.contiguous(dfinal.astype(mx.float32))
        if dfinal is not None
        else mx.zeros((1,), dtype=mx.float32)
    )
    cu_k = cu_seqlens.astype(mx.int32) if cu_seqlens is not None else mx.zeros((1,), mx.int32)
    if num_states == 0:
        zk = mx.zeros(tuple(int(d) for d in r.shape), dtype=mx.float32)
        return (
            zk,
            zk,
            zk,
            mx.zeros(tuple(int(d) for d in v.shape), mx.float32),
            zk,
            zk,
            mx.zeros((0, heads, k_dim, v_dim), mx.float32),
        )
    launch: dict[str, Any] = {}
    if cu_seqlens is not None or col_blocks > 1:
        launch["init_value"] = 0
    nsg = _rwkv7_bwd_sgs(v_dim, tier)
    dparts, dv, dinit, _scratch = kernel(
        inputs=[*ins, df_k, cu_k, ckpt, params],
        grid=(ntg * nsg * 32, 1, 1),
        threadgroup=(nsg * 32, 1, 1),
        output_shapes=[
            (5, batch, seq_len, heads, k_dim),
            (batch, seq_len, heads, v_dim),
            (num_states, heads, k_dim, v_dim),
            (ntg * _rwkv7_scratch_per_group(k_dim, tier),),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
        **launch,
    )
    grads = dparts
    return grads[0], grads[1], grads[2], dv, grads[3], grads[4], dinit


# Chunk-parallel RWKV-7 backward on MLX (see _mlx_rwkv7_chunk_bwd): fused tensor-op
# kernels (rwkv7_tc.metal) per 64-token chunk, and the Gated DeltaNet tensor-op scans
# across chunks.  bf16, value_and_grad, recurrent vs chunked:
#   M5, 32K tokens (measured before the prep / scan stopped writing unused outputs, so
#   the chunked memory is an upper bound): 32 heads x 64: 163 vs 97 ms (4.7 vs 4.5 GB
#   peak), 16 packed sequences 130 vs 102 ms; 16 heads x 128: 274 vs 137 ms (4.9 vs
#   6.2 GB), 16 packed sequences 228 vs 140 ms.
#   M1 Pro, 8K tokens: 16 heads x 128: 390 vs 205 ms (1.38 vs 1.60 GB peak); 32 heads x
#   64: 140 vs 160 ms (1.28 vs 1.07 GB); fp32 32 x 64: 134 vs 159 ms (1.28 vs 1.48 GB);
#   32K tokens, 32 x 64: 0.56 vs 0.76 s (4.7 vs 3.8 GB); 64 tokens: 2.1 vs 3.2 ms;
#   8 x 512: 73 vs 77 ms (0.90 vs 0.63 GB).
# The M5 recurrent numbers predate the faster recurrent backward kernel (about 1.5x on
# M1 Pro) and are not re-measured.  On M1 that speedup leaves the chunked backward about
# 2x ahead for 128-wide heads only; for 64-wide heads it is now 5-25% slower and just
# saves memory in half precision.
# M2-M4 are unmeasured and stay on the recurrent backward.  If any chunk's summed decay
# is below rwkv7_tc.MIN_LOG_DECAY, the chunk maps and gradients come from the recurrent
# kernels run on every chunk instead; on M1 Pro that is slower than the recurrent
# backward (4K tokens, 32 x 64: 106 vs 69 ms, 1.30 vs 0.66 GB), but RWKV-7's own decay
# (above -0.61 per token) never reaches it.
#
# On M1, which has no hardware tensor ops, the fused gradient kernel also takes 45-90 s to
# compile the first time, against 0.2 s for the recurrent one.  So 64-wide heads stay on
# the recurrent backward there, and only 128-wide heads are chunked.
_MLX_RWKV7_CHUNK_BWD_DIMS: dict[str, tuple[int, ...]] = {
    "TIER_M1": (128,),
    "TIER_M5": rwkv7_tc.DIMS,
}
_MLX_RWKV7_CHUNKED = True


def _mlx_rwkv7_use_chunk_bwd(tier: str, k_dim: int, v_dim: int, num_states: int) -> bool:
    dims = _MLX_RWKV7_CHUNK_BWD_DIMS.get(tier, ())
    return _MLX_RWKV7_CHUNKED and k_dim in dims and v_dim in dims and num_states > 0


# State-only forward scan: the backward needs the chunk start states, not the outputs.
_MLX_RWKV7_TC_STATE_SCAN_BODY = """
threadgroup float _cs_S[D_STATE * ma_dn_tc::COSTATE_VT];
ma_dn_tc::fwd_scan_state_impl<{relaxed}>(
    Mf, Rf, init_state, carry, seq_chunks, params, final_state, ckpt_state,
    threadgroup_position_in_grid, thread_index_in_threadgroup, _cs_S);
"""


def _mlx_rwkv7_scan_kernels(
    k_dim: int, v_dim: int, relaxed: bool, pass_kind: str
) -> tuple[Any, Any]:
    cfg = get_config()
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    rtag = "true" if relaxed else "false"
    specs = {
        "fwd": (
            "tc_fwd_state_scan",
            "deltanet_tc_fwd_state_scan",
            _MLX_RWKV7_TC_STATE_SCAN_BODY,
            ["Mf", "Rf", "init_state", "carry", "seq_chunks", "params"],
            ["final_state", "ckpt_state"],
        ),
        "bwd": (
            "tc_costate",
            "deltanet_tc_costate_scan",
            _MLX_DELTANET_TC_COSTATE_BODY,
            ["M", "R", "dfinal", "carry", "seq_chunks", "params"],
            ["dS_end", "dinit"],
        ),
    }
    pk, entry, body, ins, outs = specs[pass_kind]
    kern, hit = _get_mlx_deltanet_kernel(
        f"{pk}_r{int(relaxed)}",
        f"{entry}_r{int(relaxed)}",
        body.format(relaxed=rtag),
        ins,
        outs,
        effective_tier=effective_tier,
        io_dtype="fp32",
        v_dim=v_dim,
        k_dim=k_dim,
        state_quant_mode="none",
        has_varlen=False,
        shader_file="gated_deltanet_tc.metal",
    )
    record_dispatch(
        op_name="rwkv7",
        pass_kind=pass_kind,
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="tensor_ops",
        cache_hit=hit,
    )
    return kern, hit


# Fused chunk kernels (math in the header of rwkv7_tc.metal): one builds the chunk maps
# (and E^T dY for the co-state scan), one the gradients.  Tokens are read and gradients
# written in the IO dtype, bfloat16 as its bits on tiers without native bfloat.
_MLX_RWKV7_TC = True

_MLX_RWKV7_TC_PREP_BODY = """
threadgroup float _tc_tile[64 * 64];
ma_rwkv7_tc::prep_impl<{relaxed}>(r, w, k, v, a, b, dy, ctab, params, Mf, Rf, Rc, scratch,
    threadgroup_position_in_grid.x, thread_index_in_threadgroup, _tc_tile);
"""

_MLX_RWKV7_TC_GRAD_BODY = """
threadgroup float _tc_tile[64 * 64];
ma_rwkv7_tc::grad_impl<{relaxed}>(r, w, k, v, a, b, dy, S0T, G, ctab, params,
    dr, dw, dk, dv, da, db, scratch,
    threadgroup_position_in_grid.x, thread_index_in_threadgroup, _tc_tile);
"""


def _mlx_rwkv7_tc_kernel(
    pass_kind: Literal["prep", "grad"], io_dtype: IODtypeName, k_dim: int, v_dim: int, relaxed: bool
) -> Any:
    requested_tier, effective_tier = resolve_tier("mlx", get_config())
    ins = ["r", "w", "k", "v", "a", "b", "dy"]
    if pass_kind == "prep":
        body, outs = _MLX_RWKV7_TC_PREP_BODY, ["Mf", "Rf", "Rc", "scratch"]
        ins = [*ins, "ctab", "params"]
    else:
        body, outs = _MLX_RWKV7_TC_GRAD_BODY, ["dr", "dw", "dk", "dv", "da", "db", "scratch"]
        ins = [*ins, "S0T", "G", "ctab", "params"]
    kern, hit = _get_mlx_deltanet_kernel(
        f"rwkv7_tc_{pass_kind}_r{int(relaxed)}",
        f"rwkv7_tc_{pass_kind}_r{int(relaxed)}",
        body.format(relaxed="true" if relaxed else "false"),
        ins,
        outs,
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        v_dim=v_dim,
        k_dim=k_dim,
        state_quant_mode="none",
        has_varlen=False,
        shader_file="rwkv7_tc.metal",
    )
    record_dispatch(
        op_name="rwkv7",
        pass_kind=f"bwd_tc_{pass_kind}",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="tensor_ops",
        cache_hit=hit,
    )
    return kern


def _mlx_rwkv7_tc_launch(
    pass_kind: Literal["prep", "grad"],
    ins: tuple[Any, ...],
    dy: Any,
    ctab: Any,
    extra: tuple[Any, ...],
    *,
    n_chunks: int,
    scale: float,
    relaxed: bool,
) -> tuple[Any, ...]:
    """Run a fused kernel on ``(1, T, H, D)`` tokens; chunk ``c`` is ``ctab[2c : 2c + 2]``.

    ``ctab`` (int32, ``2 * n_chunks + 2``) holds each chunk's first token and length,
    then the first token past the last sequence and ``T``.  Gradients come back in the
    input dtype.
    """
    r, v = ins[0], ins[3]
    orig_dtype = r.dtype
    heads, k_dim, v_dim = int(r.shape[2]), int(r.shape[3]), int(v.shape[3])
    io = _mlx_dtype_to_io_name(orig_dtype, "rwkv7")
    bitcast = _needs_bf16_bitcast(io, resolve_tier("mlx", get_config())[1])
    ins = tuple(
        _to_kernel_io(x, bitcast_bf16=bitcast, force_contiguous=False)
        for x in (*ins, dy.astype(orig_dtype))
    )
    kern = _mlx_rwkv7_tc_kernel(pass_kind, io, k_dim, v_dim, relaxed)
    items = n_chunks * heads
    ntg = max(1, min(items, rwkv7_tc.THREADGROUPS))
    params = mx.array([n_chunks, heads, _f32_to_u32_bits(scale), ntg], dtype=mx.uint32)
    f32 = mx.float32
    slot = ntg * rwkv7_tc.slot_floats(k_dim, v_dim)
    tok = int(r.shape[1])
    if pass_kind == "prep":
        shapes = [
            (n_chunks, heads, k_dim, k_dim),
            (n_chunks, heads, k_dim, v_dim),
            (n_chunks, heads, k_dim, v_dim),
            (slot,),
        ]
        dtypes = [f32] * 4
    else:
        kshape, vshape = (1, tok, heads, k_dim), (1, tok, heads, v_dim)
        shapes = [kshape, kshape, kshape, vshape, kshape, kshape, (slot,)]
        dtypes = [ins[0].dtype] * 6 + [f32]
    outs = kern(
        inputs=[*ins, *extra, ctab, params],
        grid=(ntg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=shapes,
        output_dtypes=dtypes,
    )
    if pass_kind == "prep":
        return tuple(outs[:-1])
    return tuple(_from_kernel_io(g, orig_dtype=orig_dtype, bitcast_bf16=bitcast) for g in outs[:-1])


def _mlx_rwkv7_chunk_table(
    batch: int, seq_len: int, cu_seqlens: Any | None, vl: dict[str, Any] | None
) -> Any:
    """``ctab`` for :func:`_mlx_rwkv7_tc_launch` over the flattened ``(batch * seq_len)`` tokens."""
    i32 = mx.int32
    if cu_seqlens is None or vl is None:
        nc = _ceil_div(seq_len, 64)
        c = mx.arange(nc, dtype=i32) * 64
        start = (mx.arange(batch, dtype=i32)[:, None] * seq_len + c[None, :]).reshape(-1)
        length = mx.broadcast_to(mx.minimum(seq_len - c, 64)[None, :], (batch, nc)).reshape(-1)
        tail = mx.array([batch * seq_len, batch * seq_len], dtype=i32)
    else:
        cu = cu_seqlens.astype(i32)
        nseq = int(cu.shape[0]) - 1
        nc = int(vl["num_chunks"])
        seq_chunks = vl["seq_chunks"]
        owner = vl["chunk_seq"]
        off = (mx.arange(nc, dtype=i32) - seq_chunks[owner]) * 64
        lens = (cu[1:] - cu[:-1])[owner]
        start = mx.minimum(cu[owner] + off, seq_len)
        length = mx.clip(lens - off, 0, 64)
        tail = mx.concatenate([cu[nseq : nseq + 1], mx.array([seq_len], dtype=i32)])
    ctab = mx.stack([start, length], axis=1).reshape(-1)
    return mx.stop_gradient(mx.concatenate([ctab, tail]).astype(i32))


def _mlx_rwkv7_mm_safe(w_chunks: Any) -> bool:
    """True when every chunk's summed (clamped) log decay stays above the fp32 limit."""
    total = mx.sum(mx.clip(w_chunks.astype(mx.float32), -88.0, 0.0), axis=-2)
    return bool(mx.min(total) >= rwkv7_tc.MIN_LOG_DECAY)


def _mlx_rwkv7_decay_safe(w: Any, w_chunks: Callable[[], Any]) -> bool:
    """:func:`_mlx_rwkv7_mm_safe`, skipping the per-chunk sums when every token is safe."""
    if bool(mx.min(w) >= rwkv7_tc.MIN_LOG_DECAY / rwkv7_tc.CHUNK):
        return True
    return _mlx_rwkv7_mm_safe(w_chunks())


def _mlx_rwkv7_chunk_bwd(
    primals: Any,
    dy: Any,
    dfin: Any | None,
    cu_seqlens: Any | None,
    *,
    num_states: int,
    scale: float,
    has_init: bool,
) -> tuple[Any, ...]:
    """Chunk-parallel RWKV-7 backward; returns the gradients of ``primals``.

    1. Per 64-token chunk, the chunk transition ``Mf`` (K x K), offset ``Rf`` and
       ``E^T dY`` (``E`` the 64 x K output map): from the fused tensor-op prep kernel
       (closed form, rwkv7_tc.metal), or, when a chunk's decay is too strong for that,
       from the forward kernel run on every chunk with K identity state columns.
    2. The Gated DeltaNet tensor-op scans carry the state across chunks (checkpointing
       each chunk's start state) and the co-state back (``dS = Mf^T G + E^T dY``).
    3. Per-chunk gradients from the chunk start states and end co-states: the fused
       gradient kernel, or the recurrent backward kernel on every chunk at once.
    Results match the recurrent backward to rounding; the GPU sees ``T / 64`` times
    more parallel work.
    """
    f32 = mx.float32
    r, v = primals[0], primals[3]
    orig_dtype = r.dtype
    batch, seq_len, heads, k_dim = (int(d) for d in r.shape)
    v_dim = int(v.shape[-1])
    relaxed = not _use_full_fp32_tensor_ops(orig_dtype)
    exact = _use_exact_fp32_matmul(orig_dtype)
    vt = 32

    vl: dict[str, Any] | None = None
    if cu_seqlens is not None:
        vl = _mlx_varlen_chunk_layout(cu_seqlens, seq_len)
        nc = int(vl["num_chunks"])
        sb, lanes, seq_chunks = 1, num_states, vl["seq_chunks"]
        nseq = num_states

        def pack(x: Any) -> Any:
            return _mlx_varlen_gather(x, vl["src"], vl["src_ok"])

        def unpack(x: Any) -> Any:
            return _mlx_varlen_gather(x, vl["pos"], vl["pos_ok"])

    else:
        nc = _ceil_div(seq_len, 64)
        t_pad = nc * 64
        sb, lanes, seq_chunks, nseq = batch, batch, None, 0

        def pack(x: Any) -> Any:
            if t_pad != seq_len:
                x = mx.pad(x, [(0, 0), (0, t_pad - seq_len), (0, 0), (0, 0)])
            return x.reshape(1, batch * t_pad, heads, int(x.shape[-1]))

        def unpack(x: Any) -> Any:
            return x.reshape(batch, t_pad, heads, int(x.shape[-1]))[:, :seq_len]

    n_chunks = sb * nc
    chunk_cu = mx.arange(0, n_chunks * 64 + 1, 64, dtype=mx.int32)
    seq_k = seq_chunks if seq_chunks is not None else mx.zeros((1,), dtype=mx.int32)
    zero = mx.zeros((1,), dtype=f32)

    def chunk_view(x: Any) -> Any:
        # (1, n_chunks * 64, H, D) -> (sb, nc, H, 64, D)
        d = int(x.shape[-1])
        return mx.contiguous(x.reshape(sb, nc, 64, heads, d).transpose(0, 1, 3, 2, 4))

    def to_chunks(x: Any) -> Any:  # (1, n_chunks * 64, H, D) -> (n_chunks, H, 64, D) fp32
        d = int(x.shape[-1])
        return x.reshape(n_chunks, 64, heads, d).transpose(0, 2, 1, 3).astype(f32)

    def transitions(ins: tuple[Any, ...]) -> tuple[Any, Any, Any]:
        y_aug, fin, _ = _run_mlx_rwkv7_fwd(
            ins, None, chunk_cu, num_states=n_chunks, scale=scale, save_ckpt=False, aug=k_dim
        )
        fin = fin.reshape(sb, nc, heads, k_dim, k_dim + v_dim)
        mf = mx.contiguous(fin[..., :k_dim])
        rf = mx.contiguous(fin[..., k_dim:])
        e_o = chunk_view(y_aug[..., :k_dim])
        return mf, rf, e_o

    def fwd_scan(mf: Any, rf: Any, init_f32: Any | None) -> Any:
        """Chunk start states ``(sb, nc, H, V, K)`` fp32 (the state scan's checkpoints)."""
        scan, _ = _mlx_rwkv7_scan_kernels(k_dim, v_dim, relaxed, "fwd")
        params = mx.array(
            [sb, nc * 64, nc, heads, 1 if init_f32 is not None else 0, 0, 8, 0, nseq],
            dtype=mx.uint32,
        )
        _fin, ck = scan(
            inputs=[mf, rf, init_f32 if init_f32 is not None else zero, zero, seq_k, params],
            grid=((v_dim // vt) * 128, heads, lanes),
            threadgroup=(128, 1, 1),
            output_shapes=[(lanes, heads, k_dim, v_dim), (sb, nc, heads, v_dim, k_dim)],
            output_dtypes=[f32, f32],
        )
        return ck

    init_f32 = primals[6].astype(f32) if has_init else None
    use_tc = _MLX_RWKV7_TC and _mlx_rwkv7_decay_safe(
        primals[1], lambda: to_chunks(pack(primals[1]))
    )
    if use_tc:
        # The fused kernels read and write the caller's token layout through a chunk table:
        # no packing, padding or casts.
        n_tok = batch * seq_len
        ins = tuple(x.reshape(1, n_tok, heads, int(x.shape[-1])) for x in primals[:6])
        dy_p = dy.reshape(1, n_tok, heads, v_dim)
        ctab = _mlx_rwkv7_chunk_table(batch, seq_len, cu_seqlens, vl)

        def view(x: Any) -> Any:  # (n_chunks, H, *, *) -> (sb, nc, H, *, *)
            return x.reshape(sb, nc, *x.shape[1:])

        mf, rf, r_mat = (
            view(x)
            for x in _mlx_rwkv7_tc_launch(
                "prep", ins, dy_p, ctab, (), n_chunks=n_chunks, scale=scale, relaxed=relaxed
            )
        )
    else:
        ins = tuple(pack(x) for x in primals[:6])
        dy_p = pack(dy.astype(f32))
        mf, rf, e_o = transitions(ins)
    ck = fwd_scan(mf, rf, init_f32)

    costate, _ = _mlx_rwkv7_scan_kernels(k_dim, v_dim, relaxed, "bwd")
    if not use_tc:
        r_mat = _mlx_matmul(mx.swapaxes(e_o, -1, -2), chunk_view(dy_p), exact_fp32=exact)
    g_end, dinit = costate(
        inputs=[
            mx.contiguous(mx.swapaxes(mf, -1, -2)),
            r_mat,
            dfin.astype(f32) if dfin is not None else zero,
            zero,
            seq_k,
            mx.array([sb, nc, heads, 1 if dfin is not None else 0, nseq, 0], dtype=mx.uint32),
        ],
        grid=((v_dim // vt) * 128, heads, lanes),
        threadgroup=(128, 1, 1),
        output_shapes=[(sb, nc, heads, k_dim, v_dim), (lanes, heads, k_dim, v_dim)],
        output_dtypes=[f32, f32],
    )
    # Each chunk is a sequence that starts from its checkpointed state and ends with the
    # co-state of the scan.
    g_chunk = g_end.reshape(n_chunks, heads, k_dim, v_dim)
    if not use_tc:
        s_chunk = mx.contiguous(mx.swapaxes(ck, -1, -2)).reshape(n_chunks, heads, k_dim, v_dim)

    if use_tc:
        grads_tc = _mlx_rwkv7_tc_launch(
            "grad",
            ins,
            dy_p,
            ctab,
            (ck.reshape(n_chunks, heads, v_dim, k_dim), g_chunk),
            n_chunks=n_chunks,
            scale=scale,
            relaxed=relaxed,
        )
        grads = [g.reshape(p.shape) for g, p in zip(grads_tc, primals[:6], strict=True)]
        if has_init:
            grads.append(dinit.astype(primals[6].dtype))
        return tuple(grads)
    dr, dw, dk, dv, da, db, _dinit_chunks = _run_mlx_rwkv7_bwd(
        ins,
        dy_p.astype(orig_dtype),
        g_chunk,
        chunk_cu,
        s_chunk,
        num_states=n_chunks,
        scale=scale,
        ckpt_by_seq=True,
    )
    grads = [
        unpack(g).astype(p.dtype)
        for g, p in zip((dr, dw, dk, dv, da, db), primals[:6], strict=True)
    ]
    if has_init:
        grads.append(dinit.astype(primals[6].dtype))
    return tuple(grads)


def mlx_rwkv7(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    a: Any,
    b: Any,
    *,
    scale: float = 1.0,
    initial_state: Any | None = None,
    return_final_state: bool = False,
    cu_seqlens: Any | None = None,
) -> Any:
    """Dispatch the RWKV-7 recurrence on MLX with @mx.custom_function + .vjp."""
    cfg = get_config()
    batch = int(r.shape[0])
    num_states = int(cu_seqlens.shape[0]) - 1 if cu_seqlens is not None else batch
    has_init = initial_state is not None
    eff_scale = float(scale)

    k_dim, v_dim = int(r.shape[-1]), int(v.shape[-1])
    use_chunk_bwd = (
        _mlx_rwkv7_use_chunk_bwd(resolve_tier("mlx", cfg)[1], k_dim, v_dim, num_states)
        and num_states > 0
        and int(r.shape[1]) > 0
    )

    # The forward writes the backward's fp32 checkpoints (every 64th state, 1/64 of
    # the full state history) so the backward need not rerun it.  MLX cannot tell a
    # traced call from inference, so inference pays this memory too.
    def _fn_impl(*primals: Any) -> Any:
        init_f32 = primals[6].astype(mx.float32) if has_init else None
        return _run_mlx_rwkv7_fwd(
            tuple(primals[:6]),
            init_f32,
            cu_seqlens,
            num_states=num_states,
            scale=eff_scale,
            save_ckpt=not use_chunk_bwd,
        )

    def _fn_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        ins = tuple(primals[:6])
        dy = cotangents[0] if cotangents[0] is not None else mx.zeros_like(outputs[0])
        dfin = cotangents[1]
        if use_chunk_bwd:
            return _mlx_rwkv7_chunk_bwd(
                primals,
                dy,
                dfin,
                cu_seqlens,
                num_states=num_states,
                scale=eff_scale,
                has_init=has_init,
            )
        dr, dw, dk, dv, da, db, dinit = _run_mlx_rwkv7_bwd(
            ins, dy, dfin, cu_seqlens, outputs[2], num_states=num_states, scale=eff_scale
        )
        grads = [g.astype(p.dtype) for g, p in zip((dr, dw, dk, dv, da, db), ins, strict=True)]
        if has_init:
            grads.append(dinit.astype(primals[6].dtype))
        return tuple(grads)

    fn: Any = mx.custom_function(_fn_impl)
    fn.vjp(_fn_vjp)
    primals = [r, w, k, v, a, b] + ([initial_state] if has_init else [])
    y, final_state, _ckpt = fn(*primals)
    if cfg.check_faults:
        _check_mlx_finite((y, final_state), "rwkv7")
    return (y, final_state) if return_final_state else y


def mlx_rwkv7_block_step(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    a: Any,
    state: Any,
    k_k: Any,
    k_a: Any,
    r_k: Any,
    gate: Any | None = None,
    *,
    v_first: Any | None = None,
    v_gate: Any | None = None,
    w_scale: float = -0.6065306597126334,
    groupnorm: bool = True,
    norm_weight: Any | None = None,
    norm_bias: Any | None = None,
    norm_eps: float = 1e-5,
    cfg: RuntimeConfig | None = None,
) -> tuple[Any, Any]:
    """Dispatch the fused RWKV-7 time-mixing decode step on MLX.

    One kernel replaces the decay / learning-rate / value-mix activations, the key
    normalization, ``rwkv7`` with ``T = 1``, the per-head GroupNorm, the output correction
    and the gate.
    """
    if cfg is None:
        cfg = get_config()
    orig_dtype = r.dtype
    io_dtype = _mlx_dtype_to_io_name(orig_dtype, "rwkv7_block_step")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel_dtype = mx.uint16 if bitcast_bf16 else orig_dtype

    batch, heads, k_dim, v_dim = (int(d) for d in state.shape)
    val_dim = heads * v_dim

    kernel, cache_hit = _get_mlx_rwkv7_kernel("block_step", effective_tier, io_dtype, k_dim)
    if cfg.profile_dispatch:
        record_dispatch(
            op_name="rwkv7_block_step",
            pass_kind="block_step",
            framework="mlx",
            requested_tier=requested_tier,
            executed_tier=effective_tier,
            execution_path="metal",
            cache_hit=cache_hit,
        )

    f32 = mx.float32
    if batch == 0:
        return mx.zeros((0, val_dim), dtype=orig_dtype), mx.zeros(state.shape, dtype=f32)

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
    params = _MLX_BLOCK_STEP_PARAMS.get(params_key)
    if params is None:
        params = mx.array(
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
            dtype=mx.uint32,
        )
        mx.eval(params)
        if len(_MLX_BLOCK_STEP_PARAMS) >= 64:
            _MLX_BLOCK_STEP_PARAMS.clear()
        _MLX_BLOCK_STEP_PARAMS[params_key] = params

    dummy_io = mx.zeros((1,), dtype=kernel_dtype)

    def _io(t: Any | None) -> Any:
        # The kernel is built with ensure_row_contiguous, so views are compacted by MLX.
        if t is None:
            return dummy_io
        if bitcast_bf16 and t.dtype == orig_dtype:
            return _to_kernel_io(t, bitcast_bf16=True, force_contiguous=True)
        return t

    nsg = _rwkv7_block_step_sgs(v_dim)
    raw_out, next_state = kernel(
        inputs=[
            _io(r),
            _io(w),
            _io(k),
            _io(v),
            _io(a),
            _io(gate),
            _io(v_first if has_vmix else None),
            _io(v_gate if has_vmix else None),
            state if state.dtype == f32 else state.astype(f32),
            _io(k_k),
            _io(k_a),
            _io(r_k),
            _io(norm_weight if use_norm_w else None),
            _io(norm_bias if use_norm_b else None),
            params,
        ],
        grid=(32 * nsg, heads, batch),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(batch, val_dim), (batch, heads, k_dim, v_dim)],
        output_dtypes=[kernel_dtype, f32],
    )
    out = _from_kernel_io(raw_out, orig_dtype=orig_dtype, bitcast_bf16=bitcast_bf16)
    if cfg.check_faults:
        _check_mlx_finite((out, next_state), "rwkv7_block_step")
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
_SS_MAX_D_STATE = 16

_SS_HAS_D = 1
_SS_HAS_Z = 2
_SS_HAS_BIAS = 4
_SS_SOFTPLUS = 8
_SS_HAS_STATE = 16
_SS_SAVE_CKPT = 32

_MLX_SS_FWD_BODY = """
threadgroup float _ma_sB[SS_STAGE];
threadgroup float _ma_sC[SS_STAGE];
selective_scan_fwd_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dt), MA_IO_CONST_PTR(Bm), MA_IO_CONST_PTR(Cm),
    MA_IO_CONST_PTR(z), MA_CONST_PTR(float, A), MA_CONST_PTR(float, Dv),
    MA_CONST_PTR(float, dt_bias), MA_CONST_PTR(float, init_state), MA_CONST_PTR(uint, params),
    MA_IO_PTR(y), (device float*)(final_state), (device float*)(ckpt),
    threadgroup_position_in_grid.xy, thread_index_in_simdgroup,
    simdgroup_index_in_threadgroup, threads_per_threadgroup.x / 32u, _ma_sB, _ma_sC);
"""

_MLX_SS_BWD_BODY = """
threadgroup float _ma_sB[SS_STAGE];
threadgroup float _ma_sC[SS_STAGE];
threadgroup float _ma_red[2u * SS_MAX_SGS * SS_CHUNK];
selective_scan_bwd_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dt), MA_IO_CONST_PTR(Bm), MA_IO_CONST_PTR(Cm),
    MA_IO_CONST_PTR(z), MA_IO_CONST_PTR(dy), MA_CONST_PTR(float, A), MA_CONST_PTR(float, Dv),
    MA_CONST_PTR(float, dt_bias), MA_CONST_PTR(float, dfinal), MA_CONST_PTR(float, ckpt),
    MA_CONST_PTR(uint, params),
    (device float*)(dx), (device float*)(ddt), (device float*)(dz), (device float*)(dB),
    (device float*)(dC), (device float*)(dA_part), (device float*)(dD_part),
    (device float*)(dbias_part), (device float*)(dinit),
    threadgroup_position_in_grid.xy, thread_index_in_simdgroup,
    simdgroup_index_in_threadgroup, threads_per_threadgroup.x / 32u, _ma_sB, _ma_sC, _ma_red);
"""

_MLX_SS_STEP_BODY = """
selective_scan_step_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dt), MA_IO_CONST_PTR(Bm), MA_IO_CONST_PTR(Cm),
    MA_IO_CONST_PTR(z), MA_CONST_PTR(float, A), MA_CONST_PTR(float, Dv),
    MA_CONST_PTR(float, dt_bias), MA_CONST_PTR(float, state_in), MA_CONST_PTR(uint, params),
    MA_IO_PTR(y), (device float*)(state_out), thread_position_in_grid.x);
"""

_MLX_SS_IO = {
    "fwd": (
        ["x", "dt", "Bm", "Cm", "z", "A", "Dv", "dt_bias", "init_state", "params"],
        ["y", "final_state", "ckpt"],
        _MLX_SS_FWD_BODY,
    ),
    "bwd": (
        ["x", "dt", "Bm", "Cm", "z", "dy", "A", "Dv", "dt_bias", "dfinal", "ckpt", "params"],
        ["dx", "ddt", "dz", "dB", "dC", "dA_part", "dD_part", "dbias_part", "dinit"],
        _MLX_SS_BWD_BODY,
    ),
    "step": (
        ["x", "dt", "Bm", "Cm", "z", "A", "Dv", "dt_bias", "state_in", "params"],
        ["y", "state_out"],
        _MLX_SS_STEP_BODY,
    ),
}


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


def _get_mlx_ss_kernel(
    pass_kind: Literal["fwd", "bwd", "step"],
    effective_tier: str,
    io_dtype: IODtypeName,
    d_state: int,
) -> tuple[Any, bool]:
    key = SpecializationKey(
        framework="mlx",
        op_name="selective_scan",
        pass_kind=pass_kind,
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        d_state=d_state,
    )
    inputs, outputs, body = _MLX_SS_IO[pass_kind]

    def _compile(header_src: str, body_src: str) -> Any:
        kname = f"ma_selective_scan_{pass_kind}_{effective_tier.lower()}_{io_dtype}_n{d_state}"
        return mx.fast.metal_kernel(
            name=kname,
            input_names=inputs,
            output_names=outputs,
            source=body_src,
            header=header_src,
            ensure_row_contiguous=True,
        )

    return get_or_compile_shader(
        key,
        shader_file="selective_scan.metal",
        entry_name=f"selective_scan_{pass_kind}",
        compiler_fn=_compile,
        mlx_body=body,
    )


def _mlx_ss_setup(
    x: Any, pass_kind: Literal["fwd", "bwd", "step"], d_state: int
) -> tuple[Any, bool, Any]:
    cfg = get_config()
    io_dtype = _mlx_dtype_to_io_name(x.dtype, "selective_scan")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    kernel, cache_hit = _get_mlx_ss_kernel(pass_kind, effective_tier, io_dtype, d_state)
    record_dispatch(
        op_name="selective_scan",
        pass_kind=pass_kind,
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )
    return kernel, bitcast_bf16, mx.uint16 if bitcast_bf16 else x.dtype


def _mlx_f32_or_dummy(t: Any | None) -> Any:
    # ``mx.fast.metal_kernel`` binds inputs of fewer than 8 elements in ``constant`` address
    # space, which the templated kernel bodies (``device`` pointers) cannot take: pad them.
    out = (
        mx.zeros((0,), dtype=mx.float32)
        if t is None
        else mx.contiguous(t.astype(mx.float32)).reshape(-1)
    )
    if out.size < 8:
        out = mx.concatenate([out, mx.zeros((8 - out.size,), dtype=mx.float32)])
    return out


def _run_mlx_ss_fwd(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any | None,
    z: Any | None,
    dt_bias: Any | None,
    initial_state: Any | None,
    *,
    dt_softplus: bool,
    save_ckpt: bool,
) -> tuple[Any, Any, Any]:
    batch, seq_len, d_inner = (int(v) for v in x.shape)
    groups, d_state = int(B.shape[2]), int(B.shape[3])
    n_chunks = _ceil_div(seq_len, _SS_CHUNK)
    kernel, bitcast_bf16, kernel_dtype = _mlx_ss_setup(x, "fwd", d_state)
    io = [
        _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        for t in (x, dt, B, C, z if z is not None else x)
    ]
    flags = _ss_flags(
        has_d=D is not None,
        has_z=z is not None,
        has_bias=dt_bias is not None,
        softplus=dt_softplus,
        has_state=initial_state is not None,
        save_ckpt=save_ckpt,
    )
    params = mx.array([batch, seq_len, d_inner, groups, flags, n_chunks, 1], dtype=mx.uint32)
    ckpt_shape = (batch, n_chunks, d_inner, d_state) if save_ckpt else (1,)
    if batch == 0 or d_inner == 0:
        return (
            mx.zeros(x.shape, dtype=x.dtype),
            mx.zeros((batch, d_inner, d_state), dtype=mx.float32),
            mx.zeros(ckpt_shape, dtype=mx.float32),
        )
    raw_y, final_state, ckpt = kernel(
        inputs=[
            *io,
            mx.contiguous(A.astype(mx.float32)),
            _mlx_f32_or_dummy(D),
            _mlx_f32_or_dummy(dt_bias),
            _mlx_f32_or_dummy(initial_state),
            params,
        ],
        grid=(d_inner * 32, batch, 1),
        threadgroup=(_ss_sgs(d_inner, groups) * 32, 1, 1),
        output_shapes=[(batch, seq_len, d_inner), (batch, d_inner, d_state), ckpt_shape],
        output_dtypes=[kernel_dtype, mx.float32, mx.float32],
    )
    y = _from_kernel_io(raw_y, orig_dtype=x.dtype, bitcast_bf16=bitcast_bf16)
    return y, final_state, ckpt


def _run_mlx_ss_bwd(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any | None,
    z: Any | None,
    dt_bias: Any | None,
    dy: Any,
    dfinal: Any | None,
    ckpt: Any,
    *,
    dt_softplus: bool,
) -> tuple[Any, ...]:
    """Returns fp32 (dx, ddt, dA, dB, dC, dD, dz, dbias, dinit)."""
    batch, seq_len, d_inner = (int(v) for v in x.shape)
    groups, d_state = int(B.shape[2]), int(B.shape[3])
    n_chunks = _ceil_div(seq_len, _SS_CHUNK)
    kernel, bitcast_bf16, _kernel_dtype = _mlx_ss_setup(x, "bwd", d_state)
    io = [
        _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        for t in (x, dt, B, C, z if z is not None else x, dy.astype(x.dtype))
    ]
    flags = _ss_flags(
        has_d=D is not None,
        has_z=z is not None,
        has_bias=dt_bias is not None,
        softplus=dt_softplus,
        has_state=dfinal is not None,
        save_ckpt=False,
    )
    nsg = _ss_sgs(d_inner, groups)
    slots = _ss_slots(batch, seq_len, groups, d_state, d_inner // nsg)
    params = mx.array([batch, seq_len, d_inner, groups, flags, n_chunks, slots], dtype=mx.uint32)
    f32 = mx.float32
    if batch == 0 or d_inner == 0 or seq_len == 0:
        zx = mx.zeros((batch, seq_len, d_inner), f32)
        zb = mx.zeros((batch, seq_len, groups, d_state), f32)
        dinit = (
            dfinal.astype(f32) if dfinal is not None else mx.zeros((batch, d_inner, d_state), f32)
        )
        return (
            zx,
            zx,
            mx.zeros((d_inner, d_state), f32),
            zb,
            zb,
            mx.zeros((d_inner,), f32),
            zx,
            mx.zeros((d_inner,), f32),
            dinit,
        )
    dx, ddt, dz, dB, dC, dA_part, dD_part, dbias_part, dinit = kernel(
        inputs=[
            *io,
            mx.contiguous(A.astype(f32)),
            _mlx_f32_or_dummy(D),
            _mlx_f32_or_dummy(dt_bias),
            _mlx_f32_or_dummy(dfinal),
            ckpt,
            params,
        ],
        grid=(d_inner * 32, batch, 1),
        threadgroup=(nsg * 32, 1, 1),
        output_shapes=[
            (batch, seq_len, d_inner),
            (batch, seq_len, d_inner),
            (batch, seq_len, d_inner),
            (slots, batch, seq_len, groups, d_state),
            (slots, batch, seq_len, groups, d_state),
            (batch, d_inner, d_state),
            (batch, d_inner),
            (batch, d_inner),
            (batch, d_inner, d_state),
        ],
        output_dtypes=[f32] * 9,
        init_value=0,
    )
    return (
        dx,
        ddt,
        mx.sum(dA_part, axis=0),
        mx.sum(dB, axis=0),
        mx.sum(dC, axis=0),
        mx.sum(dD_part, axis=0),
        dz,
        mx.sum(dbias_part, axis=0),
        dinit,
    )


def mlx_selective_scan(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
    initial_state: Any | None = None,
    return_final_state: bool = False,
) -> Any:
    """Dispatch the Mamba-1 selective scan on MLX (B, C already 4D) with a custom VJP."""
    cfg = get_config()
    names = ["x", "dt", "A", "B", "C", "D", "z", "dt_bias", "initial_state"]
    given: list[Any] = [x, dt, A, B, C, D, z, dt_bias, initial_state]
    present = [i for i, t in enumerate(given) if t is not None]

    def _unpack(primals: Any) -> list[Any]:
        full: list[Any] = [None] * len(names)
        for slot, i in enumerate(present):
            full[i] = primals[slot]
        return full

    # MLX cannot tell a traced call from inference: always write the checkpoints.
    def _fn_impl(*primals: Any) -> Any:
        a = _unpack(primals)
        return _run_mlx_ss_fwd(*a, dt_softplus=dt_softplus, save_ckpt=True)

    def _fn_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        a = _unpack(primals)
        dy = cotangents[0] if cotangents[0] is not None else mx.zeros_like(outputs[0])
        dx, ddt, dA, dB, dC, dD, dz, dbias, dinit = _run_mlx_ss_bwd(
            a[0],
            a[1],
            a[2],
            a[3],
            a[4],
            a[5],
            a[6],
            a[7],
            dy,
            cotangents[1],
            outputs[2],
            dt_softplus=dt_softplus,
        )
        grads = [dx, ddt, dA, dB, dC, dD, dz, dbias, dinit]
        return tuple(grads[i].astype(given[i].dtype) for i in present)

    fn: Any = mx.custom_function(_fn_impl)
    fn.vjp(_fn_vjp)
    y, final_state, _ckpt = fn(*[given[i] for i in present])
    if cfg.check_faults:
        _check_mlx_finite((y, final_state), "selective_scan")
    return (y, final_state) if return_final_state else y


def mlx_selective_scan_step(
    x: Any,
    dt: Any,
    A: Any,
    B: Any,
    C: Any,
    state: Any,
    D: Any | None = None,
    z: Any | None = None,
    *,
    dt_bias: Any | None = None,
    dt_softplus: bool = False,
) -> tuple[Any, Any]:
    """One decode step on MLX; returns ``(y, new_state fp32)``."""
    batch, d_inner = (int(v) for v in x.shape)
    groups, d_state = int(B.shape[1]), int(B.shape[2])
    kernel, bitcast_bf16, kernel_dtype = _mlx_ss_setup(x, "step", d_state)
    io = [
        _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        for t in (x, dt, B, C, z if z is not None else x)
    ]
    flags = _ss_flags(
        has_d=D is not None,
        has_z=z is not None,
        has_bias=dt_bias is not None,
        softplus=dt_softplus,
        has_state=True,
        save_ckpt=False,
    )
    params = mx.array([batch, 1, d_inner, groups, flags, 1, 1], dtype=mx.uint32)
    total = batch * d_inner
    if total == 0:
        return mx.zeros(x.shape, x.dtype), mx.zeros((batch, d_inner, d_state), mx.float32)
    raw_y, new_state = kernel(
        inputs=[
            *io,
            mx.contiguous(A.astype(mx.float32)),
            _mlx_f32_or_dummy(D),
            _mlx_f32_or_dummy(dt_bias),
            mx.contiguous(state.astype(mx.float32)),
            params,
        ],
        grid=(total, 1, 1),
        threadgroup=(min(_SS_STEP_THREADS, total), 1, 1),
        output_shapes=[(batch, d_inner), (batch, d_inner, d_state)],
        output_dtypes=[kernel_dtype, mx.float32],
    )
    y = _from_kernel_io(raw_y, orig_dtype=x.dtype, bitcast_bf16=bitcast_bf16)
    if get_config().check_faults:
        _check_mlx_finite((y, new_state), "selective_scan_step")
    return y, new_state


# =============================================================================
# RWKV-4 WKV (one thread per (batch, channel), sequential in time)
# =============================================================================

_RK4_CHUNK = 16
_RK4_THREADS = 256
_RK4_HAS_STATE = 1
_RK4_SAVE_CKPT = 2

_MLX_RK4_IO = {
    "fwd": (
        ["k", "v", "time_decay", "time_first", "init_state", "params"],
        ["y", "final_state", "ckpt"],
        """
rwkv4_fwd_impl(
    MA_IO_CONST_PTR(k), MA_IO_CONST_PTR(v), MA_CONST_PTR(float, time_decay),
    MA_CONST_PTR(float, time_first), MA_CONST_PTR(float, init_state),
    MA_CONST_PTR(uint, params), MA_IO_PTR(y), (device float*)(final_state),
    (device float*)(ckpt), thread_position_in_grid.xy);
""",
    ),
    "bwd": (
        ["k", "v", "dy", "time_decay", "time_first", "ckpt", "params"],
        ["dk", "dv", "dtd_part", "dtf_part"],
        """
rwkv4_bwd_impl(
    MA_IO_CONST_PTR(k), MA_IO_CONST_PTR(v), MA_IO_CONST_PTR(dy),
    MA_CONST_PTR(float, time_decay), MA_CONST_PTR(float, time_first),
    MA_CONST_PTR(float, ckpt), MA_CONST_PTR(uint, params), (device float*)(dk),
    (device float*)(dv), (device float*)(dtd_part), (device float*)(dtf_part),
    thread_position_in_grid.xy);
""",
    ),
}


def _mlx_rk4_setup(k: Any, pass_kind: Literal["fwd", "bwd"]) -> tuple[Any, bool, Any]:
    cfg = get_config()
    io_dtype = _mlx_dtype_to_io_name(k.dtype, "rwkv4")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    key = SpecializationKey(
        framework="mlx",
        op_name="rwkv4",
        pass_kind=pass_kind,
        effective_tier=effective_tier,
        io_dtype=io_dtype,
    )
    inputs, outputs, body = _MLX_RK4_IO[pass_kind]

    def _compile(header_src: str, body_src: str) -> Any:
        return mx.fast.metal_kernel(
            name=f"ma_rwkv4_{pass_kind}_{effective_tier.lower()}_{io_dtype}",
            input_names=inputs,
            output_names=outputs,
            source=body_src,
            header=header_src,
            ensure_row_contiguous=True,
        )

    kernel, cache_hit = get_or_compile_shader(
        key,
        shader_file="rwkv4.metal",
        entry_name=f"rwkv4_{pass_kind}",
        compiler_fn=_compile,
        mlx_body=body,
    )
    record_dispatch(
        op_name="rwkv4",
        pass_kind=pass_kind,
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )
    return kernel, bitcast_bf16, mx.uint16 if bitcast_bf16 else k.dtype


def _run_mlx_rk4_fwd(
    time_decay: Any, time_first: Any, k: Any, v: Any, initial_state: Any | None
) -> tuple[Any, Any, Any]:
    batch, seq_len, channels = (int(s) for s in k.shape)
    n_chunks = max(1, _ceil_div(seq_len, _RK4_CHUNK))
    if batch * channels == 0 or seq_len == 0:
        fin = (
            initial_state.astype(mx.float32)
            if initial_state is not None
            else mx.stack(
                [
                    mx.zeros((batch, channels)),
                    mx.zeros((batch, channels)),
                    mx.full((batch, channels), -1e38),
                ],
                axis=1,
            )
        )
        return mx.zeros(k.shape, k.dtype), fin, mx.zeros((batch, n_chunks, 3, channels))
    kernel, bitcast_bf16, kernel_dtype = _mlx_rk4_setup(k, "fwd")
    k_io, v_io = (
        _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True) for t in (k, v)
    )
    flags = _RK4_SAVE_CKPT | (_RK4_HAS_STATE if initial_state is not None else 0)
    params = mx.array([batch, seq_len, channels, flags, n_chunks], dtype=mx.uint32)
    raw_y, final_state, ckpt = kernel(
        inputs=[
            k_io,
            v_io,
            _mlx_f32_or_dummy(time_decay),
            _mlx_f32_or_dummy(time_first),
            _mlx_f32_or_dummy(initial_state),
            params,
        ],
        grid=(channels, batch, 1),
        threadgroup=(min(_RK4_THREADS, channels), 1, 1),
        output_shapes=[
            (batch, seq_len, channels),
            (batch, 3, channels),
            (batch, n_chunks, 3, channels),
        ],
        output_dtypes=[kernel_dtype, mx.float32, mx.float32],
    )
    y = _from_kernel_io(raw_y, orig_dtype=k.dtype, bitcast_bf16=bitcast_bf16)
    return y, final_state, ckpt


def _run_mlx_rk4_bwd(
    time_decay: Any, time_first: Any, k: Any, v: Any, dy: Any, ckpt: Any
) -> tuple[Any, Any, Any, Any]:
    """Returns fp32 (d_time_decay, d_time_first, dk, dv)."""
    batch, seq_len, channels = (int(s) for s in k.shape)
    if batch * channels == 0 or seq_len == 0:
        zc = mx.zeros((channels,), mx.float32)
        zk = mx.zeros(k.shape, mx.float32)
        return zc, zc, zk, zk
    n_chunks = _ceil_div(seq_len, _RK4_CHUNK)
    kernel, bitcast_bf16, _kernel_dtype = _mlx_rk4_setup(k, "bwd")
    io = [
        _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        for t in (k, v, dy.astype(k.dtype))
    ]
    params = mx.array([batch, seq_len, channels, 0, n_chunks], dtype=mx.uint32)
    dk, dv, dtd, dtf = kernel(
        inputs=[
            *io,
            _mlx_f32_or_dummy(time_decay),
            _mlx_f32_or_dummy(time_first),
            _mlx_f32_or_dummy(ckpt),
            params,
        ],
        grid=(channels, batch, 1),
        threadgroup=(min(_RK4_THREADS, channels), 1, 1),
        output_shapes=[k.shape, k.shape, (batch, channels), (batch, channels)],
        output_dtypes=[mx.float32] * 4,
    )
    return dtd.sum(0), dtf.sum(0), dk, dv


def mlx_rwkv4(
    time_decay: Any,
    time_first: Any,
    k: Any,
    v: Any,
    *,
    initial_state: Any | None = None,
    return_final_state: bool = False,
) -> Any:
    """Dispatch the RWKV-4 WKV recurrence on MLX with a custom VJP.

    No gradient flows into ``initial_state`` (zeros are returned for it).
    """
    given: list[Any] = [time_decay, time_first, k, v, initial_state]
    present = [i for i, t in enumerate(given) if t is not None]

    def _unpack(primals: Any) -> list[Any]:
        full: list[Any] = [None] * len(given)
        for slot, i in enumerate(present):
            full[i] = primals[slot]
        return full

    def _fn_impl(*primals: Any) -> Any:
        a = _unpack(primals)
        return _run_mlx_rk4_fwd(a[0], a[1], a[2], a[3], a[4])

    def _fn_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        a = _unpack(primals)
        dy = cotangents[0] if cotangents[0] is not None else mx.zeros_like(outputs[0])
        dtd, dtf, dk, dv = _run_mlx_rk4_bwd(a[0], a[1], a[2], a[3], dy, outputs[2])
        grads: list[Any] = [dtd, dtf, dk, dv, mx.zeros_like(a[4]) if a[4] is not None else None]
        return tuple(grads[i].astype(given[i].dtype) for i in present)

    fn: Any = mx.custom_function(_fn_impl)
    fn.vjp(_fn_vjp)
    y, final_state, _ckpt = fn(*[given[i] for i in present])
    if get_config().check_faults:
        _check_mlx_finite((y, final_state), "rwkv4")
    return (y, final_state) if return_final_state else y


# =============================================================================
# xLSTM mLSTM (stabilizer scan kernel + the RWKV-7 kernels)
# =============================================================================

_MLSTM_SCAN_THREADS = 256

_MLX_MLSTM_SCAN_IO = {
    "fwd": (
        ["lf", "ig", "m0", "params"],
        ["m"],
        """
mlstm_scan_fwd_impl(
    MA_CONST_PTR(float, lf), MA_CONST_PTR(float, ig), MA_CONST_PTR(float, m0),
    MA_CONST_PTR(uint, params), (device float*)(m), thread_position_in_grid.xy);
""",
    ),
    "bwd": (
        ["lf", "ig", "m0", "m", "gm", "params"],
        ["dlf", "dig", "dm0"],
        """
mlstm_scan_bwd_impl(
    MA_CONST_PTR(float, lf), MA_CONST_PTR(float, ig), MA_CONST_PTR(float, m0),
    MA_CONST_PTR(float, m), MA_CONST_PTR(float, gm), MA_CONST_PTR(uint, params),
    (device float*)(dlf), (device float*)(dig), (device float*)(dm0),
    thread_position_in_grid.xy);
""",
    ),
}


def _mlstm_subheads(k_dim: int) -> tuple[int, int]:
    """``(padded K, sub-head K)``: K zero-padded to a multiple of 32, split for the RWKV-7 kernels."""
    k_pad = _ceil_div(k_dim, 32) * 32
    for k_sub in (128, 64, 32):
        if k_pad % k_sub == 0:
            return k_pad, k_sub
    raise AssertionError("unreachable")


def _mlx_mlstm_scan_kernel(pass_kind: Literal["fwd", "bwd"]) -> Any:
    cfg = get_config()
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    key = SpecializationKey(
        framework="mlx",
        op_name="mlstm",
        pass_kind=f"scan_{pass_kind}",
        effective_tier=effective_tier,
        io_dtype="fp32",
    )
    inputs, outputs, body = _MLX_MLSTM_SCAN_IO[pass_kind]

    def _compile(header_src: str, body_src: str) -> Any:
        return mx.fast.metal_kernel(
            name=f"ma_mlstm_scan_{pass_kind}_{effective_tier.lower()}",
            input_names=inputs,
            output_names=outputs,
            source=body_src,
            header=header_src,
            ensure_row_contiguous=True,
        )

    kernel, cache_hit = get_or_compile_shader(
        key,
        shader_file="mlstm.metal",
        entry_name=f"mlstm_scan_{pass_kind}",
        compiler_fn=_compile,
        mlx_body=body,
    )
    record_dispatch(
        op_name="mlstm",
        pass_kind=pass_kind,
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )
    return kernel


def _mlx_mlstm_scan(lf: Any, ig: Any, m0: Any | None) -> Any:
    """``m_t = max(lf_t + m_{t-1}, ig_t)`` over fp32 ``(B, T, H)`` with a custom VJP."""
    batch, seq_len, heads = (int(s) for s in lf.shape)
    has_m0 = m0 is not None
    params = mx.array([batch, seq_len, heads, 1 if has_m0 else 0, 0, 0, 0, 0], dtype=mx.uint32)
    grid = (heads, batch, 1)
    group = (min(_MLSTM_SCAN_THREADS, heads), 1, 1)

    def _fn_impl(*primals: Any) -> Any:
        (m,) = _mlx_mlstm_scan_kernel("fwd")(
            inputs=[
                _mlx_f32_or_dummy(primals[0]),
                _mlx_f32_or_dummy(primals[1]),
                _mlx_f32_or_dummy(primals[2] if has_m0 else None),
                params,
            ],
            grid=grid,
            threadgroup=group,
            output_shapes=[(batch, seq_len, heads)],
            output_dtypes=[mx.float32],
        )
        return m

    def _fn_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        gm = cotangents[0] if isinstance(cotangents, (tuple, list)) else cotangents
        m = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        dlf, dig, dm0 = _mlx_mlstm_scan_kernel("bwd")(
            inputs=[
                _mlx_f32_or_dummy(primals[0]),
                _mlx_f32_or_dummy(primals[1]),
                _mlx_f32_or_dummy(primals[2] if has_m0 else None),
                _mlx_f32_or_dummy(m),
                _mlx_f32_or_dummy(gm),
                params,
            ],
            grid=grid,
            threadgroup=group,
            output_shapes=[(batch, seq_len, heads), (batch, seq_len, heads), (batch, heads)],
            output_dtypes=[mx.float32] * 3,
        )
        return (dlf, dig, dm0) if has_m0 else (dlf, dig)

    fn: Any = mx.custom_function(_fn_impl)
    fn.vjp(_fn_vjp)
    return fn(*([lf, ig, m0] if has_m0 else [lf, ig]))


# Chunk length of the chunk-parallel path, and the largest per-head state ``K * (V + 1)``
# that still goes to the sequential RWKV-7 kernels (see the PyTorch dispatcher; MLX cannot
# tell whether a gradient will be taken, so one limit serves both passes).
_MLSTM_CHUNK = 128
_MLSTM_KERNEL_MAX_STATE = 2048


def _mlstm_record(pass_kind: str, execution_path: str) -> None:
    cfg = get_config()
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    record_dispatch(
        op_name="mlstm",
        pass_kind=pass_kind,
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path=execution_path,
        cache_hit=False,
    )


def _mlx_mlstm_step(
    q: Any, k: Any, v: Any, i32: Any, lf: Any, state: tuple[Any, Any, Any] | None, eps: float
) -> tuple[Any, tuple[Any, Any, Any]]:
    """One token (decoding): the recurrence itself, on fp32 inputs of one token.
    Returns ``h`` ``(B, 1, H, V)`` in fp32 and the new state."""
    lf_m, ig = lf[:, 0], i32[:, 0]
    if state is not None:
        lf_m = lf_m + state[2]
    m = mx.maximum(lf_m, ig)
    n = mx.exp(ig - m)[..., None] * k[:, 0]
    c = n[..., None] * v[:, 0, :, None, :]
    if state is not None:
        keep = mx.exp(lf_m - m)
        c = c + keep[..., None, None] * state[0]
        n = n + keep[..., None] * state[1]
    qs = q[:, 0] * int(q.shape[-1]) ** -0.5
    num = (qs[..., None] * c).sum(axis=-2)
    denom = mx.maximum(mx.abs((qs * n).sum(axis=-1)), mx.exp(-m)) + eps
    return (num / denom[..., None])[:, None], (c, n, m)


def _mlx_mlstm_kernels(
    q: Any, k: Any, v_aug: Any, i32: Any, lf: Any, m: Any, state: Any | None, m0: Any | None
) -> tuple[Any, Any]:
    """The matrix memory on the RWKV-7 kernels (fp32): decay ``lf_t + m_{t-1} - m_t``, keys
    ``e^{i_t - m_t} k_t``.  ``m`` enters as a constant: the memory only depends on it
    through the overall factor ``e^{-m_t}``, whose gradient ``corr`` adds back exactly.
    """
    f32 = mx.float32
    batch, seq_len, heads, k_dim = (int(s) for s in q.shape)
    v_cols = int(v_aug.shape[-1])
    m_sg = mx.stop_gradient(m)
    m_first = m0[:, None] if m0 is not None else mx.zeros((batch, 1, heads), dtype=f32)
    w = lf + mx.concatenate([m_first, m_sg[:, :-1]], axis=1) - m_sg
    gain = mx.exp(i32 - m_sg)

    k_pad, k_sub = _mlstm_subheads(k_dim)
    subs = k_pad // k_sub
    sub_shape = (batch, seq_len, heads * subs, k_sub)

    def _split(t: Any) -> Any:
        if k_pad != k_dim:
            t = mx.pad(t, [(0, 0), (0, 0), (0, 0), (0, k_pad - k_dim)])
        return t.reshape(sub_shape)

    w_s = mx.broadcast_to(w[..., None, None], (batch, seq_len, heads, subs, k_sub)).reshape(
        sub_shape
    )
    v_s = mx.broadcast_to(v_aug[:, :, :, None], (batch, seq_len, heads, subs, v_cols)).reshape(
        batch, seq_len, heads * subs, v_cols
    )
    zeros = mx.zeros(sub_shape, dtype=f32)
    if state is not None:
        if k_pad != k_dim:
            state = mx.pad(state, [(0, 0), (0, 0), (0, k_pad - k_dim), (0, 0)])
        state = state.reshape(batch, heads * subs, k_sub, v_cols)
    y_s, fin_s = mlx_rwkv7(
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
    corr = mx.exp(m_sg - m)  # == 1; restores d/dm of the e^{-m_t} factor of the memory
    y = y_s.reshape(batch, seq_len, heads, subs, v_cols).sum(axis=3) * corr[..., None]
    fin = fin_s.reshape(batch, heads, k_pad, v_cols)[:, :, :k_dim]
    return y, fin * corr[:, -1, :, None, None]


def _mlx_mlstm_chunked(
    q: Any,
    k: Any,
    v_aug: Any,
    i32: Any,
    lf: Any,
    m: Any,
    state: Any | None,
    m0: Any | None,
    *,
    exact_fp32: bool,
) -> tuple[Any, Any]:
    """The matrix memory in chunks of ``_MLSTM_CHUNK`` tokens, on batched matmuls (fp32).

    With ``w_t = lf_t + m_{t-1} - m_t`` and ``g_t = i_t - m_t`` (both ``<= 0`` by the
    definition of ``m``, so nothing overflows), token ``t`` of a chunk sees the state
    before the chunk with weight ``exp(sum_{r <= t} w_r)`` and token ``u <= t`` of the
    chunk with ``D[t, u] = exp(sum_{u < r <= t} w_r + g_u)``.  Each range sum is
    accumulated from its own start rather than taken as a difference of prefix sums,
    which would cancel after a strong forget.  Only the chunk-boundary states are formed
    (the last row of ``D`` weights a chunk's own tokens).
    """
    f32 = mx.float32
    batch, seq_len, heads, k_dim = (int(s) for s in q.shape)
    v_cols = int(v_aug.shape[-1])
    length = min(_MLSTM_CHUNK, seq_len)
    n_chunks = _ceil_div(seq_len, length)
    pad = n_chunks * length - seq_len

    def _chunks(t: Any, fill: float = 0.0) -> Any:
        """``(B, T, H, ...)`` -> ``(B, H, n_chunks, length, ...)``"""
        if pad:
            widths = [(0, 0), (0, pad)] + [(0, 0)] * (t.ndim - 2)
            t = mx.pad(t, widths, constant_values=fill)
        t = t.reshape(batch, n_chunks, length, heads, *t.shape[3:])
        return t.transpose(0, 3, 1, 2, *range(4, t.ndim))

    m_first = m0[:, None] if m0 is not None else mx.zeros((batch, 1, heads), dtype=f32)
    # Padding tokens: no decay (w = 0) and no input (g = -inf), so the state stays put.
    w_c = _chunks(lf + mx.concatenate([m_first, m[:, :-1]], axis=1) - m)
    g_c = _chunks(i32 - m, -1e30)
    q_c, k_c, v_c = _chunks(q) * k_dim**-0.5, _chunks(k), _chunks(v_aug)
    w_prev = mx.exp(mx.cumsum(w_c, axis=-1))
    causal = mx.tril(mx.ones((length, length), dtype=mx.bool_))
    below = mx.tril(mx.ones((length, length), dtype=f32), k=-1)
    log_d = mx.cumsum(w_c[..., :, None] * below, axis=-2) + g_c[..., None, :]
    d = mx.exp(mx.where(causal, log_d, -1e30))

    local = _mlx_matmul((k_c * d[..., -1, :, None]).swapaxes(-1, -2), v_c, exact_fp32=exact_fp32)
    decay = w_prev[..., -1]
    if state is None:
        state = mx.zeros((batch, heads, k_dim, v_cols), dtype=f32)
    before = []
    for c in range(n_chunks):
        before.append(state)
        state = state * decay[:, :, c, None, None] + local[:, :, c]
    y = _mlx_matmul(q_c, mx.stack(before, axis=2), exact_fp32=exact_fp32) * w_prev[..., None]
    qk = _mlx_matmul(q_c, k_c.swapaxes(-1, -2), exact_fp32=exact_fp32)
    y = y + _mlx_matmul(qk * d, v_c, exact_fp32=exact_fp32)
    y = y.transpose(0, 2, 3, 1, 4).reshape(batch, n_chunks * length, heads, v_cols)
    return (y[:, :seq_len] if pad else y), state


# Chunk-parallel forward for large heads on Metal 4 tensor ops (mlstm_tc.metal): one
# kernel builds the 64 x 64 chunk maps for all chunks at once, one walks the chunks per
# tile of value columns with the state tile in threadgroup memory.
_MLX_MLSTM_TC_TIERS: frozenset[str] = frozenset({"TIER_M5"})
_MLSTM_TC_ENABLED = True
_MLSTM_TC_MIN_STATE = 2048
_MLSTM_TC_MAX_K = 832

_MLX_MLSTM_TC_IO = {
    "prep": (
        ["q", "k", "lf", "ig", "q_tail", "k_tail", "lf_tail", "ig_tail", "params"],
        ["P", "gv"],
        """
threadgroup float _tc_d[64 * 64];
threadgroup float _tc_v[2 * 64];
ma_mlstm_tc::prep_impl<{relaxed}>(
    MA_IO_CONST_PTR(q), MA_IO_CONST_PTR(k), MA_CONST_PTR(float, lf), MA_CONST_PTR(float, ig),
    MA_IO_CONST_PTR(q_tail), MA_IO_CONST_PTR(k_tail), MA_CONST_PTR(float, lf_tail),
    MA_CONST_PTR(float, ig_tail), MA_CONST_PTR(uint, params),
    (device float*)(P), (device float*)(gv),
    threadgroup_position_in_grid, thread_index_in_threadgroup, _tc_d, _tc_v);
""",
    ),
    "scan": (
        ["q", "k", "v", "q_tail", "k_tail", "v_tail", "P", "gv", "c0", "n0", "m0", "params"],
        ["y", "rden", "cfin", "nfin", "mfin"],
        """
threadgroup float _tc_s[D_STATE * {vt}];
threadgroup float _tc_vd[64 * {vt}];
threadgroup float _tc_o[64 * {vt}];
threadgroup float _tc_ar[3 * 64];
ma_mlstm_tc::scan_impl<{relaxed}, {vt}, 4>(
    MA_IO_CONST_PTR(q), MA_IO_CONST_PTR(k), MA_IO_CONST_PTR(v),
    MA_IO_CONST_PTR(q_tail), MA_IO_CONST_PTR(k_tail), MA_IO_CONST_PTR(v_tail),
    MA_CONST_PTR(float, P), MA_CONST_PTR(float, gv), MA_CONST_PTR(float, c0),
    MA_CONST_PTR(float, n0), MA_CONST_PTR(float, m0), MA_CONST_PTR(uint, params),
    (device float*)(y), (device float*)(rden), (device float*)(cfin),
    (device float*)(nfin), (device float*)(mfin),
    threadgroup_position_in_grid, thread_index_in_threadgroup, _tc_s, _tc_vd, _tc_o, _tc_ar);
""",
    ),
}


def _mlstm_tc_vt(k_dim: int) -> int:
    """Value columns per scan threadgroup (``SCAN_VT`` in ``mlstm_tc.metal``)."""
    return 32 if k_dim <= 96 else (16 if k_dim <= 352 else 8)


def _mlx_mlstm_tc_kernel(pass_kind: str, k_dim: int, v_dim: int, relaxed: bool) -> Any:
    cfg = get_config()
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    vt = _mlstm_tc_vt(k_dim)
    key = SpecializationKey(
        framework="mlx",
        op_name="mlstm",
        pass_kind=f"tc_{pass_kind}_r{int(relaxed)}",
        effective_tier=effective_tier,
        io_dtype="fp32",
        head_dim=v_dim,
        d_state=k_dim,
    )
    inputs, outputs, body = _MLX_MLSTM_TC_IO[pass_kind]

    def _compile(header_src: str, body_src: str) -> Any:
        return mx.fast.metal_kernel(
            name=(
                f"ma_mlstm_tc_{pass_kind}_r{int(relaxed)}_{effective_tier.lower()}"
                f"_v{v_dim}_k{k_dim}"
            ),
            input_names=inputs,
            output_names=outputs,
            source=body_src,
            header=header_src,
            ensure_row_contiguous=True,
        )

    kernel, cache_hit = get_or_compile_shader(
        key,
        shader_file="mlstm_tc.metal",
        entry_name=f"mlstm_tc_{pass_kind}_r{int(relaxed)}",
        compiler_fn=_compile,
        mlx_body=body.format(relaxed="true" if relaxed else "false", vt=vt),
    )
    record_dispatch(
        op_name="mlstm",
        pass_kind="fwd",
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="tensor_ops",
        cache_hit=cache_hit,
    )
    return kernel


def _mlx_mlstm_tc_fwd(
    q: Any,
    k: Any,
    v: Any,
    i32: Any,
    lf: Any,
    state: tuple[Any, Any, Any] | None,
    *,
    eps: float,
    relaxed: bool,
) -> tuple[Any, Any, Any, Any]:
    """Large-head forward on the tensor-op kernels (fp32 inputs).

    Returns ``h`` ``(B, T, H, V)`` in fp32 and the final ``(C, n, m)``.
    """
    f32 = mx.float32
    batch, seq_len, heads, k_dim = (int(s) for s in q.shape)
    v_dim = int(v.shape[-1])
    vt = _mlstm_tc_vt(k_dim)
    n_chunks = _ceil_div(seq_len, 64)
    rem = seq_len % 64
    q, k, v = mx.contiguous(q), mx.contiguous(k), mx.contiguous(v)
    lf_k, ig_k = _mlx_f32_or_dummy(lf), _mlx_f32_or_dummy(i32)
    if rem:
        start = seq_len - rem

        def _tail(t: Any, fill: float = 0.0) -> Any:
            widths = [(0, 0), (0, 64 - rem)] + [(0, 0)] * (t.ndim - 2)
            return mx.pad(t[:, start:], widths, constant_values=fill)

        q_t, k_t, v_t = _tail(q), _tail(k), _tail(v)
        lf_t, ig_t = _tail(lf), _tail(i32, -1e30)
    else:
        q_t, k_t, v_t, lf_t, ig_t = q, k, v, lf_k, ig_k
    has_state = state is not None
    params = mx.array(
        [
            batch,
            seq_len,
            heads,
            1 if has_state else 0,
            _f32_to_u32_bits(k_dim**-0.5),
            _f32_to_u32_bits(eps),
            n_chunks,
            0,
        ],
        dtype=mx.uint32,
    )
    group = (128, 1, 1)
    p_maps, gv = _mlx_mlstm_tc_kernel("prep", k_dim, v_dim, relaxed)(
        inputs=[q, k, lf_k, ig_k, q_t, k_t, lf_t, ig_t, params],
        grid=(n_chunks * 128, heads, batch),
        threadgroup=group,
        output_shapes=[(batch, n_chunks, heads, 64, 64), (batch, n_chunks, heads, 4, 64)],
        output_dtypes=[f32, f32],
    )
    c0, n0, m0 = state if state is not None else (None, None, None)
    y, rden, c_fin, n_fin, m_fin = _mlx_mlstm_tc_kernel("scan", k_dim, v_dim, relaxed)(
        inputs=[
            q,
            k,
            v,
            q_t,
            k_t,
            v_t,
            p_maps,
            gv,
            _mlx_f32_or_dummy(c0),
            _mlx_f32_or_dummy(n0),
            _mlx_f32_or_dummy(m0),
            params,
        ],
        grid=((v_dim // vt + 1) * 128, heads, batch),
        threadgroup=group,
        output_shapes=[
            (batch, seq_len, heads, v_dim),
            (batch, seq_len, heads),
            (batch, heads, k_dim, v_dim),
            (batch, heads, k_dim),
            (batch, heads),
        ],
        output_dtypes=[f32] * 5,
    )
    return y * rden[..., None], c_fin, n_fin, m_fin


def _mlx_mlstm_seq(
    q32: Any,
    k32: Any,
    v32: Any,
    i32: Any,
    lf: Any,
    c0: Any | None,
    n0: Any | None,
    m0: Any | None,
    *,
    eps: float,
    exact_fp32: bool,
    record: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """``(h, C, n, m)`` in fp32 on the differentiable routes: the stabilizer scan, then
    the RWKV-7 kernels (small heads) or chunked batched matmuls (large heads)."""
    f32 = mx.float32
    batch, seq_len, heads, k_dim = (int(s) for s in q32.shape)
    v_dim = int(v32.shape[-1])
    v_aug = mx.concatenate([v32, mx.ones((batch, seq_len, heads, 1), dtype=f32)], axis=-1)
    state = None
    if c0 is not None and n0 is not None:
        state = mx.concatenate([c0, n0[..., None]], axis=-1)
    m = _mlx_mlstm_scan(lf, i32, m0)
    if k_dim * (v_dim + 1) <= _MLSTM_KERNEL_MAX_STATE:
        y, fin = _mlx_mlstm_kernels(q32, k32, v_aug, i32, lf, m, state, m0)
    else:
        if record:
            _mlstm_record("fwd", "hybrid_matmul")
        y, fin = _mlx_mlstm_chunked(q32, k32, v_aug, i32, lf, m, state, m0, exact_fp32=exact_fp32)
    denom = mx.maximum(mx.abs(y[..., v_dim]), mx.exp(-m)) + eps
    return y[..., :v_dim] / denom[..., None], fin[..., :v_dim], fin[..., v_dim], m[:, -1]


def _mlstm_tc_available() -> bool:
    _, effective_tier = resolve_tier("mlx", get_config())
    return _MLSTM_TC_ENABLED and effective_tier in _MLX_MLSTM_TC_TIERS


def _mlx_mlstm_use_tc(k_dim: int, v_dim: int) -> bool:
    """Large heads go to the tensor-op kernels where the tier has them."""
    return (
        k_dim * (v_dim + 1) > _MLSTM_TC_MIN_STATE
        and k_dim % 8 == 0
        and k_dim <= _MLSTM_TC_MAX_K
        and v_dim % _mlstm_tc_vt(k_dim) == 0
        and _mlstm_tc_available()
    )


def _mlx_mlstm_tc(
    q32: Any,
    k32: Any,
    v32: Any,
    i32: Any,
    lf: Any,
    state: tuple[Any, Any, Any] | None,
    *,
    eps: float,
    relaxed: bool,
    exact_fp32: bool,
) -> tuple[Any, Any, Any, Any]:
    """The tensor-op forward.  A gradient, if one is taken, is that of the chunked-matmul
    route evaluated on the same inputs (the two agree to rounding), so the forward stays
    on the fast kernels whether or not a gradient follows."""
    has_state = state is not None

    def _fn_impl(*primals: Any) -> Any:
        q_p, k_p, v_p, i_p, lf_p = primals[:5]
        st = (primals[5], primals[6], primals[7]) if has_state else None
        return _mlx_mlstm_tc_fwd(q_p, k_p, v_p, i_p, lf_p, st, eps=eps, relaxed=relaxed)

    def _fn_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        def _ref(*p: Any) -> list[Any]:
            q_p, k_p, v_p, i_p, lf_p = p[:5]
            c0, n0, m0 = (p[5], p[6], p[7]) if has_state else (None, None, None)
            return list(
                _mlx_mlstm_seq(
                    q_p,
                    k_p,
                    v_p,
                    i_p,
                    lf_p,
                    c0,
                    n0,
                    m0,
                    eps=eps,
                    exact_fp32=exact_fp32,
                    record=False,
                )
            )

        _, grads = mx.vjp(_ref, list(primals), list(cotangents))
        return tuple(grads)

    fn: Any = mx.custom_function(_fn_impl)
    fn.vjp(_fn_vjp)
    args = [q32, k32, v32, i32, lf, *(state if state is not None else ())]
    h, c_fin, n_fin, m_fin = fn(*args)
    return h, c_fin, n_fin, m_fin


def mlx_mlstm(
    q: Any,
    k: Any,
    v: Any,
    igate: Any,
    fgate: Any,
    *,
    eps: float = 1e-6,
    initial_state: tuple[Any, Any, Any] | None = None,
    return_final_state: bool = False,
) -> Any:
    """Dispatch the xLSTM mLSTM recurrence on MLX.

    The stabilizer ``m`` is scanned by ``mlstm.metal`` (exact, sequential, fp32).  The
    matrix memory, with one extra value column of ones that carries the normalizer ``n``,
    then runs on the RWKV-7 kernels for small heads and on chunked batched matmuls for
    large ones; a single token is computed directly.  On tiers with Metal 4 tensor ops,
    large heads run on the chunk-parallel kernels of ``mlstm_tc.metal`` instead.
    """
    f32 = mx.float32
    batch, seq_len, heads, k_dim = (int(s) for s in q.shape)
    v_dim = int(v.shape[-1])
    c0 = n0 = m0 = None
    if initial_state is not None:
        c0, n0, m0 = (t.astype(f32) for t in initial_state)

    if seq_len == 0 or batch * heads == 0:
        h = mx.zeros((batch, seq_len, heads, v_dim), dtype=v.dtype)
        if not return_final_state:
            return h
        if c0 is None or n0 is None or m0 is None:
            c0 = mx.zeros((batch, heads, k_dim, v_dim), dtype=f32)
            n0 = mx.zeros((batch, heads, k_dim), dtype=f32)
            m0 = mx.zeros((batch, heads), dtype=f32)
        return h, (c0, n0, m0)

    q32, k32, i32 = q.astype(f32), k.astype(f32), igate.astype(f32)
    lf = -_mlx_softplus_f32(-fgate.astype(f32))
    if seq_len == 1:
        _mlstm_record("step", "framework")
        step_state = (c0, n0, m0) if c0 is not None and n0 is not None and m0 is not None else None
        h, fin_state = _mlx_mlstm_step(q32, k32, v.astype(f32), i32, lf, step_state, eps)
        h = h.astype(v.dtype)
        if get_config().check_faults:
            _check_mlx_finite((h,), "mlstm")
        return (h, fin_state) if return_final_state else h

    v32 = v.astype(f32)
    exact = _use_exact_fp32_matmul(v.dtype)
    if _mlx_mlstm_use_tc(k_dim, v_dim):
        tc_state = (c0, n0, m0) if c0 is not None and n0 is not None and m0 is not None else None
        h32, c_fin, n_fin, m_fin = _mlx_mlstm_tc(
            q32,
            k32,
            v32,
            i32,
            lf,
            tc_state,
            eps=eps,
            relaxed=not _use_full_fp32_tensor_ops(v.dtype),
            exact_fp32=exact,
        )
    else:
        h32, c_fin, n_fin, m_fin = _mlx_mlstm_seq(
            q32, k32, v32, i32, lf, c0, n0, m0, eps=eps, exact_fp32=exact
        )
    h = h32.astype(v.dtype)
    if get_config().check_faults:
        _check_mlx_finite((h,), "mlstm")
    if not return_final_state:
        return h
    return h, (c_fin, n_fin, m_fin)


# =============================================================================
# xLSTM sLSTM (one threadgroup per (batch, head), one thread per hidden unit)
# =============================================================================

_SLSTM_CHUNK = 32
_SLSTM_SCR = 7
_SLSTM_HAS_STATE = 1
_SLSTM_SAVE_CKPT = 2
_SLSTM_HAS_BIAS = 4

_MLX_SLSTM_IO = {
    "fwd": (
        ["x", "rk", "bias", "init_state", "params"],
        ["y", "final_state", "ckpt"],
        """
threadgroup float _ma_ybuf[2 * SLSTM_D];
slstm_fwd_impl(
    MA_IO_CONST_PTR(x), MA_CONST_PTR(float, rk), MA_CONST_PTR(float, bias),
    MA_CONST_PTR(float, init_state), MA_CONST_PTR(uint, params), MA_IO_PTR(y),
    (device float*)(final_state), (device float*)(ckpt),
    threadgroup_position_in_grid.x, threadgroup_position_in_grid.y,
    thread_position_in_threadgroup.x, _ma_ybuf);
""",
    ),
    "bwd": (
        ["x", "dy", "rk", "rtk", "bias", "ckpt", "params"],
        ["delta", "hprev", "scratch"],
        """
threadgroup float _ma_ybuf[2 * SLSTM_D];
threadgroup float _ma_dbuf[4 * SLSTM_D];
slstm_bwd_impl(
    MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dy), MA_CONST_PTR(float, rk),
    MA_CONST_PTR(float, rtk), MA_CONST_PTR(float, bias), MA_CONST_PTR(float, ckpt),
    MA_CONST_PTR(uint, params), (device float*)(delta), (device float*)(hprev),
    (device float*)(scratch),
    threadgroup_position_in_grid.x, threadgroup_position_in_grid.y,
    thread_position_in_threadgroup.x, _ma_ybuf, _ma_dbuf);
""",
    ),
}


def _mlx_slstm_setup(
    x: Any, pass_kind: Literal["fwd", "bwd"], head_dim: int
) -> tuple[Any, bool, Any]:
    cfg = get_config()
    io_dtype = _mlx_dtype_to_io_name(x.dtype, "slstm")
    requested_tier, effective_tier = resolve_tier("mlx", cfg)
    bitcast_bf16 = _needs_bf16_bitcast(io_dtype, effective_tier)
    key = SpecializationKey(
        framework="mlx",
        op_name="slstm",
        pass_kind=pass_kind,
        effective_tier=effective_tier,
        io_dtype=io_dtype,
        head_dim=head_dim,
    )
    inputs, outputs, body = _MLX_SLSTM_IO[pass_kind]

    def _compile(header_src: str, body_src: str) -> Any:
        return mx.fast.metal_kernel(
            name=f"ma_slstm_{pass_kind}_{effective_tier.lower()}_{io_dtype}_d{head_dim}",
            input_names=inputs,
            output_names=outputs,
            source=body_src,
            header=header_src,
            ensure_row_contiguous=True,
        )

    kernel, cache_hit = get_or_compile_shader(
        key,
        shader_file="slstm.metal",
        entry_name=f"slstm_{pass_kind}",
        compiler_fn=_compile,
        mlx_body=body,
    )
    record_dispatch(
        op_name="slstm",
        pass_kind=pass_kind,
        framework="mlx",
        requested_tier=requested_tier,
        executed_tier=effective_tier,
        execution_path="metal",
        cache_hit=cache_hit,
    )
    return kernel, bitcast_bf16, mx.uint16 if bitcast_bf16 else x.dtype


def _mlx_slstm_params(
    x: Any, bias: Any | None, initial_state: Any | None, save_ckpt: bool, n_chunks: int
) -> Any:
    batch, seq_len, _gates, heads, _head_dim = (int(s) for s in x.shape)
    flags = (
        (_SLSTM_HAS_STATE if initial_state is not None else 0)
        | (_SLSTM_SAVE_CKPT if save_ckpt else 0)
        | (_SLSTM_HAS_BIAS if bias is not None else 0)
    )
    return mx.array([batch, seq_len, heads, flags, n_chunks, 0, 0, 0], dtype=mx.uint32)


def _run_mlx_slstm_fwd(
    x: Any, r: Any, bias: Any | None, initial_state: Any | None
) -> tuple[Any, Any, Any]:
    batch, seq_len, _gates, heads, head_dim = (int(s) for s in x.shape)
    n_chunks = max(1, _ceil_div(seq_len, _SLSTM_CHUNK))
    state_shape = (batch, 4, heads, head_dim)
    ckpt_shape = (batch, n_chunks, 4, heads, head_dim)
    if batch * heads == 0 or seq_len == 0:
        fin = (
            initial_state.astype(mx.float32)
            if initial_state is not None
            else mx.zeros(state_shape, dtype=mx.float32)
        )
        y0 = mx.zeros((batch, seq_len, heads, head_dim), dtype=x.dtype)
        return y0, fin, mx.zeros(ckpt_shape, dtype=mx.float32)
    kernel, bitcast_bf16, kernel_dtype = _mlx_slstm_setup(x, "fwd", head_dim)
    raw_y, final_state, ckpt = kernel(
        inputs=[
            _to_kernel_io(x, bitcast_bf16=bitcast_bf16, force_contiguous=True),
            _mlx_f32_or_dummy(r.astype(mx.float32).transpose(1, 2, 3, 0)),
            _mlx_f32_or_dummy(bias),
            _mlx_f32_or_dummy(initial_state),
            _mlx_slstm_params(x, bias, initial_state, True, n_chunks),
        ],
        grid=(head_dim * heads, batch, 1),
        threadgroup=(head_dim, 1, 1),
        output_shapes=[(batch, seq_len, heads, head_dim), state_shape, ckpt_shape],
        output_dtypes=[kernel_dtype, mx.float32, mx.float32],
    )
    y = _from_kernel_io(raw_y, orig_dtype=x.dtype, bitcast_bf16=bitcast_bf16)
    return y, final_state, ckpt


def _run_mlx_slstm_bwd(
    x: Any, r: Any, bias: Any | None, dy: Any, ckpt: Any
) -> tuple[Any, Any, Any]:
    """Returns fp32 ``(dx, dr, dbias)``."""
    batch, seq_len, _gates, heads, head_dim = (int(s) for s in x.shape)
    f32 = mx.float32
    if batch * heads == 0 or seq_len == 0:
        return (
            mx.zeros(x.shape, dtype=f32),
            mx.zeros(r.shape, dtype=f32),
            mx.zeros((4, heads, head_dim), dtype=f32),
        )
    n_chunks = _ceil_div(seq_len, _SLSTM_CHUNK)
    kernel, bitcast_bf16, _kernel_dtype = _mlx_slstm_setup(x, "bwd", head_dim)
    x_io, dy_io = (
        _to_kernel_io(t, bitcast_bf16=bitcast_bf16, force_contiguous=True)
        for t in (x, dy.astype(x.dtype))
    )
    r32 = r.astype(f32)
    delta, hprev, _scratch = kernel(
        inputs=[
            x_io,
            dy_io,
            _mlx_f32_or_dummy(r32.transpose(1, 2, 3, 0)),
            _mlx_f32_or_dummy(r32.transpose(1, 3, 2, 0)),
            _mlx_f32_or_dummy(bias),
            _mlx_f32_or_dummy(ckpt),
            _mlx_slstm_params(x, bias, None, False, n_chunks),
        ],
        grid=(head_dim * heads, batch, 1),
        threadgroup=(head_dim, 1, 1),
        output_shapes=[
            (batch, seq_len, 4, heads, head_dim),
            (batch, seq_len, heads, head_dim),
            (batch * heads * _SLSTM_CHUNK * head_dim * _SLSTM_SCR,),
        ],
        output_dtypes=[f32] * 3,
    )
    # dR[g, h, j, l] = sum_{b, t} delta[b, t, g, h, j] * y_{t-1}[b, t, h, l]
    d_rows = delta.transpose(3, 2, 4, 0, 1).reshape(heads, 4 * head_dim, batch * seq_len)
    h_cols = hprev.transpose(2, 0, 1, 3).reshape(heads, batch * seq_len, head_dim)
    dr = _mlx_matmul(d_rows, h_cols, exact_fp32=_use_exact_fp32_matmul(x.dtype))
    dr = dr.reshape(heads, 4, head_dim, head_dim).transpose(1, 0, 2, 3)
    return delta, dr, delta.sum(axis=(0, 1))


def mlx_slstm(
    x: Any,
    r: Any,
    bias: Any | None = None,
    *,
    initial_state: Any | None = None,
    return_final_state: bool = False,
) -> Any:
    """Dispatch the xLSTM sLSTM recurrence on MLX with a custom VJP.

    No gradient flows into ``initial_state`` (zeros are returned for it).
    """
    given: list[Any] = [x, r, bias, initial_state]
    present = [i for i, t in enumerate(given) if t is not None]

    def _unpack(primals: Any) -> list[Any]:
        full: list[Any] = [None] * len(given)
        for slot, i in enumerate(present):
            full[i] = primals[slot]
        return full

    def _fn_impl(*primals: Any) -> Any:
        a = _unpack(primals)
        return _run_mlx_slstm_fwd(a[0], a[1], a[2], a[3])

    def _fn_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        a = _unpack(primals)
        dy = cotangents[0] if cotangents[0] is not None else mx.zeros_like(outputs[0])
        dx, dr, dbias = _run_mlx_slstm_bwd(a[0], a[1], a[2], dy, outputs[2])
        grads: list[Any] = [dx, dr, dbias, mx.zeros_like(a[3]) if a[3] is not None else None]
        return tuple(grads[i].astype(given[i].dtype) for i in present)

    fn: Any = mx.custom_function(_fn_impl)
    fn.vjp(_fn_vjp)
    y, final_state, _ckpt = fn(*[given[i] for i in present])
    if get_config().check_faults:
        _check_mlx_finite((y, final_state), "slstm")
    return (y, final_state) if return_final_state else y


def mlx_linear(x: mx.array, weight: mx.array, bias: mx.array | None = None) -> Any:
    """Dense layer ``x @ weight.T + bias`` on MLX.

    MLX's fp32 matmul already runs on the Metal 4 tensor ops in TF32 where the GPU has
    them; this only applies ``fp32_matmul_precision``: the default ``"highest"`` keeps
    fp32 results fp32-accurate there (three TF32 products), ``"high"`` is a plain matmul.
    """
    y = _mlx_matmul(x, mx.swapaxes(weight, -1, -2), exact_fp32=_use_exact_fp32_matmul(x.dtype))
    if bias is not None:
        y = y + bias
    if get_config().check_faults:
        _check_mlx_finite((y,), "linear")
    return y


__all__ = [
    "mlx_causal_conv1d",
    "mlx_causal_conv1d_update",
    "mlx_gated_deltanet",
    "mlx_gated_deltanet_block_step",
    "mlx_gated_deltanet_quant_step",
    "mlx_gated_deltanet_step",
    "mlx_linear",
    "mlx_mamba2_block_step",
    "mlx_mamba2_quant_step",
    "mlx_mamba2_ssd",
    "mlx_mamba2_step",
    "mlx_mlstm",
    "mlx_rmsnorm_gated",
    "mlx_rwkv4",
    "mlx_rwkv7",
    "mlx_rwkv7_block_step",
    "mlx_selective_scan",
    "mlx_selective_scan_step",
    "mlx_slstm",
]
