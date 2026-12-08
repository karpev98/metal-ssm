#include "common/traits.h"

// =============================================================================
// varlen_tile_map.metal
//   GPU-only cu_seqlens (int32 / int64) and 2D seq_idx (batch, total_tokens)
//   router for uniform 64-token physical chunks with ZERO CPU synchronization.
//
//   Unconditionally validates cu_seqlens[0] == 0, monotonicity, non-negativity,
//   and cu_seqlens[num_seqs] <= total_tokens on GPU: any invalid cu_seqlens
//   array or out-of-bounds / padded token t >= total_tokens is clamped to
//   `seq_id = -1` and `chunk_has_boundary = 1`.
//
// Parameter buffer `params` (6 uint32s):
//   [0] = mode          (0 = cu_seqlens int32, 1 = cu_seqlens int64, 2 = seq_idx int32)
//   [1] = batch         (1 for cu_seqlens; B for 2D seq_idx)
//   [2] = num_seqs      (len(cu_seqlens) - 1 for mode 0/1; optional max_seqs for mode 2)
//   [3] = total_tokens  (unpadded sequence length L)
//   [4] = t_pad         (padded sequence length = num_chunks * 64)
//   [5] = num_chunks    (t_pad / 64)
//
// Buffers:
//   buffer(0): cu_or_seq              (int32* or int64*)
//   buffer(1): params                 (uint32[6])
//   buffer(2): seq_id_out             (int32[batch * t_pad])
//   buffer(3): chunk_has_boundary_out (uint8[batch * num_chunks])
//
// Launch geometry:
//   - threadgroup_size = (64, 1, 1)
//   - threadgroups     = (num_chunks, batch, 1)
//   - total threads    = (num_chunks * 64, batch, 1)
// =============================================================================

template <typename CuPtr>
inline long _ma_read_cu_offset(CuPtr cu_ptr, uint mode, uint idx) {
    if (mode == 1u) {
        return ma_const_ptr<long>(cu_ptr)[idx];
    }
    return long(ma_const_ptr<int>(cu_ptr)[idx]);
}

template <typename CuPtr>
inline int _ma_lookup_cu_seq_id(
    CuPtr cu_ptr,
    uint mode,
    uint num_seqs,
    uint total_tokens,
    uint t)
{
    if (num_seqs == 0u || t >= total_tokens) {
        return -1;
    }
    const long end_all = _ma_read_cu_offset(cu_ptr, mode, num_seqs);
    if (long(t) >= end_all) {
        return -1;
    }

    uint lo = 0u;
    uint hi = num_seqs;
    while (lo < hi) {
        const uint mid = lo + ((hi - lo) >> 1u);
        const long c_end = _ma_read_cu_offset(cu_ptr, mode, mid + 1u);
        if (c_end <= long(t)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo >= num_seqs) {
        return -1;
    }
    const long s_start = _ma_read_cu_offset(cu_ptr, mode, lo);
    const long s_end = _ma_read_cu_offset(cu_ptr, mode, lo + 1u);
    return (long(t) >= s_start && long(t) < s_end) ? int(lo) : -1;
}

template <typename CuPtr, typename ParamsPtr>
inline void build_varlen_tile_map_impl(
    CuPtr cu_or_seq,
    ParamsPtr params,
    device int* seq_id_out,
    device uchar* chunk_has_boundary_out,
    uint3 tgid,
    uint3 tid,
    threadgroup int* tg_seq_id,
    threadgroup uint* tg_flags)
{
    const uint mode = params[0];
    const uint batch = params[1];
    const uint num_seqs = params[2];
    const uint total_tokens = params[3];
    const uint t_pad = params[4];
    const uint num_chunks = params[5];

    const uint lane = tid.x;
    const uint chunk_idx = tgid.x;
    const uint b = tgid.y;

    if (batch == 0u || num_chunks == 0u || chunk_idx >= num_chunks || b >= batch) {
        return;
    }

    const uint t = chunk_idx * 64u + lane;
    if (lane < 4u) {
        tg_flags[lane] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int my_sid = -1;
    int prev_neighbor_sid = -1;
    int next_neighbor_sid = -1;

    if (mode == 0u || mode == 1u) {
        // Validate entire cu_seqlens[0..num_seqs] cooperatively across the 64 threads
        bool local_bad = false;
        if (num_seqs == 0u) {
            local_bad = true;
        } else {
            if (lane == 0u) {
                const long c0 = _ma_read_cu_offset(cu_or_seq, mode, 0u);
                const long cN = _ma_read_cu_offset(cu_or_seq, mode, num_seqs);
                if (c0 != 0l || cN < 0l || cN > long(total_tokens)) {
                    local_bad = true;
                }
            }
            for (uint s = lane; s < num_seqs; s += 64u) {
                const long cs = _ma_read_cu_offset(cu_or_seq, mode, s);
                const long cs1 = _ma_read_cu_offset(cu_or_seq, mode, s + 1u);
                if (cs < 0l || cs1 < cs || cs1 > long(total_tokens)) {
                    local_bad = true;
                }
            }
        }
        if (local_bad) {
            tg_flags[0] = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool cu_valid = (tg_flags[0] == 0u);
        if (cu_valid && t < t_pad) {
            my_sid = _ma_lookup_cu_seq_id(cu_or_seq, mode, num_seqs, total_tokens, t);
            if (lane == 0u && t > 0u) {
                prev_neighbor_sid =
                    _ma_lookup_cu_seq_id(cu_or_seq, mode, num_seqs, total_tokens, t - 1u);
            }
            if (lane == 63u && (t + 1u) < total_tokens) {
                next_neighbor_sid =
                    _ma_lookup_cu_seq_id(cu_or_seq, mode, num_seqs, total_tokens, t + 1u);
            }
        }
    } else {
        auto seq_idx_ptr = ma_const_ptr<int>(cu_or_seq);
        const ulong row_off = ulong(b) * ulong(total_tokens);
        if (t < total_tokens && t < t_pad) {
            const int raw = seq_idx_ptr[row_off + ulong(t)];
            my_sid = (raw >= 0 && (num_seqs == 0u || uint(raw) < num_seqs)) ? raw : -1;
        }
        if (lane == 0u && t > 0u && (t - 1u) < total_tokens) {
            const int raw_p = seq_idx_ptr[row_off + ulong(t - 1u)];
            prev_neighbor_sid =
                (raw_p >= 0 && (num_seqs == 0u || uint(raw_p) < num_seqs)) ? raw_p : -1;
        }
        if (lane == 63u && (t + 1u) < total_tokens) {
            const int raw_n = seq_idx_ptr[row_off + ulong(t + 1u)];
            next_neighbor_sid =
                (raw_n >= 0 && (num_seqs == 0u || uint(raw_n) < num_seqs)) ? raw_n : -1;
        }
    }

    if (t < t_pad) {
        seq_id_out[ulong(b) * ulong(t_pad) + ulong(t)] = my_sid;
    }
    tg_seq_id[lane] = my_sid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Mark chunk_has_boundary = 1 if:
    //  - any token has seq_id < 0 (padding / OOB / invalid cu_seqlens),
    //  - any token differs from tg_seq_id[0] (mid-chunk sequence transition),
    //  - chunk start is a sequence start (chunk_idx == 0 or prev_neighbor_sid != tg_seq_id[0]),
    //  - chunk end is a sequence end ((chunk_idx*64 + 64) >= total_tokens or next_neighbor_sid != tg_seq_id[63]).
    const int sid0 = tg_seq_id[0];
    bool has_bndry = (my_sid < 0) || (my_sid != sid0);
    if (lane == 0u && (chunk_idx == 0u || prev_neighbor_sid != sid0)) {
        has_bndry = true;
    }
    if (lane == 63u && ((t + 1u >= total_tokens) || (next_neighbor_sid != tg_seq_id[63]))) {
        has_bndry = true;
    }
    if (has_bndry) {
        tg_flags[1] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        chunk_has_boundary_out[ulong(b) * ulong(num_chunks) + ulong(chunk_idx)] =
            uchar(tg_flags[1] != 0u ? 1u : 0u);
    }
}

#define METAL_SSM_MLX_BUILD_VARLEN_TILE_MAP_CALL(cu_or_seq, params, seq_id_out, chunk_has_boundary_out) \
    threadgroup int _ma_tg_seq_id[64]; \
    threadgroup uint _ma_tg_flags[4]; \
    build_varlen_tile_map_impl( \
        MA_CONST_PTR(void, cu_or_seq), \
        MA_CONST_PTR(uint, params), \
        (device int*)(seq_id_out), \
        (device uchar*)(chunk_has_boundary_out), \
        threadgroup_position_in_grid, \
        thread_position_in_threadgroup, \
        _ma_tg_seq_id, \
        _ma_tg_flags)

#if METAL_SSM_TORCH_KERNEL

kernel void build_varlen_tile_map(
    const device int* cu_or_seq [[buffer(0)]],
    const device uint* params [[buffer(1)]],
    device int* seq_id_out [[buffer(2)]],
    device uchar* chunk_has_boundary_out [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup int tg_seq_id[64];
    threadgroup uint tg_flags[4];
    build_varlen_tile_map_impl(
        reinterpret_cast<const device void*>(cu_or_seq),
        params,
        seq_id_out,
        chunk_has_boundary_out,
        tgid,
        tid,
        tg_seq_id,
        tg_flags);
}

#endif  // METAL_SSM_TORCH_KERNEL
