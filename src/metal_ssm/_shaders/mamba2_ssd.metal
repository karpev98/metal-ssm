#include "common/traits.h"
#include "common/state_codec.h"

// =============================================================================
// mamba2_ssd.metal
//   Mamba-2 Chunked Structured State Space Duality (SSD) compute kernels:
//     1) mamba2_inter_chunk_scan_fwd  (<= 12 KB SRAM; hybrid baseline scan)
//     1b) mamba2_chunk_state_scan     (<= 1 KB SRAM for D_STATE <= 256; MLX-only dense
//                                      chunk-parallel path, elementwise state scan)
//     1c) mamba2_chunk_costate_scan   (registers only; MLX-only dense chunk-parallel
//                                      backward, elementwise reverse co-state scan)
//     2) mamba2_fused_chunk_fwd       (<= 24 KB SRAM; simdgroup_matrix fast path)
//     3) mamba2_decode_step           (L = 1 multi-head/group decode update)
//     4) mamba2_recompute_bwd         (<= 24 KB SRAM; reverse-chunk state-recompute bwd)
//     5) mamba2_quant_decode_step     (L = 1 group-64 quantized projection + step)
//     6) mamba2_block_decode_step     (L = 1 conv update + step + SiLU gate in one dispatch)
//
// Parameter buffer `params` (uint32s; [16..18] are read by the backward kernels only):
//   [0]  = batch              (B)
//   [1]  = seq_len            (unpadded L / total_tokens)
//   [2]  = t_pad              (num_chunks * 64; 1 for decode)
//   [3]  = num_chunks         (t_pad / 64)
//   [4]  = nheads             (H)
//   [5]  = heads_per_group    (H / G)
//   [6]  = d_mode             (0 = no D, 1 = D is (H,), 2 = D is (H, HEAD_DIM))
//   [7]  = has_z              (0 or 1)
//   [8]  = has_dt_bias        (0 or 1)
//   [9]  = dt_softplus        (0 or 1)
//   [10] = dt_min_bits        (as_type<float>(params[10]))
//   [11] = dt_max_bits        (as_type<float>(params[11]))
//   [12] = has_init_state     (0 or 1)
//   [13] = return_final_state (0 or 1)
//   [14] = anchor_every       (e.g. 8 for STATE_QUANT_ID == 1)
//   [15] = seed               (Philox stochastic rounding seed; or quant_in_dim in quant_decode)
//   [16] = state_batch        (rows of init / final state)
//   [17] = per_batch_state    (0 or 1)
//   [18] = heads_per_tg       (mamba2_recompute_bwd: heads of a group walked by one
//                              threadgroup; 0 = the whole group)
// =============================================================================

#if B_OUT > 32
#define MAMBA2_FUSED_BOUT 32
#else
#define MAMBA2_FUSED_BOUT B_OUT
#endif

#if D_STATE <= 64
#define MAMBA2_BWD_PTILE 4
#elif D_STATE <= 128
#define MAMBA2_BWD_PTILE 2
#else
#define MAMBA2_BWD_PTILE 1
#endif

#define MAMBA2_BWD_THREADS 128
#define MAMBA2_BWD_WORK_FLOATS 6144
#if D_STATE <= 256
#define MAMBA2_BWD_RED_FLOATS 512
#else
#define MAMBA2_BWD_RED_FLOATS (2 * D_STATE)
#endif

inline float _mamba2_eval_dt(
    float dt_raw,
    float dt_bias_h,
    uint has_dt_bias,
    uint dt_softplus,
    float dt_min,
    float dt_max,
    thread float& out_raw,
    thread float& out_sp)
{
    const float raw = dt_raw + ((has_dt_bias != 0u) ? dt_bias_h : 0.0f);
    const float sp = (dt_softplus != 0u)
        ? ((raw > 20.0f) ? raw : metal::log(1.0f + metal::exp(raw)))
        : raw;
    out_raw = raw;
    out_sp = sp;
    return metal::clamp(sp, dt_min, dt_max);
}

template <typename DPtr>
inline float _mamba2_read_d(DPtr D_ptr, uint d_mode, uint h, uint p) {
    if (d_mode == 1u) {
        return D_ptr[h];
    }
    if (d_mode == 2u) {
        return D_ptr[ulong(h) * ulong(HEAD_DIM) + ulong(p)];
    }
    return 0.0f;
}

inline void _mamba2_save_ckpt_tile(
    threadgroup float* s_state,
    uint p_tile_len,
    uint b,
    uint c,
    uint num_chunks,
    uint h,
    uint nheads,
    uint p_base,
    uint anchor_every,
    uint seed,
    uint linear_tid,
    uint tg_threads,
    device void* ckpt_state_raw,
    device half* ckpt_scales,
    device float* ckpt_anchors,
    bool writeback = true,
    uint c_tag_base = 0u)
{
#if STATE_QUANT_ID == 1
    const uint safe_anchor = (anchor_every > 0u) ? anchor_every : 8u;
    if ((c % safe_anchor) == 0u) {
        const uint anchor_idx = c / safe_anchor;
        const uint num_anchors = (num_chunks + safe_anchor - 1u) / safe_anchor;
        const ulong a_head_base =
            (((ulong(b) * ulong(num_anchors) + ulong(anchor_idx)) * ulong(nheads) + ulong(h))
             * ulong(HEAD_DIM)) * ulong(D_STATE);
        for (uint idx = linear_tid; idx < p_tile_len * uint(D_STATE); idx += tg_threads) {
            const uint lp = idx / uint(D_STATE);
            const uint n = idx % uint(D_STATE);
            if (p_base + lp < uint(HEAD_DIM)) {
                ckpt_anchors[a_head_base + ulong(p_base + lp) * ulong(D_STATE) + ulong(n)] =
                    s_state[idx];
            }
        }
    } else {
        device char* qdata_ptr = reinterpret_cast<device char*>(ckpt_state_raw);
        const uint groups_per_p = uint(D_STATE) / 64u;
        const ulong q_head_base =
            (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
             * ulong(HEAD_DIM)) * ulong(D_STATE);
        const ulong sc_head_base =
            (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
             * ulong(HEAD_DIM)) * ulong(groups_per_p);
        const uint sg_id = linear_tid >> 5u;
        const uint sg_lane = linear_tid & 31u;
        const uint num_sg = tg_threads >> 5u;
        const uint total_groups = p_tile_len * groups_per_p;
        for (uint g_idx = sg_id; g_idx < total_groups; g_idx += num_sg) {
            const uint lp = g_idx / groups_per_p;
            const uint g_sub = g_idx % groups_per_p;
            if (p_base + lp < uint(HEAD_DIM)) {
                threadgroup float* grp_tg = &s_state[lp * uint(D_STATE) + g_sub * 64u];
                device char* q_dst = &qdata_ptr[
                    q_head_base + ulong(p_base + lp) * ulong(D_STATE) + ulong(g_sub * 64u)];
                device half* sc_dst = &ckpt_scales[
                    sc_head_base + ulong(p_base + lp) * ulong(groups_per_p) + ulong(g_sub)];
                const uint tag_a = (c_tag_base + c) * nheads + h;
                if (writeback) {
                    encode_int8_sym_g64_tg(
                        grp_tg, q_dst, sc_dst, sg_lane, true,
                        seed, tag_a, (p_base + lp) * groups_per_p + g_sub);
                } else {
                    (void)encode_int8_sym_g64(
                        float2(grp_tg[2u * sg_lane], grp_tg[2u * sg_lane + 1u]),
                        q_dst, sc_dst, sg_lane, true,
                        seed, tag_a, (p_base + lp) * groups_per_p + g_sub);
                }
            }
        }
    }
#else
    (void)anchor_every;
    (void)seed;
    (void)ckpt_scales;
    (void)ckpt_anchors;
    device IOStorageT* ckpt_ptr = reinterpret_cast<device IOStorageT*>(ckpt_state_raw);
    const ulong head_base =
        (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
         * ulong(HEAD_DIM)) * ulong(D_STATE);
    for (uint idx = linear_tid; idx < p_tile_len * uint(D_STATE); idx += tg_threads) {
        const uint lp = idx / uint(D_STATE);
        const uint n = idx % uint(D_STATE);
        if (p_base + lp < uint(HEAD_DIM)) {
            ckpt_ptr[head_base + ulong(p_base + lp) * ulong(D_STATE) + ulong(n)] =
                float_to_io(s_state[idx]);
        }
    }
#endif
}

template <typename CkptPtr, typename ScPtr, typename AncPtr>
inline void _mamba2_load_ckpt_tile(
    threadgroup float* dst_state,
    uint p_tile_len,
    uint b,
    uint c,
    uint num_chunks,
    uint h,
    uint nheads,
    uint p_base,
    uint anchor_every,
    uint linear_tid,
    uint tg_threads,
    CkptPtr ckpt_state_raw,
    ScPtr ckpt_scales,
    AncPtr ckpt_anchors)
{
#if STATE_QUANT_ID == 1
    const uint safe_anchor = (anchor_every > 0u) ? anchor_every : 8u;
    if ((c % safe_anchor) == 0u) {
        const uint anchor_idx = c / safe_anchor;
        const uint num_anchors = (num_chunks + safe_anchor - 1u) / safe_anchor;
        const ulong a_head_base =
            (((ulong(b) * ulong(num_anchors) + ulong(anchor_idx)) * ulong(nheads) + ulong(h))
             * ulong(HEAD_DIM)) * ulong(D_STATE);
        for (uint idx = linear_tid; idx < p_tile_len * uint(D_STATE); idx += tg_threads) {
            const uint lp = idx / uint(D_STATE);
            const uint n = idx % uint(D_STATE);
            dst_state[idx] = (p_base + lp < uint(HEAD_DIM))
                ? ckpt_anchors[a_head_base + ulong(p_base + lp) * ulong(D_STATE) + ulong(n)]
                : 0.0f;
        }
    } else {
        auto qdata_ptr = ma_const_ptr<char>(ckpt_state_raw);
        const uint groups_per_p = uint(D_STATE) / 64u;
        const ulong q_head_base =
            (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
             * ulong(HEAD_DIM)) * ulong(D_STATE);
        const ulong sc_head_base =
            (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
             * ulong(HEAD_DIM)) * ulong(groups_per_p);
        for (uint idx = linear_tid; idx < p_tile_len * uint(D_STATE); idx += tg_threads) {
            const uint lp = idx / uint(D_STATE);
            const uint n = idx % uint(D_STATE);
            if (p_base + lp < uint(HEAD_DIM)) {
                const uint g_sub = n / 64u;
                const float sc = float(ckpt_scales[
                    sc_head_base + ulong(p_base + lp) * ulong(groups_per_p) + ulong(g_sub)]);
                const char qv = qdata_ptr[
                    q_head_base + ulong(p_base + lp) * ulong(D_STATE) + ulong(n)];
                dst_state[idx] = float(qv) * sc;
            } else {
                dst_state[idx] = 0.0f;
            }
        }
    }
#else
    (void)anchor_every;
    (void)ckpt_scales;
    (void)ckpt_anchors;
    auto ckpt_ptr = ma_const_ptr<IOStorageT>(ckpt_state_raw);
    const ulong head_base =
        (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
         * ulong(HEAD_DIM)) * ulong(D_STATE);
    for (uint idx = linear_tid; idx < p_tile_len * uint(D_STATE); idx += tg_threads) {
        const uint lp = idx / uint(D_STATE);
        const uint n = idx % uint(D_STATE);
        dst_state[idx] = (p_base + lp < uint(HEAD_DIM))
            ? io_to_float(ckpt_ptr[head_base + ulong(p_base + lp) * ulong(D_STATE) + ulong(n)])
            : 0.0f;
    }
#endif
}

template <typename CkptPtr, typename ScPtr, typename AncPtr>
inline float _mamba2_read_ckpt_elem(
    uint b,
    uint c,
    uint num_chunks,
    uint h,
    uint nheads,
    uint p,
    uint n,
    uint anchor_every,
    CkptPtr ckpt_state_raw,
    ScPtr ckpt_scales,
    AncPtr ckpt_anchors)
{
#if STATE_QUANT_ID == 1
    const uint safe_anchor = (anchor_every > 0u) ? anchor_every : 8u;
    if ((c % safe_anchor) == 0u) {
        const uint anchor_idx = c / safe_anchor;
        const uint num_anchors = (num_chunks + safe_anchor - 1u) / safe_anchor;
        const ulong a_head_base =
            (((ulong(b) * ulong(num_anchors) + ulong(anchor_idx)) * ulong(nheads) + ulong(h))
             * ulong(HEAD_DIM)) * ulong(D_STATE);
        return ckpt_anchors[a_head_base + ulong(p) * ulong(D_STATE) + ulong(n)];
    } else {
        auto qdata_ptr = ma_const_ptr<char>(ckpt_state_raw);
        const uint groups_per_p = uint(D_STATE) / 64u;
        const ulong q_head_base =
            (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
             * ulong(HEAD_DIM)) * ulong(D_STATE);
        const ulong sc_head_base =
            (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
             * ulong(HEAD_DIM)) * ulong(groups_per_p);
        const uint g_sub = n / 64u;
        const float sc = float(
            ckpt_scales[sc_head_base + ulong(p) * ulong(groups_per_p) + ulong(g_sub)]);
        const char qv = qdata_ptr[q_head_base + ulong(p) * ulong(D_STATE) + ulong(n)];
        return float(qv) * sc;
    }
#else
    (void)anchor_every;
    (void)ckpt_scales;
    (void)ckpt_anchors;
    auto ckpt_ptr = ma_const_ptr<IOStorageT>(ckpt_state_raw);
    const ulong head_base =
        (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
         * ulong(HEAD_DIM)) * ulong(D_STATE);
    return io_to_float(ckpt_ptr[head_base + ulong(p) * ulong(D_STATE) + ulong(n)]);
#endif
}

// -----------------------------------------------------------------------------
// 1. Hybrid Inter-Chunk Scan Forward (mamba2_inter_chunk_scan_fwd_impl)
//    Launch: threadgroup_size = (128, 1, 1)
//            threadgroups     = (ceil_div(HEAD_DIM, B_OUT), nheads, batch)
//            total threads    = (ceil_div(HEAD_DIM, B_OUT) * 128, nheads, batch)
// -----------------------------------------------------------------------------

template <
    typename XPtr,
    typename DtPtr,
    typename APtr,
    typename BMatPtr,
    typename CMatPtr,
    typename DPtr,
    typename ZPtr,
    typename DtBiasPtr,
    typename InitPtr,
    typename YDiagPtr,
    typename SeqPtr,
    typename BndryPtr,
    typename ParamsPtr>
inline void mamba2_inter_chunk_scan_fwd_impl(
    XPtr x,
    DtPtr dt_in,
    APtr A,
    BMatPtr B_mat,
    CMatPtr C_mat,
    DPtr D_ptr,
    ZPtr z_in,
    DtBiasPtr dt_bias,
    InitPtr init_state,
    YDiagPtr y_diag,
    SeqPtr seq_id,
    BndryPtr chunk_has_boundary,
    ParamsPtr params,
    device IOStorageT* out,
    device IOStorageT* final_state,
    device void* ckpt_state,
    device half* ckpt_scales,
    device float* ckpt_anchors,
    uint3 tgid,
    uint3 tid,
    threadgroup float* s_state,
    threadgroup float* s_bc,
    threadgroup float* s_dt_gamma)
{
    const uint batch = params[0];
    const uint seq_len = params[1];
    const uint t_pad = params[2];
    const uint num_chunks = params[3];
    const uint nheads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const uint d_mode = params[6];
    const uint has_z = params[7];
    const uint has_dt_bias = params[8];
    const uint dt_softplus = params[9];
    const float dt_min = as_type<float>(params[10]);
    const float dt_max = as_type<float>(params[11]);
    const uint has_init_state = params[12];
    const uint return_final_state = params[13];
    const uint anchor_every = params[14];
    const uint seed = params[15];
    const uint state_batch = params[16];
    const uint per_batch_state = params[17];

    const uint p_tile = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    const uint linear_tid = tid.x;
    const uint tg_threads = 128u;
    const uint p_base = p_tile * uint(B_OUT);

    if (batch == 0u || num_chunks == 0u || h >= nheads || b >= batch || p_base >= uint(HEAD_DIM)) {
        return;
    }

#if !HAS_VARLEN
    (void)seq_id;
    (void)chunk_has_boundary;
    (void)state_batch;
    (void)per_batch_state;
#endif

    const uint ngroups = nheads / heads_per_group;
    const uint g = h / heads_per_group;
    const float A_h = A[h];
    const float dt_bias_h = (has_dt_bias != 0u) ? dt_bias[h] : 0.0f;

    // Initialize recurrent state S[B_OUT, D_STATE] in fp32 SRAM
    for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
        const uint lp = idx / uint(D_STATE);
        const uint n = idx % uint(D_STATE);
        float init_v = 0.0f;
#if !HAS_VARLEN
        if (has_init_state != 0u && (p_base + lp) < uint(HEAD_DIM)) {
            const ulong st_off =
                (((ulong(b) * ulong(nheads) + ulong(h)) * ulong(HEAD_DIM) + ulong(p_base + lp))
                 * ulong(D_STATE)) + ulong(n);
            init_v = io_to_float(init_state[st_off]);
        }
#endif
        s_state[idx] = init_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < num_chunks; ++c) {
        const uint t_chunk = c * 64u;

        // Save chunk-start checkpoint S_{c-1} (and quantize/dequantize in-place if STATE_QUANT_ID==1)
        _mamba2_save_ckpt_tile(
            s_state, uint(B_OUT), b, c, num_chunks, h, nheads, p_base,
            anchor_every, seed, linear_tid, tg_threads,
            ckpt_state, ckpt_scales, ckpt_anchors);
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if HAS_VARLEN
        const bool is_bndry =
            (chunk_has_boundary[ulong(b) * ulong(num_chunks) + ulong(c)] != 0u);
#else
        const bool is_bndry = false;
#endif

        if (!is_bndry) {
            // Compute dt_proc[0..63] and inclusive gamma[0..63] in s_dt_gamma
            if (linear_tid < 64u) {
                const uint t = t_chunk + linear_tid;
                float raw_tmp = 0.0f;
                float sp_tmp = 0.0f;
                const float dt_v = (t < seq_len)
                    ? _mamba2_eval_dt(
                          io_to_float(dt_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)]),
                          dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp)
                    : 0.0f;
                s_dt_gamma[linear_tid] = dt_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (linear_tid == 0u) {
                float run = 0.0f;
                for (uint i = 0u; i < 64u; ++i) {
                    run += s_dt_gamma[i] * A_h;
                    s_dt_gamma[64u + i] = run;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step A: Emit y[i, p] = y_diag[i, p] + exp(gamma[i]) * (S_{c-1} @ C[i]) + D * x[i, p]
            // Cooperative 4-simdgroup SIMD dot products across D_STATE with zero barriers
            const uint sg_id = linear_tid >> 5u;
            const uint sg_lane = linear_tid & 31u;
            for (uint i = 0u; i < 64u; ++i) {
                const uint t = t_chunk + i;
                if (t >= t_pad) {
                    break;
                }
                const ulong c_base =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(ngroups) + ulong(g))
                     * ulong(D_STATE));
                const float exp_gi = safe_exp(s_dt_gamma[64u + i]);
                for (uint lp = sg_id; lp < uint(B_OUT); lp += 4u) {
                    const uint p = p_base + lp;
                    if (p < uint(HEAD_DIM)) {
                        const ulong x_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                             * ulong(HEAD_DIM)) + ulong(p);
                        if (t < seq_len) {
                            float partial_sc = 0.0f;
                            for (uint n = sg_lane; n < uint(D_STATE); n += 32u) {
                                partial_sc = fma(
                                    s_state[lp * uint(D_STATE) + n],
                                    io_to_float(C_mat[c_base + ulong(n)]),
                                    partial_sc);
                            }
                            const float dot_sc = simd_sum(partial_sc);
                            if (sg_lane == 0u) {
                                const float x_v = io_to_float(x[x_off]);
                                const float d_v = _mamba2_read_d(D_ptr, d_mode, h, p);
                                float y_v = y_diag[x_off] + exp_gi * dot_sc + d_v * x_v;
                                if (has_z != 0u) {
                                    y_v *= silu_f32(io_to_float(z_in[x_off]));
                                }
                                out[x_off] = float_to_io(y_v);
                            }
                        } else if (sg_lane == 0u) {
                            out[x_off] = float_to_io(0.0f);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step B: Register-accumulated state update (<= 16 floats/thread, zero inner barriers)
            const float gamma_end = s_dt_gamma[64u + 63u];
            const float chunk_decay = safe_exp(gamma_end);
            constexpr uint ST_ELEMS = uint(B_OUT) * uint(D_STATE);
            constexpr uint REG_PER_THREAD = (ST_ELEMS + 127u) / 128u;
            float st_reg[REG_PER_THREAD];
            for (uint m = 0u; m < REG_PER_THREAD; ++m) {
                const uint idx = linear_tid + m * 128u;
                st_reg[m] = (idx < ST_ELEMS) ? (s_state[idx] * chunk_decay) : 0.0f;
            }
            for (uint j = 0u; j < 64u; ++j) {
                const uint t = t_chunk + j;
                if (t >= seq_len) {
                    break;
                }
                const float scale_j = safe_exp(gamma_end - s_dt_gamma[64u + j]) * s_dt_gamma[j];
                const ulong b_base =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(ngroups) + ulong(g))
                     * ulong(D_STATE));
                const ulong x_head =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                     * ulong(HEAD_DIM));
                for (uint m = 0u; m < REG_PER_THREAD; ++m) {
                    const uint idx = linear_tid + m * 128u;
                    if (idx < ST_ELEMS) {
                        const uint lp = idx / uint(D_STATE);
                        const uint n = idx % uint(D_STATE);
                        const uint p = p_base + lp;
                        const float xv = (p < uint(HEAD_DIM)) ? io_to_float(x[x_head + ulong(p)]) : 0.0f;
                        const float bv = io_to_float(B_mat[b_base + ulong(n)]) * scale_j;
                        st_reg[m] = fma(xv, bv, st_reg[m]);
                    }
                }
            }
            for (uint m = 0u; m < REG_PER_THREAD; ++m) {
                const uint idx = linear_tid + m * 128u;
                if (idx < ST_ELEMS) {
                    s_state[idx] = st_reg[m];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
#if HAS_VARLEN
            // Boundary chunk: exact token-wise stepping in SRAM with sequence resets & final_state scatter
            for (uint i = 0u; i < 64u; ++i) {
                const uint t = t_chunk + i;
                if (t >= t_pad) {
                    break;
                }
                const int sid = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
                const int prev_sid = (t > 0u)
                    ? seq_id[ulong(b) * ulong(t_pad) + ulong(t - 1u)]
                    : -1;
                const int next_sid = ((t + 1u) < seq_len)
                    ? seq_id[ulong(b) * ulong(t_pad) + ulong(t + 1u)]
                    : -1;

                if (sid < 0 || t >= seq_len) {
                    for (uint lp = linear_tid; lp < uint(B_OUT); lp += tg_threads) {
                        const uint p = p_base + lp;
                        if (p < uint(HEAD_DIM)) {
                            const ulong x_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            out[x_off] = float_to_io(0.0f);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    continue;
                }

                // Sequence start reset
                if (sid != prev_sid) {
                    for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
                        const uint lp = idx / uint(D_STATE);
                        const uint n = idx % uint(D_STATE);
                        float init_v = 0.0f;
                        if (has_init_state != 0u && per_batch_state == 0u &&
                            uint(sid) < state_batch && (p_base + lp) < uint(HEAD_DIM)) {
                            const ulong st_off =
                                (((ulong(uint(sid)) * ulong(nheads) + ulong(h))
                                  * ulong(HEAD_DIM) + ulong(p_base + lp))
                                 * ulong(D_STATE)) + ulong(n);
                            init_v = io_to_float(init_state[st_off]);
                        }
                        s_state[idx] = init_v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                float raw_tmp = 0.0f;
                float sp_tmp = 0.0f;
                const float dt_v = _mamba2_eval_dt(
                    io_to_float(dt_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)]),
                    dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp);
                const float decay = safe_exp(dt_v * A_h);

                const ulong bc_off =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(ngroups) + ulong(g))
                     * ulong(D_STATE));
                for (uint n = linear_tid; n < uint(D_STATE); n += tg_threads) {
                    s_bc[n] = io_to_float(B_mat[bc_off + ulong(n)]) * dt_v;
                    s_bc[uint(D_STATE) + n] = io_to_float(C_mat[bc_off + ulong(n)]);
                }
                for (uint lp = linear_tid; lp < uint(B_OUT); lp += tg_threads) {
                    const uint p = p_base + lp;
                    const ulong x_off =
                        (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                         * ulong(HEAD_DIM)) + ulong(p);
                    s_dt_gamma[lp] = (p < uint(HEAD_DIM)) ? io_to_float(x[x_off]) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
                    const uint lp = idx / uint(D_STATE);
                    const uint n = idx % uint(D_STATE);
                    s_state[idx] = fma(s_dt_gamma[lp], s_bc[n], decay * s_state[idx]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint lp = linear_tid; lp < uint(B_OUT); lp += tg_threads) {
                    const uint p = p_base + lp;
                    if (p < uint(HEAD_DIM)) {
                        float y_v = _mamba2_read_d(D_ptr, d_mode, h, p) * s_dt_gamma[lp];
                        for (uint n = 0u; n < uint(D_STATE); ++n) {
                            y_v = fma(s_state[lp * uint(D_STATE) + n], s_bc[uint(D_STATE) + n], y_v);
                        }
                        const ulong x_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                             * ulong(HEAD_DIM)) + ulong(p);
                        if (has_z != 0u) {
                            y_v *= silu_f32(io_to_float(z_in[x_off]));
                        }
                        out[x_off] = float_to_io(y_v);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Scatter per-sequence (or per-batch-row) final_state at sequence end
                if (return_final_state != 0u) {
                    const bool write_b = (per_batch_state != 0u) && ((t + 1u) == seq_len);
                    const bool write_s = (per_batch_state == 0u) &&
                        (next_sid != sid) && (uint(sid) < state_batch);
                    if (write_b || write_s) {
                        const uint dst_slot = write_b ? b : uint(sid);
                        for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
                            const uint lp = idx / uint(D_STATE);
                            const uint n = idx % uint(D_STATE);
                            if ((p_base + lp) < uint(HEAD_DIM)) {
                                const ulong fst_off =
                                    (((ulong(dst_slot) * ulong(nheads) + ulong(h))
                                      * ulong(HEAD_DIM) + ulong(p_base + lp))
                                     * ulong(D_STATE)) + ulong(n);
                                final_state[fst_off] = float_to_io(s_state[idx]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
#endif
        }
    }

#if !HAS_VARLEN
    if (return_final_state != 0u) {
        for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
            const uint lp = idx / uint(D_STATE);
            const uint n = idx % uint(D_STATE);
            if ((p_base + lp) < uint(HEAD_DIM)) {
                const ulong fst_off =
                    (((ulong(b) * ulong(nheads) + ulong(h)) * ulong(HEAD_DIM) + ulong(p_base + lp))
                     * ulong(D_STATE)) + ulong(n);
                final_state[fst_off] = float_to_io(s_state[idx]);
            }
        }
    }
#endif
}

// -----------------------------------------------------------------------------
// 1b. Chunk-Parallel State Scan (mamba2_chunk_state_scan_impl)
//    Only the inter-chunk recurrence S_c = dec_c * S_{c-1} + dS_c runs serially;
//    the intra-chunk outputs, per-chunk state deltas dS_c and cross-chunk outputs
//    C_c @ S_{c-1} are batched native matmuls on the host framework. Each
//    threadgroup owns MAMBA2_SCAN_ROWS rows of HEAD_DIM (<= 128 state elements
//    for D_STATE <= 128), so the launch exposes HEAD_DIM / MAMBA2_SCAN_ROWS
//    threadgroups per (head, batch) instead of HEAD_DIM / B_OUT.
//    Writes the same S_{c-1} checkpoints (lossless or int8_sym_g64 + anchors)
//    as mamba2_inter_chunk_scan_fwd, so the recomputing backward is unchanged.
//    Launch: threadgroup_size = (128, 1, 1)
//            threadgroups     = (ceil_div(HEAD_DIM, MAMBA2_SCAN_ROWS), nheads, batch)
//    Runs on a block of chunks (global offset c_base); the fp32 state after the block
//    goes to carry_out, and later blocks start from carry_in.
//    params: [0] batch [1] num_chunks (block) [2] nheads [3] has_init_state
//            [4] unused [5] anchor_every [6] seed [7] num_seqs (0 = dense) [8] c_base
//    Varlen (num_seqs > 0): batch 1 packed so that sequence s (threadgroup z) owns the
//    global chunks [seq_chunks[s], seq_chunks[s + 1]), padded with neutral (dt = 0)
//    tokens; init / carry states are per sequence, and a sequence starting before this
//    block starts from the carry. int8 checkpoints of a sequence's first chunk and of the
//    spare chunks past seq_chunks[num_seqs + 1] do not feed the rounded state back (the
//    backward reads the exact init state for first chunks).
// -----------------------------------------------------------------------------

#if D_STATE >= 128
#define MAMBA2_SCAN_ROWS 1
#else
#define MAMBA2_SCAN_ROWS (128 / D_STATE)
#endif

template <typename DhPtr, typename DecPtr, typename InitPtr, typename CarryPtr, typename SeqPtr,
          typename ParamsPtr>
inline void mamba2_chunk_state_scan_impl(
    DhPtr dh,
    DecPtr dec,
    InitPtr init_state,
    CarryPtr carry_in,
    SeqPtr seq_chunks,
    ParamsPtr params,
    device float* s_prev,
    device float* carry_out,
    device void* ckpt_state,
    device half* ckpt_scales,
    device float* ckpt_anchors,
    uint3 tgid,
    uint3 tid,
    threadgroup float* s_state)
{
    const uint batch = params[0];
    const uint num_chunks = params[1];
    const uint nheads = params[2];
    const uint has_init_state = params[3];
    const uint anchor_every = params[5];
    const uint seed = params[6];
    const uint nseq = params[7];
    const uint c_base = params[8];

    const uint rows = uint(MAMBA2_SCAN_ROWS);
    const uint p_base = tgid.x * rows;
    const uint h = tgid.y;
    const uint s = tgid.z;
    const uint linear_tid = tid.x;
    const uint tg_threads = 128u;
    const uint tile = rows * uint(D_STATE);

    if (batch == 0u || h >= nheads || s >= (nseq > 0u ? nseq : batch)
        || p_base >= uint(HEAD_DIM)) {
        return;
    }
    const uint b = nseq > 0u ? 0u : s;
    uint c_lo = 0u;
    uint c_hi = num_chunks;
    uint first = 0xFFFFFFFFu;  // global first chunk of the sequence (varlen)
    uint real_end = 0xFFFFFFFFu;
    bool from_init = c_base == 0u;
    if (nseq > 0u) {
        const int gs = int(seq_chunks[s]);
        const int ge = int(seq_chunks[s + 1u]);
        c_lo = uint(clamp(gs - int(c_base), 0, int(num_chunks)));
        c_hi = uint(clamp(ge - int(c_base), 0, int(num_chunks)));
        first = uint(gs);
        real_end = uint(seq_chunks[nseq + 1u]);
        from_init = gs >= int(c_base);
    }
    const ulong st_base = (ulong(s) * ulong(nheads) + ulong(h)) * ulong(HEAD_DIM);

    for (uint idx = linear_tid; idx < tile; idx += tg_threads) {
        const uint p = p_base + idx / uint(D_STATE);
        const uint n = idx % uint(D_STATE);
        float v = 0.0f;
        if (p < uint(HEAD_DIM)) {
            const ulong off = (st_base + ulong(p)) * ulong(D_STATE) + ulong(n);
            if (!from_init) {
                v = carry_in[off];
            } else if (has_init_state != 0u) {
                v = io_to_float(init_state[off]);
            }
        }
        s_state[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = c_lo; c < c_hi; ++c) {
        // Checkpoint S_{c-1}; int8 mode round-trips s_state in place so the
        // forward continues from exactly the state the backward will reload.
        _mamba2_save_ckpt_tile(
            s_state, rows, b, c, num_chunks, h, nheads, p_base,
            anchor_every, seed, linear_tid, tg_threads,
            ckpt_state, ckpt_scales, ckpt_anchors,
            c_base + c != first && c_base + c < real_end, c_base);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float d = dec[(ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h)];
        const ulong head_base =
            ((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
            * ulong(HEAD_DIM);
        for (uint idx = linear_tid; idx < tile; idx += tg_threads) {
            const uint p = p_base + idx / uint(D_STATE);
            if (p < uint(HEAD_DIM)) {
                const ulong off = (head_base + ulong(p)) * ulong(D_STATE)
                    + ulong(idx % uint(D_STATE));
                const float s = s_state[idx];
                s_prev[off] = s;
                s_state[idx] = fma(d, s, dh[off]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = linear_tid; idx < tile; idx += tg_threads) {
        const uint p = p_base + idx / uint(D_STATE);
        if (p < uint(HEAD_DIM)) {
            carry_out[(st_base + ulong(p)) * ulong(D_STATE) + ulong(idx % uint(D_STATE))] =
                s_state[idx];
        }
    }
}

// -----------------------------------------------------------------------------
// 1c. Chunk-Parallel Reverse Co-State Scan (mamba2_chunk_costate_scan_impl)
//    Backward counterpart of 1b. Within a chunk the co-state obeys
//        dh_before_c = dec_c * dh_end_c + dS_c,
//        dS_c[p, n]  = sum_t exp(gamma_t) * dy_t[p] * C_t[n],
//    so dS_c is a batched native matmul on the host framework (TF32 matrix
//    hardware on M5) and only this elementwise reverse recurrence is serial.
//    Each thread owns one (p, n) element; there is no cross-thread traffic.
//    Writes dh_chunk_end[b, c, h, p, n] (the co-state at the end of chunk c),
//    exactly what mamba2_bwd_dh_scan writes, plus dinit_state_f32.
//    Launch: threadgroup_size = (256, 1, 1)
//            grid threads     = (ceil_div(HEAD_DIM * D_STATE, 256) * 256, nheads, batch)
//    Runs on a block of chunks (reverse block order); the co-state before the block goes
//    to carry_out (fp32, the dinit after the first block), and earlier blocks start from
//    carry_in.
//    params: [0] batch [1] num_chunks (block) [2] nheads [3] unused
//            [4] has_dfinal [5] num_seqs (0 = dense; varlen as in 1b, with per-sequence
//            dfinal / carry) [6] c_base [7] total chunks
// -----------------------------------------------------------------------------

template <typename DsPtr, typename DecPtr, typename DfinPtr, typename CarryPtr, typename SeqPtr,
          typename ParamsPtr>
inline void mamba2_chunk_costate_scan_impl(
    DsPtr ds,
    DecPtr dec,
    DfinPtr dfinal_state,
    CarryPtr carry_in,
    SeqPtr seq_chunks,
    ParamsPtr params,
    device float* dh_chunk_end,
    device float* carry_out,
    uint3 gid)
{
    const uint batch = params[0];
    const uint num_chunks = params[1];
    const uint nheads = params[2];
    const uint return_final_state = params[4];
    const uint nseq = params[5];
    const int c_base = int(params[6]);
    const int nc_total = int(params[7]);

    constexpr uint PN = uint(HEAD_DIM) * uint(D_STATE);
    const uint idx = gid.x;
    const uint h = gid.y;
    const uint s = gid.z;
    if (idx >= PN || h >= nheads || s >= (nseq > 0u ? nseq : batch)) {
        return;
    }
    const uint b = nseq > 0u ? 0u : s;
    int c_lo = 0;
    int c_hi = int(num_chunks);
    bool from_final = c_base + int(num_chunks) >= nc_total;
    if (nseq > 0u) {
        const int gs = int(seq_chunks[s]);
        const int ge = int(seq_chunks[s + 1u]);
        c_lo = clamp(gs - c_base, 0, int(num_chunks));
        c_hi = clamp(ge - c_base, 0, int(num_chunks));
        from_final = ge <= c_base + int(num_chunks);
    }

    const ulong state_off = (ulong(s) * ulong(nheads) + ulong(h)) * ulong(PN) + ulong(idx);
    float acc = !from_final ? carry_in[state_off]
        : ((return_final_state != 0u) ? io_to_float(dfinal_state[state_off]) : 0.0f);

    for (int c_s = c_hi - 1; c_s >= c_lo; --c_s) {
        const ulong ch = (ulong(b) * ulong(num_chunks) + ulong(uint(c_s))) * ulong(nheads)
            + ulong(h);
        const ulong off = ch * ulong(PN) + ulong(idx);
        dh_chunk_end[off] = acc;
        acc = fma(dec[ch], acc, ds[off]);
    }

    carry_out[state_off] = acc;
}

// -----------------------------------------------------------------------------
// 2. Shape-Gated Fused Intra-Chunk + Scan Forward (mamba2_fused_chunk_fwd_impl)
//    Uses simdgroup_matrix 8x8 MMA tiles within <= 24 KB threadgroup SRAM.
//    Launch: threadgroup_size = (128, 1, 1)  [4 simdgroups]
//            threadgroups     = (ceil_div(HEAD_DIM, MAMBA2_FUSED_BOUT), nheads, batch)
//            total threads    = (ceil_div(HEAD_DIM, MAMBA2_FUSED_BOUT) * 128, nheads, batch)
// -----------------------------------------------------------------------------

template <
    typename XPtr,
    typename DtPtr,
    typename APtr,
    typename BMatPtr,
    typename CMatPtr,
    typename DPtr,
    typename ZPtr,
    typename DtBiasPtr,
    typename InitPtr,
    typename SeqPtr,
    typename BndryPtr,
    typename ParamsPtr>
inline void mamba2_fused_chunk_fwd_impl(
    XPtr x,
    DtPtr dt_in,
    APtr A,
    BMatPtr B_mat,
    CMatPtr C_mat,
    DPtr D_ptr,
    ZPtr z_in,
    DtBiasPtr dt_bias,
    InitPtr init_state,
    SeqPtr seq_id,
    BndryPtr chunk_has_boundary,
    ParamsPtr params,
    device IOStorageT* out,
    device IOStorageT* final_state,
    device void* ckpt_state,
    device half* ckpt_scales,
    device float* ckpt_anchors,
    uint3 tgid,
    uint3 tid,
    uint simd_lane,
    uint simd_id,
    threadgroup float* s_state,
    threadgroup float* s_cb_scores,
    threadgroup float* s_x_sub,
    threadgroup float* s_bc,
    threadgroup float* s_dt_gamma,
    threadgroup float* s_bounce)
{
    const uint batch = params[0];
    const uint seq_len = params[1];
    const uint t_pad = params[2];
    const uint num_chunks = params[3];
    const uint nheads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const uint d_mode = params[6];
    const uint has_z = params[7];
    const uint has_dt_bias = params[8];
    const uint dt_softplus = params[9];
    const float dt_min = as_type<float>(params[10]);
    const float dt_max = as_type<float>(params[11]);
    const uint has_init_state = params[12];
    const uint return_final_state = params[13];
    const uint anchor_every = params[14];
    const uint seed = params[15];
    const uint state_batch = params[16];
    const uint per_batch_state = params[17];

    const uint p_tile = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    const uint linear_tid = tid.x;
    const uint tg_threads = 128u;
    const uint p_base = p_tile * uint(MAMBA2_FUSED_BOUT);

    if (batch == 0u || num_chunks == 0u || h >= nheads || b >= batch || p_base >= uint(HEAD_DIM)) {
        return;
    }

#if !HAS_VARLEN
    (void)seq_id;
    (void)chunk_has_boundary;
    (void)state_batch;
    (void)per_batch_state;
#endif

    const uint ngroups = nheads / heads_per_group;
    const uint g = h / heads_per_group;
    const float A_h = A[h];
    const float dt_bias_h = (has_dt_bias != 0u) ? dt_bias[h] : 0.0f;

    for (uint idx = linear_tid; idx < uint(MAMBA2_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
        const uint lp = idx / uint(D_STATE);
        const uint n = idx % uint(D_STATE);
        float init_v = 0.0f;
#if !HAS_VARLEN
        if (has_init_state != 0u && (p_base + lp) < uint(HEAD_DIM)) {
            const ulong st_off =
                (((ulong(b) * ulong(nheads) + ulong(h)) * ulong(HEAD_DIM) + ulong(p_base + lp))
                 * ulong(D_STATE)) + ulong(n);
            init_v = io_to_float(init_state[st_off]);
        }
#endif
        s_state[idx] = init_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < num_chunks; ++c) {
        const uint t_chunk = c * 64u;

        _mamba2_save_ckpt_tile(
            s_state, uint(MAMBA2_FUSED_BOUT), b, c, num_chunks, h, nheads, p_base,
            anchor_every, seed, linear_tid, tg_threads,
            ckpt_state, ckpt_scales, ckpt_anchors);
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if HAS_VARLEN
        const bool is_bndry =
            (chunk_has_boundary[ulong(b) * ulong(num_chunks) + ulong(c)] != 0u);
#else
        const bool is_bndry = false;
#endif

        if (!is_bndry) {
            if (linear_tid < 64u) {
                const uint t = t_chunk + linear_tid;
                float raw_tmp = 0.0f;
                float sp_tmp = 0.0f;
                const float dt_v = (t < seq_len)
                    ? _mamba2_eval_dt(
                          io_to_float(dt_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)]),
                          dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp)
                    : 0.0f;
                s_dt_gamma[linear_tid] = dt_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (linear_tid == 0u) {
                float run = 0.0f;
                for (uint i = 0u; i < 64u; ++i) {
                    run += s_dt_gamma[i] * A_h;
                    s_dt_gamma[64u + i] = run;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Process 16 query rows at a time using cooperative SRAM staging + simdgroup_matrix
            for (uint i_sub = 0u; i_sub < 64u; i_sub += 16u) {
                const uint sg_row = (simd_id >> 1u) * 8u;
                const uint sg_col_base = (simd_id & 1u) * 32u;
                threadgroup float* sg_bnc = &s_bounce[simd_id * 64u];

                simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint k_blk = 0u; k_blk < uint(D_STATE); k_blk += 16u) {
                    // Cooperatively stage C_sub[16, 16] into s_bounce[256]
                    for (uint idx = linear_tid; idx < 256u; idx += tg_threads) {
                        const uint r = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint t_i = t_chunk + i_sub + r;
                        float cv = 0.0f;
                        if (t_i < seq_len && (k_blk + col) < uint(D_STATE)) {
                            const ulong c_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(ngroups) + ulong(g))
                                 * ulong(D_STATE)) + ulong(k_blk + col);
                            cv = io_to_float(C_mat[c_off]);
                        }
                        s_bounce[idx] = cv;
                    }
                    // Cooperatively stage B^T[16, 64] into s_x_sub[1024]
                    for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                        const uint r = idx >> 6u;
                        const uint j = idx & 63u;
                        const uint t_j = t_chunk + j;
                        float bv = 0.0f;
                        if (t_j < seq_len && (k_blk + r) < uint(D_STATE)) {
                            const ulong b_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_j)) * ulong(ngroups) + ulong(g))
                                 * ulong(D_STATE)) + ulong(k_blk + r);
                            bv = io_to_float(B_mat[b_off]);
                        }
                        s_x_sub[idx] = bv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint k_sub = 0u; k_sub < 16u; k_sub += 8u) {
                        simdgroup_matrix<float, 8, 8> matC;
                        simdgroup_load(matC, &s_bounce[sg_row * 16u + k_sub], 16ul);

                        simdgroup_matrix<float, 8, 8> matBT0;
                        simdgroup_matrix<float, 8, 8> matBT1;
                        simdgroup_matrix<float, 8, 8> matBT2;
                        simdgroup_matrix<float, 8, 8> matBT3;
                        simdgroup_load(matBT0, &s_x_sub[k_sub * 64u + sg_col_base + 0u], 64ul);
                        simdgroup_load(matBT1, &s_x_sub[k_sub * 64u + sg_col_base + 8u], 64ul);
                        simdgroup_load(matBT2, &s_x_sub[k_sub * 64u + sg_col_base + 16u], 64ul);
                        simdgroup_load(matBT3, &s_x_sub[k_sub * 64u + sg_col_base + 24u], 64ul);

                        simdgroup_multiply_accumulate(acc0, matC, matBT0, acc0);
                        simdgroup_multiply_accumulate(acc1, matC, matBT1, acc1);
                        simdgroup_multiply_accumulate(acc2, matC, matBT2, acc2);
                        simdgroup_multiply_accumulate(acc3, matC, matBT3, acc3);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                simdgroup_store(acc0, &s_cb_scores[sg_row * 64u + sg_col_base + 0u], 64ul);
                simdgroup_store(acc1, &s_cb_scores[sg_row * 64u + sg_col_base + 8u], 64ul);
                simdgroup_store(acc2, &s_cb_scores[sg_row * 64u + sg_col_base + 16u], 64ul);
                simdgroup_store(acc3, &s_cb_scores[sg_row * 64u + sg_col_base + 24u], 64ul);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Apply causal mask + exp(gamma_i - gamma_j) * dt_j
                for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                    const uint r = idx >> 6u;
                    const uint j = idx & 63u;
                    const uint i = i_sub + r;
                    if (j <= i && (t_chunk + i) < seq_len && (t_chunk + j) < seq_len) {
                        const float w =
                            safe_exp(s_dt_gamma[64u + i] - s_dt_gamma[64u + j]) * s_dt_gamma[j];
                        s_cb_scores[idx] *= w;
                    } else {
                        s_cb_scores[idx] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Multiply (exp(gamma) * C_sub) @ S_{c-1}^T + s_cb_scores[16, 64] @ X_c[64, 16]
                const uint out_r0 = (simd_id >> 1u) * 8u;
                const uint out_c0 = (simd_id & 1u) * 8u;
                for (uint p_sub = 0u; p_sub < uint(MAMBA2_FUSED_BOUT); p_sub += 16u) {
                    const uint sub_cols = metal::min(16u, uint(MAMBA2_FUSED_BOUT) - p_sub);
                    simdgroup_matrix<float, 8, 8> y_acc =
                        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                    for (uint k_blk = 0u; k_blk < uint(D_STATE); k_blk += 16u) {
                        for (uint idx = linear_tid; idx < 256u; idx += tg_threads) {
                            const uint r = idx >> 4u;
                            const uint col = idx & 15u;
                            const uint t_i = t_chunk + i_sub + r;
                            float ce = 0.0f;
                            if (t_i < seq_len && (k_blk + col) < uint(D_STATE)) {
                                const ulong c_off =
                                    (((ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(ngroups) + ulong(g))
                                     * ulong(D_STATE)) + ulong(k_blk + col);
                                ce = safe_exp(s_dt_gamma[64u + i_sub + r]) * io_to_float(C_mat[c_off]);
                            }
                            s_x_sub[idx] = ce;

                            const uint lp_c = p_sub + col;
                            float st_v = 0.0f;
                            if (col < sub_cols && lp_c < uint(MAMBA2_FUSED_BOUT) &&
                                (k_blk + r) < uint(D_STATE)) {
                                st_v = s_state[lp_c * uint(D_STATE) + (k_blk + r)];
                            }
                            s_bounce[idx] = st_v;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint k_sub = 0u; k_sub < 16u; k_sub += 8u) {
                            simdgroup_matrix<float, 8, 8> mCe;
                            simdgroup_matrix<float, 8, 8> mSt;
                            simdgroup_load(mCe, &s_x_sub[out_r0 * 16u + k_sub], 16ul);
                            simdgroup_load(mSt, &s_bounce[k_sub * 16u + out_c0], 16ul);
                            simdgroup_multiply_accumulate(y_acc, mCe, mSt, y_acc);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                        const uint j = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint t_j = t_chunk + j;
                        const uint p = p_base + p_sub + col;
                        float xv = 0.0f;
                        if (col < sub_cols && p < uint(HEAD_DIM) && t_j < seq_len) {
                            const ulong x_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_j)) * ulong(nheads) + ulong(h))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            xv = io_to_float(x[x_off]);
                        }
                        s_x_sub[idx] = xv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint j0 = 0u; j0 < 64u; j0 += 8u) {
                        simdgroup_matrix<float, 8, 8> mS;
                        simdgroup_matrix<float, 8, 8> mX;
                        simdgroup_load(mS, &s_cb_scores[out_r0 * 64u + j0], 64ul);
                        simdgroup_load(mX, &s_x_sub[j0 * 16u + out_c0], 16ul);
                        simdgroup_multiply_accumulate(y_acc, mS, mX, y_acc);
                    }
                    simdgroup_store(y_acc, sg_bnc, 8ul);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    // Add D*x + optional silu(z) and write output
                    for (uint e = simd_lane; e < 64u; e += 32u) {
                        const uint r = e >> 3u;
                        const uint col = e & 7u;
                        const uint i = i_sub + out_r0 + r;
                        const uint lp = p_sub + out_c0 + col;
                        const uint p = p_base + lp;
                        const uint t_i = t_chunk + i;
                        if (lp < uint(MAMBA2_FUSED_BOUT) && p < uint(HEAD_DIM) && t_i < t_pad) {
                            const ulong x_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(nheads) + ulong(h))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            if (t_i < seq_len) {
                                const float x_v = s_x_sub[i * 16u + (out_c0 + col)];
                                float y_v = sg_bnc[e] + _mamba2_read_d(D_ptr, d_mode, h, p) * x_v;
                                if (has_z != 0u) {
                                    y_v *= silu_f32(io_to_float(z_in[x_off]));
                                }
                                out[x_off] = float_to_io(y_v);
                            } else {
                                out[x_off] = float_to_io(0.0f);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            // Advance chunk state S_c via simdgroup_matrix MMA: S_c = chunk_decay * S_{c-1} + X_scaled^T @ B_c
            const float gamma_end = s_dt_gamma[64u + 63u];
            const float chunk_decay = safe_exp(gamma_end);
            for (uint idx = linear_tid; idx < uint(MAMBA2_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
                s_state[idx] *= chunk_decay;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint st_r0 = (simd_id >> 1u) * 8u;
            const uint st_c0 = (simd_id & 1u) * 8u;
            threadgroup float* sg_st_bnc = &s_bounce[simd_id * 64u];
            for (uint p_sub = 0u; p_sub < uint(MAMBA2_FUSED_BOUT); p_sub += 16u) {
                const uint sub_rows = metal::min(16u, uint(MAMBA2_FUSED_BOUT) - p_sub);
                for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                    const uint r = idx >> 6u;
                    const uint j = idx & 63u;
                    const uint t_j = t_chunk + j;
                    const uint p = p_base + p_sub + r;
                    float x_sc = 0.0f;
                    if (r < sub_rows && p < uint(HEAD_DIM) && t_j < seq_len) {
                        const float scale_j =
                            safe_exp(gamma_end - s_dt_gamma[64u + j]) * s_dt_gamma[j];
                        const ulong x_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t_j)) * ulong(nheads) + ulong(h))
                             * ulong(HEAD_DIM)) + ulong(p);
                        x_sc = io_to_float(x[x_off]) * scale_j;
                    }
                    s_cb_scores[idx] = x_sc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint n_sub = 0u; n_sub < uint(D_STATE); n_sub += 16u) {
                    for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                        const uint j = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint t_j = t_chunk + j;
                        float bv = 0.0f;
                        if (t_j < seq_len && (n_sub + col) < uint(D_STATE)) {
                            const ulong b_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_j)) * ulong(ngroups) + ulong(g))
                                 * ulong(D_STATE)) + ulong(n_sub + col);
                            bv = io_to_float(B_mat[b_off]);
                        }
                        s_x_sub[idx] = bv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    simdgroup_matrix<float, 8, 8> ds_acc =
                        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint j0 = 0u; j0 < 64u; j0 += 8u) {
                        simdgroup_matrix<float, 8, 8> mXt;
                        simdgroup_matrix<float, 8, 8> mBc;
                        simdgroup_load(mXt, &s_cb_scores[st_r0 * 64u + j0], 64ul);
                        simdgroup_load(mBc, &s_x_sub[j0 * 16u + st_c0], 16ul);
                        simdgroup_multiply_accumulate(ds_acc, mXt, mBc, ds_acc);
                    }
                    simdgroup_store(ds_acc, sg_st_bnc, 8ul);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint e = simd_lane; e < 64u; e += 32u) {
                        const uint r = e >> 3u;
                        const uint col = e & 7u;
                        const uint lp = p_sub + st_r0 + r;
                        const uint n = n_sub + st_c0 + col;
                        if (lp < uint(MAMBA2_FUSED_BOUT) && n < uint(D_STATE)) {
                            s_state[lp * uint(D_STATE) + n] += sg_st_bnc[e];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else {
#if HAS_VARLEN
            // Boundary chunk token-wise step in SRAM
            for (uint i = 0u; i < 64u; ++i) {
                const uint t = t_chunk + i;
                if (t >= t_pad) {
                    break;
                }
                const int sid = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
                const int prev_sid = (t > 0u)
                    ? seq_id[ulong(b) * ulong(t_pad) + ulong(t - 1u)]
                    : -1;
                const int next_sid = ((t + 1u) < seq_len)
                    ? seq_id[ulong(b) * ulong(t_pad) + ulong(t + 1u)]
                    : -1;

                if (sid < 0 || t >= seq_len) {
                    for (uint lp = linear_tid; lp < uint(MAMBA2_FUSED_BOUT); lp += tg_threads) {
                        const uint p = p_base + lp;
                        if (p < uint(HEAD_DIM)) {
                            const ulong x_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            out[x_off] = float_to_io(0.0f);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    continue;
                }

                if (sid != prev_sid) {
                    for (uint idx = linear_tid; idx < uint(MAMBA2_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
                        const uint lp = idx / uint(D_STATE);
                        const uint n = idx % uint(D_STATE);
                        float init_v = 0.0f;
                        if (has_init_state != 0u && per_batch_state == 0u &&
                            uint(sid) < state_batch && (p_base + lp) < uint(HEAD_DIM)) {
                            const ulong st_off =
                                (((ulong(uint(sid)) * ulong(nheads) + ulong(h))
                                  * ulong(HEAD_DIM) + ulong(p_base + lp))
                                 * ulong(D_STATE)) + ulong(n);
                            init_v = io_to_float(init_state[st_off]);
                        }
                        s_state[idx] = init_v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                float raw_tmp = 0.0f;
                float sp_tmp = 0.0f;
                const float dt_v = _mamba2_eval_dt(
                    io_to_float(dt_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)]),
                    dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp);
                const float decay = safe_exp(dt_v * A_h);

                const ulong bc_off =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(ngroups) + ulong(g))
                     * ulong(D_STATE));
                for (uint n = linear_tid; n < uint(D_STATE); n += tg_threads) {
                    s_bc[n] = io_to_float(B_mat[bc_off + ulong(n)]) * dt_v;
                    s_bc[uint(D_STATE) + n] = io_to_float(C_mat[bc_off + ulong(n)]);
                }
                for (uint lp = linear_tid; lp < uint(MAMBA2_FUSED_BOUT); lp += tg_threads) {
                    const uint p = p_base + lp;
                    const ulong x_off =
                        (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                         * ulong(HEAD_DIM)) + ulong(p);
                    s_dt_gamma[lp] = (p < uint(HEAD_DIM)) ? io_to_float(x[x_off]) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = linear_tid; idx < uint(MAMBA2_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
                    const uint lp = idx / uint(D_STATE);
                    const uint n = idx % uint(D_STATE);
                    s_state[idx] = fma(s_dt_gamma[lp], s_bc[n], decay * s_state[idx]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint lp = linear_tid; lp < uint(MAMBA2_FUSED_BOUT); lp += tg_threads) {
                    const uint p = p_base + lp;
                    if (p < uint(HEAD_DIM)) {
                        float y_v = _mamba2_read_d(D_ptr, d_mode, h, p) * s_dt_gamma[lp];
                        for (uint n = 0u; n < uint(D_STATE); ++n) {
                            y_v = fma(s_state[lp * uint(D_STATE) + n], s_bc[uint(D_STATE) + n], y_v);
                        }
                        const ulong x_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                             * ulong(HEAD_DIM)) + ulong(p);
                        if (has_z != 0u) {
                            y_v *= silu_f32(io_to_float(z_in[x_off]));
                        }
                        out[x_off] = float_to_io(y_v);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (return_final_state != 0u) {
                    const bool write_b = (per_batch_state != 0u) && ((t + 1u) == seq_len);
                    const bool write_s = (per_batch_state == 0u) &&
                        (next_sid != sid) && (uint(sid) < state_batch);
                    if (write_b || write_s) {
                        const uint dst_slot = write_b ? b : uint(sid);
                        for (uint idx = linear_tid; idx < uint(MAMBA2_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
                            const uint lp = idx / uint(D_STATE);
                            const uint n = idx % uint(D_STATE);
                            if ((p_base + lp) < uint(HEAD_DIM)) {
                                const ulong fst_off =
                                    (((ulong(dst_slot) * ulong(nheads) + ulong(h))
                                      * ulong(HEAD_DIM) + ulong(p_base + lp))
                                     * ulong(D_STATE)) + ulong(n);
                                final_state[fst_off] = float_to_io(s_state[idx]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
#endif
        }
    }

#if !HAS_VARLEN
    if (return_final_state != 0u) {
        for (uint idx = linear_tid; idx < uint(MAMBA2_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
            const uint lp = idx / uint(D_STATE);
            const uint n = idx % uint(D_STATE);
            if ((p_base + lp) < uint(HEAD_DIM)) {
                const ulong fst_off =
                    (((ulong(b) * ulong(nheads) + ulong(h)) * ulong(HEAD_DIM) + ulong(p_base + lp))
                     * ulong(D_STATE)) + ulong(n);
                final_state[fst_off] = float_to_io(s_state[idx]);
            }
        }
    }
#endif
}

// -----------------------------------------------------------------------------
// 3. Single-Token Decode Step (mamba2_decode_step_impl, L = 1)
//    x: (B, H, P), dt: (B, H), A: (H,), B_mat: (B, G, N), C_mat: (B, G, N),
//    state: (B, H, P, N) -> out: (B, H, P), next_state: (B, H, P, N)
//    Launch: threadgroup_size = (32, 8, 1)  [256 threads: 32 lanes along N, 8 rows of P]
//            threadgroups     = (ceil_div(HEAD_DIM, 8), nheads, batch)
//            total threads    = (ceil_div(HEAD_DIM, 8) * 32, nheads * 8, batch)
// -----------------------------------------------------------------------------

template <
    typename XPtr,
    typename DtPtr,
    typename APtr,
    typename BMatPtr,
    typename CMatPtr,
    typename StPtr,
    typename DPtr,
    typename ZPtr,
    typename DtBiasPtr,
    typename ParamsPtr>
inline void mamba2_decode_step_impl(
    XPtr x,
    DtPtr dt_in,
    APtr A,
    BMatPtr B_mat,
    CMatPtr C_mat,
    StPtr state_in,
    DPtr D_ptr,
    ZPtr z_in,
    DtBiasPtr dt_bias,
    ParamsPtr params,
    device IOStorageT* out,
    device IOStorageT* next_state,
    uint3 tgid,
    uint3 tid)
{
    const uint batch = params[0];
    const uint nheads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const uint d_mode = params[6];
    const uint has_z = params[7];
    const uint has_dt_bias = params[8];
    const uint dt_softplus = params[9];
    const float dt_min = as_type<float>(params[10]);
    const float dt_max = as_type<float>(params[11]);

    const uint lane = tid.x;
    const uint p = tgid.x * 8u + tid.y;
    const uint h = tgid.y;
    const uint b = tgid.z;

    if (b >= batch || h >= nheads || p >= uint(HEAD_DIM)) {
        return;
    }

    const uint ngroups = nheads / heads_per_group;
    const uint g = h / heads_per_group;
    const float dt_bias_h = (has_dt_bias != 0u) ? dt_bias[h] : 0.0f;
    float raw_tmp = 0.0f;
    float sp_tmp = 0.0f;
    const float dt_v = _mamba2_eval_dt(
        io_to_float(dt_in[ulong(b) * ulong(nheads) + ulong(h)]),
        dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp);
    const float decay = safe_exp(dt_v * A[h]);

    const ulong x_off = (ulong(b) * ulong(nheads) + ulong(h)) * ulong(HEAD_DIM) + ulong(p);
    const float x_v = io_to_float(x[x_off]);
    const ulong bc_base = (ulong(b) * ulong(ngroups) + ulong(g)) * ulong(D_STATE);
    const ulong st_base = x_off * ulong(D_STATE);

    float partial_y = 0.0f;
    for (uint n = lane; n < uint(D_STATE); n += 32u) {
        const float h_prev = io_to_float(state_in[st_base + ulong(n)]);
        const float b_n = io_to_float(B_mat[bc_base + ulong(n)]);
        const float c_n = io_to_float(C_mat[bc_base + ulong(n)]);
        const float h_new = fma(dt_v * x_v, b_n, decay * h_prev);
        next_state[st_base + ulong(n)] = float_to_io(h_new);
        partial_y = fma(h_new, c_n, partial_y);
    }

    const float dot_hc = simd_sum(partial_y);
    if (lane == 0u) {
        float y_v = dot_hc + _mamba2_read_d(D_ptr, d_mode, h, p) * x_v;
        if (has_z != 0u) {
            y_v *= silu_f32(io_to_float(z_in[x_off]));
        }
        out[x_off] = float_to_io(y_v);
    }
}

// -----------------------------------------------------------------------------
// 4A. Reverse Inter-Chunk Co-State Scan (mamba2_bwd_dh_scan_impl)
//     Zero-barrier SIMD register scan computing dh_chunk_end[b, c, h, p, n]
//     and dinit_state_f32 so intra-chunk backward executes across all chunks in parallel.
// -----------------------------------------------------------------------------

template <
    typename DtPtr,
    typename APtr,
    typename CMatPtr,
    typename ZPtr,
    typename DtBiasPtr,
    typename DoutPtr,
    typename DfinPtr,
    typename SeqPtr,
    typename BndryPtr,
    typename ParamsPtr>
inline void mamba2_bwd_dh_scan_impl(
    DtPtr dt_in,
    APtr A,
    CMatPtr C_mat,
    ZPtr z_in,
    DtBiasPtr dt_bias,
    DoutPtr dout,
    DfinPtr dfinal_state,
    SeqPtr seq_id,
    BndryPtr chunk_has_boundary,
    ParamsPtr params,
    device float* dh_chunk_end,
    device float* dinit_state_f32,
    uint3 tgid,
    uint simd_lane,
    uint simd_id)
{
    const uint batch = params[0];
    const uint seq_len = params[1];
    const uint t_pad = params[2];
    const uint num_chunks = params[3];
    const uint nheads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const uint has_z = params[7];
    const uint has_dt_bias = params[8];
    const uint dt_softplus = params[9];
    const float dt_min = as_type<float>(params[10]);
    const float dt_max = as_type<float>(params[11]);
    const uint has_init_state = params[12];
    const uint return_final_state = params[13];
    const uint state_batch = params[16];
    const uint per_batch_state = params[17];

    const uint p_tile = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    const uint lp = simd_id;
    const uint p_base = p_tile * uint(MAMBA2_BWD_PTILE);
    const uint p = p_base + lp;
    const bool valid_p = (lp < uint(MAMBA2_BWD_PTILE)) && (p < uint(HEAD_DIM));

    if (batch == 0u || num_chunks == 0u || h >= nheads || b >= batch ||
        p_base >= uint(HEAD_DIM) || lp >= uint(MAMBA2_BWD_PTILE)) {
        return;
    }

    (void)chunk_has_boundary;
#if !HAS_VARLEN
    (void)seq_id;
    (void)state_batch;
    (void)per_batch_state;
#endif

    const uint ngroups = nheads / heads_per_group;
    const uint g = h / heads_per_group;
    const float A_h = A[h];
    const float dt_bias_h = (has_dt_bias != 0u) ? dt_bias[h] : 0.0f;

    constexpr uint K_PER_LANE = (uint(D_STATE) + 31u) / 32u;
    float dh[K_PER_LANE];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < K_PER_LANE; ++k) {
        dh[k] = 0.0f;
    }

#if !HAS_VARLEN
    if (return_final_state != 0u && valid_p) {
        const ulong fst_base =
            (((ulong(b) * ulong(nheads) + ulong(h)) * ulong(HEAD_DIM) + ulong(p))
             * ulong(D_STATE));
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < K_PER_LANE; ++k) {
            const uint n = simd_lane + k * 32u;
            if (n < uint(D_STATE)) {
                dh[k] = io_to_float(dfinal_state[fst_base + ulong(n)]);
            }
        }
    }
#endif

    for (int c_s = int(num_chunks) - 1; c_s >= 0; --c_s) {
        const uint c = uint(c_s);
        const uint t_chunk = c * 64u;

        if (valid_p) {
            const ulong dh_base =
                ((((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
                  * ulong(HEAD_DIM) + ulong(p))
                 * ulong(D_STATE));
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < K_PER_LANE; ++k) {
                const uint n = simd_lane + k * 32u;
                if (n < uint(D_STATE)) {
                    dh_chunk_end[dh_base + ulong(n)] = dh[k];
                }
            }
        }

        for (int i_s = 63; i_s >= 0; --i_s) {
            const uint t = t_chunk + uint(i_s);
            if (t >= seq_len) {
                continue;
            }
#if HAS_VARLEN
            const int sid = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
            const int prev_sid = (t > 0u) ? seq_id[ulong(b) * ulong(t_pad) + ulong(t - 1u)] : -1;
            const int next_sid = ((t + 1u) < seq_len)
                ? seq_id[ulong(b) * ulong(t_pad) + ulong(t + 1u)]
                : -1;
            if (sid < 0) {
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < K_PER_LANE; ++k) {
                    dh[k] = 0.0f;
                }
                continue;
            }
            if (sid != next_sid) {
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < K_PER_LANE; ++k) {
                    dh[k] = 0.0f;
                }
                if (return_final_state != 0u && valid_p) {
                    const bool read_b = (per_batch_state != 0u) && ((t + 1u) == seq_len);
                    const bool read_s = (per_batch_state == 0u) && (uint(sid) < state_batch);
                    if (read_b || read_s) {
                        const uint src_slot = read_b ? b : uint(sid);
                        const ulong fst_base =
                            (((ulong(src_slot) * ulong(nheads) + ulong(h))
                              * ulong(HEAD_DIM) + ulong(p))
                             * ulong(D_STATE));
                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < K_PER_LANE; ++k) {
                            const uint n = simd_lane + k * 32u;
                            if (n < uint(D_STATE)) {
                                dh[k] = io_to_float(dfinal_state[fst_base + ulong(n)]);
                            }
                        }
                    }
                }
            }
#endif
            float raw_tmp = 0.0f;
            float sp_tmp = 0.0f;
            const float dt_v = _mamba2_eval_dt(
                io_to_float(dt_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)]),
                dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp);
            const float decay = safe_exp(dt_v * A_h);

            float dy0 = 0.0f;
            if (valid_p && simd_lane == 0u) {
                const ulong x_off =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                     * ulong(HEAD_DIM)) + ulong(p);
                dy0 = io_to_float(dout[x_off]);
                if (has_z != 0u) {
                    dy0 *= silu_f32(io_to_float(z_in[x_off]));
                }
            }
            const float dy_v = simd_shuffle(dy0, ushort(0));

            if (valid_p) {
                const ulong c_base =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(ngroups) + ulong(g))
                     * ulong(D_STATE));
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < K_PER_LANE; ++k) {
                    const uint n = simd_lane + k * 32u;
                    if (n < uint(D_STATE)) {
                        const float c_val = io_to_float(C_mat[c_base + ulong(n)]);
                        dh[k] = decay * fma(dy_v, c_val, dh[k]);
                    }
                }
            }

#if HAS_VARLEN
            if (sid != prev_sid) {
                if (has_init_state != 0u && per_batch_state == 0u &&
                    uint(sid) < state_batch && valid_p) {
                    const ulong di_base =
                        (((ulong(uint(sid)) * ulong(nheads) + ulong(h))
                          * ulong(HEAD_DIM) + ulong(p))
                         * ulong(D_STATE));
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < K_PER_LANE; ++k) {
                        const uint n = simd_lane + k * 32u;
                        if (n < uint(D_STATE)) {
                            dinit_state_f32[di_base + ulong(n)] = dh[k];
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < K_PER_LANE; ++k) {
                    dh[k] = 0.0f;
                }
            }
#endif
        }
    }

#if !HAS_VARLEN
    if (has_init_state != 0u && valid_p) {
        const ulong di_base =
            (((ulong(b) * ulong(nheads) + ulong(h)) * ulong(HEAD_DIM) + ulong(p))
             * ulong(D_STATE));
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < K_PER_LANE; ++k) {
            const uint n = simd_lane + k * 32u;
            if (n < uint(D_STATE)) {
                dinit_state_f32[di_base + ulong(n)] = dh[k];
            }
        }
    }
#endif
}

// dB / dC accumulation: plain add for the sole owner of (b, c, g), atomic when the
// heads of the group are split over several threadgroups.
inline void _mamba2_bc_add(device float* addr, float val, bool shared) {
    if (shared) {
        atomic_add_device_f32(addr, val);
    } else {
        *addr += val;
    }
}

// -----------------------------------------------------------------------------
// 4B. Chunk-Parallel State-Recomputing Backward (mamba2_recompute_bwd_impl)
//     Grid (num_chunks, ngroups * tg_per_group, batch) threadgroups: tgid.x = c, and
//     tgid.y = g * tg_per_group + s, where threadgroup s of group g walks heads
//     [s * heads_per_tg, (s + 1) * heads_per_tg) of the group one after another.
//     With heads_per_tg = heads_per_group (params[18] == 0) one threadgroup owns
//     (b, c, g) and adds dB / dC without atomics; a long batch already fills the GPU
//     that way.  A short batch has few chunks, so the dispatcher splits the heads
//     over more threadgroups instead of leaving the GPU idle; dB / dC of a group are
//     then shared between its threadgroups and added atomically.
//     Static SRAM: 16 KB sub-checkpoints + 4 KB reduction + 128 B = 20.1 KB.
// -----------------------------------------------------------------------------

template <
    typename XPtr,
    typename DtPtr,
    typename APtr,
    typename BMatPtr,
    typename CMatPtr,
    typename DPtr,
    typename ZPtr,
    typename DtBiasPtr,
    typename InitPtr,
    typename DoutPtr,
    typename DfinPtr,
    typename CkptPtr,
    typename ScPtr,
    typename AncPtr,
    typename DhEndPtr,
    typename SeqPtr,
    typename BndryPtr,
    typename ParamsPtr>
inline void mamba2_recompute_bwd_impl(
    XPtr x,
    DtPtr dt_in,
    APtr A,
    BMatPtr B_mat,
    CMatPtr C_mat,
    DPtr D_ptr,
    ZPtr z_in,
    DtBiasPtr dt_bias,
    InitPtr init_state,
    DoutPtr dout,
    DfinPtr dfinal_state,
    CkptPtr ckpt_state,
    ScPtr ckpt_scales,
    AncPtr ckpt_anchors,
    DhEndPtr dh_chunk_end,
    SeqPtr seq_id,
    BndryPtr chunk_has_boundary,
    ParamsPtr params,
    device IOStorageT* dx,
    device float* ddt_f32,
    device float* dA_f32,
    device float* dB_f32,
    device float* dC_f32,
    device float* dD_f32,
    device IOStorageT* dz,
    device float* ddt_bias_f32,
    uint3 tgid,
    uint3 tid,
    uint simd_lane,
    uint simd_id,
    threadgroup float* s_work,
    threadgroup float* s_vec_p,
    threadgroup float* s_red)
{
    const uint batch = params[0];
    const uint seq_len = params[1];
    const uint t_pad = params[2];
    const uint num_chunks = params[3];
    const uint nheads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const uint d_mode = params[6];
    const uint has_z = params[7];
    const uint has_dt_bias = params[8];
    const uint dt_softplus = params[9];
    const float dt_min = as_type<float>(params[10]);
    const float dt_max = as_type<float>(params[11]);
    const uint has_init_state = params[12];
    const uint return_final_state = params[13];
    const uint anchor_every = params[14];
    const uint state_batch = params[16];
    const uint per_batch_state = params[17];

    const uint num_ptiles =
        (uint(HEAD_DIM) + uint(MAMBA2_BWD_PTILE) - 1u) / uint(MAMBA2_BWD_PTILE);
    const uint ngroups = nheads / heads_per_group;
    const uint heads_per_tg =
        (params[18] == 0u) ? heads_per_group : metal::min(params[18], heads_per_group);
    const uint tg_per_group = (heads_per_group + heads_per_tg - 1u) / heads_per_tg;
    const bool shared_bc = (tg_per_group > 1u);
    const uint c = tgid.x;
    const uint g = tgid.y / tg_per_group;
    const uint h_sub0 = (tgid.y % tg_per_group) * heads_per_tg;
    const uint h_sub1 = metal::min(h_sub0 + heads_per_tg, heads_per_group);
    const uint b = tgid.z;
    const uint linear_tid = tid.x;
    const uint tg_threads = uint(MAMBA2_BWD_THREADS);
    const uint lp = simd_id;
    const bool valid_lp = (lp < uint(MAMBA2_BWD_PTILE));

    if (batch == 0u || num_chunks == 0u || c >= num_chunks ||
        g >= ngroups || b >= batch || num_ptiles == 0u) {
        return;
    }

#if HAS_VARLEN
    const bool is_bndry = (chunk_has_boundary[ulong(b) * ulong(num_chunks) + ulong(c)] != 0u);
#else
    (void)chunk_has_boundary;
    (void)seq_id;
    (void)init_state;
    (void)has_init_state;
    (void)dfinal_state;
    (void)return_final_state;
    (void)state_batch;
    (void)per_batch_state;
    const bool is_bndry = false;
#endif

    const uint t_chunk = c * 64u;
#if HAS_VARLEN
    const bool fast_chunk = (!is_bndry) && ((t_chunk + 64u) <= seq_len);
#else
    // Dense batches: the partial tail chunk takes the matrix path too.  Its padding
    // tokens are identity steps (dt = 0, as in the forward) with zero-padded dout, so
    // they add nothing to the real tokens' gradients; Step E skips them.
    const bool fast_chunk = true;
#endif

    if (fast_chunk) {
        threadgroup float* s_mat64 = &s_work[0];
        threadgroup float* s_tileA = &s_work[4096];
        threadgroup float* s_tileB = &s_work[5120];
        threadgroup float* s_tileS = &s_red[0];
        threadgroup float* s_dt = &s_vec_p[0];
        threadgroup float* s_gamma = &s_vec_p[64];
        threadgroup float* s_dgamma = &s_vec_p[128];
        threadgroup float* s_ddt = &s_vec_p[192];
        const uint sg_r0 = simd_id * 16u;

        for (uint h_sub = h_sub0; h_sub < h_sub1; ++h_sub) {
            const uint h = g * heads_per_group + h_sub;
            if (h >= nheads) {
                break;
            }
            const float A_h = A[h];
            const float dt_bias_h = (has_dt_bias != 0u) ? dt_bias[h] : 0.0f;

            // Step A: Precompute dt_v[0..63] and cumulative gamma[0..63]
            if (linear_tid < 64u) {
                const uint t = t_chunk + linear_tid;
                float raw_tmp = 0.0f;
                float sp_tmp = 0.0f;
                s_dt[linear_tid] = (t < seq_len)
                    ? _mamba2_eval_dt(
                          io_to_float(dt_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)]),
                          dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp)
                    : 0.0f;
                s_dgamma[linear_tid] = 0.0f;
                s_ddt[linear_tid] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (linear_tid == 0u) {
                float run = 0.0f;
                for (uint i = 0u; i < 64u; ++i) {
                    run += s_dt[i] * A_h;
                    s_gamma[i] = run;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float gamma_end = s_gamma[63u];

            // Step B: Build M[64, 64] = (j <= i ? exp(gamma[i] - gamma[j]) * (C_i . B_j) : 0)
            {
                simdgroup_matrix<float, 8, 8> accM[2][8];
                #pragma clang loop unroll(full)
                for (uint rb = 0u; rb < 2u; ++rb) {
                    #pragma clang loop unroll(full)
                    for (uint cb = 0u; cb < 8u; ++cb) {
                        accM[rb][cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    }
                }
                for (uint k_blk = 0u; k_blk < uint(D_STATE); k_blk += 16u) {
                    for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                        const uint i = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint n_c = k_blk + col;
                        float cv = 0.0f;
                        if (n_c < uint(D_STATE)) {
                            const ulong c_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_chunk + i)) * ulong(ngroups) + ulong(g))
                                 * ulong(D_STATE)) + ulong(n_c);
                            cv = io_to_float(C_mat[c_off]);
                        }
                        s_tileA[idx] = cv;

                        const uint r = idx >> 6u;
                        const uint j = idx & 63u;
                        const uint n_b = k_blk + r;
                        float bv = 0.0f;
                        if (n_b < uint(D_STATE)) {
                            const ulong b_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_chunk + j)) * ulong(ngroups) + ulong(g))
                                 * ulong(D_STATE)) + ulong(n_b);
                            bv = io_to_float(B_mat[b_off]);
                        }
                        s_tileB[idx] = bv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint ks = 0u; ks < 16u; ks += 8u) {
                        simdgroup_matrix<float, 8, 8> mA0;
                        simdgroup_matrix<float, 8, 8> mA1;
                        simdgroup_load(mA0, &s_tileA[(sg_r0 + 0u) * 16u + ks], 16ul);
                        simdgroup_load(mA1, &s_tileA[(sg_r0 + 8u) * 16u + ks], 16ul);
                        #pragma clang loop unroll(full)
                        for (uint cb = 0u; cb < 8u; ++cb) {
                            simdgroup_matrix<float, 8, 8> mB;
                            simdgroup_load(mB, &s_tileB[ks * 64u + cb * 8u], 64ul);
                            simdgroup_multiply_accumulate(accM[0][cb], mA0, mB, accM[0][cb]);
                            simdgroup_multiply_accumulate(accM[1][cb], mA1, mB, accM[1][cb]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                #pragma clang loop unroll(full)
                for (uint rb = 0u; rb < 2u; ++rb) {
                    #pragma clang loop unroll(full)
                    for (uint cb = 0u; cb < 8u; ++cb) {
                        simdgroup_store(
                            accM[rb][cb], &s_mat64[(sg_r0 + rb * 8u) * 64u + cb * 8u], 64ul);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = linear_tid; idx < 4096u; idx += tg_threads) {
                    const uint i = idx >> 6u;
                    const uint j = idx & 63u;
                    s_mat64[idx] =
                        (j <= i) ? (s_mat64[idx] * safe_exp(s_gamma[i] - s_gamma[j])) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Optional dz recomputation when has_z != 0
            if (has_z != 0u) {
                for (uint p_blk = 0u; p_blk < uint(HEAD_DIM); p_blk += 16u) {
                    simdgroup_matrix<float, 8, 8> accY[2][2];
                    accY[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    accY[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    accY[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    accY[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                    for (uint k_blk = 0u; k_blk < uint(D_STATE); k_blk += 16u) {
                        for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                            const uint i = idx >> 4u;
                            const uint col = idx & 15u;
                            const uint n = k_blk + col;
                            float ce = 0.0f;
                            if (n < uint(D_STATE)) {
                                const ulong c_off =
                                    (((ulong(b) * ulong(t_pad) + ulong(t_chunk + i)) * ulong(ngroups) + ulong(g))
                                     * ulong(D_STATE)) + ulong(n);
                                ce = safe_exp(s_gamma[i]) * io_to_float(C_mat[c_off]);
                            }
                            s_tileA[idx] = ce;
                        }
                        for (uint idx = linear_tid; idx < 256u; idx += tg_threads) {
                            const uint r = idx >> 4u;
                            const uint col = idx & 15u;
                            const uint p = p_blk + col;
                            const uint n = k_blk + r;
                            s_tileS[idx] = (p < uint(HEAD_DIM) && n < uint(D_STATE))
                                ? _mamba2_read_ckpt_elem(
                                      b, c, num_chunks, h, nheads, p, n,
                                      anchor_every, ckpt_state, ckpt_scales, ckpt_anchors)
                                : 0.0f;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint ks = 0u; ks < 16u; ks += 8u) {
                            simdgroup_matrix<float, 8, 8> mL0, mL1, mR0, mR1;
                            simdgroup_load(mL0, &s_tileA[(sg_r0 + 0u) * 16u + ks], 16ul);
                            simdgroup_load(mL1, &s_tileA[(sg_r0 + 8u) * 16u + ks], 16ul);
                            simdgroup_load(mR0, &s_tileS[ks * 16u + 0u], 16ul);
                            simdgroup_load(mR1, &s_tileS[ks * 16u + 8u], 16ul);
                            simdgroup_multiply_accumulate(accY[0][0], mL0, mR0, accY[0][0]);
                            simdgroup_multiply_accumulate(accY[0][1], mL0, mR1, accY[0][1]);
                            simdgroup_multiply_accumulate(accY[1][0], mL1, mR0, accY[1][0]);
                            simdgroup_multiply_accumulate(accY[1][1], mL1, mR1, accY[1][1]);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                        const uint j = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint p = p_blk + col;
                        float x_t = 0.0f;
                        if (p < uint(HEAD_DIM)) {
                            const ulong x_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_chunk + j)) * ulong(nheads) + ulong(h))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            x_t = s_dt[j] * io_to_float(x[x_off]);
                        }
                        s_tileA[idx] = x_t;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint j0 = 0u; j0 < 64u; j0 += 8u) {
                        simdgroup_matrix<float, 8, 8> mL0, mL1, mR0, mR1;
                        simdgroup_load(mL0, &s_mat64[(sg_r0 + 0u) * 64u + j0], 64ul);
                        simdgroup_load(mL1, &s_mat64[(sg_r0 + 8u) * 64u + j0], 64ul);
                        simdgroup_load(mR0, &s_tileA[j0 * 16u + 0u], 16ul);
                        simdgroup_load(mR1, &s_tileA[j0 * 16u + 8u], 16ul);
                        simdgroup_multiply_accumulate(accY[0][0], mL0, mR0, accY[0][0]);
                        simdgroup_multiply_accumulate(accY[0][1], mL0, mR1, accY[0][1]);
                        simdgroup_multiply_accumulate(accY[1][0], mL1, mR0, accY[1][0]);
                        simdgroup_multiply_accumulate(accY[1][1], mL1, mR1, accY[1][1]);
                    }
                    simdgroup_store(accY[0][0], &s_tileB[(sg_r0 + 0u) * 16u + 0u], 16ul);
                    simdgroup_store(accY[0][1], &s_tileB[(sg_r0 + 0u) * 16u + 8u], 16ul);
                    simdgroup_store(accY[1][0], &s_tileB[(sg_r0 + 8u) * 16u + 0u], 16ul);
                    simdgroup_store(accY[1][1], &s_tileB[(sg_r0 + 8u) * 16u + 8u], 16ul);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                        const uint i = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint p = p_blk + col;
                        if (p < uint(HEAD_DIM)) {
                            const ulong x_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_chunk + i)) * ulong(nheads) + ulong(h))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            const float x_v = io_to_float(x[x_off]);
                            const float z_v = io_to_float(z_in[x_off]);
                            const float dy_out = io_to_float(dout[x_off]);
                            const float y_pre =
                                s_tileB[idx] + _mamba2_read_d(D_ptr, d_mode, h, p) * x_v;
                            dz[x_off] = float_to_io(silu_bwd_f32(z_v, dy_out * y_pre));
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            // Step C: Transpose M -> M^T, then compute dx, dD, s_ddt, and (S0 * dS1)
            for (uint idx = linear_tid; idx < 4096u; idx += tg_threads) {
                const uint i = idx >> 6u;
                const uint j = idx & 63u;
                if (j < i) {
                    const float tmp = s_mat64[i * 64u + j];
                    s_mat64[i * 64u + j] = s_mat64[j * 64u + i];
                    s_mat64[j * 64u + i] = tmp;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float local_s0_ds1 = 0.0f;
            for (uint p_blk = 0u; p_blk < uint(HEAD_DIM); p_blk += 16u) {
                simdgroup_matrix<float, 8, 8> accDXT[2][2];
                accDXT[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                accDXT[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                accDXT[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                accDXT[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                    const uint i = idx >> 4u;
                    const uint col = idx & 15u;
                    const uint p = p_blk + col;
                    float dy_v = 0.0f;
                    if (p < uint(HEAD_DIM)) {
                        const ulong x_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t_chunk + i)) * ulong(nheads) + ulong(h))
                             * ulong(HEAD_DIM)) + ulong(p);
                        dy_v = io_to_float(dout[x_off]);
                        if (has_z != 0u) {
                            dy_v *= silu_f32(io_to_float(z_in[x_off]));
                        }
                    }
                    s_tileA[idx] = dy_v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint j0 = 0u; j0 < 64u; j0 += 8u) {
                    simdgroup_matrix<float, 8, 8> mL0, mL1, mR0, mR1;
                    simdgroup_load(mL0, &s_mat64[(sg_r0 + 0u) * 64u + j0], 64ul);
                    simdgroup_load(mL1, &s_mat64[(sg_r0 + 8u) * 64u + j0], 64ul);
                    simdgroup_load(mR0, &s_tileA[j0 * 16u + 0u], 16ul);
                    simdgroup_load(mR1, &s_tileA[j0 * 16u + 8u], 16ul);
                    simdgroup_multiply_accumulate(accDXT[0][0], mL0, mR0, accDXT[0][0]);
                    simdgroup_multiply_accumulate(accDXT[0][1], mL0, mR1, accDXT[0][1]);
                    simdgroup_multiply_accumulate(accDXT[1][0], mL1, mR0, accDXT[1][0]);
                    simdgroup_multiply_accumulate(accDXT[1][1], mL1, mR1, accDXT[1][1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint k_blk = 0u; k_blk < uint(D_STATE); k_blk += 16u) {
                    for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                        const uint j = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint n = k_blk + col;
                        float be = 0.0f;
                        if (n < uint(D_STATE)) {
                            const ulong b_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_chunk + j)) * ulong(ngroups) + ulong(g))
                                 * ulong(D_STATE)) + ulong(n);
                            be = safe_exp(gamma_end - s_gamma[j]) * io_to_float(B_mat[b_off]);
                        }
                        s_tileA[idx] = be;
                    }
                    for (uint idx = linear_tid; idx < 256u; idx += tg_threads) {
                        const uint r = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint p = p_blk + col;
                        const uint n = k_blk + r;
                        float ds1_v = 0.0f;
                        if (p < uint(HEAD_DIM) && n < uint(D_STATE)) {
                            const ulong dh_off =
                                ((((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
                                  * ulong(HEAD_DIM) + ulong(p))
                                 * ulong(D_STATE)) + ulong(n);
                            ds1_v = dh_chunk_end[dh_off];
                            const float s0_v = _mamba2_read_ckpt_elem(
                                b, c, num_chunks, h, nheads, p, n,
                                anchor_every, ckpt_state, ckpt_scales, ckpt_anchors);
                            local_s0_ds1 = fma(s0_v, ds1_v, local_s0_ds1);
                        }
                        s_tileS[idx] = ds1_v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint ks = 0u; ks < 16u; ks += 8u) {
                        simdgroup_matrix<float, 8, 8> mL0, mL1, mR0, mR1;
                        simdgroup_load(mL0, &s_tileA[(sg_r0 + 0u) * 16u + ks], 16ul);
                        simdgroup_load(mL1, &s_tileA[(sg_r0 + 8u) * 16u + ks], 16ul);
                        simdgroup_load(mR0, &s_tileS[ks * 16u + 0u], 16ul);
                        simdgroup_load(mR1, &s_tileS[ks * 16u + 8u], 16ul);
                        simdgroup_multiply_accumulate(accDXT[0][0], mL0, mR0, accDXT[0][0]);
                        simdgroup_multiply_accumulate(accDXT[0][1], mL0, mR1, accDXT[0][1]);
                        simdgroup_multiply_accumulate(accDXT[1][0], mL1, mR0, accDXT[1][0]);
                        simdgroup_multiply_accumulate(accDXT[1][1], mL1, mR1, accDXT[1][1]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                simdgroup_store(accDXT[0][0], &s_tileB[(sg_r0 + 0u) * 16u + 0u], 16ul);
                simdgroup_store(accDXT[0][1], &s_tileB[(sg_r0 + 0u) * 16u + 8u], 16ul);
                simdgroup_store(accDXT[1][0], &s_tileB[(sg_r0 + 8u) * 16u + 0u], 16ul);
                simdgroup_store(accDXT[1][1], &s_tileB[(sg_r0 + 8u) * 16u + 8u], 16ul);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                    const uint j = idx >> 4u;
                    const uint col = idx & 15u;
                    const uint p = p_blk + col;
                    if (p < uint(HEAD_DIM)) {
                        const ulong x_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t_chunk + j)) * ulong(nheads) + ulong(h))
                             * ulong(HEAD_DIM)) + ulong(p);
                        const float x_v = io_to_float(x[x_off]);
                        float dy_v = io_to_float(dout[x_off]);
                        if (has_z != 0u) {
                            dy_v *= silu_f32(io_to_float(z_in[x_off]));
                        }
                        const float dxt = s_tileB[idx];
                        dx[x_off] = float_to_io(
                            fma(s_dt[j], dxt, _mamba2_read_d(D_ptr, d_mode, h, p) * dy_v));
                        s_tileB[idx] = dxt * x_v;
                        s_tileA[idx] = dy_v * x_v;
                    } else {
                        s_tileB[idx] = 0.0f;
                        s_tileA[idx] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (linear_tid < 64u) {
                    float sum_ddt_j = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint col = 0u; col < 16u; ++col) {
                        sum_ddt_j += s_tileB[linear_tid * 16u + col];
                    }
                    s_ddt[linear_tid] += sum_ddt_j;
                }
                if (d_mode != 0u && linear_tid < 16u) {
                    const uint p = p_blk + linear_tid;
                    if (p < uint(HEAD_DIM)) {
                        float dd_col = 0.0f;
                        for (uint j = 0u; j < 64u; ++j) {
                            dd_col += s_tileA[j * 16u + linear_tid];
                        }
                        if (d_mode == 1u) {
                            atomic_add_device_f32(&dD_f32[h], dd_col);
                        } else if (d_mode == 2u) {
                            atomic_add_device_f32(
                                &dD_f32[ulong(h) * ulong(HEAD_DIM) + ulong(p)], dd_col);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Step D: Build Q[64, 64] = (j <= i ? exp(gamma[i] - gamma[j]) * (dY_i . X_tilde_j) : 0)
            {
                simdgroup_matrix<float, 8, 8> accP[2][8];
                #pragma clang loop unroll(full)
                for (uint rb = 0u; rb < 2u; ++rb) {
                    #pragma clang loop unroll(full)
                    for (uint cb = 0u; cb < 8u; ++cb) {
                        accP[rb][cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    }
                }
                for (uint p_blk = 0u; p_blk < uint(HEAD_DIM); p_blk += 16u) {
                    for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                        const uint i = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint p_c = p_blk + col;
                        float dy_v = 0.0f;
                        if (p_c < uint(HEAD_DIM)) {
                            const ulong x_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_chunk + i)) * ulong(nheads) + ulong(h))
                                 * ulong(HEAD_DIM)) + ulong(p_c);
                            dy_v = io_to_float(dout[x_off]);
                            if (has_z != 0u) {
                                dy_v *= silu_f32(io_to_float(z_in[x_off]));
                            }
                        }
                        s_tileA[idx] = dy_v;

                        const uint r = idx >> 6u;
                        const uint j = idx & 63u;
                        const uint p_r = p_blk + r;
                        float xt_v = 0.0f;
                        if (p_r < uint(HEAD_DIM)) {
                            const ulong x_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_chunk + j)) * ulong(nheads) + ulong(h))
                                 * ulong(HEAD_DIM)) + ulong(p_r);
                            xt_v = s_dt[j] * io_to_float(x[x_off]);
                        }
                        s_tileB[idx] = xt_v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint ks = 0u; ks < 16u; ks += 8u) {
                        simdgroup_matrix<float, 8, 8> mA0, mA1;
                        simdgroup_load(mA0, &s_tileA[(sg_r0 + 0u) * 16u + ks], 16ul);
                        simdgroup_load(mA1, &s_tileA[(sg_r0 + 8u) * 16u + ks], 16ul);
                        #pragma clang loop unroll(full)
                        for (uint cb = 0u; cb < 8u; ++cb) {
                            simdgroup_matrix<float, 8, 8> mB;
                            simdgroup_load(mB, &s_tileB[ks * 64u + cb * 8u], 64ul);
                            simdgroup_multiply_accumulate(accP[0][cb], mA0, mB, accP[0][cb]);
                            simdgroup_multiply_accumulate(accP[1][cb], mA1, mB, accP[1][cb]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                #pragma clang loop unroll(full)
                for (uint rb = 0u; rb < 2u; ++rb) {
                    #pragma clang loop unroll(full)
                    for (uint cb = 0u; cb < 8u; ++cb) {
                        simdgroup_store(
                            accP[rb][cb], &s_mat64[(sg_r0 + rb * 8u) * 64u + cb * 8u], 64ul);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = linear_tid; idx < 4096u; idx += tg_threads) {
                    const uint i = idx >> 6u;
                    const uint j = idx & 63u;
                    s_mat64[idx] =
                        (j <= i) ? (s_mat64[idx] * safe_exp(s_gamma[i] - s_gamma[j])) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Substep D1: dC^{(h)} = exp(gamma)*(dY @ S0) + Q @ B, and +C*dC^{(h)} -> s_dgamma
            for (uint n_blk = 0u; n_blk < uint(D_STATE); n_blk += 16u) {
                simdgroup_matrix<float, 8, 8> accDC[2][2];
                accDC[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                accDC[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                accDC[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                accDC[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                    const uint j = idx >> 4u;
                    const uint col = idx & 15u;
                    const uint n = n_blk + col;
                    float bv = 0.0f;
                    if (n < uint(D_STATE)) {
                        const ulong b_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t_chunk + j)) * ulong(ngroups) + ulong(g))
                             * ulong(D_STATE)) + ulong(n);
                        bv = io_to_float(B_mat[b_off]);
                    }
                    s_tileA[idx] = bv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint j0 = 0u; j0 < 64u; j0 += 8u) {
                    simdgroup_matrix<float, 8, 8> mL0, mL1, mR0, mR1;
                    simdgroup_load(mL0, &s_mat64[(sg_r0 + 0u) * 64u + j0], 64ul);
                    simdgroup_load(mL1, &s_mat64[(sg_r0 + 8u) * 64u + j0], 64ul);
                    simdgroup_load(mR0, &s_tileA[j0 * 16u + 0u], 16ul);
                    simdgroup_load(mR1, &s_tileA[j0 * 16u + 8u], 16ul);
                    simdgroup_multiply_accumulate(accDC[0][0], mL0, mR0, accDC[0][0]);
                    simdgroup_multiply_accumulate(accDC[0][1], mL0, mR1, accDC[0][1]);
                    simdgroup_multiply_accumulate(accDC[1][0], mL1, mR0, accDC[1][0]);
                    simdgroup_multiply_accumulate(accDC[1][1], mL1, mR1, accDC[1][1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint p_blk = 0u; p_blk < uint(HEAD_DIM); p_blk += 16u) {
                    for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                        const uint i = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint p = p_blk + col;
                        float dye = 0.0f;
                        if (p < uint(HEAD_DIM)) {
                            const ulong x_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_chunk + i)) * ulong(nheads) + ulong(h))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            dye = io_to_float(dout[x_off]);
                            if (has_z != 0u) {
                                dye *= silu_f32(io_to_float(z_in[x_off]));
                            }
                            dye *= safe_exp(s_gamma[i]);
                        }
                        s_tileA[idx] = dye;
                    }
                    for (uint idx = linear_tid; idx < 256u; idx += tg_threads) {
                        const uint r = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint p = p_blk + r;
                        const uint n = n_blk + col;
                        s_tileS[idx] = (p < uint(HEAD_DIM) && n < uint(D_STATE))
                            ? _mamba2_read_ckpt_elem(
                                  b, c, num_chunks, h, nheads, p, n,
                                  anchor_every, ckpt_state, ckpt_scales, ckpt_anchors)
                            : 0.0f;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint ks = 0u; ks < 16u; ks += 8u) {
                        simdgroup_matrix<float, 8, 8> mL0, mL1, mR0, mR1;
                        simdgroup_load(mL0, &s_tileA[(sg_r0 + 0u) * 16u + ks], 16ul);
                        simdgroup_load(mL1, &s_tileA[(sg_r0 + 8u) * 16u + ks], 16ul);
                        simdgroup_load(mR0, &s_tileS[ks * 16u + 0u], 16ul);
                        simdgroup_load(mR1, &s_tileS[ks * 16u + 8u], 16ul);
                        simdgroup_multiply_accumulate(accDC[0][0], mL0, mR0, accDC[0][0]);
                        simdgroup_multiply_accumulate(accDC[0][1], mL0, mR1, accDC[0][1]);
                        simdgroup_multiply_accumulate(accDC[1][0], mL1, mR0, accDC[1][0]);
                        simdgroup_multiply_accumulate(accDC[1][1], mL1, mR1, accDC[1][1]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                simdgroup_store(accDC[0][0], &s_tileB[(sg_r0 + 0u) * 16u + 0u], 16ul);
                simdgroup_store(accDC[0][1], &s_tileB[(sg_r0 + 0u) * 16u + 8u], 16ul);
                simdgroup_store(accDC[1][0], &s_tileB[(sg_r0 + 8u) * 16u + 0u], 16ul);
                simdgroup_store(accDC[1][1], &s_tileB[(sg_r0 + 8u) * 16u + 8u], 16ul);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                    const uint i = idx >> 4u;
                    const uint col = idx & 15u;
                    const uint n = n_blk + col;
                    if (n < uint(D_STATE)) {
                        const ulong bc_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t_chunk + i)) * ulong(ngroups) + ulong(g))
                             * ulong(D_STATE)) + ulong(n);
                        const float dc_v = s_tileB[idx];
                        _mamba2_bc_add(&dC_f32[bc_off], dc_v, shared_bc);
                        s_tileB[idx] = dc_v * io_to_float(C_mat[bc_off]);
                    } else {
                        s_tileB[idx] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (linear_tid < 64u) {
                    float c_dc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint col = 0u; col < 16u; ++col) {
                        c_dc += s_tileB[linear_tid * 16u + col];
                    }
                    s_dgamma[linear_tid] += c_dc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Substep D2: Transpose Q -> Q^T, compute dB^{(h)} = dB_state + Q^T @ C, and -B*dB^{(h)} -> s_dgamma
            for (uint idx = linear_tid; idx < 4096u; idx += tg_threads) {
                const uint i = idx >> 6u;
                const uint j = idx & 63u;
                if (j < i) {
                    const float tmp = s_mat64[i * 64u + j];
                    s_mat64[i * 64u + j] = s_mat64[j * 64u + i];
                    s_mat64[j * 64u + i] = tmp;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float local_b_dbs = 0.0f;
            for (uint n_blk = 0u; n_blk < uint(D_STATE); n_blk += 16u) {
                simdgroup_matrix<float, 8, 8> accDB[2][2];
                accDB[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                accDB[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                accDB[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                accDB[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint p_blk = 0u; p_blk < uint(HEAD_DIM); p_blk += 16u) {
                    for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                        const uint j = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint p = p_blk + col;
                        float xte = 0.0f;
                        if (p < uint(HEAD_DIM)) {
                            const ulong x_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_chunk + j)) * ulong(nheads) + ulong(h))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            xte = safe_exp(gamma_end - s_gamma[j]) * s_dt[j] * io_to_float(x[x_off]);
                        }
                        s_tileA[idx] = xte;
                    }
                    for (uint idx = linear_tid; idx < 256u; idx += tg_threads) {
                        const uint r = idx >> 4u;
                        const uint col = idx & 15u;
                        const uint p = p_blk + r;
                        const uint n = n_blk + col;
                        float ds1_v = 0.0f;
                        if (p < uint(HEAD_DIM) && n < uint(D_STATE)) {
                            const ulong dh_off =
                                ((((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
                                  * ulong(HEAD_DIM) + ulong(p))
                                 * ulong(D_STATE)) + ulong(n);
                            ds1_v = dh_chunk_end[dh_off];
                        }
                        s_tileS[idx] = ds1_v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint ks = 0u; ks < 16u; ks += 8u) {
                        simdgroup_matrix<float, 8, 8> mL0, mL1, mR0, mR1;
                        simdgroup_load(mL0, &s_tileA[(sg_r0 + 0u) * 16u + ks], 16ul);
                        simdgroup_load(mL1, &s_tileA[(sg_r0 + 8u) * 16u + ks], 16ul);
                        simdgroup_load(mR0, &s_tileS[ks * 16u + 0u], 16ul);
                        simdgroup_load(mR1, &s_tileS[ks * 16u + 8u], 16ul);
                        simdgroup_multiply_accumulate(accDB[0][0], mL0, mR0, accDB[0][0]);
                        simdgroup_multiply_accumulate(accDB[0][1], mL0, mR1, accDB[0][1]);
                        simdgroup_multiply_accumulate(accDB[1][0], mL1, mR0, accDB[1][0]);
                        simdgroup_multiply_accumulate(accDB[1][1], mL1, mR1, accDB[1][1]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                simdgroup_store(accDB[0][0], &s_tileB[(sg_r0 + 0u) * 16u + 0u], 16ul);
                simdgroup_store(accDB[0][1], &s_tileB[(sg_r0 + 0u) * 16u + 8u], 16ul);
                simdgroup_store(accDB[1][0], &s_tileB[(sg_r0 + 8u) * 16u + 0u], 16ul);
                simdgroup_store(accDB[1][1], &s_tileB[(sg_r0 + 8u) * 16u + 8u], 16ul);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                    const uint j = idx >> 4u;
                    const uint col = idx & 15u;
                    const uint n = n_blk + col;
                    float cv = 0.0f;
                    if (n < uint(D_STATE)) {
                        const ulong bc_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t_chunk + j)) * ulong(ngroups) + ulong(g))
                             * ulong(D_STATE)) + ulong(n);
                        local_b_dbs = fma(io_to_float(B_mat[bc_off]), s_tileB[idx], local_b_dbs);
                        cv = io_to_float(C_mat[bc_off]);
                    }
                    s_tileA[idx] = cv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint i0 = 0u; i0 < 64u; i0 += 8u) {
                    simdgroup_matrix<float, 8, 8> mL0, mL1, mR0, mR1;
                    simdgroup_load(mL0, &s_mat64[(sg_r0 + 0u) * 64u + i0], 64ul);
                    simdgroup_load(mL1, &s_mat64[(sg_r0 + 8u) * 64u + i0], 64ul);
                    simdgroup_load(mR0, &s_tileA[i0 * 16u + 0u], 16ul);
                    simdgroup_load(mR1, &s_tileA[i0 * 16u + 8u], 16ul);
                    simdgroup_multiply_accumulate(accDB[0][0], mL0, mR0, accDB[0][0]);
                    simdgroup_multiply_accumulate(accDB[0][1], mL0, mR1, accDB[0][1]);
                    simdgroup_multiply_accumulate(accDB[1][0], mL1, mR0, accDB[1][0]);
                    simdgroup_multiply_accumulate(accDB[1][1], mL1, mR1, accDB[1][1]);
                }
                simdgroup_store(accDB[0][0], &s_tileB[(sg_r0 + 0u) * 16u + 0u], 16ul);
                simdgroup_store(accDB[0][1], &s_tileB[(sg_r0 + 0u) * 16u + 8u], 16ul);
                simdgroup_store(accDB[1][0], &s_tileB[(sg_r0 + 8u) * 16u + 0u], 16ul);
                simdgroup_store(accDB[1][1], &s_tileB[(sg_r0 + 8u) * 16u + 8u], 16ul);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                    const uint j = idx >> 4u;
                    const uint col = idx & 15u;
                    const uint n = n_blk + col;
                    if (n < uint(D_STATE)) {
                        const ulong bc_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t_chunk + j)) * ulong(ngroups) + ulong(g))
                             * ulong(D_STATE)) + ulong(n);
                        const float db_v = s_tileB[idx];
                        _mamba2_bc_add(&dB_f32[bc_off], db_v, shared_bc);
                        s_tileB[idx] = db_v * io_to_float(B_mat[bc_off]);
                    } else {
                        s_tileB[idx] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (linear_tid < 64u) {
                    float b_db = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint col = 0u; col < 16u; ++col) {
                        b_db += s_tileB[linear_tid * 16u + col];
                    }
                    s_dgamma[linear_tid] -= b_db;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Step E: Finalize gamma_end boundary term + reverse suffix sum for ddt, dA, ddt_bias
            const float sg_end_term =
                simd_sum(local_b_dbs + safe_exp(gamma_end) * local_s0_ds1);
            if (simd_lane == 0u) {
                s_tileS[simd_id] = sg_end_term;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (linear_tid == 0u) {
                s_dgamma[63u] += s_tileS[0] + s_tileS[1] + s_tileS[2] + s_tileS[3];
                float run_dgamma = 0.0f;
                float dA_h = 0.0f;
                float ddtb_h = 0.0f;
                for (int i_s = 63; i_s >= 0; --i_s) {
                    const uint i = uint(i_s);
                    const uint t = t_chunk + i;
                    run_dgamma += s_dgamma[i];
                    if (t >= seq_len) {
                        continue;  // padding: no dt gradient
                    }
                    const float ddt_val = s_ddt[i] + A_h * run_dgamma;
                    dA_h += s_dt[i] * run_dgamma;

                    float raw_val = 0.0f;
                    float sp_val = 0.0f;
                    (void)_mamba2_eval_dt(
                        io_to_float(
                            dt_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)]),
                        dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_val, sp_val);
                    const float dsp = (sp_val >= dt_min && sp_val <= dt_max) ? ddt_val : 0.0f;
                    const float draw = (dt_softplus != 0u)
                        ? (dsp * ((raw_val > 20.0f) ? 1.0f : sigmoid_f32(raw_val)))
                        : dsp;
                    ddt_f32[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)] +=
                        draw;
                    ddtb_h += draw;
                }
                atomic_add_device_f32(&dA_f32[h], dA_h);
                if (has_dt_bias != 0u) {
                    atomic_add_device_f32(&ddt_bias_f32[h], ddtb_h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    threadgroup float* s_sub_ckpt = &s_work[0];
    threadgroup float* s_h_in = &s_work[4096];
    const uint state_elems = uint(MAMBA2_BWD_PTILE) * uint(D_STATE);
    constexpr uint K_PER_LANE = (uint(D_STATE) + 31u) / 32u;

    for (uint h_sub = h_sub0; h_sub < h_sub1; ++h_sub) {
        const uint h = g * heads_per_group + h_sub;
        if (h >= nheads) {
            break;
        }
        const float A_h = A[h];
        const float dt_bias_h = (has_dt_bias != 0u) ? dt_bias[h] : 0.0f;
        float dA_acc = 0.0f;
        float ddt_bias_acc = 0.0f;

        for (uint p_tile = 0u; p_tile < num_ptiles; ++p_tile) {
            const uint p_base = p_tile * uint(MAMBA2_BWD_PTILE);
            const uint p = p_base + lp;
            const bool valid_p = valid_lp && (p < uint(HEAD_DIM));
            const float d_val = valid_p ? _mamba2_read_d(D_ptr, d_mode, h, p) : 0.0f;
            float dD_acc = 0.0f;

            // Load chunk-start forward state S_{c-1} into s_sub_ckpt[0]
            _mamba2_load_ckpt_tile(
                &s_sub_ckpt[0], uint(MAMBA2_BWD_PTILE), b, c, num_chunks, h, nheads,
                p_base, anchor_every, linear_tid, tg_threads,
                ckpt_state, ckpt_scales, ckpt_anchors);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float hf[K_PER_LANE];
            float dh[K_PER_LANE];
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < K_PER_LANE; ++k) {
                const uint n = simd_lane + k * 32u;
                hf[k] = (valid_lp && n < uint(D_STATE))
                    ? s_sub_ckpt[lp * uint(D_STATE) + n]
                    : 0.0f;
                if (valid_p && n < uint(D_STATE)) {
                    const ulong dh_off =
                        ((((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(nheads) + ulong(h))
                          * ulong(HEAD_DIM) + ulong(p))
                         * ulong(D_STATE)) + ulong(n);
                    dh[k] = dh_chunk_end[dh_off];
                } else {
                    dh[k] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 1: Step forward 0..56 in SIMD registers (zero barriers) for 8 sub-checkpoints
            if (valid_lp) {
                for (uint i = 0u; i <= 56u; ++i) {
                    if ((i & 7u) == 0u) {
                        const uint seg = i >> 3u;
                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < K_PER_LANE; ++k) {
                            const uint n = simd_lane + k * 32u;
                            if (n < uint(D_STATE)) {
                                s_sub_ckpt[seg * state_elems + lp * uint(D_STATE) + n] = hf[k];
                            }
                        }
                        if (i == 56u) {
                            break;
                        }
                    }
                    const uint t = t_chunk + i;
                    if (t >= seq_len) {
                        continue;
                    }
#if HAS_VARLEN
                    const int sid = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
                    const int prev_sid = (t > 0u)
                        ? seq_id[ulong(b) * ulong(t_pad) + ulong(t - 1u)]
                        : -1;
                    if (sid < 0) {
                        continue;
                    }
                    if (sid != prev_sid) {
                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < K_PER_LANE; ++k) {
                            hf[k] = 0.0f;
                        }
                        if (has_init_state != 0u && per_batch_state == 0u &&
                            uint(sid) < state_batch && valid_p) {
                            const ulong st_base =
                                (((ulong(uint(sid)) * ulong(nheads) + ulong(h))
                                  * ulong(HEAD_DIM) + ulong(p))
                                 * ulong(D_STATE));
                            #pragma clang loop unroll(full)
                            for (uint k = 0u; k < K_PER_LANE; ++k) {
                                const uint n = simd_lane + k * 32u;
                                if (n < uint(D_STATE)) {
                                    hf[k] = io_to_float(init_state[st_base + ulong(n)]);
                                }
                            }
                        }
                    }
#endif
                    float raw_tmp = 0.0f;
                    float sp_tmp = 0.0f;
                    const float dt_v = _mamba2_eval_dt(
                        io_to_float(
                            dt_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)]),
                        dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp);
                    const float decay = safe_exp(dt_v * A_h);
                    float xv0 = 0.0f;
                    if (valid_p && simd_lane == 0u) {
                        const ulong x_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                             * ulong(HEAD_DIM)) + ulong(p);
                        xv0 = io_to_float(x[x_off]);
                    }
                    const float x_v = simd_shuffle(xv0, ushort(0));

                    if (valid_p) {
                        const ulong b_base =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(ngroups) + ulong(g))
                             * ulong(D_STATE));
                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < K_PER_LANE; ++k) {
                            const uint n = simd_lane + k * 32u;
                            if (n < uint(D_STATE)) {
                                const float bv = io_to_float(B_mat[b_base + ulong(n)]) * dt_v;
                                hf[k] = fma(x_v, bv, decay * hf[k]);
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 2: Reverse over 8-token segments seg = 7..0 in two 4-token sub-windows
            // so s_sub_ckpt (<= 4096 floats) and s_h_in (<= 2048 floats) never overlap up to D_STATE=512
            for (int seg = 7; seg >= 0; --seg) {
                const uint i_seg = uint(seg) * 8u;
                for (int sub = 1; sub >= 0; --sub) {
                    const uint r_start = uint(sub) * 4u;
                    const uint r_end = r_start + 4u;
                    float cur[K_PER_LANE];
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < K_PER_LANE; ++k) {
                        const uint n = simd_lane + k * 32u;
                        cur[k] = (valid_lp && n < uint(D_STATE))
                            ? s_sub_ckpt[uint(seg) * state_elems + lp * uint(D_STATE) + n]
                            : 0.0f;
                    }

                    if (valid_lp) {
                        for (uint r = 0u; r < r_end; ++r) {
                            const uint t = t_chunk + i_seg + r;
                            if (t < seq_len) {
#if HAS_VARLEN
                                const int sid = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
                                const int prev_sid = (t > 0u)
                                    ? seq_id[ulong(b) * ulong(t_pad) + ulong(t - 1u)]
                                    : -1;
                                if (sid >= 0 && sid != prev_sid) {
                                    #pragma clang loop unroll(full)
                                    for (uint k = 0u; k < K_PER_LANE; ++k) {
                                        cur[k] = 0.0f;
                                    }
                                    if (has_init_state != 0u && per_batch_state == 0u &&
                                        uint(sid) < state_batch && valid_p) {
                                        const ulong st_base =
                                            (((ulong(uint(sid)) * ulong(nheads) + ulong(h))
                                              * ulong(HEAD_DIM) + ulong(p))
                                             * ulong(D_STATE));
                                        #pragma clang loop unroll(full)
                                        for (uint k = 0u; k < K_PER_LANE; ++k) {
                                            const uint n = simd_lane + k * 32u;
                                            if (n < uint(D_STATE)) {
                                                cur[k] = io_to_float(init_state[st_base + ulong(n)]);
                                            }
                                        }
                                    }
                                }
#endif
                            }
                            if (r >= r_start) {
                                const uint r_loc = r - r_start;
                                #pragma clang loop unroll(full)
                                for (uint k = 0u; k < K_PER_LANE; ++k) {
                                    const uint n = simd_lane + k * 32u;
                                    if (n < uint(D_STATE)) {
                                        s_h_in[r_loc * state_elems + lp * uint(D_STATE) + n] = cur[k];
                                    }
                                }
                            }

                            if (t < seq_len) {
#if HAS_VARLEN
                                const int sid = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
                                const bool active_tok = (sid >= 0);
#else
                                const bool active_tok = true;
#endif
                                if (active_tok) {
                                    float raw_tmp = 0.0f;
                                    float sp_tmp = 0.0f;
                                    const float dt_v = _mamba2_eval_dt(
                                        io_to_float(dt_in[
                                            (ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)]),
                                        dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp);
                                    const float decay = safe_exp(dt_v * A_h);
                                    float xv0 = 0.0f;
                                    if (valid_p && simd_lane == 0u) {
                                        const ulong x_off =
                                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                                             * ulong(HEAD_DIM)) + ulong(p);
                                        xv0 = io_to_float(x[x_off]);
                                    }
                                    const float x_v = simd_shuffle(xv0, ushort(0));

                                    if (valid_p) {
                                        const ulong b_base =
                                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(ngroups) + ulong(g))
                                             * ulong(D_STATE));
                                        #pragma clang loop unroll(full)
                                        for (uint k = 0u; k < K_PER_LANE; ++k) {
                                            const uint n = simd_lane + k * 32u;
                                            if (n < uint(D_STATE)) {
                                                const float bv = io_to_float(B_mat[b_base + ulong(n)]) * dt_v;
                                                cur[k] = fma(x_v, bv, decay * cur[k]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    // Reverse step r = r_end - 1 down to r_start
                    for (int r_s = int(r_end) - 1; r_s >= int(r_start); --r_s) {
                        const uint r = uint(r_s);
                        const uint r_loc = r - r_start;
                        const uint t = t_chunk + i_seg + r;
                        if (t >= t_pad) {
                            continue;
                        }
                        if (t >= seq_len) {
                            if (valid_p && simd_lane == 0u) {
                                const ulong x_off =
                                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                                     * ulong(HEAD_DIM)) + ulong(p);
                                dx[x_off] = float_to_io(0.0f);
                                if (has_z != 0u) {
                                    dz[x_off] = float_to_io(0.0f);
                                }
                            }
                            continue;
                        }

#if HAS_VARLEN
                        const int sid = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
                        const int prev_sid = (t > 0u)
                            ? seq_id[ulong(b) * ulong(t_pad) + ulong(t - 1u)]
                            : -1;
                        const int next_sid = ((t + 1u) < seq_len)
                            ? seq_id[ulong(b) * ulong(t_pad) + ulong(t + 1u)]
                            : -1;
                        if (sid < 0) {
                            if (valid_p && simd_lane == 0u) {
                                const ulong x_off =
                                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                                     * ulong(HEAD_DIM)) + ulong(p);
                                dx[x_off] = float_to_io(0.0f);
                                if (has_z != 0u) {
                                    dz[x_off] = float_to_io(0.0f);
                                }
                            }
                            #pragma clang loop unroll(full)
                            for (uint k = 0u; k < K_PER_LANE; ++k) {
                                dh[k] = 0.0f;
                            }
                            continue;
                        }
                        if (sid != next_sid) {
                            #pragma clang loop unroll(full)
                            for (uint k = 0u; k < K_PER_LANE; ++k) {
                                dh[k] = 0.0f;
                            }
                            if (return_final_state != 0u && valid_p) {
                                const bool read_b = (per_batch_state != 0u) && ((t + 1u) == seq_len);
                                const bool read_s = (per_batch_state == 0u) && (uint(sid) < state_batch);
                                if (read_b || read_s) {
                                    const uint src_slot = read_b ? b : uint(sid);
                                    const ulong fst_base =
                                        (((ulong(src_slot) * ulong(nheads) + ulong(h))
                                          * ulong(HEAD_DIM) + ulong(p))
                                         * ulong(D_STATE));
                                    #pragma clang loop unroll(full)
                                    for (uint k = 0u; k < K_PER_LANE; ++k) {
                                        const uint n = simd_lane + k * 32u;
                                        if (n < uint(D_STATE)) {
                                            dh[k] = io_to_float(dfinal_state[fst_base + ulong(n)]);
                                        }
                                    }
                                }
                            }
                        }
#endif

                        float raw_val = 0.0f;
                        float sp_val = 0.0f;
                        const float dt_v = _mamba2_eval_dt(
                            io_to_float(
                                dt_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)]),
                            dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_val, sp_val);
                        const float decay = safe_exp(dt_v * A_h);
                        const ulong bc_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(ngroups) + ulong(g))
                             * ulong(D_STATE));
                        const ulong x_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h))
                             * ulong(HEAD_DIM)) + ulong(p);

                        float xv0 = 0.0f;
                        float dy_out0 = 0.0f;
                        float zv0 = 0.0f;
                        if (valid_p && simd_lane == 0u) {
                            xv0 = io_to_float(x[x_off]);
                            dy_out0 = io_to_float(dout[x_off]);
                            if (has_z != 0u) {
                                zv0 = io_to_float(z_in[x_off]);
                            }
                        }
                        const float x_v = simd_shuffle(xv0, ushort(0));
                        const float dy_out = simd_shuffle(dy_out0, ushort(0));
                        const float z_v = simd_shuffle(zv0, ushort(0));

                        float b_reg[K_PER_LANE];
                        float c_reg[K_PER_LANE];
                        float h_in_reg[K_PER_LANE];
                        float h_t[K_PER_LANE];
                        float partial_hc = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < K_PER_LANE; ++k) {
                            const uint n = simd_lane + k * 32u;
                            if (valid_p && n < uint(D_STATE)) {
                                b_reg[k] = io_to_float(B_mat[bc_off + ulong(n)]);
                                c_reg[k] = io_to_float(C_mat[bc_off + ulong(n)]);
                                h_in_reg[k] = s_h_in[r_loc * state_elems + lp * uint(D_STATE) + n];
                                h_t[k] = fma(x_v * dt_v, b_reg[k], decay * h_in_reg[k]);
                                partial_hc = fma(h_t[k], c_reg[k], partial_hc);
                            } else {
                                b_reg[k] = 0.0f;
                                c_reg[k] = 0.0f;
                                h_in_reg[k] = 0.0f;
                                h_t[k] = 0.0f;
                            }
                        }

                        float dy_v = dy_out;
                        if (has_z != 0u) {
                            const float y_pre = d_val * x_v + simd_sum(partial_hc);
                            if (valid_p && simd_lane == 0u) {
                                dz[x_off] = float_to_io(silu_bwd_f32(z_v, dy_out * y_pre));
                            }
                            dy_v = dy_out * silu_f32(z_v);
                        }

                        if (valid_p && simd_lane == 0u) {
                            dD_acc = fma(dy_v, x_v, dD_acc);
                        }

                        float partial_dhb = 0.0f;
                        float local_da = 0.0f;
                        float local_ddt_u = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < K_PER_LANE; ++k) {
                            const uint n = simd_lane + k * 32u;
                            if (valid_lp && n < uint(D_STATE)) {
                                const float dc_val = valid_p ? (dy_v * h_t[k]) : 0.0f;
                                s_red[lp * uint(D_STATE) + n] = dc_val;
                                if (valid_p) {
                                    dh[k] = fma(dy_v, c_reg[k], dh[k]);
                                    s_red[(uint(MAMBA2_BWD_PTILE) + lp) * uint(D_STATE) + n] =
                                        (dt_v * x_v) * dh[k];
                                    partial_dhb = fma(dh[k], b_reg[k], partial_dhb);
                                    local_da = fma(dh[k], decay * h_in_reg[k], local_da);
                                    local_ddt_u = fma(dh[k], x_v * b_reg[k], local_ddt_u);
                                } else {
                                    dh[k] = 0.0f;
                                    s_red[(uint(MAMBA2_BWD_PTILE) + lp) * uint(D_STATE) + n] = 0.0f;
                                }
                            }
                        }

                        const float dot_dhb = simd_sum(partial_dhb);
                        if (valid_p && simd_lane == 0u) {
                            dx[x_off] = float_to_io(fma(dt_v, dot_dhb, d_val * dy_v));
                        }

                        const float sg_da = simd_sum(local_da);
                        const float sg_ddt_u = simd_sum(local_ddt_u);
                        if (valid_lp && simd_lane == 0u) {
                            s_vec_p[lp] = valid_p ? sg_da : 0.0f;
                            s_vec_p[8u + lp] = valid_p ? sg_ddt_u : 0.0f;
                        }

                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < K_PER_LANE; ++k) {
                            dh[k] *= decay;
                        }
#if HAS_VARLEN
                        if (sid != prev_sid) {
                            #pragma clang loop unroll(full)
                            for (uint k = 0u; k < K_PER_LANE; ++k) {
                                dh[k] = 0.0f;
                            }
                        }
#endif
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        // Sole owner of (b, c, g) unless the group's heads are split (shared_bc).
                        for (uint idx = linear_tid; idx < 2u * uint(D_STATE); idx += tg_threads) {
                            if (idx < uint(D_STATE)) {
                                float dc_sum = 0.0f;
                                for (uint r_lp = 0u; r_lp < uint(MAMBA2_BWD_PTILE); ++r_lp) {
                                    dc_sum += s_red[r_lp * uint(D_STATE) + idx];
                                }
                                _mamba2_bc_add(&dC_f32[bc_off + ulong(idx)], dc_sum, shared_bc);
                            } else {
                                const uint n = idx - uint(D_STATE);
                                float db_sum = 0.0f;
                                for (uint r_lp = 0u; r_lp < uint(MAMBA2_BWD_PTILE); ++r_lp) {
                                    db_sum += s_red[(uint(MAMBA2_BWD_PTILE) + r_lp) * uint(D_STATE) + n];
                                }
                                _mamba2_bc_add(&dB_f32[bc_off + ulong(n)], db_sum, shared_bc);
                            }
                        }

                        if (linear_tid == 0u) {
                            float sum_da = 0.0f;
                            float sum_ddt_u = 0.0f;
                            for (uint r_lp = 0u; r_lp < uint(MAMBA2_BWD_PTILE); ++r_lp) {
                                sum_da += s_vec_p[r_lp];
                                sum_ddt_u += s_vec_p[8u + r_lp];
                            }
                            const float ddt_val = sum_ddt_u + A_h * sum_da;
                            dA_acc += dt_v * sum_da;

                            const float dsp = (sp_val >= dt_min && sp_val <= dt_max) ? ddt_val : 0.0f;
                            const float draw = (dt_softplus != 0u)
                                ? (dsp * ((raw_val > 20.0f) ? 1.0f : sigmoid_f32(raw_val)))
                                : dsp;
                            ddt_f32[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(nheads) + ulong(h)] +=
                                draw;
                            ddt_bias_acc += draw;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (valid_p && simd_lane == 0u) {
                if (d_mode == 1u) {
                    atomic_add_device_f32(&dD_f32[h], dD_acc);
                } else if (d_mode == 2u) {
                    atomic_add_device_f32(&dD_f32[ulong(h) * ulong(HEAD_DIM) + ulong(p)], dD_acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (linear_tid == 0u) {
            atomic_add_device_f32(&dA_f32[h], dA_acc);
            if (has_dt_bias != 0u) {
                atomic_add_device_f32(&ddt_bias_f32[h], ddt_bias_acc);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Stage 3 Single-Token Quantized Decode Step (mamba2_quant_decode_step_impl)
//    Fuses group-64 uint4_asym_g64 / int8_sym_g64 GEMV (u_in -> x) into L = 1 step.
//    params[15] = d_in (must be divisible by 64).
// -----------------------------------------------------------------------------

template <typename UPtr, typename QWPtr, typename WScPtr, typename WZPtr>
inline float _mamba2_quant_dot_row(
    UPtr u_in,
    QWPtr qweight,
    WScPtr w_scales,
    WZPtr w_zeros,
    uint b,
    uint d_in,
    uint groups_in,
    uint row_idx,
    uint lane)
{
    float acc = 0.0f;
    for (uint g_in = 0u; g_in < groups_in; ++g_in) {
        const ulong grp_idx = ulong(row_idx) * ulong(groups_in) + ulong(g_in);
        const float2 w_pair = decode_uint4_asym_g64(
            &qweight[grp_idx * 32ul], &w_scales[grp_idx], &w_zeros[grp_idx], lane);
        const ulong u_base = ulong(b) * ulong(d_in) + ulong(g_in * 64u + 2u * lane);
        const float u0 = io_to_float(u_in[u_base]);
        const float u1 = io_to_float(u_in[u_base + 1ul]);
        acc = fma(w_pair.x, u0, fma(w_pair.y, u1, acc));
    }
    return simd_sum(acc);
}

template <
    typename UPtr,
    typename QWPtr,
    typename WScPtr,
    typename WZPtr,
    typename DtPtr,
    typename APtr,
    typename BMatPtr,
    typename CMatPtr,
    typename StPtr,
    typename DPtr,
    typename ZPtr,
    typename DtBiasPtr,
    typename ParamsPtr>
inline void mamba2_quant_decode_step_impl(
    UPtr u_in,
    QWPtr qweight,
    WScPtr w_scales,
    WZPtr w_zeros,
    DtPtr dt_in,
    APtr A,
    BMatPtr B_mat,
    CMatPtr C_mat,
    StPtr state_in,
    DPtr D_ptr,
    ZPtr z_in,
    DtBiasPtr dt_bias,
    ParamsPtr params,
    device IOStorageT* out,
    device IOStorageT* next_state,
    uint3 tgid,
    uint3 tid,
    threadgroup float* s_bc_dt)
{
    const uint batch = params[0];
    const uint nheads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const uint d_mode = params[6];
    const uint has_z = params[7];
    const uint has_dt_bias = params[8];
    const uint dt_softplus = params[9];
    const float dt_min = as_type<float>(params[10]);
    const float dt_max = as_type<float>(params[11]);
    const uint fused_bc_dt = params[12];
    const uint d_in = params[15];

    const uint lane = tid.x;
    const uint warp = tid.y;
    const uint h = tgid.y;
    const uint b = tgid.z;

    if (b >= batch || h >= nheads) {
        return;
    }

    const uint groups_in = d_in / 64u;
    const uint ngroups = nheads / heads_per_group;
    const uint g = h / heads_per_group;
    const float dt_bias_h = (has_dt_bias != 0u) ? dt_bias[h] : 0.0f;

    if (fused_bc_dt != 0u) {
        const uint hp_rows = nheads * uint(HEAD_DIM);
        const uint gn_rows = ngroups * uint(D_STATE);
        if (warp == 0u) {
            const float dt_raw = _mamba2_quant_dot_row(
                u_in, qweight, w_scales, w_zeros, b, d_in, groups_in,
                hp_rows + 2u * gn_rows + h, lane);
            float raw_tmp = 0.0f;
            float sp_tmp = 0.0f;
            const float dt_eval = _mamba2_eval_dt(
                dt_raw, dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp);
            if (lane == 0u) {
                s_bc_dt[2u * uint(D_STATE)] = dt_eval;
            }
        }
        for (uint idx = warp; idx < 2u * uint(D_STATE); idx += 8u) {
            const uint row_idx = (idx < uint(D_STATE))
                ? (hp_rows + g * uint(D_STATE) + idx)
                : (hp_rows + gn_rows + g * uint(D_STATE) + (idx - uint(D_STATE)));
            const float bc_val = _mamba2_quant_dot_row(
                u_in, qweight, w_scales, w_zeros, b, d_in, groups_in, row_idx, lane);
            if (lane == 0u) {
                s_bc_dt[idx] = bc_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float dt_v = s_bc_dt[2u * uint(D_STATE)];
        const float decay = safe_exp(dt_v * A[h]);

        for (uint p = warp; p < uint(HEAD_DIM); p += 8u) {
            const float x_v = _mamba2_quant_dot_row(
                u_in, qweight, w_scales, w_zeros, b, d_in, groups_in,
                h * uint(HEAD_DIM) + p, lane);
            const ulong x_off = (ulong(b) * ulong(nheads) + ulong(h)) * ulong(HEAD_DIM) + ulong(p);
            const ulong st_base = x_off * ulong(D_STATE);

            float partial_y = 0.0f;
            for (uint n = lane; n < uint(D_STATE); n += 32u) {
                const float h_prev = io_to_float(state_in[st_base + ulong(n)]);
                const float b_n = s_bc_dt[n];
                const float c_n = s_bc_dt[uint(D_STATE) + n];
                const float h_new = fma(dt_v * x_v, b_n, decay * h_prev);
                next_state[st_base + ulong(n)] = float_to_io(h_new);
                partial_y = fma(h_new, c_n, partial_y);
            }

            const float dot_hc = simd_sum(partial_y);
            if (lane == 0u) {
                float y_v = dot_hc + _mamba2_read_d(D_ptr, d_mode, h, p) * x_v;
                if (has_z != 0u) {
                    y_v *= silu_f32(io_to_float(z_in[x_off]));
                }
                out[x_off] = float_to_io(y_v);
            }
        }
        return;
    }

    const uint p = tgid.x * 8u + warp;
    if (p >= uint(HEAD_DIM)) {
        return;
    }

    const float x_v = _mamba2_quant_dot_row(
        u_in, qweight, w_scales, w_zeros, b, d_in, groups_in,
        h * uint(HEAD_DIM) + p, lane);

    float raw_tmp = 0.0f;
    float sp_tmp = 0.0f;
    const float dt_v = _mamba2_eval_dt(
        io_to_float(dt_in[ulong(b) * ulong(nheads) + ulong(h)]),
        dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp);
    const float decay = safe_exp(dt_v * A[h]);

    const ulong x_off = (ulong(b) * ulong(nheads) + ulong(h)) * ulong(HEAD_DIM) + ulong(p);
    const ulong bc_base = (ulong(b) * ulong(ngroups) + ulong(g)) * ulong(D_STATE);
    const ulong st_base = x_off * ulong(D_STATE);

    float partial_y = 0.0f;
    for (uint n = lane; n < uint(D_STATE); n += 32u) {
        const float h_prev = io_to_float(state_in[st_base + ulong(n)]);
        const float b_n = io_to_float(B_mat[bc_base + ulong(n)]);
        const float c_n = io_to_float(C_mat[bc_base + ulong(n)]);
        const float h_new = fma(dt_v * x_v, b_n, decay * h_prev);
        next_state[st_base + ulong(n)] = float_to_io(h_new);
        partial_y = fma(h_new, c_n, partial_y);
    }

    const float dot_hc = simd_sum(partial_y);
    if (lane == 0u) {
        float y_v = dot_hc + _mamba2_read_d(D_ptr, d_mode, h, p) * x_v;
        if (has_z != 0u) {
            y_v *= silu_f32(io_to_float(z_in[x_off]));
        }
        out[x_off] = float_to_io(y_v);
    }
}

// -----------------------------------------------------------------------------
// 6. Fused Block Decode Step (mamba2_block_decode_step_impl, L = 1)
//    One dispatch for the kernel part of a Mamba-2 block decode step:
//      causal-conv update over [x | B | C]  ->  SSD state update  ->  y  ->  SiLU(z) gate.
//    zxbcdt:     (B, 2 * Dm + 2 * G * N + H)   laid out [z | x | B | C | dt], Dm = H * HEAD_DIM
//    conv_state: (B, Dm + 2 * G * N, KW - 1)   conv_weight: (Dm + 2 * G * N, KW)
//    state:      (B, H, P, N)
//    -> out: (B, Dm), next_conv: (B, Dm + 2 * G * N, KW - 1), next_state: (B, H, P, N)
//    Launch: threadgroup_size = (32, 8, 1), threadgroups = (ceil_div(HEAD_DIM, 8), nheads, batch)
//    Row 0 of each threadgroup evaluates the convolved B / C of its group and the head's
//    dt / decay once into threadgroup memory (2 * D_STATE + 2 floats); every thread then
//    reads them from there.
//    Parameter slots that differ from the table at the top of this file:
//      [1] = conv_width (2..4), [2] = has_conv_bias, [3] = conv_activation (1 = SiLU)
//      [7] = apply the SiLU(z) gate to the output
//    Offsets are 32-bit here (64-bit index math is measurably slower on the GPU for a
//    kernel this small); the dispatchers route B * Dm * N >= 2^32 to the reference path.
// -----------------------------------------------------------------------------

template <
    typename ZxPtr,
    typename CStPtr,
    typename CWPtr,
    typename CBPtr,
    typename APtr,
    typename StPtr,
    typename DPtr,
    typename DtBiasPtr,
    typename ParamsPtr>
inline void mamba2_block_decode_step_impl(
    ZxPtr zxbcdt,
    CStPtr conv_state,
    CWPtr conv_weight,
    CBPtr conv_bias,
    APtr A,
    StPtr state_in,
    DPtr D_ptr,
    DtBiasPtr dt_bias,
    ParamsPtr params,
    device IOStorageT* out,
    device IOStorageT* next_conv,
    device IOStorageT* next_state,
    uint3 tgid,
    uint3 tid,
    threadgroup float* s_bc)
{
    const uint batch = params[0];
    const uint conv_width = metal::clamp(params[1], 1u, 4u);
    const uint has_conv_bias = params[2];
    const uint conv_act = params[3];
    const uint nheads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const uint d_mode = params[6];
    const uint gate_z = params[7];
    const uint has_dt_bias = params[8];
    const uint dt_softplus = params[9];
    const float dt_min = as_type<float>(params[10]);
    const float dt_max = as_type<float>(params[11]);

    const uint lane = tid.x;
    const uint row = tid.y;
    const uint p = tgid.x * 8u + row;
    const uint h = tgid.y;
    const uint b = tgid.z;
    const bool live = (b < batch) && (h < nheads);

    const uint ngroups = nheads / heads_per_group;
    const uint g = h / heads_per_group;
    const uint d_inner = nheads * uint(HEAD_DIM);
    const uint bc_width = ngroups * uint(D_STATE);
    const uint conv_ch = d_inner + 2u * bc_width;
    const uint state_len = conv_width - 1u;
    const uint zx_row = b * (d_inner + conv_ch + nheads);
    const uint cs_row = b * conv_ch;

    if (live && row == 0u) {
        // One threadgroup per group advances the conv state of the shared B / C channels.
        const bool owner = (tgid.x == 0u) && (h == g * heads_per_group);
        for (uint n = lane; n < uint(D_STATE); n += 32u) {
            for (uint q = 0u; q < 2u; ++q) {
                const uint ch = d_inner + q * bc_width + g * uint(D_STATE) + n;
                s_bc[q * uint(D_STATE) + n] = block_conv_step_tap(
                    conv_state, conv_weight, conv_bias, zxbcdt, next_conv,
                    (cs_row + ch) * state_len, ch * conv_width,
                    zx_row + d_inner + ch, ch, state_len, has_conv_bias, conv_act, owner);
            }
        }
    }
    if (live && row == 0u && lane == 0u) {
        // dt and the decay are per head: evaluate them once per threadgroup.
        const float dt_bias_h = (has_dt_bias != 0u) ? dt_bias[h] : 0.0f;
        float raw_tmp = 0.0f;
        float sp_tmp = 0.0f;
        const float dt_h = _mamba2_eval_dt(
            io_to_float(zxbcdt[zx_row + d_inner + conv_ch + h]),
            dt_bias_h, has_dt_bias, dt_softplus, dt_min, dt_max, raw_tmp, sp_tmp);
        s_bc[2u * uint(D_STATE)] = dt_h;
        s_bc[2u * uint(D_STATE) + 1u] = safe_exp(dt_h * A[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!live || p >= uint(HEAD_DIM)) {
        return;
    }

    const uint c = h * uint(HEAD_DIM) + p;
    float x_v = 0.0f;
    if (lane == 0u) {
        x_v = block_conv_step_tap(
            conv_state, conv_weight, conv_bias, zxbcdt, next_conv,
            (cs_row + c) * state_len, c * conv_width,
            zx_row + d_inner + c, c, state_len, has_conv_bias, conv_act, true);
    }
    x_v = simd_broadcast_first(x_v);

    const float dt_v = s_bc[2u * uint(D_STATE)];
    const float decay = s_bc[2u * uint(D_STATE) + 1u];
    const float dtx = dt_v * x_v;
    const uint st_base = (b * d_inner + c) * uint(D_STATE);

    float partial_y = 0.0f;
    for (uint n = lane; n < uint(D_STATE); n += 32u) {
        const float h_prev = io_to_float(state_in[st_base + n]);
        const float h_new = fma(dtx, s_bc[n], decay * h_prev);
        next_state[st_base + n] = float_to_io(h_new);
        partial_y = fma(h_new, s_bc[uint(D_STATE) + n], partial_y);
    }

    const float dot_hc = simd_sum(partial_y);
    if (lane == 0u) {
        float d_v = 0.0f;
        if (d_mode == 1u) {
            d_v = D_ptr[h];
        } else if (d_mode == 2u) {
            d_v = D_ptr[c];
        }
        float y_v = fma(d_v, x_v, dot_hc);
        if (gate_z != 0u) {
            y_v *= silu_f32(io_to_float(zxbcdt[zx_row + c]));
        }
        out[b * d_inner + c] = float_to_io(y_v);
    }
}

// -----------------------------------------------------------------------------
// MLX Body Helper Macros (METAL_SSM_TORCH_KERNEL == 0)
// -----------------------------------------------------------------------------

#define METAL_SSM_MLX_MAMBA2_INTER_CHUNK_FWD_CALL(x, dt_in, A, B_mat, C_mat, D_ptr, z_in, dt_bias, init_state, y_diag, seq_id, chunk_has_boundary, params, out, final_state, ckpt_state, ckpt_scales, ckpt_anchors) \
    threadgroup float _ma_s_state[B_OUT * D_STATE]; \
    threadgroup float _ma_s_bc[2 * D_STATE]; \
    threadgroup float _ma_s_dt_gamma[128]; \
    mamba2_inter_chunk_scan_fwd_impl( \
        MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A), \
        MA_IO_CONST_PTR(B_mat), MA_IO_CONST_PTR(C_mat), MA_CONST_PTR(float, D_ptr), \
        MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias), MA_IO_CONST_PTR(init_state), \
        MA_CONST_PTR(float, y_diag), MA_CONST_PTR(int, seq_id), \
        MA_CONST_PTR(uchar, chunk_has_boundary), MA_CONST_PTR(uint, params), \
        MA_IO_PTR(out), MA_IO_PTR(final_state), (device void*)(ckpt_state), \
        (device half*)(ckpt_scales), (device float*)(ckpt_anchors), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, \
        _ma_s_state, _ma_s_bc, _ma_s_dt_gamma)

#define METAL_SSM_MLX_MAMBA2_FUSED_CHUNK_FWD_CALL(x, dt_in, A, B_mat, C_mat, D_ptr, z_in, dt_bias, init_state, seq_id, chunk_has_boundary, params, out, final_state, ckpt_state, ckpt_scales, ckpt_anchors) \
    threadgroup float _ma_s_state[MAMBA2_FUSED_BOUT * D_STATE]; \
    threadgroup float _ma_s_cb_scores[1024]; \
    threadgroup float _ma_s_x_sub[1024]; \
    threadgroup float _ma_s_bc[2 * D_STATE]; \
    threadgroup float _ma_s_dt_gamma[128]; \
    threadgroup float _ma_s_bounce[256]; \
    mamba2_fused_chunk_fwd_impl( \
        MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A), \
        MA_IO_CONST_PTR(B_mat), MA_IO_CONST_PTR(C_mat), MA_CONST_PTR(float, D_ptr), \
        MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias), MA_IO_CONST_PTR(init_state), \
        MA_CONST_PTR(int, seq_id), MA_CONST_PTR(uchar, chunk_has_boundary), \
        MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(final_state), \
        (device void*)(ckpt_state), (device half*)(ckpt_scales), (device float*)(ckpt_anchors), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, \
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup, \
        _ma_s_state, _ma_s_cb_scores, _ma_s_x_sub, _ma_s_bc, _ma_s_dt_gamma, _ma_s_bounce)

#define METAL_SSM_MLX_MAMBA2_DECODE_STEP_CALL(x, dt_in, A, B_mat, C_mat, state_in, D_ptr, z_in, dt_bias, params, out, next_state) \
    mamba2_decode_step_impl( \
        MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A), \
        MA_IO_CONST_PTR(B_mat), MA_IO_CONST_PTR(C_mat), MA_IO_CONST_PTR(state_in), \
        MA_CONST_PTR(float, D_ptr), MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias), \
        MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(next_state), \
        threadgroup_position_in_grid, thread_position_in_threadgroup)

#define METAL_SSM_MLX_MAMBA2_BWD_DH_SCAN_CALL(dt_in, A, C_mat, z_in, dt_bias, dout, dfinal_state, seq_id, chunk_has_boundary, params, dh_chunk_end, dinit_state_f32) \
    mamba2_bwd_dh_scan_impl( \
        MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A), MA_IO_CONST_PTR(C_mat), \
        MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias), MA_IO_CONST_PTR(dout), \
        MA_IO_CONST_PTR(dfinal_state), MA_CONST_PTR(int, seq_id), \
        MA_CONST_PTR(uchar, chunk_has_boundary), MA_CONST_PTR(uint, params), \
        (device float*)(dh_chunk_end), (device float*)(dinit_state_f32), \
        threadgroup_position_in_grid, thread_index_in_simdgroup, simdgroup_index_in_threadgroup)

#define METAL_SSM_MLX_MAMBA2_RECOMPUTE_BWD_CALL(x, dt_in, A, B_mat, C_mat, D_ptr, z_in, dt_bias, init_state, dout, dfinal_state, ckpt_state, ckpt_scales, ckpt_anchors, dh_chunk_end, seq_id, chunk_has_boundary, params, dx, ddt_f32, dA_f32, dB_f32, dC_f32, dD_f32, dz, ddt_bias_f32) \
    threadgroup float _ma_s_work[MAMBA2_BWD_WORK_FLOATS]; \
    threadgroup float _ma_s_vec_p[256]; \
    threadgroup float _ma_s_red[MAMBA2_BWD_RED_FLOATS]; \
    mamba2_recompute_bwd_impl( \
        MA_IO_CONST_PTR(x), MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A), \
        MA_IO_CONST_PTR(B_mat), MA_IO_CONST_PTR(C_mat), MA_CONST_PTR(float, D_ptr), \
        MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias), MA_IO_CONST_PTR(init_state), \
        MA_IO_CONST_PTR(dout), MA_IO_CONST_PTR(dfinal_state), \
        MA_CONST_PTR(void, ckpt_state), MA_CONST_PTR(half, ckpt_scales), \
        MA_CONST_PTR(float, ckpt_anchors), MA_CONST_PTR(float, dh_chunk_end), \
        MA_CONST_PTR(int, seq_id), MA_CONST_PTR(uchar, chunk_has_boundary), \
        MA_CONST_PTR(uint, params), \
        MA_IO_PTR(dx), (device float*)(ddt_f32), (device float*)(dA_f32), \
        (device float*)(dB_f32), (device float*)(dC_f32), (device float*)(dD_f32), \
        MA_IO_PTR(dz), (device float*)(ddt_bias_f32), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, \
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup, \
        _ma_s_work, _ma_s_vec_p, _ma_s_red)

#define METAL_SSM_MLX_MAMBA2_QUANT_DECODE_STEP_CALL(u_in, qweight, w_scales, w_zeros, dt_in, A, B_mat, C_mat, state_in, D_ptr, z_in, dt_bias, params, out, next_state) \
    threadgroup float _ma_s_bc_dt[2 * D_STATE + 4]; \
    mamba2_quant_decode_step_impl( \
        MA_IO_CONST_PTR(u_in), MA_CONST_PTR(uchar, qweight), MA_CONST_PTR(half, w_scales), \
        MA_CONST_PTR(half, w_zeros), MA_IO_CONST_PTR(dt_in), MA_CONST_PTR(float, A), \
        MA_IO_CONST_PTR(B_mat), MA_IO_CONST_PTR(C_mat), MA_IO_CONST_PTR(state_in), \
        MA_CONST_PTR(float, D_ptr), MA_IO_CONST_PTR(z_in), MA_CONST_PTR(float, dt_bias), \
        MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(next_state), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, _ma_s_bc_dt)

#define METAL_SSM_MLX_MAMBA2_BLOCK_DECODE_STEP_CALL(zxbcdt, conv_state, conv_weight, conv_bias, A, state_in, D_ptr, dt_bias, params, out, next_conv, next_state) \
    threadgroup float _ma_s_blk_bc[2 * D_STATE + 2]; \
    mamba2_block_decode_step_impl( \
        MA_IO_CONST_PTR(zxbcdt), MA_IO_CONST_PTR(conv_state), MA_IO_CONST_PTR(conv_weight), \
        MA_IO_CONST_PTR(conv_bias), MA_CONST_PTR(float, A), MA_IO_CONST_PTR(state_in), \
        MA_CONST_PTR(float, D_ptr), MA_CONST_PTR(float, dt_bias), MA_CONST_PTR(uint, params), \
        MA_IO_PTR(out), MA_IO_PTR(next_conv), MA_IO_PTR(next_state), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, _ma_s_blk_bc)

// -----------------------------------------------------------------------------
// PyTorch MPS Kernel Entry Wrappers (METAL_SSM_TORCH_KERNEL == 1)
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void mamba2_inter_chunk_scan_fwd(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* dt_in [[buffer(1)]],
    const device float* A [[buffer(2)]],
    const device IOStorageT* B_mat [[buffer(3)]],
    const device IOStorageT* C_mat [[buffer(4)]],
    const device float* D_ptr [[buffer(5)]],
    const device IOStorageT* z_in [[buffer(6)]],
    const device float* dt_bias [[buffer(7)]],
    const device IOStorageT* init_state [[buffer(8)]],
    const device float* y_diag [[buffer(9)]],
    const device int* seq_id [[buffer(10)]],
    const device uchar* chunk_has_boundary [[buffer(11)]],
    const device uint* params [[buffer(12)]],
    device IOStorageT* out [[buffer(13)]],
    device IOStorageT* final_state [[buffer(14)]],
    device uchar* ckpt_state [[buffer(15)]],
    device half* ckpt_scales [[buffer(16)]],
    device float* ckpt_anchors [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float s_state[B_OUT * D_STATE];
    threadgroup float s_bc[2 * D_STATE];
    threadgroup float s_dt_gamma[128];
    mamba2_inter_chunk_scan_fwd_impl(
        x, dt_in, A, B_mat, C_mat, D_ptr, z_in, dt_bias, init_state, y_diag,
        seq_id, chunk_has_boundary, params, out, final_state,
        reinterpret_cast<device void*>(ckpt_state), ckpt_scales, ckpt_anchors,
        tgid, tid, s_state, s_bc, s_dt_gamma);
}

kernel void mamba2_fused_chunk_fwd(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* dt_in [[buffer(1)]],
    const device float* A [[buffer(2)]],
    const device IOStorageT* B_mat [[buffer(3)]],
    const device IOStorageT* C_mat [[buffer(4)]],
    const device float* D_ptr [[buffer(5)]],
    const device IOStorageT* z_in [[buffer(6)]],
    const device float* dt_bias [[buffer(7)]],
    const device IOStorageT* init_state [[buffer(8)]],
    const device int* seq_id [[buffer(9)]],
    const device uchar* chunk_has_boundary [[buffer(10)]],
    const device uint* params [[buffer(11)]],
    device IOStorageT* out [[buffer(12)]],
    device IOStorageT* final_state [[buffer(13)]],
    device uchar* ckpt_state [[buffer(14)]],
    device half* ckpt_scales [[buffer(15)]],
    device float* ckpt_anchors [[buffer(16)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_state[MAMBA2_FUSED_BOUT * D_STATE];
    threadgroup float s_cb_scores[1024];
    threadgroup float s_x_sub[1024];
    threadgroup float s_bc[2 * D_STATE];
    threadgroup float s_dt_gamma[128];
    threadgroup float s_bounce[256];
    mamba2_fused_chunk_fwd_impl(
        x, dt_in, A, B_mat, C_mat, D_ptr, z_in, dt_bias, init_state,
        seq_id, chunk_has_boundary, params, out, final_state,
        reinterpret_cast<device void*>(ckpt_state), ckpt_scales, ckpt_anchors,
        tgid, tid, simd_lane, simd_id,
        s_state, s_cb_scores, s_x_sub, s_bc, s_dt_gamma, s_bounce);
}

kernel void mamba2_decode_step(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* dt_in [[buffer(1)]],
    const device float* A [[buffer(2)]],
    const device IOStorageT* B_mat [[buffer(3)]],
    const device IOStorageT* C_mat [[buffer(4)]],
    const device IOStorageT* state_in [[buffer(5)]],
    const device float* D_ptr [[buffer(6)]],
    const device IOStorageT* z_in [[buffer(7)]],
    const device float* dt_bias [[buffer(8)]],
    const device uint* params [[buffer(9)]],
    device IOStorageT* out [[buffer(10)]],
    device IOStorageT* next_state [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    mamba2_decode_step_impl(
        x, dt_in, A, B_mat, C_mat, state_in, D_ptr, z_in, dt_bias,
        params, out, next_state, tgid, tid);
}

kernel void mamba2_bwd_dh_scan(
    const device IOStorageT* dt_in [[buffer(0)]],
    const device float* A [[buffer(1)]],
    const device IOStorageT* C_mat [[buffer(2)]],
    const device IOStorageT* z_in [[buffer(3)]],
    const device float* dt_bias [[buffer(4)]],
    const device IOStorageT* dout [[buffer(5)]],
    const device IOStorageT* dfinal_state [[buffer(6)]],
    const device int* seq_id [[buffer(7)]],
    const device uchar* chunk_has_boundary [[buffer(8)]],
    const device uint* params [[buffer(9)]],
    device float* dh_chunk_end [[buffer(10)]],
    device float* dinit_state_f32 [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    mamba2_bwd_dh_scan_impl(
        dt_in, A, C_mat, z_in, dt_bias, dout, dfinal_state,
        seq_id, chunk_has_boundary, params,
        dh_chunk_end, dinit_state_f32,
        tgid, simd_lane, simd_id);
}

kernel void mamba2_recompute_bwd(
    const device IOStorageT* x [[buffer(0)]],
    const device IOStorageT* dt_in [[buffer(1)]],
    const device float* A [[buffer(2)]],
    const device IOStorageT* B_mat [[buffer(3)]],
    const device IOStorageT* C_mat [[buffer(4)]],
    const device float* D_ptr [[buffer(5)]],
    const device IOStorageT* z_in [[buffer(6)]],
    const device float* dt_bias [[buffer(7)]],
    const device IOStorageT* init_state [[buffer(8)]],
    const device IOStorageT* dout [[buffer(9)]],
    const device IOStorageT* dfinal_state [[buffer(10)]],
    const device uchar* ckpt_state [[buffer(11)]],
    const device half* ckpt_scales [[buffer(12)]],
    const device float* ckpt_anchors [[buffer(13)]],
    const device float* dh_chunk_end [[buffer(14)]],
    const device int* seq_id [[buffer(15)]],
    const device uchar* chunk_has_boundary [[buffer(16)]],
    const device uint* params [[buffer(17)]],
    device IOStorageT* dx [[buffer(18)]],
    device float* ddt_f32 [[buffer(19)]],
    device float* dA_f32 [[buffer(20)]],
    device float* dB_f32 [[buffer(21)]],
    device float* dC_f32 [[buffer(22)]],
    device float* dD_f32 [[buffer(23)]],
    device IOStorageT* dz [[buffer(24)]],
    device float* ddt_bias_f32 [[buffer(25)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_work[MAMBA2_BWD_WORK_FLOATS];
    threadgroup float s_vec_p[256];
    threadgroup float s_red[MAMBA2_BWD_RED_FLOATS];
    mamba2_recompute_bwd_impl(
        x, dt_in, A, B_mat, C_mat, D_ptr, z_in, dt_bias, init_state, dout, dfinal_state,
        reinterpret_cast<const device void*>(ckpt_state), ckpt_scales, ckpt_anchors, dh_chunk_end,
        seq_id, chunk_has_boundary, params,
        dx, ddt_f32, dA_f32, dB_f32, dC_f32, dD_f32, dz, ddt_bias_f32,
        tgid, tid, simd_lane, simd_id,
        s_work, s_vec_p, s_red);
}

kernel void mamba2_quant_decode_step(
    const device IOStorageT* u_in [[buffer(0)]],
    const device uchar* qweight [[buffer(1)]],
    const device half* w_scales [[buffer(2)]],
    const device half* w_zeros [[buffer(3)]],
    const device IOStorageT* dt_in [[buffer(4)]],
    const device float* A [[buffer(5)]],
    const device IOStorageT* B_mat [[buffer(6)]],
    const device IOStorageT* C_mat [[buffer(7)]],
    const device IOStorageT* state_in [[buffer(8)]],
    const device float* D_ptr [[buffer(9)]],
    const device IOStorageT* z_in [[buffer(10)]],
    const device float* dt_bias [[buffer(11)]],
    const device uint* params [[buffer(12)]],
    device IOStorageT* out [[buffer(13)]],
    device IOStorageT* next_state [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float s_bc_dt[2 * D_STATE + 4];
    mamba2_quant_decode_step_impl(
        u_in, qweight, w_scales, w_zeros, dt_in, A, B_mat, C_mat, state_in,
        D_ptr, z_in, dt_bias, params, out, next_state, tgid, tid, s_bc_dt);
}

kernel void mamba2_block_decode_step(
    const device IOStorageT* zxbcdt [[buffer(0)]],
    const device IOStorageT* conv_state [[buffer(1)]],
    const device IOStorageT* conv_weight [[buffer(2)]],
    const device IOStorageT* conv_bias [[buffer(3)]],
    const device float* A [[buffer(4)]],
    const device IOStorageT* state_in [[buffer(5)]],
    const device float* D_ptr [[buffer(6)]],
    const device float* dt_bias [[buffer(7)]],
    const device uint* params [[buffer(8)]],
    device IOStorageT* out [[buffer(9)]],
    device IOStorageT* next_conv [[buffer(10)]],
    device IOStorageT* next_state [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float s_bc[2 * D_STATE + 2];
    mamba2_block_decode_step_impl(
        zxbcdt, conv_state, conv_weight, conv_bias, A, state_in, D_ptr, dt_bias,
        params, out, next_conv, next_state, tgid, tid, s_bc);
}

#endif  // METAL_SSM_TORCH_KERNEL
