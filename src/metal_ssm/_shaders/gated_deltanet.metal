#include "common/traits.h"
#include "common/state_codec.h"

// =============================================================================
// gated_deltanet.metal
//   Gated DeltaNet compute kernels (K = D_STATE = head_k_dim, V = HEAD_DIM = head_v_dim):
//     1) deltanet_wy_solve_fwd      (16 KB SRAM; fp32 64x64 WY forward substitution)
//     2) deltanet_inter_chunk_fwd   (<= 12 KB SRAM; hybrid inter-chunk delta scan)
//     3) deltanet_fused_chunk_fwd   (<= 24 KB SRAM; simdgroup_matrix intra+inter scan)
//     4) deltanet_decode_step       (L = 1 exact e^{g_t} state readout + update)
//     5) deltanet_recompute_bwd     (<= 24 KB SRAM; reverse-chunk state-recompute bwd)
//     6) deltanet_quant_decode_step (L = 1 group-64 uint4 GEMV + delta step)
//     7) deltanet_block_decode_step (L = 1 conv update over [q | k | v] + delta step)
//
// Exact Gated DeltaNet equations:
//   Single-step:
//     S_t = exp(g_t) * S_{t-1} + beta_t * k_t * (v_t - exp(g_t) * S_{t-1}^T * k_t)^T
//     out_t = S_t^T * (scale * q_t)
//   Chunked WY representation (64-token chunk c, gamma_i = sum_{r=0}^i g_r <= 0):
//     A_{i, j} = beta_i * (k_i^T * k_j) * exp(gamma_i - gamma_j)  for i > j (0 else)
//     (I + A) * W_c = diag(beta * exp(gamma)) * K_c
//     (I + A) * U_c = diag(beta) * V_c
//     v_new_c = U_c - W_c * S_{c-1}
//     S_c = exp(gamma_63) * S_{c-1} + (K_c * exp(gamma_63 - gamma))^T * v_new_c
//
// Parameter buffer `params` (12 uint32s):
//   [0]  = batch              (B)
//   [1]  = seq_len            (unpadded L / total_tokens)
//   [2]  = t_pad              (num_chunks * 64; 1 for decode)
//   [3]  = num_chunks         (t_pad / 64)
//   [4]  = num_v_heads        (H_v)
//   [5]  = heads_per_group    (H_v / H_k)
//   [6]  = scale_bits         (as_type<float>(params[6]), default K^-0.5)
//   [7]  = use_qk_l2norm      (0 = pre-normalized / off, 1 = L2-normalize q, k in kernel)
//   [8]  = has_init_state     (0 or 1)
//   [9]  = return_final_state (0 or 1)
//   [10] = anchor_every       (e.g. 8 for STATE_QUANT_ID == 1)
//   [11] = seed               (Philox seed; or d_in in deltanet_quant_decode_step)
// =============================================================================

#if B_OUT > 32
#define DELTANET_FUSED_BOUT 32
#else
#define DELTANET_FUSED_BOUT B_OUT
#endif

#if D_STATE <= 64
#define DELTANET_BWD_VTILE 8
#elif D_STATE <= 128
#define DELTANET_BWD_VTILE 4
#elif D_STATE <= 256
#define DELTANET_BWD_VTILE 2
#else
#define DELTANET_BWD_VTILE 1
#endif

// Internal checkpoint helpers store transposed tile [V, K] = [HEAD_DIM, D_STATE]
// so group-64 quantization along K = D_STATE aligns for any V; public initial_state
// and final_state keep canonical (B_or_N, H_v, K, V) layout!

inline void _deltanet_save_ckpt_tile(
    threadgroup float* s_state_vk,
    uint v_tile_len,
    uint b,
    uint c,
    uint num_chunks,
    uint h_v,
    uint num_v_heads,
    uint v_base,
    uint anchor_every,
    uint seed,
    uint linear_tid,
    uint tg_threads,
    device void* ckpt_state_raw,
    device half* ckpt_scales,
    device float* ckpt_anchors)
{
#if STATE_QUANT_ID == 1
    const uint safe_anchor = (anchor_every > 0u) ? anchor_every : 8u;
    if ((c % safe_anchor) == 0u) {
        const uint anchor_idx = c / safe_anchor;
        const uint num_anchors = (num_chunks + safe_anchor - 1u) / safe_anchor;
        const ulong a_head_base =
            (((ulong(b) * ulong(num_anchors) + ulong(anchor_idx)) * ulong(num_v_heads) + ulong(h_v))
             * ulong(HEAD_DIM)) * ulong(D_STATE);
        for (uint idx = linear_tid; idx < v_tile_len * uint(D_STATE); idx += tg_threads) {
            const uint lv = idx / uint(D_STATE);
            const uint m = idx % uint(D_STATE);
            if (v_base + lv < uint(HEAD_DIM)) {
                ckpt_anchors[a_head_base + ulong(v_base + lv) * ulong(D_STATE) + ulong(m)] =
                    s_state_vk[idx];
            }
        }
    } else {
        device char* qdata_ptr = reinterpret_cast<device char*>(ckpt_state_raw);
        const uint groups_per_v = uint(D_STATE) / 64u;
        const ulong q_head_base =
            (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(num_v_heads) + ulong(h_v))
             * ulong(HEAD_DIM)) * ulong(D_STATE);
        const ulong sc_head_base =
            (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(num_v_heads) + ulong(h_v))
             * ulong(HEAD_DIM)) * ulong(groups_per_v);
        const uint sg_id = linear_tid >> 5u;
        const uint sg_lane = linear_tid & 31u;
        const uint num_sg = tg_threads >> 5u;
        const uint total_groups = v_tile_len * groups_per_v;
        for (uint g_idx = sg_id; g_idx < total_groups; g_idx += num_sg) {
            const uint lv = g_idx / groups_per_v;
            const uint g_sub = g_idx % groups_per_v;
            if (v_base + lv < uint(HEAD_DIM)) {
                threadgroup float* grp_tg = &s_state_vk[lv * uint(D_STATE) + g_sub * 64u];
                device char* q_dst = &qdata_ptr[
                    q_head_base + ulong(v_base + lv) * ulong(D_STATE) + ulong(g_sub * 64u)];
                device half* sc_dst = &ckpt_scales[
                    sc_head_base + ulong(v_base + lv) * ulong(groups_per_v) + ulong(g_sub)];
                encode_int8_sym_g64_tg(
                    grp_tg, q_dst, sc_dst, sg_lane, true,
                    seed, c * num_v_heads + h_v, (v_base + lv) * groups_per_v + g_sub);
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
        (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(num_v_heads) + ulong(h_v))
         * ulong(HEAD_DIM)) * ulong(D_STATE);
    for (uint idx = linear_tid; idx < v_tile_len * uint(D_STATE); idx += tg_threads) {
        const uint lv = idx / uint(D_STATE);
        const uint m = idx % uint(D_STATE);
        if (v_base + lv < uint(HEAD_DIM)) {
            ckpt_ptr[head_base + ulong(v_base + lv) * ulong(D_STATE) + ulong(m)] =
                float_to_io(s_state_vk[idx]);
        }
    }
#endif
}

template <typename CkptPtr, typename ScPtr, typename AncPtr>
inline void _deltanet_load_ckpt_tile(
    threadgroup float* dst_state_vk,
    uint v_tile_len,
    uint b,
    uint c,
    uint num_chunks,
    uint h_v,
    uint num_v_heads,
    uint v_base,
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
            (((ulong(b) * ulong(num_anchors) + ulong(anchor_idx)) * ulong(num_v_heads) + ulong(h_v))
             * ulong(HEAD_DIM)) * ulong(D_STATE);
        for (uint idx = linear_tid; idx < v_tile_len * uint(D_STATE); idx += tg_threads) {
            const uint lv = idx / uint(D_STATE);
            const uint m = idx % uint(D_STATE);
            dst_state_vk[idx] = (v_base + lv < uint(HEAD_DIM))
                ? ckpt_anchors[a_head_base + ulong(v_base + lv) * ulong(D_STATE) + ulong(m)]
                : 0.0f;
        }
    } else {
        auto qdata_ptr = ma_const_ptr<char>(ckpt_state_raw);
        const uint groups_per_v = uint(D_STATE) / 64u;
        const ulong q_head_base =
            (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(num_v_heads) + ulong(h_v))
             * ulong(HEAD_DIM)) * ulong(D_STATE);
        const ulong sc_head_base =
            (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(num_v_heads) + ulong(h_v))
             * ulong(HEAD_DIM)) * ulong(groups_per_v);
        for (uint idx = linear_tid; idx < v_tile_len * uint(D_STATE); idx += tg_threads) {
            const uint lv = idx / uint(D_STATE);
            const uint m = idx % uint(D_STATE);
            if (v_base + lv < uint(HEAD_DIM)) {
                const uint g_sub = m / 64u;
                const float sc = float(ckpt_scales[
                    sc_head_base + ulong(v_base + lv) * ulong(groups_per_v) + ulong(g_sub)]);
                const char qv = qdata_ptr[
                    q_head_base + ulong(v_base + lv) * ulong(D_STATE) + ulong(m)];
                dst_state_vk[idx] = float(qv) * sc;
            } else {
                dst_state_vk[idx] = 0.0f;
            }
        }
    }
#else
    (void)anchor_every;
    (void)ckpt_scales;
    (void)ckpt_anchors;
    auto ckpt_ptr = ma_const_ptr<IOStorageT>(ckpt_state_raw);
    const ulong head_base =
        (((ulong(b) * ulong(num_chunks) + ulong(c)) * ulong(num_v_heads) + ulong(h_v))
         * ulong(HEAD_DIM)) * ulong(D_STATE);
    for (uint idx = linear_tid; idx < v_tile_len * uint(D_STATE); idx += tg_threads) {
        const uint lv = idx / uint(D_STATE);
        const uint m = idx % uint(D_STATE);
        dst_state_vk[idx] = (v_base + lv < uint(HEAD_DIM))
            ? io_to_float(ckpt_ptr[head_base + ulong(v_base + lv) * ulong(D_STATE) + ulong(m)])
            : 0.0f;
    }
#endif
}

// -----------------------------------------------------------------------------
// 1. WY Householder Forward-Substitution Solve (deltanet_wy_solve_fwd_impl)
//    Strictly 16 KB SRAM (`threadgroup float s_A[4096]`).
//    Solves:
//      (I + A) * W_c = diag(beta * exp(gamma)) * K_c
//      (I + A) * U_c = diag(beta) * V_c
//    Launch: threadgroup_size = (128, 1, 1)
//            threadgroups     = (num_chunks, num_v_heads, batch)
//            total threads    = (num_chunks * 128, num_v_heads, batch)
// -----------------------------------------------------------------------------

template <
    typename KPtr,
    typename VPtr,
    typename GPtr,
    typename BetaPtr,
    typename SeqPtr,
    typename ParamsPtr>
inline void deltanet_wy_solve_fwd_impl(
    KPtr k_in,
    VPtr v_in,
    GPtr g_in,
    BetaPtr beta_in,
    SeqPtr seq_id,
    ParamsPtr params,
    device float* W_out,
    device float* U_out,
    device float* gamma_out,
    uint3 tgid,
    uint3 tid,
    threadgroup float* s_A)
{
    const uint batch = params[0];
    const uint seq_len = params[1];
    const uint t_pad = params[2];
    const uint num_chunks = params[3];
    const uint num_v_heads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const uint use_qk_l2norm = params[7];

    const uint c = tgid.x;
    const uint h_v = tgid.y;
    const uint b = tgid.z;
    const uint linear_tid = tid.x;
    const uint tg_threads = 128u;

    if (batch == 0u || num_chunks == 0u || c >= num_chunks || h_v >= num_v_heads || b >= batch) {
        return;
    }

#if !HAS_VARLEN
    (void)seq_id;
#endif

    const uint num_k_heads = num_v_heads / heads_per_group;
    const uint h_k = h_v / heads_per_group;
    const uint t_chunk = c * 64u;

    // Step 1: Thread 0 computes chunk-local gamma[0..63] in fp32 (stored in upper-triangle row 0: s_A[1..63] + local)
    // Note: use s_A[i * 64 + i] (diagonal of strict lower-triangular A) to cache gamma[i]!
    if (linear_tid == 0u) {
        float run_gamma = 0.0f;
#if HAS_VARLEN
        int prev_s = -2;
#endif
        for (uint i = 0u; i < 64u; ++i) {
            const uint t = t_chunk + i;
            float gi = 0.0f;
            if (t < seq_len) {
#if HAS_VARLEN
                const int s = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
                if (s < 0) {
                    run_gamma = 0.0f;
                } else {
                    gi = metal::min(
                        io_to_float(g_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]),
                        0.0f);
                    if (s != prev_s) {
                        run_gamma = gi;
                    } else {
                        run_gamma += gi;
                    }
                }
                prev_s = s;
#else
                gi = metal::min(
                    io_to_float(g_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]),
                    0.0f);
                run_gamma += gi;
#endif
            } else {
                run_gamma = 0.0f;
            }
            s_A[i * 64u + i] = run_gamma;
            if (t < t_pad) {
                gamma_out[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)] = run_gamma;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Cache k_inv_norm[0..63] in upper triangle row 0 (s_A[0 * 64 + j] for j > 0, and reg/slot for j==0)
    // Wait: keep gamma[0..63] in s_A[i * 64 + i], and compute strict lower-triangular A[i, j] (j < i)
    for (uint pair_idx = linear_tid; pair_idx < 4096u; pair_idx += tg_threads) {
        const uint i = pair_idx >> 6u;
        const uint j = pair_idx & 63u;
        if (j < i) {
            const uint t_i = t_chunk + i;
            const uint t_j = t_chunk + j;
            float a_ij = 0.0f;
            if (t_i < seq_len && t_j < seq_len) {
#if HAS_VARLEN
                const int sid_i = seq_id[ulong(b) * ulong(t_pad) + ulong(t_i)];
                const int sid_j = seq_id[ulong(b) * ulong(t_pad) + ulong(t_j)];
                const bool same_seq = (sid_i >= 0) && (sid_i == sid_j);
#else
                const bool same_seq = true;
#endif
                if (same_seq) {
                    const ulong ki_base =
                        (((ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(num_k_heads) + ulong(h_k))
                         * ulong(D_STATE));
                    const ulong kj_base =
                        (((ulong(b) * ulong(t_pad) + ulong(t_j)) * ulong(num_k_heads) + ulong(h_k))
                         * ulong(D_STATE));
                    float dot_kk = 0.0f;
                    float norm_i = 0.0f;
                    float norm_j = 0.0f;
                    for (uint m = 0u; m < uint(D_STATE); ++m) {
                        const float ki_m = io_to_float(k_in[ki_base + ulong(m)]);
                        const float kj_m = io_to_float(k_in[kj_base + ulong(m)]);
                        dot_kk = fma(ki_m, kj_m, dot_kk);
                        if (use_qk_l2norm != 0u) {
                            norm_i = fma(ki_m, ki_m, norm_i);
                            norm_j = fma(kj_m, kj_m, norm_j);
                        }
                    }
                    if (use_qk_l2norm != 0u) {
                        dot_kk *= metal::rsqrt(norm_i + 1.0e-6f) * metal::rsqrt(norm_j + 1.0e-6f);
                    }
                    const float beta_i = io_to_float(
                        beta_in[(ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(num_v_heads) + ulong(h_v)]);
                    const float gamma_i = s_A[i * 64u + i];
                    const float gamma_j = s_A[j * 64u + j];
                    a_ij = beta_i * dot_kk * safe_exp(gamma_i - gamma_j);
                }
            }
            s_A[pair_idx] = a_ij;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Forward substitution row i = 0..63 in fp32
    for (uint i = 0u; i < 64u; ++i) {
        const uint t_i = t_chunk + i;
        if (t_i >= t_pad) {
            break;
        }
        bool valid_tok = (t_i < seq_len);
#if HAS_VARLEN
        if (valid_tok && seq_id[ulong(b) * ulong(t_pad) + ulong(t_i)] < 0) {
            valid_tok = false;
        }
#endif
        const float gamma_i = s_A[i * 64u + i];
        const float beta_i = valid_tok
            ? io_to_float(beta_in[(ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(num_v_heads) + ulong(h_v)])
            : 0.0f;
        const float beta_exp_gi = beta_i * safe_exp(gamma_i);

        float k_scale = 1.0f;
        const ulong ki_base =
            (((ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(num_k_heads) + ulong(h_k))
             * ulong(D_STATE));
        if (valid_tok && use_qk_l2norm != 0u) {
            float k_sq = 0.0f;
            for (uint m = 0u; m < uint(D_STATE); ++m) {
                const float km = io_to_float(k_in[ki_base + ulong(m)]);
                k_sq = fma(km, km, k_sq);
            }
            k_scale = metal::rsqrt(k_sq + 1.0e-6f);
        }

        const ulong w_row_base =
            (((ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(num_v_heads) + ulong(h_v))
             * ulong(D_STATE));
        for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
            float rhs = valid_tok ? (beta_exp_gi * io_to_float(k_in[ki_base + ulong(m)]) * k_scale) : 0.0f;
            for (uint j = 0u; j < i; ++j) {
                const float a_ij = s_A[i * 64u + j];
                if (a_ij != 0.0f) {
                    const ulong w_j_base =
                        (((ulong(b) * ulong(t_pad) + ulong(t_chunk + j)) * ulong(num_v_heads) + ulong(h_v))
                         * ulong(D_STATE));
                    rhs = fma(-a_ij, W_out[w_j_base + ulong(m)], rhs);
                }
            }
            W_out[w_row_base + ulong(m)] = rhs;
        }

        const ulong v_row_base =
            (((ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(num_v_heads) + ulong(h_v))
             * ulong(HEAD_DIM));
        for (uint p = linear_tid; p < uint(HEAD_DIM); p += tg_threads) {
            float rhs_u = valid_tok ? (beta_i * io_to_float(v_in[v_row_base + ulong(p)])) : 0.0f;
            for (uint j = 0u; j < i; ++j) {
                const float a_ij = s_A[i * 64u + j];
                if (a_ij != 0.0f) {
                    const ulong u_j_base =
                        (((ulong(b) * ulong(t_pad) + ulong(t_chunk + j)) * ulong(num_v_heads) + ulong(h_v))
                         * ulong(HEAD_DIM));
                    rhs_u = fma(-a_ij, U_out[u_j_base + ulong(p)], rhs_u);
                }
            }
            U_out[v_row_base + ulong(p)] = rhs_u;
        }

        threadgroup_barrier(mem_flags::mem_device);
    }
}

// -----------------------------------------------------------------------------
// 2. Hybrid Inter-Chunk Delta Scan Forward (deltanet_inter_chunk_fwd_impl)
//    Emits `v_new_out` (fp32: U_c - W_c * S_{c-1}) and `out_inter` (fp32:
//    exp(gamma_i) * (S_{c-1}^T * (scale * q_i))) for Stage 3 matmul, plus
//    full exact token-wise stepping on `chunk_has_boundary == 1` chunks.
//    Launch: threadgroup_size = (128, 1, 1)
//            threadgroups     = (ceil_div(HEAD_DIM, B_OUT), num_v_heads, batch)
//            total threads    = (ceil_div(HEAD_DIM, B_OUT) * 128, num_v_heads, batch)
// -----------------------------------------------------------------------------

template <
    typename QPtr,
    typename KPtr,
    typename VPtr,
    typename GPtr,
    typename BetaPtr,
    typename WInPtr,
    typename UInPtr,
    typename GammaPtr,
    typename InitPtr,
    typename SeqPtr,
    typename BndryPtr,
    typename ParamsPtr>
inline void deltanet_inter_chunk_fwd_impl(
    QPtr q_in,
    KPtr k_in,
    VPtr v_in,
    GPtr g_in,
    BetaPtr beta_in,
    WInPtr W_in,
    UInPtr U_in,
    GammaPtr gamma_in,
    InitPtr init_state,
    SeqPtr seq_id,
    BndryPtr chunk_has_boundary,
    ParamsPtr params,
    device float* v_new_out,
    device float* out_inter,
    device IOStorageT* final_state,
    device void* ckpt_state,
    device half* ckpt_scales,
    device float* ckpt_anchors,
    uint3 tgid,
    uint3 tid,
    threadgroup float* s_state_vk,
    threadgroup float* s_qk,
    threadgroup float* s_gamma)
{
    const uint batch = params[0];
    const uint seq_len = params[1];
    const uint t_pad = params[2];
    const uint num_chunks = params[3];
    const uint num_v_heads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const float scale = as_type<float>(params[6]);
    const uint use_qk_l2norm = params[7];
    const uint has_init_state = params[8];
    const uint return_final_state = params[9];
    const uint anchor_every = params[10];
    const uint seed = params[11];

    const uint v_tile = tgid.x;
    const uint h_v = tgid.y;
    const uint b = tgid.z;
    const uint linear_tid = tid.x;
    const uint tg_threads = 128u;
    const uint v_base = v_tile * uint(B_OUT);

    if (batch == 0u || num_chunks == 0u || h_v >= num_v_heads || b >= batch || v_base >= uint(HEAD_DIM)) {
        return;
    }

#if !HAS_VARLEN
    (void)seq_id;
    (void)chunk_has_boundary;
#endif

    const uint num_k_heads = num_v_heads / heads_per_group;
    const uint h_k = h_v / heads_per_group;

    // Load initial_state (B, H_v, K, V) into transposed SRAM tile s_state_vk[B_OUT, D_STATE]
    for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
        const uint lv = idx / uint(D_STATE);
        const uint m = idx % uint(D_STATE);
        float init_v = 0.0f;
#if !HAS_VARLEN
        if (has_init_state != 0u && (v_base + lv) < uint(HEAD_DIM)) {
            const ulong st_off =
                (((ulong(b) * ulong(num_v_heads) + ulong(h_v)) * ulong(D_STATE) + ulong(m))
                 * ulong(HEAD_DIM)) + ulong(v_base + lv);
            init_v = io_to_float(init_state[st_off]);
        }
#endif
        s_state_vk[idx] = init_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < num_chunks; ++c) {
        const uint t_chunk = c * 64u;

        _deltanet_save_ckpt_tile(
            s_state_vk, uint(B_OUT), b, c, num_chunks, h_v, num_v_heads, v_base,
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
                s_gamma[linear_tid] = (t < seq_len)
                    ? gamma_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step A: For each j = 0..63, compute v_new[j, p] = U[j, p] - W[j, :] @ S_{c-1}[:, p]
            //         and out_inter[j, p] = exp(gamma[j]) * ((scale * q[j, :]) @ S_{c-1}[:, p])
            for (uint j = 0u; j < 64u; ++j) {
                const uint t = t_chunk + j;
                if (t >= t_pad) {
                    break;
                }
                const ulong qk_base =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_k_heads) + ulong(h_k))
                     * ulong(D_STATE));
                const ulong w_base =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                     * ulong(D_STATE));

                for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
                    s_qk[m] = (t < seq_len) ? io_to_float(q_in[qk_base + ulong(m)]) : 0.0f;
                    s_qk[uint(D_STATE) + m] = (t < seq_len) ? W_in[w_base + ulong(m)] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float q_eff_scale = scale;
                if (t < seq_len && use_qk_l2norm != 0u) {
                    float q_sq = 0.0f;
                    for (uint m = 0u; m < uint(D_STATE); ++m) {
                        q_sq = fma(s_qk[m], s_qk[m], q_sq);
                    }
                    q_eff_scale *= metal::rsqrt(q_sq + 1.0e-6f);
                }

                const float exp_gj = safe_exp(s_gamma[j]);
                for (uint lv = linear_tid; lv < uint(B_OUT); lv += tg_threads) {
                    const uint p = v_base + lv;
                    if (p < uint(HEAD_DIM)) {
                        const ulong v_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                             * ulong(HEAD_DIM)) + ulong(p);
                        if (t < seq_len) {
                            float dot_ws = 0.0f;
                            float dot_qs = 0.0f;
                            for (uint m = 0u; m < uint(D_STATE); ++m) {
                                const float sv = s_state_vk[lv * uint(D_STATE) + m];
                                dot_ws = fma(s_qk[uint(D_STATE) + m], sv, dot_ws);
                                dot_qs = fma(s_qk[m], sv, dot_qs);
                            }
                            v_new_out[v_off] = U_in[v_off] - dot_ws;
                            out_inter[v_off] = exp_gj * q_eff_scale * dot_qs;
                        } else {
                            v_new_out[v_off] = 0.0f;
                            out_inter[v_off] = 0.0f;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Ensure v_new_out writes are visible before reading them to advance S_c
            threadgroup_barrier(mem_flags::mem_device);

            // Step B: Update S_c = exp(gamma_end) * S_{c-1} + sum_j exp(gamma_end - gamma_j) * k_j * v_new_j^T
            const uint valid_len = (seq_len > t_chunk) ? metal::min(64u, seq_len - t_chunk) : 0u;
            const float gamma_end = (valid_len > 0u) ? s_gamma[valid_len - 1u] : 0.0f;
            const float chunk_decay = safe_exp(gamma_end);
            for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
                s_state_vk[idx] *= chunk_decay;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint j = 0u; j < 64u; ++j) {
                const uint t = t_chunk + j;
                if (t >= seq_len) {
                    break;
                }
                const ulong k_base =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_k_heads) + ulong(h_k))
                     * ulong(D_STATE));
                for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
                    s_qk[m] = io_to_float(k_in[k_base + ulong(m)]);
                }
                for (uint lv = linear_tid; lv < uint(B_OUT); lv += tg_threads) {
                    const uint p = v_base + lv;
                    const ulong v_off =
                        (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                         * ulong(HEAD_DIM)) + ulong(p);
                    s_gamma[64u + lv] = (p < uint(HEAD_DIM)) ? v_new_out[v_off] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float k_scale = safe_exp(gamma_end - s_gamma[j]);
                if (use_qk_l2norm != 0u) {
                    float k_sq = 0.0f;
                    for (uint m = 0u; m < uint(D_STATE); ++m) {
                        k_sq = fma(s_qk[m], s_qk[m], k_sq);
                    }
                    k_scale *= metal::rsqrt(k_sq + 1.0e-6f);
                }

                for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
                    const uint lv = idx / uint(D_STATE);
                    const uint m = idx % uint(D_STATE);
                    s_state_vk[idx] = fma(s_gamma[64u + lv], s_qk[m] * k_scale, s_state_vk[idx]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
#if HAS_VARLEN
            // Boundary chunk: exact token-wise stepping in SRAM; sets v_new_out = 0 and out_inter = full out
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
                    for (uint lv = linear_tid; lv < uint(B_OUT); lv += tg_threads) {
                        const uint p = v_base + lv;
                        if (p < uint(HEAD_DIM)) {
                            const ulong v_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            v_new_out[v_off] = 0.0f;
                            out_inter[v_off] = 0.0f;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    continue;
                }

                if (sid != prev_sid) {
                    for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
                        const uint lv = idx / uint(D_STATE);
                        const uint m = idx % uint(D_STATE);
                        float init_v = 0.0f;
                        if (has_init_state != 0u && (v_base + lv) < uint(HEAD_DIM)) {
                            const ulong st_off =
                                (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                  * ulong(D_STATE) + ulong(m))
                                 * ulong(HEAD_DIM)) + ulong(v_base + lv);
                            init_v = io_to_float(init_state[st_off]);
                        }
                        s_state_vk[idx] = init_v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                const float gi = metal::min(
                    io_to_float(g_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]),
                    0.0f);
                const float alpha = safe_exp(gi);
                const float beta_t = io_to_float(
                    beta_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]);

                const ulong qk_base =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_k_heads) + ulong(h_k))
                     * ulong(D_STATE));
                for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
                    s_qk[m] = io_to_float(q_in[qk_base + ulong(m)]);
                    s_qk[uint(D_STATE) + m] = io_to_float(k_in[qk_base + ulong(m)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float q_sc = scale;
                float k_sc = 1.0f;
                if (use_qk_l2norm != 0u) {
                    float q_sq = 0.0f;
                    float k_sq = 0.0f;
                    for (uint m = 0u; m < uint(D_STATE); ++m) {
                        q_sq = fma(s_qk[m], s_qk[m], q_sq);
                        k_sq = fma(s_qk[uint(D_STATE) + m], s_qk[uint(D_STATE) + m], k_sq);
                    }
                    q_sc *= metal::rsqrt(q_sq + 1.0e-6f);
                    k_sc = metal::rsqrt(k_sq + 1.0e-6f);
                }

                // Compute delta_t[lv] = beta_t * (v_t[lv] - alpha * (S_{t-1}^T * k_t)[lv])
                for (uint lv = linear_tid; lv < uint(B_OUT); lv += tg_threads) {
                    const uint p = v_base + lv;
                    float delta_lv = 0.0f;
                    if (p < uint(HEAD_DIM)) {
                        float dot_sk = 0.0f;
                        for (uint m = 0u; m < uint(D_STATE); ++m) {
                            dot_sk = fma(
                                s_state_vk[lv * uint(D_STATE) + m],
                                s_qk[uint(D_STATE) + m] * k_sc,
                                dot_sk);
                        }
                        const ulong v_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                             * ulong(HEAD_DIM)) + ulong(p);
                        const float vt = io_to_float(v_in[v_off]);
                        delta_lv = beta_t * (vt - alpha * dot_sk);
                        v_new_out[v_off] = 0.0f;
                    }
                    s_gamma[lv] = delta_lv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // S_t = alpha * S_{t-1} + k_t * delta_t^T
                for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
                    const uint lv = idx / uint(D_STATE);
                    const uint m = idx % uint(D_STATE);
                    s_state_vk[idx] = fma(
                        s_gamma[lv],
                        s_qk[uint(D_STATE) + m] * k_sc,
                        alpha * s_state_vk[idx]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Readout out_t = S_t^T * (q_sc * q_t)
                for (uint lv = linear_tid; lv < uint(B_OUT); lv += tg_threads) {
                    const uint p = v_base + lv;
                    if (p < uint(HEAD_DIM)) {
                        float out_p = 0.0f;
                        for (uint m = 0u; m < uint(D_STATE); ++m) {
                            out_p = fma(s_state_vk[lv * uint(D_STATE) + m], s_qk[m] * q_sc, out_p);
                        }
                        const ulong v_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                             * ulong(HEAD_DIM)) + ulong(p);
                        out_inter[v_off] = out_p;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (return_final_state != 0u && next_sid != sid) {
                    for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
                        const uint lv = idx / uint(D_STATE);
                        const uint m = idx % uint(D_STATE);
                        if ((v_base + lv) < uint(HEAD_DIM)) {
                            const ulong fst_off =
                                (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                  * ulong(D_STATE) + ulong(m))
                                 * ulong(HEAD_DIM)) + ulong(v_base + lv);
                            final_state[fst_off] = float_to_io(s_state_vk[idx]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
#endif
        }
    }

#if !HAS_VARLEN
    if (return_final_state != 0u) {
        for (uint idx = linear_tid; idx < uint(B_OUT) * uint(D_STATE); idx += tg_threads) {
            const uint lv = idx / uint(D_STATE);
            const uint m = idx % uint(D_STATE);
            if ((v_base + lv) < uint(HEAD_DIM)) {
                const ulong fst_off =
                    (((ulong(b) * ulong(num_v_heads) + ulong(h_v)) * ulong(D_STATE) + ulong(m))
                     * ulong(HEAD_DIM)) + ulong(v_base + lv);
                final_state[fst_off] = float_to_io(s_state_vk[idx]);
            }
        }
    }
#endif
}

// -----------------------------------------------------------------------------
// 3. Shape-Gated Fused Intra-Chunk + Scan Forward (deltanet_fused_chunk_fwd_impl)
//    Fuses v_new = U_c - W_c * S_{c-1}, simdgroup_matrix 8x8 QK^T @ v_new,
//    inter-chunk Q @ S_{c-1}, and state update in <= 24 KB SRAM.
//    Launch: threadgroup_size = (128, 1, 1)
//            threadgroups     = (ceil_div(HEAD_DIM, DELTANET_FUSED_BOUT), num_v_heads, batch)
//            total threads    = (ceil_div(HEAD_DIM, DELTANET_FUSED_BOUT) * 128, num_v_heads, batch)
// -----------------------------------------------------------------------------

template <
    typename QPtr,
    typename KPtr,
    typename VPtr,
    typename GPtr,
    typename BetaPtr,
    typename WInPtr,
    typename UInPtr,
    typename GammaPtr,
    typename InitPtr,
    typename SeqPtr,
    typename BndryPtr,
    typename ParamsPtr>
inline void deltanet_fused_chunk_fwd_impl(
    QPtr q_in,
    KPtr k_in,
    VPtr v_in,
    GPtr g_in,
    BetaPtr beta_in,
    WInPtr W_in,
    UInPtr U_in,
    GammaPtr gamma_in,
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
    threadgroup float* s_state_vk,
    threadgroup float* s_qk_scores,
    threadgroup float* s_vnew_sub,
    threadgroup float* s_qk_vec,
    threadgroup float* s_gamma,
    threadgroup float* s_bounce)
{
    const uint batch = params[0];
    const uint seq_len = params[1];
    const uint t_pad = params[2];
    const uint num_chunks = params[3];
    const uint num_v_heads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const float scale = as_type<float>(params[6]);
    const uint use_qk_l2norm = params[7];
    const uint has_init_state = params[8];
    const uint return_final_state = params[9];
    const uint anchor_every = params[10];
    const uint seed = params[11];

    const uint v_tile = tgid.x;
    const uint h_v = tgid.y;
    const uint b = tgid.z;
    const uint linear_tid = tid.x;
    const uint tg_threads = 128u;
    const uint v_base = v_tile * uint(DELTANET_FUSED_BOUT);

    if (batch == 0u || num_chunks == 0u || h_v >= num_v_heads || b >= batch || v_base >= uint(HEAD_DIM)) {
        return;
    }

#if !HAS_VARLEN
    (void)seq_id;
    (void)chunk_has_boundary;
#endif

    const uint num_k_heads = num_v_heads / heads_per_group;
    const uint h_k = h_v / heads_per_group;

    for (uint idx = linear_tid; idx < uint(DELTANET_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
        const uint lv = idx / uint(D_STATE);
        const uint m = idx % uint(D_STATE);
        float init_v = 0.0f;
#if !HAS_VARLEN
        if (has_init_state != 0u && (v_base + lv) < uint(HEAD_DIM)) {
            const ulong st_off =
                (((ulong(b) * ulong(num_v_heads) + ulong(h_v)) * ulong(D_STATE) + ulong(m))
                 * ulong(HEAD_DIM)) + ulong(v_base + lv);
            init_v = io_to_float(init_state[st_off]);
        }
#endif
        s_state_vk[idx] = init_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < num_chunks; ++c) {
        const uint t_chunk = c * 64u;

        _deltanet_save_ckpt_tile(
            s_state_vk, uint(DELTANET_FUSED_BOUT), b, c, num_chunks, h_v, num_v_heads, v_base,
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
                s_gamma[linear_tid] = (t < seq_len)
                    ? gamma_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]
                    : 0.0f;

                // Precompute q_norm_scale and k_norm_scale in s_gamma[64..127] if use_qk_l2norm
                float q_inv = 1.0f;
                if (t < seq_len && use_qk_l2norm != 0u) {
                    const ulong q_off =
                        (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_k_heads) + ulong(h_k))
                         * ulong(D_STATE));
                    float q_sq = 0.0f;
                    for (uint m = 0u; m < uint(D_STATE); ++m) {
                        const float qm = io_to_float(q_in[q_off + ulong(m)]);
                        q_sq = fma(qm, qm, q_sq);
                    }
                    q_inv = metal::rsqrt(q_sq + 1.0e-6f);
                }
                s_gamma[64u + linear_tid] = scale * q_inv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float* sg_bnc = &s_bounce[simd_id * 64u];

            // Process DELTANET_FUSED_BOUT in 16-col sub-slices so s_vnew_sub[64, 16] fits in 4 KB
            for (uint v_sub = 0u; v_sub < uint(DELTANET_FUSED_BOUT); v_sub += 16u) {
                const uint sub_cols = metal::min(16u, uint(DELTANET_FUSED_BOUT) - v_sub);

                // Compute s_vnew_sub[j, col] = U[j, p] - W[j, :] @ S_{c-1}[:, p]
                for (uint j = 0u; j < 64u; ++j) {
                    const uint t_j = t_chunk + j;
                    const ulong w_base =
                        (((ulong(b) * ulong(t_pad) + ulong(t_j)) * ulong(num_v_heads) + ulong(h_v))
                         * ulong(D_STATE));
                    for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
                        s_qk_vec[m] = (t_j < seq_len) ? W_in[w_base + ulong(m)] : 0.0f;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint col = linear_tid; col < 16u; col += tg_threads) {
                        float vn = 0.0f;
                        const uint lv = v_sub + col;
                        const uint p = v_base + lv;
                        if (col < sub_cols && p < uint(HEAD_DIM) && t_j < seq_len) {
                            float dot_ws = 0.0f;
                            for (uint m = 0u; m < uint(D_STATE); ++m) {
                                dot_ws = fma(s_qk_vec[m], s_state_vk[lv * uint(D_STATE) + m], dot_ws);
                            }
                            const ulong u_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_j)) * ulong(num_v_heads) + ulong(h_v))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            vn = U_in[u_off] - dot_ws;
                        }
                        s_vnew_sub[j * 16u + col] = vn;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // For each 16-row query slice i_sub in {0, 16, 32, 48}, compute QK^T via simdgroup_matrix
                for (uint i_sub = 0u; i_sub < 64u; i_sub += 16u) {
                    const uint sg_row = (simd_id >> 1u) * 8u;
                    const uint sg_col_base = (simd_id & 1u) * 32u;

                    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                    for (uint m0 = 0u; m0 < uint(D_STATE); m0 += 8u) {
                        for (uint e = simd_lane; e < 64u; e += 32u) {
                            const uint r = e >> 3u;
                            const uint col = e & 7u;
                            const uint i = i_sub + sg_row + r;
                            const uint t_i = t_chunk + i;
                            float qv = 0.0f;
                            if (t_i < seq_len && (m0 + col) < uint(D_STATE)) {
                                const ulong q_off =
                                    (((ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(num_k_heads) + ulong(h_k))
                                     * ulong(D_STATE)) + ulong(m0 + col);
                                qv = io_to_float(q_in[q_off]) * s_gamma[64u + i];
                            }
                            sg_bnc[e] = qv;
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        simdgroup_matrix<float, 8, 8> matQ;
                        simdgroup_load(matQ, sg_bnc, 8ul);
                        simdgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint tile_m = 0u; tile_m < 4u; ++tile_m) {
                            const uint j_col0 = sg_col_base + tile_m * 8u;
                            for (uint e = simd_lane; e < 64u; e += 32u) {
                                const uint r = e >> 3u;   // k dim offset
                                const uint col = e & 7u;  // j token offset
                                const uint t_j = t_chunk + j_col0 + col;
                                float kv = 0.0f;
                                if (t_j < seq_len && (m0 + r) < uint(D_STATE)) {
                                    const ulong k_off =
                                        (((ulong(b) * ulong(t_pad) + ulong(t_j)) * ulong(num_k_heads) + ulong(h_k))
                                         * ulong(D_STATE)) + ulong(m0 + r);
                                    kv = io_to_float(k_in[k_off]);
                                    if (use_qk_l2norm != 0u) {
                                        const ulong k_base = k_off - ulong(m0 + r);
                                        float k_sq = 0.0f;
                                        for (uint mm = 0u; mm < uint(D_STATE); ++mm) {
                                            const float km = io_to_float(k_in[k_base + ulong(mm)]);
                                            k_sq = fma(km, km, k_sq);
                                        }
                                        kv *= metal::rsqrt(k_sq + 1.0e-6f);
                                    }
                                }
                                sg_bnc[e] = kv;
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            simdgroup_matrix<float, 8, 8> matKT;
                            simdgroup_load(matKT, sg_bnc, 8ul);
                            simdgroup_barrier(mem_flags::mem_threadgroup);

                            if (tile_m == 0u) simdgroup_multiply_accumulate(acc0, matQ, matKT, acc0);
                            else if (tile_m == 1u) simdgroup_multiply_accumulate(acc1, matQ, matKT, acc1);
                            else if (tile_m == 2u) simdgroup_multiply_accumulate(acc2, matQ, matKT, acc2);
                            else simdgroup_multiply_accumulate(acc3, matQ, matKT, acc3);
                        }
                    }

                    simdgroup_store(acc0, &s_qk_scores[sg_row * 64u + sg_col_base + 0u], 64ul);
                    simdgroup_store(acc1, &s_qk_scores[sg_row * 64u + sg_col_base + 8u], 64ul);
                    simdgroup_store(acc2, &s_qk_scores[sg_row * 64u + sg_col_base + 16u], 64ul);
                    simdgroup_store(acc3, &s_qk_scores[sg_row * 64u + sg_col_base + 24u], 64ul);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                        const uint r = idx >> 6u;
                        const uint j = idx & 63u;
                        const uint i = i_sub + r;
                        if (j <= i && (t_chunk + i) < seq_len && (t_chunk + j) < seq_len) {
                            s_qk_scores[idx] *= safe_exp(s_gamma[i] - s_gamma[j]);
                        } else {
                            s_qk_scores[idx] = 0.0f;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const uint out_r0 = (simd_id >> 1u) * 8u;
                    const uint out_c0 = (simd_id & 1u) * 8u;
                    simdgroup_matrix<float, 8, 8> o_acc =
                        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint j0 = 0u; j0 < 64u; j0 += 8u) {
                        simdgroup_matrix<float, 8, 8> mA;
                        simdgroup_matrix<float, 8, 8> mV;
                        simdgroup_load(mA, &s_qk_scores[out_r0 * 64u + j0], 64ul);
                        simdgroup_load(mV, &s_vnew_sub[j0 * 16u + out_c0], 16ul);
                        simdgroup_multiply_accumulate(o_acc, mA, mV, o_acc);
                    }
                    simdgroup_store(o_acc, sg_bnc, 8ul);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint e = simd_lane; e < 64u; e += 32u) {
                        const uint r = e >> 3u;
                        const uint col = e & 7u;
                        const uint i = i_sub + out_r0 + r;
                        const uint lv = v_sub + out_c0 + col;
                        const uint p = v_base + lv;
                        const uint t_i = t_chunk + i;
                        if (lv < uint(DELTANET_FUSED_BOUT) && p < uint(HEAD_DIM) && t_i < t_pad) {
                            const ulong v_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(num_v_heads) + ulong(h_v))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            if (t_i < seq_len) {
                                const ulong q_base =
                                    (((ulong(b) * ulong(t_pad) + ulong(t_i)) * ulong(num_k_heads) + ulong(h_k))
                                     * ulong(D_STATE));
                                float dot_qs = 0.0f;
                                for (uint m = 0u; m < uint(D_STATE); ++m) {
                                    dot_qs = fma(
                                        io_to_float(q_in[q_base + ulong(m)]),
                                        s_state_vk[lv * uint(D_STATE) + m],
                                        dot_qs);
                                }
                                const float y_v =
                                    sg_bnc[e] + safe_exp(s_gamma[i]) * s_gamma[64u + i] * dot_qs;
                                out[v_off] = float_to_io(y_v);
                            } else {
                                out[v_off] = float_to_io(0.0f);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            // Advance S_c across j = 0..63 (recomputing v_new[j, lv] from S_{c-1} BEFORE scaling S_{c-1}!)
            // Stage v_new * k update into s_qk_scores? Even cleaner: compute v_new[j, lv] using s_state_vk
            // Wait: if we update s_state_vk in-place at j=0, j=1 would see modified s_state_vk!
            // Instead, accumulate delta_S in s_qk_scores (when DELTANET_FUSED_BOUT*D_STATE <= 2048,
            // s_qk_scores[1024] + s_vnew_sub[1024] = 2048 floats right next to each other)!
            for (uint idx = linear_tid; idx < 1024u; idx += tg_threads) {
                s_qk_scores[idx] = 0.0f;
                s_vnew_sub[idx] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint valid_len = (seq_len > t_chunk) ? metal::min(64u, seq_len - t_chunk) : 0u;
            const float gamma_end = (valid_len > 0u) ? s_gamma[valid_len - 1u] : 0.0f;
            for (uint j = 0u; j < 64u; ++j) {
                const uint t_j = t_chunk + j;
                if (t_j >= seq_len) {
                    break;
                }
                const ulong k_base =
                    (((ulong(b) * ulong(t_pad) + ulong(t_j)) * ulong(num_k_heads) + ulong(h_k))
                     * ulong(D_STATE));
                const ulong w_base =
                    (((ulong(b) * ulong(t_pad) + ulong(t_j)) * ulong(num_v_heads) + ulong(h_v))
                     * ulong(D_STATE));
                for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
                    s_qk_vec[m] = io_to_float(k_in[k_base + ulong(m)]);
                    s_qk_vec[uint(D_STATE) + m] = W_in[w_base + ulong(m)];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float k_sc = safe_exp(gamma_end - s_gamma[j]);
                if (use_qk_l2norm != 0u) {
                    float k_sq = 0.0f;
                    for (uint m = 0u; m < uint(D_STATE); ++m) {
                        k_sq = fma(s_qk_vec[m], s_qk_vec[m], k_sq);
                    }
                    k_sc *= metal::rsqrt(k_sq + 1.0e-6f);
                }

                for (uint lv = linear_tid; lv < uint(DELTANET_FUSED_BOUT); lv += tg_threads) {
                    const uint p = v_base + lv;
                    float vn = 0.0f;
                    if (p < uint(HEAD_DIM)) {
                        float dot_ws = 0.0f;
                        for (uint m = 0u; m < uint(D_STATE); ++m) {
                            dot_ws = fma(
                                s_qk_vec[uint(D_STATE) + m],
                                s_state_vk[lv * uint(D_STATE) + m],
                                dot_ws);
                        }
                        const ulong u_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t_j)) * ulong(num_v_heads) + ulong(h_v))
                             * ulong(HEAD_DIM)) + ulong(p);
                        vn = U_in[u_off] - dot_ws;
                    }
                    s_gamma[64u + lv] = vn;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = linear_tid; idx < uint(DELTANET_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
                    const uint lv = idx / uint(D_STATE);
                    const uint m = idx % uint(D_STATE);
                    const float prod = s_gamma[64u + lv] * (s_qk_vec[m] * k_sc);
                    if (idx < 1024u) {
                        s_qk_scores[idx] += prod;
                    } else {
                        s_vnew_sub[idx - 1024u] += prod;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const float chunk_decay = safe_exp(gamma_end);
            for (uint idx = linear_tid; idx < uint(DELTANET_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
                const float delta_s = (idx < 1024u) ? s_qk_scores[idx] : s_vnew_sub[idx - 1024u];
                s_state_vk[idx] = fma(chunk_decay, s_state_vk[idx], delta_s);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
#if HAS_VARLEN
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
                    for (uint lv = linear_tid; lv < uint(DELTANET_FUSED_BOUT); lv += tg_threads) {
                        const uint p = v_base + lv;
                        if (p < uint(HEAD_DIM)) {
                            const ulong v_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            out[v_off] = float_to_io(0.0f);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    continue;
                }

                if (sid != prev_sid) {
                    for (uint idx = linear_tid; idx < uint(DELTANET_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
                        const uint lv = idx / uint(D_STATE);
                        const uint m = idx % uint(D_STATE);
                        float init_v = 0.0f;
                        if (has_init_state != 0u && (v_base + lv) < uint(HEAD_DIM)) {
                            const ulong st_off =
                                (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                  * ulong(D_STATE) + ulong(m))
                                 * ulong(HEAD_DIM)) + ulong(v_base + lv);
                            init_v = io_to_float(init_state[st_off]);
                        }
                        s_state_vk[idx] = init_v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                const float gi = metal::min(
                    io_to_float(g_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]),
                    0.0f);
                const float alpha = safe_exp(gi);
                const float beta_t = io_to_float(
                    beta_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]);

                const ulong qk_base =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_k_heads) + ulong(h_k))
                     * ulong(D_STATE));
                for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
                    s_qk_vec[m] = io_to_float(q_in[qk_base + ulong(m)]);
                    s_qk_vec[uint(D_STATE) + m] = io_to_float(k_in[qk_base + ulong(m)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float q_sc = scale;
                float k_sc = 1.0f;
                if (use_qk_l2norm != 0u) {
                    float q_sq = 0.0f;
                    float k_sq = 0.0f;
                    for (uint m = 0u; m < uint(D_STATE); ++m) {
                        q_sq = fma(s_qk_vec[m], s_qk_vec[m], q_sq);
                        k_sq = fma(s_qk_vec[uint(D_STATE) + m], s_qk_vec[uint(D_STATE) + m], k_sq);
                    }
                    q_sc *= metal::rsqrt(q_sq + 1.0e-6f);
                    k_sc = metal::rsqrt(k_sq + 1.0e-6f);
                }

                for (uint lv = linear_tid; lv < uint(DELTANET_FUSED_BOUT); lv += tg_threads) {
                    const uint p = v_base + lv;
                    float delta_lv = 0.0f;
                    if (p < uint(HEAD_DIM)) {
                        float dot_sk = 0.0f;
                        for (uint m = 0u; m < uint(D_STATE); ++m) {
                            dot_sk = fma(
                                s_state_vk[lv * uint(D_STATE) + m],
                                s_qk_vec[uint(D_STATE) + m] * k_sc,
                                dot_sk);
                        }
                        const ulong v_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                             * ulong(HEAD_DIM)) + ulong(p);
                        delta_lv = beta_t * (io_to_float(v_in[v_off]) - alpha * dot_sk);
                    }
                    s_gamma[lv] = delta_lv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = linear_tid; idx < uint(DELTANET_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
                    const uint lv = idx / uint(D_STATE);
                    const uint m = idx % uint(D_STATE);
                    s_state_vk[idx] = fma(
                        s_gamma[lv],
                        s_qk_vec[uint(D_STATE) + m] * k_sc,
                        alpha * s_state_vk[idx]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint lv = linear_tid; lv < uint(DELTANET_FUSED_BOUT); lv += tg_threads) {
                    const uint p = v_base + lv;
                    if (p < uint(HEAD_DIM)) {
                        float out_p = 0.0f;
                        for (uint m = 0u; m < uint(D_STATE); ++m) {
                            out_p = fma(
                                s_state_vk[lv * uint(D_STATE) + m],
                                s_qk_vec[m] * q_sc,
                                out_p);
                        }
                        const ulong v_off =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                             * ulong(HEAD_DIM)) + ulong(p);
                        out[v_off] = float_to_io(out_p);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (return_final_state != 0u && next_sid != sid) {
                    for (uint idx = linear_tid; idx < uint(DELTANET_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
                        const uint lv = idx / uint(D_STATE);
                        const uint m = idx % uint(D_STATE);
                        if ((v_base + lv) < uint(HEAD_DIM)) {
                            const ulong fst_off =
                                (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                  * ulong(D_STATE) + ulong(m))
                                 * ulong(HEAD_DIM)) + ulong(v_base + lv);
                            final_state[fst_off] = float_to_io(s_state_vk[idx]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
#endif
        }
    }

#if !HAS_VARLEN
    if (return_final_state != 0u) {
        for (uint idx = linear_tid; idx < uint(DELTANET_FUSED_BOUT) * uint(D_STATE); idx += tg_threads) {
            const uint lv = idx / uint(D_STATE);
            const uint m = idx % uint(D_STATE);
            if ((v_base + lv) < uint(HEAD_DIM)) {
                const ulong fst_off =
                    (((ulong(b) * ulong(num_v_heads) + ulong(h_v)) * ulong(D_STATE) + ulong(m))
                     * ulong(HEAD_DIM)) + ulong(v_base + lv);
                final_state[fst_off] = float_to_io(s_state_vk[idx]);
            }
        }
    }
#endif
}

// -----------------------------------------------------------------------------
// 4. Single-Token Decode Step (deltanet_decode_step_impl, L = 1)
//    Exact e^{g_t} readout: S_t = e^{g_t}*S_{t-1} + beta_t*k_t*(v_t - e^{g_t}*S_{t-1}^T*k_t)^T
//    state: (B, H_v, K, V) -> out: (B, H_v, V), next_state: (B, H_v, K, V)
//    Launch: threadgroup_size = (32, 8, 1)  [256 threads: 32 lanes along K, 8 cols of V]
//            threadgroups     = (ceil_div(HEAD_DIM, 8), num_v_heads, batch)
//            total threads    = (ceil_div(HEAD_DIM, 8) * 32, num_v_heads * 8, batch)
// -----------------------------------------------------------------------------

template <
    typename QPtr,
    typename KPtr,
    typename VPtr,
    typename GPtr,
    typename BetaPtr,
    typename StPtr,
    typename ParamsPtr>
inline void deltanet_decode_step_impl(
    QPtr q_in,
    KPtr k_in,
    VPtr v_in,
    GPtr g_in,
    BetaPtr beta_in,
    StPtr state_in,
    ParamsPtr params,
    device IOStorageT* out,
    device IOStorageT* next_state,
    uint3 tgid,
    uint3 tid)
{
    const uint batch = params[0];
    const uint num_v_heads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const float scale = as_type<float>(params[6]);
    const uint use_qk_l2norm = params[7];

    const uint lane = tid.x;
    const uint p = tgid.x * 8u + tid.y;
    const uint h_v = tgid.y;
    const uint b = tgid.z;

    if (b >= batch || h_v >= num_v_heads || p >= uint(HEAD_DIM)) {
        return;
    }

    const uint num_k_heads = num_v_heads / heads_per_group;
    const uint h_k = h_v / heads_per_group;
    const ulong qk_base = (ulong(b) * ulong(num_k_heads) + ulong(h_k)) * ulong(D_STATE);

    float q_sc = scale;
    float k_sc = 1.0f;
    if (use_qk_l2norm != 0u) {
        float q_sq_part = 0.0f;
        float k_sq_part = 0.0f;
        for (uint m = lane; m < uint(D_STATE); m += 32u) {
            const float qm = io_to_float(q_in[qk_base + ulong(m)]);
            const float km = io_to_float(k_in[qk_base + ulong(m)]);
            q_sq_part = fma(qm, qm, q_sq_part);
            k_sq_part = fma(km, km, k_sq_part);
        }
        q_sc *= metal::rsqrt(simd_sum(q_sq_part) + 1.0e-6f);
        k_sc = metal::rsqrt(simd_sum(k_sq_part) + 1.0e-6f);
    }

    const ulong hv_idx = ulong(b) * ulong(num_v_heads) + ulong(h_v);
    const float alpha = safe_exp(metal::min(io_to_float(g_in[hv_idx]), 0.0f));
    const float beta_t = io_to_float(beta_in[hv_idx]);
    const float v_p = io_to_float(v_in[hv_idx * ulong(HEAD_DIM) + ulong(p)]);
    const ulong st_head_base = hv_idx * ulong(D_STATE) * ulong(HEAD_DIM) + ulong(p);

    float dot_sk_part = 0.0f;
    for (uint m = lane; m < uint(D_STATE); m += 32u) {
        const float s_prev = io_to_float(state_in[st_head_base + ulong(m) * ulong(HEAD_DIM)]);
        const float km = io_to_float(k_in[qk_base + ulong(m)]) * k_sc;
        dot_sk_part = fma(s_prev, km, dot_sk_part);
    }
    const float dot_sk = simd_sum(dot_sk_part);
    const float delta_p = beta_t * (v_p - alpha * dot_sk);

    float out_part = 0.0f;
    for (uint m = lane; m < uint(D_STATE); m += 32u) {
        const float s_prev = io_to_float(state_in[st_head_base + ulong(m) * ulong(HEAD_DIM)]);
        const float km = io_to_float(k_in[qk_base + ulong(m)]) * k_sc;
        const float qm = io_to_float(q_in[qk_base + ulong(m)]) * q_sc;
        const float s_new = fma(km, delta_p, alpha * s_prev);
        next_state[st_head_base + ulong(m) * ulong(HEAD_DIM)] = float_to_io(s_new);
        out_part = fma(s_new, qm, out_part);
    }

    const float out_p = simd_sum(out_part);
    if (lane == 0u) {
        out[hv_idx * ulong(HEAD_DIM) + ulong(p)] = float_to_io(out_p);
    }
}

// -----------------------------------------------------------------------------
// 5. Reverse-Chunk State-Recomputing Backward (deltanet_recompute_bwd_impl)
//    Exact fp32 state recomputation with 8-token SRAM sub-checkpoints (16 KB),
//    accumulating dq_f32, dk_f32 across heads_per_group & v_tiles in fp32.
//    Launch: threadgroup_size = (256, 1, 1)
//            threadgroups     = (ceil_div(HEAD_DIM, DELTANET_BWD_VTILE), num_v_heads, batch)
//            total threads    = (ceil_div(HEAD_DIM, DELTANET_BWD_VTILE) * 256, num_v_heads, batch)
// -----------------------------------------------------------------------------

template <
    typename QPtr,
    typename KPtr,
    typename VPtr,
    typename GPtr,
    typename BetaPtr,
    typename InitPtr,
    typename DoutPtr,
    typename DfinPtr,
    typename CkptPtr,
    typename ScPtr,
    typename AncPtr,
    typename SeqPtr,
    typename BndryPtr,
    typename ParamsPtr>
inline void deltanet_recompute_bwd_impl(
    QPtr q_in,
    KPtr k_in,
    VPtr v_in,
    GPtr g_in,
    BetaPtr beta_in,
    InitPtr init_state,
    DoutPtr dout,
    DfinPtr dfinal_state,
    CkptPtr ckpt_state,
    ScPtr ckpt_scales,
    AncPtr ckpt_anchors,
    SeqPtr seq_id,
    BndryPtr chunk_has_boundary,
    ParamsPtr params,
    device float* dq_f32,
    device float* dk_f32,
    device IOStorageT* dv,
    device float* dg_f32,
    device float* dbeta_f32,
    device float* dinit_state_f32,
    uint3 tgid,
    uint3 tid,
    uint simd_lane,
    uint simd_id,
    threadgroup float* s_sub_ckpt,
    threadgroup float* s_qk,
    threadgroup float* s_vec_v,
    threadgroup float* s_red)
{
    const uint batch = params[0];
    const uint seq_len = params[1];
    const uint t_pad = params[2];
    const uint num_chunks = params[3];
    const uint num_v_heads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const float scale = as_type<float>(params[6]);
    const uint has_init_state = params[8];
    const uint return_final_state = params[9];
    const uint anchor_every = params[10];

    const uint v_tile = tgid.x;
    const uint h_v = tgid.y;
    const uint b = tgid.z;
    const uint linear_tid = tid.x;
    const uint tg_threads = 256u;
    const uint v_base = v_tile * uint(DELTANET_BWD_VTILE);
    const uint state_elems = uint(DELTANET_BWD_VTILE) * uint(D_STATE); // <= 512 (<= 2 per thread)

    if (batch == 0u || num_chunks == 0u || h_v >= num_v_heads || b >= batch || v_base >= uint(HEAD_DIM)) {
        return;
    }

#if !HAS_VARLEN
    (void)seq_id;
    (void)chunk_has_boundary;
#endif

    const uint num_k_heads = num_v_heads / heads_per_group;
    const uint h_k = h_v / heads_per_group;

    const uint e0 = linear_tid;
    const uint e1 = linear_tid + 256u;
    float ds0 = 0.0f;
    float ds1 = 0.0f;

#if !HAS_VARLEN
    if (return_final_state != 0u) {
        if (e0 < state_elems) {
            const uint lv = e0 / uint(D_STATE);
            const uint m = e0 % uint(D_STATE);
            if ((v_base + lv) < uint(HEAD_DIM)) {
                const ulong fst_off =
                    (((ulong(b) * ulong(num_v_heads) + ulong(h_v)) * ulong(D_STATE) + ulong(m))
                     * ulong(HEAD_DIM)) + ulong(v_base + lv);
                ds0 = io_to_float(dfinal_state[fst_off]);
            }
        }
        if (e1 < state_elems) {
            const uint lv = e1 / uint(D_STATE);
            const uint m = e1 % uint(D_STATE);
            if ((v_base + lv) < uint(HEAD_DIM)) {
                const ulong fst_off =
                    (((ulong(b) * ulong(num_v_heads) + ulong(h_v)) * ulong(D_STATE) + ulong(m))
                     * ulong(HEAD_DIM)) + ulong(v_base + lv);
                ds1 = io_to_float(dfinal_state[fst_off]);
            }
        }
    }
#endif

    for (int c_signed = int(num_chunks) - 1; c_signed >= 0; --c_signed) {
        const uint c = uint(c_signed);
        const uint t_chunk = c * 64u;

        _deltanet_load_ckpt_tile(
            &s_sub_ckpt[0], uint(DELTANET_BWD_VTILE), b, c, num_chunks, h_v, num_v_heads,
            v_base, anchor_every, linear_tid, tg_threads,
            ckpt_state, ckpt_scales, ckpt_anchors);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sf0 = (e0 < state_elems) ? s_sub_ckpt[e0] : 0.0f;
        float sf1 = (e1 < state_elems) ? s_sub_ckpt[e1] : 0.0f;

        // Pass 1: Step forward 0..63 to populate s_sub_ckpt[seg * state_elems]
        for (uint i = 0u; i < 64u; ++i) {
            if ((i & 7u) == 0u) {
                const uint seg = i >> 3u;
                if (e0 < state_elems) s_sub_ckpt[seg * state_elems + e0] = sf0;
                if (e1 < state_elems) s_sub_ckpt[seg * state_elems + e1] = sf1;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint t = t_chunk + i;
            if (t >= seq_len) {
                continue;
            }
#if HAS_VARLEN
            const int sid = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
            const int prev_sid = (t > 0u) ? seq_id[ulong(b) * ulong(t_pad) + ulong(t - 1u)] : -1;
            if (sid < 0) {
                continue;
            }
            if (sid != prev_sid) {
                sf0 = 0.0f;
                sf1 = 0.0f;
                if (has_init_state != 0u) {
                    if (e0 < state_elems) {
                        const uint lv = e0 / uint(D_STATE);
                        const uint m = e0 % uint(D_STATE);
                        if ((v_base + lv) < uint(HEAD_DIM)) {
                            const ulong st_off =
                                (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                  * ulong(D_STATE) + ulong(m))
                                 * ulong(HEAD_DIM)) + ulong(v_base + lv);
                            sf0 = io_to_float(init_state[st_off]);
                        }
                    }
                    if (e1 < state_elems) {
                        const uint lv = e1 / uint(D_STATE);
                        const uint m = e1 % uint(D_STATE);
                        if ((v_base + lv) < uint(HEAD_DIM)) {
                            const ulong st_off =
                                (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                  * ulong(D_STATE) + ulong(m))
                                 * ulong(HEAD_DIM)) + ulong(v_base + lv);
                            sf1 = io_to_float(init_state[st_off]);
                        }
                    }
                }
            }
#endif
            const float gi = metal::min(
                io_to_float(g_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]),
                0.0f);
            const float alpha = safe_exp(gi);
            const float beta_t = io_to_float(
                beta_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]);
            const ulong qk_base =
                (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_k_heads) + ulong(h_k))
                 * ulong(D_STATE));

            for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
                s_qk[m] = io_to_float(k_in[qk_base + ulong(m)]);
            }
            if (e0 < state_elems) s_red[e0] = sf0;
            if (e1 < state_elems) s_red[e1] = sf1;
            // Note: state_elems <= 512, use s_sub_ckpt[7] ONLY when i < 56? Wait: s_red has 512 floats!
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (linear_tid < uint(DELTANET_BWD_VTILE)) {
                const uint lv = linear_tid;
                const uint p = v_base + lv;
                float delta_lv = 0.0f;
                if (p < uint(HEAD_DIM)) {
                    float dot_sk = 0.0f;
                    for (uint m = 0u; m < uint(D_STATE); ++m) {
                        dot_sk = fma(s_red[lv * uint(D_STATE) + m], s_qk[m], dot_sk);
                    }
                    const ulong v_off =
                        (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                         * ulong(HEAD_DIM)) + ulong(p);
                    delta_lv = beta_t * (io_to_float(v_in[v_off]) - alpha * dot_sk);
                }
                s_vec_v[lv] = delta_lv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (e0 < state_elems) {
                const uint lv = e0 / uint(D_STATE);
                const uint m = e0 % uint(D_STATE);
                sf0 = fma(s_vec_v[lv], s_qk[m], alpha * sf0);
            }
            if (e1 < state_elems) {
                const uint lv = e1 / uint(D_STATE);
                const uint m = e1 % uint(D_STATE);
                sf1 = fma(s_vec_v[lv], s_qk[m], alpha * sf1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Pass 2: Reverse over segments seg = 7..0
        for (int seg = 7; seg >= 0; --seg) {
            const uint i_seg = uint(seg) * 8u;
            float cur0 = (e0 < state_elems) ? s_sub_ckpt[uint(seg) * state_elems + e0] : 0.0f;
            float cur1 = (e1 < state_elems) ? s_sub_ckpt[uint(seg) * state_elems + e1] : 0.0f;

            float s_in0[8];
            float s_in1[8];
            float s_out0[8];
            float s_out1[8];

            for (uint r = 0u; r < 8u; ++r) {
                const uint t = t_chunk + i_seg + r;
                if (t < seq_len) {
#if HAS_VARLEN
                    const int sid = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
                    const int prev_sid = (t > 0u) ? seq_id[ulong(b) * ulong(t_pad) + ulong(t - 1u)] : -1;
                    if (sid >= 0 && sid != prev_sid) {
                        cur0 = 0.0f;
                        cur1 = 0.0f;
                        if (has_init_state != 0u) {
                            if (e0 < state_elems) {
                                const uint lv = e0 / uint(D_STATE);
                                const uint m = e0 % uint(D_STATE);
                                if ((v_base + lv) < uint(HEAD_DIM)) {
                                    const ulong st_off =
                                        (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                          * ulong(D_STATE) + ulong(m))
                                         * ulong(HEAD_DIM)) + ulong(v_base + lv);
                                    cur0 = io_to_float(init_state[st_off]);
                                }
                            }
                            if (e1 < state_elems) {
                                const uint lv = e1 / uint(D_STATE);
                                const uint m = e1 % uint(D_STATE);
                                if ((v_base + lv) < uint(HEAD_DIM)) {
                                    const ulong st_off =
                                        (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                          * ulong(D_STATE) + ulong(m))
                                         * ulong(HEAD_DIM)) + ulong(v_base + lv);
                                    cur1 = io_to_float(init_state[st_off]);
                                }
                            }
                        }
                    }
#endif
                }
                s_in0[r] = cur0;
                s_in1[r] = cur1;

                if (t < seq_len) {
#if HAS_VARLEN
                    const int sid = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
                    const bool active_tok = (sid >= 0);
#else
                    const bool active_tok = true;
#endif
                    if (active_tok) {
                        const float gi = metal::min(
                            io_to_float(g_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]),
                            0.0f);
                        const float alpha = safe_exp(gi);
                        const float beta_t = io_to_float(
                            beta_in[(ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v)]);
                        const ulong qk_base =
                            (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_k_heads) + ulong(h_k))
                             * ulong(D_STATE));

                        for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
                            s_qk[m] = io_to_float(k_in[qk_base + ulong(m)]);
                        }
                        if (e0 < state_elems) s_red[e0] = cur0;
                        if (e1 < state_elems) s_red[e1] = cur1;
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        if (linear_tid < uint(DELTANET_BWD_VTILE)) {
                            const uint lv = linear_tid;
                            const uint p = v_base + lv;
                            float delta_lv = 0.0f;
                            if (p < uint(HEAD_DIM)) {
                                float dot_sk = 0.0f;
                                for (uint m = 0u; m < uint(D_STATE); ++m) {
                                    dot_sk = fma(s_red[lv * uint(D_STATE) + m], s_qk[m], dot_sk);
                                }
                                const ulong v_off =
                                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                                     * ulong(HEAD_DIM)) + ulong(p);
                                delta_lv = beta_t * (io_to_float(v_in[v_off]) - alpha * dot_sk);
                            }
                            s_vec_v[lv] = delta_lv;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        if (e0 < state_elems) {
                            const uint lv = e0 / uint(D_STATE);
                            const uint m = e0 % uint(D_STATE);
                            cur0 = fma(s_vec_v[lv], s_qk[m], alpha * cur0);
                        }
                        if (e1 < state_elems) {
                            const uint lv = e1 / uint(D_STATE);
                            const uint m = e1 % uint(D_STATE);
                            cur1 = fma(s_vec_v[lv], s_qk[m], alpha * cur1);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                s_out0[r] = cur0;
                s_out1[r] = cur1;
            }

            // Reverse step r = 7 down to 0
            for (int r_s = 7; r_s >= 0; --r_s) {
                const uint r = uint(r_s);
                const uint t = t_chunk + i_seg + r;
                if (t >= t_pad) {
                    continue;
                }
                if (t >= seq_len) {
                    if (linear_tid < uint(DELTANET_BWD_VTILE)) {
                        const uint p = v_base + linear_tid;
                        if (p < uint(HEAD_DIM)) {
                            const ulong v_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            dv[v_off] = float_to_io(0.0f);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    continue;
                }

#if HAS_VARLEN
                const int sid = seq_id[ulong(b) * ulong(t_pad) + ulong(t)];
                const int prev_sid = (t > 0u) ? seq_id[ulong(b) * ulong(t_pad) + ulong(t - 1u)] : -1;
                const int next_sid = ((t + 1u) < seq_len)
                    ? seq_id[ulong(b) * ulong(t_pad) + ulong(t + 1u)]
                    : -1;
                if (sid < 0) {
                    if (linear_tid < uint(DELTANET_BWD_VTILE)) {
                        const uint p = v_base + linear_tid;
                        if (p < uint(HEAD_DIM)) {
                            const ulong v_off =
                                (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v))
                                 * ulong(HEAD_DIM)) + ulong(p);
                            dv[v_off] = float_to_io(0.0f);
                        }
                    }
                    ds0 = 0.0f;
                    ds1 = 0.0f;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    continue;
                }
                if (sid != next_sid) {
                    ds0 = 0.0f;
                    ds1 = 0.0f;
                    if (return_final_state != 0u) {
                        if (e0 < state_elems) {
                            const uint lv = e0 / uint(D_STATE);
                            const uint m = e0 % uint(D_STATE);
                            if ((v_base + lv) < uint(HEAD_DIM)) {
                                const ulong fst_off =
                                    (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                      * ulong(D_STATE) + ulong(m))
                                     * ulong(HEAD_DIM)) + ulong(v_base + lv);
                                ds0 = io_to_float(dfinal_state[fst_off]);
                            }
                        }
                        if (e1 < state_elems) {
                            const uint lv = e1 / uint(D_STATE);
                            const uint m = e1 % uint(D_STATE);
                            if ((v_base + lv) < uint(HEAD_DIM)) {
                                const ulong fst_off =
                                    (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                      * ulong(D_STATE) + ulong(m))
                                     * ulong(HEAD_DIM)) + ulong(v_base + lv);
                                ds1 = io_to_float(dfinal_state[fst_off]);
                            }
                        }
                    }
                }
#endif

                const ulong hv_tok =
                    (ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_v_heads) + ulong(h_v);
                const float g_raw = io_to_float(g_in[hv_tok]);
                const float gi = metal::min(g_raw, 0.0f);
                const float alpha = safe_exp(gi);
                const float beta_t = io_to_float(beta_in[hv_tok]);
                const ulong qk_base =
                    (((ulong(b) * ulong(t_pad) + ulong(t)) * ulong(num_k_heads) + ulong(h_k))
                     * ulong(D_STATE));

                for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
                    s_qk[m] = io_to_float(q_in[qk_base + ulong(m)]);
                    s_qk[uint(D_STATE) + m] = io_to_float(k_in[qk_base + ulong(m)]);
                }
                if (linear_tid < uint(DELTANET_BWD_VTILE)) {
                    const uint lv = linear_tid;
                    const uint p = v_base + lv;
                    const ulong v_off = hv_tok * ulong(HEAD_DIM) + ulong(p);
                    s_vec_v[lv] = (p < uint(HEAD_DIM)) ? io_to_float(v_in[v_off]) : 0.0f;
                    s_vec_v[8u + lv] = (p < uint(HEAD_DIM)) ? io_to_float(dout[v_off]) : 0.0f;
                }
                if (e0 < state_elems) s_red[e0] = s_out0[r];
                if (e1 < state_elems) s_red[e1] = s_out1[r];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 1) dq[m] += scale * sum_lv S_t[lv, m] * dout[lv]
                for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
                    float dq_m = 0.0f;
                    for (uint lv = 0u; lv < uint(DELTANET_BWD_VTILE); ++lv) {
                        if ((v_base + lv) < uint(HEAD_DIM)) {
                            dq_m = fma(s_red[lv * uint(D_STATE) + m], s_vec_v[8u + lv], dq_m);
                        }
                    }
                    atomic_add_device_f32(&dq_f32[qk_base + ulong(m)], scale * dq_m);
                }

                // 2) dS_t = dS_next + (scale * q_t) * dout_t^T; stage dS_t in s_sub_ckpt[seg]
                //    and stage S_{t-1} in s_red ( after barrier )
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (e0 < state_elems) {
                    const uint lv = e0 / uint(D_STATE);
                    const uint m = e0 % uint(D_STATE);
                    if ((v_base + lv) < uint(HEAD_DIM)) {
                        ds0 = fma(scale * s_qk[m], s_vec_v[8u + lv], ds0);
                    } else {
                        ds0 = 0.0f;
                    }
                    s_sub_ckpt[uint(seg) * state_elems + e0] = ds0;
                    s_red[e0] = s_in0[r];
                }
                if (e1 < state_elems) {
                    const uint lv = e1 / uint(D_STATE);
                    const uint m = e1 % uint(D_STATE);
                    if ((v_base + lv) < uint(HEAD_DIM)) {
                        ds1 = fma(scale * s_qk[m], s_vec_v[8u + lv], ds1);
                    } else {
                        ds1 = 0.0f;
                    }
                    s_sub_ckpt[uint(seg) * state_elems + e1] = ds1;
                    s_red[e1] = s_in1[r];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 3) Per lv: compute r_lv = v_lv - alpha * (S_{t-1} @ k_t)[lv],
                //    delta_lv = beta_t * r_lv, ddelta_lv = (dS_t @ k_t)[lv],
                //    dv_lv = beta_t * ddelta_lv, dp_read_lv = -alpha * beta_t * ddelta_lv
                if (linear_tid < uint(DELTANET_BWD_VTILE)) {
                    const uint lv = linear_tid;
                    const uint p = v_base + lv;
                    float delta_lv = 0.0f;
                    float ddelta_lv = 0.0f;
                    float dbeta_lv = 0.0f;
                    if (p < uint(HEAD_DIM)) {
                        float p_read = 0.0f;
                        for (uint m = 0u; m < uint(D_STATE); ++m) {
                            const float km = s_qk[uint(D_STATE) + m];
                            p_read = fma(s_red[lv * uint(D_STATE) + m], km, p_read);
                            ddelta_lv = fma(
                                s_sub_ckpt[uint(seg) * state_elems + lv * uint(D_STATE) + m],
                                km,
                                ddelta_lv);
                        }
                        const float r_lv = s_vec_v[lv] - alpha * p_read;
                        delta_lv = beta_t * r_lv;
                        dbeta_lv = ddelta_lv * r_lv;
                        const float dv_lv = beta_t * ddelta_lv;
                        dv[hv_tok * ulong(HEAD_DIM) + ulong(p)] = float_to_io(dv_lv);
                    }
                    s_vec_v[lv] = delta_lv;
                    s_vec_v[8u + lv] = ddelta_lv;
                    s_vec_v[16u + lv] = dbeta_lv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (linear_tid == 0u) {
                    float sum_dbeta = 0.0f;
                    for (uint lv = 0u; lv < uint(DELTANET_BWD_VTILE); ++lv) {
                        sum_dbeta += s_vec_v[16u + lv];
                    }
                    atomic_add_device_f32(&dbeta_f32[hv_tok], sum_dbeta);
                }

                // 4) dk[m] += sum_lv (dS_t[lv, m] * delta_lv - alpha * beta_t * ddelta_lv * S_{t-1}[lv, m])
                for (uint m = linear_tid; m < uint(D_STATE); m += tg_threads) {
                    float dk_m = 0.0f;
                    for (uint lv = 0u; lv < uint(DELTANET_BWD_VTILE); ++lv) {
                        if ((v_base + lv) < uint(HEAD_DIM)) {
                            const float ds_lm =
                                s_sub_ckpt[uint(seg) * state_elems + lv * uint(D_STATE) + m];
                            const float s_prev_lm = s_red[lv * uint(D_STATE) + m];
                            const float delta_lv = s_vec_v[lv];
                            const float dp_read_lv = -alpha * beta_t * s_vec_v[8u + lv];
                            dk_m = fma(ds_lm, delta_lv, fma(s_prev_lm, dp_read_lv, dk_m));
                        }
                    }
                    atomic_add_device_f32(&dk_f32[qk_base + ulong(m)], dk_m);
                }

                // 5) Propagate dS_{t-1} = alpha * (dS_t - beta_t * k_t * ddelta_t^T),
                //    and exact dg_t = <dS_{t-1}, S_{t-1}> (masked if g_raw > 0)
                float local_dg = 0.0f;
                if (e0 < state_elems) {
                    const uint lv = e0 / uint(D_STATE);
                    const uint m = e0 % uint(D_STATE);
                    if ((v_base + lv) < uint(HEAD_DIM)) {
                        ds0 = alpha * (ds0 - beta_t * s_qk[uint(D_STATE) + m] * s_vec_v[8u + lv]);
                        local_dg += ds0 * s_in0[r];
                    } else {
                        ds0 = 0.0f;
                    }
                }
                if (e1 < state_elems) {
                    const uint lv = e1 / uint(D_STATE);
                    const uint m = e1 % uint(D_STATE);
                    if ((v_base + lv) < uint(HEAD_DIM)) {
                        ds1 = alpha * (ds1 - beta_t * s_qk[uint(D_STATE) + m] * s_vec_v[8u + lv]);
                        local_dg += ds1 * s_in1[r];
                    } else {
                        ds1 = 0.0f;
                    }
                }

                const float sg_dg = simd_sum(local_dg);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_lane == 0u) {
                    s_vec_v[24u + simd_id] = sg_dg;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (linear_tid == 0u) {
                    float sum_dg = 0.0f;
                    for (uint s = 0u; s < 8u; ++s) {
                        sum_dg += s_vec_v[24u + s];
                    }
                    if (g_raw <= 0.0f && gi > -88.0f) {
                        atomic_add_device_f32(&dg_f32[hv_tok], sum_dg);
                    }
                }

#if HAS_VARLEN
                if (sid != prev_sid) {
                    if (has_init_state != 0u) {
                        if (e0 < state_elems) {
                            const uint lv = e0 / uint(D_STATE);
                            const uint m = e0 % uint(D_STATE);
                            if ((v_base + lv) < uint(HEAD_DIM)) {
                                const ulong di_off =
                                    (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                      * ulong(D_STATE) + ulong(m))
                                     * ulong(HEAD_DIM)) + ulong(v_base + lv);
                                dinit_state_f32[di_off] = ds0;
                            }
                        }
                        if (e1 < state_elems) {
                            const uint lv = e1 / uint(D_STATE);
                            const uint m = e1 % uint(D_STATE);
                            if ((v_base + lv) < uint(HEAD_DIM)) {
                                const ulong di_off =
                                    (((ulong(uint(sid)) * ulong(num_v_heads) + ulong(h_v))
                                      * ulong(D_STATE) + ulong(m))
                                     * ulong(HEAD_DIM)) + ulong(v_base + lv);
                                dinit_state_f32[di_off] = ds1;
                            }
                        }
                    }
                    ds0 = 0.0f;
                    ds1 = 0.0f;
                }
#endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

#if !HAS_VARLEN
    if (has_init_state != 0u) {
        if (e0 < state_elems) {
            const uint lv = e0 / uint(D_STATE);
            const uint m = e0 % uint(D_STATE);
            if ((v_base + lv) < uint(HEAD_DIM)) {
                const ulong di_off =
                    (((ulong(b) * ulong(num_v_heads) + ulong(h_v)) * ulong(D_STATE) + ulong(m))
                     * ulong(HEAD_DIM)) + ulong(v_base + lv);
                dinit_state_f32[di_off] = ds0;
            }
        }
        if (e1 < state_elems) {
            const uint lv = e1 / uint(D_STATE);
            const uint m = e1 % uint(D_STATE);
            if ((v_base + lv) < uint(HEAD_DIM)) {
                const ulong di_off =
                    (((ulong(b) * ulong(num_v_heads) + ulong(h_v)) * ulong(D_STATE) + ulong(m))
                     * ulong(HEAD_DIM)) + ulong(v_base + lv);
                dinit_state_f32[di_off] = ds1;
            }
        }
    }
#endif
}

// -----------------------------------------------------------------------------
// 6. Stage 3 Single-Token Quantized Decode Step (deltanet_quant_decode_step_impl)
//    Fuses group-64 uint4_asym_g64 GEMV (u_in -> v) into L = 1 Gated DeltaNet step.
//    params[11] = d_in (must be divisible by 64).
// -----------------------------------------------------------------------------

template <
    typename UPtr,
    typename QWPtr,
    typename WScPtr,
    typename WZPtr,
    typename QPtr,
    typename KPtr,
    typename GPtr,
    typename BetaPtr,
    typename StPtr,
    typename ParamsPtr>
inline void deltanet_quant_decode_step_impl(
    UPtr u_in,
    QWPtr qweight,
    WScPtr w_scales,
    WZPtr w_zeros,
    QPtr q_in,
    KPtr k_in,
    GPtr g_in,
    BetaPtr beta_in,
    StPtr state_in,
    ParamsPtr params,
    device IOStorageT* out,
    device IOStorageT* next_state,
    uint3 tgid,
    uint3 tid)
{
    const uint batch = params[0];
    const uint num_v_heads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const float scale = as_type<float>(params[6]);
    const uint use_qk_l2norm = params[7];
    const uint d_in = params[11];

    const uint lane = tid.x;
    const uint p = tgid.x * 8u + tid.y;
    const uint h_v = tgid.y;
    const uint b = tgid.z;

    if (b >= batch || h_v >= num_v_heads || p >= uint(HEAD_DIM)) {
        return;
    }

    const uint out_chan = h_v * uint(HEAD_DIM) + p;
    const uint groups_in = d_in / 64u;
    float v_acc = 0.0f;
    for (uint g_idx = 0u; g_idx < groups_in; ++g_idx) {
        const ulong grp_off = ulong(out_chan) * ulong(groups_in) + ulong(g_idx);
        const float2 w_pair = decode_uint4_asym_g64(
            &qweight[grp_off * 32ul], &w_scales[grp_off], &w_zeros[grp_off], lane);
        const ulong u_base = ulong(b) * ulong(d_in) + ulong(g_idx * 64u + 2u * lane);
        v_acc = fma(w_pair.x, io_to_float(u_in[u_base]),
                    fma(w_pair.y, io_to_float(u_in[u_base + 1ul]), v_acc));
    }
    const float v_p = simd_sum(v_acc);

    const uint num_k_heads = num_v_heads / heads_per_group;
    const uint h_k = h_v / heads_per_group;
    const ulong qk_base = (ulong(b) * ulong(num_k_heads) + ulong(h_k)) * ulong(D_STATE);

    float q_sc = scale;
    float k_sc = 1.0f;
    if (use_qk_l2norm != 0u) {
        float q_sq_part = 0.0f;
        float k_sq_part = 0.0f;
        for (uint m = lane; m < uint(D_STATE); m += 32u) {
            const float qm = io_to_float(q_in[qk_base + ulong(m)]);
            const float km = io_to_float(k_in[qk_base + ulong(m)]);
            q_sq_part = fma(qm, qm, q_sq_part);
            k_sq_part = fma(km, km, k_sq_part);
        }
        q_sc *= metal::rsqrt(simd_sum(q_sq_part) + 1.0e-6f);
        k_sc = metal::rsqrt(simd_sum(k_sq_part) + 1.0e-6f);
    }

    const ulong hv_idx = ulong(b) * ulong(num_v_heads) + ulong(h_v);
    const float alpha = safe_exp(metal::min(io_to_float(g_in[hv_idx]), 0.0f));
    const float beta_t = io_to_float(beta_in[hv_idx]);
    const ulong st_head_base = hv_idx * ulong(D_STATE) * ulong(HEAD_DIM) + ulong(p);

    float dot_sk_part = 0.0f;
    for (uint m = lane; m < uint(D_STATE); m += 32u) {
        const float s_prev = io_to_float(state_in[st_head_base + ulong(m) * ulong(HEAD_DIM)]);
        const float km = io_to_float(k_in[qk_base + ulong(m)]) * k_sc;
        dot_sk_part = fma(s_prev, km, dot_sk_part);
    }
    const float dot_sk = simd_sum(dot_sk_part);
    const float delta_p = beta_t * (v_p - alpha * dot_sk);

    float out_part = 0.0f;
    for (uint m = lane; m < uint(D_STATE); m += 32u) {
        const float s_prev = io_to_float(state_in[st_head_base + ulong(m) * ulong(HEAD_DIM)]);
        const float km = io_to_float(k_in[qk_base + ulong(m)]) * k_sc;
        const float qm = io_to_float(q_in[qk_base + ulong(m)]) * q_sc;
        const float s_new = fma(km, delta_p, alpha * s_prev);
        next_state[st_head_base + ulong(m) * ulong(HEAD_DIM)] = float_to_io(s_new);
        out_part = fma(s_new, qm, out_part);
    }

    const float out_p = simd_sum(out_part);
    if (lane == 0u) {
        out[hv_idx * ulong(HEAD_DIM) + ulong(p)] = float_to_io(out_p);
    }
}

// -----------------------------------------------------------------------------
// 7. Fused Block Decode Step (deltanet_block_decode_step_impl, L = 1)
//    One dispatch for the kernel part of a Gated DeltaNet block decode step:
//      causal-conv update over [q | k | v]  ->  decay / beta  ->  delta-rule state update
//      ->  out = S_t^T * (scale * q).
//    qkv:        (B, C)  laid out [q | k | v], C = 2 * H_k * K + H_v * V
//    conv_state: (B, C, KW - 1)   conv_weight: (C, KW)   conv_bias: (C,)
//    a_in, b_in: (B, H_v)  decay and beta inputs (see slots [8]..[11])
//    state:      (B, H_v, K, V)
//    -> out: (B, H_v * V), next_conv: (B, C, KW - 1), next_state: (B, H_v, K, V)
//    Launch: threadgroup_size = (32, 8, 1), threadgroups = (ceil_div(HEAD_DIM, 8), H_v, batch)
//    Row 0 of each threadgroup evaluates the convolved (and optionally L2-normalized) q / k of
//    its key head plus the head's decay and beta once into threadgroup memory
//    (2 * D_STATE + 2 floats); every thread then reads them from there.
//    Parameter slots that differ from the table at the top of this file:
//      [1]  = conv_width (2..4), [2] = has_conv_bias, [3] = conv_activation (1 = SiLU)
//      [8]  = decay mode: 0 -> g = a_in, 1 -> g = A[h] * softplus(a_in + dt_bias[h])
//      [9]  = has_dt_bias
//      [10] = beta mode: 0 -> beta = b_in, 1 -> beta = sigmoid(b_in)
//      [11] = beta_scale bits (multiplies beta)
//    Offsets are 32-bit; the dispatchers route B * H_v * K * V >= 2^32 to the reference path.
// -----------------------------------------------------------------------------

template <
    typename QkvPtr,
    typename APtr,
    typename BPtr,
    typename CStPtr,
    typename CWPtr,
    typename CBPtr,
    typename ALogPtr,
    typename DtBiasPtr,
    typename StPtr,
    typename ParamsPtr>
inline void deltanet_block_decode_step_impl(
    QkvPtr qkv,
    APtr a_in,
    BPtr b_in,
    CStPtr conv_state,
    CWPtr conv_weight,
    CBPtr conv_bias,
    ALogPtr A,
    DtBiasPtr dt_bias,
    StPtr state_in,
    ParamsPtr params,
    device IOStorageT* out,
    device IOStorageT* next_conv,
    device IOStorageT* next_state,
    uint3 tgid,
    uint3 tid,
    threadgroup float* s_qk)
{
    const uint batch = params[0];
    const uint conv_width = metal::clamp(params[1], 1u, 4u);
    const uint has_conv_bias = params[2];
    const uint conv_act = params[3];
    const uint num_v_heads = params[4];
    const uint heads_per_group = metal::max(params[5], 1u);
    const float scale = as_type<float>(params[6]);
    const uint use_qk_l2norm = params[7];
    const uint decay_mode = params[8];
    const uint has_dt_bias = params[9];
    const uint beta_sigmoid = params[10];
    const float beta_scale = as_type<float>(params[11]);

    const uint lane = tid.x;
    const uint row = tid.y;
    const uint p = tgid.x * 8u + row;
    const uint h_v = tgid.y;
    const uint b = tgid.z;
    const bool live = (b < batch) && (h_v < num_v_heads);

    const uint num_k_heads = num_v_heads / heads_per_group;
    const uint h_k = h_v / heads_per_group;
    const uint key_dim = num_k_heads * uint(D_STATE);
    const uint conv_ch = 2u * key_dim + num_v_heads * uint(HEAD_DIM);
    const uint state_len = conv_width - 1u;
    const uint row_base = b * conv_ch;
    const uint hv_idx = b * num_v_heads + h_v;

    if (live && row == 0u) {
        // One threadgroup per key head advances the conv state of the shared q / k channels.
        const bool owner = (tgid.x == 0u) && (h_v == h_k * heads_per_group);
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint m = lane; m < uint(D_STATE); m += 32u) {
            const uint q_ch = h_k * uint(D_STATE) + m;
            const uint k_ch = key_dim + q_ch;
            const float q_m = block_conv_step_tap(
                conv_state, conv_weight, conv_bias, qkv, next_conv,
                (row_base + q_ch) * state_len, q_ch * conv_width,
                row_base + q_ch, q_ch, state_len, has_conv_bias, conv_act, owner);
            const float k_m = block_conv_step_tap(
                conv_state, conv_weight, conv_bias, qkv, next_conv,
                (row_base + k_ch) * state_len, k_ch * conv_width,
                row_base + k_ch, k_ch, state_len, has_conv_bias, conv_act, owner);
            s_qk[m] = q_m;
            s_qk[uint(D_STATE) + m] = k_m;
            q_sq = fma(q_m, q_m, q_sq);
            k_sq = fma(k_m, k_m, k_sq);
        }
        float q_sc = scale;
        float k_sc = 1.0f;
        if (use_qk_l2norm != 0u) {
            q_sc *= metal::rsqrt(simd_sum(q_sq) + 1.0e-6f);
            k_sc = metal::rsqrt(simd_sum(k_sq) + 1.0e-6f);
        }
        for (uint m = lane; m < uint(D_STATE); m += 32u) {
            s_qk[m] *= q_sc;
            s_qk[uint(D_STATE) + m] *= k_sc;
        }
        if (lane == 0u) {
            // Decay and beta are per head: evaluate them once per threadgroup.
            float g_h = io_to_float(a_in[hv_idx]);
            if (decay_mode != 0u) {
                const float raw = g_h + ((has_dt_bias != 0u) ? dt_bias[h_v] : 0.0f);
                const float sp = (raw > 20.0f) ? raw : metal::log(1.0f + metal::exp(raw));
                g_h = A[h_v] * sp;
            }
            float beta_h = io_to_float(b_in[hv_idx]);
            if (beta_sigmoid != 0u) {
                beta_h = sigmoid_f32(beta_h);
            }
            s_qk[2u * uint(D_STATE)] = safe_exp(g_h);
            s_qk[2u * uint(D_STATE) + 1u] = beta_h * beta_scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!live || p >= uint(HEAD_DIM)) {
        return;
    }

    const uint v_ch = 2u * key_dim + h_v * uint(HEAD_DIM) + p;
    float v_p = 0.0f;
    if (lane == 0u) {
        v_p = block_conv_step_tap(
            conv_state, conv_weight, conv_bias, qkv, next_conv,
            (row_base + v_ch) * state_len, v_ch * conv_width,
            row_base + v_ch, v_ch, state_len, has_conv_bias, conv_act, true);
    }
    v_p = simd_broadcast_first(v_p);

    const float alpha = s_qk[2u * uint(D_STATE)];
    const float beta_t = s_qk[2u * uint(D_STATE) + 1u];
    const uint st_base = hv_idx * uint(D_STATE) * uint(HEAD_DIM) + p;

    // Each lane keeps its rows of the decayed state column in registers between the
    // prediction and the update, so the state is read once.
    float s_dec[(D_STATE + 31) / 32];
    float dot_sk_part = 0.0f;
    uint j = 0u;
    for (uint m = lane; m < uint(D_STATE); m += 32u, ++j) {
        const float s_prev = alpha * io_to_float(state_in[st_base + m * uint(HEAD_DIM)]);
        s_dec[j] = s_prev;
        dot_sk_part = fma(s_prev, s_qk[uint(D_STATE) + m], dot_sk_part);
    }
    const float delta_p = beta_t * (v_p - simd_sum(dot_sk_part));

    float out_part = 0.0f;
    j = 0u;
    for (uint m = lane; m < uint(D_STATE); m += 32u, ++j) {
        const float s_new = fma(s_qk[uint(D_STATE) + m], delta_p, s_dec[j]);
        next_state[st_base + m * uint(HEAD_DIM)] = float_to_io(s_new);
        out_part = fma(s_new, s_qk[m], out_part);
    }

    const float out_p = simd_sum(out_part);
    if (lane == 0u) {
        out[hv_idx * uint(HEAD_DIM) + p] = float_to_io(out_p);
    }
}

// -----------------------------------------------------------------------------
// MLX Body Helper Macros (METAL_SSM_TORCH_KERNEL == 0)
// -----------------------------------------------------------------------------

#define METAL_SSM_MLX_DELTANET_WY_SOLVE_FWD_CALL(k_in, v_in, g_in, beta_in, seq_id, params, W_out, U_out, gamma_out) \
    threadgroup float _ma_s_A[4096]; \
    deltanet_wy_solve_fwd_impl( \
        MA_IO_CONST_PTR(k_in), MA_IO_CONST_PTR(v_in), MA_IO_CONST_PTR(g_in), \
        MA_IO_CONST_PTR(beta_in), MA_CONST_PTR(int, seq_id), MA_CONST_PTR(uint, params), \
        (device float*)(W_out), (device float*)(U_out), (device float*)(gamma_out), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, _ma_s_A)

#define METAL_SSM_MLX_DELTANET_INTER_CHUNK_FWD_CALL(q_in, k_in, v_in, g_in, beta_in, W_in, U_in, gamma_in, init_state, seq_id, chunk_has_boundary, params, v_new_out, out_inter, final_state, ckpt_state, ckpt_scales, ckpt_anchors) \
    threadgroup float _ma_s_state_vk[B_OUT * D_STATE]; \
    threadgroup float _ma_s_qk[2 * D_STATE]; \
    threadgroup float _ma_s_gamma[128]; \
    deltanet_inter_chunk_fwd_impl( \
        MA_IO_CONST_PTR(q_in), MA_IO_CONST_PTR(k_in), MA_IO_CONST_PTR(v_in), \
        MA_IO_CONST_PTR(g_in), MA_IO_CONST_PTR(beta_in), MA_CONST_PTR(float, W_in), \
        MA_CONST_PTR(float, U_in), MA_CONST_PTR(float, gamma_in), \
        MA_IO_CONST_PTR(init_state), MA_CONST_PTR(int, seq_id), \
        MA_CONST_PTR(uchar, chunk_has_boundary), MA_CONST_PTR(uint, params), \
        (device float*)(v_new_out), (device float*)(out_inter), MA_IO_PTR(final_state), \
        (device void*)(ckpt_state), (device half*)(ckpt_scales), (device float*)(ckpt_anchors), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, \
        _ma_s_state_vk, _ma_s_qk, _ma_s_gamma)

#define METAL_SSM_MLX_DELTANET_FUSED_CHUNK_FWD_CALL(q_in, k_in, v_in, g_in, beta_in, W_in, U_in, gamma_in, init_state, seq_id, chunk_has_boundary, params, out, final_state, ckpt_state, ckpt_scales, ckpt_anchors) \
    threadgroup float _ma_s_state_vk[DELTANET_FUSED_BOUT * D_STATE]; \
    threadgroup float _ma_s_qk_scores[1024]; \
    threadgroup float _ma_s_vnew_sub[1024]; \
    threadgroup float _ma_s_qk_vec[2 * D_STATE]; \
    threadgroup float _ma_s_gamma[128]; \
    threadgroup float _ma_s_bounce[256]; \
    deltanet_fused_chunk_fwd_impl( \
        MA_IO_CONST_PTR(q_in), MA_IO_CONST_PTR(k_in), MA_IO_CONST_PTR(v_in), \
        MA_IO_CONST_PTR(g_in), MA_IO_CONST_PTR(beta_in), MA_CONST_PTR(float, W_in), \
        MA_CONST_PTR(float, U_in), MA_CONST_PTR(float, gamma_in), \
        MA_IO_CONST_PTR(init_state), MA_CONST_PTR(int, seq_id), \
        MA_CONST_PTR(uchar, chunk_has_boundary), MA_CONST_PTR(uint, params), \
        MA_IO_PTR(out), MA_IO_PTR(final_state), \
        (device void*)(ckpt_state), (device half*)(ckpt_scales), (device float*)(ckpt_anchors), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, \
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup, \
        _ma_s_state_vk, _ma_s_qk_scores, _ma_s_vnew_sub, _ma_s_qk_vec, _ma_s_gamma, _ma_s_bounce)

#define METAL_SSM_MLX_DELTANET_DECODE_STEP_CALL(q_in, k_in, v_in, g_in, beta_in, state_in, params, out, next_state) \
    deltanet_decode_step_impl( \
        MA_IO_CONST_PTR(q_in), MA_IO_CONST_PTR(k_in), MA_IO_CONST_PTR(v_in), \
        MA_IO_CONST_PTR(g_in), MA_IO_CONST_PTR(beta_in), MA_IO_CONST_PTR(state_in), \
        MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(next_state), \
        threadgroup_position_in_grid, thread_position_in_threadgroup)

#define METAL_SSM_MLX_DELTANET_RECOMPUTE_BWD_CALL(q_in, k_in, v_in, g_in, beta_in, init_state, dout, dfinal_state, ckpt_state, ckpt_scales, ckpt_anchors, seq_id, chunk_has_boundary, params, dq_f32, dk_f32, dv, dg_f32, dbeta_f32, dinit_state_f32) \
    threadgroup float _ma_s_sub_ckpt[8 * DELTANET_BWD_VTILE * D_STATE]; \
    threadgroup float _ma_s_qk[2 * D_STATE]; \
    threadgroup float _ma_s_vec_v[32]; \
    threadgroup float _ma_s_red[512]; \
    deltanet_recompute_bwd_impl( \
        MA_IO_CONST_PTR(q_in), MA_IO_CONST_PTR(k_in), MA_IO_CONST_PTR(v_in), \
        MA_IO_CONST_PTR(g_in), MA_IO_CONST_PTR(beta_in), MA_IO_CONST_PTR(init_state), \
        MA_IO_CONST_PTR(dout), MA_IO_CONST_PTR(dfinal_state), \
        MA_CONST_PTR(void, ckpt_state), MA_CONST_PTR(half, ckpt_scales), \
        MA_CONST_PTR(float, ckpt_anchors), MA_CONST_PTR(int, seq_id), \
        MA_CONST_PTR(uchar, chunk_has_boundary), MA_CONST_PTR(uint, params), \
        (device float*)(dq_f32), (device float*)(dk_f32), MA_IO_PTR(dv), \
        (device float*)(dg_f32), (device float*)(dbeta_f32), (device float*)(dinit_state_f32), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, \
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup, \
        _ma_s_sub_ckpt, _ma_s_qk, _ma_s_vec_v, _ma_s_red)

#define METAL_SSM_MLX_DELTANET_QUANT_DECODE_STEP_CALL(u_in, qweight, w_scales, w_zeros, q_in, k_in, g_in, beta_in, state_in, params, out, next_state) \
    deltanet_quant_decode_step_impl( \
        MA_IO_CONST_PTR(u_in), MA_CONST_PTR(uchar, qweight), MA_CONST_PTR(half, w_scales), \
        MA_CONST_PTR(half, w_zeros), MA_IO_CONST_PTR(q_in), MA_IO_CONST_PTR(k_in), \
        MA_IO_CONST_PTR(g_in), MA_IO_CONST_PTR(beta_in), MA_IO_CONST_PTR(state_in), \
        MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(next_state), \
        threadgroup_position_in_grid, thread_position_in_threadgroup)

#define METAL_SSM_MLX_DELTANET_BLOCK_DECODE_STEP_CALL(qkv, a_in, b_in, conv_state, conv_weight, conv_bias, A, dt_bias, state_in, params, out, next_conv, next_state) \
    threadgroup float _ma_s_blk_qk[2 * D_STATE + 2]; \
    deltanet_block_decode_step_impl( \
        MA_IO_CONST_PTR(qkv), MA_IO_CONST_PTR(a_in), MA_IO_CONST_PTR(b_in), \
        MA_IO_CONST_PTR(conv_state), MA_IO_CONST_PTR(conv_weight), MA_IO_CONST_PTR(conv_bias), \
        MA_CONST_PTR(float, A), MA_CONST_PTR(float, dt_bias), MA_IO_CONST_PTR(state_in), \
        MA_CONST_PTR(uint, params), MA_IO_PTR(out), MA_IO_PTR(next_conv), MA_IO_PTR(next_state), \
        threadgroup_position_in_grid, thread_position_in_threadgroup, _ma_s_blk_qk)

// -----------------------------------------------------------------------------
// PyTorch MPS Kernel Entry Wrappers (METAL_SSM_TORCH_KERNEL == 1)
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void deltanet_wy_solve_fwd(
    const device IOStorageT* k_in [[buffer(0)]],
    const device IOStorageT* v_in [[buffer(1)]],
    const device IOStorageT* g_in [[buffer(2)]],
    const device IOStorageT* beta_in [[buffer(3)]],
    const device int* seq_id [[buffer(4)]],
    const device uint* params [[buffer(5)]],
    device float* W_out [[buffer(6)]],
    device float* U_out [[buffer(7)]],
    device float* gamma_out [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float s_A[4096];
    deltanet_wy_solve_fwd_impl(
        k_in, v_in, g_in, beta_in, seq_id, params, W_out, U_out, gamma_out, tgid, tid, s_A);
}

kernel void deltanet_inter_chunk_fwd(
    const device IOStorageT* q_in [[buffer(0)]],
    const device IOStorageT* k_in [[buffer(1)]],
    const device IOStorageT* v_in [[buffer(2)]],
    const device IOStorageT* g_in [[buffer(3)]],
    const device IOStorageT* beta_in [[buffer(4)]],
    const device float* W_in [[buffer(5)]],
    const device float* U_in [[buffer(6)]],
    const device float* gamma_in [[buffer(7)]],
    const device IOStorageT* init_state [[buffer(8)]],
    const device int* seq_id [[buffer(9)]],
    const device uchar* chunk_has_boundary [[buffer(10)]],
    const device uint* params [[buffer(11)]],
    device float* v_new_out [[buffer(12)]],
    device float* out_inter [[buffer(13)]],
    device IOStorageT* final_state [[buffer(14)]],
    device uchar* ckpt_state [[buffer(15)]],
    device half* ckpt_scales [[buffer(16)]],
    device float* ckpt_anchors [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float s_state_vk[B_OUT * D_STATE];
    threadgroup float s_qk[2 * D_STATE];
    threadgroup float s_gamma[128];
    deltanet_inter_chunk_fwd_impl(
        q_in, k_in, v_in, g_in, beta_in, W_in, U_in, gamma_in, init_state,
        seq_id, chunk_has_boundary, params, v_new_out, out_inter, final_state,
        reinterpret_cast<device void*>(ckpt_state), ckpt_scales, ckpt_anchors,
        tgid, tid, s_state_vk, s_qk, s_gamma);
}

kernel void deltanet_fused_chunk_fwd(
    const device IOStorageT* q_in [[buffer(0)]],
    const device IOStorageT* k_in [[buffer(1)]],
    const device IOStorageT* v_in [[buffer(2)]],
    const device IOStorageT* g_in [[buffer(3)]],
    const device IOStorageT* beta_in [[buffer(4)]],
    const device float* W_in [[buffer(5)]],
    const device float* U_in [[buffer(6)]],
    const device float* gamma_in [[buffer(7)]],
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
    threadgroup float s_state_vk[DELTANET_FUSED_BOUT * D_STATE];
    threadgroup float s_qk_scores[1024];
    threadgroup float s_vnew_sub[1024];
    threadgroup float s_qk_vec[2 * D_STATE];
    threadgroup float s_gamma[128];
    threadgroup float s_bounce[256];
    deltanet_fused_chunk_fwd_impl(
        q_in, k_in, v_in, g_in, beta_in, W_in, U_in, gamma_in, init_state,
        seq_id, chunk_has_boundary, params, out, final_state,
        reinterpret_cast<device void*>(ckpt_state), ckpt_scales, ckpt_anchors,
        tgid, tid, simd_lane, simd_id,
        s_state_vk, s_qk_scores, s_vnew_sub, s_qk_vec, s_gamma, s_bounce);
}

kernel void deltanet_decode_step(
    const device IOStorageT* q_in [[buffer(0)]],
    const device IOStorageT* k_in [[buffer(1)]],
    const device IOStorageT* v_in [[buffer(2)]],
    const device IOStorageT* g_in [[buffer(3)]],
    const device IOStorageT* beta_in [[buffer(4)]],
    const device IOStorageT* state_in [[buffer(5)]],
    const device uint* params [[buffer(6)]],
    device IOStorageT* out [[buffer(7)]],
    device IOStorageT* next_state [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    deltanet_decode_step_impl(
        q_in, k_in, v_in, g_in, beta_in, state_in, params, out, next_state, tgid, tid);
}

kernel void deltanet_recompute_bwd(
    const device IOStorageT* q_in [[buffer(0)]],
    const device IOStorageT* k_in [[buffer(1)]],
    const device IOStorageT* v_in [[buffer(2)]],
    const device IOStorageT* g_in [[buffer(3)]],
    const device IOStorageT* beta_in [[buffer(4)]],
    const device IOStorageT* init_state [[buffer(5)]],
    const device IOStorageT* dout [[buffer(6)]],
    const device IOStorageT* dfinal_state [[buffer(7)]],
    const device uchar* ckpt_state [[buffer(8)]],
    const device half* ckpt_scales [[buffer(9)]],
    const device float* ckpt_anchors [[buffer(10)]],
    const device int* seq_id [[buffer(11)]],
    const device uchar* chunk_has_boundary [[buffer(12)]],
    const device uint* params [[buffer(13)]],
    device float* dq_f32 [[buffer(14)]],
    device float* dk_f32 [[buffer(15)]],
    device IOStorageT* dv [[buffer(16)]],
    device float* dg_f32 [[buffer(17)]],
    device float* dbeta_f32 [[buffer(18)]],
    device float* dinit_state_f32 [[buffer(19)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_sub_ckpt[8 * DELTANET_BWD_VTILE * D_STATE];
    threadgroup float s_qk[2 * D_STATE];
    threadgroup float s_vec_v[32];
    threadgroup float s_red[512];
    deltanet_recompute_bwd_impl(
        q_in, k_in, v_in, g_in, beta_in, init_state, dout, dfinal_state,
        reinterpret_cast<const device void*>(ckpt_state), ckpt_scales, ckpt_anchors,
        seq_id, chunk_has_boundary, params,
        dq_f32, dk_f32, dv, dg_f32, dbeta_f32, dinit_state_f32,
        tgid, tid, simd_lane, simd_id,
        s_sub_ckpt, s_qk, s_vec_v, s_red);
}

kernel void deltanet_quant_decode_step(
    const device IOStorageT* u_in [[buffer(0)]],
    const device uchar* qweight [[buffer(1)]],
    const device half* w_scales [[buffer(2)]],
    const device half* w_zeros [[buffer(3)]],
    const device IOStorageT* q_in [[buffer(4)]],
    const device IOStorageT* k_in [[buffer(5)]],
    const device IOStorageT* g_in [[buffer(6)]],
    const device IOStorageT* beta_in [[buffer(7)]],
    const device IOStorageT* state_in [[buffer(8)]],
    const device uint* params [[buffer(9)]],
    device IOStorageT* out [[buffer(10)]],
    device IOStorageT* next_state [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    deltanet_quant_decode_step_impl(
        u_in, qweight, w_scales, w_zeros, q_in, k_in, g_in, beta_in, state_in,
        params, out, next_state, tgid, tid);
}

kernel void deltanet_block_decode_step(
    const device IOStorageT* qkv [[buffer(0)]],
    const device IOStorageT* a_in [[buffer(1)]],
    const device IOStorageT* b_in [[buffer(2)]],
    const device IOStorageT* conv_state [[buffer(3)]],
    const device IOStorageT* conv_weight [[buffer(4)]],
    const device IOStorageT* conv_bias [[buffer(5)]],
    const device float* A [[buffer(6)]],
    const device float* dt_bias [[buffer(7)]],
    const device IOStorageT* state_in [[buffer(8)]],
    const device uint* params [[buffer(9)]],
    device IOStorageT* out [[buffer(10)]],
    device IOStorageT* next_conv [[buffer(11)]],
    device IOStorageT* next_state [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float s_qk[2 * D_STATE + 2];
    deltanet_block_decode_step_impl(
        qkv, a_in, b_in, conv_state, conv_weight, conv_bias, A, dt_bias, state_in,
        params, out, next_conv, next_state, tgid, tid, s_qk);
}

#endif  // METAL_SSM_TORCH_KERNEL
