#include "common/traits.h"

// =============================================================================
// rwkv7.metal
//   RWKV-7 ("Goose") generalized delta-rule recurrence, forward and backward,
//   dense (B, T, H, *) or cu_seqlens-packed (1, T_total, H, *) layouts.
//
// Recurrence per (sequence, head), fp32 state S of shape (K, V):
//   sa_t = a_t^T S_{t-1}                                   (V)
//   S_t  = diag(exp(w_t)) S_{t-1} + b_t sa_t^T + k_t v_t^T  (K x V)
//   y_t  = scale * r_t^T S_t                               (V)
// `w` is the log decay (exp is clamped to [-88, 0] like the other ops).
// Every column of S evolves independently: the transition acts on K only.
//
// Inputs r, w, k, a, b: (B, T, H, K); v, y: (B, T, H, V).  K == HEAD_DIM.
// States (init / final / dinit / dfinal): fp32 (Z, H, K, V), Z = B or N seqs.
//
// Forward (rwkv7_fwd): "column" layout.  Threadgroup = RWKV7_FWD_COLS columns x
//   RWKV7_FWD_LPC lanes; each group of LPC lanes owns one column and K/LPC rows of
//   it (row j = e * LPC + lane), so the two reductions over K per step are
//   log2(LPC) xor shuffles.  Wider groups trade fewer rows per lane for more
//   threads; the default below was tuned on M5.  Per-step r/w/k/a/b and
//   v are staged in threadgroup memory RWKV7_FWD_TT steps at a time.
//   Grid: threadgroups (ceil(V/RWKV7_FWD_COLS), H, Z) x RWKV7_FWD_THREADS.
//   With save_ckpt the state before every RWKV7_CKPT_LEN-th step of each
//   sequence is written to `ckpt` (slots, H, K, V) for the backward.
//
// Backward (rwkv7_bwd): "row" layout.  One simdgroup holds all K rows of
//   RWKV7_BWD_SG_COLS columns (lane l owns rows l, l+32, ...), so the reductions over K
//   (sa, dsa, dv) are simd_sums and the gradients for r/w/k/a/b are per-row
//   sums over the threadgroup's columns, finished through threadgroup memory.
//   Device accesses dominate the step time, so each lane touches as few values as it
//   can: the per-column v / dy / dv go through one lane each (simd_broadcast shares
//   them), the replayed state moves as float4 blocks, and the per-row sums are
//   finished four rows at a time.
//   Each checkpoint segment is replayed forward into `scratch` and then
//   walked backward.  Persistent 1D grid of ntg threadgroups x (nsg * 32) walking the
//   (Z, H, ceil(V/RWKV7_BWD_COLS)) groups; scratch holds one replay per threadgroup.
//   `dparts` is (5, B*T, H, K) fp32 for dr, dw, dk, da, db; with several column
//   blocks (CB > 1) they are atomically added into a zeroed buffer.  `dv` is
//   (B*T, H, V) fp32.
//
// Block decode step (rwkv7_block_decode_step): one dispatch for a time-mixing block's
//   single-token step between its projections and o_proj (section 3).
//
// Checkpoint slots: dense  slot = z * ceil(T/L) + m
//                   varlen slot = cu[z] / L + z + m   (fits in T/L + N + 1)
// =============================================================================

#define RWKV7_K HEAD_DIM

constant constexpr uint RWKV7_CKPT_LEN = 64u;
// Forward tiling (columns per threadgroup, lanes per column);
// keep in sync with _RWKV7_FWD_TILING in both backend dispatchers.
// 32 columns x 8 lanes won the M5 sweep for K = 32, 64 and 128 (1.5-1.8x over 4 lanes).
#define RWKV7_FWD_TILE_COLS 32
#define RWKV7_FWD_TILE_LPC 8
#ifndef RWKV7_FWD_COLS_CFG
#define RWKV7_FWD_COLS_CFG RWKV7_FWD_TILE_COLS
#endif
#ifndef RWKV7_FWD_LPC_CFG
#define RWKV7_FWD_LPC_CFG RWKV7_FWD_TILE_LPC
#endif
// Backward tiling (simdgroups per threadgroup, columns per simdgroup): 4 x 4 on M5
// (TIER_ID 3), 8 x 8 elsewhere; keep in sync with _RWKV7_BWD_TILING in the dispatchers.
#if TIER_ID == 3
#define RWKV7_BWD_TILE_SG 4
#define RWKV7_BWD_TILE_COLS 4
#else
#define RWKV7_BWD_TILE_SG 8
#define RWKV7_BWD_TILE_COLS 8
#endif
#ifndef RWKV7_BWD_SG_CFG
#define RWKV7_BWD_SG_CFG RWKV7_BWD_TILE_SG
#endif
#ifndef RWKV7_BWD_SG_COLS_CFG
#define RWKV7_BWD_SG_COLS_CFG RWKV7_BWD_TILE_COLS
#endif
constant constexpr uint RWKV7_FWD_COLS = RWKV7_FWD_COLS_CFG;
constant constexpr uint RWKV7_FWD_LPC = RWKV7_FWD_LPC_CFG;
constant constexpr uint RWKV7_FWD_THREADS = RWKV7_FWD_COLS * RWKV7_FWD_LPC;
constant constexpr uint RWKV7_FWD_TT = 1024u / RWKV7_K;
constant constexpr uint RWKV7_KQ = RWKV7_K / RWKV7_FWD_LPC;
constant constexpr uint RWKV7_BWD_SG_COLS = RWKV7_BWD_SG_COLS_CFG;
constant constexpr uint RWKV7_BWD_MAX_SG = RWKV7_BWD_SG_CFG;
constant constexpr uint RWKV7_BWD_COLS = RWKV7_BWD_SG_COLS * RWKV7_BWD_MAX_SG;
constant constexpr uint RWKV7_R = RWKV7_K / 32u;
// Double-buffered gradient reduction (one barrier per step) when it fits in 32 KB.
constant constexpr uint RWKV7_RED_BUFS = (RWKV7_K <= 64u) ? 2u : 1u;
constant constexpr uint RWKV7_RED_SIZE = RWKV7_RED_BUFS * RWKV7_BWD_MAX_SG * 5u * RWKV7_K;
// scratch per step and simdgroup: R * SG_COLS state values per lane (one contiguous
// block per lane, moved as float4s) + 1 lane-distributed sa
constant constexpr uint RWKV7_SCR_LANE = RWKV7_R * RWKV7_BWD_SG_COLS;
constant constexpr uint RWKV7_SCR_SG = (RWKV7_SCR_LANE + 1u) * 32u;

static_assert(RWKV7_K == 32 || RWKV7_K == 64 || RWKV7_K == 128,
              "rwkv7 kernels support K in {32, 64, 128}");
static_assert(RWKV7_BWD_SG_COLS % 4u == 0u,
              "rwkv7 backward: columns per simdgroup must be a multiple of 4");
static_assert(RWKV7_FWD_LPC >= 4 && RWKV7_FWD_LPC <= 32 && (RWKV7_FWD_LPC & (RWKV7_FWD_LPC - 1)) == 0
              && RWKV7_FWD_LPC <= RWKV7_K && RWKV7_FWD_THREADS <= 1024,
              "rwkv7 forward: lanes per column must be a power of two in [4, min(32, K)]");

template <typename CuPtr>
inline void rwkv7_seq_range(
    CuPtr cu_seqlens,
    uint num_seqs,
    uint z,
    uint T,
    thread uint& bidx,
    thread uint& t0,
    thread uint& t1,
    thread uint& slot0)
{
    if (num_seqs > 0u) {
        bidx = 0u;
        t0 = uint(cu_seqlens[z]);
        t1 = uint(cu_seqlens[z + 1u]);
        slot0 = t0 / RWKV7_CKPT_LEN + z;
    } else {
        bidx = z;
        t0 = 0u;
        t1 = T;
        slot0 = z * ((T + RWKV7_CKPT_LEN - 1u) / RWKV7_CKPT_LEN);
    }
}

// -----------------------------------------------------------------------------
// 1. Forward
//   params: [0] B, [1] T, [2] H, [3] V, [4] num_seqs (0 = dense),
//           [5] has_init, [6] save_ckpt, [7] scale bits,
//           [8] aug: identity columns prepended to the state (chunk transitions),
//           [9] y_f32: write outputs to the fp32 `y_f32` instead of `y`
//   With aug > 0 the state has V = aug + V_in columns: the first aug start as the
//   identity and see v = 0, so the final state is [P | S_v] (P the product of the
//   transitions) and the outputs are [r^T P_t | y_t].  v / init use V_in columns.
// -----------------------------------------------------------------------------

template <typename InPtr, typename InitPtr, typename CuPtr, typename ParamsPtr>
inline void rwkv7_fwd_impl(
    InPtr r,
    InPtr w,
    InPtr k,
    InPtr v,
    InPtr a,
    InPtr b,
    InitPtr init_state,
    CuPtr cu_seqlens,
    ParamsPtr params,
    device IOStorageT* y,
    device float* y_f32,
    device float* final_state,
    device float* ckpt,
    uint3 tgid,
    uint tid,
    threadgroup float* s_r,
    threadgroup float* s_w,
    threadgroup float* s_k,
    threadgroup float* s_a,
    threadgroup float* s_b,
    threadgroup float* s_v)
{
    const uint T = params[1];
    const uint H = params[2];
    const uint V = params[3];
    const uint num_seqs = params[4];
    const bool has_init = params[5] != 0u;
    const bool save_ckpt = params[6] != 0u;
    const float scale = as_type<float>(params[7]);
    const uint aug = params[8];
    const bool out_f32 = params[9] != 0u;
    const uint Vin = V - aug;

    const uint cb = tgid.x;
    const uint h = tgid.y;
    const uint z = tgid.z;
    uint bidx, t0, t1, slot0;
    rwkv7_seq_range(cu_seqlens, num_seqs, z, T, bidx, t0, t1, slot0);

    const uint col_local = tid / RWKV7_FWD_LPC;
    const uint q = tid % RWKV7_FWD_LPC;
    const uint c = cb * RWKV7_FWD_COLS + col_local;
    const bool active = c < V;
    const ulong state_base = (ulong(z) * H + h) * RWKV7_K * V;
    const ulong init_base = (ulong(z) * H + h) * RWKV7_K * Vin;

    float s[RWKV7_KQ];
    for (uint e = 0; e < RWKV7_KQ; ++e) {
        const uint j = e * RWKV7_FWD_LPC + q;
        if (c < aug) {
            s[e] = (j == c) ? 1.0f : 0.0f;
        } else {
            s[e] = (has_init && active)
                ? float(init_state[init_base + ulong(j) * Vin + (c - aug)])
                : 0.0f;
        }
    }

    for (uint tt0 = t0; tt0 < t1; tt0 += RWKV7_FWD_TT) {
        const uint nt = min(RWKV7_FWD_TT, t1 - tt0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < nt * RWKV7_K; idx += RWKV7_FWD_THREADS) {
            const uint i = idx / RWKV7_K;
            const uint j = idx % RWKV7_K;
            const ulong g = ((ulong(bidx) * T + tt0 + i) * H + h) * RWKV7_K + j;
            s_r[idx] = io_to_float(r[g]) * scale;
            s_w[idx] = safe_exp(io_to_float(w[g]));
            s_k[idx] = io_to_float(k[g]);
            s_a[idx] = io_to_float(a[g]);
            s_b[idx] = io_to_float(b[g]);
        }
        for (uint idx = tid; idx < nt * RWKV7_FWD_COLS; idx += RWKV7_FWD_THREADS) {
            const uint i = idx / RWKV7_FWD_COLS;
            const uint cc = cb * RWKV7_FWD_COLS + idx % RWKV7_FWD_COLS;
            s_v[idx] = (cc < V && cc >= aug)
                ? io_to_float(v[((ulong(bidx) * T + tt0 + i) * H + h) * Vin + (cc - aug)])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < nt; ++i) {
            const uint tl = tt0 + i - t0;
            if (save_ckpt && active && (tl % RWKV7_CKPT_LEN) == 0u) {
                const ulong slot = slot0 + tl / RWKV7_CKPT_LEN;
                const ulong cbase = (slot * H + h) * RWKV7_K * V + c;
                for (uint e = 0; e < RWKV7_KQ; ++e) {
                    ckpt[cbase + ulong(e * RWKV7_FWD_LPC + q) * V] = s[e];
                }
            }
            const uint row = i * RWKV7_K;
            float sa = 0.0f;
            for (uint e = 0; e < RWKV7_KQ; ++e) {
                sa = fma(s_a[row + e * RWKV7_FWD_LPC + q], s[e], sa);
            }
            for (ushort m = 1; m < RWKV7_FWD_LPC; m <<= 1) {
                sa += simd_shuffle_xor(sa, m);
            }
            const float vv = s_v[i * RWKV7_FWD_COLS + col_local];
            float yv = 0.0f;
            for (uint e = 0; e < RWKV7_KQ; ++e) {
                const uint j = row + e * RWKV7_FWD_LPC + q;
                s[e] = fma(s[e], s_w[j], fma(s_b[j], sa, s_k[j] * vv));
                yv = fma(s_r[j], s[e], yv);
            }
            for (ushort m = 1; m < RWKV7_FWD_LPC; m <<= 1) {
                yv += simd_shuffle_xor(yv, m);
            }
            if (active && q == 0u) {
                const ulong yo = ((ulong(bidx) * T + tt0 + i) * H + h) * V + c;
                if (out_f32) {
                    y_f32[yo] = yv;
                } else {
                    y[yo] = float_to_io(yv);
                }
            }
        }
    }

    if (active) {
        for (uint e = 0; e < RWKV7_KQ; ++e) {
            final_state[state_base + ulong(e * RWKV7_FWD_LPC + q) * V + c] = s[e];
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Backward
//   params: [0] B, [1] T, [2] H, [3] V, [4] num_seqs (0 = dense),
//           [5] has_dfinal, [6] CB (column blocks), [7] scale bits,
//           [8] threadgroups in the (persistent, 1D) grid, [9] ckpt_by_seq
// -----------------------------------------------------------------------------

template <typename InPtr, typename DfPtr, typename CuPtr, typename CkptPtr, typename ParamsPtr>
inline void rwkv7_bwd_group(
    InPtr r,
    InPtr w,
    InPtr k,
    InPtr v,
    InPtr a,
    InPtr b,
    InPtr dy,
    DfPtr dfinal,
    CuPtr cu_seqlens,
    CkptPtr ckpt,
    ParamsPtr params,
    device float* dparts,
    device float* dv,
    device float* dinit,
    device float* scratch,
    uint cb,
    uint h,
    uint z,
    uint slot,
    uint lane,
    uint sg,
    uint nsg,
    threadgroup float* red)
{
    const uint T = params[1];
    const uint H = params[2];
    const uint V = params[3];
    const uint num_seqs = params[4];
    const bool has_dfinal = params[5] != 0u;
    const uint CB = params[6];
    const float scale = as_type<float>(params[7]);
    const bool ckpt_by_seq = params[9] != 0u;

    uint bidx, t0, t1, slot0;
    rwkv7_seq_range(cu_seqlens, num_seqs, z, T, bidx, t0, t1, slot0);
    if (ckpt_by_seq) {
        slot0 = z;
    }

    const uint B = params[0];
    const ulong BT = (num_seqs > 0u) ? ulong(T) : ulong(B) * T;
    const ulong q_stride = BT * H * RWKV7_K;
    const uint nthreads = nsg * 32u;
    const uint tid = sg * 32u + lane;

    const uint c0 = cb * RWKV7_BWD_COLS + sg * RWKV7_BWD_SG_COLS;
    bool col_ok[RWKV7_BWD_SG_COLS];
    for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
        col_ok[i] = (c0 + i) < V;
    }

    // Lane i < SG_COLS loads / stores the per-column values (v, dy, dv) of column i
    // and shares them with simd_broadcast: one device access per step, not one per column.
    const bool col_mine = lane < RWKV7_BWD_SG_COLS && (c0 + lane) < V;

    const ulong state_base = (ulong(z) * H + h) * RWKV7_K * V;
    const ulong g_tg = slot;
    // scratch: [g][tl][sg][ [lane][(r, i)] | sa[lane] ]
    const ulong scr_step = ulong(RWKV7_BWD_MAX_SG) * RWKV7_SCR_SG;
    device float* scr = scratch + g_tg * RWKV7_CKPT_LEN * scr_step
        + ulong(sg) * RWKV7_SCR_SG;
    constexpr uint SA_OFF = RWKV7_SCR_LANE * 32u;
    constexpr uint C4 = RWKV7_BWD_SG_COLS / 4u;
    uint red_buf = 0u;

    float sp[RWKV7_R][RWKV7_BWD_SG_COLS];
    float ds[RWKV7_R][RWKV7_BWD_SG_COLS];
    for (uint rr = 0; rr < RWKV7_R; ++rr) {
        const uint j = lane + 32u * rr;
        for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
            ds[rr][i] = (has_dfinal && col_ok[i])
                ? float(dfinal[state_base + ulong(j) * V + c0 + i])
                : 0.0f;
        }
    }

    const uint len = t1 - t0;
    const int nseg = int((len + RWKV7_CKPT_LEN - 1u) / RWKV7_CKPT_LEN);
    for (int m = nseg - 1; m >= 0; --m) {
        const uint ts = t0 + uint(m) * RWKV7_CKPT_LEN;
        const uint n = min(RWKV7_CKPT_LEN, t1 - ts);
        const ulong cbase = (ulong(slot0 + uint(m)) * H + h) * RWKV7_K * V;
        for (uint rr = 0; rr < RWKV7_R; ++rr) {
            const uint j = lane + 32u * rr;
            for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
                sp[rr][i] = col_ok[i] ? ckpt[cbase + ulong(j) * V + c0 + i] : 0.0f;
            }
        }

        // Phase A: replay the segment, saving S_{t-1} for every step.
        for (uint i_t = 0; i_t < n; ++i_t) {
            const ulong tok = ulong(bidx) * T + ts + i_t;
            const ulong rowg = (tok * H + h) * RWKV7_K + lane;
            const ulong colg = (tok * H + h) * V + c0;
            device float* scr_t = scr + ulong(i_t) * scr_step;
            device packed_float4* scr_s = reinterpret_cast<device packed_float4*>(
                scr_t + lane * RWKV7_SCR_LANE);
            for (uint rr = 0; rr < RWKV7_R; ++rr) {
                for (uint i4 = 0; i4 < C4; ++i4) {
                    scr_s[rr * C4 + i4] = float4(
                        sp[rr][4u * i4], sp[rr][4u * i4 + 1u],
                        sp[rr][4u * i4 + 2u], sp[rr][4u * i4 + 3u]);
                }
            }
            const float v_mine = col_mine ? io_to_float(v[colg + lane]) : 0.0f;
            float vv[RWKV7_BWD_SG_COLS];
            for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
                vv[i] = simd_broadcast(v_mine, ushort(i));
            }
            float ar[RWKV7_R], wr[RWKV7_R], br[RWKV7_R], kr[RWKV7_R];
            for (uint rr = 0; rr < RWKV7_R; ++rr) {
                ar[rr] = io_to_float(a[rowg + 32u * rr]);
                wr[rr] = safe_exp(io_to_float(w[rowg + 32u * rr]));
                br[rr] = io_to_float(b[rowg + 32u * rr]);
                kr[rr] = io_to_float(k[rowg + 32u * rr]);
            }
            float sa_mine = 0.0f;
            for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
                float part = 0.0f;
                for (uint rr = 0; rr < RWKV7_R; ++rr) {
                    part = fma(ar[rr], sp[rr][i], part);
                }
                const float sa = simd_sum(part);
                sa_mine = (lane == i) ? sa : sa_mine;
                for (uint rr = 0; rr < RWKV7_R; ++rr) {
                    sp[rr][i] = fma(sp[rr][i], wr[rr], fma(br[rr], sa, kr[rr] * vv[i]));
                }
            }
            scr_t[SA_OFF + lane] = sa_mine;
        }

        // Phase B: walk the segment backward.
        for (int i_t = int(n) - 1; i_t >= 0; --i_t) {
            const ulong tok = ulong(bidx) * T + ts + uint(i_t);
            const ulong rowg = (tok * H + h) * RWKV7_K + lane;
            const ulong colg = (tok * H + h) * V + c0;
            device const float* scr_t = scr + ulong(i_t) * scr_step;

            const float v_mine = col_mine ? io_to_float(v[colg + lane]) : 0.0f;
            const float gy_mine = col_mine ? io_to_float(dy[colg + lane]) : 0.0f;
            float vv[RWKV7_BWD_SG_COLS], gy[RWKV7_BWD_SG_COLS];
            for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
                vv[i] = simd_broadcast(v_mine, ushort(i));
                gy[i] = simd_broadcast(gy_mine, ushort(i));
            }
            float rr_s[RWKV7_R], ar[RWKV7_R], wr[RWKV7_R], wm[RWKV7_R], br[RWKV7_R], kr[RWKV7_R];
            for (uint rr = 0; rr < RWKV7_R; ++rr) {
                const float lw = io_to_float(w[rowg + 32u * rr]);
                rr_s[rr] = io_to_float(r[rowg + 32u * rr]) * scale;
                ar[rr] = io_to_float(a[rowg + 32u * rr]);
                wr[rr] = safe_exp(lw);
                wm[rr] = (lw > 0.0f || lw < -88.0f) ? 0.0f : 1.0f;
                br[rr] = io_to_float(b[rowg + 32u * rr]);
                kr[rr] = io_to_float(k[rowg + 32u * rr]);
            }

            float p_r[RWKV7_R], p_w[RWKV7_R], p_k[RWKV7_R], p_a[RWKV7_R], p_b[RWKV7_R];
            for (uint rr = 0; rr < RWKV7_R; ++rr) {
                p_r[rr] = 0.0f; p_w[rr] = 0.0f; p_k[rr] = 0.0f; p_a[rr] = 0.0f; p_b[rr] = 0.0f;
            }

            const float sa_mine = scr_t[SA_OFF + lane];
            device const packed_float4* scr_s = reinterpret_cast<device const packed_float4*>(
                scr_t + lane * RWKV7_SCR_LANE);
            for (uint rr = 0; rr < RWKV7_R; ++rr) {
                for (uint i4 = 0; i4 < C4; ++i4) {
                    const float4 s4 = scr_s[rr * C4 + i4];
                    sp[rr][4u * i4] = s4.x;
                    sp[rr][4u * i4 + 1u] = s4.y;
                    sp[rr][4u * i4 + 2u] = s4.z;
                    sp[rr][4u * i4 + 3u] = s4.w;
                }
            }
            float dv_mine = 0.0f;
            for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
                const float sa = simd_broadcast(sa_mine, ushort(i));
                float pdsa = 0.0f;
                float pdv = 0.0f;
                for (uint rr = 0; rr < RWKV7_R; ++rr) {
                    const float st = fma(sp[rr][i], wr[rr], fma(br[rr], sa, kr[rr] * vv[i]));
                    p_r[rr] = fma(st, gy[i], p_r[rr]);
                    const float d = fma(rr_s[rr], gy[i], ds[rr][i]);
                    ds[rr][i] = d;
                    p_k[rr] = fma(d, vv[i], p_k[rr]);
                    p_b[rr] = fma(d, sa, p_b[rr]);
                    p_w[rr] = fma(d, sp[rr][i], p_w[rr]);
                    pdsa = fma(br[rr], d, pdsa);
                    pdv = fma(kr[rr], d, pdv);
                }
                const float dsa = simd_sum(pdsa);
                const float dvi = simd_sum(pdv);
                dv_mine = (lane == i) ? dvi : dv_mine;
                for (uint rr = 0; rr < RWKV7_R; ++rr) {
                    p_a[rr] = fma(sp[rr][i], dsa, p_a[rr]);
                    ds[rr][i] = fma(wr[rr], ds[rr][i], ar[rr] * dsa);
                }
            }

            if (col_mine) {
                dv[colg + lane] = dv_mine;
            }

            // Finish the per-row sums over this threadgroup's columns.
            threadgroup float* rb = red + red_buf * (RWKV7_BWD_MAX_SG * 5u * RWKV7_K);
            for (uint rr = 0; rr < RWKV7_R; ++rr) {
                const uint j = lane + 32u * rr;
                rb[(sg * 5u + 0u) * RWKV7_K + j] = p_r[rr] * scale;
                rb[(sg * 5u + 1u) * RWKV7_K + j] = p_w[rr] * wr[rr] * wm[rr];
                rb[(sg * 5u + 2u) * RWKV7_K + j] = p_k[rr];
                rb[(sg * 5u + 3u) * RWKV7_K + j] = p_a[rr];
                rb[(sg * 5u + 4u) * RWKV7_K + j] = p_b[rr];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Four rows at a time: 5 * K / 4 float4 sums spread over the first threads.
            for (uint idx = tid; idx < 5u * (RWKV7_K / 4u); idx += nthreads) {
                const uint qq = idx / (RWKV7_K / 4u);
                const uint j = 4u * (idx % (RWKV7_K / 4u));
                float4 acc = float4(0.0f);
                for (uint s2 = 0; s2 < nsg; ++s2) {
                    acc += float4(*reinterpret_cast<threadgroup const packed_float4*>(
                        rb + (s2 * 5u + qq) * RWKV7_K + j));
                }
                device float* dst = dparts + ulong(qq) * q_stride + (tok * H + h) * RWKV7_K + j;
                if (CB == 1u) {
                    *reinterpret_cast<device packed_float4*>(dst) = acc;
                } else {
                    for (uint e = 0; e < 4u; ++e) {
                        atomic_fetch_add_explicit(
                            reinterpret_cast<device atomic_float*>(dst + e), acc[e],
                            memory_order_relaxed);
                    }
                }
            }
            if (RWKV7_RED_BUFS == 1u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            red_buf = (red_buf + 1u) % RWKV7_RED_BUFS;
        }
    }

    for (uint rr = 0; rr < RWKV7_R; ++rr) {
        const uint j = lane + 32u * rr;
        for (uint i = 0; i < RWKV7_BWD_SG_COLS; ++i) {
            if (col_ok[i]) {
                dinit[state_base + ulong(j) * V + c0 + i] = ds[rr][i];
            }
        }
    }
}

// Persistent grid: params[8] threadgroups walk the (z, h, cb) groups, each reusing
// its own scratch slot, so scratch does not grow with the number of groups.
// params[9] ckpt_by_seq: `ckpt` holds one start state per sequence (every sequence
// fits in one checkpoint segment), indexed by sequence instead of slot.
template <typename InPtr, typename DfPtr, typename CuPtr, typename CkptPtr, typename ParamsPtr>
inline void rwkv7_bwd_impl(
    InPtr r,
    InPtr w,
    InPtr k,
    InPtr v,
    InPtr a,
    InPtr b,
    InPtr dy,
    DfPtr dfinal,
    CuPtr cu_seqlens,
    CkptPtr ckpt,
    ParamsPtr params,
    device float* dparts,
    device float* dv,
    device float* dinit,
    device float* scratch,
    uint3 tgid,
    uint lane,
    uint sg,
    uint nsg,
    threadgroup float* red)
{
    const uint H = params[2];
    const uint num_seqs = params[4];
    const uint CB = params[6];
    const uint ntg = params[8];
    const uint Z = (num_seqs > 0u) ? num_seqs : params[0];
    const uint total = Z * H * CB;
    for (uint g = tgid.x; g < total; g += ntg) {
        const uint cb = g % CB;
        const uint h = (g / CB) % H;
        const uint z = g / (CB * H);
        rwkv7_bwd_group(
            r, w, k, v, a, b, dy, dfinal, cu_seqlens, ckpt, params,
            dparts, dv, dinit, scratch, cb, h, z, tgid.x, lane, sg, nsg, red);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// 3. Fused Block Decode Step (rwkv7_block_decode_step_impl, T = 1)
//   One dispatch for everything between the projections and o_proj of an RWKV-7
//   time-mixing block for one token, per (batch, head):
//     w   = w_scale * sigmoid(w_in)                  log decay
//     a   = sigmoid(a_in)                            in-context learning rate
//     v   = v + (v_first - v) * sigmoid(v_gate)      (has_vmix)
//     kk  = normalize(k * k_k)                       (L2 over K, eps 1e-12)
//     k   = k * (1 + (a - 1) * k_a)
//     S_t = diag(exp(w)) S_{t-1} - (kk * a) (kk^T S_{t-1}) + k v^T
//     y   = r^T S_t
//     y   = GroupNorm(y) over the head's V values     (has_norm; weight / bias optional)
//     out = (y + (sum_j r_j k_j r_k_j) * v) * g      (g: has_gate)
//   r, w_in, k, a_in: (B, H * K); v, v_first, v_gate, g, out: (B, H * V);
//   k_k, k_a, r_k: (H * K); norm_weight, norm_bias: (H * V); state: fp32 (B, H, K, V).
//   Launch: one threadgroup of nsg simdgroups per (batch, head), grid (32 * nsg, H, B).
//   Simdgroup 0 prepares the head's K-vectors in threadgroup memory; then simdgroup s
//   owns the state columns s, s + nsg, ... (lane l holds rows l, l + 32, ...), so both
//   reductions over K are simd_sums; y and v pass through threadgroup memory for the
//   norm, which every simdgroup reduces for itself.
//   The five parameter vectors are read in the IO dtype or, per vector, as fp32 (a model
//   that keeps its parameters in fp32 under half-precision IO passes them unrounded).
//   params: [0] B, [1] H, [2] V, [3] w_scale bits, [4] has_vmix, [5] has_norm,
//           [6] has_norm_weight, [7] has_norm_bias, [8] norm_eps bits, [9] has_gate,
//           [10] fp32 parameter mask: bit 0 k_k, 1 k_a, 2 r_k, 3 norm_weight, 4 norm_bias
// -----------------------------------------------------------------------------

constant constexpr uint RWKV7_BLK_MAX_V = 1024u;
// Threadgroup K-vectors: r, exp(w), k, kk, kk * a, then the output-correction scalar.
constant constexpr uint RWKV7_BLK_VEC = 5u * RWKV7_K + 1u;

template <typename ParPtr>
inline float rwkv7_blk_param(ParPtr p, uint idx, bool is_f32)
{
    return is_f32 ? MA_CONST_PTR(float, p)[idx] : io_to_float(p[idx]);
}

template <
    typename InPtr,
    typename GPtr,
    typename VfPtr,
    typename VgPtr,
    typename StPtr,
    typename ParPtr,
    typename NwPtr,
    typename NbPtr,
    typename ParamsPtr>
inline void rwkv7_block_decode_step_impl(
    InPtr r,
    InPtr w_in,
    InPtr k,
    InPtr v,
    InPtr a_in,
    GPtr g,
    VfPtr v_first,
    VgPtr v_gate,
    StPtr state_in,
    ParPtr k_k,
    ParPtr k_a,
    ParPtr r_k,
    NwPtr norm_weight,
    NbPtr norm_bias,
    ParamsPtr params,
    device IOStorageT* out,
    device float* next_state,
    uint3 tgid,
    uint lane,
    uint sg,
    uint nsg,
    threadgroup float* s_vec,
    threadgroup float* s_y,
    threadgroup float* s_v)
{
    const uint batch = params[0];
    const uint H = params[1];
    const uint V = params[2];
    const float w_scale = as_type<float>(params[3]);
    const bool has_vmix = params[4] != 0u;
    const bool has_norm = params[5] != 0u;
    const bool has_norm_weight = params[6] != 0u;
    const bool has_norm_bias = params[7] != 0u;
    const float norm_eps = as_type<float>(params[8]);
    const bool has_gate = params[9] != 0u;
    const uint f32_mask = params[10];
    const bool kk_f32 = (f32_mask & 1u) != 0u;
    const bool ka_f32 = (f32_mask & 2u) != 0u;
    const bool rk_f32 = (f32_mask & 4u) != 0u;
    const bool nw_f32 = (f32_mask & 8u) != 0u;
    const bool nb_f32 = (f32_mask & 16u) != 0u;

    const uint h = tgid.y;
    const uint b = tgid.z;
    if (b >= batch || h >= H) {
        return;
    }
    const ulong bh = ulong(b) * H + h;
    const ulong k_base = bh * RWKV7_K;
    const ulong v_base = bh * V;
    const uint pk_base = h * RWKV7_K;
    const uint pv_base = h * V;

    if (sg == 0u) {
        float kk_sq = 0.0f;
        float corr = 0.0f;
        for (uint m = lane; m < RWKV7_K; m += 32u) {
            const float r_m = io_to_float(r[k_base + m]);
            const float k_m = io_to_float(k[k_base + m]);
            const float a_m = sigmoid_f32(io_to_float(a_in[k_base + m]));
            const float kk_m = k_m * rwkv7_blk_param(k_k, pk_base + m, kk_f32);
            const float k2_m =
                k_m * fma(a_m - 1.0f, rwkv7_blk_param(k_a, pk_base + m, ka_f32), 1.0f);
            s_vec[m] = r_m;
            s_vec[RWKV7_K + m] = safe_exp(w_scale * sigmoid_f32(io_to_float(w_in[k_base + m])));
            s_vec[2u * RWKV7_K + m] = k2_m;
            s_vec[3u * RWKV7_K + m] = kk_m;
            s_vec[4u * RWKV7_K + m] = a_m;
            kk_sq = fma(kk_m, kk_m, kk_sq);
            corr = fma(r_m * k2_m, rwkv7_blk_param(r_k, pk_base + m, rk_f32), corr);
        }
        const float kk_sc = 1.0f / metal::max(metal::sqrt(simd_sum(kk_sq)), 1.0e-12f);
        corr = simd_sum(corr);
        for (uint m = lane; m < RWKV7_K; m += 32u) {
            const float kk_m = s_vec[3u * RWKV7_K + m] * kk_sc;
            s_vec[3u * RWKV7_K + m] = kk_m;
            s_vec[4u * RWKV7_K + m] *= kk_m;
        }
        if (lane == 0u) {
            s_vec[5u * RWKV7_K] = corr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong st_base = bh * RWKV7_K * V;
    for (uint c = sg; c < V; c += nsg) {
        float vv = 0.0f;
        if (lane == 0u) {
            vv = io_to_float(v[v_base + c]);
            if (has_vmix) {
                const float vf = io_to_float(v_first[v_base + c]);
                vv = fma(vf - vv, sigmoid_f32(io_to_float(v_gate[v_base + c])), vv);
            }
            s_v[c] = vv;
        }
        vv = simd_broadcast_first(vv);

        float s[RWKV7_R];
        float sa = 0.0f;
        for (uint e = 0u; e < RWKV7_R; ++e) {
            const uint m = e * 32u + lane;
            s[e] = state_in[st_base + ulong(m) * V + c];
            sa = fma(s_vec[3u * RWKV7_K + m], s[e], sa);
        }
        sa = -simd_sum(sa);
        float yv = 0.0f;
        for (uint e = 0u; e < RWKV7_R; ++e) {
            const uint m = e * 32u + lane;
            const float s_new = fma(
                s[e], s_vec[RWKV7_K + m],
                fma(s_vec[4u * RWKV7_K + m], sa, s_vec[2u * RWKV7_K + m] * vv));
            next_state[st_base + ulong(m) * V + c] = s_new;
            yv = fma(s_vec[m], s_new, yv);
        }
        yv = simd_sum(yv);
        if (lane == 0u) {
            s_y[c] = yv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = 0.0f;
    float rstd = 1.0f;
    if (has_norm) {
        float acc = 0.0f;
        for (uint c = lane; c < V; c += 32u) {
            acc += s_y[c];
        }
        mean = simd_sum(acc) / float(V);
        acc = 0.0f;
        for (uint c = lane; c < V; c += 32u) {
            const float d = s_y[c] - mean;
            acc = fma(d, d, acc);
        }
        rstd = metal::rsqrt(simd_sum(acc) / float(V) + norm_eps);
    }
    const float corr = s_vec[5u * RWKV7_K];
    for (uint c = sg * 32u + lane; c < V; c += nsg * 32u) {
        float o = (s_y[c] - mean) * rstd;
        if (has_norm_weight) {
            o *= rwkv7_blk_param(norm_weight, pv_base + c, nw_f32);
        }
        if (has_norm_bias) {
            o += rwkv7_blk_param(norm_bias, pv_base + c, nb_f32);
        }
        o = fma(corr, s_v[c], o);
        if (has_gate) {
            o *= io_to_float(g[v_base + c]);
        }
        out[v_base + c] = float_to_io(o);
    }
}

// -----------------------------------------------------------------------------
// PyTorch MPS Kernel Entry Wrappers (METAL_SSM_TORCH_KERNEL == 1)
// -----------------------------------------------------------------------------

#if METAL_SSM_TORCH_KERNEL

kernel void rwkv7_fwd(
    const device IOStorageT* r [[buffer(0)]],
    const device IOStorageT* w [[buffer(1)]],
    const device IOStorageT* k [[buffer(2)]],
    const device IOStorageT* v [[buffer(3)]],
    const device IOStorageT* a [[buffer(4)]],
    const device IOStorageT* b [[buffer(5)]],
    const device float* init_state [[buffer(6)]],
    const device int* cu_seqlens [[buffer(7)]],
    const device uint* params [[buffer(8)]],
    device IOStorageT* y [[buffer(9)]],
    device float* y_f32 [[buffer(10)]],
    device float* final_state [[buffer(11)]],
    device float* ckpt [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float s_r[RWKV7_FWD_TT * RWKV7_K];
    threadgroup float s_w[RWKV7_FWD_TT * RWKV7_K];
    threadgroup float s_k[RWKV7_FWD_TT * RWKV7_K];
    threadgroup float s_a[RWKV7_FWD_TT * RWKV7_K];
    threadgroup float s_b[RWKV7_FWD_TT * RWKV7_K];
    threadgroup float s_v[RWKV7_FWD_TT * RWKV7_FWD_COLS];
    rwkv7_fwd_impl(
        r, w, k, v, a, b, init_state, cu_seqlens, params, y, y_f32, final_state, ckpt,
        tgid, tid.x, s_r, s_w, s_k, s_a, s_b, s_v);
}

kernel void rwkv7_bwd(
    const device IOStorageT* r [[buffer(0)]],
    const device IOStorageT* w [[buffer(1)]],
    const device IOStorageT* k [[buffer(2)]],
    const device IOStorageT* v [[buffer(3)]],
    const device IOStorageT* a [[buffer(4)]],
    const device IOStorageT* b [[buffer(5)]],
    const device IOStorageT* dy [[buffer(6)]],
    const device float* dfinal [[buffer(7)]],
    const device int* cu_seqlens [[buffer(8)]],
    const device float* ckpt [[buffer(9)]],
    const device uint* params [[buffer(10)]],
    device float* dparts [[buffer(11)]],
    device float* dv [[buffer(12)]],
    device float* dinit [[buffer(13)]],
    device float* scratch [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float red[RWKV7_RED_SIZE];
    rwkv7_bwd_impl(
        r, w, k, v, a, b, dy, dfinal, cu_seqlens, ckpt, params,
        dparts, dv, dinit, scratch, tgid, lane, sg, nsg, red);
}

kernel void rwkv7_block_decode_step(
    const device IOStorageT* r [[buffer(0)]],
    const device IOStorageT* w_in [[buffer(1)]],
    const device IOStorageT* k [[buffer(2)]],
    const device IOStorageT* v [[buffer(3)]],
    const device IOStorageT* a_in [[buffer(4)]],
    const device IOStorageT* g [[buffer(5)]],
    const device IOStorageT* v_first [[buffer(6)]],
    const device IOStorageT* v_gate [[buffer(7)]],
    const device float* state_in [[buffer(8)]],
    const device IOStorageT* k_k [[buffer(9)]],
    const device IOStorageT* k_a [[buffer(10)]],
    const device IOStorageT* r_k [[buffer(11)]],
    const device IOStorageT* norm_weight [[buffer(12)]],
    const device IOStorageT* norm_bias [[buffer(13)]],
    const device uint* params [[buffer(14)]],
    device IOStorageT* out [[buffer(15)]],
    device float* next_state [[buffer(16)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float s_vec[RWKV7_BLK_VEC];
    threadgroup float s_y[RWKV7_BLK_MAX_V];
    threadgroup float s_v[RWKV7_BLK_MAX_V];
    rwkv7_block_decode_step_impl(
        r, w_in, k, v, a_in, g, v_first, v_gate, state_in, k_k, k_a, r_k, norm_weight,
        norm_bias, params, out, next_state, tgid, lane, sg, nsg, s_vec, s_y, s_v);
}

#endif  // METAL_SSM_TORCH_KERNEL
