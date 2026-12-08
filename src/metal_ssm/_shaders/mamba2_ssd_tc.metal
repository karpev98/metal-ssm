// =============================================================================
// mamba2_ssd_tc.metal
//   Mamba-2 chunked SSD backward on Metal 4 tensor ops (MetalPerformancePrimitives
//   matmul2d). MLX-only, dense (no cu_seqlens / seq_idx). One threadgroup of four
//   SIMD-groups per (chunk c, group g, batch b) walks the heads of the group in turn.
//
//   Per chunk (local tokens i, j in [0, 64), gamma = inclusive cumsum of dt * A,
//   xs = dt * x, gy = dout * silu(z) or dout):
//     L[i, j]  = j <= i ? exp(gamma_i - gamma_j) : 0
//     M        = (C B^T) * L                                   (threadgroup tile)
//     dxs      = M^T gy + dec_end * (B dh^T)                    (fp32 scratch)
//     y_pre    = M xs + exp_g * (C S0^T)                        (fp32 scratch, HAS_Z)
//     G        = gy xs^T,  W = G * M,  GL = G * L               (GL reuses the tile)
//     dC      += GL B   + exp_g   * (gy S0)                     (summed over the group)
//     dB      += GL^T C + dec_end * (xs dh)                     (summed over the group)
//     dgamma   = rowsum(W) - colsum(W) + exp_g * rowsum(gy * (C S0^T))
//                - dec_end * rowsum(xs * (B dh^T))  (+ chunk-end term at i = 63)
//     da       = reverse cumsum(dgamma)
//   dt is folded into the results instead of materializing xs: G = (gy x^T) diag(dt),
//   M xs = (M diag(dt)) x and xs dh = diag(dt) (x dh). The kernel also finishes
//   dx = dt * dxs + D * gy, dz = dout * (y_pre + D x) * silu'(z),
//   ddt_eff = rowsum(x * dxs) + A * da, and per-chunk partials of dA and dD. The host
//   applies the dt softplus / clamp chain rule and sums the per-chunk partials.
//
//   Launch: threadgroup_size = (128, 1, 1); threadgroups = (num_chunks, ngroups, batch)
//   params: [0] batch [1] t_pad [2] num_chunks [3] nheads [4] ngroups [5] d_mode
//   Threadgroup memory: 64 * 64 + 8 * 64 + HEAD_DIM + 1 floats (<= 18.5 KB).
// =============================================================================

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace ma_tc {

using namespace metal;
using namespace mpp::tensor_ops;

template <typename T>
using dmat_t = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
typedef tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tmat_t;

// Row-major (rows x cols) device view with an arbitrary row stride; extents are (cols, rows).
template <typename T>
inline dmat_t<T> dmat(const device T* ptr, int rows, int cols, int row_stride) {
    return dmat_t<T>(
        const_cast<device T*>(ptr),
        dextents<int32_t, 2>(cols, rows),
        array<int32_t, 2>({1, row_stride}));
}

inline tmat_t tmat64(threadgroup float* ptr) {
    return tmat_t(ptr, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
}

inline void tg_atomic_add(threadgroup float* addr, float val) {
    threadgroup atomic_uint* u = reinterpret_cast<threadgroup atomic_uint*>(addr);
    uint expected = atomic_load_explicit(u, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(
        u, &expected, as_type<uint>(as_type<float>(expected) + val),
        memory_order_relaxed, memory_order_relaxed)) {
    }
}

// Adds per-row sums of fn(row, col, value) over a cooperative tensor's elements into
// s_row, folding consecutive elements of the same row in registers before each atomic.
template <typename CoopT, typename Fn>
inline void coop_row_reduce(thread CoopT& ct, threadgroup float* s_row, Fn fn) {
    int cur_row = -1;
    float acc = 0.0f;
    for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
        if (!ct.is_valid_element(e)) {
            continue;
        }
        auto ix = ct.get_multidimensional_index(e);
        const int col = int(ix[0]);
        const int row = int(ix[1]);
        if (row != cur_row) {
            if (cur_row >= 0) {
                tg_atomic_add(&s_row[cur_row], acc);
            }
            cur_row = row;
            acc = 0.0f;
        }
        acc += fn(row, col, ct[e]);
    }
    if (cur_row >= 0) {
        tg_atomic_add(&s_row[cur_row], acc);
    }
}

// Scales each element of a cooperative tensor by fn(row, col).
template <typename CoopT, typename Fn>
inline void coop_scale(thread CoopT& ct, Fn fn) {
    for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
        if (ct.is_valid_element(e)) {
            auto ix = ct.get_multidimensional_index(e);
            ct[e] *= fn(int(ix[1]), int(ix[0]));
        }
    }
}

inline float decay_exp(float v) {
    return metal::exp(metal::clamp(v, -88.0f, 0.0f));
}

inline float dsilu_f(float v) {
    const float s = 1.0f / (1.0f + metal::exp(-v));
    return s * (1.0f + v * (1.0f - s));
}

template <
    bool RELAXED,
    bool HAS_Z,
    typename TIO,
    typename TGY,
    typename TS0,
    typename APtr,
    typename DPtr,
    typename ZPtr,
    typename ParamsPtr>
inline void mamba2_tc_bwd_impl(
    const device TIO* x,
    const device float* dt_eff,
    APtr A,
    const device TIO* Bm,
    const device TIO* Cm,
    DPtr D,
    ZPtr z,
    const device TIO* dout,
    const device TGY* gy,
    const device TS0* S0,
    const device float* dh,
    ParamsPtr params,
    device TIO* dx,
    device TIO* dz,
    device float* ddt_eff,
    device float* dA_part,
    device float* dD_part,
    device float* dB,
    device float* dC,
    device float* dxs,
    device float* ypre,
    uint3 tgid,
    uint tid,
    threadgroup float* sT,
    threadgroup float* sv)
{
    constexpr int P = HEAD_DIM;
    constexpr int N = D_STATE;
    const uint batch = params[0];
    const uint t_pad = params[1];
    const uint num_chunks = params[2];
    const uint H = params[3];
    const uint G = params[4];
    const uint d_mode = params[5];
    const uint c = tgid.x;
    const uint g = tgid.y;
    const uint b = tgid.z;
    if (c >= num_chunks || g >= G || b >= batch) {
        return;
    }
    const uint hpg = H / G;
    const uint t0 = c * 64u;

    threadgroup float* s_dt = sv;             // dt_eff
    threadgroup float* s_gam = sv + 64;       // gamma
    threadgroup float* s_eg = sv + 128;       // exp(gamma)
    threadgroup float* s_de = sv + 192;       // exp(gamma_end - gamma)
    threadgroup float* s_row = sv + 256;      // rowsum(W) + cross term
    threadgroup float* s_col = sv + 320;      // colsum(W)
    threadgroup float* s_xsu = sv + 384;      // rowsum(x * (B dh^T))
    threadgroup float* s_xd = sv + 448;       // rowsum(x * dxs)
    threadgroup float* s_dD = sv + 512;       // dD partial: [p] (d_mode 2) or [0] (d_mode 1)
    threadgroup float* s_misc = sv + 512 + P; // [0] sum(dh * S0)

    const ulong HP = ulong(H) * P;
    const ulong tok_g = (ulong(b) * t_pad + t0) * G + g;
    auto tC = dmat(Cm + tok_g * N, 64, N, int(G * N));
    auto tB = dmat(Bm + tok_g * N, 64, N, int(G * N));
    auto tDB = dmat(dB + tok_g * N, 64, N, int(G * N));
    auto tDC = dmat(dC + tok_g * N, 64, N, int(G * N));
    auto tT = tmat64(sT);

    // Heads of one group run back to back so dB / dC accumulate without atomics.
    for (uint hh = 0; hh < hpg; ++hh) {
    const uint h = g * hpg + hh;
    const bool first_head = hh == 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const ulong tok_h = (ulong(b) * t_pad + t0) * H + h;
    const ulong st_off = ((ulong(b) * num_chunks + c) * H + h) * ulong(P * N);
    auto tX = dmat(x + tok_h * P, 64, P, int(HP));
    auto tGy = dmat(gy + tok_h * P, 64, P, int(HP));
    auto tS0 = dmat(S0 + st_off, P, N, N);
    auto tDh = dmat(dh + st_off, P, N, N);
    auto tDxs = dmat(dxs + tok_h * P, 64, P, int(HP));
    const device TIO* x_c = x + tok_h * P;
    const device TGY* gy_c = gy + tok_h * P;

    // ---- S1: dt, gamma, decays, zeroed accumulators -----------------------------
    if (tid < 64u) {
        const float dtv = dt_eff[(ulong(b) * t_pad + t0 + tid) * H + h];
        s_dt[tid] = dtv;
        s_gam[tid] = simd_prefix_inclusive_sum(dtv * float(A[h]));
        s_row[tid] = 0.0f;
        s_col[tid] = 0.0f;
        s_xsu[tid] = 0.0f;
        s_xd[tid] = 0.0f;
    }
    for (uint k = tid; k < uint(P) + 1u; k += 128u) {
        s_dD[k] = 0.0f;  // s_dD[P] == s_misc[0]
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32u && tid < 64u) {
        s_gam[tid] += s_gam[31];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        s_eg[tid] = decay_exp(s_gam[tid]);
        s_de[tid] = decay_exp(s_gam[63] - s_gam[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- S2: M = (C B^T) * L into the threadgroup tile ---------------------------
    {
        constexpr auto d = matmul2d_descriptor(64, 64, N, false, true, RELAXED);
        matmul2d<d, execution_simdgroups<4>> op;
        auto ct = op.template get_destination_cooperative_tensor<decltype(tC), decltype(tB), float>();
        op.run(tC, tB, ct);
        for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
            if (ct.is_valid_element(e)) {
                auto ix = ct.get_multidimensional_index(e);
                const int j = int(ix[0]);
                const int i = int(ix[1]);
                sT[i * 64 + j] = (j <= i) ? ct[e] * decay_exp(s_gam[i] - s_gam[j]) : 0.0f;
            }
        }
    }

    // ---- S3: U = B dh^T -> rowsum(x * U); dxs = dec_end * U ----------------------
    {
        constexpr auto d = matmul2d_descriptor(64, P, N, false, true, RELAXED);
        matmul2d<d, execution_simdgroups<4>> op;
        auto ct = op.template get_destination_cooperative_tensor<decltype(tB), decltype(tDh), float>();
        op.run(tB, tDh, ct);
        coop_row_reduce(ct, s_xsu, [&](int j, int p, float u) {
            return float(x_c[ulong(j) * HP + p]) * u;
        });
        coop_scale(ct, [&](int j, int) { return s_de[j]; });
        ct.store(tDxs);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // ---- S4: dxs += M^T gy; then fold dt into the tile (M diag(dt)) --------------
    {
        constexpr auto d = matmul2d_descriptor(
            64, P, 64, true, false, RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<d, execution_simdgroups<4>> op;
        op.run(tT, tGy, tDxs);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint k = tid; k < 4096u; k += 128u) {
        sT[k] *= s_dt[k & 63u];
    }

    // ---- S4b: dx = dt * dxs + D * gy; rowsum(x * dxs); dD partial ----------------
    {
        const device float* dxs_c = dxs + tok_h * P;
        device TIO* dx_c = dx + tok_h * P;
        const uint j = tid >> 1;  // two threads per row
        const uint p0 = (tid & 1u) * uint(P / 2);
        const float D1 = d_mode == 1u ? float(D[h]) : 0.0f;
        float xd = 0.0f;
        float dd1 = 0.0f;
        for (uint p = p0; p < p0 + uint(P / 2); ++p) {
            const ulong off = ulong(j) * HP + p;
            const float v = dxs_c[off];
            const float xv = float(x_c[off]);
            float dval = s_dt[j] * v;
            if (d_mode == 1u) {
                const float gv = float(gy_c[off]);
                dval += D1 * gv;
                dd1 += gv * xv;
            } else if (d_mode == 2u) {
                dval += float(D[ulong(h) * P + p]) * float(gy_c[off]);
            }
            dx_c[off] = TIO(dval);
            xd += xv * v;
        }
        xd += simd_shuffle_xor(xd, 1);
        if ((tid & 1u) == 0u) {
            s_xd[j] = xd;
        }
        if (d_mode == 1u) {
            dd1 = simd_sum(dd1);
            if ((tid & 31u) == 0u) {
                tg_atomic_add(&s_dD[0], dd1);
            }
        } else if (d_mode == 2u) {
            for (uint p = tid; p < uint(P); p += 128u) {
                float acc = 0.0f;
                for (uint jj = 0; jj < 64u; ++jj) {
                    const ulong off = ulong(jj) * HP + p;
                    acc += float(gy_c[off]) * float(x_c[off]);
                }
                s_dD[p] = acc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- S5/S6: y_pre = (M diag(dt)) x + exp_g * (C S0^T); cross term of dgamma -
    if (HAS_Z) {
        auto tY = dmat(ypre + tok_h * P, 64, P, int(HP));
        constexpr auto d = matmul2d_descriptor(64, P, 64, false, false, RELAXED);
        matmul2d<d, execution_simdgroups<4>> op;
        auto ct = op.template get_destination_cooperative_tensor<decltype(tT), decltype(tX), float>();
        op.run(tT, tX, ct);
        ct.store(tY);
        threadgroup_barrier(mem_flags::mem_device);
    }
    {
        constexpr auto d = matmul2d_descriptor(64, P, N, false, true, RELAXED);
        matmul2d<d, execution_simdgroups<4>> op;
        auto ct = op.template get_destination_cooperative_tensor<decltype(tC), decltype(tS0), float>();
        op.run(tC, tS0, ct);
        coop_row_reduce(ct, s_row, [&](int i, int p, float yc) {
            return s_eg[i] * float(gy_c[ulong(i) * HP + p]) * yc;
        });
        if (HAS_Z) {
            auto tY = dmat(ypre + tok_h * P, 64, P, int(HP));
            auto prev = op.template get_destination_cooperative_tensor<decltype(tC), decltype(tS0), float>();
            prev.load(tY);
            for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
                if (ct.is_valid_element(e)) {
                    ct[e] = prev[e] + s_eg[int(ct.get_multidimensional_index(e)[1])] * ct[e];
                }
            }
            ct.store(tY);
        }
    }
    if (HAS_Z) {
        // dz = dout * (y_pre + D x) * silu'(z)
        threadgroup_barrier(mem_flags::mem_device);
        const device float* y_c = ypre + tok_h * P;
        device TIO* dz_c = dz + tok_h * P;
        for (uint k = tid; k < uint(64 * P); k += 128u) {
            const uint j = k / uint(P);
            const uint p = k % uint(P);
            const ulong off = ulong(j) * HP + p;
            float yv = y_c[off];
            if (d_mode == 1u) {
                yv += float(D[h]) * float(x_c[off]);
            } else if (d_mode == 2u) {
                yv += float(D[ulong(h) * P + p]) * float(x_c[off]);
            }
            dz_c[off] = TIO(float(dout[tok_h * P + off]) * yv * dsilu_f(float(z[tok_h * P + off])));
        }
    }

    // ---- S7: G' = gy x^T; W = G' * (M diag(dt)); GL = G' * L * dt_j into the tile -
    {
        constexpr auto d = matmul2d_descriptor(64, 64, P, false, true, RELAXED);
        matmul2d<d, execution_simdgroups<4>> op;
        auto ct = op.template get_destination_cooperative_tensor<decltype(tGy), decltype(tX), float>();
        op.run(tGy, tX, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);  // all readers of M are done
        for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
            if (ct.is_valid_element(e)) {
                auto ix = ct.get_multidimensional_index(e);
                const int idx = int(ix[1]) * 64 + int(ix[0]);
                sT[idx] = ct[e] * sT[idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            float acc = 0.0f;
            for (int j = 0; j < 64; ++j) {
                acc += sT[int(tid) * 64 + j];
            }
            s_row[tid] += acc;
        } else {
            const int j = int(tid) - 64;
            float acc = 0.0f;
            for (int i = 0; i < 64; ++i) {
                acc += sT[i * 64 + j];
            }
            s_col[j] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
            if (ct.is_valid_element(e)) {
                auto ix = ct.get_multidimensional_index(e);
                const int j = int(ix[0]);
                const int i = int(ix[1]);
                sT[i * 64 + j] =
                    (j <= i) ? ct[e] * s_dt[j] * decay_exp(s_gam[i] - s_gam[j]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- S8-S11: dC_head = exp_g (gy S0) + GL B; dB_head = dt dec_end (x dh) + GL^T C
    {
        constexpr auto d = matmul2d_descriptor(64, N, P, false, false, RELAXED);
        matmul2d<d, execution_simdgroups<4>> op;
        auto ct = op.template get_destination_cooperative_tensor<decltype(tGy), decltype(tS0), float>();
        op.run(tGy, tS0, ct);
        coop_scale(ct, [&](int i, int) { return s_eg[i]; });
        if (!first_head) {
            auto prev = op.template get_destination_cooperative_tensor<decltype(tGy), decltype(tS0), float>();
            prev.load(tDC);
            for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
                if (ct.is_valid_element(e)) {
                    ct[e] += prev[e];
                }
            }
        }
        ct.store(tDC);
    }
    {
        constexpr auto d = matmul2d_descriptor(64, N, P, false, false, RELAXED);
        matmul2d<d, execution_simdgroups<4>> op;
        auto ct = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tDh), float>();
        op.run(tX, tDh, ct);
        coop_scale(ct, [&](int j, int) { return s_dt[j] * s_de[j]; });
        if (!first_head) {
            auto prev = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tDh), float>();
            prev.load(tDB);
            for (uint16_t e = 0; e < ct.get_capacity(); ++e) {
                if (ct.is_valid_element(e)) {
                    ct[e] += prev[e];
                }
            }
        }
        ct.store(tDB);
    }
    threadgroup_barrier(mem_flags::mem_device);
    {
        constexpr auto d = matmul2d_descriptor(
            64, N, 64, false, false, RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<d, execution_simdgroups<4>> op;
        op.run(tT, tB, tDC);
    }
    {
        constexpr auto d = matmul2d_descriptor(
            64, N, 64, true, false, RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<d, execution_simdgroups<4>> op;
        op.run(tT, tC, tDB);
    }

    // ---- S12: sum(dh * S0) for the chunk-end term --------------------------------
    {
        const device TS0* s0_c = S0 + st_off;
        const device float* dh_c = dh + st_off;
        float acc = 0.0f;
        for (uint k = tid; k < uint(P * N); k += 128u) {
            acc += dh_c[k] * float(s0_c[k]);
        }
        acc = simd_sum(acc);
        if ((tid & 31u) == 0u) {
            tg_atomic_add(&s_misc[0], acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- S13: dgamma -> da (reverse cumsum); ddt_eff; dA / dD partials ------------
    const ulong ch = (ulong(b) * num_chunks + c) * H + h;
    if (tid == 0u) {
        float end_term = decay_exp(s_gam[63]) * s_misc[0];
        for (int j = 0; j < 64; ++j) {
            end_term += s_de[j] * s_dt[j] * s_xsu[j];
        }
        const float A_h = float(A[h]);
        float run = 0.0f;
        float dA_acc = 0.0f;
        for (int i = 63; i >= 0; --i) {
            float dg = s_row[i] - s_col[i] - s_de[i] * s_dt[i] * s_xsu[i];
            if (i == 63) {
                dg += end_term;
            }
            run += dg;
            dA_acc += s_dt[i] * run;
            ddt_eff[(ulong(b) * t_pad + t0 + uint(i)) * H + h] = s_xd[i] + A_h * run;
        }
        dA_part[ch] = dA_acc;
        if (d_mode == 1u) {
            dD_part[ch] = s_dD[0];
        }
    }
    if (d_mode == 2u) {
        for (uint p = tid; p < uint(P); p += 128u) {
            dD_part[ch * P + p] = s_dD[p];
        }
    }
    }  // heads of the group
}

}  // namespace ma_tc
