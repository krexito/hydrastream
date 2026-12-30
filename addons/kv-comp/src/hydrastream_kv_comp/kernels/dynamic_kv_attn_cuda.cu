/*
 * HydraStream Fused Dynamic-KV Decode Attention CUDA Kernel (sm_80 / sm_89 / sm_120)
 *
 * 100% GLOBAL, 100% DENSE KV-cache stored PERMANENTLY COMPRESSED in HBM (~15x-32x smaller):
 *   - Multi-band Lloyd-Max (4-bit / 3-bit / 2-bit) packed uint8 latent codes + FP16 block-64 scales
 *   - Rank-r RRR projected state h_rrr [N, r_rrr] FP16 (only 16 B/tok per 4-layer group!)
 *   - Sparse 3-bit residual corrections (at ~2-3% high-attention tokens)
 *   - Pre-fused H64 * (U_K / wf_k) and H64 * (U_V / wf_v) matrices -> ZERO Hadamard ops during decode!
 *
 * Inside Split-K FlashDecoding:
 *   - Unpacks 4/3/2-bit latent vector z_t into Shared Memory on the fly
 *   - Reconstructs K_nope(t) = mu_k + z_t @ U_K_fused + h_rrr_t @ Q_K_fused (+ sparse 3-bit corr_k)
 *   - Applies exact Qwen2 half-split RoPE(pos = 4 + t) in registers/SMEM
 *   - Computes online softmax across all GQA heads (H_q / H_kv)
 *   - Accumulates V output in LATENT SPACE (acc_z = sum P_t * z_t, acc_r = sum P_t * h_rrr_t),
 *     deferring U_V_fused & Q_V_fused to a SINGLE tiny cuBLAS GEMM after Split-K reduction!
 *   - ZERO full BF16 KV cache ever materialized in HBM!
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

// Exact Lloyd-Max optimal centroids for N(0, 1) Gaussian (Max 1960)
__constant__ float c_lloyd2[4]  = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
__constant__ float c_lloyd3[8]  = {-2.1520f, -1.3440f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3440f, 2.1520f};
__constant__ float c_lloyd4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};

static __device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
static __device__ __forceinline__ float fp16_to_f32(__half x) { return __half2float(x); }

/*
 * Unpack a single row of multi-band packed codes into smem_z[0..rank-1]:
 *   - n4 blocks of 64 at 4-bit: 32 bytes per block (lo nibble = even, hi nibble = odd)
 *   - n3 blocks of 64 at 3-bit: 24 bytes per block (8 indices packed into 3 bytes = 24 bits)
 *   - n2 blocks of 64 at 2-bit: 16 bytes per block (4 indices per byte)
 * Total threads in block = 128.
 */
static __device__ __forceinline__ void unpack_code_row_smem(
    const uint8_t* __restrict__ row_ptr,
    const __half* __restrict__ sc_ptr,
    int n4, int n3, int n2,
    float* __restrict__ smem_z,
    int tid
) {
    // 1. 4-bit band: 64*n4 elements -> 32*n4 bytes
    int w4 = n4 * 64;
    for (int i = tid; i < w4; i += 128) {
        int blk = i >> 6;
        uint8_t byte = row_ptr[i >> 1];
        int q = (i & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
        smem_z[i] = c_lloyd4[q] * fp16_to_f32(sc_ptr[blk]);
    }
    const uint8_t* p3 = row_ptr + n4 * 32;
    const __half* s3 = sc_ptr + n4;

    // 2. 3-bit band: 64*n3 elements -> 24*n3 bytes (groups of 8 elements in 3 bytes)
    int w3 = n3 * 64;
    for (int i = tid; i < w3; i += 128) {
        int blk = i >> 6;
        int grp8 = i >> 3;
        int sub = i & 7;
        const uint8_t* gp = p3 + grp8 * 3;
        uint32_t word24 = (uint32_t)gp[0] | ((uint32_t)gp[1] << 8) | ((uint32_t)gp[2] << 16);
        int q = (word24 >> (sub * 3)) & 7;
        smem_z[w4 + i] = c_lloyd3[q] * fp16_to_f32(s3[blk]);
    }
    const uint8_t* p2 = p3 + n3 * 24;
    const __half* s2 = s3 + n3;

    // 3. 2-bit band: 64*n2 elements -> 16*n2 bytes (4 elements per byte)
    int w2 = n2 * 64;
    for (int i = tid; i < w2; i += 128) {
        int blk = i >> 6;
        uint8_t byte = p2[i >> 2];
        int q = (byte >> ((i & 3) * 2)) & 3;
        smem_z[w4 + w3 + i] = c_lloyd2[q] * fp16_to_f32(s2[blk]);
    }
}

/*
 * Unpack a single coordinate d (0 <= d < hd) of a 3-bit packed correction vector for head h_kv.
 * corr_packed: [K_corr, (kv_dim / 8) * 3], corr_scales: [K_corr, kv_dim / 64]
 */
static __device__ __forceinline__ float unpack_corr_elem(
    const uint8_t* __restrict__ corr_packed,
    const __half* __restrict__ corr_scales,
    int slot,
    int kv_dim,
    int elem_idx
) {
    int row_bytes = (kv_dim >> 3) * 3;
    int n_sc = kv_dim >> 6;
    const uint8_t* rp = corr_packed + (size_t)slot * row_bytes;
    int grp8 = elem_idx >> 3;
    int sub = elem_idx & 7;
    const uint8_t* gp = rp + grp8 * 3;
    uint32_t word24 = (uint32_t)gp[0] | ((uint32_t)gp[1] << 8) | ((uint32_t)gp[2] << 16);
    int q = (word24 >> (sub * 3)) & 7;
    float sc = fp16_to_f32(corr_scales[(size_t)slot * n_sc + (elem_idx >> 6)]);
    return c_lloyd3[q] * sc;
}

/*
 * Split-K Fused Dynamic-KV Decode Attention Kernel (Phase 1):
 *   Grid:  (n_splits, H_kv, 1)
 *   Block: (128, 1, 1)  -- 1 thread per head_dim coordinate (supports hd=64 or hd=128)
 *
 * Inputs:
 *   q_roped_bf16 : [H_q, hd]
 *   code_packed  : [N_tok, row_bytes] uint8
 *   code_scales  : [N_tok, n_blocks] fp16
 *   h_rrr_f16    : [N_tok, r_rrr] fp16 (nullable if r_rrr == 0)
 *   U_K_fused    : [H_kv, rank, hd] fp16   (pre-fused H64 * (U_K / wf_k), head-contiguous!)
 *   Q_K_fused    : [H_kv, r_rrr, hd] fp16  (pre-fused Q_K / wf_k, nullable if r_rrr == 0)
 *   mu_k_f32     : [H_kv, hd] float32
 *   rope_inv_freq: [hd/2] float32
 *   tok_to_corr  : [N_tok] int32 (-1 if no correction, else slot in [0..K_corr-1])
 *   corr_k_pack  : [K_corr, (kv_dim/8)*3] uint8 (pre-multiplied by inv_wf_k during pack? No, post-scaled by inv_wf_k!)
 *   corr_k_sc    : [K_corr, kv_dim/64] fp16
 *   corr_v_pack  : [K_corr, (kv_dim/8)*3] uint8
 *   corr_v_sc    : [K_corr, kv_dim/64] fp16
 *   inv_wf_k_f32 : [H_kv, hd] float32
 *   inv_wf_v_f32 : [H_kv, hd] float32
 *
 * Outputs (per split, per Q head):
 *   partial_m    : [H_q, n_splits] float32
 *   partial_l    : [H_q, n_splits] float32
 *   partial_oz   : [H_q, n_splits, rank] float32   (latent V accumulator!)
 *   partial_or   : [H_q, n_splits, r_rrr] float32  (RRR V accumulator!)
 *   partial_ocv  : [H_q, n_splits, hd] float32     (sparse corr_v accumulator!)
 */
template<int MAX_GQA>
__global__ void dynamic_kv_decode_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_roped_bf16,
    const uint8_t* __restrict__ code_packed,
    const __half* __restrict__ code_scales,
    const __half* __restrict__ h_rrr_f16,
    const __half* __restrict__ U_K_fused,
    const __half* __restrict__ Q_K_fused,
    const float* __restrict__ mu_k_f32,
    const float* __restrict__ rope_inv_freq,
    const int32_t* __restrict__ tok_to_corr,
    const uint8_t* __restrict__ corr_k_pack,
    const __half* __restrict__ corr_k_sc,
    const uint8_t* __restrict__ corr_v_pack,
    const __half* __restrict__ corr_v_sc,
    const float* __restrict__ inv_wf_k_f32,
    const float* __restrict__ inv_wf_v_f32,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_oz,
    float* __restrict__ partial_or,
    float* __restrict__ partial_ocv,
    int N_tok,
    int pos_offset,
    int H_q,
    int H_kv,
    int hd,
    int n4, int n3, int n2,
    int r_rrr,
    int n_splits,
    float scale
) {
    int split_id = blockIdx.x;
    int h_kv = blockIdx.y;
    int tid = threadIdx.x;
    int gqa = H_q / H_kv;
    int rank = (n4 + n3 + n2) * 64;
    int n_blocks = n4 + n3 + n2;
    int row_bytes = n4 * 32 + n3 * 24 + n2 * 16;
    int kv_dim = H_kv * hd;
    int half_hd = hd >> 1;

    // Dynamic shared memory layout:
    //   smem_z    : float[rank]
    //   smem_r    : float[r_rrr]
    //   smem_k    : float[hd]
    //   smem_red  : float[MAX_GQA * 4]  (warp reduction buffer for 4 warps)
    extern __shared__ float smem[];
    float* smem_z = smem;
    float* smem_r = smem_z + rank;
    float* smem_k = smem_r + (r_rrr > 0 ? r_rrr : 1);
    float* smem_red = smem_k + hd;

    // Load Q heads for this KV group into registers (1 dim per thread)
    float q_reg[MAX_GQA];
    if (tid < hd) {
        for (int g = 0; g < gqa; ++g) {
            int hq = h_kv * gqa + g;
            q_reg[g] = bf16_to_f32(q_roped_bf16[hq * hd + tid]);
        }
    }
    float mu_k_d = (tid < hd) ? mu_k_f32[h_kv * hd + tid] : 0.0f;
    float iwf_k_d = (tid < hd) ? inv_wf_k_f32[h_kv * hd + tid] : 0.0f;
    float iwf_v_d = (tid < hd) ? inv_wf_v_f32[h_kv * hd + tid] : 0.0f;
    float freq_d = (tid < hd) ? rope_inv_freq[tid < half_hd ? tid : (tid - half_hd)] : 0.0f;

    const __half* Uk_head = U_K_fused + (size_t)h_kv * rank * hd;
    const __half* Qk_head = (r_rrr > 0) ? (Q_K_fused + (size_t)h_kv * r_rrr * hd) : nullptr;

    // Split range [t_start, t_end)
    int chunk = (N_tok + n_splits - 1) / n_splits;
    int t_start = split_id * chunk;
    int t_end = t_start + chunk;
    if (t_end > N_tok) t_end = N_tok;

    // Zero partial_oz, partial_or, partial_ocv for this split
    for (int g = 0; g < gqa; ++g) {
        int hq = h_kv * gqa + g;
        float* oz_ptr = partial_oz + ((size_t)hq * n_splits + split_id) * rank;
        for (int r = tid; r < rank; r += 128) oz_ptr[r] = 0.0f;
        if (r_rrr > 0) {
            float* or_ptr = partial_or + ((size_t)hq * n_splits + split_id) * r_rrr;
            for (int r = tid; r < r_rrr; r += 128) or_ptr[r] = 0.0f;
        }
    }
    float ocv_reg[MAX_GQA];
    float m_reg[MAX_GQA];
    float l_reg[MAX_GQA];
    for (int g = 0; g < gqa; ++g) {
        ocv_reg[g] = 0.0f;
        m_reg[g] = -1e30f;
        l_reg[g] = 0.0f;
    }

    int lane = tid & 31;
    int warp_id = tid >> 5;
    int n_warps = (hd + 31) >> 5;

    for (int t = t_start; t < t_end; ++t) {
        // 1. Unpack multi-band latent code z_t into smem_z
        unpack_code_row_smem(
            code_packed + (size_t)t * row_bytes,
            code_scales + (size_t)t * n_blocks,
            n4, n3, n2, smem_z, tid
        );
        if (r_rrr > 0 && tid < r_rrr) {
            smem_r[tid] = fp16_to_f32(h_rrr_f16[(size_t)t * r_rrr + tid]);
        }
        __syncthreads();

        // 2. Reconstruct k_nope[d] for this thread's coordinate d = tid
        int slot = (tok_to_corr != nullptr) ? tok_to_corr[t] : -1;
        if (tid < hd) {
            float k_d = mu_k_d;
            int r = 0;
            // Unrolled inner loop over rank
            for (; r + 3 < rank; r += 4) {
                k_d += smem_z[r]     * fp16_to_f32(Uk_head[(r)     * hd + tid])
                     + smem_z[r + 1] * fp16_to_f32(Uk_head[(r + 1) * hd + tid])
                     + smem_z[r + 2] * fp16_to_f32(Uk_head[(r + 2) * hd + tid])
                     + smem_z[r + 3] * fp16_to_f32(Uk_head[(r + 3) * hd + tid]);
            }
            for (; r < rank; ++r) {
                k_d += smem_z[r] * fp16_to_f32(Uk_head[r * hd + tid]);
            }
            if (r_rrr > 0) {
                for (int j = 0; j < r_rrr; ++j) {
                    k_d += smem_r[j] * fp16_to_f32(Qk_head[j * hd + tid]);
                }
            }
            if (slot >= 0) {
                float ck = unpack_corr_elem(corr_k_pack, corr_k_sc, slot, kv_dim, h_kv * hd + tid);
                k_d += ck * iwf_k_d;
            }
            smem_k[tid] = k_d;
        }
        __syncthreads();

        // 3. Apply exact Qwen2 half-split RoPE at position (pos_offset + t) & dot with all GQA Q heads
        float k_rot_d = 0.0f;
        if (tid < hd) {
            float ang = (float)(pos_offset + t) * freq_d;
            float cs = cosf(ang);
            float sn = sinf(ang);
            if (tid < half_hd) {
                k_rot_d = smem_k[tid] * cs - smem_k[tid + half_hd] * sn;
            } else {
                k_rot_d = smem_k[tid] * cs + smem_k[tid - half_hd] * sn;
            }
        }

        // Compute dot product across hd for each head g in [0..gqa-1]
        for (int g = 0; g < gqa; ++g) {
            float prod = (tid < hd) ? (q_reg[g] * k_rot_d) : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                prod += __shfl_down_sync(0xffffffff, prod, off);
            }
            if (lane == 0 && warp_id < n_warps) {
                smem_red[g * 4 + warp_id] = prod;
            }
        }
        __syncthreads();

        // 4. Online Softmax update & latent V accumulation
        float cv_d = 0.0f;
        if (slot >= 0 && tid < hd) {
            cv_d = unpack_corr_elem(corr_v_pack, corr_v_sc, slot, kv_dim, h_kv * hd + tid) * iwf_v_d;
        }

        for (int g = 0; g < gqa; ++g) {
            float logit = 0.0f;
            for (int w = 0; w < n_warps; ++w) logit += smem_red[g * 4 + w];
            logit *= scale;

            float m_old = m_reg[g];
            float m_new = fmaxf(m_old, logit);
            float alpha = expf(m_old - m_new);
            float w_cur = expf(logit - m_new);
            l_reg[g] = l_reg[g] * alpha + w_cur;
            m_reg[g] = m_new;

            int hq = h_kv * gqa + g;
            float* oz_ptr = partial_oz + ((size_t)hq * n_splits + split_id) * rank;
            for (int r = tid; r < rank; r += 128) {
                oz_ptr[r] = oz_ptr[r] * alpha + w_cur * smem_z[r];
            }
            if (r_rrr > 0) {
                float* or_ptr = partial_or + ((size_t)hq * n_splits + split_id) * r_rrr;
                for (int r = tid; r < r_rrr; r += 128) {
                    or_ptr[r] = or_ptr[r] * alpha + w_cur * smem_r[r];
                }
            }
            if (tid < hd) {
                ocv_reg[g] = ocv_reg[g] * alpha + (slot >= 0 ? (w_cur * cv_d) : 0.0f);
            }
        }
        __syncthreads();
    }

    // Write final split m, l, ocv
    for (int g = 0; g < gqa; ++g) {
        int hq = h_kv * gqa + g;
        if (tid == 0) {
            partial_m[hq * n_splits + split_id] = m_reg[g];
            partial_l[hq * n_splits + split_id] = l_reg[g];
        }
        if (tid < hd) {
            partial_ocv[((size_t)hq * n_splits + split_id) * hd + tid] = ocv_reg[g];
        }
    }
}

/*
 * Phase 2: Split-K Reduction Kernel
 *   Grid:  (H_q, 1, 1)
 *   Block: (128, 1, 1)
 * Merges n_splits into normalized out_z [H_q, rank], out_r [H_q, r_rrr], out_cv [H_q, hd],
 * and outputs (out_m [H_q], out_l [H_q]) for exact online-softmax merge with the BF16 hot tail!
 */
__global__ void dynamic_kv_reduce_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_oz,
    const float* __restrict__ partial_or,
    const float* __restrict__ partial_ocv,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    float* __restrict__ out_z,
    float* __restrict__ out_r,
    float* __restrict__ out_cv,
    int n_splits,
    int rank,
    int r_rrr,
    int hd
) {
    int hq = blockIdx.x;
    int tid = threadIdx.x;

    // Find global max m across splits
    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        m_max = fmaxf(m_max, partial_m[hq * n_splits + s]);
    }
    float l_sum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        float l_s = partial_l[hq * n_splits + s];
        if (l_s > 0.0f) {
            l_sum += l_s * expf(partial_m[hq * n_splits + s] - m_max);
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    if (tid == 0) {
        out_m[hq] = m_max;
        out_l[hq] = l_sum;
    }

    for (int r = tid; r < rank; r += 128) {
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            float l_s = partial_l[hq * n_splits + s];
            if (l_s > 0.0f) {
                float w = expf(partial_m[hq * n_splits + s] - m_max);
                acc += w * partial_oz[((size_t)hq * n_splits + s) * rank + r];
            }
        }
        out_z[(size_t)hq * rank + r] = acc * inv_l;
    }
    if (r_rrr > 0) {
        for (int r = tid; r < r_rrr; r += 128) {
            float acc = 0.0f;
            for (int s = 0; s < n_splits; ++s) {
                float l_s = partial_l[hq * n_splits + s];
                if (l_s > 0.0f) {
                    float w = expf(partial_m[hq * n_splits + s] - m_max);
                    acc += w * partial_or[((size_t)hq * n_splits + s) * r_rrr + r];
                }
            }
            out_r[(size_t)hq * r_rrr + r] = acc * inv_l;
        }
    }
    if (tid < hd) {
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            float l_s = partial_l[hq * n_splits + s];
            if (l_s > 0.0f) {
                float w = expf(partial_m[hq * n_splits + s] - m_max);
                acc += w * partial_ocv[((size_t)hq * n_splits + s) * hd + tid];
            }
        }
        out_cv[(size_t)hq * hd + tid] = acc * inv_l;
    }
}

/*
 * Phase 1 v2 (Register-Resident Latent Accumulator + 8-Token Tile Reuse of U_K_fused):
 *   - Eliminates 100% of per-token HBM traffic on partial_oz (held in 35 registers/thread!).
 *   - Loads each U_K_fused element ONCE per 8 tokens -> 8x lower L2/HBM bandwidth on U_K!
 *   - Supports rank <= 768 (MAX_R_PER_T = 6, 6 * 128 = 768), MAX_GQA = 8.
 */
template<int MAX_GQA, int MAX_R_PER_T, int T_TILE>
__global__ void dynamic_kv_decode_v2_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_roped_bf16,
    const uint8_t* __restrict__ code_packed,
    const __half* __restrict__ code_scales,
    const __half* __restrict__ h_rrr_f16,
    const __half* __restrict__ U_K_fused,
    const __half* __restrict__ Q_K_fused,
    const float* __restrict__ mu_k_f32,
    const float* __restrict__ rope_inv_freq,
    const int32_t* __restrict__ tok_to_corr,
    const uint8_t* __restrict__ corr_k_pack,
    const __half* __restrict__ corr_k_sc,
    const uint8_t* __restrict__ corr_v_pack,
    const __half* __restrict__ corr_v_sc,
    const float* __restrict__ inv_wf_k_f32,
    const float* __restrict__ inv_wf_v_f32,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_oz,
    float* __restrict__ partial_or,
    float* __restrict__ partial_ocv,
    int N_tok,
    int pos_offset,
    int H_q,
    int H_kv,
    int hd,
    int n4, int n3, int n2,
    int r_rrr,
    int n_splits,
    float scale
) {
    int split_id = blockIdx.x;
    int h_kv = blockIdx.y;
    int tid = threadIdx.x;
    int gqa = H_q / H_kv;
    int rank = (n4 + n3 + n2) * 64;
    int n_blocks = n4 + n3 + n2;
    int row_bytes = n4 * 32 + n3 * 24 + n2 * 16;
    int kv_dim = H_kv * hd;
    int half_hd = hd >> 1;

    // Shared memory:
    //   smem_z   : float[T_TILE * rank]
    //   smem_r   : float[T_TILE * max(1, r_rrr)]
    //   smem_k   : float[T_TILE * hd]
    //   smem_red : float[MAX_GQA * 4]
    extern __shared__ float smem[];
    int r_stride = (r_rrr > 0 ? r_rrr : 1);
    float* smem_z = smem;
    float* smem_r = smem_z + T_TILE * rank;
    float* smem_k = smem_r + T_TILE * r_stride;
    float* smem_red = smem_k + T_TILE * hd;

    float q_reg[MAX_GQA];
    if (tid < hd) {
        for (int g = 0; g < gqa; ++g) {
            q_reg[g] = bf16_to_f32(q_roped_bf16[(h_kv * gqa + g) * hd + tid]);
        }
    }
    float mu_k_d = (tid < hd) ? mu_k_f32[h_kv * hd + tid] : 0.0f;
    float iwf_k_d = (tid < hd) ? inv_wf_k_f32[h_kv * hd + tid] : 0.0f;
    float iwf_v_d = (tid < hd) ? inv_wf_v_f32[h_kv * hd + tid] : 0.0f;
    float freq_d = (tid < hd) ? rope_inv_freq[tid < half_hd ? tid : (tid - half_hd)] : 0.0f;

    const __half* Uk_head = U_K_fused + (size_t)h_kv * rank * hd;
    const __half* Qk_head = (r_rrr > 0) ? (Q_K_fused + (size_t)h_kv * r_rrr * hd) : nullptr;

    int chunk = (N_tok + n_splits - 1) / n_splits;
    int t_start = split_id * chunk;
    int t_end = t_start + chunk;
    if (t_end > N_tok) t_end = N_tok;

    // Register-resident accumulators! ZERO HBM traffic inside loop!
    float oz_reg[MAX_GQA][MAX_R_PER_T];
    float or_reg[MAX_GQA];
    float ocv_reg[MAX_GQA];
    float m_reg[MAX_GQA];
    float l_reg[MAX_GQA];
    int n_r_local = (rank + 127) >> 7;
    for (int g = 0; g < gqa; ++g) {
        for (int k = 0; k < MAX_R_PER_T; ++k) oz_reg[g][k] = 0.0f;
        or_reg[g] = 0.0f;
        ocv_reg[g] = 0.0f;
        m_reg[g] = -1e30f;
        l_reg[g] = 0.0f;
    }

    int lane = tid & 31;
    int warp_id = tid >> 5;
    int n_warps = (hd + 31) >> 5;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int cur_tile = t_end - t0;
        if (cur_tile > T_TILE) cur_tile = T_TILE;

        // 1. Unpack `cur_tile` latent rows into smem_z[j * rank + ...]
        for (int j = 0; j < cur_tile; ++j) {
            int t = t0 + j;
            unpack_code_row_smem(
                code_packed + (size_t)t * row_bytes,
                code_scales + (size_t)t * n_blocks,
                n4, n3, n2, smem_z + j * rank, tid
            );
            if (r_rrr > 0 && tid < r_rrr) {
                smem_r[j * r_stride + tid] = fp16_to_f32(h_rrr_f16[(size_t)t * r_rrr + tid]);
            }
        }
        __syncthreads();

        // 2. Reconstruct k_nope[j, d] for ALL `cur_tile` tokens loading Uk_head ONCE! (8x bandwidth cut!)
        if (tid < hd) {
            float k_acc[T_TILE];
            #pragma unroll
            for (int j = 0; j < T_TILE; ++j) k_acc[j] = mu_k_d;

            for (int r = 0; r < rank; ++r) {
                float u_val = __half2float(__ldg(&Uk_head[r * hd + tid]));
                if (cur_tile == T_TILE) {
                    #pragma unroll
                    for (int j = 0; j < T_TILE; ++j) {
                        k_acc[j] = fmaf(smem_z[j * rank + r], u_val, k_acc[j]);
                    }
                } else {
                    for (int j = 0; j < cur_tile; ++j) {
                        k_acc[j] = fmaf(smem_z[j * rank + r], u_val, k_acc[j]);
                    }
                }
            }
            if (r_rrr > 0) {
                for (int r = 0; r < r_rrr; ++r) {
                    float q_val = __half2float(__ldg(&Qk_head[r * hd + tid]));
                    for (int j = 0; j < cur_tile; ++j) {
                        k_acc[j] = fmaf(smem_r[j * r_stride + r], q_val, k_acc[j]);
                    }
                }
            }
            for (int j = 0; j < cur_tile; ++j) {
                int t = t0 + j;
                int slot = (tok_to_corr != nullptr) ? tok_to_corr[t] : -1;
                if (slot >= 0) {
                    float ck = unpack_corr_elem(corr_k_pack, corr_k_sc, slot, kv_dim, h_kv * hd + tid);
                    k_acc[j] += ck * iwf_k_d;
                }
                smem_k[j * hd + tid] = k_acc[j];
            }
        }
        __syncthreads();

        // 3. RoPE + Dot + Register-Resident Online Softmax across the tile
        for (int j = 0; j < cur_tile; ++j) {
            int t = t0 + j;
            float k_rot_d = 0.0f;
            if (tid < hd) {
                float ang = (float)(pos_offset + t) * freq_d;
                float cs, sn;
                __sincosf(ang, &sn, &cs);
                if (tid < half_hd) {
                    k_rot_d = smem_k[j * hd + tid] * cs - smem_k[j * hd + tid + half_hd] * sn;
                } else {
                    k_rot_d = smem_k[j * hd + tid] * cs + smem_k[j * hd + tid - half_hd] * sn;
                }
            }
            for (int g = 0; g < gqa; ++g) {
                float prod = (tid < hd) ? (q_reg[g] * k_rot_d) : 0.0f;
                for (int off = 16; off > 0; off >>= 1) {
                    prod += __shfl_down_sync(0xffffffff, prod, off);
                }
                if (lane == 0 && warp_id < n_warps) {
                    smem_red[g * 4 + warp_id] = prod;
                }
            }
            __syncthreads();

            int slot = (tok_to_corr != nullptr) ? tok_to_corr[t] : -1;
            float cv_d = (slot >= 0 && tid < hd) ? (unpack_corr_elem(corr_v_pack, corr_v_sc, slot, kv_dim, h_kv * hd + tid) * iwf_v_d) : 0.0f;
            float* z_row = smem_z + j * rank;
            float r_val_tid = (r_rrr > 0 && tid < r_rrr) ? smem_r[j * r_stride + tid] : 0.0f;

            for (int g = 0; g < gqa; ++g) {
                float logit = 0.0f;
                for (int w = 0; w < n_warps; ++w) logit += smem_red[g * 4 + w];
                logit *= scale;

                float m_old = m_reg[g];
                float m_new = fmaxf(m_old, logit);
                float alpha = __expf(m_old - m_new);
                float w_cur = __expf(logit - m_new);
                l_reg[g] = l_reg[g] * alpha + w_cur;
                m_reg[g] = m_new;

                #pragma unroll
                for (int k = 0; k < MAX_R_PER_T; ++k) {
                    int r_idx = tid + k * 128;
                    if (r_idx < rank) {
                        oz_reg[g][k] = fmaf(w_cur, z_row[r_idx], oz_reg[g][k] * alpha);
                    }
                }
                if (r_rrr > 0 && tid < r_rrr) {
                    or_reg[g] = fmaf(w_cur, r_val_tid, or_reg[g] * alpha);
                }
                if (tid < hd) {
                    ocv_reg[g] = ocv_reg[g] * alpha + (slot >= 0 ? (w_cur * cv_d) : 0.0f);
                }
            }
            __syncthreads();
        }
    }

    // Write final register accumulators ONCE to HBM!
    for (int g = 0; g < gqa; ++g) {
        int hq = h_kv * gqa + g;
        if (tid == 0) {
            partial_m[hq * n_splits + split_id] = m_reg[g];
            partial_l[hq * n_splits + split_id] = l_reg[g];
        }
        float* oz_ptr = partial_oz + ((size_t)hq * n_splits + split_id) * rank;
        for (int k = 0; k < n_r_local; ++k) {
            int r_idx = tid + k * 128;
            if (r_idx < rank) oz_ptr[r_idx] = oz_reg[g][k];
        }
        if (r_rrr > 0 && tid < r_rrr) {
            partial_or[((size_t)hq * n_splits + split_id) * r_rrr + tid] = or_reg[g];
        }
        if (tid < hd) {
            partial_ocv[((size_t)hq * n_splits + split_id) * hd + tid] = ocv_reg[g];
        }
    }
}

/*
 * v3 Fast Unpack Kernel: Unpacks a chunk of T_chunk rows of multi-band packed codes
 * directly into a tiny reusable FP16 scratchpad [T_chunk, rank] for cuBLAS Tensor Cores!
 *   Grid:  (T_chunk, 1, 1)
 *   Block: (128, 1, 1)
 */
__global__ void unpack_multiband_chunk_f16_kernel(
    const uint8_t* __restrict__ code_packed,
    const __half* __restrict__ code_scales,
    __half* __restrict__ out_z_f16,
    int row_offset,
    int T_chunk,
    int n4, int n3, int n2
) {
    int local_t = blockIdx.x;
    if (local_t >= T_chunk) return;
    int t = row_offset + local_t;
    int tid = threadIdx.x;
    int rank = (n4 + n3 + n2) * 64;
    int n_blocks = n4 + n3 + n2;
    int row_bytes = n4 * 32 + n3 * 24 + n2 * 16;

    const uint8_t* row_ptr = code_packed + (size_t)t * row_bytes;
    const __half* sc_ptr = code_scales + (size_t)t * n_blocks;
    __half* dst = out_z_f16 + (size_t)local_t * rank;

    int w4 = n4 * 64;
    for (int i = tid; i < w4; i += 128) {
        int blk = i >> 6;
        uint8_t byte = row_ptr[i >> 1];
        int q = (i & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
        dst[i] = __float2half(c_lloyd4[q] * fp16_to_f32(sc_ptr[blk]));
    }
    const uint8_t* p3 = row_ptr + n4 * 32;
    const __half* s3 = sc_ptr + n4;
    int w3 = n3 * 64;
    for (int i = tid; i < w3; i += 128) {
        int blk = i >> 6;
        int grp8 = i >> 3;
        int sub = i & 7;
        const uint8_t* gp = p3 + grp8 * 3;
        uint32_t word24 = (uint32_t)gp[0] | ((uint32_t)gp[1] << 8) | ((uint32_t)gp[2] << 16);
        int q = (word24 >> (sub * 3)) & 7;
        dst[w4 + i] = __float2half(c_lloyd3[q] * fp16_to_f32(s3[blk]));
    }
    const uint8_t* p2 = p3 + n3 * 24;
    const __half* s2 = s3 + n3;
    int w2 = n2 * 64;
    for (int i = tid; i < w2; i += 128) {
        int blk = i >> 6;
        uint8_t byte = p2[i >> 2];
        int q = (byte >> ((i & 3) * 2)) & 3;
        dst[w4 + w3 + i] = __float2half(c_lloyd2[q] * fp16_to_f32(s2[blk]));
    }
}

/*
 * v3 Fused RoPE + Add mu_k + Sparse 3-bit corr_k in-place on k_chunk [T_chunk, H_kv, hd] fp16!
 *   Grid:  (T_chunk, H_kv, 1)
 *   Block: (64, 1, 1)  -- each thread handles pair (d, d + hd/2) for exact half-split RoPE!
 */
__global__ void apply_rope_mu_corr_chunk_kernel(
    __half* __restrict__ k_chunk_f16,
    const float* __restrict__ mu_k_f32,
    const float* __restrict__ rope_inv_freq,
    const int32_t* __restrict__ tok_to_corr,
    const uint8_t* __restrict__ corr_k_pack,
    const __half* __restrict__ corr_k_sc,
    const float* __restrict__ inv_wf_k_f32,
    int row_offset,
    int pos_offset,
    int T_chunk,
    int H_kv,
    int hd
) {
    int local_t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int half_hd = hd >> 1;
    if (local_t >= T_chunk || d >= half_hd) return;

    int t = row_offset + local_t;
    int kv_dim = H_kv * hd;
    __half* kp = k_chunk_f16 + ((size_t)local_t * H_kv + h) * hd;

    float k1 = fp16_to_f32(kp[d]) + mu_k_f32[h * hd + d];
    float k2 = fp16_to_f32(kp[d + half_hd]) + mu_k_f32[h * hd + d + half_hd];

    int slot = (tok_to_corr != nullptr) ? tok_to_corr[t] : -1;
    if (slot >= 0) {
        k1 += unpack_corr_elem(corr_k_pack, corr_k_sc, slot, kv_dim, h * hd + d) * inv_wf_k_f32[h * hd + d];
        k2 += unpack_corr_elem(corr_k_pack, corr_k_sc, slot, kv_dim, h * hd + d + half_hd) * inv_wf_k_f32[h * hd + d + half_hd];
    }

    float ang = (float)(pos_offset + t) * rope_inv_freq[d];
    float sn, cs;
    __sincosf(ang, &sn, &cs);
    kp[d] = __float2half(k1 * cs - k2 * sn);
    kp[d + half_hd] = __float2half(k2 * cs + k1 * sn);
}

/*
 * v3 Unpack sparse 3-bit corr_v for only the active slots in this chunk (tiny, ~2-3% of tokens)
 */
__global__ void unpack_corr_v_f16_kernel(
    const uint8_t* __restrict__ corr_v_pack,
    const __half* __restrict__ corr_v_sc,
    const float* __restrict__ inv_wf_v_f32,
    __half* __restrict__ out_cv_f16,
    int K_corr,
    int kv_dim
) {
    int slot = blockIdx.x;
    if (slot >= K_corr) return;
    int tid = threadIdx.x;
    for (int i = tid; i < kv_dim; i += 128) {
        float val = unpack_corr_elem(corr_v_pack, corr_v_sc, slot, kv_dim, i) * inv_wf_v_f32[i];
        out_cv_f16[(size_t)slot * kv_dim + i] = __float2half(val);
    }
}

/*
 * Fast Prefill Kernel: Fused In-Register FWHT-64 + 3-Iter Lloyd-Max + Multi-Band Bit-Packing (4/3/2-bit)!
 *   Grid:  (N_tok, n_blocks, 1)  -- 1 warp (32 threads) handles 1 block of 64 floats (2 elems/thread)!
 *   Block: (32, 1, 1)
 *
 * Uses exact 6-stage Fast Walsh-Hadamard Transform in registers via __shfl_xor_sync (ZERO matmul, ZERO SMEM!),
 * runs 3 optimal Lloyd-Max scale iterations in registers, and writes packed uint8 + FP16 scale directly to HBM!
 */
__device__ __forceinline__ int quant_idx_lloyd(float v, int bits) {
    if (bits == 4) {
        // Binary search on 15 midpoints of c_lloyd4
        int lo = 0, hi = 15;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int mid = (lo + hi) >> 1;
            float thresh = 0.5f * (c_lloyd4[mid] + c_lloyd4[mid + 1]);
            if (v > thresh) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    } else if (bits == 3) {
        int lo = 0, hi = 7;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int mid = (lo + hi) >> 1;
            float thresh = 0.5f * (c_lloyd3[mid] + c_lloyd3[mid + 1]);
            if (v > thresh) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    } else {
        if (v < -0.9816f) return 0;
        if (v <  0.0000f) return 1;
        if (v <  0.9816f) return 2;
        return 3;
    }
}

__device__ __forceinline__ float lloyd_val(int idx, int bits) {
    return (bits == 4) ? c_lloyd4[idx] : ((bits == 3) ? c_lloyd3[idx] : c_lloyd2[idx]);
}

__global__ void fwht64_quant_pack_multiband_kernel(
    const __half* __restrict__ lat_f16,   // [N_tok, rank] fp16
    uint8_t* __restrict__ code_packed,    // [N_tok, row_bytes] uint8
    __half* __restrict__ code_scales,     // [N_tok, n_blocks] fp16
    int N_tok,
    int n4, int n3, int n2
) {
    int t = blockIdx.x;
    int blk = blockIdx.y;
    int lane = threadIdx.x;  // 0..31
    int n_blocks = n4 + n3 + n2;
    if (t >= N_tok || blk >= n_blocks) return;

    int rank = n_blocks * 64;
    int row_bytes = n4 * 32 + n3 * 24 + n2 * 16;
    const __half* src = lat_f16 + (size_t)t * rank + blk * 64;

    // Load 2 elements per thread: lane (0..31) and lane + 32 (32..63)
    float a0 = fp16_to_f32(src[lane]);
    float a1 = fp16_to_f32(src[lane + 32]);

    // Stage 1..5: 32-point FWHT via warp shuffles on a0 and a1 independently
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float b0 = __shfl_xor_sync(0xffffffff, a0, stride);
        float b1 = __shfl_xor_sync(0xffffffff, a1, stride);
        bool hi = (lane & stride) != 0;
        a0 = hi ? (b0 - a0) : (a0 + b0);
        a1 = hi ? (b1 - a1) : (a1 + b1);
    }
    // Stage 6: butterfly between [0..31] and [32..63], normalized by 1/sqrt(64) = 0.125
    float x0 = (a0 + a1) * 0.125f;
    float x1 = (a0 - a1) * 0.125f;

    // Determine bits for this block
    int bits = (blk < n4) ? 4 : ((blk < n4 + n3) ? 3 : 2);

    // Initial std over 64 elements via warp reduction
    float sq = x0 * x0 + x1 * x1;
    float sum_x = x0 + x1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffff, sq, off);
        sum_x += __shfl_xor_sync(0xffffffff, sum_x, off);
    }
    float mean = sum_x * (1.0f / 64.0f);
    float var = fmaxf(sq * (1.0f / 64.0f) - mean * mean, 1e-16f);
    float sc = fmaxf(sqrtf(var), 1e-8f);

    int q0 = quant_idx_lloyd(x0 / sc, bits);
    int q1 = quant_idx_lloyd(x1 / sc, bits);

    // 3 optimal Lloyd-Max scale iterations completely in registers!
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        float v0 = lloyd_val(q0, bits);
        float v1 = lloyd_val(q1, bits);
        float num = x0 * v0 + x1 * v1;
        float den = v0 * v0 + v1 * v1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            num += __shfl_xor_sync(0xffffffff, num, off);
            den += __shfl_xor_sync(0xffffffff, den, off);
        }
        sc = num / fmaxf(den, 1e-12f);
        q0 = quant_idx_lloyd(x0 / sc, bits);
        q1 = quant_idx_lloyd(x1 / sc, bits);
    }

    if (lane == 0) {
        code_scales[(size_t)t * n_blocks + blk] = __float2half(sc);
    }

    // Write packed indices directly to HBM!
    uint8_t* dst_row = code_packed + (size_t)t * row_bytes;
    if (bits == 4) {
        // 64 elems -> 32 bytes: pair (2*k, 2*k+1)
        uint8_t* dst = dst_row + blk * 32;
        int q0_odd = __shfl_xor_sync(0xffffffff, q0, 1);
        int q1_odd = __shfl_xor_sync(0xffffffff, q1, 1);
        if ((lane & 1) == 0) {
            dst[lane >> 1] = (uint8_t)(q0 | (q0_odd << 4));
            dst[16 + (lane >> 1)] = (uint8_t)(q1 | (q1_odd << 4));
        }
    } else if (bits == 3) {
        // 64 elems -> 24 bytes (8 groups of 8 elems -> 3 bytes each)
        uint8_t* dst = dst_row + n4 * 32 + (blk - n4) * 24;
        // Pack 4 groups from q0 (lanes 0..31) and 4 groups from q1 (lanes 0..31)
        int g = lane >> 3;      // 0..3
        int sub = lane & 7;     // 0..7
        uint32_t m0 = ((uint32_t)q0) << (sub * 3);
        uint32_t m1 = ((uint32_t)q1) << (sub * 3);
        // Warp-reduce OR within each group of 8 lanes
        m0 |= __shfl_xor_sync(0xffffffff, m0, 1);
        m0 |= __shfl_xor_sync(0xffffffff, m0, 2);
        m0 |= __shfl_xor_sync(0xffffffff, m0, 4);
        m1 |= __shfl_xor_sync(0xffffffff, m1, 1);
        m1 |= __shfl_xor_sync(0xffffffff, m1, 2);
        m1 |= __shfl_xor_sync(0xffffffff, m1, 4);
        if (sub == 0) {
            dst[g * 3 + 0] = (uint8_t)(m0 & 0xFF);
            dst[g * 3 + 1] = (uint8_t)((m0 >> 8) & 0xFF);
            dst[g * 3 + 2] = (uint8_t)((m0 >> 16) & 0xFF);
            dst[(g + 4) * 3 + 0] = (uint8_t)(m1 & 0xFF);
            dst[(g + 4) * 3 + 1] = (uint8_t)((m1 >> 8) & 0xFF);
            dst[(g + 4) * 3 + 2] = (uint8_t)((m1 >> 16) & 0xFF);
        }
    } else {
        // 2-bit: 64 elems -> 16 bytes (4 elems per byte)
        uint8_t* dst = dst_row + n4 * 32 + n3 * 24 + (blk - n4 - n3) * 16;
        int sub = lane & 3;
        uint32_t m0 = ((uint32_t)q0) << (sub * 2);
        uint32_t m1 = ((uint32_t)q1) << (sub * 2);
        m0 |= __shfl_xor_sync(0xffffffff, m0, 1);
        m0 |= __shfl_xor_sync(0xffffffff, m0, 2);
        m1 |= __shfl_xor_sync(0xffffffff, m1, 1);
        m1 |= __shfl_xor_sync(0xffffffff, m1, 2);
        if (sub == 0) {
            dst[lane >> 2] = (uint8_t)(m0 & 0xFF);
            dst[8 + (lane >> 2)] = (uint8_t)(m1 & 0xFF);
        }
    }
}

/*
 * v4 Fused Online-Softmax Chunk Kernel:
 *   Grid:  (H_q, 1, 1)
 *   Block: (256, 1, 1)
 * Computes in ONE launch (ZERO PyTorch ops, ZERO intermediate buffers):
 *   m_c = max(logits[hq, 0..tc-1] * scale)
 *   m_new = max(m_all[hq], m_c)
 *   alpha[hq] = exp(m_all[hq] - m_new)
 *   w_f16[hq, j] = half(exp(logits[hq, j] * scale - m_new))
 *   l_all[hq] = l_all[hq] * alpha[hq] + sum(w)
 *   m_all[hq] = m_new
 */
__global__ void online_softmax_chunk_f16_kernel(
    const __half* __restrict__ logits_f16,  // [H_q, tc]
    float* __restrict__ m_all,              // [H_q] in/out
    float* __restrict__ l_all,              // [H_q] in/out
    float* __restrict__ alpha_out,          // [H_q] out
    __half* __restrict__ w_out_f16,         // [H_q, tc] out
    int tc,
    float scale
) {
    int hq = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float s_buf[8];

    const __half* row = logits_f16 + (size_t)hq * tc;
    __half* dst = w_out_f16 + (size_t)hq * tc;

    // 1. Max over tc
    float local_max = -1e30f;
    for (int j = tid; j < tc; j += 256) {
        local_max = fmaxf(local_max, fp16_to_f32(row[j]) * scale);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }
    if (lane == 0) s_buf[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_buf[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
        if (lane == 0) s_buf[0] = v;
    }
    __syncthreads();

    float m_old = m_all[hq];
    float m_new = fmaxf(m_old, s_buf[0]);
    float alpha = __expf(m_old - m_new);

    // 2. Exp + Sum over tc
    float local_sum = 0.0f;
    for (int j = tid; j < tc; j += 256) {
        float w = __expf(fp16_to_f32(row[j]) * scale - m_new);
        dst[j] = __float2half(w);
        local_sum += w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, off);
    }
    if (lane == 0) s_buf[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) {
            m_all[hq] = m_new;
            l_all[hq] = l_all[hq] * alpha + v;
            alpha_out[hq] = alpha;
        }
    }
}

/*
 * v4 Fused Alpha-Scale + Accumulate Kernel:
 *   acc[hq, d] = acc[hq, d] * alpha[hq] + delta[hq, d]   (in-place, ZERO temp tensors!)
 *   Grid:  (H_q, (dim + 255) / 256, 1)
 *   Block: (256, 1, 1)
 */
__global__ void alpha_accum_f32_f16_kernel(
    float* __restrict__ acc,
    const __half* __restrict__ delta_f16,
    const float* __restrict__ alpha,
    int H_q,
    int dim
) {
    int hq = blockIdx.x;
    int d = blockIdx.y * 256 + threadIdx.x;
    if (hq >= H_q || d >= dim) return;
    size_t idx = (size_t)hq * dim + d;
    acc[idx] = fmaf(acc[idx], alpha[hq], fp16_to_f32(delta_f16[idx]));
}

extern "C" {

#ifdef _WIN32
#define HS_EXPORT __declspec(dllexport)
#else
#define HS_EXPORT
#endif

HS_EXPORT int hs_online_softmax_chunk_f16(
    const void* logits_f16,
    void* m_all,
    void* l_all,
    void* alpha_out,
    void* w_out_f16,
    int H_q,
    int tc,
    float scale,
    uint64_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    online_softmax_chunk_f16_kernel<<<dim3(H_q, 1, 1), dim3(256, 1, 1), 0, stream>>>(
        (const __half*)logits_f16, (float*)m_all, (float*)l_all, (float*)alpha_out, (__half*)w_out_f16, tc, scale
    );
    return (int)cudaGetLastError();
}

HS_EXPORT int hs_alpha_accum_f32_f16(
    void* acc,
    const void* delta_f16,
    const void* alpha,
    int H_q,
    int dim,
    uint64_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    alpha_accum_f32_f16_kernel<<<dim3(H_q, (dim + 255) / 256, 1), dim3(256, 1, 1), 0, stream>>>(
        (float*)acc, (const __half*)delta_f16, (const float*)alpha, H_q, dim
    );
    return (int)cudaGetLastError();
}

HS_EXPORT int hs_fwht64_quant_pack_multiband(
    const void* lat_f16,
    void* code_packed,
    void* code_scales,
    int N_tok,
    int n4, int n3, int n2,
    uint64_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int n_blocks = n4 + n3 + n2;
    fwht64_quant_pack_multiband_kernel<<<dim3(N_tok, n_blocks, 1), dim3(32, 1, 1), 0, stream>>>(
        (const __half*)lat_f16, (uint8_t*)code_packed, (__half*)code_scales, N_tok, n4, n3, n2
    );
    return (int)cudaGetLastError();
}

HS_EXPORT int hs_unpack_multiband_chunk_f16(
    const void* code_packed,
    const void* code_scales,
    void* out_z_f16,
    int row_offset,
    int T_chunk,
    int n4, int n3, int n2,
    uint64_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    unpack_multiband_chunk_f16_kernel<<<dim3(T_chunk, 1, 1), dim3(128, 1, 1), 0, stream>>>(
        (const uint8_t*)code_packed, (const __half*)code_scales, (__half*)out_z_f16,
        row_offset, T_chunk, n4, n3, n2
    );
    return (int)cudaGetLastError();
}

HS_EXPORT int hs_apply_rope_mu_corr_chunk_f16(
    void* k_chunk_f16,
    const void* mu_k_f32,
    const void* rope_inv_freq,
    const void* tok_to_corr,
    const void* corr_k_pack,
    const void* corr_k_sc,
    const void* inv_wf_k_f32,
    int row_offset,
    int pos_offset,
    int T_chunk,
    int H_kv,
    int hd,
    uint64_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    apply_rope_mu_corr_chunk_kernel<<<dim3(T_chunk, H_kv, 1), dim3(hd / 2, 1, 1), 0, stream>>>(
        (__half*)k_chunk_f16, (const float*)mu_k_f32, (const float*)rope_inv_freq,
        (const int32_t*)tok_to_corr, (const uint8_t*)corr_k_pack, (const __half*)corr_k_sc,
        (const float*)inv_wf_k_f32, row_offset, pos_offset, T_chunk, H_kv, hd
    );
    return (int)cudaGetLastError();
}

HS_EXPORT int hs_unpack_corr_v_f16(
    const void* corr_v_pack,
    const void* corr_v_sc,
    const void* inv_wf_v_f32,
    void* out_cv_f16,
    int K_corr,
    int kv_dim,
    uint64_t stream_ptr
) {
    if (K_corr <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    unpack_corr_v_f16_kernel<<<dim3(K_corr, 1, 1), dim3(128, 1, 1), 0, stream>>>(
        (const uint8_t*)corr_v_pack, (const __half*)corr_v_sc, (const float*)inv_wf_v_f32,
        (__half*)out_cv_f16, K_corr, kv_dim
    );
    return (int)cudaGetLastError();
}

HS_EXPORT int hs_dynamic_kv_decode_v2_fwd(
    const void* q_roped_bf16,
    const void* code_packed,
    const void* code_scales,
    const void* h_rrr_f16,
    const void* U_K_fused,
    const void* Q_K_fused,
    const void* mu_k_f32,
    const void* rope_inv_freq,
    const void* tok_to_corr,
    const void* corr_k_pack,
    const void* corr_k_sc,
    const void* corr_v_pack,
    const void* corr_v_sc,
    const void* inv_wf_k_f32,
    const void* inv_wf_v_f32,
    void* partial_m,
    void* partial_l,
    void* partial_oz,
    void* partial_or,
    void* partial_ocv,
    void* out_m,
    void* out_l,
    void* out_z,
    void* out_r,
    void* out_cv,
    int N_tok,
    int pos_offset,
    int H_q,
    int H_kv,
    int hd,
    int n4, int n3, int n2,
    int r_rrr,
    int n_splits,
    float scale,
    uint64_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int gqa = H_q / H_kv;
    int rank = (n4 + n3 + n2) * 64;
    if (gqa > 8 || rank > 768) return -2;

    const int T_TILE = 8;
    int r_stride = (r_rrr > 0 ? r_rrr : 1);
    size_t smem_bytes = (size_t)(T_TILE * rank + T_TILE * r_stride + T_TILE * hd + 8 * 4) * sizeof(float);

    dim3 grid(n_splits, H_kv, 1);
    dim3 block(128, 1, 1);

    dynamic_kv_decode_v2_splitk_kernel<8, 6, T_TILE><<<grid, block, smem_bytes, stream>>>(
        (const __nv_bfloat16*)q_roped_bf16,
        (const uint8_t*)code_packed,
        (const __half*)code_scales,
        (const __half*)h_rrr_f16,
        (const __half*)U_K_fused,
        (const __half*)Q_K_fused,
        (const float*)mu_k_f32,
        (const float*)rope_inv_freq,
        (const int32_t*)tok_to_corr,
        (const uint8_t*)corr_k_pack,
        (const __half*)corr_k_sc,
        (const uint8_t*)corr_v_pack,
        (const __half*)corr_v_sc,
        (const float*)inv_wf_k_f32,
        (const float*)inv_wf_v_f32,
        (float*)partial_m,
        (float*)partial_l,
        (float*)partial_oz,
        (float*)partial_or,
        (float*)partial_ocv,
        N_tok, pos_offset, H_q, H_kv, hd, n4, n3, n2, r_rrr, n_splits, scale
    );

    dynamic_kv_reduce_kernel<<<dim3(H_q, 1, 1), dim3(128, 1, 1), 0, stream>>>(
        (const float*)partial_m,
        (const float*)partial_l,
        (const float*)partial_oz,
        (const float*)partial_or,
        (const float*)partial_ocv,
        (float*)out_m,
        (float*)out_l,
        (float*)out_z,
        (float*)out_r,
        (float*)out_cv,
        n_splits, rank, r_rrr, hd
    );
    return (int)cudaGetLastError();
}

HS_EXPORT int hs_dynamic_kv_decode_fwd(
    const void* q_roped_bf16,
    const void* code_packed,
    const void* code_scales,
    const void* h_rrr_f16,
    const void* U_K_fused,
    const void* Q_K_fused,
    const void* mu_k_f32,
    const void* rope_inv_freq,
    const void* tok_to_corr,
    const void* corr_k_pack,
    const void* corr_k_sc,
    const void* corr_v_pack,
    const void* corr_v_sc,
    const void* inv_wf_k_f32,
    const void* inv_wf_v_f32,
    void* partial_m,
    void* partial_l,
    void* partial_oz,
    void* partial_or,
    void* partial_ocv,
    void* out_m,
    void* out_l,
    void* out_z,
    void* out_r,
    void* out_cv,
    int N_tok,
    int pos_offset,
    int H_q,
    int H_kv,
    int hd,
    int n4, int n3, int n2,
    int r_rrr,
    int n_splits,
    float scale,
    uint64_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int gqa = H_q / H_kv;
    int rank = (n4 + n3 + n2) * 64;
    size_t smem_bytes = (size_t)(rank + (r_rrr > 0 ? r_rrr : 1) + hd + 8 * 4) * sizeof(float);

    dim3 grid(n_splits, H_kv, 1);
    dim3 block(128, 1, 1);

    if (gqa <= 8) {
        dynamic_kv_decode_splitk_kernel<8><<<grid, block, smem_bytes, stream>>>(
            (const __nv_bfloat16*)q_roped_bf16,
            (const uint8_t*)code_packed,
            (const __half*)code_scales,
            (const __half*)h_rrr_f16,
            (const __half*)U_K_fused,
            (const __half*)Q_K_fused,
            (const float*)mu_k_f32,
            (const float*)rope_inv_freq,
            (const int32_t*)tok_to_corr,
            (const uint8_t*)corr_k_pack,
            (const __half*)corr_k_sc,
            (const uint8_t*)corr_v_pack,
            (const __half*)corr_v_sc,
            (const float*)inv_wf_k_f32,
            (const float*)inv_wf_v_f32,
            (float*)partial_m,
            (float*)partial_l,
            (float*)partial_oz,
            (float*)partial_or,
            (float*)partial_ocv,
            N_tok, pos_offset, H_q, H_kv, hd, n4, n3, n2, r_rrr, n_splits, scale
        );
    } else {
        return -2;
    }

    dynamic_kv_reduce_kernel<<<dim3(H_q, 1, 1), dim3(128, 1, 1), 0, stream>>>(
        (const float*)partial_m,
        (const float*)partial_l,
        (const float*)partial_oz,
        (const float*)partial_or,
        (const float*)partial_ocv,
        (float*)out_m,
        (float*)out_l,
        (float*)out_z,
        (float*)out_r,
        (float*)out_cv,
        n_splits, rank, r_rrr, hd
    );
    return (int)cudaGetLastError();
}

/*
 * Fused Hot-Tail Attention + Exact LSE Merge with Compressed Attention Output (1 launch vs 26!).
 *   Grid:  (H_q, 1, 1)
 *   Block: (128, 1, 1) -- supports any hd <= 256 (e.g. 64, 128, 256)
 * Reads BF16 q, k_hot, v_hot directly from pre-allocated [1, H_kv, cap_hot, hd] buffers
 * (ZERO torch.cat, ZERO FP32 cast tensors, ZERO intermediate HBM traffic!) and writes BF16 out.
 */
__global__ void hot_attn_merge_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,        // [H_q, hd]
    const __nv_bfloat16* __restrict__ k_hot_bf16,    // [H_kv, cap_hot, hd]
    const __nv_bfloat16* __restrict__ v_hot_bf16,    // [H_kv, cap_hot, hd]
    const float* __restrict__ out_comp_f32,          // [H_q, hd]
    const float* __restrict__ m_comp_f32,            // [H_q]
    const float* __restrict__ l_comp_f32,            // [H_q]
    __nv_bfloat16* __restrict__ out_bf16,            // [H_q, hd]
    int N_hot,
    int cap_hot,
    int H_q,
    int H_kv,
    int hd,
    float scale
) {
    int hq = blockIdx.x;
    if (hq >= H_q) return;
    int gqa = H_q / H_kv;
    int hkv = hq / gqa;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    __shared__ float s_warp[4];

    int d0 = tid;
    int d1 = tid + 128;
    float q0 = (d0 < hd) ? __bfloat162float(q_bf16[(size_t)hq * hd + d0]) : 0.0f;
    float q1 = (d1 < hd) ? __bfloat162float(q_bf16[(size_t)hq * hd + d1]) : 0.0f;

    float m_hot = -1e30f;
    float l_hot = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    const __nv_bfloat16* k_base = k_hot_bf16 + (size_t)hkv * cap_hot * hd;
    const __nv_bfloat16* v_base = v_hot_bf16 + (size_t)hkv * cap_hot * hd;

    for (int t = 0; t < N_hot; ++t) {
        const __nv_bfloat16* kt = k_base + (size_t)t * hd;
        float prod = 0.0f;
        if (d0 < hd) prod += q0 * __bfloat162float(kt[d0]);
        if (d1 < hd) prod += q1 * __bfloat162float(kt[d1]);

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_down_sync(0xffffffff, prod, off);
        }
        if (lane == 0) s_warp[warp_id] = prod;
        __syncthreads();

        float logit = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * scale;
        float m_new = fmaxf(m_hot, logit);
        float alpha = __expf(m_hot - m_new);
        float w = __expf(logit - m_new);
        l_hot = l_hot * alpha + w;
        m_hot = m_new;

        const __nv_bfloat16* vt = v_base + (size_t)t * hd;
        if (d0 < hd) o0 = fmaf(w, __bfloat162float(vt[d0]), o0 * alpha);
        if (d1 < hd) o1 = fmaf(w, __bfloat162float(vt[d1]), o1 * alpha);
        __syncthreads();
    }

    float mc = m_comp_f32[hq];
    float lc = l_comp_f32[hq];
    float m_tot = fmaxf(mc, m_hot);
    float ec = lc * __expf(mc - m_tot);
    float eh = l_hot * __expf(m_hot - m_tot);
    float inv_denom = 1.0f / fmaxf(ec + eh, 1e-12f);
    float inv_lhot = 1.0f / fmaxf(l_hot, 1e-12f);

    if (d0 < hd) {
        float oc0 = out_comp_f32[(size_t)hq * hd + d0];
        float oh0 = o0 * inv_lhot;
        out_bf16[(size_t)hq * hd + d0] = __float2bfloat16((ec * oc0 + eh * oh0) * inv_denom);
    }
    if (d1 < hd) {
        float oc1 = out_comp_f32[(size_t)hq * hd + d1];
        float oh1 = o1 * inv_lhot;
        out_bf16[(size_t)hq * hd + d1] = __float2bfloat16((ec * oc1 + eh * oh1) * inv_denom);
    }
}

HS_EXPORT int hs_hot_attn_merge_bf16(
    const void* q_bf16,
    const void* k_hot_bf16,
    const void* v_hot_bf16,
    const void* out_comp_f32,
    const void* m_comp_f32,
    const void* l_comp_f32,
    void* out_bf16,
    int N_hot,
    int cap_hot,
    int H_q,
    int H_kv,
    int hd,
    float scale,
    uint64_t stream_ptr
) {
    if (hd > 256) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    hot_attn_merge_bf16_kernel<<<dim3(H_q, 1, 1), dim3(128, 1, 1), 0, stream>>>(
        (const __nv_bfloat16*)q_bf16,
        (const __nv_bfloat16*)k_hot_bf16,
        (const __nv_bfloat16*)v_hot_bf16,
        (const float*)out_comp_f32,
        (const float*)m_comp_f32,
        (const float*)l_comp_f32,
        (__nv_bfloat16*)out_bf16,
        N_hot, cap_hot, H_q, H_kv, hd, scale
    );
    return (int)cudaGetLastError();
}

/*
 * Full-Model CUDA-Graph Compatible Hot-Tail Append & Merge (reads N_hot from GPU int32* pointer!).
 * Allows capturing ALL 28+ transformer layers (RMSNorm + QKV + RoPE + v4 Compressed Attn +
 * Hot-Tail Append/Merge + MLP + lm_head) inside ONE single outer torch.cuda.CUDAGraph!
 */
__global__ void append_hot_bf16_ptr_kernel(
    __nv_bfloat16* __restrict__ k_hot_buf,           // [H_kv, cap_hot, hd]
    __nv_bfloat16* __restrict__ v_hot_buf,           // [H_kv, cap_hot, hd]
    const __nv_bfloat16* __restrict__ k_new_bf16,    // [H_kv, hd]
    const __nv_bfloat16* __restrict__ v_new_bf16,    // [H_kv, hd]
    const int32_t* __restrict__ hot_len_ptr,         // [1] GPU int32: write index (before increment)
    int cap_hot,
    int H_kv,
    int hd
) {
    int hkv = blockIdx.x;
    int d = threadIdx.x;
    if (hkv >= H_kv || d >= hd) return;
    int pos = hot_len_ptr[0];
    if (pos < 0 || pos >= cap_hot) return;
    size_t dst_idx = ((size_t)hkv * cap_hot + pos) * hd + d;
    size_t src_idx = (size_t)hkv * hd + d;
    k_hot_buf[dst_idx] = k_new_bf16[src_idx];
    v_hot_buf[dst_idx] = v_new_bf16[src_idx];
}

__global__ void hot_attn_merge_bf16_ptr_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,        // [H_q, hd]
    const __nv_bfloat16* __restrict__ k_hot_bf16,    // [H_kv, cap_hot, hd]
    const __nv_bfloat16* __restrict__ v_hot_bf16,    // [H_kv, cap_hot, hd]
    const float* __restrict__ out_comp_f32,          // [H_q, hd]
    const float* __restrict__ m_comp_f32,            // [H_q]
    const float* __restrict__ l_comp_f32,            // [H_q]
    __nv_bfloat16* __restrict__ out_bf16,            // [H_q, hd]
    const int32_t* __restrict__ hot_len_ptr,         // [1] GPU int32: N_hot = hot_len_ptr[0] + 1
    int cap_hot,
    int H_q,
    int H_kv,
    int hd,
    float scale
) {
    int hq = blockIdx.x;
    if (hq >= H_q) return;
    int N_hot = hot_len_ptr[0] + 1;
    if (N_hot > cap_hot) N_hot = cap_hot;
    int gqa = H_q / H_kv;
    int hkv = hq / gqa;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    __shared__ float s_warp[4];

    int d0 = tid;
    int d1 = tid + 128;
    float q0 = (d0 < hd) ? __bfloat162float(q_bf16[(size_t)hq * hd + d0]) : 0.0f;
    float q1 = (d1 < hd) ? __bfloat162float(q_bf16[(size_t)hq * hd + d1]) : 0.0f;

    float m_hot = -1e30f;
    float l_hot = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    const __nv_bfloat16* k_base = k_hot_bf16 + (size_t)hkv * cap_hot * hd;
    const __nv_bfloat16* v_base = v_hot_bf16 + (size_t)hkv * cap_hot * hd;

    for (int t = 0; t < N_hot; ++t) {
        const __nv_bfloat16* kt = k_base + (size_t)t * hd;
        float prod = 0.0f;
        if (d0 < hd) prod += q0 * __bfloat162float(kt[d0]);
        if (d1 < hd) prod += q1 * __bfloat162float(kt[d1]);

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_down_sync(0xffffffff, prod, off);
        }
        if (lane == 0) s_warp[warp_id] = prod;
        __syncthreads();

        float logit = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * scale;
        float m_new = fmaxf(m_hot, logit);
        float alpha = __expf(m_hot - m_new);
        float w = __expf(logit - m_new);
        l_hot = l_hot * alpha + w;
        m_hot = m_new;

        const __nv_bfloat16* vt = v_base + (size_t)t * hd;
        if (d0 < hd) o0 = fmaf(w, __bfloat162float(vt[d0]), o0 * alpha);
        if (d1 < hd) o1 = fmaf(w, __bfloat162float(vt[d1]), o1 * alpha);
        __syncthreads();
    }

    float mc = m_comp_f32[hq];
    float lc = l_comp_f32[hq];
    float m_tot = fmaxf(mc, m_hot);
    float ec = lc * __expf(mc - m_tot);
    float eh = l_hot * __expf(m_hot - m_tot);
    float inv_denom = 1.0f / fmaxf(ec + eh, 1e-12f);
    float inv_lhot = 1.0f / fmaxf(l_hot, 1e-12f);

    if (d0 < hd) {
        float oc0 = out_comp_f32[(size_t)hq * hd + d0];
        float oh0 = o0 * inv_lhot;
        out_bf16[(size_t)hq * hd + d0] = __float2bfloat16((ec * oc0 + eh * oh0) * inv_denom);
    }
    if (d1 < hd) {
        float oc1 = out_comp_f32[(size_t)hq * hd + d1];
        float oh1 = o1 * inv_lhot;
        out_bf16[(size_t)hq * hd + d1] = __float2bfloat16((ec * oc1 + eh * oh1) * inv_denom);
    }
}

HS_EXPORT int hs_append_hot_bf16_ptr(
    void* k_hot_buf,
    void* v_hot_buf,
    const void* k_new_bf16,
    const void* v_new_bf16,
    const void* hot_len_ptr,
    int cap_hot,
    int H_kv,
    int hd,
    uint64_t stream_ptr
) {
    if (hd > 256) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    append_hot_bf16_ptr_kernel<<<dim3(H_kv, 1, 1), dim3(hd, 1, 1), 0, stream>>>(
        (__nv_bfloat16*)k_hot_buf,
        (__nv_bfloat16*)v_hot_buf,
        (const __nv_bfloat16*)k_new_bf16,
        (const __nv_bfloat16*)v_new_bf16,
        (const int32_t*)hot_len_ptr,
        cap_hot, H_kv, hd
    );
    return (int)cudaGetLastError();
}

HS_EXPORT int hs_hot_attn_merge_bf16_ptr(
    const void* q_bf16,
    const void* k_hot_bf16,
    const void* v_hot_bf16,
    const void* out_comp_f32,
    const void* m_comp_f32,
    const void* l_comp_f32,
    void* out_bf16,
    const void* hot_len_ptr,
    int cap_hot,
    int H_q,
    int H_kv,
    int hd,
    float scale,
    uint64_t stream_ptr
) {
    if (hd > 256) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    hot_attn_merge_bf16_ptr_kernel<<<dim3(H_q, 1, 1), dim3(128, 1, 1), 0, stream>>>(
        (const __nv_bfloat16*)q_bf16,
        (const __nv_bfloat16*)k_hot_bf16,
        (const __nv_bfloat16*)v_hot_bf16,
        (const float*)out_comp_f32,
        (const float*)m_comp_f32,
        (const float*)l_comp_f32,
        (__nv_bfloat16*)out_bf16,
        (const int32_t*)hot_len_ptr,
        cap_hot, H_q, H_kv, hd, scale
    );
    return (int)cudaGetLastError();
}

} // extern "C"
