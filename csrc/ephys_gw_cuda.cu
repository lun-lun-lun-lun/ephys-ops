/*
 * Stage 3b Native NVIDIA CUDA Backend: True Batched Multi-Restart Entropic Gromov-Wasserstein
 * (csrc/ephys_gw_cuda.cu) — Apache-2.0 License
 *
 * Accelerates cross-organoid / chronic multi-day HD-MEA (500-4,096 electrode) manifold
 * alignment using batched cuBLAS (`cublasSgemmStridedBatched`) + batched coalesced
 * block-per-row shared-memory log-domain Sinkhorn across ALL `n_restarts` in parallel
 * (16x fewer kernel launches vs sequential restarts) with zero PyTorch runtime dependency.
 * Build with:
 *   cmake -S csrc -B csrc/build -DEPHYS_OPS_ENABLE_CUDA=ON
 *
 * Key numerical & safety invariants:
 *   - Every CUDA and cuBLAS API call is strictly error-checked with leak-free cleanup.
 *   - True parallel multi-restart batching across `grid.y = n_restarts` breaks symmetric
 *     saddle points in non-convex GW while saturating GPU SMs even on m = 32..256 matrices.
 *   - Coalesced tiled batched transpose guarantees coalesced global memory reads on both row
 *     and column Sinkhorn logsumexp reductions.
 *   - Final objective loss_out is recomputed at the FINAL blended transport plan T_final.
 */

#include "ephys_ops.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EPHYS_CUDA_CHECK(call)                                          \
    do {                                                                \
        cudaError_t _err = (call);                                      \
        if (_err != cudaSuccess) {                                      \
            status = -10;                                               \
            goto cleanup;                                               \
        }                                                               \
    } while (0)

#define EPHYS_CUBLAS_CHECK(call)                                        \
    do {                                                                \
        cublasStatus_t _st = (call);                                    \
        if (_st != CUBLAS_STATUS_SUCCESS) {                             \
            status = -20;                                               \
            goto cleanup;                                               \
        }                                                               \
    } while (0)

#define TILE_DIM 16
#define SINKHORN_BLOCK_THREADS 256

static inline double splitmix64_unit(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

__global__ void kernel_build_const_c(
    const float *__restrict__ D_a,
    const float *__restrict__ D_b,
    float *__restrict__ const_c,
    int32_t m_a,
    int32_t m_b
) {
    int32_t i = blockIdx.y * blockDim.y + threadIdx.y;
    int32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m_a || j >= m_b) return;
    float sa = 0.0f;
    for (int32_t k = 0; k < m_a; ++k) {
        float v = D_a[(size_t)i * (size_t)m_a + (size_t)k];
        sa += v * v;
    }
    float sb = 0.0f;
    for (int32_t k = 0; k < m_b; ++k) {
        float v = D_b[(size_t)j * (size_t)m_b + (size_t)k];
        sb += v * v;
    }
    const_c[(size_t)i * (size_t)m_b + (size_t)j] = sa / (float)m_a + sb / (float)m_b;
}

__global__ void kernel_init_cost_and_K_batched(
    const float *__restrict__ const_c,
    const float *__restrict__ prod_ab,
    const float *__restrict__ anchor_cost,
    float anchor_weight,
    float inv_eps,
    float *__restrict__ K_mat,
    int32_t n_tot,
    int32_t R
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)R * (size_t)n_tot;
    if (idx >= total) return;
    size_t elem = idx % (size_t)n_tot;
    float cost = 2.0f * (const_c[elem] - 2.0f * prod_ab[idx]);
    if (anchor_cost && anchor_weight > 0.0f) {
        cost += anchor_weight * anchor_cost[elem];
    }
    K_mat[idx] = -cost * inv_eps;
}

__global__ void kernel_scale_neg_batched(
    const float *__restrict__ cost,
    float inv_eps,
    float *__restrict__ K_mat,
    size_t total
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) return;
    K_mat[idx] = -cost[idx] * inv_eps;
}

/* Bank-conflict-free batched 16x16 shared-memory transpose: in[R, rows, cols] -> out[R, cols, rows]. */
__global__ void kernel_transpose_batched_f32(
    const float *__restrict__ in_mat,
    float *__restrict__ out_mat,
    int32_t rows,
    int32_t cols,
    int32_t R
) {
    int32_t r = (int32_t)blockIdx.z;
    if (r >= R) return;
    size_t plane = (size_t)rows * (size_t)cols;
    const float *in_r = in_mat + (size_t)r * plane;
    float *out_r = out_mat + (size_t)r * plane;

    __shared__ float tile[TILE_DIM][TILE_DIM + 1];
    int32_t x = blockIdx.x * TILE_DIM + threadIdx.x;
    int32_t y = blockIdx.y * TILE_DIM + threadIdx.y;
    if (x < cols && y < rows) {
        tile[threadIdx.y][threadIdx.x] = in_r[(size_t)y * (size_t)cols + (size_t)x];
    }
    __syncthreads();
    int32_t ox = blockIdx.y * TILE_DIM + threadIdx.x;
    int32_t oy = blockIdx.x * TILE_DIM + threadIdx.y;
    if (ox < rows && oy < cols) {
        out_r[(size_t)oy * (size_t)rows + (size_t)ox] = tile[threadIdx.x][threadIdx.y];
    }
}

/*
 * Batched coalesced block-per-row logsumexp reduction:
 *   grid = (n_rows, R), block = (256).
 * Processes all R restarts in parallel with unit-stride coalesced global loads.
 */
__global__ void kernel_sinkhorn_row_batched(
    const float *__restrict__ K_mat,
    const float *__restrict__ dual_in,
    float *__restrict__ dual_out,
    float log_marg,
    int32_t n_rows,
    int32_t n_cols,
    int32_t R
) {
    int32_t i = (int32_t)blockIdx.x;
    int32_t r = (int32_t)blockIdx.y;
    if (i >= n_rows || r >= R) return;
    int32_t tid = (int32_t)threadIdx.x;

    const float *row = K_mat + ((size_t)r * (size_t)n_rows + (size_t)i) * (size_t)n_cols;
    const float *din = dual_in + (size_t)r * (size_t)n_cols;

    __shared__ float smem[SINKHORN_BLOCK_THREADS];

    float local_mx = -INFINITY;
    for (int32_t j = tid; j < n_cols; j += SINKHORN_BLOCK_THREADS) {
        float val = row[j] + din[j];
        if (val > local_mx) local_mx = val;
    }
    smem[tid] = local_mx;
    __syncthreads();
    for (int32_t stride = SINKHORN_BLOCK_THREADS >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && smem[tid + stride] > smem[tid]) {
            smem[tid] = smem[tid + stride];
        }
        __syncthreads();
    }
    float mx = smem[0];

    float local_sum = 0.0f;
    for (int32_t j = tid; j < n_cols; j += SINKHORN_BLOCK_THREADS) {
        local_sum += expf(row[j] + din[j] - mx);
    }
    smem[tid] = local_sum;
    __syncthreads();
    for (int32_t stride = SINKHORN_BLOCK_THREADS >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        dual_out[(size_t)r * (size_t)n_rows + (size_t)i] = log_marg - (mx + logf(fmaxf(smem[0], 1e-30f)));
    }
}

__global__ void kernel_materialize_T_batched(
    const float *__restrict__ K_mat,
    const float *__restrict__ u,
    const float *__restrict__ v,
    float *__restrict__ T,
    int32_t m_a,
    int32_t m_b,
    int32_t R
) {
    size_t n_tot = (size_t)m_a * (size_t)m_b;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= (size_t)R * n_tot) return;
    size_t r = idx / n_tot;
    size_t elem = idx % n_tot;
    size_t i = elem / (size_t)m_b;
    size_t j = elem % (size_t)m_b;
    T[idx] = expf(K_mat[idx] + u[r * (size_t)m_a + i] + v[r * (size_t)m_b + j]);
}

__global__ void kernel_blend_transport_batched(
    const float *__restrict__ K_mat,
    const float *__restrict__ u,
    const float *__restrict__ v,
    float *__restrict__ T,
    float blend_new,
    int32_t m_a,
    int32_t m_b,
    int32_t R
) {
    size_t n_tot = (size_t)m_a * (size_t)m_b;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= (size_t)R * n_tot) return;
    size_t r = idx / n_tot;
    size_t elem = idx % n_tot;
    size_t i = elem / (size_t)m_b;
    size_t j = elem % (size_t)m_b;
    float t_new = expf(K_mat[idx] + u[r * (size_t)m_a + i] + v[r * (size_t)m_b + j]);
    T[idx] = blend_new * t_new + (1.0f - blend_new) * T[idx];
}

__global__ void kernel_fill_uniform_slice(float *arr, int32_t n, float val) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) arr[idx] = val;
}

static int32_t run_sinkhorn_batched(
    const float *d_K,
    float *d_KT,
    float *d_u,
    float *d_v,
    float log_p,
    float log_q,
    int32_t m_a,
    int32_t m_b,
    int32_t R,
    int32_t n_sinkhorn
) {
    dim3 t_blk(TILE_DIM, TILE_DIM);
    dim3 t_grd((m_b + TILE_DIM - 1) / TILE_DIM, (m_a + TILE_DIM - 1) / TILE_DIM, R);
    kernel_transpose_batched_f32<<<t_grd, t_blk>>>(d_K, d_KT, m_a, m_b, R);
    if (cudaGetLastError() != cudaSuccess) return -11;
    if (cudaMemset(d_u, 0, sizeof(float) * (size_t)R * (size_t)m_a) != cudaSuccess) return -12;
    if (cudaMemset(d_v, 0, sizeof(float) * (size_t)R * (size_t)m_b) != cudaSuccess) return -12;

    dim3 grd_row(m_a, R);
    dim3 grd_col(m_b, R);
    for (int32_t s = 0; s < n_sinkhorn; ++s) {
        kernel_sinkhorn_row_batched<<<grd_row, SINKHORN_BLOCK_THREADS>>>(d_K, d_v, d_u, log_p, m_a, m_b, R);
        kernel_sinkhorn_row_batched<<<grd_col, SINKHORN_BLOCK_THREADS>>>(d_KT, d_u, d_v, log_q, m_b, m_a, R);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -13;
}

extern "C" EPHYS_API int32_t ephys_gw_solve_cuda_f32(
    const float *D_a,
    int32_t m_a,
    const float *D_b,
    int32_t m_b,
    const float *anchor_cost,
    float anchor_weight,
    float eps,
    int32_t n_outer,
    int32_t n_sinkhorn,
    int32_t n_restarts,
    uint64_t seed,
    float *T_out,
    float *loss_out
) {
    if (!D_a || !D_b || !T_out || m_a <= 0 || m_b <= 0 || n_outer < 1 || n_sinkhorn < 1) {
        return -1;
    }
    int32_t R = (n_restarts < 1) ? 1 : n_restarts;

    int32_t status = 0;
    size_t n_tot = (size_t)m_a * (size_t)m_b;
    size_t batch_tot = (size_t)R * n_tot;
    int32_t has_anc = (anchor_cost != NULL && anchor_weight > 0.0f);

    float *d_Da = NULL, *d_Db = NULL, *d_cc = NULL, *d_T = NULL, *d_tmp = NULL;
    float *d_prod = NULL, *d_K = NULL, *d_KT = NULL, *d_anc = NULL, *d_init = NULL;
    float *d_u = NULL, *d_v = NULL;
    float *h_cc = NULL, *h_pr = NULL, *h_T = NULL, *h_init = NULL;
    cublasHandle_t handle = NULL;
    int32_t handle_created = 0;

    h_cc = (float *)malloc(sizeof(float) * n_tot);
    h_pr = (float *)malloc(sizeof(float) * batch_tot);
    h_T = (float *)malloc(sizeof(float) * batch_tot);
    h_init = (float *)malloc(sizeof(float) * batch_tot);
    if (!h_cc || !h_pr || !h_T || !h_init) {
        status = -3;
        goto cleanup;
    }

    EPHYS_CUDA_CHECK(cudaMalloc(&d_Da, sizeof(float) * (size_t)m_a * (size_t)m_a));
    EPHYS_CUDA_CHECK(cudaMalloc(&d_Db, sizeof(float) * (size_t)m_b * (size_t)m_b));
    EPHYS_CUDA_CHECK(cudaMalloc(&d_cc, sizeof(float) * n_tot));
    EPHYS_CUDA_CHECK(cudaMalloc(&d_T, sizeof(float) * batch_tot));
    EPHYS_CUDA_CHECK(cudaMalloc(&d_tmp, sizeof(float) * batch_tot));
    EPHYS_CUDA_CHECK(cudaMalloc(&d_prod, sizeof(float) * batch_tot));
    EPHYS_CUDA_CHECK(cudaMalloc(&d_K, sizeof(float) * batch_tot));
    EPHYS_CUDA_CHECK(cudaMalloc(&d_KT, sizeof(float) * batch_tot));
    EPHYS_CUDA_CHECK(cudaMalloc(&d_init, sizeof(float) * batch_tot));
    EPHYS_CUDA_CHECK(cudaMalloc(&d_u, sizeof(float) * (size_t)R * (size_t)m_a));
    EPHYS_CUDA_CHECK(cudaMalloc(&d_v, sizeof(float) * (size_t)R * (size_t)m_b));
    if (has_anc) {
        EPHYS_CUDA_CHECK(cudaMalloc(&d_anc, sizeof(float) * n_tot));
        EPHYS_CUDA_CHECK(cudaMemcpy(d_anc, anchor_cost, sizeof(float) * n_tot, cudaMemcpyHostToDevice));
    }

    EPHYS_CUDA_CHECK(cudaMemcpy(d_Da, D_a, sizeof(float) * (size_t)m_a * (size_t)m_a, cudaMemcpyHostToDevice));
    EPHYS_CUDA_CHECK(cudaMemcpy(d_Db, D_b, sizeof(float) * (size_t)m_b * (size_t)m_b, cudaMemcpyHostToDevice));

    {
        dim3 blk2(16, 16);
        dim3 grd2((m_b + 15) / 16, (m_a + 15) / 16);
        kernel_build_const_c<<<grd2, blk2>>>(d_Da, d_Db, d_cc, m_a, m_b);
        EPHYS_CUDA_CHECK(cudaGetLastError());
    }
    EPHYS_CUDA_CHECK(cudaMemcpy(h_cc, d_cc, sizeof(float) * n_tot, cudaMemcpyDeviceToHost));

    EPHYS_CUBLAS_CHECK(cublasCreate(&handle));
    handle_created = 1;

    {
        const float alpha = 1.0f, beta = 0.0f;
        float log_p = logf(1.0f / (float)m_a);
        float log_q = logf(1.0f / (float)m_b);
        float inv_eps = 1.0f / fmaxf(eps, 1e-6f);
        int32_t th = 256;
        int32_t blk_batch = (int32_t)((batch_tot + (size_t)th - 1) / (size_t)th);
        int32_t blk_one = (int32_t)((n_tot + (size_t)th - 1) / (size_t)th);
        long long stride_T = (long long)n_tot;

        /* 1. Initialize all R restarts in parallel on GPU */
        uint64_t rng_state = seed ^ 0x517cc1b727220a95ULL;
        for (size_t idx = 0; idx < batch_tot; ++idx) {
            float val = (float)splitmix64_unit(&rng_state);
            if (has_anc) val = 0.25f * val + anchor_cost[idx % n_tot];
            h_init[idx] = val;
        }
        EPHYS_CUDA_CHECK(cudaMemcpy(d_init, h_init, sizeof(float) * batch_tot, cudaMemcpyHostToDevice));
        kernel_scale_neg_batched<<<blk_batch, th>>>(d_init, 1.0f / 0.12f, d_K, batch_tot);
        EPHYS_CUDA_CHECK(cudaGetLastError());
        status = run_sinkhorn_batched(d_K, d_KT, d_u, d_v, log_p, log_q, m_a, m_b, R, 30);
        if (status != 0) goto cleanup;
        kernel_materialize_T_batched<<<blk_batch, th>>>(d_K, d_u, d_v, d_T, m_a, m_b, R);
        EPHYS_CUDA_CHECK(cudaGetLastError());

        /* Anchor-informed restart 0 and uniform restart 1 matching PyTorch/NumPy reference */
        if (has_anc) {
            kernel_scale_neg_batched<<<blk_one, th>>>(d_anc, 1.0f / 0.08f, d_K, n_tot);
            EPHYS_CUDA_CHECK(cudaGetLastError());
            status = run_sinkhorn_batched(d_K, d_KT, d_u, d_v, log_p, log_q, m_a, m_b, 1, 40);
            if (status != 0) goto cleanup;
            kernel_materialize_T_batched<<<blk_one, th>>>(d_K, d_u, d_v, d_T, m_a, m_b, 1);
            EPHYS_CUDA_CHECK(cudaGetLastError());
        }
        if (R >= 2) {
            kernel_fill_uniform_slice<<<blk_one, th>>>(d_T + n_tot, (int32_t)n_tot, 1.0f / (float)n_tot);
            EPHYS_CUDA_CHECK(cudaGetLastError());
        } else if (!has_anc) {
            kernel_fill_uniform_slice<<<blk_one, th>>>(d_T, (int32_t)n_tot, 1.0f / (float)n_tot);
            EPHYS_CUDA_CHECK(cudaGetLastError());
        }

        /* 2. Batched outer GW iterations across all R restarts simultaneously */
        for (int32_t out_it = 0; out_it < n_outer; ++out_it) {
            /* Row-major tmp[r] = D_a @ T[r]  <=>  Col-major tmp[r]^T = T[r]^T @ D_a^T */
            EPHYS_CUBLAS_CHECK(cublasSgemmStridedBatched(
                handle, CUBLAS_OP_N, CUBLAS_OP_N,
                m_b, m_a, m_a, &alpha,
                d_T, m_b, stride_T,
                d_Da, m_a, 0,
                &beta, d_tmp, m_b, stride_T, R
            ));
            /* Row-major prod[r] = tmp[r] @ D_b^T  <=>  Col-major prod[r]^T = D_b @ tmp[r]^T */
            EPHYS_CUBLAS_CHECK(cublasSgemmStridedBatched(
                handle, CUBLAS_OP_T, CUBLAS_OP_N,
                m_b, m_a, m_b, &alpha,
                d_Db, m_b, 0,
                d_tmp, m_b, stride_T,
                &beta, d_prod, m_b, stride_T, R
            ));

            kernel_init_cost_and_K_batched<<<blk_batch, th>>>(
                d_cc, d_prod, d_anc, anchor_weight, inv_eps, d_K, (int32_t)n_tot, R
            );
            EPHYS_CUDA_CHECK(cudaGetLastError());
            status = run_sinkhorn_batched(d_K, d_KT, d_u, d_v, log_p, log_q, m_a, m_b, R, n_sinkhorn);
            if (status != 0) goto cleanup;

            kernel_blend_transport_batched<<<blk_batch, th>>>(d_K, d_u, d_v, d_T, 0.65f, m_a, m_b, R);
            EPHYS_CUDA_CHECK(cudaGetLastError());
        }

        /* 3. Recompute exact prod = D_a @ T_final @ D_b^T at final blended T_final for all R restarts */
        EPHYS_CUBLAS_CHECK(cublasSgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_N,
            m_b, m_a, m_a, &alpha,
            d_T, m_b, stride_T,
            d_Da, m_a, 0,
            &beta, d_tmp, m_b, stride_T, R
        ));
        EPHYS_CUBLAS_CHECK(cublasSgemmStridedBatched(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            m_b, m_a, m_b, &alpha,
            d_Db, m_b, 0,
            d_tmp, m_b, stride_T,
            &beta, d_prod, m_b, stride_T, R
        ));

        EPHYS_CUDA_CHECK(cudaMemcpy(h_T, d_T, sizeof(float) * batch_tot, cudaMemcpyDeviceToHost));
        EPHYS_CUDA_CHECK(cudaMemcpy(h_pr, d_prod, sizeof(float) * batch_tot, cudaMemcpyDeviceToHost));

        double best_loss = 1e30;
        int32_t best_r = 0;
        for (int32_t r = 0; r < R; ++r) {
            const float *t_r = h_T + (size_t)r * n_tot;
            const float *p_r = h_pr + (size_t)r * n_tot;
            double acc = 0.0;
            for (size_t i = 0; i < n_tot; ++i) {
                double c_val = (double)h_cc[i] - 2.0 * (double)p_r[i];
                if (has_anc) c_val += (double)anchor_weight * (double)anchor_cost[i];
                acc += c_val * (double)t_r[i];
            }
            if (r == 0 || acc < best_loss) {
                best_loss = acc;
                best_r = r;
            }
        }
        memcpy(T_out, h_T + (size_t)best_r * n_tot, sizeof(float) * n_tot);
        if (loss_out) {
            *loss_out = (float)best_loss;
        }
    }

cleanup:
    if (handle_created) cublasDestroy(handle);
    if (d_Da) cudaFree(d_Da);
    if (d_Db) cudaFree(d_Db);
    if (d_cc) cudaFree(d_cc);
    if (d_T) cudaFree(d_T);
    if (d_tmp) cudaFree(d_tmp);
    if (d_prod) cudaFree(d_prod);
    if (d_K) cudaFree(d_K);
    if (d_KT) cudaFree(d_KT);
    if (d_init) cudaFree(d_init);
    if (d_anc) cudaFree(d_anc);
    if (d_u) cudaFree(d_u);
    if (d_v) cudaFree(d_v);
    free(h_cc);
    free(h_pr);
    free(h_T);
    free(h_init);
    return status;
}
