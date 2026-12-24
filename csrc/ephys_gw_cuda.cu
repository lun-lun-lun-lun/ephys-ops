/*
 * Stage 3b Native NVIDIA CUDA Backend: Entropic Gromov-Wasserstein Optimal Transport
 * (csrc/ephys_gw_cuda.cu) — Apache-2.0 License
 *
 * Accelerates cross-organoid / chronic multi-day HD-MEA (500-4,096 electrode) manifold
 * alignment using cuBLAS SGEMM + fused log-domain Sinkhorn CUDA kernels with zero PyTorch
 * runtime dependency. Build with: cmake -S csrc -B build -DEPHYS_OPS_ENABLE_CUDA=ON
 */

#include "ephys_ops.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdlib.h>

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
        float v = D_a[i * m_a + k];
        sa += v * v;
    }
    float sb = 0.0f;
    for (int32_t k = 0; k < m_b; ++k) {
        float v = D_b[j * m_b + k];
        sb += v * v;
    }
    const_c[i * m_b + j] = sa / (float)m_a + sb / (float)m_b;
}

__global__ void kernel_init_cost_and_K(
    const float *__restrict__ const_c,
    const float *__restrict__ prod_ab,
    const float *__restrict__ anchor_cost,
    float anchor_weight,
    float inv_eps,
    float *__restrict__ K_mat,
    int32_t n_tot
) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tot) return;
    float cost = const_c[idx] - 2.0f * prod_ab[idx];
    if (anchor_cost && anchor_weight > 0.0f) {
        cost += anchor_weight * anchor_cost[idx];
    }
    K_mat[idx] = -cost * inv_eps;
}

__global__ void kernel_sinkhorn_row(
    const float *__restrict__ K_mat,
    const float *__restrict__ v,
    float *__restrict__ u,
    float log_p,
    int32_t m_a,
    int32_t m_b
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m_a) return;
    const float *row = K_mat + i * m_b;
    float mx = -1e30f;
    for (int32_t j = 0; j < m_b; ++j) {
        float val = row[j] + v[j];
        if (val > mx) mx = val;
    }
    float sum_e = 0.0f;
    for (int32_t j = 0; j < m_b; ++j) {
        sum_e += expf(row[j] + v[j] - mx);
    }
    u[i] = log_p - (mx + logf(fmaxf(sum_e, 1e-30f)));
}

__global__ void kernel_sinkhorn_col(
    const float *__restrict__ K_mat,
    const float *__restrict__ u,
    float *__restrict__ v,
    float log_q,
    int32_t m_a,
    int32_t m_b
) {
    int32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m_b) return;
    float mx = -1e30f;
    for (int32_t i = 0; i < m_a; ++i) {
        float val = K_mat[i * m_b + j] + u[i];
        if (val > mx) mx = val;
    }
    float sum_e = 0.0f;
    for (int32_t i = 0; i < m_a; ++i) {
        sum_e += expf(K_mat[i * m_b + j] + u[i] - mx);
    }
    v[j] = log_q - (mx + logf(fmaxf(sum_e, 1e-30f)));
}

__global__ void kernel_blend_transport(
    const float *__restrict__ K_mat,
    const float *__restrict__ u,
    const float *__restrict__ v,
    float *__restrict__ T,
    float blend_new,
    int32_t m_a,
    int32_t m_b
) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m_a * m_b) return;
    int32_t i = idx / m_b;
    int32_t j = idx % m_b;
    float t_new = expf(K_mat[idx] + u[i] + v[j]);
    T[idx] = blend_new * t_new + (1.0f - blend_new) * T[idx];
}

__global__ void kernel_fill_uniform(float *arr, int32_t n, float val) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) arr[idx] = val;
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
    float *T_out,
    float *loss_out
) {
    if (!D_a || !D_b || !T_out || m_a <= 0 || m_b <= 0) return -1;
    int32_t n_tot = m_a * m_b;
    float *d_Da = NULL, *d_Db = NULL, *d_cc = NULL, *d_T = NULL, *d_tmp = NULL, *d_prod = NULL, *d_K = NULL;
    float *d_anc = NULL, *d_u = NULL, *d_v = NULL;

    cudaMalloc(&d_Da, sizeof(float) * (size_t)(m_a * m_a));
    cudaMalloc(&d_Db, sizeof(float) * (size_t)(m_b * m_b));
    cudaMalloc(&d_cc, sizeof(float) * (size_t)n_tot);
    cudaMalloc(&d_T, sizeof(float) * (size_t)n_tot);
    cudaMalloc(&d_tmp, sizeof(float) * (size_t)n_tot);
    cudaMalloc(&d_prod, sizeof(float) * (size_t)n_tot);
    cudaMalloc(&d_K, sizeof(float) * (size_t)n_tot);
    cudaMalloc(&d_u, sizeof(float) * (size_t)m_a);
    cudaMalloc(&d_v, sizeof(float) * (size_t)m_b);
    if (anchor_cost && anchor_weight > 0.0f) {
        cudaMalloc(&d_anc, sizeof(float) * (size_t)n_tot);
        cudaMemcpy(d_anc, anchor_cost, sizeof(float) * (size_t)n_tot, cudaMemcpyHostToDevice);
    }

    cudaMemcpy(d_Da, D_a, sizeof(float) * (size_t)(m_a * m_a), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Db, D_b, sizeof(float) * (size_t)(m_b * m_b), cudaMemcpyHostToDevice);

    dim3 blk2(16, 16);
    dim3 grd2((m_b + 15) / 16, (m_a + 15) / 16);
    kernel_build_const_c<<<grd2, blk2>>>(d_Da, d_Db, d_cc, m_a, m_b);

    int32_t th = 256;
    int32_t blk_tot = (n_tot + th - 1) / th;
    kernel_fill_uniform<<<blk_tot, th>>>(d_T, n_tot, 1.0f / (float)n_tot);

    cublasHandle_t handle;
    cublasCreate(&handle);
    const float alpha = 1.0f, beta = 0.0f;
    float log_p = logf(1.0f / (float)m_a);
    float log_q = logf(1.0f / (float)m_b);
    float inv_eps = 1.0f / fmaxf(eps, 1e-6f);

    for (int32_t out_it = 0; out_it < n_outer; ++out_it) {
        /* Row-major tmp = D_a @ T  <=>  Col-major tmp^T = T^T @ D_a^T */
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m_b, m_a, m_a, &alpha, d_T, m_b, d_Da, m_a, &beta, d_tmp, m_b);
        /* Row-major prod = tmp @ D_b^T  <=>  Col-major prod^T = D_b @ tmp^T */
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, m_b, m_a, m_b, &alpha, d_Db, m_b, d_tmp, m_b, &beta, d_prod, m_b);

        kernel_init_cost_and_K<<<blk_tot, th>>>(d_cc, d_prod, d_anc, anchor_weight, inv_eps, d_K, n_tot);
        cudaMemset(d_u, 0, sizeof(float) * (size_t)m_a);
        cudaMemset(d_v, 0, sizeof(float) * (size_t)m_b);

        for (int32_t s = 0; s < n_sinkhorn; ++s) {
            kernel_sinkhorn_row<<<(m_a + th - 1) / th, th>>>(d_K, d_v, d_u, log_p, m_a, m_b);
            kernel_sinkhorn_col<<<(m_b + th - 1) / th, th>>>(d_K, d_u, d_v, log_q, m_a, m_b);
        }
        kernel_blend_transport<<<blk_tot, th>>>(d_K, d_u, d_v, d_T, 0.65f, m_a, m_b);
    }

    cudaMemcpy(T_out, d_T, sizeof(float) * (size_t)n_tot, cudaMemcpyDeviceToHost);

    if (loss_out) {
        float *h_cc = (float *)malloc(sizeof(float) * (size_t)n_tot);
        float *h_pr = (float *)malloc(sizeof(float) * (size_t)n_tot);
        if (h_cc && h_pr) {
            cudaMemcpy(h_cc, d_cc, sizeof(float) * (size_t)n_tot, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_pr, d_prod, sizeof(float) * (size_t)n_tot, cudaMemcpyDeviceToHost);
            double acc = 0.0;
            for (int32_t i = 0; i < n_tot; ++i) {
                double c_val = (double)h_cc[i] - 2.0 * (double)h_pr[i];
                if (anchor_cost && anchor_weight > 0.0f) c_val += (double)anchor_weight * (double)anchor_cost[i];
                acc += c_val * (double)T_out[i];
            }
            *loss_out = (float)acc;
        }
        free(h_cc);
        free(h_pr);
    }

    cublasDestroy(handle);
    cudaFree(d_Da); cudaFree(d_Db); cudaFree(d_cc); cudaFree(d_T);
    cudaFree(d_tmp); cudaFree(d_prod); cudaFree(d_K); cudaFree(d_u); cudaFree(d_v);
    if (d_anc) cudaFree(d_anc);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
}
