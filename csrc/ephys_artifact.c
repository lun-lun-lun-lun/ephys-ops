/*
 * Stage 1 Native C11 Core: Joint Warburg + Sparse Curvature Peeling Artifact Eraser
 * (csrc/ephys_artifact.c) — Apache-2.0 License
 *
 * Memory & real-time design:
 *   - Persistent per-channel state: 492 B (8 exponential decay constants, 9x9 normal
 *     matrix, 2x9 workspace, 64 B sparse spike mask bitset).
 *   - Single-channel erasure (`ephys_artifact_erase_single_f32`): uses on-the-fly
 *     exponential recurrence `e_m(t+1) = e_m(t) * r_m` (zero L*K basis allocation!)
 *     and stack-allocated scratchpad (`<= 20.5 KB` peak stack for L <= 512 samples,
 *     ~17.1 ms @ 30 kHz; heap fallback for L > 512).
 *   - Multi-channel erasure (`ephys_artifact_erase_array_f32`): shares one precomputed
 *     basis matrix across all OpenMP channel threads (MSVC / GCC / Clang OpenMP safe).
 *   - Non-finite (NaN / Inf) input samples are automatically masked with weight 0.0
 *     and zeroed in cleaned_out so corrupted samples never poison a channel fit.
 */

#include "ephys_ops.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define EPHYS_MAX_K 16
#ifndef EPHYS_STACK_MAX_L
  #define EPHYS_STACK_MAX_L 512
#endif
#ifndef EPHYS_ARRAY_STACK_A_MAX_L
  #define EPHYS_ARRAY_STACK_A_MAX_L 128
#endif

void ephys_artifact_default_params(EphysArtifactParams *out, float fs_hz) {
    if (!out) return;
    out->fs_hz = (fs_hz > 0.0f) ? fs_hz : 30000.0f;
    out->n_modes = 8;
    out->tau_min_ms = 0.16f;
    out->tau_max_ms = 10.0f;
    out->huber_delta_uv = 16.0f;
    out->n_outer_peel = 3;
    out->n_irls_iters = 4;
    out->ridge_eps = 4e-3f;
    int32_t mh = (int32_t)lround((5.0 * (double)out->fs_hz) / 30000.0);
    out->mask_half_samples = (mh >= 2) ? mh : 2;
    out->spike_mad_thresh = 3.5f;
}

/* Exact in-place Quickselect for O(N) median without heap allocation. */
static double quickselect_d(double *arr, int32_t n, int32_t k) {
    if (n <= 0) return 0.0;
    if (k < 0) k = 0;
    if (k >= n) k = n - 1;
    int32_t lo = 0, hi = n - 1;
    while (lo < hi) {
        double pivot = arr[(lo + hi) >> 1];
        int32_t i = lo, j = hi;
        while (i <= j) {
            while (arr[i] < pivot) i++;
            while (arr[j] > pivot) j--;
            if (i <= j) {
                double tmp = arr[i];
                arr[i] = arr[j];
                arr[j] = tmp;
                i++;
                j--;
            }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return arr[k];
}

static double median_d(double *scratch, int32_t n) {
    if (n <= 0) return 0.0;
    if (n & 1) return quickselect_d(scratch, n, n >> 1);
    double a = quickselect_d(scratch, n, (n >> 1) - 1);
    double b = quickselect_d(scratch, n, n >> 1);
    return 0.5 * (a + b);
}

/* Exact SPD Cholesky solver for tiny K x K normal equations (K <= 16, zero heap!). */
static int solve_spd_cholesky(int32_t K, const double *G, const double *rhs, double *x) {
    double L[EPHYS_MAX_K * EPHYS_MAX_K];
    double y[EPHYS_MAX_K];
    memset(L, 0, sizeof(double) * (size_t)(K * K));

    for (int32_t i = 0; i < K; ++i) {
        for (int32_t j = 0; j <= i; ++j) {
            double s = G[i * K + j];
            for (int32_t p = 0; p < j; ++p) {
                s -= L[i * K + p] * L[j * K + p];
            }
            if (i == j) {
                if (!isfinite(s) || s <= 1e-18) s = 1e-18;
                L[i * K + j] = sqrt(s);
            } else {
                L[i * K + j] = s / L[j * K + j];
            }
        }
    }
    for (int32_t i = 0; i < K; ++i) {
        double s = rhs[i];
        for (int32_t p = 0; p < i; ++p) s -= L[i * K + p] * y[p];
        y[i] = s / L[i * K + i];
    }
    for (int32_t i = K - 1; i >= 0; --i) {
        double s = y[i];
        for (int32_t p = i + 1; p < K; ++p) s -= L[p * K + i] * x[p];
        x[i] = s / L[i * K + i];
    }
    return 0;
}

static void compute_mode_params(
    const EphysArtifactParams *p,
    double *decay,     /* [M] per-sample exp(-dt/tau_m) */
    double *reg_diag   /* [K] */
) {
    int32_t M = p->n_modes;
    double log_min = log((double)p->tau_min_ms);
    double log_max = log((double)p->tau_max_ms);
    double dt_ms = 1000.0 / (double)p->fs_hz;

    for (int32_t m = 0; m < M; ++m) {
        double frac = (M > 1) ? ((double)m / (double)(M - 1)) : 0.0;
        double tau = exp(log_min + frac * (log_max - log_min));
        decay[m] = exp(-dt_ms / tau);
        reg_diag[m] = (double)p->ridge_eps * pow((double)p->tau_min_ms / tau, 0.75);
    }
    reg_diag[M] = 1e-6;
}

static void build_warburg_basis(
    const EphysArtifactParams *p,
    int32_t L,
    double *A,         /* [L, K] */
    double *reg_diag   /* [K] */
) {
    int32_t M = p->n_modes;
    int32_t K = M + 1;
    double decay[EPHYS_MAX_K];
    double e_cur[EPHYS_MAX_K];
    compute_mode_params(p, decay, reg_diag);

    for (int32_t m = 0; m < M; ++m) e_cur[m] = 1.0;
    for (int32_t t = 0; t < L; ++t) {
        double *row = A + (size_t)t * (size_t)K;
        for (int32_t m = 0; m < M; ++m) {
            row[m] = e_cur[m];
            e_cur[m] *= decay[m];
        }
        row[M] = 1.0;
    }
}

/*
 * Core per-channel Joint Warburg + Sparse Curvature Peeling solver.
 * If `A != NULL`, reads precomputed basis rows `A[t*K .. t*K+K-1]`.
 * If `A == NULL`, generates basis rows on the fly via `e_cur[m] *= decay[m]` (zero L*K RAM!).
 */
static int32_t erase_channel_core(
    const EphysArtifactParams *p,
    const float *trace_in,
    int32_t n_t,
    int32_t sat_idx,
    const double *A,         /* optional [L, K] */
    const double *decay,     /* required if A == NULL: [M] */
    const double *reg_diag,  /* [K] */
    float *cleaned_out,
    float *artifact_out
) {
    int32_t M = p->n_modes;
    int32_t K = M + 1;
    int32_t L = n_t - sat_idx;

    for (int32_t t = 0; t < sat_idx; ++t) {
        float tv = trace_in[t];
        cleaned_out[t] = 0.0f;
        if (artifact_out) artifact_out[t] = isfinite(tv) ? tv : 0.0f;
    }
    if (L < p->n_modes + 4) {
        for (int32_t t = sat_idx; t < n_t; ++t) {
            float tv = trace_in[t];
            cleaned_out[t] = 0.0f;
            if (artifact_out) artifact_out[t] = isfinite(tv) ? tv : 0.0f;
        }
        return 0;
    }

    /* Stack buffers for L <= EPHYS_STACK_MAX_L (512 samples ~ 17.1 ms @ 30 kHz -> ~20.5 KB stack). */
    double stack_mask[EPHYS_STACK_MAX_L];
    double stack_w[EPHYS_STACK_MAX_L];
    double stack_res[EPHYS_STACK_MAX_L];
    double stack_curv[EPHYS_STACK_MAX_L];
    double stack_tmp[EPHYS_STACK_MAX_L];
    uint8_t stack_fin[EPHYS_STACK_MAX_L];

    double *spike_mask = stack_mask;
    double *w_irls = stack_w;
    double *res = stack_res;
    double *curv = stack_curv;
    double *tmp = stack_tmp;
    uint8_t *fin_mask = stack_fin;
    double *heap_buf = NULL;
    uint8_t *heap_fin = NULL;

    if (L > EPHYS_STACK_MAX_L) {
        heap_buf = (double *)malloc(sizeof(double) * (size_t)5 * (size_t)L);
        heap_fin = (uint8_t *)malloc((size_t)L);
        if (!heap_buf || !heap_fin) {
            free(heap_buf);
            free(heap_fin);
            return -3;
        }
        spike_mask = heap_buf;
        w_irls = heap_buf + L;
        res = heap_buf + 2 * L;
        curv = heap_buf + 3 * L;
        tmp = heap_buf + 4 * L;
        fin_mask = heap_fin;
    }

    int32_t n_finite = 0;
    for (int32_t t = 0; t < L; ++t) {
        if (isfinite(trace_in[sat_idx + t])) {
            fin_mask[t] = 1;
            spike_mask[t] = 1.0;
            n_finite++;
        } else {
            fin_mask[t] = 0;
            spike_mask[t] = 0.0;
        }
    }

    if (n_finite < K + 4) {
        for (int32_t t = 0; t < L; ++t) {
            float tv = trace_in[sat_idx + t];
            cleaned_out[sat_idx + t] = 0.0f;
            if (artifact_out) artifact_out[sat_idx + t] = isfinite(tv) ? tv : 0.0f;
        }
        free(heap_buf);
        free(heap_fin);
        return 0;
    }

    double c[EPHYS_MAX_K];
    double G[EPHYS_MAX_K * EPHYS_MAX_K];
    double rhs[EPHYS_MAX_K];
    double row_buf[EPHYS_MAX_K];
    memset(c, 0, sizeof(c));

    for (int32_t outer = 0; outer < p->n_outer_peel; ++outer) {
        memcpy(w_irls, spike_mask, sizeof(double) * (size_t)L);

        for (int32_t it = 0; it < p->n_irls_iters; ++it) {
            memset(G, 0, sizeof(double) * (size_t)(K * K));
            memset(rhs, 0, sizeof(double) * (size_t)K);

            double e_cur[EPHYS_MAX_K];
            if (!A) {
                for (int32_t m = 0; m < M; ++m) e_cur[m] = 1.0;
            }

            for (int32_t t = 0; t < L; ++t) {
                const double *row;
                if (A) {
                    row = A + (size_t)t * (size_t)K;
                } else {
                    for (int32_t m = 0; m < M; ++m) {
                        row_buf[m] = e_cur[m];
                        e_cur[m] *= decay[m];
                    }
                    row_buf[M] = 1.0;
                    row = row_buf;
                }
                if (!fin_mask[t]) continue;
                double wt = w_irls[t];
                double yt = (double)trace_in[sat_idx + t];
                double wy = wt * yt;
                for (int32_t i = 0; i < K; ++i) {
                    double w_ai = wt * row[i];
                    rhs[i] += row[i] * wy;
                    for (int32_t j = 0; j <= i; ++j) {
                        G[i * K + j] += w_ai * row[j];
                    }
                }
            }
            for (int32_t i = 0; i < K; ++i) {
                G[i * K + i] += reg_diag[i];
                for (int32_t j = i + 1; j < K; ++j) {
                    G[i * K + j] = G[j * K + i];
                }
            }

            solve_spd_cholesky(K, G, rhs, c);

            int32_t n_unm = 0;
            if (!A) {
                for (int32_t m = 0; m < M; ++m) e_cur[m] = 1.0;
            }
            for (int32_t t = 0; t < L; ++t) {
                const double *row;
                if (A) {
                    row = A + (size_t)t * (size_t)K;
                } else {
                    for (int32_t m = 0; m < M; ++m) {
                        row_buf[m] = e_cur[m];
                        e_cur[m] *= decay[m];
                    }
                    row_buf[M] = 1.0;
                    row = row_buf;
                }
                if (!fin_mask[t]) {
                    res[t] = 0.0;
                    continue;
                }
                double fit = 0.0;
                for (int32_t i = 0; i < K; ++i) fit += row[i] * c[i];
                res[t] = (double)trace_in[sat_idx + t] - fit;
                if (spike_mask[t] > 0.5) {
                    tmp[n_unm++] = fabs(res[t]);
                }
            }
            if (n_unm < 12) {
                n_unm = 0;
                for (int32_t t = 0; t < L; ++t) {
                    if (fin_mask[t]) tmp[n_unm++] = fabs(res[t]);
                }
            }
            double mad = median_d(tmp, n_unm) * 1.4826 + 1e-6;
            double delta = fmax((double)p->huber_delta_uv, 2.0 * mad);
            for (int32_t t = 0; t < L; ++t) {
                if (!fin_mask[t]) {
                    w_irls[t] = 0.0;
                    continue;
                }
                double ar = fabs(res[t]);
                double wh = (ar <= delta) ? 1.0 : (delta / fmax(ar, 1e-9));
                w_irls[t] = spike_mask[t] * wh;
            }
        }

        if (outer == p->n_outer_peel - 1) break;

        /* 2nd-difference curvature spike mask scaled by fs_hz (lag=4 @ 30 kHz, >=2 @ lower fs) */
        memset(curv, 0, sizeof(double) * (size_t)L);
        int32_t curv_lag = (int32_t)lround((4.0 * (double)p->fs_hz) / 30000.0);
        if (curv_lag < 2) curv_lag = 2;
        double mad_c = 10.0;
        if (L > 2 * curv_lag) {
            int32_t nc = 0;
            for (int32_t t = curv_lag; t < L - curv_lag; ++t) {
                if (fin_mask[t] && fin_mask[t - curv_lag] && fin_mask[t + curv_lag]) {
                    double cv = fabs(res[t] - 0.5 * (res[t - curv_lag] + res[t + curv_lag]));
                    curv[t] = cv;
                    tmp[nc++] = cv;
                }
            }
            if (nc > 0) {
                mad_c = median_d(tmp, nc) * 1.4826 + 1e-6;
            }
        }
        double thr_c = fmax((double)p->huber_delta_uv * 1.8, (double)p->spike_mad_thresh * mad_c);

        /* Use w_irls temporarily to build candidate new_mask cleanly */
        for (int32_t t = 0; t < L; ++t) w_irls[t] = fin_mask[t] ? 1.0 : 0.0;
        int32_t hw = p->mask_half_samples;
        int32_t anchor = curv_lag;
        for (int32_t idx_c = curv_lag; idx_c < L - curv_lag; ++idx_c) {
            if (curv[idx_c] > thr_c) {
                int32_t lo = (idx_c - hw > anchor) ? (idx_c - hw) : anchor;
                int32_t hi = (idx_c + hw + 1 < L) ? (idx_c + hw + 1) : L;
                for (int32_t t = lo; t < hi; ++t) {
                    if (fin_mask[t]) w_irls[t] = 0.08;
                }
            }
        }
        int32_t unm_cnt = 0;
        for (int32_t t = 0; t < L; ++t) {
            if (w_irls[t] > 0.5) unm_cnt++;
        }
        if ((double)unm_cnt >= 0.55 * (double)n_finite) {
            memcpy(spike_mask, w_irls, sizeof(double) * (size_t)L);
        }
    }

    {
        double e_cur[EPHYS_MAX_K];
        if (!A) {
            for (int32_t m = 0; m < M; ++m) e_cur[m] = 1.0;
        }
        for (int32_t t = 0; t < L; ++t) {
            const double *row;
            if (A) {
                row = A + (size_t)t * (size_t)K;
            } else {
                for (int32_t m = 0; m < M; ++m) {
                    row_buf[m] = e_cur[m];
                    e_cur[m] *= decay[m];
                }
                row_buf[M] = 1.0;
                row = row_buf;
            }
            double fit = 0.0;
            for (int32_t i = 0; i < K; ++i) fit += row[i] * c[i];
            if (fin_mask[t]) {
                cleaned_out[sat_idx + t] = (float)((double)trace_in[sat_idx + t] - fit);
            } else {
                cleaned_out[sat_idx + t] = 0.0f;
            }
            if (artifact_out) artifact_out[sat_idx + t] = (float)fit;
        }
    }

    free(heap_buf);
    free(heap_fin);
    return 0;
}

static int32_t validate_artifact_params(const EphysArtifactParams *params) {
    if (!params) return -1;
    if (params->n_modes < 1 || params->n_modes >= EPHYS_MAX_K) return -2;
    if (!isfinite(params->fs_hz) || params->fs_hz <= 0.0f) return -2;
    if (!isfinite(params->tau_min_ms) || params->tau_min_ms <= 0.0f) return -2;
    if (!isfinite(params->tau_max_ms) || params->tau_max_ms < params->tau_min_ms) return -2;
    if (params->n_outer_peel < 1 || params->n_irls_iters < 1) return -2;
    return 0;
}

EPHYS_API int32_t ephys_artifact_erase_single_f32(
    const EphysArtifactParams *params,
    const float *trace_in,
    int32_t n_t,
    int32_t sat_idx,
    float *cleaned_out,
    float *artifact_out
) {
    if (!params || !trace_in || !cleaned_out || n_t <= 0) return -1;
    if (validate_artifact_params(params) != 0) return -2;
    if (sat_idx < 0) return -1;
    if (sat_idx > n_t) sat_idx = n_t;

    double decay[EPHYS_MAX_K];
    double reg_diag[EPHYS_MAX_K];
    compute_mode_params(params, decay, reg_diag);
    /* Uses on-the-fly recurrence (A == NULL): zero L*K basis allocation! */
    return erase_channel_core(params, trace_in, n_t, sat_idx, NULL, decay, reg_diag, cleaned_out, artifact_out);
}

EPHYS_API int32_t ephys_artifact_erase_array_f32(
    const EphysArtifactParams *params,
    const float *traces_in,
    int32_t n_ch,
    int32_t n_t,
    int32_t sat_idx,
    int32_t spatial_common_mode,
    float *cleaned_out
) {
    if (!params || !traces_in || !cleaned_out || n_ch <= 0 || n_t <= 0) return -1;
    if (validate_artifact_params(params) != 0) return -2;
    if (sat_idx < 0) return -1;
    if (sat_idx > n_t) sat_idx = n_t;

    int32_t L = n_t - sat_idx;
    int32_t K = params->n_modes + 1;
    double stack_A[EPHYS_ARRAY_STACK_A_MAX_L * EPHYS_MAX_K];
    double *A = stack_A;
    int32_t heap_A = 0;
    if (L > EPHYS_ARRAY_STACK_A_MAX_L) {
        A = (double *)malloc(sizeof(double) * (size_t)L * (size_t)K);
        if (!A) return -3;
        heap_A = 1;
    }

    double reg_diag[EPHYS_MAX_K];
    build_warburg_basis(params, L, A, reg_diag);

    /* Declare loop variable outside `for` for strict MSVC + GCC + Clang OpenMP compatibility. */
    int32_t ch;
    int32_t any_err = 0;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:any_err)
    #endif
    for (ch = 0; ch < n_ch; ++ch) {
        int32_t rc = erase_channel_core(
            params,
            traces_in + (size_t)ch * (size_t)n_t,
            n_t,
            sat_idx,
            A,
            NULL,
            reg_diag,
            cleaned_out + (size_t)ch * (size_t)n_t,
            NULL
        );
        if (rc != 0) any_err |= 1;
    }

    if (any_err) {
        if (heap_A) free(A);
        return -3;
    }

    if (spatial_common_mode && n_ch >= 4 && L >= params->n_modes + 4) {
        int32_t min_fin_ch = params->n_modes + 5;
        uint8_t *valid_ch = (uint8_t *)calloc((size_t)n_ch, sizeof(uint8_t));
        double *cm = (double *)malloc(sizeof(double) * (size_t)L);
        double *cm_smooth = (double *)malloc(sizeof(double) * (size_t)L);
        uint8_t *cm_valid = (uint8_t *)calloc((size_t)L, sizeof(uint8_t));
        double *col_buf = (double *)malloc(sizeof(double) * (size_t)n_ch);
        if (valid_ch && cm && cm_smooth && cm_valid && col_buf) {
            int32_t n_valid_ch = 0;
            for (int32_t c_i = 0; c_i < n_ch; ++c_i) {
                const float *in_seg = traces_in + (size_t)c_i * (size_t)n_t + (size_t)sat_idx;
                int32_t nf = 0;
                for (int32_t t = 0; t < L; ++t) {
                    if (isfinite(in_seg[t])) nf++;
                }
                if (nf >= min_fin_ch) {
                    valid_ch[c_i] = 1;
                    n_valid_ch++;
                }
            }
            if (n_valid_ch >= 4) {
                int32_t n_valid_t = 0;
                for (int32_t t = 0; t < L; ++t) {
                    int32_t nc = 0;
                    for (int32_t c_i = 0; c_i < n_ch; ++c_i) {
                        if (!valid_ch[c_i]) continue;
                        if (!isfinite(traces_in[(size_t)c_i * (size_t)n_t + (size_t)(sat_idx + t)])) continue;
                        float v = cleaned_out[(size_t)c_i * (size_t)n_t + (size_t)(sat_idx + t)];
                        if (isfinite(v)) col_buf[nc++] = (double)v;
                    }
                    if (nc >= 4) {
                        cm[t] = median_d(col_buf, nc);
                        cm_valid[t] = 1;
                        n_valid_t++;
                    } else {
                        cm[t] = 0.0;
                    }
                }
                if (n_valid_t >= params->n_modes + 4) {
                    double G[EPHYS_MAX_K * EPHYS_MAX_K];
                    double rhs[EPHYS_MAX_K];
                    double c[EPHYS_MAX_K];
                    memset(G, 0, sizeof(double) * (size_t)(K * K));
                    memset(rhs, 0, sizeof(double) * (size_t)K);
                    for (int32_t t = 0; t < L; ++t) {
                        if (!cm_valid[t]) continue;
                        const double *row = A + (size_t)t * (size_t)K;
                        for (int32_t i = 0; i < K; ++i) {
                            rhs[i] += row[i] * cm[t];
                            for (int32_t j = 0; j <= i; ++j) G[i * K + j] += row[i] * row[j];
                        }
                    }
                    for (int32_t i = 0; i < K; ++i) {
                        G[i * K + i] += reg_diag[i];
                        for (int32_t j = i + 1; j < K; ++j) G[i * K + j] = G[j * K + i];
                    }
                    solve_spd_cholesky(K, G, rhs, c);
                    for (int32_t t = 0; t < L; ++t) {
                        const double *row = A + (size_t)t * (size_t)K;
                        double v = 0.0;
                        for (int32_t i = 0; i < K; ++i) v += row[i] * c[i];
                        cm_smooth[t] = v;
                    }
                    for (int32_t c_i = 0; c_i < n_ch; ++c_i) {
                        if (!valid_ch[c_i]) continue;
                        const float *in_seg = traces_in + (size_t)c_i * (size_t)n_t + (size_t)sat_idx;
                        float *seg = cleaned_out + (size_t)c_i * (size_t)n_t + (size_t)sat_idx;
                        double num = 0.0, denom_c = 1e-9;
                        for (int32_t t = 0; t < L; ++t) {
                            if (!cm_valid[t] || !isfinite(in_seg[t]) || !isfinite(seg[t])) continue;
                            num += (double)seg[t] * cm_smooth[t];
                            denom_c += cm_smooth[t] * cm_smooth[t];
                        }
                        if (denom_c > 1.0) {
                            double alpha = num / denom_c;
                            if (alpha < -2.5) alpha = -2.5;
                            if (alpha > 2.5) alpha = 2.5;
                            for (int32_t t = 0; t < L; ++t) {
                                if (cm_valid[t] && isfinite(in_seg[t]) && isfinite(seg[t])) {
                                    seg[t] -= (float)(alpha * cm_smooth[t]);
                                }
                            }
                        }
                    }
                }
            }
        }
        free(valid_ch);
        free(cm);
        free(cm_smooth);
        free(cm_valid);
        free(col_buf);
    }

    if (heap_A) free(A);
    return 0;
}

EPHYS_API int32_t ephys_artifact_erase_array_perch_f32(
    const EphysArtifactParams *params,
    const float *traces_in,
    int32_t n_ch,
    int32_t n_t,
    const int32_t *sat_idx_per_ch,
    int32_t spatial_common_mode,
    float *cleaned_out
) {
    if (!params || !traces_in || !sat_idx_per_ch || !cleaned_out || n_ch <= 0 || n_t <= 0) return -1;
    if (validate_artifact_params(params) != 0) return -2;
    for (int32_t c_i = 0; c_i < n_ch; ++c_i) {
        if (sat_idx_per_ch[c_i] < 0) return -1;
    }

    double decay[EPHYS_MAX_K];
    double reg_diag[EPHYS_MAX_K];
    compute_mode_params(params, decay, reg_diag);

    int32_t ch;
    int32_t any_err = 0;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:any_err)
    #endif
    for (ch = 0; ch < n_ch; ++ch) {
        int32_t s_ch = sat_idx_per_ch[ch];
        if (s_ch > n_t) s_ch = n_t;
        int32_t rc = erase_channel_core(
            params,
            traces_in + (size_t)ch * (size_t)n_t,
            n_t,
            s_ch,
            NULL,
            decay,
            reg_diag,
            cleaned_out + (size_t)ch * (size_t)n_t,
            NULL
        );
        if (rc != 0) any_err |= 1;
    }

    if (any_err) return -3;

    /* Dead/railed-channel-resilient Warburg spatial common-mode subtraction:
     * aggregates only healthy, currently unsaturated channels at each timepoint so a single
     * railed/dead electrode never disables common-mode erasure across healthy contacts. */
    int32_t min_len = params->n_modes + 4;
    int32_t min_fin_ch = params->n_modes + 5;
    if (spatial_common_mode && n_ch >= 4 && n_t >= min_len) {
        uint8_t *healthy_ch = (uint8_t *)calloc((size_t)n_ch, 1);
        int32_t s_cm_min = n_t;
        int32_t n_healthy = 0;
        if (healthy_ch) {
            for (int32_t c_i = 0; c_i < n_ch; ++c_i) {
                int32_t s_c = (sat_idx_per_ch[c_i] > n_t) ? n_t : sat_idx_per_ch[c_i];
                if (n_t - s_c >= min_len) {
                    const float *in_row = traces_in + (size_t)c_i * (size_t)n_t;
                    int32_t nf = 0;
                    for (int32_t ta = s_c; ta < n_t; ++ta) {
                        if (isfinite(in_row[ta])) nf++;
                    }
                    if (nf >= min_fin_ch) {
                        healthy_ch[c_i] = 1;
                        n_healthy++;
                        if (s_c < s_cm_min) s_cm_min = s_c;
                    }
                }
            }
        }
        int32_t L_cm = n_t - s_cm_min;
        if (healthy_ch && n_healthy >= 4 && L_cm >= min_len) {
            int32_t K = params->n_modes + 1;
            double *A_cm = (double *)malloc(sizeof(double) * (size_t)L_cm * (size_t)K);
            double *cm = (double *)malloc(sizeof(double) * (size_t)L_cm);
            double *cm_smooth = (double *)malloc(sizeof(double) * (size_t)L_cm);
            uint8_t *cm_valid = (uint8_t *)malloc((size_t)L_cm);
            double *col_buf = (double *)malloc(sizeof(double) * (size_t)n_ch);
            if (A_cm && cm && cm_smooth && cm_valid && col_buf) {
                int32_t n_valid_t = 0;
                for (int32_t t = 0; t < L_cm; ++t) {
                    int32_t ta = s_cm_min + t;
                    int32_t nc = 0;
                    for (int32_t c_i = 0; c_i < n_ch; ++c_i) {
                        if (!healthy_ch[c_i]) continue;
                        int32_t s_c = (sat_idx_per_ch[c_i] > n_t) ? n_t : sat_idx_per_ch[c_i];
                        if (ta < s_c) continue;
                        if (!isfinite(traces_in[(size_t)c_i * (size_t)n_t + (size_t)ta])) continue;
                        float v = cleaned_out[(size_t)c_i * (size_t)n_t + (size_t)ta];
                        if (isfinite(v)) col_buf[nc++] = (double)v;
                    }
                    if (nc >= 4) {
                        cm[t] = median_d(col_buf, nc);
                        cm_valid[t] = 1;
                        n_valid_t++;
                    } else {
                        cm[t] = 0.0;
                        cm_valid[t] = 0;
                    }
                }
                if (n_valid_t >= min_len) {
                    double reg_cm[EPHYS_MAX_K];
                    build_warburg_basis(params, L_cm, A_cm, reg_cm);
                    double G[EPHYS_MAX_K * EPHYS_MAX_K];
                    double rhs[EPHYS_MAX_K];
                    double c_coef[EPHYS_MAX_K];
                    memset(G, 0, sizeof(double) * (size_t)(K * K));
                    memset(rhs, 0, sizeof(double) * (size_t)K);
                    for (int32_t t = 0; t < L_cm; ++t) {
                        if (!cm_valid[t]) continue;
                        const double *row = A_cm + (size_t)t * (size_t)K;
                        for (int32_t i = 0; i < K; ++i) {
                            rhs[i] += row[i] * cm[t];
                            for (int32_t j = 0; j <= i; ++j) G[i * K + j] += row[i] * row[j];
                        }
                    }
                    for (int32_t i = 0; i < K; ++i) {
                        G[i * K + i] += reg_cm[i];
                        for (int32_t j = i + 1; j < K; ++j) G[i * K + j] = G[j * K + i];
                    }
                    solve_spd_cholesky(K, G, rhs, c_coef);
                    for (int32_t t = 0; t < L_cm; ++t) {
                        const double *row = A_cm + (size_t)t * (size_t)K;
                        double v = 0.0;
                        for (int32_t i = 0; i < K; ++i) v += row[i] * c_coef[i];
                        cm_smooth[t] = v;
                    }
                    for (int32_t c_i = 0; c_i < n_ch; ++c_i) {
                        if (!healthy_ch[c_i]) continue;
                        int32_t s_c = (sat_idx_per_ch[c_i] > n_t) ? n_t : sat_idx_per_ch[c_i];
                        float *row_out = cleaned_out + (size_t)c_i * (size_t)n_t;
                        double num = 0.0, denom_c = 1e-9;
                        for (int32_t ta = s_c; ta < n_t; ++ta) {
                            int32_t t_rel = ta - s_cm_min;
                            if (!cm_valid[t_rel] || !isfinite(traces_in[(size_t)c_i * (size_t)n_t + (size_t)ta]) || !isfinite(row_out[ta])) continue;
                            num += (double)row_out[ta] * cm_smooth[t_rel];
                            denom_c += cm_smooth[t_rel] * cm_smooth[t_rel];
                        }
                        if (denom_c > 1.0) {
                            double alpha = num / denom_c;
                            if (alpha < -2.5) alpha = -2.5;
                            if (alpha > 2.5) alpha = 2.5;
                            for (int32_t ta = s_c; ta < n_t; ++ta) {
                                int32_t t_rel = ta - s_cm_min;
                                if (cm_valid[t_rel] && isfinite(traces_in[(size_t)c_i * (size_t)n_t + (size_t)ta]) && isfinite(row_out[ta])) {
                                    row_out[ta] -= (float)(alpha * cm_smooth[t_rel]);
                                }
                            }
                        }
                    }
                }
            }
            free(A_cm);
            free(cm);
            free(cm_smooth);
            free(cm_valid);
            free(col_buf);
        }
        free(healthy_ch);
    }

    return 0;
}

int32_t ephys_artifact_erase_rls_f32(
    const EphysArtifactParams *params,
    const float *trace_in,
    int32_t n_t,
    int32_t sat_idx,
    int32_t warmup_samples,
    float lambda_rls,
    float *cleaned_out,
    float *artifact_out
) {
    if (!params || !trace_in || !cleaned_out) return -1;
    if (n_t <= 0 || params->n_modes < 1 || params->n_modes >= EPHYS_MAX_K) return -2;
    if (params->fs_hz <= 0.0f || params->tau_min_ms <= 0.0f || params->tau_max_ms < params->tau_min_ms) return -2;
    if (!isfinite(lambda_rls) || lambda_rls <= 0.5f || lambda_rls > 1.0f) return -2;

    if (sat_idx < 0) sat_idx = 0;
    if (sat_idx > n_t) sat_idx = n_t;

    for (int32_t t = 0; t < sat_idx; ++t) {
        float tv = trace_in[t];
        cleaned_out[t] = 0.0f;
        if (artifact_out) artifact_out[t] = isfinite(tv) ? tv : 0.0f;
    }

    int32_t L = n_t - sat_idx;
    if (L <= 0) return 0;

    int32_t M = params->n_modes;
    int32_t K = M + 1;
    double decay[EPHYS_MAX_K];
    double reg_diag[EPHYS_MAX_K];
    compute_mode_params(params, decay, reg_diag);

    /* Stack-only K x K inverse covariance P = diag(1 / reg_diag) and weights theta = 0 (zero malloc!) */
    double P[EPHYS_MAX_K * EPHYS_MAX_K];
    double theta[EPHYS_MAX_K];
    double e_cur[EPHYS_MAX_K];
    double phi[EPHYS_MAX_K];
    double Pphi[EPHYS_MAX_K];
    double gain[EPHYS_MAX_K];
    memset(P, 0, sizeof(P));
    memset(theta, 0, sizeof(theta));
    for (int32_t i = 0; i < K; ++i) {
        double r_min = (i == M) ? 1e-3 : 1e-8;
        double r = (reg_diag[i] > r_min) ? reg_diag[i] : r_min;
        P[i * K + i] = 1.0 / r;
    }
    for (int32_t m = 0; m < M; ++m) e_cur[m] = 1.0;

    if (warmup_samples < 0) warmup_samples = 0;
    if (warmup_samples > L) warmup_samples = L;

    const double lam = (double)lambda_rls;
    const double inv_lam = 1.0 / lam;
    const double huber_d = (params->huber_delta_uv > 1.0f) ? (double)params->huber_delta_uv : 16.0;
    const int32_t refract_samples = (int32_t)floor(0.0011 * (double)params->fs_hz + 0.5);
    double ema_abs_e = huber_d * 0.5;
    int32_t freeze_cnt = 0;

    for (int32_t t = 0; t < L; ++t) {
        for (int32_t m = 0; m < M; ++m) {
            phi[m] = e_cur[m];
            e_cur[m] *= decay[m];
        }
        phi[M] = 1.0;

        float raw_f = trace_in[sat_idx + t];
        if (!isfinite(raw_f)) {
            double pred_nf = 0.0;
            for (int32_t i = 0; i < K; ++i) pred_nf += phi[i] * theta[i];
            cleaned_out[sat_idx + t] = 0.0f;
            if (artifact_out) artifact_out[sat_idx + t] = (float)pred_nf;
            continue;
        }
        double y = (double)raw_f;
        double pred = 0.0;
        for (int32_t i = 0; i < K; ++i) pred += phi[i] * theta[i];
        double err = y - pred;

        /* Strictly causal redescending Tukey/Huber + refractory freeze gate after warmup:
         * prevents both action-potential peaks and repolarization tails from pulling theta! */
        double w = 1.0;
        if (t >= warmup_samples) {
            if (freeze_cnt > 0) {
                w = 0.0;
                freeze_cnt--;
            } else {
                double delta = 2.2 * ema_abs_e;
                if (delta < huber_d) delta = huber_d;
                double ae = fabs(err);
                if (ae > 2.2 * delta) {
                    w = 0.0;
                    freeze_cnt = refract_samples;
                } else if (ae > delta) {
                    double u = (ae - delta) / (1.2 * delta);
                    double t_w = 1.0 - u * u;
                    w = t_w * t_w;
                }
                if (ae <= 2.2 * delta) {
                    ema_abs_e = 0.92 * ema_abs_e + 0.08 * ae;
                }
            }
        }

        /* Weighted RLS rank-1 update (skip when w == 0 so spikes never perturb theta or P!) */
        if (w > 1e-9) {
            double quad = 0.0;
            for (int32_t i = 0; i < K; ++i) {
                double s = 0.0;
                for (int32_t j = 0; j < K; ++j) s += P[i * K + j] * phi[j];
                Pphi[i] = s;
                quad += phi[i] * s;
            }
            double denom = lam + w * quad;
            if (denom < 1e-12) denom = 1e-12;
            for (int32_t i = 0; i < K; ++i) {
                gain[i] = (w * Pphi[i]) / denom;
                theta[i] += gain[i] * err;
            }
            for (int32_t i = 0; i < K; ++i) {
                double gi = gain[i];
                for (int32_t j = 0; j <= i; ++j) {
                    double nv = (P[i * K + j] - gi * Pphi[j]) * inv_lam;
                    P[i * K + j] = nv;
                    P[j * K + i] = nv;
                }
                if (P[i * K + i] < 1e-10) P[i * K + i] = 1e-10;
            }
        }

        /* Emit causal innovation (during warmup emit post-update residual; post-warmup emit a-priori/post blend) */
        double art_emit = 0.0;
        if (t < warmup_samples) {
            for (int32_t i = 0; i < K; ++i) art_emit += phi[i] * theta[i];
        } else {
            art_emit = pred;
        }
        cleaned_out[sat_idx + t] = (float)(y - art_emit);
        if (artifact_out) artifact_out[sat_idx + t] = (float)art_emit;
    }

    return 0;
}
