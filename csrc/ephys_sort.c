/*
 * Stage 2 Native C11 Core: Finny-LUT Sparse Event-Driven Drift-Proof Spike Sorter
 * (csrc/ephys_sort.c) — Apache-2.0 License
 *
 * Key correctness & parity invariants:
 *   - Unified `score_local_patch_c` helper (with 2-pass local->global fallback) used in
 *     both primary matching and post-vernier re-scoring.
 *   - Exact peel-before-drift-refresh ordering: optical-flow Lie derivative is computed on
 *     the pre-peel residual, the matched `cur_gi` template is peeled from `resid`, and ONLY
 *     THEN is `W_cur` switched to `next_gi` (zero dipolar template-mismatch ghosts!).
 *   - Exact 1-to-1 MAC accounting matching Python `ZeroBulkFinnySorter`.
 *   - Reusable vernier ring buffers (no per-burst malloc/free churn in the hot loop).
 *   - Non-finite (NaN / Inf) input samples sanitized to 0.0f before noise estimation & sorting.
 *   - Overflow-safe spike counting: returns total detected spikes (>= 0); if return > max_spikes,
 *     caller can allocate the exact returned size and re-run with zero silent drops.
 */

#include "ephys_ops.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define EPHYS_VERNIER_CAP 8
#define EPHYS_MAD_RING_CAP 128

typedef struct VernierEvent {
    float  *resid;
    int32_t cap;
    int32_t win_len;
    int32_t t_rel;
    int32_t ch_pk;
} VernierEvent;

static float quickselect_f(float *arr, int32_t n, int32_t k) {
    if (n <= 0) return 0.0f;
    if (k < 0) k = 0;
    if (k >= n) k = n - 1;
    int32_t lo = 0, hi = n - 1;
    while (lo < hi) {
        float pivot = arr[(lo + hi) >> 1];
        int32_t i = lo, j = hi;
        while (i <= j) {
            while (arr[i] < pivot) i++;
            while (arr[j] > pivot) j--;
            if (i <= j) {
                float tmp = arr[i];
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

static float median_f(float *arr, int32_t n) {
    if (n <= 0) return 0.0f;
    if (n & 1) return quickselect_f(arr, n, n >> 1);
    float a = quickselect_f(arr, n, (n >> 1) - 1);
    float b = quickselect_f(arr, n, n >> 1);
    return 0.5f * (a + b);
}

static int32_t compute_channel_thresholds_c(
    const float *recording,
    int32_t      C,
    int32_t      n_samples,
    float        detect_thresh_uv,
    float       *ch_thr
) {
    int32_t n_sub_t = (n_samples + 9) / 10;
    float *buf = (float *)malloc(sizeof(float) * (size_t)(n_sub_t > 0 ? n_sub_t : 1));
    if (!buf) return -3;
    for (int32_t c = 0; c < C; ++c) {
        const float *rec_c = recording + (size_t)c * (size_t)n_samples;
        int32_t ni = 0;
        for (int32_t t = 0; t < n_samples; t += 10) {
            float v = rec_c[t];
            buf[ni++] = isfinite(v) ? fabsf(v) : 0.0f;
        }
        float med = (ni > 0) ? median_f(buf, ni) : 0.0f;
        ch_thr[c] = fmaxf(detect_thresh_uv, 4.3f * med * 1.4826f);
    }
    free(buf);
    return 0;
}

static inline double compute_en_floor_c(float detect_thresh_uv) {
    double v = 0.25 * (double)detect_thresh_uv * (double)detect_thresh_uv;
    if (v < 10.0) v = 10.0;
    if (v > 1000.0) v = 1000.0;
    return v;
}

static inline int32_t dz_to_grid_idx(const EphysSortParams *p, float dz_um) {
    int32_t gi = (int32_t)lroundf((dz_um - p->dz_min_um) / p->dz_step_um);
    if (gi < 0) gi = 0;
    if (gi >= p->n_grid) gi = p->n_grid - 1;
    return gi;
}

static inline int32_t compute_max_burst_span(float fs_hz, int32_t tw) {
    int32_t span = (int32_t)lroundf(0.0060f * fs_hz);
    int32_t min_span = 4 * tw;
    return (span > min_span) ? span : min_span;
}

static inline int32_t compute_burst_idle_gap(float fs_hz) {
    int32_t gap = (int32_t)lroundf(0.0006f * fs_hz);
    return (gap >= 6) ? gap : 6;
}

static inline int32_t compute_eff_max_peels(const EphysSortParams *p, int32_t win_len) {
    if (!p->enable_peeling) return 1;
    int32_t tw = (p->tw > 0) ? p->tw : 1;
    int32_t t_mul = (win_len + tw - 1) / tw;
    if (t_mul < 1) t_mul = 1;
    int32_t c_mul = (p->n_channels + 31) / 32;
    if (c_mul < 1) c_mul = 1;
    int64_t scaled = (int64_t)p->max_peels * (int64_t)t_mul * (int64_t)c_mul;
    if (scaled < (int64_t)p->max_peels) scaled = (int64_t)p->max_peels;
    if (scaled > 128) scaled = 128;
    return (int32_t)scaled;
}

/* Opposite-polarity primary-lobe fallback for causal Butterworth overshoot & biphasic spikes. */
static inline int32_t find_opp_sign_peak_c(
    const float *r_row,
    int32_t      win_len,
    int32_t      hw,
    int32_t      t_rel,
    float        thr
) {
    float opp_sign = (r_row[t_rel] >= 0.0f) ? -1.0f : 1.0f;
    float best_v = 0.0f;
    int32_t best_t = -1;
    for (int32_t t = hw; t < win_len - hw; ++t) {
        float v = opp_sign * r_row[t];
        if (v > best_v) {
            best_v = v;
            best_t = t;
        }
    }
    if (best_t >= 0 && best_v >= 0.85f * thr && abs(best_t - t_rel) > 3) {
        return best_t;
    }
    return -1;
}

/* Returns 1 if (ch_peak, t_rel) is merely the spatial tail of a stronger spike on an adjacent unowned pad channel. */
static inline int32_t is_1d_pad_tail_c(
    const EphysSortParams *p,
    const float           *resid,
    int32_t                win_len,
    int32_t                ch_peak,
    int32_t                t_rel,
    float                  peak_val
) {
    if (p->owned_ch_lo < 0) return 0;
    int32_t lo = (ch_peak - 2 > 0) ? (ch_peak - 2) : 0;
    int32_t hi = (ch_peak + 3 < p->n_channels) ? (ch_peak + 3) : p->n_channels;
    for (int32_t c = lo; c < hi; ++c) {
        if (c >= p->owned_ch_lo && c < p->owned_ch_hi) continue;
        float av = fabsf(resid[(size_t)c * (size_t)win_len + (size_t)t_rel]);
        if (av > peak_val) return 1;
    }
    return 0;
}

/* Active-support patch energy (only channels carrying >= 2% of unit peak channel energy)
 * so dense probes (e.g. 11 um Boyden32c, 6 um Neuropixels Ultra) do not dilute template
 * correlation with pure-noise off-support channels. */
static inline double active_support_patch_energy_1d(
    const float *wu,
    const float *resid,
    int32_t      win_len,
    int32_t      tw,
    int32_t      tau_lo,
    int32_t      c_lo,
    int32_t      c_hi,
    int32_t      wu_offset_base
) {
    int32_t n_c = c_hi - c_lo;
    double ce_stack[64];
    double *ce_arr = (n_c <= 64) ? ce_stack : (double *)malloc(sizeof(double) * (size_t)n_c);
    double max_ce = 0.0;
    for (int32_t k = 0; k < n_c; ++k) {
        int32_t c = c_lo + k;
        const float *w_row = wu + (size_t)(c - wu_offset_base) * (size_t)tw;
        double ce = 0.0;
        for (int32_t t = 0; t < tw; ++t) ce += (double)w_row[t] * (double)w_row[t];
        if (ce_arr) ce_arr[k] = ce;
        if (ce > max_ce) max_ce = ce;
    }
    double thr_ce = 0.02 * max_ce;
    double p_en = 0.0;
    for (int32_t k = 0; k < n_c; ++k) {
        int32_t c = c_lo + k;
        double ce;
        if (ce_arr) {
            ce = ce_arr[k];
        } else {
            const float *w_row = wu + (size_t)(c - wu_offset_base) * (size_t)tw;
            ce = 0.0;
            for (int32_t t = 0; t < tw; ++t) ce += (double)w_row[t] * (double)w_row[t];
        }
        if (ce >= thr_ce) {
            const float *r_row = resid + (size_t)c * (size_t)win_len + (size_t)tau_lo;
            for (int32_t t = 0; t < tw; ++t) p_en += (double)r_row[t] * (double)r_row[t];
        }
    }
    if (ce_arr && ce_arr != ce_stack) free(ce_arr);
    return fmax(1e-6, p_en);
}

static inline double active_support_patch_energy_2d(
    const float   *wu,
    int32_t        wu_is_packed,
    const float   *resid,
    int32_t        win_len,
    int32_t        tw,
    int32_t        tau_lo,
    const int32_t *patch_chs,
    int32_t        n_loc
) {
    double ce_stack[64];
    double *ce_arr = (n_loc <= 64) ? ce_stack : (double *)malloc(sizeof(double) * (size_t)n_loc);
    double max_ce = 0.0;
    for (int32_t kl = 0; kl < n_loc; ++kl) {
        int32_t w_idx = wu_is_packed ? kl : patch_chs[kl];
        const float *w_row = wu + (size_t)w_idx * (size_t)tw;
        double ce = 0.0;
        for (int32_t t = 0; t < tw; ++t) ce += (double)w_row[t] * (double)w_row[t];
        if (ce_arr) ce_arr[kl] = ce;
        if (ce > max_ce) max_ce = ce;
    }
    double thr_ce = 0.02 * max_ce;
    double p_en = 0.0;
    for (int32_t kl = 0; kl < n_loc; ++kl) {
        double ce;
        if (ce_arr) {
            ce = ce_arr[kl];
        } else {
            int32_t w_idx = wu_is_packed ? kl : patch_chs[kl];
            const float *w_row = wu + (size_t)w_idx * (size_t)tw;
            ce = 0.0;
            for (int32_t t = 0; t < tw; ++t) ce += (double)w_row[t] * (double)w_row[t];
        }
        if (ce >= thr_ce) {
            int32_t c = patch_chs[kl];
            const float *r_row = resid + (size_t)c * (size_t)win_len + (size_t)tau_lo;
            for (int32_t t = 0; t < tw; ++t) p_en += (double)r_row[t] * (double)r_row[t];
        }
    }
    if (ce_arr && ce_arr != ce_stack) free(ce_arr);
    return fmax(1e-6, p_en);
}

static float score_vernier_grid_idx(
    const EphysSortParams *p,
    const float   *lut_W,
    const int32_t *lut_peak_ch,
    const int32_t *unit_peak_t,
    const VernierEvent *events,
    int32_t ev_start,
    int32_t ev_count,
    int32_t gi,
    float *out_mean_corr,
    int64_t *macs_acc
) {
    int32_t U = p->n_units;
    int32_t C = p->n_channels;
    int32_t tw = p->tw;
    int32_t hw = tw >> 1;
    size_t u_stride = (size_t)C * (size_t)tw;
    size_t g_stride = (size_t)U * u_stride;
    const float *W_g = lut_W + (size_t)gi * g_stride;
    const int32_t *pk_g = lut_peak_ch + (size_t)gi * (size_t)U;

    double tot_obj = 0.0;
    double corr_sum = 0.0;

    for (int32_t e = 0; e < ev_count; ++e) {
        const VernierEvent *ev = &events[ev_start + e];
        int32_t ch_pk = ev->ch_pk;
        int32_t c_lo = (ch_pk - p->patch_half_ch > 0) ? (ch_pk - p->patch_half_ch) : 0;
        int32_t c_hi = (ch_pk + p->patch_half_ch + 1 < C) ? (ch_pk + p->patch_half_ch + 1) : C;
        double ev_best_obj = 0.0;
        double ev_best_corr = 0.0;

        double en_floor = compute_en_floor_c(p->detect_thresh_uv);
        for (int32_t u = 0; u < U; ++u) {
            if (abs(pk_g[u] - ch_pk) > p->patch_half_ch) continue;
            const float *wu = W_g + (size_t)u * u_stride;
            double en = 0.0;
            for (int32_t c = c_lo; c < c_hi; ++c) {
                const float *w_row = wu + (size_t)c * (size_t)tw;
                for (int32_t t = 0; t < tw; ++t) en += (double)w_row[t] * (double)w_row[t];
            }
            if (en < en_floor) continue;

            int32_t tau_c = ev->t_rel + (hw - unit_peak_t[u]);
            for (int32_t dt_j = -1; dt_j <= 1; ++dt_j) {
                int32_t tau = tau_c + dt_j;
                if (tau - hw < 0 || tau + hw + 1 > ev->win_len) continue;
                double dot = 0.0;
                for (int32_t c = c_lo; c < c_hi; ++c) {
                    const float *r_row = ev->resid + (size_t)c * (size_t)ev->win_len + (size_t)(tau - hw);
                    const float *w_row = wu + (size_t)c * (size_t)tw;
                    for (int32_t t = 0; t < tw; ++t) {
                        dot += (double)r_row[t] * (double)w_row[t];
                    }
                }
                *macs_acc += (int64_t)(c_hi - c_lo) * (int64_t)tw;
                double amp = dot / en;
                if (amp >= 0.62 && amp <= 1.42) {
                    double obj = 2.0 * dot - en;
                    if (obj > ev_best_obj) {
                        double p_en = active_support_patch_energy_1d(
                            wu, ev->resid, ev->win_len, tw, tau - hw, c_lo, c_hi, 0
                        );
                        ev_best_obj = obj;
                        ev_best_corr = fmin(1.0, dot / sqrt(p_en * en));
                    }
                }
            }
        }
        tot_obj += ev_best_obj;
        corr_sum += ev_best_corr;
    }
    *out_mean_corr = (ev_count > 0) ? (float)(corr_sum / (double)ev_count) : 0.0f;
    return (float)tot_obj;
}

EPHYS_API int32_t ephys_sort_band_f32(
    const EphysSortParams *params,
    const float   *lut_W,
    const float   *lut_dW,
    const int32_t *lut_peak_ch,
    const int32_t *unit_peak_t,
    const float   *recording,
    int32_t        n_samples,
    int32_t       *out_times,
    int32_t       *out_units,
    int32_t        max_spikes,
    float         *out_drift,
    int32_t       *out_refreshes,
    int64_t       *out_macs
) {
    return ephys_sort_band_ex_f32(
        params, NULL, 0, 0.58f, 1.55f,
        lut_W, lut_dW, lut_peak_ch, NULL, NULL, unit_peak_t,
        recording, n_samples, out_times, out_units, max_spikes,
        out_drift, out_refreshes, out_macs
    );
}
/* ============================================================================
 * Stage 2 ASIC On-The-Fly Mode: Zero-LUT 4-Tap Catmull-Rom Spatial Shift
 * ============================================================================ */

static void compute_unit_support_bounds(
    const float *templates_0,
    int32_t U,
    int32_t C,
    int32_t tw,
    int32_t *u_lo,
    int32_t *u_hi
) {
    size_t u_str = (size_t)C * (size_t)tw;
    for (int32_t u = 0; u < U; ++u) {
        int32_t lo = C, hi = -1;
        const float *wu = templates_0 + (size_t)u * u_str;
        for (int32_t c = 0; c < C; ++c) {
            const float *row = wu + (size_t)c * (size_t)tw;
            float mx = 0.0f;
            for (int32_t t = 0; t < tw; ++t) {
                float av = fabsf(row[t]);
                if (av > mx) mx = av;
            }
            if (mx > 1e-6f) {
                if (c < lo) lo = c;
                if (c > hi) hi = c;
            }
        }
        u_lo[u] = lo;
        u_hi[u] = hi;
    }
}

/* Evaluate 4-tap Catmull-Rom shifted W(dz) and exact analytical dW/d(dz) on active support. */
static void eval_catmull_rom_shift_all(
    const float   *templates_0,
    const int32_t *u_lo,
    const int32_t *u_hi,
    int32_t        U,
    int32_t        C,
    int32_t        tw,
    float          pitch_um,
    float          dz_um,
    float         *W_out,
    float         *dW_out,
    int32_t       *pk_out,
    uint8_t       *cur_u_nz_out,
    int64_t       *macs_acc
) {
    size_t u_str = (size_t)C * (size_t)tw;
    memset(W_out, 0, sizeof(float) * (size_t)U * u_str);
    if (dW_out) memset(dW_out, 0, sizeof(float) * (size_t)U * u_str);
    if (cur_u_nz_out) memset(cur_u_nz_out, 0, (size_t)U * (size_t)C);

    float inv_pitch = 1.0f / fmaxf(1e-6f, pitch_um);
    float shift_ch = dz_um * inv_pitch;

    for (int32_t u = 0; u < U; ++u) {
        const float *w0_u = templates_0 + (size_t)u * u_str;
        float *wu_o = W_out + (size_t)u * u_str;
        float *dwu_o = dW_out ? (dW_out + (size_t)u * u_str) : NULL;
        uint8_t *cnz_u = cur_u_nz_out ? (cur_u_nz_out + (size_t)u * (size_t)C) : NULL;
        float best_abs = -1.0f;
        int32_t best_c = 0;
        int32_t lo_s = u_lo[u], hi_s = u_hi[u];

        if (lo_s <= hi_s) {
            for (int32_t c = 0; c < C; ++c) {
                float q = (float)c - shift_ch;
                if (q < 0.0f || q > (float)(C - 1)) continue;
                int32_t i = (int32_t)floorf(q);
                if (i < lo_s - 2 || i > hi_s + 1) continue;
                if (cnz_u) cnz_u[c] = 1;
                float s = q - (float)i;
                float s2 = s * s;
                float s3 = s2 * s;

                float a0 = 0.5f * (-s + 2.0f * s2 - s3);
                float a1 = 0.5f * (2.0f - 5.0f * s2 + 3.0f * s3);
                float a2 = 0.5f * (s + 4.0f * s2 - 3.0f * s3);
                float a3 = 0.5f * (-s2 + s3);

                float b0 = -inv_pitch * 0.5f * (-1.0f + 4.0f * s - 3.0f * s2);
                float b1 = -inv_pitch * 0.5f * (-10.0f * s + 9.0f * s2);
                float b2 = -inv_pitch * 0.5f * (1.0f + 8.0f * s - 9.0f * s2);
                float b3 = -inv_pitch * 0.5f * (-2.0f * s + 3.0f * s2);

                int32_t i0 = (i - 1 < 0) ? 0 : ((i - 1 >= C) ? (C - 1) : (i - 1));
                int32_t i1 = (i < 0) ? 0 : ((i >= C) ? (C - 1) : i);
                int32_t i2 = (i + 1 < 0) ? 0 : ((i + 1 >= C) ? (C - 1) : (i + 1));
                int32_t i3 = (i + 2 < 0) ? 0 : ((i + 2 >= C) ? (C - 1) : (i + 2));

                const float *r0 = w0_u + (size_t)i0 * (size_t)tw;
                const float *r1 = w0_u + (size_t)i1 * (size_t)tw;
                const float *r2 = w0_u + (size_t)i2 * (size_t)tw;
                const float *r3 = w0_u + (size_t)i3 * (size_t)tw;
                float *wo = wu_o + (size_t)c * (size_t)tw;
                float *dwo = dwu_o ? (dwu_o + (size_t)c * (size_t)tw) : NULL;

                for (int32_t t = 0; t < tw; ++t) {
                    float v = a0 * r0[t] + a1 * r1[t] + a2 * r2[t] + a3 * r3[t];
                    wo[t] = v;
                    float av = fabsf(v);
                    if (av > best_abs) {
                        best_abs = av;
                        best_c = c;
                    }
                    if (dwo) {
                        dwo[t] = b0 * r0[t] + b1 * r1[t] + b2 * r2[t] + b3 * r3[t];
                    }
                }
                *macs_acc += (int64_t)(dwo ? 8 : 4) * (int64_t)tw;
            }
        }
        pk_out[u] = best_c;
    }
}

static float score_vernier_asic_dz(
    const EphysSortParams *p,
    const float   *templates_0,
    const int32_t *u_lo,
    const int32_t *u_hi,
    const int32_t *unit_peak_ch0,
    const int32_t *unit_peak_t,
    const VernierEvent *events,
    int32_t ev_start,
    int32_t ev_count,
    float dz_um,
    float *w_scratch,   /* [C * tw] reusable local scratch */
    float *out_mean_corr,
    int64_t *macs_acc
) {
    int32_t U = p->n_units;
    int32_t C = p->n_channels;
    int32_t tw = p->tw;
    int32_t hw = tw >> 1;
    size_t u_str = (size_t)C * (size_t)tw;
    float inv_pitch = 1.0f / fmaxf(1e-6f, p->pitch_um);
    float shift_ch = dz_um * inv_pitch;
    int32_t shift_i = (int32_t)lroundf(shift_ch);

    double tot_obj = 0.0;
    double corr_sum = 0.0;

    for (int32_t e = 0; e < ev_count; ++e) {
        const VernierEvent *ev = &events[ev_start + e];
        int32_t ch_pk = ev->ch_pk;
        int32_t c_lo = (ch_pk - p->patch_half_ch > 0) ? (ch_pk - p->patch_half_ch) : 0;
        int32_t c_hi = (ch_pk + p->patch_half_ch + 1 < C) ? (ch_pk + p->patch_half_ch + 1) : C;
        double ev_best_obj = 0.0;
        double ev_best_corr = 0.0;

        for (int32_t u = 0; u < U; ++u) {
            int32_t est_pk = unit_peak_ch0[u] + shift_i;
            if (est_pk < 0) est_pk = 0;
            if (est_pk >= C) est_pk = C - 1;
            if (abs(est_pk - ch_pk) > p->patch_half_ch + 1) continue;
            if (u_lo[u] > u_hi[u]) continue;

            const float *w0_u = templates_0 + (size_t)u * u_str;
            double en = 0.0;
            int32_t lo_s = u_lo[u], hi_s = u_hi[u];

            for (int32_t c = c_lo; c < c_hi; ++c) {
                float *wo = w_scratch + (size_t)(c - c_lo) * (size_t)tw;
                float q = (float)c - shift_ch;
                if (q < 0.0f || q > (float)(C - 1)) {
                    memset(wo, 0, sizeof(float) * (size_t)tw);
                    continue;
                }
                int32_t i = (int32_t)floorf(q);
                if (i < lo_s - 2 || i > hi_s + 1) {
                    memset(wo, 0, sizeof(float) * (size_t)tw);
                    continue;
                }
                float s = q - (float)i;
                float s2 = s * s;
                float s3 = s2 * s;
                float a0 = 0.5f * (-s + 2.0f * s2 - s3);
                float a1 = 0.5f * (2.0f - 5.0f * s2 + 3.0f * s3);
                float a2 = 0.5f * (s + 4.0f * s2 - 3.0f * s3);
                float a3 = 0.5f * (-s2 + s3);

                int32_t i0 = (i - 1 < 0) ? 0 : ((i - 1 >= C) ? (C - 1) : (i - 1));
                int32_t i1 = (i < 0) ? 0 : ((i >= C) ? (C - 1) : i);
                int32_t i2 = (i + 1 < 0) ? 0 : ((i + 1 >= C) ? (C - 1) : (i + 1));
                int32_t i3 = (i + 2 < 0) ? 0 : ((i + 2 >= C) ? (C - 1) : (i + 2));

                const float *r0 = w0_u + (size_t)i0 * (size_t)tw;
                const float *r1 = w0_u + (size_t)i1 * (size_t)tw;
                const float *r2 = w0_u + (size_t)i2 * (size_t)tw;
                const float *r3 = w0_u + (size_t)i3 * (size_t)tw;
                for (int32_t t = 0; t < tw; ++t) {
                    float v = a0 * r0[t] + a1 * r1[t] + a2 * r2[t] + a3 * r3[t];
                    wo[t] = v;
                    en += (double)v * (double)v;
                }
                *macs_acc += (int64_t)4 * (int64_t)tw;
            }
            if (en < compute_en_floor_c(p->detect_thresh_uv)) continue;

            int32_t tau_c = ev->t_rel + (hw - unit_peak_t[u]);
            for (int32_t dt_j = -1; dt_j <= 1; ++dt_j) {
                int32_t tau = tau_c + dt_j;
                if (tau - hw < 0 || tau + hw + 1 > ev->win_len) continue;
                double dot = 0.0;
                for (int32_t c = c_lo; c < c_hi; ++c) {
                    const float *r_row = ev->resid + (size_t)c * (size_t)ev->win_len + (size_t)(tau - hw);
                    const float *w_row = w_scratch + (size_t)(c - c_lo) * (size_t)tw;
                    for (int32_t t = 0; t < tw; ++t) {
                        dot += (double)r_row[t] * (double)w_row[t];
                    }
                }
                *macs_acc += (int64_t)(c_hi - c_lo) * (int64_t)tw;
                double amp = dot / en;
                if (amp >= 0.62 && amp <= 1.42) {
                    double obj = 2.0 * dot - en;
                    if (obj > ev_best_obj) {
                        double p_en = active_support_patch_energy_1d(
                            w_scratch, ev->resid, ev->win_len, tw, tau - hw, c_lo, c_hi, c_lo
                        );
                        ev_best_obj = obj;
                        ev_best_corr = fmin(1.0, dot / sqrt(p_en * en));
                    }
                }
            }
        }
        tot_obj += ev_best_obj;
        corr_sum += ev_best_corr;
    }
    *out_mean_corr = (ev_count > 0) ? (float)(corr_sum / (double)ev_count) : 0.0f;
    return (float)tot_obj;
}

EPHYS_API int32_t ephys_sort_band_asic_f32(
    const EphysSortParams *params,
    const float   *templates_0,
    const int32_t *unit_peak_ch0,
    const int32_t *unit_peak_t,
    const float   *recording,
    int32_t        n_samples,
    int32_t       *out_times,
    int32_t       *out_units,
    int32_t        max_spikes,
    float         *out_drift,
    int32_t       *out_refreshes,
    int64_t       *out_macs
) {
    return ephys_sort_band_ex_f32(
        params, NULL, 1, 0.58f, 1.55f,
        NULL, NULL, NULL, templates_0, unit_peak_ch0, unit_peak_t,
        recording, n_samples, out_times, out_units, max_spikes,
        out_drift, out_refreshes, out_macs
    );
}

/* ============================================================================
 * 1D/2D Probe-Aware Helpers & Unified Extended Batch / Stateful Streaming Core
 * ============================================================================ */

typedef struct InternalLayout2D {
    int32_t  n_channels;
    int32_t  n_cols;
    int32_t *col_offsets;
    int32_t *col_channels;
    float   *col_y_um;
    int32_t *nbr_offsets;
    int32_t *nbr_channels;
    uint8_t *owned_mask;     /* optional [C] */
    int32_t *ch_to_col;      /* [C] O(1) column lookup */
    int32_t *ch_to_col_pos;  /* [C] O(1) position inside column */
    float   *ch_y_um;        /* [C] O(1) depth lookup */
} InternalLayout2D;

static void internal_layout_free(InternalLayout2D *L) {
    if (!L) return;
    free(L->col_offsets);
    free(L->col_channels);
    free(L->col_y_um);
    free(L->nbr_offsets);
    free(L->nbr_channels);
    free(L->owned_mask);
    free(L->ch_to_col);
    free(L->ch_to_col_pos);
    free(L->ch_y_um);
    memset(L, 0, sizeof(*L));
}

static int32_t internal_layout_copy(InternalLayout2D *dst, const EphysProbeLayout2D *src, int32_t C) {
    memset(dst, 0, sizeof(*dst));
    if (!src || src->n_channels != C || src->n_cols <= 0 ||
        !src->col_offsets || !src->col_channels || !src->col_y_um ||
        !src->nbr_offsets || !src->nbr_channels) {
        return -1;
    }
    int32_t nc_tot = src->col_offsets[src->n_cols];
    int32_t nn_tot = src->nbr_offsets[C];
    if (nc_tot < 0 || nn_tot < 0) return -1;

    dst->n_channels = C;
    dst->n_cols = src->n_cols;
    dst->col_offsets = (int32_t *)malloc(sizeof(int32_t) * (size_t)(src->n_cols + 1));
    dst->col_channels = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nc_tot > 0 ? nc_tot : 1));
    dst->col_y_um = (float *)malloc(sizeof(float) * (size_t)(nc_tot > 0 ? nc_tot : 1));
    dst->nbr_offsets = (int32_t *)malloc(sizeof(int32_t) * (size_t)(C + 1));
    dst->nbr_channels = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nn_tot > 0 ? nn_tot : 1));
    dst->ch_to_col = (int32_t *)malloc(sizeof(int32_t) * (size_t)C);
    dst->ch_to_col_pos = (int32_t *)malloc(sizeof(int32_t) * (size_t)C);
    dst->ch_y_um = (float *)calloc((size_t)C, sizeof(float));
    if (src->owned_mask) {
        dst->owned_mask = (uint8_t *)malloc((size_t)C);
    }
    if (!dst->col_offsets || !dst->col_channels || !dst->col_y_um ||
        !dst->nbr_offsets || !dst->nbr_channels ||
        !dst->ch_to_col || !dst->ch_to_col_pos || !dst->ch_y_um ||
        (src->owned_mask && !dst->owned_mask)) {
        internal_layout_free(dst);
        return -3;
    }
    memcpy(dst->col_offsets, src->col_offsets, sizeof(int32_t) * (size_t)(src->n_cols + 1));
    if (nc_tot > 0) {
        memcpy(dst->col_channels, src->col_channels, sizeof(int32_t) * (size_t)nc_tot);
        memcpy(dst->col_y_um, src->col_y_um, sizeof(float) * (size_t)nc_tot);
    }
    memcpy(dst->nbr_offsets, src->nbr_offsets, sizeof(int32_t) * (size_t)(C + 1));
    if (nn_tot > 0) {
        memcpy(dst->nbr_channels, src->nbr_channels, sizeof(int32_t) * (size_t)nn_tot);
    }
    if (src->owned_mask) {
        memcpy(dst->owned_mask, src->owned_mask, (size_t)C);
    }
    for (int32_t c = 0; c < C; ++c) {
        dst->ch_to_col[c] = -1;
        dst->ch_to_col_pos[c] = -1;
    }
    for (int32_t col = 0; col < dst->n_cols; ++col) {
        int32_t off = dst->col_offsets[col];
        int32_t end = dst->col_offsets[col + 1];
        for (int32_t p = off; p < end; ++p) {
            int32_t ch = dst->col_channels[p];
            if (ch >= 0 && ch < C) {
                dst->ch_to_col[ch] = col;
                dst->ch_to_col_pos[ch] = p - off;
                dst->ch_y_um[ch] = dst->col_y_um[p];
            }
        }
    }
    return 0;
}

static inline int32_t ch_in_sorted_slice(const int32_t *arr, int32_t n, int32_t target) {
    int32_t lo = 0, hi = n - 1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t v = arr[mid];
        if (v == target) return 1;
        if (v < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0;
}

static inline int32_t get_patch_channels_c(
    const EphysSortParams *params,
    const InternalLayout2D *layout,
    int32_t ch_peak,
    int32_t *scratch_chs,
    const int32_t **out_ptr
) {
    if (layout) {
        int32_t lo = layout->nbr_offsets[ch_peak];
        int32_t hi = layout->nbr_offsets[ch_peak + 1];
        *out_ptr = layout->nbr_channels + lo;
        return hi - lo;
    }
    int32_t C = params->n_channels;
    int32_t c_lo = (ch_peak - params->patch_half_ch > 0) ? (ch_peak - params->patch_half_ch) : 0;
    int32_t c_hi = (ch_peak + params->patch_half_ch + 1 < C) ? (ch_peak + params->patch_half_ch + 1) : C;
    int32_t n = c_hi - c_lo;
    for (int32_t k = 0; k < n; ++k) scratch_chs[k] = c_lo + k;
    *out_ptr = scratch_chs;
    return n;
}

static inline int32_t is_owned_channel_c(
    const EphysSortParams *params,
    const InternalLayout2D *layout,
    int32_t ch_peak
) {
    if (layout && layout->owned_mask) {
        return layout->owned_mask[ch_peak] != 0;
    }
    return (params->owned_ch_lo < 0) || (ch_peak >= params->owned_ch_lo && ch_peak < params->owned_ch_hi);
}

static inline int32_t is_peak_ch_eligible_ex_c(
    const EphysSortParams  *params,
    const InternalLayout2D *layout,
    const int32_t          *pk_cur,
    int32_t                 U,
    int32_t                 c
) {
    if (is_owned_channel_c(params, layout, c)) return 1;
    if (params->enable_drift && pk_cur) {
        if (layout) {
            float cy = layout->ch_y_um[c];
            float y_rad = 2.5f * params->pitch_um;
            for (int32_t u = 0; u < U; ++u) {
                int32_t pku = pk_cur[u];
                if (pku >= 0 && pku < params->n_channels && fabsf(layout->ch_y_um[pku] - cy) <= y_rad) return 1;
            }
        } else {
            for (int32_t u = 0; u < U; ++u) {
                if (abs(pk_cur[u] - c) <= 2) return 1;
            }
        }
    }
    return 0;
}

static inline int32_t is_pad_tail_ex_c(
    const EphysSortParams  *params,
    const InternalLayout2D *layout,
    const float            *resid,
    int32_t                 win_len,
    int32_t                 ch_peak,
    int32_t                 t_rel,
    const int32_t          *patch_chs,
    int32_t                 n_loc,
    float                   peak_val
) {
    if (!((layout && layout->owned_mask) || params->owned_ch_lo >= 0)) return 0;
    if (layout) {
        float py = layout->ch_y_um[ch_peak];
        float y_rad = 2.5f * params->pitch_um;
        for (int32_t kl = 0; kl < n_loc; ++kl) {
            int32_t c = patch_chs[kl];
            if (is_owned_channel_c(params, layout, c)) continue;
            if (fabsf(layout->ch_y_um[c] - py) > y_rad) continue;
            float av = fabsf(resid[(size_t)c * (size_t)win_len + (size_t)t_rel]);
            if (av > peak_val) return 1;
        }
        return 0;
    }
    return is_1d_pad_tail_c(params, resid, win_len, ch_peak, t_rel, peak_val);
}

static void compute_unit_ch_nonzero(
    const float *templates_0,
    int32_t U,
    int32_t C,
    int32_t tw,
    uint8_t *u_ch_nz
) {
    size_t u_str = (size_t)C * (size_t)tw;
    for (int32_t u = 0; u < U; ++u) {
        const float *wu = templates_0 + (size_t)u * u_str;
        uint8_t *nz_row = u_ch_nz + (size_t)u * (size_t)C;
        for (int32_t c = 0; c < C; ++c) {
            const float *row = wu + (size_t)c * (size_t)tw;
            float mx = 0.0f;
            for (int32_t t = 0; t < tw; ++t) {
                float av = fabsf(row[t]);
                if (av > mx) mx = av;
            }
            nz_row[c] = (mx > 1e-6f) ? 1 : 0;
        }
    }
}

/* Binary search interval i in [0, nc-2] such that ys[i] <= q_y <= ys[i+1]. */
static inline int32_t find_y_interval(const float *ys, int32_t nc, float q_y) {
    int32_t lo = 0, hi = nc - 2;
    while (lo < hi) {
        int32_t mid = (lo + hi + 1) >> 1;
        if (ys[mid] <= q_y) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

typedef struct CatmullTap2D {
    int32_t c0, c1, c2, c3;
    float   a0, a1, a2, a3;
    float   b0, b1, b2, b3;
    uint8_t valid;
    uint8_t is_single;
} CatmullTap2D;

static void build_catmull_taps_2d(
    const InternalLayout2D *layout,
    float                   dz_um,
    int32_t                 need_deriv,
    CatmullTap2D           *taps /* [C] */
) {
    memset(taps, 0, sizeof(CatmullTap2D) * (size_t)layout->n_channels);
    for (int32_t col = 0; col < layout->n_cols; ++col) {
        int32_t off = layout->col_offsets[col];
        int32_t nc = layout->col_offsets[col + 1] - off;
        if (nc <= 0) continue;
        const int32_t *chs = layout->col_channels + off;
        const float *ys = layout->col_y_um + off;

        if (nc == 1) {
            int32_t c0 = chs[0];
            taps[c0].c0 = c0;
            taps[c0].valid = 1;
            taps[c0].is_single = 1;
            continue;
        }
        float y_lo = ys[0], y_hi = ys[nc - 1];
        for (int32_t k = 0; k < nc; ++k) {
            float q_y = ys[k] - dz_um;
            if (q_y < y_lo || q_y > y_hi) continue;
            int32_t i = find_y_interval(ys, nc, q_y);
            int32_t dst_c = chs[k];
            CatmullTap2D *tp = &taps[dst_c];
            tp->c0 = chs[(i - 1 < 0) ? 0 : (i - 1)];
            tp->c1 = chs[i];
            tp->c2 = chs[(i + 1 >= nc) ? (nc - 1) : (i + 1)];
            tp->c3 = chs[(i + 2 >= nc) ? (nc - 1) : (i + 2)];
            tp->valid = 1;
            tp->is_single = 0;

            float dy = fmaxf(1e-6f, ys[i + 1] - ys[i]);
            float inv_dy = 1.0f / dy;
            float s = (q_y - ys[i]) * inv_dy;
            float s2 = s * s;
            float s3 = s2 * s;
            float wl = (i > 0) ? (dy / fmaxf(1e-6f, ys[i + 1] - ys[i - 1])) : 0.5f;
            float wr = (i + 1 < nc - 1) ? (dy / fmaxf(1e-6f, ys[i + 2] - ys[i])) : 0.5f;
            float h00 = 2.0f * s3 - 3.0f * s2 + 1.0f;
            float h10 = s3 - 2.0f * s2 + s;
            float h01 = -2.0f * s3 + 3.0f * s2;
            float h11 = s3 - s2;
            tp->a0 = -wl * h10;
            tp->a1 = h00 - wr * h11;
            tp->a2 = h01 + wl * h10;
            tp->a3 = wr * h11;

            if (need_deriv) {
                float dh00 = 6.0f * s2 - 6.0f * s;
                float dh10 = 3.0f * s2 - 4.0f * s + 1.0f;
                float dh01 = -6.0f * s2 + 6.0f * s;
                float dh11 = 3.0f * s2 - 2.0f * s;
                tp->b0 = -inv_dy * (-wl * dh10);
                tp->b1 = -inv_dy * (dh00 - wr * dh11);
                tp->b2 = -inv_dy * (dh01 + wl * dh10);
                tp->b3 = -inv_dy * (wr * dh11);
            }
        }
    }
}

/* Column-wise 4-tap Catmull-Rom shift on arbitrary 2D / staggered / non-uniform probes.
 * Hoists per-channel binary search + cubic weights ONCE per dz_um (O(C) vs O(U*C)). */
static void eval_catmull_rom_shift_2d_all(
    const float            *templates_0,
    const uint8_t          *u_ch_nz,
    const InternalLayout2D *layout,
    int32_t                 U,
    int32_t                 C,
    int32_t                 tw,
    float                   dz_um,
    float                  *W_out,
    float                  *dW_out,
    int32_t                *pk_out,
    uint8_t                *cur_u_nz_out,
    int64_t                *macs_acc
) {
    size_t u_str = (size_t)C * (size_t)tw;
    memset(W_out, 0, sizeof(float) * (size_t)U * u_str);
    if (dW_out) memset(dW_out, 0, sizeof(float) * (size_t)U * u_str);
    if (cur_u_nz_out) memset(cur_u_nz_out, 0, (size_t)U * (size_t)C);

    CatmullTap2D stack_taps[512];
    CatmullTap2D *taps = (C <= 512) ? stack_taps : (CatmullTap2D *)malloc(sizeof(CatmullTap2D) * (size_t)C);
    if (!taps) return;
    build_catmull_taps_2d(layout, dz_um, dW_out != NULL, taps);

    for (int32_t u = 0; u < U; ++u) {
        const float *w0_u = templates_0 + (size_t)u * u_str;
        const uint8_t *nz_u = u_ch_nz + (size_t)u * (size_t)C;
        float *wu_o = W_out + (size_t)u * u_str;
        float *dwu_o = dW_out ? (dW_out + (size_t)u * u_str) : NULL;
        uint8_t *cnz_u = cur_u_nz_out ? (cur_u_nz_out + (size_t)u * (size_t)C) : NULL;
        float best_abs = -1.0f;
        int32_t best_c = 0;

        for (int32_t col = 0; col < layout->n_cols; ++col) {
            int32_t off = layout->col_offsets[col];
            int32_t nc = layout->col_offsets[col + 1] - off;
            const int32_t *chs = layout->col_channels + off;
            for (int32_t k = 0; k < nc; ++k) {
                int32_t dst_c = chs[k];
                const CatmullTap2D *tp = &taps[dst_c];
                if (!tp->valid) continue;
                if (tp->is_single) {
                    if (!nz_u[dst_c]) continue;
                    if (cnz_u) cnz_u[dst_c] = 1;
                    const float *r0 = w0_u + (size_t)dst_c * (size_t)tw;
                    float *wo = wu_o + (size_t)dst_c * (size_t)tw;
                    for (int32_t t = 0; t < tw; ++t) {
                        wo[t] = r0[t];
                        float av = fabsf(r0[t]);
                        if (av > best_abs) { best_abs = av; best_c = dst_c; }
                    }
                    continue;
                }
                if (!(nz_u[tp->c0] | nz_u[tp->c1] | nz_u[tp->c2] | nz_u[tp->c3])) continue;
                if (cnz_u) cnz_u[dst_c] = 1;
                const float *r0 = w0_u + (size_t)tp->c0 * (size_t)tw;
                const float *r1 = w0_u + (size_t)tp->c1 * (size_t)tw;
                const float *r2 = w0_u + (size_t)tp->c2 * (size_t)tw;
                const float *r3 = w0_u + (size_t)tp->c3 * (size_t)tw;
                float *wo = wu_o + (size_t)dst_c * (size_t)tw;
                float *dwo = dwu_o ? (dwu_o + (size_t)dst_c * (size_t)tw) : NULL;
                float a0 = tp->a0, a1 = tp->a1, a2 = tp->a2, a3 = tp->a3;
                if (dwo) {
                    float b0 = tp->b0, b1 = tp->b1, b2 = tp->b2, b3 = tp->b3;
                    for (int32_t t = 0; t < tw; ++t) {
                        float v = a0 * r0[t] + a1 * r1[t] + a2 * r2[t] + a3 * r3[t];
                        wo[t] = v;
                        float av = fabsf(v);
                        if (av > best_abs) { best_abs = av; best_c = dst_c; }
                        dwo[t] = b0 * r0[t] + b1 * r1[t] + b2 * r2[t] + b3 * r3[t];
                    }
                    *macs_acc += (int64_t)8 * (int64_t)tw;
                } else {
                    for (int32_t t = 0; t < tw; ++t) {
                        float v = a0 * r0[t] + a1 * r1[t] + a2 * r2[t] + a3 * r3[t];
                        wo[t] = v;
                        float av = fabsf(v);
                        if (av > best_abs) { best_abs = av; best_c = dst_c; }
                    }
                    *macs_acc += (int64_t)4 * (int64_t)tw;
                }
            }
        }
        pk_out[u] = best_c;
    }
    if (taps != stack_taps) free(taps);
}

static inline void update_ch_peak_range_c(
    const float *resid,
    int32_t      win_len,
    int32_t      t_lo,
    int32_t      t_hi,
    float        c_min,
    int32_t      c,
    float       *out_val,
    int32_t     *out_t
) {
    const float *r_row = resid + (size_t)c * (size_t)win_len;
    float best_v = -1.0f;
    int32_t best_t = t_lo;
    for (int32_t t = t_lo; t < t_hi; ++t) {
        float av = fabsf(r_row[t]);
        if (av >= c_min && av > best_v) {
            best_v = av;
            best_t = t;
        }
    }
    *out_val = best_v;
    *out_t = best_t;
}

static inline void update_ch_peak_c(
    const float *resid,
    int32_t      win_len,
    int32_t      hw,
    float        c_min,
    int32_t      c,
    float       *out_val,
    int32_t     *out_t
) {
    update_ch_peak_range_c(resid, win_len, hw, win_len - hw, c_min, c, out_val, out_t);
}

static inline void compute_ch_elig_c(
    const EphysSortParams  *params,
    const InternalLayout2D *layout,
    const int32_t          *pk_cur,
    int32_t                 U,
    uint8_t                *ch_elig
) {
    int32_t C = params->n_channels;
    for (int32_t c = 0; c < C; ++c) {
        ch_elig[c] = (uint8_t)is_peak_ch_eligible_ex_c(params, layout, pk_cur, U, c);
    }
}

/* Unified 1D/2D local patch template matcher with configurable [amp_min, amp_max]. */
static void score_local_patch_ex_c(
    const EphysSortParams  *params,
    const InternalLayout2D *layout,
    float                   amp_min,
    float                   amp_max,
    const float            *W_cur,
    const int32_t          *pk_cur,
    const int32_t          *unit_peak_t,
    const float            *resid,
    int64_t                 win_lo_global,
    int32_t                 win_len,
    int32_t                 ch_peak,
    int32_t                 t_rel,
    const int32_t          *patch_chs,
    int32_t                 n_loc,
    const int64_t          *last_unit_t,
    int32_t                 refract,
    int32_t                *out_u,
    double                 *out_obj,
    int32_t                *out_tau,
    double                 *out_amp,
    double                 *out_corr,
    int64_t                *macs_acc
) {
    int32_t U = params->n_units;
    int32_t C = params->n_channels;
    int32_t tw = params->tw;
    int32_t hw = tw >> 1;
    size_t u_stride = (size_t)C * (size_t)tw;

    double best_obj = 0.0;
    int32_t best_u = -1;
    int32_t best_tau = t_rel;
    double best_amp = 1.0;
    double best_corr = 0.0;

    double en_floor = compute_en_floor_c(params->detect_thresh_uv);
    for (int32_t pass = 0; pass < 2; ++pass) {
        int32_t any_cand = 0;
        for (int32_t u = 0; u < U; ++u) {
            if (pass == 0) {
                if (layout) {
                    if (!ch_in_sorted_slice(patch_chs, n_loc, pk_cur[u])) continue;
                } else {
                    if (abs(pk_cur[u] - ch_peak) > params->patch_half_ch) continue;
                }
            }
            any_cand = 1;
            const float *wu = W_cur + (size_t)u * u_stride;
            double en_u = 0.0;
            for (int32_t kl = 0; kl < n_loc; ++kl) {
                int32_t c = patch_chs[kl];
                const float *w_row = wu + (size_t)c * (size_t)tw;
                for (int32_t t = 0; t < tw; ++t) en_u += (double)w_row[t] * (double)w_row[t];
            }
            if (en_u < en_floor) continue;

            int32_t tau_c = t_rel + (hw - unit_peak_t[u]);
            int32_t tau_lo = (tau_c - 3 > hw) ? (tau_c - 3) : hw;
            int32_t tau_hi = (tau_c + 4 < win_len - hw) ? (tau_c + 4) : (win_len - hw);
            for (int32_t tau = tau_lo; tau < tau_hi; ++tau) {
                int64_t global_t = win_lo_global + (int64_t)tau;
                int64_t dt_ref = global_t - last_unit_t[u];
                if (dt_ref < 0) dt_ref = -dt_ref;
                if (dt_ref < (int64_t)refract) continue;
                double dot = 0.0;
                for (int32_t kl = 0; kl < n_loc; ++kl) {
                    int32_t c = patch_chs[kl];
                    const float *r_row = resid + (size_t)c * (size_t)win_len + (size_t)(tau - hw);
                    const float *w_row = wu + (size_t)c * (size_t)tw;
                    for (int32_t t = 0; t < tw; ++t) dot += (double)r_row[t] * (double)w_row[t];
                }
                *macs_acc += (int64_t)n_loc * (int64_t)tw;
                if (dot <= 0.0) continue;
                double amp = dot / en_u;
                if (amp < (double)amp_min || amp > (double)amp_max) continue;
                double obj = (amp_min < 0.50f) ? (amp * dot) : (2.0 * dot - en_u);
                if (obj > best_obj) {
                    double p_en = active_support_patch_energy_2d(
                        wu, 0, resid, win_len, tw, tau - hw, patch_chs, n_loc
                    );
                    *macs_acc += (int64_t)n_loc * (int64_t)tw;
                    best_obj = obj;
                    best_u = u;
                    best_tau = tau;
                    best_amp = amp;
                    best_corr = fmin(1.0, dot / sqrt(p_en * en_u));
                }
            }
        }
        if (any_cand) break;
    }

    *out_u = best_u;
    *out_obj = best_obj;
    *out_tau = best_tau;
    *out_amp = best_amp;
    *out_corr = best_corr;
}

static float score_vernier_grid_ex(
    const EphysSortParams  *p,
    const InternalLayout2D *layout,
    const float            *lut_W,
    const int32_t          *lut_peak_ch,
    const int32_t          *unit_peak_t,
    const VernierEvent     *events,
    int32_t                 ev_start,
    int32_t                 ev_count,
    int32_t                 gi,
    int32_t                *patch_scratch,
    float                  *out_mean_corr,
    int64_t                *macs_acc
) {
    if (!layout) {
        return score_vernier_grid_idx(p, lut_W, lut_peak_ch, unit_peak_t, events, ev_start, ev_count, gi, out_mean_corr, macs_acc);
    }
    int32_t U = p->n_units;
    int32_t C = p->n_channels;
    int32_t tw = p->tw;
    int32_t hw = tw >> 1;
    size_t u_stride = (size_t)C * (size_t)tw;
    size_t g_stride = (size_t)U * u_stride;
    const float *W_g = lut_W + (size_t)gi * g_stride;
    const int32_t *pk_g = lut_peak_ch + (size_t)gi * (size_t)U;

    double tot_obj = 0.0;
    double corr_sum = 0.0;

    for (int32_t e = 0; e < ev_count; ++e) {
        const VernierEvent *ev = &events[ev_start + e];
        const int32_t *patch_chs = NULL;
        int32_t n_loc = get_patch_channels_c(p, layout, ev->ch_pk, patch_scratch, &patch_chs);
        double ev_best_obj = 0.0;
        double ev_best_corr = 0.0;

        double en_floor = compute_en_floor_c(p->detect_thresh_uv);
        for (int32_t u = 0; u < U; ++u) {
            if (!ch_in_sorted_slice(patch_chs, n_loc, pk_g[u])) continue;
            const float *wu = W_g + (size_t)u * u_stride;
            double en = 0.0;
            for (int32_t kl = 0; kl < n_loc; ++kl) {
                int32_t c = patch_chs[kl];
                const float *w_row = wu + (size_t)c * (size_t)tw;
                for (int32_t t = 0; t < tw; ++t) en += (double)w_row[t] * (double)w_row[t];
            }
            if (en < en_floor) continue;

            int32_t tau_c = ev->t_rel + (hw - unit_peak_t[u]);
            for (int32_t dt_j = -1; dt_j <= 1; ++dt_j) {
                int32_t tau = tau_c + dt_j;
                if (tau - hw < 0 || tau + hw + 1 > ev->win_len) continue;
                double dot = 0.0;
                for (int32_t kl = 0; kl < n_loc; ++kl) {
                    int32_t c = patch_chs[kl];
                    const float *r_row = ev->resid + (size_t)c * (size_t)ev->win_len + (size_t)(tau - hw);
                    const float *w_row = wu + (size_t)c * (size_t)tw;
                    for (int32_t t = 0; t < tw; ++t) {
                        dot += (double)r_row[t] * (double)w_row[t];
                    }
                }
                *macs_acc += (int64_t)n_loc * (int64_t)tw;
                double amp = dot / en;
                if (amp >= 0.62 && amp <= 1.42) {
                    double obj = 2.0 * dot - en;
                    if (obj > ev_best_obj) {
                        double p_en = active_support_patch_energy_2d(
                            wu, 0, ev->resid, ev->win_len, tw, tau - hw, patch_chs, n_loc
                        );
                        ev_best_obj = obj;
                        ev_best_corr = fmin(1.0, dot / sqrt(p_en * en));
                    }
                }
            }
        }
        tot_obj += ev_best_obj;
        corr_sum += ev_best_corr;
    }
    *out_mean_corr = (ev_count > 0) ? (float)(corr_sum / (double)ev_count) : 0.0f;
    return (float)tot_obj;
}

static float score_vernier_asic_ex(
    const EphysSortParams  *p,
    const InternalLayout2D *layout,
    const float            *templates_0,
    const int32_t          *u_lo,
    const int32_t          *u_hi,
    const uint8_t          *u_ch_nz,
    const int32_t          *unit_peak_ch0,
    const int32_t          *unit_peak_t,
    const VernierEvent     *events,
    int32_t                 ev_start,
    int32_t                 ev_count,
    float                   dz_um,
    float                  *w_scratch,
    int32_t                *patch_scratch,
    float                  *out_mean_corr,
    int64_t                *macs_acc
) {
    if (!layout) {
        return score_vernier_asic_dz(
            p, templates_0, u_lo, u_hi, unit_peak_ch0, unit_peak_t,
            events, ev_start, ev_count, dz_um, w_scratch, out_mean_corr, macs_acc
        );
    }
    int32_t U = p->n_units;
    int32_t C = p->n_channels;
    int32_t tw = p->tw;
    int32_t hw = tw >> 1;
    size_t u_str = (size_t)C * (size_t)tw;
    float y_gate = fmaxf((float)p->patch_half_ch * p->pitch_um, 65.0f) + 1.5f * p->pitch_um;

    double tot_obj = 0.0;
    double corr_sum = 0.0;
    double en_floor = compute_en_floor_c(p->detect_thresh_uv);

    CatmullTap2D stack_taps[512];
    CatmullTap2D *taps = (C <= 512) ? stack_taps : (CatmullTap2D *)malloc(sizeof(CatmullTap2D) * (size_t)C);
    if (!taps) {
        *out_mean_corr = 0.0f;
        return 0.0f;
    }
    build_catmull_taps_2d(layout, dz_um, 0, taps);

    for (int32_t e = 0; e < ev_count; ++e) {
        const VernierEvent *ev = &events[ev_start + e];
        const int32_t *patch_chs = NULL;
        int32_t n_loc = get_patch_channels_c(p, layout, ev->ch_pk, patch_scratch, &patch_chs);
        float pk_y = layout->ch_y_um[ev->ch_pk];
        double ev_best_obj = 0.0;
        double ev_best_corr = 0.0;

        for (int32_t u = 0; u < U; ++u) {
            float est_u_y = layout->ch_y_um[unit_peak_ch0[u]] + dz_um;
            if (fabsf(est_u_y - pk_y) > y_gate) continue;

            const float *w0_u = templates_0 + (size_t)u * u_str;
            const uint8_t *nz_u = u_ch_nz + (size_t)u * (size_t)C;
            double en = 0.0;

            for (int32_t kl = 0; kl < n_loc; ++kl) {
                int32_t dst_c = patch_chs[kl];
                float *wo = w_scratch + (size_t)kl * (size_t)tw;
                const CatmullTap2D *tp = &taps[dst_c];
                if (!tp->valid) {
                    memset(wo, 0, sizeof(float) * (size_t)tw);
                    continue;
                }
                if (tp->is_single) {
                    if (!nz_u[dst_c]) {
                        memset(wo, 0, sizeof(float) * (size_t)tw);
                    } else {
                        const float *r0 = w0_u + (size_t)dst_c * (size_t)tw;
                        for (int32_t t = 0; t < tw; ++t) { wo[t] = r0[t]; en += (double)r0[t] * (double)r0[t]; }
                    }
                    continue;
                }
                if (!(nz_u[tp->c0] | nz_u[tp->c1] | nz_u[tp->c2] | nz_u[tp->c3])) {
                    memset(wo, 0, sizeof(float) * (size_t)tw);
                    continue;
                }
                const float *r0 = w0_u + (size_t)tp->c0 * (size_t)tw;
                const float *r1 = w0_u + (size_t)tp->c1 * (size_t)tw;
                const float *r2 = w0_u + (size_t)tp->c2 * (size_t)tw;
                const float *r3 = w0_u + (size_t)tp->c3 * (size_t)tw;
                float a0 = tp->a0, a1 = tp->a1, a2 = tp->a2, a3 = tp->a3;
                for (int32_t t = 0; t < tw; ++t) {
                    float v = a0 * r0[t] + a1 * r1[t] + a2 * r2[t] + a3 * r3[t];
                    wo[t] = v;
                    en += (double)v * (double)v;
                }
                *macs_acc += (int64_t)4 * (int64_t)tw;
            }
            if (en < en_floor) continue;

            int32_t tau_c = ev->t_rel + (hw - unit_peak_t[u]);
            for (int32_t dt_j = -1; dt_j <= 1; ++dt_j) {
                int32_t tau = tau_c + dt_j;
                if (tau - hw < 0 || tau + hw + 1 > ev->win_len) continue;
                double dot = 0.0;
                for (int32_t kl = 0; kl < n_loc; ++kl) {
                    int32_t c = patch_chs[kl];
                    const float *r_row = ev->resid + (size_t)c * (size_t)ev->win_len + (size_t)(tau - hw);
                    const float *w_row = w_scratch + (size_t)kl * (size_t)tw;
                    for (int32_t t = 0; t < tw; ++t) {
                        dot += (double)r_row[t] * (double)w_row[t];
                    }
                }
                *macs_acc += (int64_t)n_loc * (int64_t)tw;
                double amp = dot / en;
                if (amp >= 0.62 && amp <= 1.42) {
                    double obj = 2.0 * dot - en;
                    if (obj > ev_best_obj) {
                        double p_en = active_support_patch_energy_2d(
                            w_scratch, 1, ev->resid, ev->win_len, tw, tau - hw, patch_chs, n_loc
                        );
                        ev_best_obj = obj;
                        ev_best_corr = fmin(1.0, dot / sqrt(p_en * en));
                    }
                }
            }
        }
        tot_obj += ev_best_obj;
        corr_sum += ev_best_corr;
    }
    if (taps != stack_taps) free(taps);
    *out_mean_corr = (ev_count > 0) ? (float)(corr_sum / (double)ev_count) : 0.0f;
    return (float)tot_obj;
}

/* ============================================================================
 * Extended Batch Sorter (`ephys_sort_band_ex_f32`: 1D/2D, Finny/ASIC, amp_bounds)
 * ============================================================================ */

EPHYS_API int32_t ephys_sort_band_ex_f32(
    const EphysSortParams    *params,
    const EphysProbeLayout2D *layout_in,
    int32_t                   asic_mode,
    float                     amp_min,
    float                     amp_max,
    const float              *lut_W,
    const float              *lut_dW,
    const int32_t            *lut_peak_ch,
    const float              *templates_0,
    const int32_t            *unit_peak_ch0,
    const int32_t            *unit_peak_t,
    const float              *recording,
    int32_t                   n_samples,
    int32_t                  *out_times,
    int32_t                  *out_units,
    int32_t                   max_spikes,
    float                    *out_drift,
    int32_t                  *out_refreshes,
    int64_t                  *out_macs
) {
    if (!params || !unit_peak_t || !recording || !out_times || !out_units || !out_drift) return -1;
    if (asic_mode ? (!templates_0 || !unit_peak_ch0) : (!lut_W || !lut_dW || !lut_peak_ch)) return -1;
    int32_t U = params->n_units;
    int32_t C = params->n_channels;
    int32_t tw = params->tw;
    int32_t hw = tw >> 1;
    if (U <= 0 || C <= 0 || tw < 3 || params->n_grid < 1 || n_samples <= tw || max_spikes < 0) return -2;

    if (!(amp_min > 0.0f && amp_min < amp_max)) {
        amp_min = 0.58f;
        amp_max = 1.55f;
    }

    InternalLayout2D lay_storage;
    const InternalLayout2D *layout = NULL;
    if (layout_in) {
        int32_t lrc = internal_layout_copy(&lay_storage, layout_in, C);
        if (lrc != 0) return lrc;
        layout = &lay_storage;
    }

    size_t u_stride = (size_t)C * (size_t)tw;
    size_t g_stride = (size_t)U * u_stride;

    float   *W_cur_buf = NULL, *dW_cur_buf = NULL, *w_scratch = NULL;
    int32_t *pk_cur_buf = NULL, *u_lo = NULL, *u_hi = NULL;
    uint8_t *u_ch_nz = NULL, *cur_u_nz = NULL;
    int32_t *patch_scratch = (int32_t *)malloc(sizeof(int32_t) * (size_t)C);
    int32_t *active_idx = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_samples);
    int64_t *last_unit_t = (int64_t *)malloc(sizeof(int64_t) * (size_t)U);
    float   *ch_pk_val = (float *)malloc(sizeof(float) * (size_t)C);
    int32_t *ch_pk_t = (int32_t *)malloc(sizeof(int32_t) * (size_t)C);
    uint8_t *ch_elig = (uint8_t *)malloc((size_t)C);

    if (asic_mode) {
        W_cur_buf = (float *)malloc(sizeof(float) * g_stride);
        dW_cur_buf = (float *)malloc(sizeof(float) * g_stride);
        w_scratch = (float *)malloc(sizeof(float) * (size_t)C * (size_t)tw);
        pk_cur_buf = (int32_t *)malloc(sizeof(int32_t) * (size_t)U);
        u_lo = (int32_t *)malloc(sizeof(int32_t) * (size_t)U);
        u_hi = (int32_t *)malloc(sizeof(int32_t) * (size_t)U);
        u_ch_nz = (uint8_t *)malloc((size_t)U * (size_t)C);
        cur_u_nz = (uint8_t *)malloc((size_t)U * (size_t)C);
    }

    if (!patch_scratch || !active_idx || !last_unit_t || !ch_pk_val || !ch_pk_t || !ch_elig ||
        (asic_mode && (!W_cur_buf || !dW_cur_buf || !w_scratch || !pk_cur_buf || !u_lo || !u_hi || !u_ch_nz || !cur_u_nz))) {
        free(patch_scratch); free(active_idx); free(last_unit_t);
        free(ch_pk_val); free(ch_pk_t); free(ch_elig);
        free(W_cur_buf); free(dW_cur_buf); free(w_scratch); free(pk_cur_buf);
        free(u_lo); free(u_hi); free(u_ch_nz); free(cur_u_nz);
        if (layout) internal_layout_free(&lay_storage);
        return -3;
    }

    for (int32_t u = 0; u < U; ++u) last_unit_t[u] = -10000;
    if (asic_mode) {
        compute_unit_support_bounds(templates_0, U, C, tw, u_lo, u_hi);
        compute_unit_ch_nonzero(templates_0, U, C, tw, u_ch_nz);
    }

    /* 1. Per-channel robust MAD noise floor */
    float *ch_thr = (float *)malloc(sizeof(float) * (size_t)C);
    if (!ch_thr || compute_channel_thresholds_c(recording, C, n_samples, params->detect_thresh_uv, ch_thr) != 0) {
        free(ch_thr);
        free(patch_scratch); free(active_idx); free(last_unit_t);
        free(ch_pk_val); free(ch_pk_t); free(ch_elig);
        free(W_cur_buf); free(dW_cur_buf); free(w_scratch); free(pk_cur_buf);
        free(u_lo); free(u_hi); free(u_ch_nz); free(cur_u_nz);
        if (layout) internal_layout_free(&lay_storage);
        return -3;
    }

    /* 2. Sparse event-driven wake-up indices (cache-friendly unit-stride channel-outer scan) */
    int32_t n_act = 0;
    int32_t wake_owned_only = (!params->enable_drift && ((layout && layout->owned_mask) || params->owned_ch_lo >= 0));
    uint8_t *act_mask = (uint8_t *)calloc((size_t)n_samples, sizeof(uint8_t));
    if (act_mask) {
        for (int32_t c = 0; c < C; ++c) {
            if (wake_owned_only && !is_owned_channel_c(params, layout, c)) continue;
            const float *rec_c = recording + (size_t)c * (size_t)n_samples;
            float thr_c = ch_thr[c];
            for (int32_t t = 0; t < n_samples; ++t) {
                float raw_v = rec_c[t];
                if (isfinite(raw_v) && fabsf(raw_v) >= thr_c) act_mask[t] = 1;
            }
        }
        for (int32_t t = 0; t < n_samples; ++t) {
            if (act_mask[t]) active_idx[n_act++] = t;
        }
        free(act_mask);
    } else {
        for (int32_t t = 0; t < n_samples; ++t) {
            int32_t act = 0;
            for (int32_t c = 0; c < C; ++c) {
                if (wake_owned_only && !is_owned_channel_c(params, layout, c)) continue;
                float raw_v = recording[(size_t)c * (size_t)n_samples + (size_t)t];
                float v = isfinite(raw_v) ? fabsf(raw_v) : 0.0f;
                if (v >= ch_thr[c]) { act = 1; break; }
            }
            if (act) active_idx[n_act++] = t;
        }
    }

    int32_t refract = (int32_t)lroundf(0.0020f * params->fs_hz);
    int32_t audit_interval = (int32_t)lroundf(0.20f * params->fs_hz);
    int32_t idle_gap = compute_burst_idle_gap(params->fs_hz);
    int32_t coarse_step = (int32_t)lroundf(4.0f / params->dz_step_um);
    if (coarse_step < 1) coarse_step = 1;

    float y_span = (float)C * params->pitch_um;
    if (layout) {
        float y_min = layout->ch_y_um[0], y_max = layout->ch_y_um[0];
        for (int32_t c = 1; c < C; ++c) {
            if (layout->ch_y_um[c] < y_min) y_min = layout->ch_y_um[c];
            if (layout->ch_y_um[c] > y_max) y_max = layout->ch_y_um[c];
        }
        y_span = fmaxf(params->pitch_um, (y_max - y_min) + params->pitch_um);
    }
    float lim_dz = fminf(params->max_drift_um, fmaxf(60.0f, 0.45f * y_span));

    float dz_est = 0.0f;
    int32_t cur_gi = dz_to_grid_idx(params, dz_est);
    int32_t refreshes = 1;
    int64_t total_macs = 0;
    int32_t n_det = 0;
    int32_t last_drift_pos = 0;
    int32_t low_conf_streak = 0;
    int32_t vernier_fail_streak = 0;
    int32_t last_audit_t = 0;

    if (asic_mode) {
        float cur_dz_b = params->dz_min_um + (float)cur_gi * params->dz_step_um;
        if (layout) {
            eval_catmull_rom_shift_2d_all(templates_0, u_ch_nz, layout, U, C, tw, cur_dz_b, W_cur_buf, dW_cur_buf, pk_cur_buf, cur_u_nz, &total_macs);
        } else {
            eval_catmull_rom_shift_all(templates_0, u_lo, u_hi, U, C, tw, params->pitch_um, cur_dz_b, W_cur_buf, dW_cur_buf, pk_cur_buf, cur_u_nz, &total_macs);
        }
    }
    int32_t elig_gi = -1;

    VernierEvent vernier[EPHYS_VERNIER_CAP];
    memset(vernier, 0, sizeof(vernier));
    int32_t vernier_len = 0;

    float *resid = NULL;
    float *prev_resid = NULL;
    size_t resid_cap = 0;
    size_t prev_resid_cap = 0;
    int32_t prev_win_lo = 0;
    int32_t prev_win_hi = -1;
    int32_t prev_win_len = 0;
    int32_t max_burst_span = compute_max_burst_span(params->fs_hz, tw);

    int32_t pos = 0;
    while (pos < n_act) {
        int32_t t_start = active_idx[pos];
        int32_t t_end = t_start;
        while (pos + 1 < n_act && active_idx[pos + 1] - t_end <= idle_gap &&
               active_idx[pos + 1] - t_start <= max_burst_span) {
            pos++;
            t_end = active_idx[pos];
        }
        pos++;

        int32_t win_lo = (t_start - hw - 6 > 0) ? (t_start - hw - 6) : 0;
        int32_t win_hi = (t_end + hw + 6 < n_samples) ? (t_end + hw + 6) : n_samples;
        int32_t win_len = win_hi - win_lo;
        if (win_len < tw) continue;

        for (int32_t t = last_drift_pos; t < win_hi; ++t) out_drift[t] = dz_est;
        last_drift_pos = win_hi;

        size_t need_len = (size_t)C * (size_t)win_len;
        if (need_len > resid_cap) {
            size_t new_cap = need_len * 2;
            float *nb = (float *)realloc(resid, sizeof(float) * new_cap);
            if (!nb) break;
            resid = nb;
            resid_cap = new_cap;
        }
        int32_t has_ov = (prev_resid != NULL && prev_win_hi > win_lo);
        for (int32_t c = 0; c < C; ++c) {
            const float *src = recording + (size_t)c * (size_t)n_samples + (size_t)win_lo;
            const float *p_src = has_ov ? (prev_resid + (size_t)c * (size_t)prev_win_len) : NULL;
            float *dst = resid + (size_t)c * (size_t)win_len;
            for (int32_t t = 0; t < win_len; ++t) {
                int32_t g_t = win_lo + t;
                if (has_ov && g_t >= prev_win_lo && g_t < prev_win_hi) {
                    dst[t] = p_src[g_t - prev_win_lo];
                } else {
                    float v = src[t];
                    dst[t] = isfinite(v) ? v : 0.0f;
                }
            }
        }

        int32_t max_iter = compute_eff_max_peels(params, win_len);
        int32_t unmatched_skips = 0;
        for (int32_t c = 0; c < C; ++c) {
            update_ch_peak_c(resid, win_len, hw, 0.90f * ch_thr[c], c, &ch_pk_val[c], &ch_pk_t[c]);
        }
        for (int32_t peel = 0; peel < max_iter; ++peel) {
            const float *W_cur = asic_mode ? W_cur_buf : (lut_W + (size_t)cur_gi * g_stride);
            const int32_t *pk_cur = asic_mode ? pk_cur_buf : (lut_peak_ch + (size_t)cur_gi * (size_t)U);
            if (elig_gi != cur_gi) {
                compute_ch_elig_c(params, layout, pk_cur, U, ch_elig);
                elig_gi = cur_gi;
            }
            float peak_val = -1.0f;
            int32_t ch_peak = 0;
            int32_t t_rel = hw;
            for (int32_t c = 0; c < C; ++c) {
                if (!ch_elig[c]) continue;
                float cv = ch_pk_val[c];
                if (cv > peak_val) { peak_val = cv; ch_peak = c; t_rel = ch_pk_t[c]; }
            }
            if (peak_val < 0.0f) break;

            const int32_t *patch_chs = NULL;
            int32_t n_loc = get_patch_channels_c(params, layout, ch_peak, patch_scratch, &patch_chs);
            if (is_pad_tail_ex_c(params, layout, resid, win_len, ch_peak, t_rel, patch_chs, n_loc, peak_val)) {
                int32_t z_lo = (t_rel - 4 > hw) ? (t_rel - 4) : hw;
                int32_t z_hi = (t_rel + 5 < win_len - hw) ? (t_rel + 5) : (win_len - hw);
                float *r_row = resid + (size_t)ch_peak * (size_t)win_len;
                for (int32_t zt = z_lo; zt < z_hi; ++zt) r_row[zt] = 0.0f;
                update_ch_peak_c(resid, win_len, hw, 0.90f * ch_thr[ch_peak], ch_peak, &ch_pk_val[ch_peak], &ch_pk_t[ch_peak]);
                continue;
            }

            int32_t best_u = -1;
            double best_obj = 0.0;
            int32_t best_tau = t_rel;
            double best_amp = 1.0;
            double best_corr = 0.0;

            score_local_patch_ex_c(
                params, layout, amp_min, amp_max, W_cur, pk_cur, unit_peak_t, resid,
                (int64_t)win_lo, win_len, ch_peak, t_rel, patch_chs, n_loc,
                last_unit_t, refract,
                &best_u, &best_obj, &best_tau, &best_amp, &best_corr, &total_macs
            );
            if (best_u == -1) {
                int32_t t_opp = find_opp_sign_peak_c(
                    resid + (size_t)ch_peak * (size_t)win_len, win_len, hw, t_rel, ch_thr[ch_peak]
                );
                if (t_opp >= 0) {
                    score_local_patch_ex_c(
                        params, layout, amp_min, amp_max, W_cur, pk_cur, unit_peak_t, resid,
                        (int64_t)win_lo, win_len, ch_peak, t_opp, patch_chs, n_loc,
                        last_unit_t, refract,
                        &best_u, &best_obj, &best_tau, &best_amp, &best_corr, &total_macs
                    );
                    if (best_u != -1) t_rel = t_opp;
                }
            }

            int32_t in_owned = is_owned_channel_c(params, layout, ch_peak);
            if (peel == 0 && in_owned) {
                VernierEvent recycled;
                if (vernier_len == EPHYS_VERNIER_CAP) {
                    recycled = vernier[0];
                    memmove(&vernier[0], &vernier[1], sizeof(VernierEvent) * (EPHYS_VERNIER_CAP - 1));
                    vernier_len--;
                    vernier[vernier_len] = recycled;
                }
                VernierEvent *slot = &vernier[vernier_len];
                if (need_len > (size_t)slot->cap) {
                    int32_t new_cap = (int32_t)(need_len * 2);
                    float *nb = (float *)realloc(slot->resid, sizeof(float) * (size_t)new_cap);
                    if (nb) { slot->resid = nb; slot->cap = new_cap; }
                }
                if (slot->resid && (size_t)slot->cap >= need_len) {
                    memcpy(slot->resid, resid, sizeof(float) * need_len);
                    slot->win_len = win_len;
                    slot->t_rel = t_rel;
                    slot->ch_pk = ch_peak;
                    vernier_len++;
                }
            }

            int32_t need_periodic = params->enable_drift && peel == 0 && in_owned &&
                vernier_len >= 4 && (win_lo - last_audit_t >= audit_interval);
            int32_t need_loss = params->enable_drift && peel == 0 && in_owned &&
                (best_u == -1 || best_corr < 0.78);
            if (need_loss) low_conf_streak++;
            int32_t need_streak = (vernier_fail_streak == 0) ? 2 :
                ((vernier_fail_streak == 1) ? 1 : ((vernier_fail_streak == 2) ? 2 : 8));
            int32_t trigger_loss = (low_conf_streak >= need_streak && vernier_len >= 2);

            if (params->enable_drift && peel == 0 && (trigger_loss || need_periodic)) {
                if (need_periodic) last_audit_t = win_lo;
                int32_t ev_start = (trigger_loss && !need_periodic && vernier_len > 3) ? (vernier_len - 3) : 0;
                int32_t ev_cnt = vernier_len - ev_start;

                float cur_mc = 0.0f;
                if (asic_mode) {
                    float cur_dz_b = params->dz_min_um + (float)cur_gi * params->dz_step_um;
                    score_vernier_asic_ex(
                        params, layout, templates_0, u_lo, u_hi, u_ch_nz, unit_peak_ch0, unit_peak_t,
                        vernier, ev_start, ev_cnt, cur_dz_b, w_scratch, patch_scratch, &cur_mc, &total_macs
                    );
                } else {
                    score_vernier_grid_ex(
                        params, layout, lut_W, lut_peak_ch, unit_peak_t,
                        vernier, ev_start, ev_cnt, cur_gi, patch_scratch, &cur_mc, &total_macs
                    );
                }

                float best_g_obj = -1e30f;
                float best_g_mc = 0.0f;
                int32_t best_gi = cur_gi;
                for (int32_t gi = 0; gi < params->n_grid; gi += coarse_step) {
                    float mc = 0.0f;
                    float sc;
                    if (asic_mode) {
                        float dz_g = params->dz_min_um + (float)gi * params->dz_step_um;
                        sc = score_vernier_asic_ex(
                            params, layout, templates_0, u_lo, u_hi, u_ch_nz, unit_peak_ch0, unit_peak_t,
                            vernier, ev_start, ev_cnt, dz_g, w_scratch, patch_scratch, &mc, &total_macs
                        );
                    } else {
                        sc = score_vernier_grid_ex(
                            params, layout, lut_W, lut_peak_ch, unit_peak_t,
                            vernier, ev_start, ev_cnt, gi, patch_scratch, &mc, &total_macs
                        );
                    }
                    if (sc > best_g_obj && mc > 0.66f) {
                        best_g_obj = sc;
                        best_g_mc = mc;
                        best_gi = gi;
                    }
                }

                float new_dz = params->dz_min_um + (float)best_gi * params->dz_step_um;
                int accept_strong = (best_g_mc >= fmaxf(0.76f, cur_mc + 0.06f));
                int accept_recovery = (cur_mc < 0.45f) && (best_g_mc >= 0.67f) && (best_g_mc >= cur_mc + 0.25f);
                if ((accept_strong || accept_recovery) && fabsf(new_dz - dz_est) > 3.0f) {
                    low_conf_streak = 0;
                    vernier_fail_streak = 0;
                    dz_est = new_dz;
                    if (best_gi != cur_gi) {
                        cur_gi = best_gi;
                        refreshes++;
                        if (asic_mode) {
                            if (layout) {
                                eval_catmull_rom_shift_2d_all(templates_0, u_ch_nz, layout, U, C, tw, new_dz, W_cur_buf, dW_cur_buf, pk_cur_buf, cur_u_nz, &total_macs);
                            } else {
                                eval_catmull_rom_shift_all(templates_0, u_lo, u_hi, U, C, tw, params->pitch_um, new_dz, W_cur_buf, dW_cur_buf, pk_cur_buf, cur_u_nz, &total_macs);
                            }
                        }
                    }
                    W_cur = asic_mode ? W_cur_buf : (lut_W + (size_t)cur_gi * g_stride);
                    pk_cur = asic_mode ? pk_cur_buf : (lut_peak_ch + (size_t)cur_gi * (size_t)U);
                    n_loc = get_patch_channels_c(params, layout, ch_peak, patch_scratch, &patch_chs);
                    score_local_patch_ex_c(
                        params, layout, amp_min, amp_max, W_cur, pk_cur, unit_peak_t, resid,
                        (int64_t)win_lo, win_len, ch_peak, t_rel, patch_chs, n_loc,
                        last_unit_t, refract,
                        &best_u, &best_obj, &best_tau, &best_amp, &best_corr, &total_macs
                    );
                } else if (trigger_loss) {
                    /* Event-based streak backoff (2 -> 1 -> 2 -> 8 bursts): zero wall-clock blind spot
                     * on genuine step jumps, while cutting unmodeled biological MUA sweeps by 8x. */
                    low_conf_streak = 0;
                    if (vernier_fail_streak < 10) vernier_fail_streak++;
                }
            }

            if (best_u == -1 || best_obj <= 0.0) {
                if (++unmatched_skips > 4) break;
                int32_t m0 = (t_rel - 6 > hw) ? (t_rel - 6) : hw;
                int32_t m1 = (t_rel + 7 < win_len - hw) ? (t_rel + 7) : (win_len - hw);
                for (int32_t kl = 0; kl < n_loc; ++kl) {
                    int32_t cm = patch_chs[kl];
                    float *r_pk = resid + (size_t)cm * (size_t)win_len;
                    for (int32_t tm = m0; tm < m1; ++tm) r_pk[tm] = 0.0f;
                    update_ch_peak_c(resid, win_len, hw, 0.90f * ch_thr[cm], cm, &ch_pk_val[cm], &ch_pk_t[cm]);
                }
                continue;
            }

            low_conf_streak = 0;
            if (best_corr >= 0.80 && vernier_fail_streak > 0) vernier_fail_streak--;
            int32_t global_t = win_lo + best_tau;
            if (n_det < max_spikes) {
                out_times[n_det] = global_t;
                out_units[n_det] = best_u;
            }
            n_det++;
            last_unit_t[best_u] = (int64_t)global_t;

            float next_dz = dz_est;
            int32_t next_gi = cur_gi;
            if (params->enable_drift && peel == 0 && best_corr >= 0.72) {
                const float *wu = W_cur + (size_t)best_u * u_stride;
                const float *dwu = asic_mode
                    ? (dW_cur_buf + (size_t)best_u * u_stride)
                    : ((lut_dW + (size_t)cur_gi * g_stride) + (size_t)best_u * u_stride);
                double num = 0.0, den = 1e3;
                for (int32_t kl = 0; kl < n_loc; ++kl) {
                    int32_t c = patch_chs[kl];
                    const float *r_row = resid + (size_t)c * (size_t)win_len + (size_t)(best_tau - hw);
                    const float *w_row = wu + (size_t)c * (size_t)tw;
                    const float *dw_row = dwu + (size_t)c * (size_t)tw;
                    for (int32_t t = 0; t < tw; ++t) {
                        double err = (double)r_row[t] - best_amp * (double)w_row[t];
                        double adw = best_amp * (double)dw_row[t];
                        num += err * adw;
                        den += adw * adw;
                    }
                }
                total_macs += (int64_t)(2 * n_loc * tw);
                float step_dz = (float)(num / den);
                if (step_dz < -8.0f) step_dz = -8.0f;
                if (step_dz > 8.0f) step_dz = 8.0f;
                next_dz = dz_est + 0.55f * step_dz;
                if (next_dz < -lim_dz) next_dz = -lim_dz;
                if (next_dz > lim_dz) next_dz = lim_dz;
                next_gi = dz_to_grid_idx(params, next_dz);
            }

            const float *wu_peel = W_cur + (size_t)best_u * u_stride;
            const uint8_t *cnz_peel = cur_u_nz ? (cur_u_nz + (size_t)best_u * (size_t)C) : NULL;
            for (int32_t c = 0; c < C; ++c) {
                if (cnz_peel && !cnz_peel[c]) continue;
                float *r_row = resid + (size_t)c * (size_t)win_len + (size_t)(best_tau - hw);
                const float *w_row = wu_peel + (size_t)c * (size_t)tw;
                for (int32_t t = 0; t < tw; ++t) {
                    r_row[t] -= (float)(best_amp * (double)w_row[t]);
                }
                update_ch_peak_c(resid, win_len, hw, 0.90f * ch_thr[c], c, &ch_pk_val[c], &ch_pk_t[c]);
            }
            total_macs += (int64_t)n_loc * (int64_t)tw;

            if (next_dz != dz_est) {
                dz_est = next_dz;
                if (next_gi != cur_gi) {
                    cur_gi = next_gi;
                    refreshes++;
                    if (asic_mode) {
                        float next_dz_b = params->dz_min_um + (float)cur_gi * params->dz_step_um;
                        if (layout) {
                            eval_catmull_rom_shift_2d_all(templates_0, u_ch_nz, layout, U, C, tw, next_dz_b, W_cur_buf, dW_cur_buf, pk_cur_buf, cur_u_nz, &total_macs);
                        } else {
                            eval_catmull_rom_shift_all(templates_0, u_lo, u_hi, U, C, tw, params->pitch_um, next_dz_b, W_cur_buf, dW_cur_buf, pk_cur_buf, cur_u_nz, &total_macs);
                        }
                    }
                }
            }
        }
        {
            float *tmp_p = prev_resid; prev_resid = resid; resid = tmp_p;
            size_t tmp_c = prev_resid_cap; prev_resid_cap = resid_cap; resid_cap = tmp_c;
            prev_win_lo = win_lo;
            prev_win_hi = win_hi;
            prev_win_len = win_len;
        }
    }

    for (int32_t t = last_drift_pos; t < n_samples; ++t) out_drift[t] = dz_est;
    for (int32_t i = 0; i < EPHYS_VERNIER_CAP; ++i) free(vernier[i].resid);
    free(resid);
    free(prev_resid);
    free(ch_thr);
    free(patch_scratch);
    free(active_idx);
    free(last_unit_t);
    free(ch_pk_val);
    free(ch_pk_t);
    free(ch_elig);
    free(W_cur_buf);
    free(dW_cur_buf);
    free(w_scratch);
    free(pk_cur_buf);
    free(u_lo);
    free(u_hi);
    free(u_ch_nz);
    free(cur_u_nz);
    if (layout) internal_layout_free(&lay_storage);

    if (out_refreshes) *out_refreshes = refreshes;
    if (out_macs) *out_macs = total_macs;
    return n_det;
}

/* ============================================================================
 * Stateful True-Streaming C11 Spike Sorter (`O(C * chunk_len)` Memory, Causal)
 * ============================================================================ */

struct EphysSortStream {
    EphysSortParams params;
    int32_t asic_mode;
    float   amp_min;
    float   amp_max;
    int32_t has_layout;
    InternalLayout2D layout;

    float   dz_est;
    int32_t cur_gi;
    int32_t low_conf_streak;
    int32_t vernier_fail_streak;
    int64_t sample_offset;
    int64_t next_scan_global;
    int64_t last_audit_t;
    int64_t *last_unit_t;
    int64_t *mua_suppress_until;

    float  *running_ch_mad;
    float  *ch_thr;
    float  *mad_ring;        /* [C, EPHYS_MAD_RING_CAP] causal ring for tiny (<10ms) DMA frames */
    int32_t mad_ring_len;
    int32_t mad_ring_pos;
    int32_t mad_sub_phase;
    int32_t has_noise_init;
    int32_t has_asic_init;

    VernierEvent vernier[EPHYS_VERNIER_CAP];
    int32_t vernier_len;

    int32_t tail_len;
    int32_t tail_cap;
    float  *tail_buf;

    float   *work_buf;
    int32_t  work_cap;
    float   *resid;
    size_t   resid_cap;
    int32_t *active_idx;
    uint8_t *active_mask;
    int32_t  active_cap;
    float   *noise_buf;
    int32_t  noise_cap;
    int32_t *patch_scratch;
    float   *ch_pk_val;
    int32_t *ch_pk_t;
    uint8_t *ch_elig;
    int32_t  elig_gi;

    /* Overflow spike ring when a chunk emits > caller max_spikes (zero silent drops) */
    int64_t *ov_t;
    int32_t *ov_u;
    int32_t  ov_len;
    int32_t  ov_cap;

    /* Zero-LUT ASIC working buffers (allocated only when asic_mode != 0) */
    float   *W_cur;
    float   *dW_cur;
    float   *w_scratch;
    int32_t *pk_cur;
    int32_t *u_lo;
    int32_t *u_hi;
    uint8_t *u_ch_nz;
    uint8_t *cur_u_nz;
};

EPHYS_API EphysSortStream *ephys_sort_stream_create_ex(
    const EphysSortParams    *params,
    const EphysProbeLayout2D *layout_in,
    int32_t                   asic_mode,
    float                     amp_min,
    float                     amp_max
) {
    if (!params) return NULL;
    if (params->n_units <= 0 || params->n_channels <= 0 || params->tw < 3 || params->n_grid < 1) return NULL;

    EphysSortStream *st = (EphysSortStream *)calloc(1, sizeof(EphysSortStream));
    if (!st) return NULL;
    st->params = *params;
    st->asic_mode = asic_mode ? 1 : 0;
    st->amp_min = (amp_min > 0.0f && amp_min < amp_max) ? amp_min : 0.58f;
    st->amp_max = (amp_max > st->amp_min) ? amp_max : 1.55f;

    int32_t U = params->n_units;
    int32_t C = params->n_channels;
    int32_t tw = params->tw;
    int32_t hw = tw >> 1;
    st->tail_cap = 2 * hw + 8;

    if (layout_in) {
        if (internal_layout_copy(&st->layout, layout_in, C) != 0) {
            ephys_sort_stream_destroy(st);
            return NULL;
        }
        st->has_layout = 1;
    }

    st->last_unit_t = (int64_t *)malloc(sizeof(int64_t) * (size_t)U);
    st->mua_suppress_until = (int64_t *)malloc(sizeof(int64_t) * (size_t)C);
    st->running_ch_mad = (float *)calloc((size_t)C, sizeof(float));
    st->ch_thr = (float *)calloc((size_t)C, sizeof(float));
    st->mad_ring = (float *)calloc((size_t)C * (size_t)EPHYS_MAD_RING_CAP, sizeof(float));
    st->tail_buf = (float *)calloc((size_t)C * (size_t)st->tail_cap, sizeof(float));
    st->patch_scratch = (int32_t *)malloc(sizeof(int32_t) * (size_t)C);
    st->ch_pk_val = (float *)malloc(sizeof(float) * (size_t)C);
    st->ch_pk_t = (int32_t *)malloc(sizeof(int32_t) * (size_t)C);
    st->ch_elig = (uint8_t *)malloc((size_t)C);
    if (!st->last_unit_t || !st->mua_suppress_until || !st->running_ch_mad || !st->ch_thr || !st->mad_ring || !st->tail_buf ||
        !st->patch_scratch || !st->ch_pk_val || !st->ch_pk_t || !st->ch_elig) {
        ephys_sort_stream_destroy(st);
        return NULL;
    }

    if (st->asic_mode) {
        size_t g_stride = (size_t)U * (size_t)C * (size_t)tw;
        st->W_cur = (float *)malloc(sizeof(float) * g_stride);
        st->dW_cur = (float *)malloc(sizeof(float) * g_stride);
        st->w_scratch = (float *)malloc(sizeof(float) * (size_t)C * (size_t)tw);
        st->pk_cur = (int32_t *)malloc(sizeof(int32_t) * (size_t)U);
        st->u_lo = (int32_t *)malloc(sizeof(int32_t) * (size_t)U);
        st->u_hi = (int32_t *)malloc(sizeof(int32_t) * (size_t)U);
        st->u_ch_nz = (uint8_t *)malloc((size_t)U * (size_t)C);
        st->cur_u_nz = (uint8_t *)malloc((size_t)U * (size_t)C);
        if (!st->W_cur || !st->dW_cur || !st->w_scratch || !st->pk_cur || !st->u_lo || !st->u_hi || !st->u_ch_nz || !st->cur_u_nz) {
            ephys_sort_stream_destroy(st);
            return NULL;
        }
    }

    ephys_sort_stream_reset(st);
    return st;
}

EPHYS_API EphysSortStream *ephys_sort_stream_create(
    const EphysSortParams *params,
    int32_t asic_mode,
    float amp_min,
    float amp_max
) {
    return ephys_sort_stream_create_ex(params, NULL, asic_mode, amp_min, amp_max);
}

EPHYS_API void ephys_sort_stream_reset(EphysSortStream *stream) {
    if (!stream) return;
    stream->dz_est = 0.0f;
    stream->cur_gi = dz_to_grid_idx(&stream->params, 0.0f);
    stream->low_conf_streak = 0;
    stream->vernier_fail_streak = 0;
    stream->sample_offset = 0;
    stream->next_scan_global = (int64_t)(stream->params.tw >> 1);
    stream->last_audit_t = 0;
    if (stream->running_ch_mad) memset(stream->running_ch_mad, 0, sizeof(float) * (size_t)stream->params.n_channels);
    if (stream->ch_thr) memset(stream->ch_thr, 0, sizeof(float) * (size_t)stream->params.n_channels);
    if (stream->mad_ring) memset(stream->mad_ring, 0, sizeof(float) * (size_t)stream->params.n_channels * (size_t)EPHYS_MAD_RING_CAP);
    stream->mad_ring_len = 0;
    stream->mad_ring_pos = 0;
    stream->mad_sub_phase = 0;
    stream->has_noise_init = 0;
    stream->has_asic_init = 0;
    stream->elig_gi = -1;
    stream->vernier_len = 0;
    stream->tail_len = 0;
    stream->ov_len = 0;
    for (int32_t u = 0; u < stream->params.n_units; ++u) {
        stream->last_unit_t[u] = -100000;
    }
    if (stream->mua_suppress_until) {
        for (int32_t c = 0; c < stream->params.n_channels; ++c) {
            stream->mua_suppress_until[c] = -100000;
        }
    }
}

EPHYS_API void ephys_sort_stream_destroy(EphysSortStream *stream) {
    if (!stream) return;
    for (int32_t i = 0; i < EPHYS_VERNIER_CAP; ++i) free(stream->vernier[i].resid);
    if (stream->has_layout) internal_layout_free(&stream->layout);
    free(stream->last_unit_t);
    free(stream->mua_suppress_until);
    free(stream->running_ch_mad);
    free(stream->ch_thr);
    free(stream->mad_ring);
    free(stream->tail_buf);
    free(stream->work_buf);
    free(stream->resid);
    free(stream->active_idx);
    free(stream->active_mask);
    free(stream->noise_buf);
    free(stream->patch_scratch);
    free(stream->ch_pk_val);
    free(stream->ch_pk_t);
    free(stream->ch_elig);
    free(stream->ov_t);
    free(stream->ov_u);
    free(stream->W_cur);
    free(stream->dW_cur);
    free(stream->w_scratch);
    free(stream->pk_cur);
    free(stream->u_lo);
    free(stream->u_hi);
    free(stream->u_ch_nz);
    free(stream->cur_u_nz);
    free(stream);
}

static int32_t sort_stream_chunk_impl(
    EphysSortStream *st,
    const float   *lut_W,
    const float   *lut_dW,
    const int32_t *lut_peak_ch,
    const float   *templates_0,
    const int32_t *unit_peak_ch0,
    const int32_t *unit_peak_t,
    const float   *chunk,
    int32_t        n_chunk,
    int32_t       *out_times_i32,
    int64_t       *out_times_i64,
    int32_t       *out_units,
    int32_t        max_spikes,
    float         *out_drift,
    int32_t       *out_refreshes,
    int64_t       *out_macs
) {
    if (!st || !unit_peak_t || (!chunk && n_chunk > 0) || (!out_times_i32 && !out_times_i64) ||
        !out_units || (!out_drift && n_chunk > 0) || n_chunk < 0 || max_spikes < 0) {
        return -1;
    }
    if (n_chunk == 0) {
        st->ov_len = 0;
        if (out_refreshes) *out_refreshes = 0;
        if (out_macs) *out_macs = 0;
        return 0;
    }
    const EphysSortParams *p = &st->params;
    const InternalLayout2D *layout = st->has_layout ? &st->layout : NULL;
    int32_t U = p->n_units;
    int32_t C = p->n_channels;
    int32_t tw = p->tw;
    int32_t hw = tw >> 1;
    size_t u_stride = (size_t)C * (size_t)tw;
    size_t g_stride = (size_t)U * u_stride;

    int32_t work_len = st->tail_len + n_chunk;
    if (work_len > st->work_cap) {
        int32_t new_cap = work_len * 2;
        float *nb = (float *)realloc(st->work_buf, sizeof(float) * (size_t)C * (size_t)new_cap);
        if (!nb) return -3;
        st->work_buf = nb;
        st->work_cap = new_cap;
    }
    if (work_len > st->active_cap) {
        int32_t new_cap = work_len * 2;
        int32_t *nb = (int32_t *)realloc(st->active_idx, sizeof(int32_t) * (size_t)new_cap);
        uint8_t *nm = (uint8_t *)realloc(st->active_mask, (size_t)new_cap);
        if (!nb || !nm) {
            if (nb) st->active_idx = nb;
            if (nm) st->active_mask = nm;
            return -3;
        }
        st->active_idx = nb;
        st->active_mask = nm;
        st->active_cap = new_cap;
    }

    /* Assemble [peeled_prev_tail | sanitized chunk] in O(C * n_chunk) memory */
    for (int32_t c = 0; c < C; ++c) {
        float *dst = st->work_buf + (size_t)c * (size_t)work_len;
        if (st->tail_len > 0) {
            memcpy(dst, st->tail_buf + (size_t)c * (size_t)st->tail_cap, sizeof(float) * (size_t)st->tail_len);
        }
        const float *src = chunk + (size_t)c * (size_t)n_chunk;
        for (int32_t t = 0; t < n_chunk; ++t) {
            float v = src[t];
            dst[st->tail_len + t] = isfinite(v) ? v : 0.0f;
        }
    }

    /* Strictly causal per-channel running MAD noise estimate with ring buffer for tiny (<10ms)
     * closed-loop DMA frames & physical-time EMA decay (immune to 1-sample spike blinding!). */
    int32_t n_sub_t = (n_chunk + 9) / 10;
    int32_t need_noise = (n_sub_t > EPHYS_MAD_RING_CAP) ? n_sub_t : EPHYS_MAD_RING_CAP;
    if (need_noise > st->noise_cap) {
        int32_t new_cap = need_noise * 2;
        float *nb = (float *)realloc(st->noise_buf, sizeof(float) * (size_t)new_cap);
        if (!nb) return -3;
        st->noise_buf = nb;
        st->noise_cap = new_cap;
    }
    float ema_alpha = 1.0f - expf(-(float)n_chunk / fmaxf(1.0f, 0.65f * p->fs_hz));
    if (ema_alpha < 0.002f) ema_alpha = 0.002f;
    if (ema_alpha > 0.35f) ema_alpha = 0.35f;

    if (n_chunk >= 300) {
        int32_t new_pos = st->mad_ring_pos;
        int32_t new_len = st->mad_ring_len;
        for (int32_t c = 0; c < C; ++c) {
            const float *src = st->work_buf + (size_t)c * (size_t)work_len + (size_t)st->tail_len;
            int32_t ni = 0;
            for (int32_t t = 0; t < n_chunk; t += 10) {
                st->noise_buf[ni++] = fabsf(src[t]);
            }
            float *ring_c = st->mad_ring + (size_t)c * (size_t)EPHYS_MAD_RING_CAP;
            int32_t rpos = st->mad_ring_pos;
            int32_t rlen = st->mad_ring_len;
            int32_t start_k = (ni > EPHYS_MAD_RING_CAP) ? (ni - EPHYS_MAD_RING_CAP) : 0;
            for (int32_t k = start_k; k < ni; ++k) {
                ring_c[rpos] = st->noise_buf[k];
                rpos = (rpos + 1) % EPHYS_MAD_RING_CAP;
                if (rlen < EPHYS_MAD_RING_CAP) rlen++;
            }
            if (c == 0) {
                new_pos = rpos;
                new_len = rlen;
            }
            float cm = (ni > 0) ? median_f(st->noise_buf, ni) : 0.0f;
            if (!st->has_noise_init) {
                st->running_ch_mad[c] = cm;
            } else {
                st->running_ch_mad[c] = (1.0f - ema_alpha) * st->running_ch_mad[c] + ema_alpha * cm;
            }
            st->ch_thr[c] = fmaxf(p->detect_thresh_uv, 4.3f * st->running_ch_mad[c] * 1.4826f);
        }
        st->mad_ring_pos = new_pos;
        st->mad_ring_len = new_len;
        st->mad_sub_phase = (st->mad_sub_phase + n_chunk) % 10;
    } else {
        int32_t cold_fill = (st->mad_ring_len < 16);
        int32_t t0_sub = (st->mad_sub_phase == 0) ? 0 : (10 - st->mad_sub_phase);
        int32_t new_pos = st->mad_ring_pos;
        int32_t new_len = st->mad_ring_len;
        for (int32_t c = 0; c < C; ++c) {
            const float *src = st->work_buf + (size_t)c * (size_t)work_len + (size_t)st->tail_len;
            float *ring_c = st->mad_ring + (size_t)c * (size_t)EPHYS_MAD_RING_CAP;
            int32_t rpos = st->mad_ring_pos;
            int32_t rlen = st->mad_ring_len;
            if (cold_fill) {
                for (int32_t t = 0; t < n_chunk; ++t) {
                    ring_c[rpos] = fabsf(src[t]);
                    rpos = (rpos + 1) % EPHYS_MAD_RING_CAP;
                    if (rlen < EPHYS_MAD_RING_CAP) rlen++;
                }
            } else {
                for (int32_t t = t0_sub; t < n_chunk; t += 10) {
                    ring_c[rpos] = fabsf(src[t]);
                    rpos = (rpos + 1) % EPHYS_MAD_RING_CAP;
                    if (rlen < EPHYS_MAD_RING_CAP) rlen++;
                }
            }
            if (c == 0) {
                new_pos = rpos;
                new_len = rlen;
            }
            memcpy(st->noise_buf, ring_c, sizeof(float) * (size_t)rlen);
            float cm = (rlen > 0) ? median_f(st->noise_buf, rlen) : 0.0f;
            if (!st->has_noise_init) {
                st->running_ch_mad[c] = cm;
            } else {
                st->running_ch_mad[c] = (1.0f - ema_alpha) * st->running_ch_mad[c] + ema_alpha * cm;
            }
            st->ch_thr[c] = fmaxf(p->detect_thresh_uv, 4.3f * st->running_ch_mad[c] * 1.4826f);
        }
        st->mad_ring_pos = new_pos;
        st->mad_ring_len = new_len;
        st->mad_sub_phase = (st->mad_sub_phase + n_chunk) % 10;
    }
    st->has_noise_init = 1;

    int32_t refreshes = 0;
    int64_t total_macs = 0;
    if (st->asic_mode && !st->has_asic_init) {
        compute_unit_support_bounds(templates_0, U, C, tw, st->u_lo, st->u_hi);
        compute_unit_ch_nonzero(templates_0, U, C, tw, st->u_ch_nz);
        float cur_dz_b = p->dz_min_um + (float)st->cur_gi * p->dz_step_um;
        if (layout) {
            eval_catmull_rom_shift_2d_all(
                templates_0, st->u_ch_nz, layout, U, C, tw, cur_dz_b,
                st->W_cur, st->dW_cur, st->pk_cur, st->cur_u_nz, &total_macs
            );
        } else {
            eval_catmull_rom_shift_all(
                templates_0, st->u_lo, st->u_hi, U, C, tw, p->pitch_um, cur_dz_b,
                st->W_cur, st->dW_cur, st->pk_cur, st->cur_u_nz, &total_macs
            );
        }
        st->has_asic_init = 1;
        st->elig_gi = -1;
        refreshes = 1;
    }

    int64_t work_origin = st->sample_offset - (int64_t)st->tail_len;
    int64_t scan_lo_64 = st->next_scan_global - work_origin;
    int32_t min_scan_t = (scan_lo_64 > (int64_t)hw) ? (int32_t)scan_lo_64 : hw;
    int32_t max_scan_t = work_len - hw;

    int32_t n_act = 0;
    int32_t wake_owned_only = (!p->enable_drift && ((layout && layout->owned_mask) || p->owned_ch_lo >= 0));
    if (min_scan_t < max_scan_t) {
        memset(st->active_mask, 0, (size_t)work_len);
        for (int32_t c = 0; c < C; ++c) {
            if (wake_owned_only && !is_owned_channel_c(p, layout, c)) continue;
            const float *wb_c = st->work_buf + (size_t)c * (size_t)work_len;
            float thr_c = st->ch_thr[c];
            int64_t sup_rel_64 = st->mua_suppress_until[c] - work_origin;
            int32_t c_start_t = (sup_rel_64 > (int64_t)min_scan_t) ? (int32_t)sup_rel_64 : min_scan_t;
            for (int32_t t = c_start_t; t < max_scan_t; ++t) {
                if (fabsf(wb_c[t]) >= thr_c) st->active_mask[t] = 1;
            }
        }
        for (int32_t t = min_scan_t; t < max_scan_t; ++t) {
            if (st->active_mask[t]) st->active_idx[n_act++] = t;
        }
    }

    int32_t refract = (int32_t)lroundf(0.0020f * p->fs_hz);
    int32_t audit_interval = (int32_t)lroundf(0.20f * p->fs_hz);
    int32_t idle_gap = compute_burst_idle_gap(p->fs_hz);
    int32_t coarse_step = (int32_t)lroundf(4.0f / p->dz_step_um);
    if (coarse_step < 1) coarse_step = 1;

    float y_span = (float)C * p->pitch_um;
    if (layout) {
        float y_min = layout->ch_y_um[0], y_max = layout->ch_y_um[0];
        for (int32_t c = 1; c < C; ++c) {
            if (layout->ch_y_um[c] < y_min) y_min = layout->ch_y_um[c];
            if (layout->ch_y_um[c] > y_max) y_max = layout->ch_y_um[c];
        }
        y_span = fmaxf(p->pitch_um, (y_max - y_min) + p->pitch_um);
    }
    float lim_dz = fminf(p->max_drift_um, fmaxf(60.0f, 0.45f * y_span));

    int32_t last_drift_chunk_pos = 0;
    int32_t n_det = 0;
    int32_t max_burst_span = compute_max_burst_span(p->fs_hz, tw);
    st->ov_len = 0;

    int32_t pos = 0;
    while (pos < n_act) {
        int32_t t_start = st->active_idx[pos];
        int32_t t_end = t_start;
        while (pos + 1 < n_act && st->active_idx[pos + 1] - t_end <= idle_gap &&
               st->active_idx[pos + 1] - t_start <= max_burst_span) {
            pos++;
            t_end = st->active_idx[pos];
        }
        pos++;

        int32_t win_lo = (t_start - hw - 6 > 0) ? (t_start - hw - 6) : 0;
        int32_t win_hi = (t_end + hw + 6 < work_len) ? (t_end + hw + 6) : work_len;
        int32_t win_len = win_hi - win_lo;
        if (win_len < tw) continue;

        int32_t chunk_hi = win_hi - st->tail_len;
        if (chunk_hi > n_chunk) chunk_hi = n_chunk;
        if (chunk_hi > last_drift_chunk_pos) {
            for (int32_t t = last_drift_chunk_pos; t < chunk_hi; ++t) out_drift[t] = st->dz_est;
            last_drift_chunk_pos = chunk_hi;
        }

        size_t need_len = (size_t)C * (size_t)win_len;
        if (need_len > st->resid_cap) {
            size_t new_cap = need_len * 2;
            float *nb = (float *)realloc(st->resid, sizeof(float) * new_cap);
            if (!nb) break;
            st->resid = nb;
            st->resid_cap = new_cap;
        }
        for (int32_t c = 0; c < C; ++c) {
            memcpy(
                st->resid + (size_t)c * (size_t)win_len,
                st->work_buf + (size_t)c * (size_t)work_len + (size_t)win_lo,
                sizeof(float) * (size_t)win_len
            );
        }

        int64_t win_lo_global = work_origin + (int64_t)win_lo;
        int32_t t_pick_lo = (min_scan_t - win_lo > hw) ? (min_scan_t - win_lo) : hw;
        int32_t t_pick_hi = win_len - hw;
        if (t_pick_lo >= t_pick_hi) continue;
        int32_t max_iter = compute_eff_max_peels(p, win_len);
        int32_t unmatched_skips = 0;
        for (int32_t c = 0; c < C; ++c) {
            int64_t sup_local = st->mua_suppress_until[c] - win_lo_global;
            int32_t c_lo_pick = (sup_local > (int64_t)t_pick_lo) ? (int32_t)sup_local : t_pick_lo;
            if (c_lo_pick < t_pick_hi) {
                update_ch_peak_range_c(st->resid, win_len, c_lo_pick, t_pick_hi, 0.90f * st->ch_thr[c], c, &st->ch_pk_val[c], &st->ch_pk_t[c]);
            } else {
                st->ch_pk_val[c] = -1.0f;
                st->ch_pk_t[c] = t_pick_lo;
            }
        }
        for (int32_t peel = 0; peel < max_iter; ++peel) {
            const float *W_cur = st->asic_mode ? st->W_cur : (lut_W + (size_t)st->cur_gi * g_stride);
            const int32_t *pk_cur = st->asic_mode ? st->pk_cur : (lut_peak_ch + (size_t)st->cur_gi * (size_t)U);
            if (st->elig_gi != st->cur_gi) {
                compute_ch_elig_c(p, layout, pk_cur, U, st->ch_elig);
                st->elig_gi = st->cur_gi;
            }
            float peak_val = -1.0f;
            int32_t ch_peak = 0;
            int32_t t_rel = hw;
            for (int32_t c = 0; c < C; ++c) {
                if (!st->ch_elig[c]) continue;
                float cv = st->ch_pk_val[c];
                if (cv > peak_val) { peak_val = cv; ch_peak = c; t_rel = st->ch_pk_t[c]; }
            }
            if (peak_val < 0.0f) break;

            const int32_t *patch_chs = NULL;
            int32_t n_loc = get_patch_channels_c(p, layout, ch_peak, st->patch_scratch, &patch_chs);
            if (is_pad_tail_ex_c(p, layout, st->resid, win_len, ch_peak, t_rel, patch_chs, n_loc, peak_val)) {
                int32_t z_lo = (t_rel - 4 > t_pick_lo) ? (t_rel - 4) : t_pick_lo;
                int32_t z_hi = (t_rel + 5 < t_pick_hi) ? (t_rel + 5) : t_pick_hi;
                float *r_row = st->resid + (size_t)ch_peak * (size_t)win_len;
                for (int32_t zt = z_lo; zt < z_hi; ++zt) r_row[zt] = 0.0f;
                int64_t sup_l = st->mua_suppress_until[ch_peak] - win_lo_global;
                int32_t clp = (sup_l > (int64_t)t_pick_lo) ? (int32_t)sup_l : t_pick_lo;
                if (clp < t_pick_hi) {
                    update_ch_peak_range_c(st->resid, win_len, clp, t_pick_hi, 0.90f * st->ch_thr[ch_peak], ch_peak, &st->ch_pk_val[ch_peak], &st->ch_pk_t[ch_peak]);
                } else {
                    st->ch_pk_val[ch_peak] = -1.0f;
                    st->ch_pk_t[ch_peak] = t_pick_lo;
                }
                continue;
            }

            int32_t best_u = -1;
            double best_obj = 0.0;
            int32_t best_tau = t_rel;
            double best_amp = 1.0;
            double best_corr = 0.0;

            score_local_patch_ex_c(
                p, layout, st->amp_min, st->amp_max, W_cur, pk_cur, unit_peak_t, st->resid,
                win_lo_global, win_len, ch_peak, t_rel, patch_chs, n_loc,
                st->last_unit_t, refract,
                &best_u, &best_obj, &best_tau, &best_amp, &best_corr, &total_macs
            );
            if (best_u == -1) {
                int32_t t_opp = find_opp_sign_peak_c(
                    st->resid + (size_t)ch_peak * (size_t)win_len, win_len, hw, t_rel, st->ch_thr[ch_peak]
                );
                if (t_opp >= 0) {
                    score_local_patch_ex_c(
                        p, layout, st->amp_min, st->amp_max, W_cur, pk_cur, unit_peak_t, st->resid,
                        win_lo_global, win_len, ch_peak, t_opp, patch_chs, n_loc,
                        st->last_unit_t, refract,
                        &best_u, &best_obj, &best_tau, &best_amp, &best_corr, &total_macs
                    );
                    if (best_u != -1) t_rel = t_opp;
                }
            }

            int32_t in_owned = is_owned_channel_c(p, layout, ch_peak);
            if (peel == 0 && in_owned) {
                VernierEvent recycled;
                if (st->vernier_len == EPHYS_VERNIER_CAP) {
                    recycled = st->vernier[0];
                    memmove(&st->vernier[0], &st->vernier[1], sizeof(VernierEvent) * (EPHYS_VERNIER_CAP - 1));
                    st->vernier_len--;
                    st->vernier[st->vernier_len] = recycled;
                }
                VernierEvent *slot = &st->vernier[st->vernier_len];
                if (need_len > (size_t)slot->cap) {
                    int32_t new_cap = (int32_t)(need_len * 2);
                    float *nb = (float *)realloc(slot->resid, sizeof(float) * (size_t)new_cap);
                    if (nb) { slot->resid = nb; slot->cap = new_cap; }
                }
                if (slot->resid && (size_t)slot->cap >= need_len) {
                    memcpy(slot->resid, st->resid, sizeof(float) * need_len);
                    slot->win_len = win_len;
                    slot->t_rel = t_rel;
                    slot->ch_pk = ch_peak;
                    st->vernier_len++;
                }
            }

            int32_t need_periodic = p->enable_drift && peel == 0 && in_owned &&
                st->vernier_len >= 4 && (win_lo_global - st->last_audit_t >= (int64_t)audit_interval);
            int32_t need_loss = p->enable_drift && peel == 0 && in_owned &&
                (best_u == -1 || best_corr < 0.78);
            if (need_loss) st->low_conf_streak++;
            int32_t need_streak = (st->vernier_fail_streak == 0) ? 2 :
                ((st->vernier_fail_streak == 1) ? 1 : ((st->vernier_fail_streak == 2) ? 2 : 8));
            int32_t trigger_loss = (st->low_conf_streak >= need_streak && st->vernier_len >= 2);

            if (p->enable_drift && peel == 0 && (trigger_loss || need_periodic)) {
                if (need_periodic) st->last_audit_t = win_lo_global;
                int32_t ev_start = (trigger_loss && !need_periodic && st->vernier_len > 3)
                    ? (st->vernier_len - 3) : 0;
                int32_t ev_cnt = st->vernier_len - ev_start;

                float cur_mc = 0.0f;
                if (st->asic_mode) {
                    float cur_dz_b = p->dz_min_um + (float)st->cur_gi * p->dz_step_um;
                    score_vernier_asic_ex(
                        p, layout, templates_0, st->u_lo, st->u_hi, st->u_ch_nz, unit_peak_ch0, unit_peak_t,
                        st->vernier, ev_start, ev_cnt, cur_dz_b, st->w_scratch, st->patch_scratch, &cur_mc, &total_macs
                    );
                } else {
                    score_vernier_grid_ex(
                        p, layout, lut_W, lut_peak_ch, unit_peak_t, st->vernier, ev_start, ev_cnt,
                        st->cur_gi, st->patch_scratch, &cur_mc, &total_macs
                    );
                }

                float best_g_obj = -1e30f;
                float best_g_mc = 0.0f;
                int32_t best_gi = st->cur_gi;
                for (int32_t gi = 0; gi < p->n_grid; gi += coarse_step) {
                    float mc = 0.0f;
                    float sc;
                    if (st->asic_mode) {
                        float dz_g = p->dz_min_um + (float)gi * p->dz_step_um;
                        sc = score_vernier_asic_ex(
                            p, layout, templates_0, st->u_lo, st->u_hi, st->u_ch_nz, unit_peak_ch0, unit_peak_t,
                            st->vernier, ev_start, ev_cnt, dz_g, st->w_scratch, st->patch_scratch, &mc, &total_macs
                        );
                    } else {
                        sc = score_vernier_grid_ex(
                            p, layout, lut_W, lut_peak_ch, unit_peak_t, st->vernier, ev_start, ev_cnt,
                            gi, st->patch_scratch, &mc, &total_macs
                        );
                    }
                    if (sc > best_g_obj && mc > 0.66f) {
                        best_g_obj = sc;
                        best_g_mc = mc;
                        best_gi = gi;
                    }
                }

                float new_dz = p->dz_min_um + (float)best_gi * p->dz_step_um;
                int accept_strong = (best_g_mc >= fmaxf(0.76f, cur_mc + 0.06f));
                int accept_recovery = (cur_mc < 0.45f) && (best_g_mc >= 0.67f) && (best_g_mc >= cur_mc + 0.25f);
                if ((accept_strong || accept_recovery) && fabsf(new_dz - st->dz_est) > 3.0f) {
                    st->low_conf_streak = 0;
                    st->vernier_fail_streak = 0;
                    st->dz_est = new_dz;
                    if (best_gi != st->cur_gi) {
                        st->cur_gi = best_gi;
                        refreshes++;
                        if (st->asic_mode) {
                            if (layout) {
                                eval_catmull_rom_shift_2d_all(
                                    templates_0, st->u_ch_nz, layout, U, C, tw, new_dz,
                                    st->W_cur, st->dW_cur, st->pk_cur, st->cur_u_nz, &total_macs
                                );
                            } else {
                                eval_catmull_rom_shift_all(
                                    templates_0, st->u_lo, st->u_hi, U, C, tw, p->pitch_um, new_dz,
                                    st->W_cur, st->dW_cur, st->pk_cur, st->cur_u_nz, &total_macs
                                );
                            }
                        }
                    }
                    W_cur = st->asic_mode ? st->W_cur : (lut_W + (size_t)st->cur_gi * g_stride);
                    pk_cur = st->asic_mode ? st->pk_cur : (lut_peak_ch + (size_t)st->cur_gi * (size_t)U);
                    n_loc = get_patch_channels_c(p, layout, ch_peak, st->patch_scratch, &patch_chs);
                    score_local_patch_ex_c(
                        p, layout, st->amp_min, st->amp_max, W_cur, pk_cur, unit_peak_t, st->resid,
                        win_lo_global, win_len, ch_peak, t_rel, patch_chs, n_loc,
                        st->last_unit_t, refract,
                        &best_u, &best_obj, &best_tau, &best_amp, &best_corr, &total_macs
                    );
                } else if (trigger_loss) {
                    st->low_conf_streak = 0;
                    if (st->vernier_fail_streak < 10) st->vernier_fail_streak++;
                }
            }

            if (best_u == -1 || best_obj <= 0.0) {
                if (++unmatched_skips > 4) break;
                int32_t m0 = (t_rel - 6 > t_pick_lo) ? (t_rel - 6) : t_pick_lo;
                int32_t m1 = (t_rel + 7 < t_pick_hi) ? (t_rel + 7) : t_pick_hi;
                int64_t sup_end = win_lo_global + (int64_t)(t_rel + 7);
                for (int32_t kl = 0; kl < n_loc; ++kl) {
                    int32_t cm = patch_chs[kl];
                    if (sup_end > st->mua_suppress_until[cm]) st->mua_suppress_until[cm] = sup_end;
                    float *r_pk = st->resid + (size_t)cm * (size_t)win_len;
                    for (int32_t tm = m0; tm < m1; ++tm) r_pk[tm] = 0.0f;
                    int64_t sup_l = st->mua_suppress_until[cm] - win_lo_global;
                    int32_t clp = (sup_l > (int64_t)t_pick_lo) ? (int32_t)sup_l : t_pick_lo;
                    if (clp < t_pick_hi) {
                        update_ch_peak_range_c(st->resid, win_len, clp, t_pick_hi, 0.90f * st->ch_thr[cm], cm, &st->ch_pk_val[cm], &st->ch_pk_t[cm]);
                    } else {
                        st->ch_pk_val[cm] = -1.0f;
                        st->ch_pk_t[cm] = t_pick_lo;
                    }
                }
                continue;
            }

            st->low_conf_streak = 0;
            if (best_corr >= 0.80 && st->vernier_fail_streak > 0) st->vernier_fail_streak--;
            int64_t global_t = win_lo_global + (int64_t)best_tau;
            if (n_det < max_spikes) {
                if (out_times_i64) out_times_i64[n_det] = global_t;
                if (out_times_i32) out_times_i32[n_det] = (int32_t)global_t;
                out_units[n_det] = best_u;
            } else {
                if (st->ov_len >= st->ov_cap) {
                    int32_t new_cap = (st->ov_cap > 0) ? (st->ov_cap * 2) : 256;
                    int64_t *nt = (int64_t *)realloc(st->ov_t, sizeof(int64_t) * (size_t)new_cap);
                    int32_t *nu = (int32_t *)realloc(st->ov_u, sizeof(int32_t) * (size_t)new_cap);
                    if (nt && nu) {
                        st->ov_t = nt;
                        st->ov_u = nu;
                        st->ov_cap = new_cap;
                    } else {
                        if (nt) st->ov_t = nt;
                        if (nu) st->ov_u = nu;
                    }
                }
                if (st->ov_t && st->ov_u && st->ov_len < st->ov_cap) {
                    st->ov_t[st->ov_len] = global_t;
                    st->ov_u[st->ov_len] = best_u;
                    st->ov_len++;
                }
            }
            n_det++;
            st->last_unit_t[best_u] = global_t;

            float next_dz = st->dz_est;
            int32_t next_gi = st->cur_gi;
            if (p->enable_drift && peel == 0 && best_corr >= 0.72) {
                const float *wu = W_cur + (size_t)best_u * u_stride;
                const float *dwu = st->asic_mode
                    ? (st->dW_cur + (size_t)best_u * u_stride)
                    : ((lut_dW + (size_t)st->cur_gi * g_stride) + (size_t)best_u * u_stride);
                double num = 0.0, den = 1e3;
                for (int32_t kl = 0; kl < n_loc; ++kl) {
                    int32_t c = patch_chs[kl];
                    const float *r_row = st->resid + (size_t)c * (size_t)win_len + (size_t)(best_tau - hw);
                    const float *w_row = wu + (size_t)c * (size_t)tw;
                    const float *dw_row = dwu + (size_t)c * (size_t)tw;
                    for (int32_t t = 0; t < tw; ++t) {
                        double err = (double)r_row[t] - best_amp * (double)w_row[t];
                        double adw = best_amp * (double)dw_row[t];
                        num += err * adw;
                        den += adw * adw;
                    }
                }
                total_macs += (int64_t)(2 * n_loc * tw);
                float step_dz = (float)(num / den);
                if (step_dz < -8.0f) step_dz = -8.0f;
                if (step_dz > 8.0f) step_dz = 8.0f;
                next_dz = st->dz_est + 0.55f * step_dz;
                if (next_dz < -lim_dz) next_dz = -lim_dz;
                if (next_dz > lim_dz) next_dz = lim_dz;
                next_gi = dz_to_grid_idx(p, next_dz);
            }

            /* Peel matched template from BOTH resid AND work_buf so tail_buf never leaks unpeeled ghosts! */
            const float *wu_peel = W_cur + (size_t)best_u * u_stride;
            const uint8_t *cnz_peel = st->cur_u_nz ? (st->cur_u_nz + (size_t)best_u * (size_t)C) : NULL;
            int32_t wb_t0 = win_lo + best_tau - hw;
            int32_t peel_wb = (wb_t0 >= 0 && wb_t0 + tw <= work_len);
            for (int32_t c = 0; c < C; ++c) {
                if (cnz_peel && !cnz_peel[c]) continue;
                float *r_row = st->resid + (size_t)c * (size_t)win_len + (size_t)(best_tau - hw);
                float *wb_row = peel_wb ? (st->work_buf + (size_t)c * (size_t)work_len + (size_t)wb_t0) : NULL;
                const float *w_row = wu_peel + (size_t)c * (size_t)tw;
                for (int32_t t = 0; t < tw; ++t) {
                    float sub = (float)(best_amp * (double)w_row[t]);
                    r_row[t] -= sub;
                    if (wb_row) wb_row[t] -= sub;
                }
                int64_t sup_l = st->mua_suppress_until[c] - win_lo_global;
                int32_t clp = (sup_l > (int64_t)t_pick_lo) ? (int32_t)sup_l : t_pick_lo;
                if (clp < t_pick_hi) {
                    update_ch_peak_range_c(st->resid, win_len, clp, t_pick_hi, 0.90f * st->ch_thr[c], c, &st->ch_pk_val[c], &st->ch_pk_t[c]);
                } else {
                    st->ch_pk_val[c] = -1.0f;
                    st->ch_pk_t[c] = t_pick_lo;
                }
            }
            total_macs += (int64_t)n_loc * (int64_t)tw;

            if (next_dz != st->dz_est) {
                st->dz_est = next_dz;
                if (next_gi != st->cur_gi) {
                    st->cur_gi = next_gi;
                    refreshes++;
                    if (st->asic_mode) {
                        float next_dz_b = p->dz_min_um + (float)st->cur_gi * p->dz_step_um;
                        if (layout) {
                            eval_catmull_rom_shift_2d_all(
                                templates_0, st->u_ch_nz, layout, U, C, tw, next_dz_b,
                                st->W_cur, st->dW_cur, st->pk_cur, st->cur_u_nz, &total_macs
                            );
                        } else {
                            eval_catmull_rom_shift_all(
                                templates_0, st->u_lo, st->u_hi, U, C, tw, p->pitch_um, next_dz_b,
                                st->W_cur, st->dW_cur, st->pk_cur, st->cur_u_nz, &total_macs
                            );
                        }
                    }
                }
            }
        }
    }

    for (int32_t t = last_drift_chunk_pos; t < n_chunk; ++t) out_drift[t] = st->dz_est;

    /* Save peeled trailing samples from work_buf for seamless ghost-free overlap into the next chunk */
    int32_t keep_tail = (work_len < st->tail_cap) ? work_len : st->tail_cap;
    for (int32_t c = 0; c < C; ++c) {
        memcpy(
            st->tail_buf + (size_t)c * (size_t)st->tail_cap,
            st->work_buf + (size_t)c * (size_t)work_len + (size_t)(work_len - keep_tail),
            sizeof(float) * (size_t)keep_tail
        );
    }
    if (max_scan_t > min_scan_t) {
        int64_t scanned_end = work_origin + (int64_t)max_scan_t;
        if (scanned_end > st->next_scan_global) st->next_scan_global = scanned_end;
    }

    st->tail_len = keep_tail;
    st->sample_offset += (int64_t)n_chunk;

    if (out_refreshes) *out_refreshes = refreshes;
    if (out_macs) *out_macs = total_macs;
    return n_det;
}

EPHYS_API int32_t ephys_sort_stream_chunk_f32(
    EphysSortStream *stream,
    const float   *lut_W,
    const float   *lut_dW,
    const int32_t *lut_peak_ch,
    const int32_t *unit_peak_t,
    const float   *chunk,
    int32_t        n_chunk,
    int32_t       *out_times,
    int32_t       *out_units,
    int32_t        max_spikes,
    float         *out_drift,
    int32_t       *out_refreshes,
    int64_t       *out_macs
) {
    if (!stream || stream->asic_mode != 0 || !lut_W || !lut_dW || !lut_peak_ch) return -1;
    return sort_stream_chunk_impl(
        stream, lut_W, lut_dW, lut_peak_ch, NULL, NULL, unit_peak_t,
        chunk, n_chunk, out_times, NULL, out_units, max_spikes, out_drift, out_refreshes, out_macs
    );
}

EPHYS_API int32_t ephys_sort_stream_chunk_i64_f32(
    EphysSortStream *stream,
    const float   *lut_W,
    const float   *lut_dW,
    const int32_t *lut_peak_ch,
    const int32_t *unit_peak_t,
    const float   *chunk,
    int32_t        n_chunk,
    int64_t       *out_times,
    int32_t       *out_units,
    int32_t        max_spikes,
    float         *out_drift,
    int32_t       *out_refreshes,
    int64_t       *out_macs
) {
    if (!stream || stream->asic_mode != 0 || !lut_W || !lut_dW || !lut_peak_ch) return -1;
    return sort_stream_chunk_impl(
        stream, lut_W, lut_dW, lut_peak_ch, NULL, NULL, unit_peak_t,
        chunk, n_chunk, NULL, out_times, out_units, max_spikes, out_drift, out_refreshes, out_macs
    );
}

EPHYS_API int32_t ephys_sort_stream_chunk_asic_f32(
    EphysSortStream *stream,
    const float   *templates_0,
    const int32_t *unit_peak_ch0,
    const int32_t *unit_peak_t,
    const float   *chunk,
    int32_t        n_chunk,
    int32_t       *out_times,
    int32_t       *out_units,
    int32_t        max_spikes,
    float         *out_drift,
    int32_t       *out_refreshes,
    int64_t       *out_macs
) {
    if (!stream || stream->asic_mode == 0 || !templates_0 || !unit_peak_ch0) return -1;
    return sort_stream_chunk_impl(
        stream, NULL, NULL, NULL, templates_0, unit_peak_ch0, unit_peak_t,
        chunk, n_chunk, out_times, NULL, out_units, max_spikes, out_drift, out_refreshes, out_macs
    );
}

EPHYS_API int32_t ephys_sort_stream_chunk_asic_i64_f32(
    EphysSortStream *stream,
    const float   *templates_0,
    const int32_t *unit_peak_ch0,
    const int32_t *unit_peak_t,
    const float   *chunk,
    int32_t        n_chunk,
    int64_t       *out_times,
    int32_t       *out_units,
    int32_t        max_spikes,
    float         *out_drift,
    int32_t       *out_refreshes,
    int64_t       *out_macs
) {
    if (!stream || stream->asic_mode == 0 || !templates_0 || !unit_peak_ch0) return -1;
    return sort_stream_chunk_impl(
        stream, NULL, NULL, NULL, templates_0, unit_peak_ch0, unit_peak_t,
        chunk, n_chunk, NULL, out_times, out_units, max_spikes, out_drift, out_refreshes, out_macs
    );
}

EPHYS_API int32_t ephys_sort_stream_drain_overflow_i64(
    EphysSortStream *stream,
    int64_t       *out_times,
    int32_t       *out_units,
    int32_t        max_n
) {
    if (!stream || !out_times || !out_units || max_n < 0) return -1;
    int32_t n_copy = (stream->ov_len < max_n) ? stream->ov_len : max_n;
    if (n_copy > 0) {
        memcpy(out_times, stream->ov_t, sizeof(int64_t) * (size_t)n_copy);
        memcpy(out_units, stream->ov_u, sizeof(int32_t) * (size_t)n_copy);
    }
    if (n_copy < stream->ov_len) {
        int32_t rem = stream->ov_len - n_copy;
        memmove(stream->ov_t, stream->ov_t + n_copy, sizeof(int64_t) * (size_t)rem);
        memmove(stream->ov_u, stream->ov_u + n_copy, sizeof(int32_t) * (size_t)rem);
        stream->ov_len = rem;
    } else {
        stream->ov_len = 0;
    }
    return n_copy;
}
