/*
 * Native C11 Memory-Safety, Boundary & Randomized Fuzz Harness (csrc/test_c11_asan.c)
 *
 * Designed to run under MSVC AddressSanitizer (/fsanitize=address) and GCC/Clang
 * ASan + UBSan (-fsanitize=address,undefined -Werror) to rigorously verify:
 *   - Zero heap/stack buffer overflows or out-of-bounds reads
 *   - Zero memory leaks or use-after-free
 *   - Zero undefined behavior on NaN / Inf / subnormal / extreme inputs
 *   - Exact sign-flip equivariance, pre-blank zeroing, and overflow-safe spike counts
 */

#include "ephys_ops.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0x123456789abcdef0ULL;

static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rand_uniform(float lo, float hi) {
    double u = (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static int assert_fail(const char *msg, int line) {
    fprintf(stderr, "[C11-ASAN FAIL] line %d: %s\n", line, msg);
    return 1;
}

#define CHECK(cond, msg) do { if (!(cond)) return assert_fail((msg), __LINE__); } while (0)

static int test_artifact_boundaries_and_fuzz(void) {
    EphysArtifactParams p;
    ephys_artifact_default_params(&p, 30000.0f);

    /* 1. Invalid argument rejection */
    float dummy[16] = {0};
    CHECK(ephys_artifact_erase_single_f32(NULL, dummy, 16, 4, dummy, NULL) < 0, "NULL params");
    CHECK(ephys_artifact_erase_single_f32(&p, NULL, 16, 4, dummy, NULL) < 0, "NULL input");
    CHECK(ephys_artifact_erase_single_f32(&p, dummy, 16, 4, NULL, NULL) < 0, "NULL output");
    CHECK(ephys_artifact_erase_single_f32(&p, dummy, 0, 0, dummy, NULL) < 0, "n_t == 0");
    CHECK(ephys_artifact_erase_single_f32(&p, dummy, 16, -1, dummy, NULL) < 0, "sat_idx < 0");
    CHECK(ephys_artifact_erase_array_f32(&p, dummy, 0, 16, 4, 0, dummy) < 0, "n_ch == 0");
    {
        EphysArtifactParams bad = p;
        bad.fs_hz = 0.0f;
        CHECK(ephys_artifact_erase_single_f32(&bad, dummy, 16, 4, dummy, NULL) < 0, "fs_hz <= 0");
        bad = p; bad.tau_min_ms = -1.0f;
        CHECK(ephys_artifact_erase_single_f32(&bad, dummy, 16, 4, dummy, NULL) < 0, "tau_min_ms <= 0");
        bad = p; bad.tau_max_ms = 0.05f;
        CHECK(ephys_artifact_erase_single_f32(&bad, dummy, 16, 4, dummy, NULL) < 0, "tau_max_ms < tau_min_ms");
        bad = p; bad.n_outer_peel = 0;
        CHECK(ephys_artifact_erase_single_f32(&bad, dummy, 16, 4, dummy, NULL) < 0, "n_outer_peel < 1");
        bad = p; bad.n_irls_iters = 0;
        CHECK(ephys_artifact_erase_single_f32(&bad, dummy, 16, 4, dummy, NULL) < 0, "n_irls_iters < 1");
        int32_t bad_sat[2] = {4, -1};
        CHECK(ephys_artifact_erase_array_perch_f32(&p, dummy, 2, 8, NULL, 1, dummy) < 0, "NULL sat_perch");
        CHECK(ephys_artifact_erase_array_perch_f32(&p, dummy, 2, 8, bad_sat, 1, dummy) < 0, "neg sat_perch");
    }

    /* 2. Boundary lengths spanning stack (<= 512) and heap (> 512) transitions */
    const int32_t lengths[] = {1, 2, 4, 12, 13, 14, 56, 78, 150, 511, 512, 513, 640, 1024};
    const int n_lens = (int)(sizeof(lengths) / sizeof(lengths[0]));
    for (int li = 0; li < n_lens; ++li) {
        int32_t n_t = lengths[li];
        int32_t sats[4] = {0, (n_t > 22) ? 22 : (n_t / 2), n_t - 1, n_t};
        for (int si = 0; si < 4; ++si) {
            int32_t sat = sats[si];
            float *in_buf = (float *)malloc(sizeof(float) * (size_t)n_t);
            float *out_c = (float *)malloc(sizeof(float) * (size_t)n_t);
            float *out_a = (float *)malloc(sizeof(float) * (size_t)n_t);
            CHECK(in_buf && out_c && out_a, "malloc failed");
            for (int32_t t = 0; t < n_t; ++t) {
                float dt = (float)((t >= sat) ? (t - sat) : 0) / 30.0f;
                in_buf[t] = 850.0f * expf(-dt / 0.35f) - 210.0f * expf(-dt / 2.0f) + rand_uniform(-8.0f, 8.0f);
            }
            if (n_t > sat + 10) {
                in_buf[sat + 3] = NAN;
                in_buf[sat + 7] = INFINITY;
                in_buf[sat + 8] = -INFINITY;
                in_buf[sat + 9] = 1e-40f; /* subnormal */
            }
            int32_t rc = ephys_artifact_erase_single_f32(&p, in_buf, n_t, sat, out_c, out_a);
            CHECK(rc == 0, "erase_single boundary rc != 0");
            for (int32_t t = 0; t < n_t; ++t) {
                CHECK(isfinite(out_c[t]) && isfinite(out_a[t]), "non-finite output on boundary");
                if (t < sat) {
                    CHECK(out_c[t] == 0.0f, "pre-blank sample not zeroed");
                }
            }
            if (n_t > sat + 10) {
                CHECK(out_c[sat + 3] == 0.0f && out_c[sat + 7] == 0.0f && out_c[sat + 8] == 0.0f,
                      "NaN/Inf samples not zeroed in cleaned_out");
            }
            free(in_buf);
            free(out_c);
            free(out_a);
        }
    }

    /* 3. Exact sign-flip equivariance: erase(-x) == -erase(x) */
    {
        int32_t n_t = 150, sat = 22;
        float pos[150], neg[150], c_pos[150], c_neg[150];
        for (int32_t t = 0; t < n_t; ++t) {
            float dt = (t >= sat) ? (float)(t - sat) / 30.0f : 0.0f;
            float v = 900.0f * expf(-dt / 0.32f) - 240.0f * expf(-dt / 2.2f) + rand_uniform(-6.0f, 6.0f);
            if (t >= 45 && t < 55) v -= 160.0f * expf(-0.5f * (float)((t - 50) * (t - 50)) / 4.0f);
            pos[t] = v;
            neg[t] = -v;
        }
        CHECK(ephys_artifact_erase_single_f32(&p, pos, n_t, sat, c_pos, NULL) == 0, "sign pos");
        CHECK(ephys_artifact_erase_single_f32(&p, neg, n_t, sat, c_neg, NULL) == 0, "sign neg");
        for (int32_t t = 0; t < n_t; ++t) {
            CHECK(fabsf(c_pos[t] + c_neg[t]) < 1e-2f, "sign-flip equivariance violated");
        }
    }

    /* 4. Multi-channel array fuzzing (OpenMP + common mode + dead channels + heap L=620) */
    const int32_t ch_cases[] = {1, 2, 7, 16, 48};
    const int32_t t_cases[] = {78, 512, 620};
    for (int ci = 0; ci < 5; ++ci) {
        for (int ti = 0; ti < 3; ++ti) {
            int32_t n_ch = ch_cases[ci];
            int32_t n_t = t_cases[ti];
            int32_t sat = 22;
            size_t tot = (size_t)n_ch * (size_t)n_t;
            float *arr = (float *)malloc(sizeof(float) * tot);
            float *out = (float *)malloc(sizeof(float) * tot);
            CHECK(arr && out, "array malloc failed");
            for (int32_t ch = 0; ch < n_ch; ++ch) {
                for (int32_t t = 0; t < n_t; ++t) {
                    if (ch == n_ch - 1 && n_ch > 1) {
                        arr[(size_t)ch * (size_t)n_t + (size_t)t] = NAN; /* 100% dead channel */
                    } else {
                        float dt = (t >= sat) ? (float)(t - sat) / 30.0f : 0.0f;
                        arr[(size_t)ch * (size_t)n_t + (size_t)t] =
                            1100.0f * expf(-dt / 0.40f) + rand_uniform(-12.0f, 12.0f);
                    }
                }
                if (n_t > 40) arr[(size_t)ch * (size_t)n_t + 35] = INFINITY;
            }
            for (int32_t cm = 0; cm <= 1; ++cm) {
                CHECK(ephys_artifact_erase_array_f32(&p, arr, n_ch, n_t, sat, cm, out) == 0,
                      "erase_array failed");
                for (size_t idx = 0; idx < tot; ++idx) {
                    CHECK(isfinite(out[idx]), "non-finite array output");
                }
                if (n_ch > 1) {
                    for (int32_t t = 0; t < n_t; ++t) {
                        CHECK(out[(size_t)(n_ch - 1) * (size_t)n_t + (size_t)t] == 0.0f,
                              "dead channel not zeroed");
                    }
                }
                if (n_t > 40) {
                    for (int32_t ch = 0; ch < n_ch; ++ch) {
                        CHECK(out[(size_t)ch * (size_t)n_t + 35] == 0.0f,
                              "non-finite sample not zeroed after CM subtraction");
                    }
                }
            }
            free(arr);
            free(out);
        }
    }

    /* 4a. Check fs_hz-scaled default mask_half_samples */
    {
        EphysArtifactParams p20, p60;
        ephys_artifact_default_params(&p20, 20000.0f);
        ephys_artifact_default_params(&p60, 60000.0f);
        CHECK(p20.mask_half_samples == 3, "20 kHz mask_half_samples != 3");
        CHECK(p60.mask_half_samples == 10, "60 kHz mask_half_samples != 10");
    }

    /* 4b. Per-channel staggered desaturation + dead/railed-channel-resilient common-mode removal */
    {
        const int32_t n_ch = 12, n_healthy = 10, n_t = 150;
        size_t tot = (size_t)n_ch * (size_t)n_t;
        float *arr = (float *)malloc(sizeof(float) * tot);
        float *out_12 = (float *)malloc(sizeof(float) * tot);
        float *out_10 = (float *)malloc(sizeof(float) * (size_t)n_healthy * (size_t)n_t);
        int32_t sat_perch[12] = {20, 22, 24, 21, 23, 25, 22, 22, 26, 20, 150, 22}; /* ch 10 railed, ch 11 dead */
        CHECK(arr && out_12 && out_10, "perch malloc failed");
        for (int32_t ch = 0; ch < n_ch; ++ch) {
            for (int32_t t = 0; t < n_t; ++t) {
                if (ch == 11) {
                    arr[(size_t)ch * (size_t)n_t + (size_t)t] = NAN;
                } else if (ch == 10) {
                    arr[(size_t)ch * (size_t)n_t + (size_t)t] = 5000.0f;
                } else {
                    float dt = (t >= sat_perch[ch]) ? (float)(t - sat_perch[ch]) / 30.0f : 0.0f;
                    /* Common fractional CPE residual + Warburg decay */
                    float cm_tail = (t >= 26) ? 160.0f * powf((float)(t - 25) / 30.0f + 0.15f, -0.55f) : 0.0f;
                    arr[(size_t)ch * (size_t)n_t + (size_t)t] =
                        900.0f * expf(-dt / 0.38f) + cm_tail + rand_uniform(-6.0f, 6.0f);
                }
            }
        }
        CHECK(ephys_artifact_erase_array_perch_f32(&p, arr, n_ch, n_t, sat_perch, 1, out_12) == 0, "erase_array_perch 12 failed");
        CHECK(ephys_artifact_erase_array_perch_f32(&p, arr, n_healthy, n_t, sat_perch, 1, out_10) == 0, "erase_array_perch 10 failed");
        for (int32_t ch = 0; ch < n_ch; ++ch) {
            for (int32_t t = 0; t < n_t; ++t) {
                float v = out_12[(size_t)ch * (size_t)n_t + (size_t)t];
                CHECK(isfinite(v), "perch non-finite output");
                if (ch == 10 || ch == 11 || t < sat_perch[ch]) {
                    CHECK(v == 0.0f, "perch dead/railed/pre-sat not zeroed");
                } else {
                    /* Adding a railed ch (10) and dead NaN ch (11) must NOT perturb healthy CM output! */
                    float v_ref = out_10[(size_t)ch * (size_t)n_t + (size_t)t];
                    CHECK(fabsf(v - v_ref) < 1e-4f, "dead/railed channel poisoned healthy CM output");
                }
            }
        }
        free(arr);
        free(out_12);
        free(out_10);
    }

    /* 5. Randomized stress fuzz (60 trials across n_modes=1..15) */
    for (int trial = 0; trial < 60; ++trial) {
        EphysArtifactParams fp = p;
        fp.n_modes = 1 + (int32_t)(next_u64() % 15);
        int32_t n_t = 32 + (int32_t)(next_u64() % 640);
        int32_t sat = (int32_t)(next_u64() % (uint64_t)n_t);
        float *tr = (float *)malloc(sizeof(float) * (size_t)n_t);
        float *cl = (float *)malloc(sizeof(float) * (size_t)n_t);
        CHECK(tr && cl, "fuzz malloc failed");
        float scale = powf(10.0f, rand_uniform(-4.0f, 5.0f));
        for (int32_t t = 0; t < n_t; ++t) {
            uint64_t r = next_u64() % 50;
            if (r == 0) tr[t] = NAN;
            else if (r == 1) tr[t] = INFINITY;
            else tr[t] = scale * rand_uniform(-1.0f, 1.0f);
        }
        CHECK(ephys_artifact_erase_single_f32(&fp, tr, n_t, sat, cl, NULL) == 0, "fuzz single");
        for (int32_t t = 0; t < n_t; ++t) CHECK(isfinite(cl[t]), "fuzz single non-finite");
        free(tr);
        free(cl);
    }

    /* Partially-NaN channel exclusion in perch common-mode: 4 healthy + 4 mostly-NaN channels
     * must produce identical common-mode output on healthy channels as 4 healthy channels alone. */
    {
        const int32_t L_p = 78;
        float tr_all[8 * 78], out_all[8 * 78], tr_h[4 * 78], out_h[4 * 78];
        int32_t sat_all[8] = {20, 20, 20, 20, 20, 20, 20, 20};
        for (int32_t c = 0; c < 4; ++c) {
            for (int32_t t = 0; t < L_p; ++t) {
                float v = (t < 20) ? 3500.0f : (800.0f * expf(-(float)(t - 20) / 14.0f) + 25.0f * sinf(0.18f * (float)(t - 20)));
                tr_all[c * L_p + t] = v;
                tr_h[c * L_p + t] = v;
            }
        }
        for (int32_t c = 4; c < 8; ++c) {
            for (int32_t t = 0; t < L_p; ++t) tr_all[c * L_p + t] = (t < 25) ? 0.0f : NAN;
        }
        CHECK(ephys_artifact_erase_array_perch_f32(&p, tr_all, 8, L_p, sat_all, 1, out_all) == 0, "perch NaN CM failed");
        CHECK(ephys_artifact_erase_array_perch_f32(&p, tr_h, 4, L_p, sat_all, 1, out_h) == 0, "perch healthy CM failed");
        float max_diff = 0.0f;
        for (int32_t c = 0; c < 4; ++c) {
            for (int32_t t = 20; t < L_p; ++t) {
                float d = fabsf(out_all[c * L_p + t] - out_h[c * L_p + t]);
                if (d > max_diff) max_diff = d;
            }
        }
        CHECK(max_diff < 1e-4f, "mostly-NaN channels polluted perch spatial common-mode");
    }

    /* 6. Causal sub-ms Warburg RLS eraser (strict causality + NaN safety + zero-malloc) */
    {
        float tr_a[180], tr_b[180], cl_a[180], cl_b[180], art_a[180];
        for (int32_t t = 0; t < 180; ++t) {
            float v = (t < 18) ? 3500.0f : (900.0f * expf(-(float)(t - 18) / 14.0f) - 180.0f * expf(-(float)(t - 18) / 70.0f));
            if (t == 60) v -= 140.0f;
            tr_a[t] = v;
            tr_b[t] = (t >= 110) ? (v + 2500.0f) : v;
        }
        tr_a[90] = NAN;
        tr_b[90] = NAN;
        CHECK(ephys_artifact_erase_rls_f32(&p, tr_a, 180, 18, 10, 1.0f, cl_a, art_a) == 0, "rls_a failed");
        CHECK(ephys_artifact_erase_rls_f32(&p, tr_b, 180, 18, 10, 1.0f, cl_b, NULL) == 0, "rls_b failed");
        for (int32_t t = 0; t < 180; ++t) {
            CHECK(isfinite(cl_a[t]) && isfinite(art_a[t]), "rls non-finite output");
            if (t < 110) {
                CHECK(fabsf(cl_a[t] - cl_b[t]) < 1e-6f, "rls violated strict causality!");
            }
        }
        CHECK(cl_a[60] < -80.0f, "rls failed to preserve spike at t=60");
    }

    printf("[C11-ASAN PASS] Stage 1 artifact erasure boundaries, equivariance & fuzz tests passed.\n");
    return 0;
}

static int test_sorter_boundaries_and_fuzz(void) {
    const int32_t U = 4, C = 16, tw = 31, hw = 15, G = 41, N = 12000;
    size_t u_str = (size_t)C * (size_t)tw;
    size_t g_str = (size_t)U * u_str;

    float *lut_W = (float *)calloc((size_t)G * g_str, sizeof(float));
    float *lut_dW = (float *)calloc((size_t)G * g_str, sizeof(float));
    int32_t *lut_pk = (int32_t *)calloc((size_t)G * (size_t)U, sizeof(int32_t));
    int32_t unit_pt[4] = {15, 15, 15, 15};
    float *rec = (float *)calloc((size_t)C * (size_t)N, sizeof(float));
    float *drift = (float *)malloc(sizeof(float) * (size_t)N);
    CHECK(lut_W && lut_dW && lut_pk && rec && drift, "sort alloc failed");

    const float dz_min = -40.0f, dz_step = 2.0f, pitch = 20.0f;
    const float base_c[4] = {3.0f, 6.0f, 10.0f, 13.0f};
    for (int32_t g = 0; g < G; ++g) {
        float dz = dz_min + (float)g * dz_step;
        for (int32_t u = 0; u < U; ++u) {
            float center = base_c[u] + dz / pitch;
            float best_a = -1.0f;
            int32_t best_c = 0;
            for (int32_t c = 0; c < C; ++c) {
                float dc = (float)c - center;
                float sp = expf(-0.5f * (dc * dc) / 1.44f);
                float dsp_ddz = sp * (dc / (1.44f * pitch));
                for (int32_t t = 0; t < tw; ++t) {
                    float dt = (float)(t - hw);
                    float wf = -180.0f * expf(-0.5f * (dt * dt) / 4.84f)
                             + 60.0f * expf(-0.5f * ((dt - 5.0f) * (dt - 5.0f)) / 12.25f);
                    float wv = sp * wf;
                    lut_W[(size_t)g * g_str + (size_t)u * u_str + (size_t)c * (size_t)tw + (size_t)t] = wv;
                    lut_dW[(size_t)g * g_str + (size_t)u * u_str + (size_t)c * (size_t)tw + (size_t)t] = dsp_ddz * wf;
                    if (fabsf(wv) > best_a) {
                        best_a = fabsf(wv);
                        best_c = c;
                    }
                }
            }
            lut_pk[(size_t)g * (size_t)U + (size_t)u] = best_c;
        }
    }

    /* Populate recording with bursts (forcing > 8 vernier ring wrap-arounds) + drift jump + NaNs */
    for (int32_t c = 0; c < C; ++c) {
        for (int32_t t = 0; t < N; ++t) {
            rec[(size_t)c * (size_t)N + (size_t)t] = rand_uniform(-12.0f, 12.0f);
        }
    }
    for (int32_t ti = 300; ti < N - 300; ti += 350) {
        int32_t u = (ti / 350) % U;
        int32_t gi = (ti < N / 2) ? 20 : 28; /* abrupt +16 um jump at midpoint */
        const float *wu = lut_W + (size_t)gi * g_str + (size_t)u * u_str;
        for (int32_t c = 0; c < C; ++c) {
            for (int32_t t = 0; t < tw; ++t) {
                rec[(size_t)c * (size_t)N + (size_t)(ti - hw + t)] += wu[(size_t)c * (size_t)tw + (size_t)t];
            }
        }
    }
    rec[0] = NAN;
    rec[(size_t)C * (size_t)N - 1] = INFINITY;
    rec[4 * N + 600] = -INFINITY;
    rec[9 * N + 6100] = NAN;

    EphysSortParams sp = {
        U, C, tw, G, dz_min, dz_step, pitch, 30000.0f,
        4, 70.0f, 4, 1, 1, -1, -1, 40.0f
    };

    /* 1. Invalid argument rejection */
    int32_t t_small[4], u_small[4], refs = 0;
    int64_t macs = 0;
    CHECK(ephys_sort_band_f32(NULL, lut_W, lut_dW, lut_pk, unit_pt, rec, N, t_small, u_small, 4, drift, &refs, &macs) < 0, "NULL sort params");
    CHECK(ephys_sort_band_f32(&sp, lut_W, lut_dW, lut_pk, unit_pt, rec, 10, t_small, u_small, 4, drift, &refs, &macs) < 0, "n_samples <= tw");

    /* 2. Exact overflow safety: max_spikes = 0, 1, 3 must NEVER write OOB and must return full count > 20 */
    int32_t full_count = 0;
    const int32_t cap_tests[] = {0, 1, 3};
    for (int ci = 0; ci < 3; ++ci) {
        int32_t cap = cap_tests[ci];
        int32_t *tb = (int32_t *)malloc(sizeof(int32_t) * (size_t)(cap > 0 ? cap : 1));
        int32_t *ub = (int32_t *)malloc(sizeof(int32_t) * (size_t)(cap > 0 ? cap : 1));
        int32_t n_det = ephys_sort_band_f32(&sp, lut_W, lut_dW, lut_pk, unit_pt, rec, N, tb, ub, cap, drift, &refs, &macs);
        CHECK(n_det > 20, "expected >20 spikes in burst test");
        if (ci == 0) full_count = n_det;
        else CHECK(n_det == full_count, "overflow count mismatch across caps");
        free(tb);
        free(ub);
    }

    /* 3. Full capacity run + owned-band slicing + invariant validation */
    int32_t *t_all = (int32_t *)malloc(sizeof(int32_t) * (size_t)full_count);
    int32_t *u_all = (int32_t *)malloc(sizeof(int32_t) * (size_t)full_count);
    int32_t n_det = ephys_sort_band_f32(&sp, lut_W, lut_dW, lut_pk, unit_pt, rec, N, t_all, u_all, full_count, drift, &refs, &macs);
    CHECK(n_det == full_count && macs > 0 && refs >= 1, "full run mismatch");
    for (int32_t i = 0; i < n_det; ++i) {
        CHECK(t_all[i] >= 0 && t_all[i] < N, "spike time OOB");
        CHECK(u_all[i] >= 0 && u_all[i] < U, "spike unit OOB");
    }
    for (int32_t t = 0; t < N; ++t) {
        CHECK(isfinite(drift[t]) && fabsf(drift[t]) <= sp.max_drift_um + 1e-4f, "drift OOB/non-finite");
    }

    /* Owned band slicing [0, 8) and [8, 16) */
    sp.owned_ch_lo = 0;
    sp.owned_ch_hi = 8;
    CHECK(ephys_sort_band_f32(&sp, lut_W, lut_dW, lut_pk, unit_pt, rec, N, t_all, u_all, full_count, drift, &refs, &macs) >= 0, "band 0 failed");
    sp.owned_ch_lo = 8;
    sp.owned_ch_hi = 16;
    CHECK(ephys_sort_band_f32(&sp, lut_W, lut_dW, lut_pk, unit_pt, rec, N, t_all, u_all, full_count, drift, &refs, &macs) >= 0, "band 1 failed");

    /* Pure-noise zero-spike recording */
    memset(rec, 0, sizeof(float) * (size_t)C * (size_t)N);
    sp.owned_ch_lo = -1;
    sp.owned_ch_hi = -1;
    CHECK(ephys_sort_band_f32(&sp, lut_W, lut_dW, lut_pk, unit_pt, rec, N, t_all, u_all, full_count, drift, &refs, &macs) == 0, "zero rec had spikes");

    /* 4. Zero-LUT on-the-fly Catmull-Rom ASIC sorter (ephys_sort_band_asic_f32) ASan stress */
    {
        const float *t0 = lut_W + (size_t)20 * g_str; /* dz = 0.0 um base templates */
        const int32_t *pk0 = lut_pk + (size_t)20 * (size_t)U;
        for (int32_t c = 0; c < C; ++c) {
            for (int32_t t = 0; t < N; ++t) rec[(size_t)c * (size_t)N + (size_t)t] = rand_uniform(-12.0f, 12.0f);
        }
        for (int32_t ti = 300; ti < N - 300; ti += 350) {
            int32_t u = (ti / 350) % U;
            int32_t gi = (ti < N / 2) ? 20 : 28;
            const float *wu = lut_W + (size_t)gi * g_str + (size_t)u * u_str;
            for (int32_t c = 0; c < C; ++c) {
                for (int32_t t = 0; t < tw; ++t) {
                    rec[(size_t)c * (size_t)N + (size_t)(ti - hw + t)] += wu[(size_t)c * (size_t)tw + (size_t)t];
                }
            }
        }
        rec[0] = NAN;
        rec[5 * N + 3000] = INFINITY;

        /* Overflow check cap=2 */
        int32_t n_ov = ephys_sort_band_asic_f32(&sp, t0, pk0, unit_pt, rec, N, t_small, u_small, 2, drift, &refs, &macs);
        CHECK(n_ov > 20, "asic overflow expected >20 spikes");
        int32_t *ta2 = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_ov);
        int32_t *ua2 = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_ov);
        int32_t n_a = ephys_sort_band_asic_f32(&sp, t0, pk0, unit_pt, rec, N, ta2, ua2, n_ov, drift, &refs, &macs);
        CHECK(n_a == n_ov && macs > 0 && refs >= 1, "asic full run mismatch");
        for (int32_t i = 0; i < n_a; ++i) {
            CHECK(ta2[i] >= 0 && ta2[i] < N && ua2[i] >= 0 && ua2[i] < U, "asic spike OOB");
        }
        for (int32_t t = 0; t < N; ++t) {
            CHECK(isfinite(drift[t]) && fabsf(drift[t]) <= sp.max_drift_um + 1e-4f, "asic drift OOB");
        }
        free(ta2);
        free(ua2);
        printf("[C11-ASAN PASS] Stage 2 ASIC zero-LUT Catmull-Rom sorter passed (%d spikes, %lld MACs).\n", n_a, (long long)macs);

        /* 5. Stateful true-streaming C11 API (Finny-LUT & ASIC Zero-LUT across 100 ms chunks) */
        const int32_t chunk_len = 1500;
        float *chunk_buf = (float *)malloc(sizeof(float) * (size_t)C * (size_t)chunk_len);
        float *chunk_drift = (float *)malloc(sizeof(float) * (size_t)chunk_len);
        int32_t *ct = (int32_t *)malloc(sizeof(int32_t) * 512);
        int32_t *cu = (int32_t *)malloc(sizeof(int32_t) * 512);
        CHECK(chunk_buf && chunk_drift && ct && cu, "stream alloc failed");

        for (int32_t asic_m = 0; asic_m <= 1; ++asic_m) {
            EphysSortStream *st = ephys_sort_stream_create(&sp, asic_m, 0.45f, 1.65f);
            CHECK(st != NULL, "stream create failed");
            int32_t tot_stream_sp = 0;
            /* Zero-length empty poll chunk must return 0 cleanly without error or state corruption */
            {
                int32_t n_empty = asic_m
                    ? ephys_sort_stream_chunk_asic_f32(st, t0, pk0, unit_pt, chunk_buf, 0, ct, cu, 512, chunk_drift, &refs, &macs)
                    : ephys_sort_stream_chunk_f32(st, lut_W, lut_dW, lut_pk, unit_pt, chunk_buf, 0, ct, cu, 512, chunk_drift, &refs, &macs);
                CHECK(n_empty == 0 && refs == 0 && macs == 0, "empty chunk stream failed");
            }
            for (int32_t off = 0; off < N; off += chunk_len) {
                int32_t cur_n = (off + chunk_len <= N) ? chunk_len : (N - off);
                for (int32_t c = 0; c < C; ++c) {
                    memcpy(chunk_buf + (size_t)c * (size_t)cur_n, rec + (size_t)c * (size_t)N + (size_t)off, sizeof(float) * (size_t)cur_n);
                }
                int32_t nd = asic_m
                    ? ephys_sort_stream_chunk_asic_f32(st, t0, pk0, unit_pt, chunk_buf, cur_n, ct, cu, 512, chunk_drift, &refs, &macs)
                    : ephys_sort_stream_chunk_f32(st, lut_W, lut_dW, lut_pk, unit_pt, chunk_buf, cur_n, ct, cu, 512, chunk_drift, &refs, &macs);
                CHECK(nd >= 0, "stream chunk failed");
                int32_t lim = (nd < 512) ? nd : 512;
                for (int32_t i = 0; i < lim; ++i) {
                    CHECK(ct[i] >= 0 && ct[i] < N && cu[i] >= 0 && cu[i] < U, "stream spike OOB");
                }
                for (int32_t i = 0; i < cur_n; ++i) {
                    CHECK(isfinite(chunk_drift[i]), "stream drift non-finite");
                }
                tot_stream_sp += nd;
            }
            CHECK(tot_stream_sp > 20, "stream detected too few spikes");
            ephys_sort_stream_reset(st);
            ephys_sort_stream_destroy(st);
        }
        free(chunk_buf);
        free(chunk_drift);
        free(ct);
        free(cu);
        printf("[C11-ASAN PASS] Stage 2 stateful streaming API (Finny-LUT & ASIC) passed.\n");

        /* 5b. Tiny-chunk (< 1 ms DMA frame: 10 & 30 samples) streaming MAD resilience ASan test */
        {
            const int32_t tiny_lens[2] = {10, 30};
            for (int ti_idx = 0; ti_idx < 2; ++ti_idx) {
                int32_t tc = tiny_lens[ti_idx];
                float *tbuf = (float *)malloc(sizeof(float) * (size_t)C * (size_t)tc);
                float *tdrift = (float *)malloc(sizeof(float) * (size_t)tc);
                int32_t *tt = (int32_t *)malloc(sizeof(int32_t) * 128);
                int32_t *tu = (int32_t *)malloc(sizeof(int32_t) * 128);
                CHECK(tbuf && tdrift && tt && tu, "tiny stream alloc failed");
                for (int32_t am = 0; am <= 1; ++am) {
                    EphysSortStream *st_tiny = ephys_sort_stream_create(&sp, am, 0.45f, 1.65f);
                    CHECK(st_tiny != NULL, "tiny stream create failed");
                    int32_t tot_tiny = 0;
                    for (int32_t off = 0; off < N; off += tc) {
                        int32_t cn = (off + tc <= N) ? tc : (N - off);
                        for (int32_t c = 0; c < C; ++c) {
                            memcpy(tbuf + (size_t)c * (size_t)cn, rec + (size_t)c * (size_t)N + (size_t)off, sizeof(float) * (size_t)cn);
                        }
                        int32_t nd = am
                            ? ephys_sort_stream_chunk_asic_f32(st_tiny, t0, pk0, unit_pt, tbuf, cn, tt, tu, 128, tdrift, &refs, &macs)
                            : ephys_sort_stream_chunk_f32(st_tiny, lut_W, lut_dW, lut_pk, unit_pt, tbuf, cn, tt, tu, 128, tdrift, &refs, &macs);
                        CHECK(nd >= 0, "tiny stream chunk failed");
                        for (int32_t i = 0; i < cn; ++i) CHECK(isfinite(tdrift[i]), "tiny drift non-finite");
                        tot_tiny += nd;
                    }
                    CHECK(tot_tiny > 20, "tiny-chunk stream MAD collapse (too few spikes)");
                    ephys_sort_stream_destroy(st_tiny);
                }
                free(tbuf); free(tdrift); free(tt); free(tu);
            }
            printf("[C11-ASAN PASS] Stage 2 tiny-chunk (10 & 30 sample) streaming MAD stability passed.\n");
        }

        /* 6. Extended 2D staggered probe + int64 streaming + zero-ghost tail peel-back ASan test */
        {
            const int32_t C2 = 16;
            int32_t col_off[5] = {0, 4, 8, 12, 16};
            int32_t col_chs[16] = {2, 6, 10, 14, 0, 4, 8, 12, 3, 7, 11, 15, 1, 5, 9, 13};
            float   col_y[16] = {
                20.f, 60.f, 100.f, 140.f,
                0.f,  40.f, 80.f,  120.f,
                20.f, 60.f, 100.f, 140.f,
                0.f,  40.f, 80.f,  120.f
            };
            int32_t nbr_off[17];
            int32_t nbr_chs[256];
            int32_t np = 0;
            for (int32_t c = 0; c < C2; ++c) {
                nbr_off[c] = np;
                for (int32_t d = 0; d < C2; ++d) {
                    if (abs(c - d) <= 4) nbr_chs[np++] = d;
                }
            }
            nbr_off[C2] = np;
            EphysProbeLayout2D lay2d = { C2, 4, col_off, col_chs, col_y, nbr_off, nbr_chs, NULL };

            int32_t *t2d = (int32_t *)malloc(sizeof(int32_t) * 512);
            int32_t *u2d = (int32_t *)malloc(sizeof(int32_t) * 512);
            int64_t *t64 = (int64_t *)malloc(sizeof(int64_t) * 512);
            CHECK(t2d && u2d && t64, "2d alloc failed");

            for (int32_t am = 0; am <= 1; ++am) {
                int32_t nd2 = ephys_sort_band_ex_f32(
                    &sp, &lay2d, am, 0.45f, 1.65f,
                    lut_W, lut_dW, lut_pk, t0, pk0, unit_pt,
                    rec, N, t2d, u2d, 512, drift, &refs, &macs
                );
                CHECK(nd2 > 10 && macs > 0, "2d batch ex failed");

                EphysSortStream *st2 = ephys_sort_stream_create_ex(&sp, &lay2d, am, 0.45f, 1.65f);
                CHECK(st2 != NULL, "2d stream create failed");
                float *cb2 = (float *)malloc(sizeof(float) * (size_t)C2 * 1500);
                float *cd2 = (float *)malloc(sizeof(float) * 1500);
                CHECK(cb2 && cd2, "2d stream buf failed");
                int32_t tot2 = 0;
                for (int32_t off = 0; off < N; off += 1500) {
                    int32_t cn = (off + 1500 <= N) ? 1500 : (N - off);
                    for (int32_t c = 0; c < C2; ++c) {
                        memcpy(cb2 + (size_t)c * (size_t)cn, rec + (size_t)c * (size_t)N + (size_t)off, sizeof(float) * (size_t)cn);
                    }
                    int32_t n_c = am
                        ? ephys_sort_stream_chunk_asic_i64_f32(st2, t0, pk0, unit_pt, cb2, cn, t64, u2d, 512, cd2, &refs, &macs)
                        : ephys_sort_stream_chunk_i64_f32(st2, lut_W, lut_dW, lut_pk, unit_pt, cb2, cn, t64, u2d, 512, cd2, &refs, &macs);
                    CHECK(n_c >= 0, "2d i64 stream chunk failed");
                    tot2 += n_c;
                }
                CHECK(tot2 > 10, "2d i64 stream detected too few spikes");
                ephys_sort_stream_destroy(st2);
                free(cb2);
                free(cd2);
            }

            /* Boundary-tail peel-back test: 1 spike at t=1480 (20 samples before chunk boundary 1500) -> 0 ghosts in chunk 1! */
            float *single_rec = (float *)calloc((size_t)C2 * 3000, sizeof(float));
            CHECK(single_rec != NULL, "single_rec alloc failed");
            const float *w_u0 = lut_W + (size_t)20 * g_str;
            for (int32_t c = 0; c < C2; ++c) {
                for (int32_t t = 0; t < tw; ++t) {
                    single_rec[(size_t)c * 3000 + (size_t)(1480 - hw + t)] = w_u0[(size_t)c * (size_t)tw + (size_t)t];
                }
            }
            EphysSortStream *st_g = ephys_sort_stream_create(&sp, 0, 0.58f, 1.55f);
            CHECK(st_g != NULL, "ghost stream create failed");
            float *c0_buf = (float *)malloc(sizeof(float) * (size_t)C2 * 1500);
            float *c1_buf = (float *)malloc(sizeof(float) * (size_t)C2 * 1500);
            float *d_tmp = (float *)malloc(sizeof(float) * 1500);
            CHECK(c0_buf && c1_buf && d_tmp, "ghost buf failed");
            for (int32_t c = 0; c < C2; ++c) {
                memcpy(c0_buf + (size_t)c * 1500, single_rec + (size_t)c * 3000, sizeof(float) * 1500);
                memcpy(c1_buf + (size_t)c * 1500, single_rec + (size_t)c * 3000 + 1500, sizeof(float) * 1500);
            }
            int32_t n0 = ephys_sort_stream_chunk_i64_f32(st_g, lut_W, lut_dW, lut_pk, unit_pt, c0_buf, 1500, t64, u2d, 512, d_tmp, &refs, &macs);
            int32_t n1 = ephys_sort_stream_chunk_i64_f32(st_g, lut_W, lut_dW, lut_pk, unit_pt, c1_buf, 1500, t64, u2d, 512, d_tmp, &refs, &macs);
            CHECK(n0 == 1 && n1 == 0, "chunk boundary unpeeled tail spawned ghost spike!");
            ephys_sort_stream_destroy(st_g);
            free(c0_buf); free(c1_buf); free(d_tmp); free(single_rec);

            /* 7. Stream overflow drain + non-uniform dropped-contact 2D layout ASan test */
            {
                /* Create a non-uniform 2D layout (dropped contact in col 0: gap 20 -> 80 um) */
                int32_t nu_col_off[5] = {0, 4, 8, 12, 16};
                float   nu_col_y[16] = {
                    0.f, 20.f, 80.f, 120.f,
                    0.f, 40.f, 80.f, 120.f,
                    20.f, 60.f, 120.f, 140.f,
                    0.f, 40.f, 80.f, 140.f
                };
                EphysProbeLayout2D lay_nu = { C2, 4, nu_col_off, col_chs, nu_col_y, nbr_off, nbr_chs, NULL };

                /* Dense burst chunk with 24 spikes tightly spaced across 2400 samples */
                const int32_t dense_n = 2400;
                float *dense_rec = (float *)calloc((size_t)C2 * (size_t)dense_n, sizeof(float));
                float *dense_drift = (float *)malloc(sizeof(float) * (size_t)dense_n);
                CHECK(dense_rec && dense_drift, "dense alloc failed");
                for (int32_t c = 0; c < C2; ++c) {
                    for (int32_t t = 0; t < dense_n; ++t) {
                        dense_rec[(size_t)c * (size_t)dense_n + (size_t)t] = rand_uniform(-6.0f, 6.0f);
                    }
                }
                for (int32_t k = 0; k < 24; ++k) {
                    int32_t ti = 120 + k * 85;
                    int32_t u = k % U;
                    const float *wu = lut_W + (size_t)20 * g_str + (size_t)u * u_str;
                    for (int32_t c = 0; c < C2; ++c) {
                        for (int32_t t = 0; t < tw; ++t) {
                            dense_rec[(size_t)c * (size_t)dense_n + (size_t)(ti - hw + t)] += wu[(size_t)c * (size_t)tw + (size_t)t];
                        }
                    }
                }

                for (int32_t am = 0; am <= 1; ++am) {
                    EphysSortStream *st_ov = ephys_sort_stream_create_ex(&sp, &lay_nu, am, 0.45f, 1.65f);
                    CHECK(st_ov != NULL, "ov stream create failed");
                    int64_t t_cap2[2];
                    int32_t u_cap2[2];
                    int32_t n_det_ov = am
                        ? ephys_sort_stream_chunk_asic_i64_f32(st_ov, t0, pk0, unit_pt, dense_rec, dense_n, t_cap2, u_cap2, 2, dense_drift, &refs, &macs)
                        : ephys_sort_stream_chunk_i64_f32(st_ov, lut_W, lut_dW, lut_pk, unit_pt, dense_rec, dense_n, t_cap2, u_cap2, 2, dense_drift, &refs, &macs);
                    CHECK(n_det_ov > 10, "overflow test expected >10 spikes");
                    int32_t expected_ov = n_det_ov - 2;
                    int64_t *ov_t = (int64_t *)malloc(sizeof(int64_t) * (size_t)expected_ov);
                    int32_t *ov_u = (int32_t *)malloc(sizeof(int32_t) * (size_t)expected_ov);
                    CHECK(ov_t && ov_u, "ov drain alloc failed");
                    int32_t drained = ephys_sort_stream_drain_overflow_i64(st_ov, ov_t, ov_u, expected_ov);
                    CHECK(drained == expected_ov, "overflow drain count mismatch");
                    for (int32_t i = 0; i < drained; ++i) {
                        CHECK(ov_t[i] >= 0 && ov_t[i] < dense_n && ov_u[i] >= 0 && ov_u[i] < U, "ov drained spike OOB");
                    }
                    /* Second drain must return 0 */
                    CHECK(ephys_sort_stream_drain_overflow_i64(st_ov, ov_t, ov_u, expected_ov) == 0, "second drain not empty");
                    free(ov_t);
                    free(ov_u);
                    ephys_sort_stream_destroy(st_ov);
                }
                free(dense_rec);
                free(dense_drift);
                printf("[C11-ASAN PASS] Stage 2 stream overflow drain & non-uniform 2D Catmull-Rom passed.\n");
            }

            /* 8. Tiny (<1 ms, n_chunk=10) DMA streaming with unmatched MUA must NOT double-count MACs */
            {
                const int32_t mua_n = 1200;
                float *mua_rec = (float *)calloc((size_t)C2 * (size_t)mua_n, sizeof(float));
                float *d_mua = (float *)malloc(sizeof(float) * (size_t)mua_n);
                CHECK(mua_rec && d_mua, "mua alloc failed");
                for (int32_t k = 0; k < 8; ++k) {
                    int32_t ti = 150 + k * 120;
                    for (int32_t t = 0; t < tw; ++t) {
                        float dt = (float)(t - hw);
                        /* Positive-only unmatched MUA pulse that fails negative template matching */
                        mua_rec[(size_t)2 * (size_t)mua_n + (size_t)(ti - hw + t)] += 220.0f * expf(-0.5f * (dt * dt) / 3.0f);
                    }
                }
                EphysSortStream *st_big = ephys_sort_stream_create(&sp, 0, 0.58f, 1.55f);
                EphysSortStream *st_tiny = ephys_sort_stream_create(&sp, 0, 0.58f, 1.55f);
                CHECK(st_big && st_tiny, "mua stream create failed");
                int64_t macs_big = 0, macs_tiny = 0, m_tmp = 0;
                int32_t r_tmp = 0;
                ephys_sort_stream_chunk_i64_f32(st_big, lut_W, lut_dW, lut_pk, unit_pt, mua_rec, mua_n, t64, u2d, 512, d_mua, &r_tmp, &macs_big);
                float *c10 = (float *)malloc(sizeof(float) * (size_t)C2 * 10);
                CHECK(c10 != NULL, "c10 alloc failed");
                for (int32_t off = 0; off < mua_n; off += 10) {
                    for (int32_t c = 0; c < C2; ++c) {
                        memcpy(c10 + (size_t)c * 10, mua_rec + (size_t)c * (size_t)mua_n + (size_t)off, sizeof(float) * 10);
                    }
                    ephys_sort_stream_chunk_i64_f32(st_tiny, lut_W, lut_dW, lut_pk, unit_pt, c10, 10, t64, u2d, 512, d_mua, &r_tmp, &m_tmp);
                    macs_tiny += m_tmp;
                }
                CHECK(macs_big > 0 && macs_tiny <= (int64_t)(1.15 * (double)macs_big), "tiny DMA chunk re-scored unmatched MUA spikes");
                free(c10);
                free(mua_rec);
                free(d_mua);
                ephys_sort_stream_destroy(st_big);
                ephys_sort_stream_destroy(st_tiny);
            }

            free(t2d); free(u2d); free(t64);
            printf("[C11-ASAN PASS] Stage 2 2D staggered probe, int64 streaming & zero-ghost tail peel-back passed.\n");
        }
    }

    free(t_all);
    free(u_all);
    free(lut_W);
    free(lut_dW);
    free(lut_pk);
    free(rec);
    free(drift);

    printf("[C11-ASAN PASS] Stage 2 spike sorter overflow, NaN, vernier-wrap & band tests passed (%d spikes).\n", n_det);
    return 0;
}

int main(void) {
    if (test_artifact_boundaries_and_fuzz() != 0) return 1;
    if (test_sorter_boundaries_and_fuzz() != 0) return 1;
    printf("[C11-ASAN ALL PASS] Zero memory errors, zero UB, all invariants verified.\n");
    return 0;
}
