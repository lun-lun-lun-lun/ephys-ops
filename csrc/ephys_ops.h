/*
 * ephys-ops Native C11 & CUDA ABI Header (csrc/ephys_ops.h)
 * Licensed under the Apache License, Version 2.0.
 *
 * Architecture:
 *   - Stage 1 (ephys_artifact.c): C11 Joint Warburg + Sparse Curvature Peeling artifact
 *     eraser (492 B persistent state, stack scratch zero-malloc for L <= 512 samples
 *     ~17.1 ms @ 30 kHz using on-the-fly exponential recurrence; OpenMP-parallel across
 *     channels with NaN/Inf sanitization).
 *   - Stage 2 (ephys_sort.c): C11 Finny-LUT Sparse Event-Driven OMP Spike Sorter with
 *     1D Lucas-Kanade optical-flow drift tracking, peel-before-drift-refresh ordering,
 *     and multi-spike vernier relock.
 *   - Stage 3b (ephys_gw_cuda.cu): Optional NVIDIA CUDA multi-restart Entropic
 *     Gromov-Wasserstein optimal transport accelerator (cuBLAS SGEMM + coalesced
 *     log-domain Sinkhorn with full CUDA error checking).
 */

#ifndef EPHYS_OPS_H
#define EPHYS_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(EPHYS_OPS_BUILD_DLL)
  #define EPHYS_API __declspec(dllexport)
#elif defined(_WIN32) && defined(EPHYS_OPS_USE_DLL)
  #define EPHYS_API __declspec(dllimport)
#else
  #define EPHYS_API
#endif

/* ============================================================================
 * Stage 1: Joint Warburg + Sparse Curvature Peeling Artifact Eraser
 * ============================================================================ */

typedef struct EphysArtifactParams {
    float   fs_hz;              /* Sampling rate in Hz (default 30000.0f) */
    int32_t n_modes;            /* Exponential Warburg modes (default 8, max 15) */
    float   tau_min_ms;         /* Fastest decay constant in ms (default 0.16f) */
    float   tau_max_ms;         /* Slowest decay constant in ms (default 10.0f) */
    float   huber_delta_uv;     /* Minimum Huber threshold in uV (default 16.0f) */
    int32_t n_outer_peel;       /* Outer spike-peeling iterations (default 3) */
    int32_t n_irls_iters;       /* Inner Huber-IRLS iterations (default 4) */
    float   ridge_eps;          /* Timescale-weighted ridge (default 4e-3f) */
    int32_t mask_half_samples;  /* Curvature spike half-mask width (default 5) */
    float   spike_mad_thresh;   /* Curvature MAD multiplier (default 3.5f) */
} EphysArtifactParams;

EPHYS_API void ephys_artifact_default_params(EphysArtifactParams *out, float fs_hz);

/*
 * Single-channel post-pulse artifact erasure.
 * Uses on-the-fly exponential recurrence (zero L*K basis allocation) and stack scratch
 * (zero heap allocation for L = n_t - sat_idx <= 512 samples, ~17.1 ms @ 30 kHz).
 * Non-finite (NaN/Inf) input samples are automatically masked with zero weight and
 * zeroed in cleaned_out so corrupted samples never poison the channel fit.
 */
EPHYS_API int32_t ephys_artifact_erase_single_f32(
    const EphysArtifactParams *params,
    const float *trace_in,
    int32_t n_t,
    int32_t sat_idx,
    float *cleaned_out,
    float *artifact_out /* optional, may be NULL */
);

/* OpenMP-parallel multi-channel pulse erasure with optional Warburg spatial common-mode removal. */
EPHYS_API int32_t ephys_artifact_erase_array_f32(
    const EphysArtifactParams *params,
    const float *traces_in,     /* row-major [n_ch, n_t] */
    int32_t n_ch,
    int32_t n_t,
    int32_t sat_idx,
    int32_t spatial_common_mode,
    float *cleaned_out          /* row-major [n_ch, n_t] */
);

/* OpenMP-parallel multi-channel pulse erasure with per-channel desaturation indices
 * `sat_idx_per_ch[n_ch]` and dead/railed-channel-resilient Warburg spatial common-mode removal. */
EPHYS_API int32_t ephys_artifact_erase_array_perch_f32(
    const EphysArtifactParams *params,
    const float *traces_in,        /* row-major [n_ch, n_t] */
    int32_t n_ch,
    int32_t n_t,
    const int32_t *sat_idx_per_ch, /* [n_ch], each in [0, n_t] */
    int32_t spatial_common_mode,
    float *cleaned_out             /* row-major [n_ch, n_t] */
);

/*
 * Ultra-low-latency strictly causal sample-by-sample Warburg RLS artifact eraser (v0.2.0).
 * Algorithmic latency is ONLY `warmup_samples / fs_hz` (e.g. 10 samples = 0.33 ms @ 30 kHz),
 * followed by 1-sample causal Huber-gated RLS updates (zero heap allocations, 880 B/ch state).
 */
EPHYS_API int32_t ephys_artifact_erase_rls_f32(
    const EphysArtifactParams *params,
    const float *trace_in,
    int32_t n_t,
    int32_t sat_idx,
    int32_t warmup_samples,
    float lambda_rls,
    float *cleaned_out,
    float *artifact_out /* optional, may be NULL */
);

/* ============================================================================
 * Stage 2: Finny-LUT Sparse Event-Driven Drift-Proof Spike Sorter
 * ============================================================================ */

typedef struct EphysSortParams {
    int32_t n_units;
    int32_t n_channels;
    int32_t tw;                 /* Template width in samples (odd, e.g., 31) */
    int32_t n_grid;             /* Number of pre-tabulated Finny drift grid points */
    float   dz_min_um;          /* Minimum drift in LUT (um) */
    float   dz_step_um;         /* Grid spacing in LUT (um, e.g., 0.75f) */
    float   pitch_um;           /* Electrode pitch (um, default 20.0f) */
    float   fs_hz;              /* Sampling rate (Hz, default 30000.0f) */
    int32_t patch_half_ch;      /* Local spatial patch half-width (default 5) */
    float   detect_thresh_uv;   /* Minimum spike detection threshold (uV) */
    int32_t max_peels;          /* Max overlapping spikes peeled per event (default 4) */
    int32_t enable_drift;       /* 1 = enable optical-flow + vernier drift tracking */
    int32_t enable_peeling;     /* 1 = enable multi-spike OMP peeling */
    int32_t owned_ch_lo;        /* Inclusive owned channel low bound (-1 = all) */
    int32_t owned_ch_hi;        /* Exclusive owned channel high bound (-1 = all) */
    float   max_drift_um;       /* Max absolute drift clamp (um, default 110.0f) */
} EphysSortParams;

/*
 * Run sparse event-driven Finny-LUT sorting on one depth band (or whole probe).
 *   lut_W         : [n_grid, n_units, n_channels, tw] shifted templates
 *   lut_dW        : [n_grid, n_units, n_channels, tw] spatial Lie derivatives dW/d(dz)
 *   lut_peak_ch   : [n_grid, n_units] drifted peak contact per unit
 *   unit_peak_t   : [n_units] peak sample offset inside [0, tw)
 *   recording     : [n_channels, n_samples] continuous voltage trace
 *   out_times     : caller buffer [max_spikes] for detected sample indices
 *   out_units     : caller buffer [max_spikes] for detected unit IDs
 *   out_drift     : caller buffer [n_samples] for estimated drift trace (um)
 *   out_refreshes : optional pointer receiving Finny cache transition count
 *   out_macs      : optional pointer receiving total MAC count
 *
 * Returns total number of detected spikes (>= 0), or negative error code on invalid args / OOM.
 * If return value > max_spikes, out_times/out_units were populated up to max_spikes and the
 * caller should re-allocate with capacity >= return value and re-run to retrieve all spikes.
 */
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
);

/*
 * Ultra-low-SRAM on-the-fly ASIC spike sorter (`lut_mode="asic_on_the_fly"`).
 * Stores ONLY unshifted base templates `templates_0 [n_units, n_channels, tw]` (0 MB LUT!)
 * and computes 4-tap Catmull-Rom shifted templates + exact analytical spatial derivatives
 * `dW/d(dz)` on the fly only across each unit's active spatial support when drift crosses
 * a bucket boundary. Every spline interpolation MAC is honestly counted in `out_macs`.
 */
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
);

/*
 * Stateful True-Streaming C11 Spike Sorter (`O(C * chunk_len)` memory, strictly causal).
 * Preserves drift estimate `dz_est`, Finny cache index, unit refractory timestamps,
 * vernier relock ring buffer, running causal MAD threshold, and peeled chunk-boundary
 * overlap tail across consecutive streaming chunks (e.g., 10-100 ms closed-loop micro-batches).
 * Supports configurable burst-tolerant amplitude acceptance `[amp_min, amp_max]`,
 * 1D/2D/staggered/non-uniform probes via `EphysProbeLayout2D`, and `int64_t` sample timestamps
 * (no 19.88-hour 32-bit overflow during chronic 24/7 BCI or multi-month organoid sessions).
 */
typedef struct EphysProbeLayout2D {
    int32_t        n_channels;
    int32_t        n_cols;          /* Number of (shank, x) vertical columns */
    const int32_t *col_offsets;     /* [n_cols + 1] CSR offsets into col_channels & col_y_um */
    const int32_t *col_channels;    /* [n_channels] channel IDs sorted by ascending y per col */
    const float   *col_y_um;        /* [n_channels] exact depth y_um (handles missing contacts!) */
    const int32_t *nbr_offsets;     /* [n_channels + 1] CSR offsets into nbr_channels */
    const int32_t *nbr_channels;    /* sorted same-shank neighbors within patch_radius_um */
    const uint8_t *owned_mask;      /* optional [n_channels] 1=owned, 0=pad (NULL -> lo/hi) */
} EphysProbeLayout2D;

/*
 * Extended batch sorter supporting 1D or 2D/staggered probes (`layout != NULL`),
 * both Finny-LUT (`asic_mode == 0`) and Zero-LUT ASIC (`asic_mode == 1`), and
 * custom burst-tolerant amplitude bounds `[amp_min, amp_max]`.
 */
EPHYS_API int32_t ephys_sort_band_ex_f32(
    const EphysSortParams    *params,
    const EphysProbeLayout2D *layout,       /* NULL for fast 1D uniform linear probes */
    int32_t                   asic_mode,
    float                     amp_min,
    float                     amp_max,
    const float              *lut_W,        /* required when asic_mode == 0 */
    const float              *lut_dW,       /* required when asic_mode == 0 */
    const int32_t            *lut_peak_ch,  /* required when asic_mode == 0 */
    const float              *templates_0,  /* required when asic_mode != 0 */
    const int32_t            *unit_peak_ch0,/* required when asic_mode != 0 */
    const int32_t            *unit_peak_t,
    const float              *recording,
    int32_t                   n_samples,
    int32_t                  *out_times,
    int32_t                  *out_units,
    int32_t                   max_spikes,
    float                    *out_drift,
    int32_t                  *out_refreshes,
    int64_t                  *out_macs
);

typedef struct EphysSortStream EphysSortStream;

EPHYS_API EphysSortStream *ephys_sort_stream_create(
    const EphysSortParams *params,
    int32_t asic_mode,
    float amp_min,
    float amp_max
);

/* Extended stream constructor supporting 2D staggered / grid / non-uniform probes (deep-copies layout). */
EPHYS_API EphysSortStream *ephys_sort_stream_create_ex(
    const EphysSortParams    *params,
    const EphysProbeLayout2D *layout,       /* NULL for fast 1D uniform linear probes */
    int32_t                   asic_mode,
    float                     amp_min,
    float                     amp_max
);

EPHYS_API void ephys_sort_stream_reset(EphysSortStream *stream);

EPHYS_API void ephys_sort_stream_destroy(EphysSortStream *stream);

/*
 * Process one streaming chunk `[n_channels, n_chunk]` in Finny-LUT mode (`asic_mode == 0`).
 * Emitted `out_times` are GLOBAL sample indices since stream start/reset.
 * Prefer `*_i64_f32` for chronic >19.88-hour sessions @ 30 kHz.
 */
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
);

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
);

/*
 * Process one streaming chunk `[n_channels, n_chunk]` in Zero-LUT ASIC mode (`asic_mode == 1`).
 */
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
);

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
);

/*
 * Drain any overflow spikes retained internally when a streaming chunk returned n_det > max_spikes.
 * Guarantees zero silent spike drops on dense spike storms without replaying stateful chunks.
 * Returns number of overflow spikes copied into (out_times, out_units), or negative on error.
 */
EPHYS_API int32_t ephys_sort_stream_drain_overflow_i64(
    EphysSortStream *stream,
    int64_t       *out_times,
    int32_t       *out_units,
    int32_t        max_n
);

/* ============================================================================
 * Stage 3b: Optional NVIDIA CUDA Entropic Gromov-Wasserstein Transport
 * ============================================================================ */

/*
 * Solve multi-restart Fused Entropic Gromov-Wasserstein optimal transport on NVIDIA CUDA GPU.
 * Built when -DEPHYS_OPS_ENABLE_CUDA=ON.
 *   D_a         : host [m_a, m_a] intrinsic geodesic distance matrix (float32)
 *   D_b         : host [m_b, m_b] intrinsic geodesic distance matrix (float32)
 *   anchor_cost : optional host [m_a, m_b] anchor cost (may be NULL)
 *   n_restarts  : number of independent initializations (>= 1, breaks non-convex saddle points)
 *   seed        : deterministic RNG seed for restart initialization
 *   T_out       : host [m_a, m_b] output optimal transport plan (lowest objective across restarts)
 *   loss_out    : optional output scalar exact GW (+ anchor) objective evaluated at final T_out
 * Returns 0 on success, non-zero on invalid args or CUDA/cuBLAS error.
 */
EPHYS_API int32_t ephys_gw_solve_cuda_f32(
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
);

#ifdef __cplusplus
}
#endif

#endif /* EPHYS_OPS_H */
