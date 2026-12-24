/*
 * ephys-ops Native C11 & CUDA ABI Header (csrc/ephys_ops.h)
 * Licensed under the Apache License, Version 2.0.
 *
 * Architecture:
 *   - Stage 1 (ephys_artifact.c): Zero-malloc (<650 B stack SRAM) C11 Joint Warburg +
 *     Sparse Curvature Peeling artifact eraser, OpenMP-parallel across channels.
 *   - Stage 2 (ephys_sort.c): C11 Finny-LUT Sparse Event-Driven OMP Spike Sorter with
 *     1D Lucas-Kanade optical-flow drift tracking & multi-spike vernier relock.
 *   - Stage 3b (ephys_gw_cuda.cu): Optional NVIDIA CUDA Entropic Gromov-Wasserstein
 *     optimal transport accelerator for 500-4,096 ch HD-MEA / chronic Neuropixels.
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
 * Stage 1: Joint Warburg-Bernstein + Sparse Curvature Peeling Artifact Eraser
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

/* Zero-malloc (for n_t <= 2048) single-channel post-pulse artifact erasure. */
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
 * Returns number of detected spikes (>= 0), or negative error code on invalid args / OOM.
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

/* ============================================================================
 * Stage 3b: Optional NVIDIA CUDA Entropic Gromov-Wasserstein Transport
 * ============================================================================ */

/*
 * Solve Fused Entropic Gromov-Wasserstein optimal transport on NVIDIA CUDA GPU.
 * Built when -DEPHYS_OPS_ENABLE_CUDA=ON.
 *   D_a         : host [m_a, m_a] intrinsic geodesic distance matrix (float32)
 *   D_b         : host [m_b, m_b] intrinsic geodesic distance matrix (float32)
 *   anchor_cost : optional host [m_a, m_b] anchor cost (may be NULL)
 *   T_out       : host [m_a, m_b] output optimal transport plan
 *   loss_out    : optional output scalar GW objective loss
 * Returns 0 on success, non-zero on CUDA/cuBLAS error.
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
    float *T_out,
    float *loss_out
);

#ifdef __cplusplus
}
#endif

#endif /* EPHYS_OPS_H */
