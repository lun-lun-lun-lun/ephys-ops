"""Hardware-Ready MEA Protocol Specification (`ephys_ops.plasticity`).

Translates closed-loop feedback errors into charge-balanced biphasic micro-stimulation
schedules targeting living wetware and implantable MEA platforms (FinalSpark Neuroplatform,
Cortical Labs CL1, MaxWell MaxOne/MaxTwo HD-MEA).

Hard-enforced electrochemistry safety invariants (raising `ValueError` unless
`allow_unsafe_override=True` is explicitly passed):
  1. Strict cathodic-anodic charge balance (`|net_dc_charge_nc| <= 1e-9 nC`).
  2. Positive biphasic phase amplitudes capped at `<= 1.5 uA` default (`HARD_MAX_AMP_UA`).
  3. Microelectrode charge-per-phase cap (`<= 4.0 nC/phase`, McCreery et al.).
  4. Shannon (1992) tissue-safety criterion `k = log10(Q_uC^2 / A_cm2) <= 1.5`.
  5. Cogan (2016) / Merrill (2005) microelectrode **material Charge-Injection Capacity (CIC)**
     limit (`D = Q_uC / A_cm2 <= CIC_uC_cm2`, e.g., Pt `100 uC/cm^2`, PtIr `150`, TiN `500`,
     SIROF `1000`, PEDOT:PSS `2000`) — the true binding limit on small microelectrodes where
     Shannon `k = 1.5` alone is non-binding.
  6. Optional **voltage compliance** check (`V_peak = I_uA * Z_kOhm * 1e-3 <= max_compliance_v`)
     when electrode impedance `electrode_impedance_kohm` is supplied.

Scope note: Physical in-vitro living wetware validation of the symplectic STDP protocol
remains a future experimental milestone; this module is a safety-checked pulse scheduler.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

HARD_MAX_AMP_UA: float = 1.5
HARD_MAX_SHANNON_K: float = 1.5
HARD_MAX_CHARGE_PER_PHASE_NC: float = 4.0
# Standard 30 um diameter circular MEA electrode: pi * (15e-4 cm)^2 = 7.0686e-6 cm^2
DEFAULT_ELECTRODE_AREA_CM2: float = math.pi * (15e-4 ** 2)

# Conservative reversible water-window Charge-Injection Capacity (CIC) limits in uC/cm^2
# (Cogan 2008 / 2016; Merrill et al. 2005; MaxWell electroplated Pt-black CMOS HD-MEAs)
ELECTRODE_MATERIAL_CIC_UC_CM2: Dict[str, float] = {
    "Pt": 100.0,
    "PtIr": 150.0,
    "Au": 50.0,
    "TiN": 500.0,
    "Pt_black": 1000.0,
    "SIROF": 1000.0,
    "PEDOT_PSS": 2000.0,
}

# Explicit per-platform safety profiles separating delicate in-vitro organoid MEAs (<=1.5-3.0 uA)
# from in-vivo intracortical microstimulation (ICMS, up to 100 uA / 20 nC on SIROF/PtIr),
# including each platform's physical electrode pad area so CIC (uC/cm^2) is never underestimated.
PLATFORM_SAFETY_PROFILES: Dict[str, Dict[str, object]] = {
    "organoid_mea": {
        "max_amp_ua": HARD_MAX_AMP_UA,
        "max_charge_per_phase_nc": HARD_MAX_CHARGE_PER_PHASE_NC,
        "max_shannon_k": HARD_MAX_SHANNON_K,
        "default_material": "Pt",
        "default_interphase_gap_us": 50.0,
        "default_electrode_area_cm2": DEFAULT_ELECTRODE_AREA_CM2,  # 30 um dia circular pad
    },
    "cortical_labs_cl1": {
        "max_amp_ua": 3.0,
        "max_charge_per_phase_nc": 3.0,
        "max_shannon_k": HARD_MAX_SHANNON_K,
        "default_material": "TiN",
        "default_interphase_gap_us": 0.0,
        "default_electrode_area_cm2": DEFAULT_ELECTRODE_AREA_CM2,  # 30 um dia TiN pad
    },
    "finalspark": {
        "max_amp_ua": HARD_MAX_AMP_UA,
        "max_charge_per_phase_nc": HARD_MAX_CHARGE_PER_PHASE_NC,
        "max_shannon_k": HARD_MAX_SHANNON_K,
        "default_material": "Pt",
        "default_interphase_gap_us": 33.333333,
        "default_electrode_area_cm2": DEFAULT_ELECTRODE_AREA_CM2,  # 30 um dia Pt pad
    },
    "maxwell": {
        "max_amp_ua": HARD_MAX_AMP_UA,
        "max_charge_per_phase_nc": HARD_MAX_CHARGE_PER_PHASE_NC,
        "max_shannon_k": HARD_MAX_SHANNON_K,
        "default_material": "Pt_black",  # Electroplated porous Pt-black on MaxOne/MaxTwo CMOS HD-MEA pads
        "default_interphase_gap_us": 50.0,
        "default_electrode_area_cm2": 7.5e-4 * 7.5e-4,  # 7.5 x 7.5 um = 5.625e-7 cm^2 HD-MEA pad
    },
    "icms_research": {
        "max_amp_ua": 100.0,
        "max_charge_per_phase_nc": 20.0,
        "max_shannon_k": HARD_MAX_SHANNON_K,
        "default_material": "SIROF",
        "default_interphase_gap_us": 50.0,
        "default_electrode_area_cm2": 1.0e-4,  # ~10,000 um^2 ICMS microelectrode tip
    },
}


def compute_shannon_k(charge_per_phase_nc: float, electrode_area_cm2: float) -> float:
    """Compute exact Shannon (1992) parameter `k = log10(Q_uC^2 / A_cm2)`."""
    if charge_per_phase_nc <= 0.0 or not math.isfinite(charge_per_phase_nc):
        raise ValueError(f"charge_per_phase_nc must be finite and > 0, got {charge_per_phase_nc}")
    if electrode_area_cm2 <= 0.0 or not math.isfinite(electrode_area_cm2):
        raise ValueError(f"electrode_area_cm2 must be finite and > 0, got {electrode_area_cm2}")
    q_uc = charge_per_phase_nc * 1e-3
    return float(math.log10((q_uc * q_uc) / electrode_area_cm2))


def compute_charge_density_uc_cm2(charge_per_phase_nc: float, electrode_area_cm2: float) -> float:
    """Compute geometric charge density per phase `D = Q_uC / A_cm2` in uC/cm^2."""
    if charge_per_phase_nc <= 0.0 or not math.isfinite(charge_per_phase_nc):
        raise ValueError(f"charge_per_phase_nc must be finite and > 0, got {charge_per_phase_nc}")
    if electrode_area_cm2 <= 0.0 or not math.isfinite(electrode_area_cm2):
        raise ValueError(f"electrode_area_cm2 must be finite and > 0, got {electrode_area_cm2}")
    return float((charge_per_phase_nc * 1e-3) / electrode_area_cm2)


@dataclass
class BiphasicPulseSpec:
    """Single cathodic-first biphasic stimulation pulse on one MEA electrode."""

    time_ms: float
    electrode_id: int
    amplitude_ua: float
    phase_width_us: float = 200.0
    interphase_gap_us: float = 50.0
    phase_role: str = "sensory"
    anodic_amplitude_ua: Optional[float] = None
    anodic_phase_width_us: Optional[float] = None
    allow_unsafe_override: bool = False

    def __post_init__(self) -> None:
        if self.anodic_amplitude_ua is None:
            self.anodic_amplitude_ua = float(self.amplitude_ua)
        if self.anodic_phase_width_us is None:
            self.anodic_phase_width_us = float(self.phase_width_us)

        if not math.isfinite(self.time_ms) or self.time_ms < 0.0:
            raise ValueError(f"Pulse time_ms must be finite and >= 0, got {self.time_ms}")
        if not math.isfinite(self.amplitude_ua) or self.amplitude_ua <= 0.0:
            raise ValueError(f"Cathodic amplitude_ua must be finite and > 0, got {self.amplitude_ua}")
        if not math.isfinite(self.anodic_amplitude_ua) or self.anodic_amplitude_ua <= 0.0:
            raise ValueError(f"Anodic amplitude_ua must be finite and > 0, got {self.anodic_amplitude_ua}")
        if not math.isfinite(self.phase_width_us) or self.phase_width_us <= 0.0:
            raise ValueError(f"Cathodic phase_width_us must be finite and > 0, got {self.phase_width_us}")
        if not math.isfinite(self.anodic_phase_width_us) or self.anodic_phase_width_us <= 0.0:
            raise ValueError(f"Anodic phase_width_us must be finite and > 0, got {self.anodic_phase_width_us}")
        if not math.isfinite(self.interphase_gap_us) or self.interphase_gap_us < 0.0:
            raise ValueError(f"interphase_gap_us must be finite and >= 0, got {self.interphase_gap_us}")

        if not self.allow_unsafe_override:
            if self.amplitude_ua > HARD_MAX_AMP_UA or self.anodic_amplitude_ua > HARD_MAX_AMP_UA:
                raise ValueError(
                    f"Pulse amplitude exceeds HARD_MAX_AMP_UA ({HARD_MAX_AMP_UA} uA): "
                    f"cathodic={self.amplitude_ua} uA, anodic={self.anodic_amplitude_ua} uA"
                )
            if abs(self.net_dc_charge_nc) > 1e-9:
                raise ValueError(
                    f"Pulse is not charge-balanced: net_dc_charge_nc={self.net_dc_charge_nc:.6e} nC "
                    f"(cathodic={self.cathodic_charge_nc:.6f} nC, anodic={self.anodic_charge_nc:.6f} nC)"
                )
            if self.charge_per_phase_nc > HARD_MAX_CHARGE_PER_PHASE_NC:
                raise ValueError(
                    f"Pulse charge {self.charge_per_phase_nc:.4f} nC/phase exceeds microelectrode cap "
                    f"({HARD_MAX_CHARGE_PER_PHASE_NC} nC/phase)"
                )

    @property
    def cathodic_charge_nc(self) -> float:
        return float(self.amplitude_ua * self.phase_width_us * 1e-3)

    @property
    def anodic_charge_nc(self) -> float:
        assert self.anodic_amplitude_ua is not None and self.anodic_phase_width_us is not None
        return float(self.anodic_amplitude_ua * self.anodic_phase_width_us * 1e-3)

    @property
    def charge_per_phase_nc(self) -> float:
        return self.cathodic_charge_nc

    @property
    def net_dc_charge_nc(self) -> float:
        return float(self.anodic_charge_nc - self.cathodic_charge_nc)

    def shannon_k(self, electrode_area_cm2: float = DEFAULT_ELECTRODE_AREA_CM2) -> float:
        return compute_shannon_k(max(self.cathodic_charge_nc, self.anodic_charge_nc), electrode_area_cm2)

    def charge_density_uc_cm2(self, electrode_area_cm2: float = DEFAULT_ELECTRODE_AREA_CM2) -> float:
        return compute_charge_density_uc_cm2(max(self.cathodic_charge_nc, self.anodic_charge_nc), electrode_area_cm2)

    def peak_voltage_v(self, electrode_impedance_kohm: float) -> float:
        """Ohmic peak compliance voltage `V = I_uA * Z_kOhm * 1e-3` (volts)."""
        if not math.isfinite(electrode_impedance_kohm) or electrode_impedance_kohm < 0.0:
            raise ValueError(f"electrode_impedance_kohm must be finite and >= 0, got {electrode_impedance_kohm}")
        return float(max(self.amplitude_ua, self.anodic_amplitude_ua or 0.0) * electrode_impedance_kohm * 1e-3)


def generate_symplectic_trial_schedule(
    sensory_electrodes: List[int],
    target_pole_electrodes: List[int],
    wrong_pole_electrodes: List[int],
    error_mag: float,
    wrong_prob: float,
    max_amp_ua: float = 1.2,
    t_free_ms: float = 80.0,
    t_nudge_ms: float = 40.0,
    t_tail_ms: float = 16.0,
    t_anticausal_ms: float = 28.0,
    phase_width_us: float = 200.0,
    interphase_gap_us: Optional[float] = None,
    electrode_area_cm2: Optional[float] = None,
    max_shannon_k: float = HARD_MAX_SHANNON_K,
    electrode_material: Optional[str] = None,
    max_cic_uc_cm2: Optional[float] = None,
    electrode_impedance_kohm: Optional[float] = None,
    max_compliance_v: float = 10.0,
    max_pulse_rate_hz: Optional[float] = None,
    platform_profile: Optional[str] = None,
    allow_unsafe_override: bool = False,
    ltp_delay_ms: float = 8.0,
    ltd_lead_ms: float = 8.0,
    pulse_interval_ms: float = 25.0,
    electrode_stagger_ms: float = 0.5,
) -> Tuple[List[BiphasicPulseSpec], Dict[str, float]]:
    """Generate a safety-enforced, strictly charge-balanced biphasic MEA pulse train for 1 trial.

    Checks amplitude (default `<= 1.5 uA` in-vitro MEA cap, or explicit `platform_profile`),
    charge-per-phase (default `<= 4.0 nC/phase` McCreery), Shannon `k <= 1.5`, optional
    Cogan/Merrill material CIC (`electrode_material` or `max_cic_uc_cm2`), optional
    ohmic voltage compliance (`electrode_impedance_kohm`, `max_compliance_v`), and optional
    per-electrode pulse repetition rate (`max_pulse_rate_hz`, Cogan 2016 duty-cycle guard).
    When `electrode_area_cm2` or `interphase_gap_us` are omitted, automatically inherits the
    selected `platform_profile`'s physical pad area and hardware-grid interphase gap (e.g.,
    `0.0 us` for CL1, `33.333 us` for FinalSpark, `5.625e-7 cm^2` Pt-black for MaxWell).
    STDP timing parameters (`ltp_delay_ms`, `ltd_lead_ms`, `pulse_interval_ms`,
    `electrode_stagger_ms`) default to `+8 / -8 ms` @ `40 Hz` and can be customized to match
    measured organoid/culture conduction latencies.
    """
    eff_max_amp = HARD_MAX_AMP_UA
    eff_max_q = HARD_MAX_CHARGE_PER_PHASE_NC
    eff_max_k = float(max_shannon_k)
    eff_area = DEFAULT_ELECTRODE_AREA_CM2 if electrode_area_cm2 is None else float(electrode_area_cm2)
    eff_gap_us = 50.0 if interphase_gap_us is None else float(interphase_gap_us)
    if platform_profile is not None:
        if platform_profile not in PLATFORM_SAFETY_PROFILES:
            raise ValueError(
                f"Unknown platform_profile={platform_profile!r}. "
                f"Known profiles: {sorted(PLATFORM_SAFETY_PROFILES)}"
            )
        prof = PLATFORM_SAFETY_PROFILES[platform_profile]
        eff_max_amp = float(prof["max_amp_ua"])
        eff_max_q = float(prof["max_charge_per_phase_nc"])
        eff_max_k = min(eff_max_k, float(prof["max_shannon_k"]))
        if electrode_material is None:
            electrode_material = str(prof["default_material"])
        if electrode_area_cm2 is None and "default_electrode_area_cm2" in prof:
            eff_area = float(prof["default_electrode_area_cm2"])
        if interphase_gap_us is None and "default_interphase_gap_us" in prof:
            eff_gap_us = float(prof["default_interphase_gap_us"])
    electrode_area_cm2 = eff_area
    interphase_gap_us = eff_gap_us

    if not math.isfinite(ltp_delay_ms) or ltp_delay_ms <= 0.0:
        raise ValueError(f"ltp_delay_ms must be finite and > 0, got {ltp_delay_ms}")
    if not math.isfinite(ltd_lead_ms) or ltd_lead_ms <= 0.0:
        raise ValueError(f"ltd_lead_ms must be finite and > 0, got {ltd_lead_ms}")
    if not math.isfinite(pulse_interval_ms) or pulse_interval_ms <= max(ltp_delay_ms, ltd_lead_ms):
        raise ValueError(
            f"pulse_interval_ms ({pulse_interval_ms}) must be > max(ltp_delay_ms, ltd_lead_ms)"
        )
    if not math.isfinite(electrode_stagger_ms) or electrode_stagger_ms < 0.0:
        raise ValueError(f"electrode_stagger_ms must be finite and >= 0, got {electrode_stagger_ms}")

    if not math.isfinite(max_amp_ua) or max_amp_ua <= 0.0:
        raise ValueError(f"max_amp_ua must be finite and > 0, got {max_amp_ua}")
    if not math.isfinite(error_mag) or not (0.0 <= error_mag <= 1.0):
        raise ValueError(f"error_mag must be in [0, 1], got {error_mag}")
    if not math.isfinite(wrong_prob) or not (0.0 <= wrong_prob <= 1.0):
        raise ValueError(f"wrong_prob must be in [0, 1], got {wrong_prob}")
    if not math.isfinite(electrode_area_cm2) or electrode_area_cm2 <= 0.0:
        raise ValueError(f"electrode_area_cm2 must be finite and > 0, got {electrode_area_cm2}")
    if not math.isfinite(phase_width_us) or phase_width_us <= 0.0:
        raise ValueError(f"phase_width_us must be finite and > 0, got {phase_width_us}")

    cic_limit: Optional[float] = max_cic_uc_cm2
    if electrode_material is not None:
        if electrode_material not in ELECTRODE_MATERIAL_CIC_UC_CM2:
            raise ValueError(
                f"Unknown electrode_material={electrode_material!r}. "
                f"Known materials: {sorted(ELECTRODE_MATERIAL_CIC_UC_CM2)}"
            )
        mat_cic = ELECTRODE_MATERIAL_CIC_UC_CM2[electrode_material]
        cic_limit = min(cic_limit, mat_cic) if cic_limit is not None else mat_cic

    if not allow_unsafe_override and max_amp_ua > eff_max_amp:
        raise ValueError(
            f"Requested max_amp_ua={max_amp_ua} uA exceeds HARD_MAX_AMP_UA={eff_max_amp} uA "
            f"(profile={platform_profile or 'default_organoid_mea'}). "
            "Pass platform_profile='icms_research' for in-vivo ICMS or allow_unsafe_override=True for bench tests."
        )

    pulses: List[BiphasicPulseSpec] = []
    amp_sens = min(max_amp_ua, 0.85 if eff_max_amp <= 3.0 else 0.7 * max_amp_ua)
    amp_nudge = float(np.clip(max_amp_ua * error_mag, 0.0, max_amp_ua))

    def _emit(time_ms: float, e_id: int, amp_ua: float, role: str) -> None:
        # Use profile-scoped validation when an explicit vetted profile extends beyond 1.5 uA
        use_profile_override = allow_unsafe_override or (platform_profile is not None and eff_max_amp > HARD_MAX_AMP_UA)
        spec = BiphasicPulseSpec(
            time_ms=float(time_ms),
            electrode_id=int(e_id),
            amplitude_ua=float(amp_ua),
            phase_width_us=float(phase_width_us),
            interphase_gap_us=float(interphase_gap_us),
            phase_role=role,
            allow_unsafe_override=use_profile_override,
        )
        k_val = spec.shannon_k(electrode_area_cm2)
        d_uc = spec.charge_density_uc_cm2(electrode_area_cm2)
        if not allow_unsafe_override:
            if abs(spec.net_dc_charge_nc) > 1e-9:
                raise ValueError(f"Pulse on electrode {e_id} is not charge-balanced: net_dc={spec.net_dc_charge_nc:.3e} nC")
            if spec.amplitude_ua > eff_max_amp or (spec.anodic_amplitude_ua or 0.0) > eff_max_amp:
                raise ValueError(f"Pulse amplitude {spec.amplitude_ua} uA exceeds profile cap {eff_max_amp} uA")
            if spec.charge_per_phase_nc > eff_max_q:
                raise ValueError(
                    f"Pulse charge {spec.charge_per_phase_nc:.4f} nC/phase exceeds cap ({eff_max_q} nC/phase)"
                )
            if k_val > eff_max_k:
                raise ValueError(
                    f"Pulse on electrode {e_id} violates Shannon safety limit: "
                    f"k={k_val:.3f} > {eff_max_k:.3f} (amp={amp_ua} uA, pw={phase_width_us} us, "
                    f"area={electrode_area_cm2:.3e} cm^2)"
                )
            if cic_limit is not None and d_uc > cic_limit:
                raise ValueError(
                    f"Pulse on electrode {e_id} violates microelectrode CIC water-window limit: "
                    f"D={d_uc:.2f} uC/cm^2 > {cic_limit:.2f} uC/cm^2 (material={electrode_material})"
                )
            if electrode_impedance_kohm is not None:
                v_pk = spec.peak_voltage_v(electrode_impedance_kohm)
                if v_pk > max_compliance_v:
                    raise ValueError(
                        f"Pulse on electrode {e_id} exceeds voltage compliance: "
                        f"V={v_pk:.3f} V > {max_compliance_v:.3f} V (Z={electrode_impedance_kohm} kOhm)"
                    )
        pulses.append(spec)

    # 1. Free sensory probe phase [0, t_free_ms)
    t_cur = 0.0
    while t_cur < t_free_ms - 1e-6:
        for idx, e_id in enumerate(sensory_electrodes):
            _emit(t_cur + electrode_stagger_ms * idx, e_id, amp_sens, "sensory")
        t_cur += pulse_interval_ms

    # 2 & 3. Counterclockwise Target-Pole LTP Phase (strictly phase-locked +ltp_delay_ms pre-before-post)
    nudge_sens_times: List[float] = []
    t_n = t_free_ms
    nudge_end = t_free_ms + t_nudge_ms + t_tail_ms
    while t_n < nudge_end - 1e-6:
        nudge_sens_times.append(t_n)
        for idx, e_id in enumerate(sensory_electrodes):
            _emit(t_n + electrode_stagger_ms * idx, e_id, amp_sens, "sensory")
        t_n += pulse_interval_ms

    if amp_nudge > 0.08:
        for step_i, t_s in enumerate(nudge_sens_times):
            ramp = min(1.0, (step_i + 1) / 2.0)
            for idx, e_id in enumerate(target_pole_electrodes):
                _emit(float(t_s + ltp_delay_ms + electrode_stagger_ms * idx), e_id, round(amp_nudge * ramp, 4), "ccw_target_ltp")

    # 4. Clockwise Wrong-Pole LTD Loop (strictly phase-locked -ltd_lead_ms post-before-pre)
    cw_end = nudge_end
    if wrong_pole_electrodes and wrong_prob > 0.25:
        t0 = (nudge_sens_times[-1] if nudge_sens_times else t_free_ms) + max(38.0, pulse_interval_ms + ltp_delay_ms + 5.0)
        amp_wrong = float(np.clip(max_amp_ua * 0.85 * wrong_prob, 0.0, max_amp_ua))
        for t_w in (t0, t0 + pulse_interval_ms):
            for idx, e_id in enumerate(wrong_pole_electrodes):
                _emit(float(t_w + electrode_stagger_ms * idx), e_id, round(amp_wrong, 4), "cw_wrong_ltd")
            for idx, e_id in enumerate(sensory_electrodes):
                _emit(float(t_w + ltd_lead_ms + electrode_stagger_ms * idx), e_id, round(amp_sens * 0.9, 4), "cw_wrong_ltd")
        cw_end = t0 + pulse_interval_ms + 10.0

    pulses.sort(key=lambda p: p.time_ms)
    total_phase_nc = sum(p.charge_per_phase_nc for p in pulses)
    fb_phase_nc = sum(p.charge_per_phase_nc for p in pulses if p.phase_role != "sensory")
    net_dc_nc = float(sum(p.net_dc_charge_nc for p in pulses))
    max_k = max((p.shannon_k(electrode_area_cm2) for p in pulses), default=-float("inf"))
    max_d = max((p.charge_density_uc_cm2(electrode_area_cm2) for p in pulses), default=0.0)
    max_q = max((p.charge_per_phase_nc for p in pulses), default=0.0)
    max_a = max((max(p.amplitude_ua, p.anodic_amplitude_ua or 0.0) for p in pulses), default=0.0)
    max_v = (
        max((p.peak_voltage_v(electrode_impedance_kohm) for p in pulses), default=0.0)
        if electrode_impedance_kohm is not None
        else 0.0
    )

    cic_ok = cic_limit is None or max_d <= cic_limit
    comp_ok = electrode_impedance_kohm is None or max_v <= max_compliance_v
    trial_dur_ms = float(max(cw_end + 15.0, t_free_ms + t_nudge_ms + t_tail_ms + 10.0 + t_anticausal_ms + 35.0))
    by_elec_times: Dict[int, List[float]] = {}
    for p in pulses:
        by_elec_times.setdefault(p.electrode_id, []).append(p.time_ms)
    max_inst_rate_hz = 0.0
    for ts_e in by_elec_times.values():
        if len(ts_e) >= 2:
            min_dt_ms = min(b - a for a, b in zip(ts_e[:-1], ts_e[1:]))
            if min_dt_ms > 1e-6:
                max_inst_rate_hz = max(max_inst_rate_hz, 1000.0 / min_dt_ms)
    if max_pulse_rate_hz is not None and not allow_unsafe_override and max_inst_rate_hz > float(max_pulse_rate_hz) + 1e-6:
        raise ValueError(
            f"Schedule instantaneous per-electrode pulse rate {max_inst_rate_hz:.1f} Hz exceeds "
            f"max_pulse_rate_hz={float(max_pulse_rate_hz):.1f} Hz"
        )
    mean_charge_rate = float(total_phase_nc / max(1e-6, trial_dur_ms * 1e-3))
    summary = {
        "n_pulses": float(len(pulses)),
        "total_charge_per_phase_nc": round(total_phase_nc, 4),
        "feedback_charge_per_phase_nc": round(fb_phase_nc, 4),
        "max_charge_per_phase_nc": round(max_q, 4),
        "max_charge_density_uc_cm2": round(max_d, 3),
        "mean_charge_rate_nc_per_sec": round(mean_charge_rate, 3),
        "max_electrode_pulse_rate_hz": round(max_inst_rate_hz, 2),
        "net_dc_charge_nc": round(net_dc_nc, 12),
        "max_amp_ua": round(max_a, 4),
        "max_shannon_k": round(max_k, 4) if math.isfinite(max_k) else -99.0,
        "max_compliance_v": round(max_v, 4),
        "electrode_area_cm2": float(electrode_area_cm2),
        "shannon_safe": float(1.0 if (max_k <= eff_max_k and max_a <= eff_max_amp) else 0.0),
        "cic_safe": float(1.0 if cic_ok else 0.0),
        "compliance_safe": float(1.0 if comp_ok else 0.0),
        "trial_duration_ms": trial_dur_ms,
    }
    return pulses, summary
