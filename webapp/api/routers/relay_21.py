"""Relay 21 (Distance) — impedance locus + AI fault analysis."""

import sys
import asyncio
from pathlib import Path
from functools import partial
from typing import Optional

import numpy as np
from fastapi import APIRouter, HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from ..schemas import (
    LocusAnalysisRequest, LocusResponse, LocusPoint, LocusDiagnostics,
    LocusBatchRequest, LocusBatchResponse,
    LocusEventsResponse,
    AIFaultFeatures, AIFaultResult,
)
from ..storage import load_analysis
from ..ml_predict import run_ml_prediction, extract_ml_features
from ..fault_detection import detect_fault_presence, _is_operate_status
from core.event_analysis import build_event_window
from core.fault_detector import _extract_line_tag
from core.line_selection import scope_payload

router = APIRouter(prefix="/api/analyze/21", tags=["relay-21"])


def _canonical_inception_idx(payload: dict, time: np.ndarray) -> tuple[int, str, float]:
    """Single source of truth for the fault-inception sample index.

    Returns (inception_idx, timing_source, timing_confidence). Falls back to
    index 0 with source "trigger_fallback"/"no_fault_evidence" when the
    canonical detector found no usable evidence — callers must not treat that
    as a detected inception.
    """
    window = build_event_window(payload)
    if window.inception_idx is not None and window.inception_idx < len(time):
        return window.inception_idx, window.method, window.confidence
    return 0, window.method, window.confidence

# Phase-to-channel mappings for each loop
LOOP_CHANNELS = {
    "ZA":  {"v": ["VA", "VAN", "UA"], "i": ["IA"], "phase": "A"},
    "ZB":  {"v": ["VB", "VBN", "UB"], "i": ["IB"], "phase": "B"},
    "ZC":  {"v": ["VC", "VCN", "UC"], "i": ["IC"], "phase": "C"},
    "ZAB": {"v": ["VAB", "UAB"], "i": ["IA", "IB"], "diff": True, "phases": ("A", "B")},
    "ZBC": {"v": ["VBC", "UBC"], "i": ["IB", "IC"], "diff": True, "phases": ("B", "C")},
    "ZCA": {"v": ["VCA", "UCA"], "i": ["IC", "IA"], "diff": True, "phases": ("C", "A")},
}


def _detect_active_line_tag(channels: list) -> Optional[str]:
    """Pick the line/circuit tag with the largest peak current in this
    record — same tag-extraction and scoring rule as
    core.fault_detector._detect_active_line_tag_from_currents, reimplemented
    here against the dict-shaped payload channels (that one takes parsed
    AnalogChannel objects).

    Why this matters: an external DFR CFG can record TWO lines side by side
    in one file (e.g. "IR BRINGIN 1" AND "IR BRINGIN 2" both present, one
    healthy, one faulted). Every channel finder below used to return the
    FIRST name/phase match regardless of which line it belonged to — for a
    real Mojosongo Bay Bringin #2 incident this meant the whole electrical
    summary (I peak, V sag, locus, report) silently described the healthy
    line while the actual fault (current at >5x CT nominal) was on the
    other one. Channels with no extractable tag (single-line CFGs, the
    overwhelming majority of records) are unaffected — this returns None
    and every finder below falls back to its original first-match
    behaviour."""
    scores: dict[str, float] = {}
    for ch in channels:
        if ch.get("measurement") != "current":
            continue
        canonical = (ch.get("canonical_name") or "").upper()
        if canonical not in ("IA", "IB", "IC"):
            continue
        samples = ch.get("samples") or []
        if not samples:
            continue
        tag = _extract_line_tag(ch.get("name") or "")
        if not tag:
            continue
        peak = float(np.max(np.abs(np.asarray(samples, dtype=float))))
        scores[tag] = scores.get(tag, 0.0) + peak
    if not scores:
        return None
    return max(scores.items(), key=lambda item: item[1])[0]


def _find_channel(channels, candidates: list[str], preferred_tag: Optional[str] = None) -> Optional[np.ndarray]:
    """Return samples for the first matching canonical name, preferring a
    channel tagged with ``preferred_tag`` (see _detect_active_line_tag) when
    more than one channel matches the same name/canonical_name."""
    wanted = {c.upper() for c in candidates}
    matches = []
    for ch in channels:
        canonical = (ch.get("canonical_name") or "").upper()
        name = (ch.get("name") or "").upper()
        if canonical in wanted or name in wanted:
            matches.append(ch)
    if not matches:
        return None
    if preferred_tag:
        tagged = [ch for ch in matches if _extract_line_tag(ch.get("name") or "") == preferred_tag]
        if tagged:
            return np.array(tagged[0]["samples"], dtype=float)
    return np.array(matches[0]["samples"], dtype=float)


def _secondary_impedance_scale(channels: list) -> float:
    """Convert primary ohms to relay secondary ohms: Zsec = Zpri * CT_ratio / VT_ratio."""
    vt_ratio = 1.0
    ct_ratio = 1.0
    for ch in channels:
        measurement = ch.get("measurement")
        primary = float(ch.get("ct_primary") or 1.0)
        secondary = float(ch.get("ct_secondary") or 1.0)
        if primary <= 0 or secondary <= 0:
            continue
        ratio = primary / secondary
        if measurement == "voltage" and ratio > 1.0 and vt_ratio == 1.0:
            vt_ratio = ratio
        elif measurement == "current" and ratio > 1.0 and ct_ratio == 1.0:
            ct_ratio = ratio

    return (ct_ratio / vt_ratio) if vt_ratio > 0 else 1.0


def _voltage_to_volts_scale(channels: list) -> float:
    """COMTRADE parser stores power-system voltages in kV; impedance math needs volts."""
    for ch in channels:
        if ch.get("measurement") != "voltage":
            continue
        unit = (ch.get("unit") or "").strip().lower()
        if unit == "kv":
            return 1000.0
        if unit == "mv":
            return 1_000_000.0
        return 1.0
    return 1.0


def _find_phase_channel(
    channels, measurement: str, phase: str, preferred_tag: Optional[str] = None,
) -> Optional[np.ndarray]:
    channel = _pick_phase_channel(channels, measurement, phase, preferred_tag)
    return None if channel is None else np.array(channel["samples"], dtype=float)


def _pick_phase_channel(
    channels, measurement: str, phase: str, preferred_tag: Optional[str] = None,
) -> Optional[dict]:
    """Phase voltage/current channel. An exact canonical-name (VA/IB/...) or
    phase-field match always wins; the loose name-suffix aliases ("...L2",
    "...2") are only a fallback for channels the normalizer couldn't name —
    a suffix digit is usually a LINE number ("VT R MJSNG2" is phase A of line
    2, not phase B), so letting it compete with exact matches returned the
    wrong phase on multi-line DFR records."""
    phase = phase.upper()
    aliases = {phase}
    if phase == "A":
        aliases.update({"L1", "1"})
    elif phase == "B":
        aliases.update({"L2", "2"})
    elif phase == "C":
        aliases.update({"L3", "3"})
    canonical_wanted = ("V" if measurement == "voltage" else "I") + phase

    exact = []
    loose = []
    for ch in channels:
        if ch.get("measurement") != measurement:
            continue
        ch_phase = (ch.get("phase") or "").upper()
        canonical = (ch.get("canonical_name") or "").upper()
        name = (ch.get("name") or "").upper()
        if canonical == canonical_wanted or ch_phase == phase:
            exact.append(ch)
        elif ch_phase in aliases or any(canonical.endswith(alias) or name.endswith(alias) for alias in aliases):
            loose.append(ch)
    matches = exact or loose
    if not matches:
        return None
    if preferred_tag:
        tagged = [ch for ch in matches if _extract_line_tag(ch.get("name") or "") == preferred_tag]
        if tagged:
            return tagged[0]
    return matches[0]


def _find_phase_voltage(channels, phase: str, preferred_tag: Optional[str] = None) -> Optional[np.ndarray]:
    return _find_phase_channel(channels, "voltage", phase, preferred_tag)


def _find_phase_current(channels, phase: str, preferred_tag: Optional[str] = None) -> Optional[np.ndarray]:
    return _find_phase_channel(channels, "current", phase, preferred_tag)


def _find_voltage_for_loop(channels, mapping: dict, preferred_tag: Optional[str] = None) -> Optional[np.ndarray]:
    direct = _find_channel(channels, mapping["v"], preferred_tag)
    if direct is not None:
        return direct.astype(float)

    phase = mapping.get("phase")
    if phase:
        return _find_phase_voltage(channels, phase, preferred_tag)

    phases = mapping.get("phases")
    if phases:
        left = _find_phase_voltage(channels, phases[0], preferred_tag)
        right = _find_phase_voltage(channels, phases[1], preferred_tag)
        if left is not None and right is not None:
            return left - right

    return None


def _fundamental_phasor(
    samples: np.ndarray, start: int, win: int, freq: float, sr: float,
    inception_idx: Optional[int] = None,
) -> complex:
    """Return the complex fundamental phasor for one analysis window.

    Uses half-cycle differencing (y[n] = x[n] - x[n-win/2]) before the DFT
    when a half-cycle of history is available. This is the classical
    decaying-DC rejection technique for digital relay phasor estimation
    (Sachdev & Baribeau 1979): a pure exponential DC term e^(-t/tau) is not
    periodic, so a rectangular one-cycle DFT alone leaks part of it into the
    fundamental estimate — differencing against a half-cycle-earlier sample
    cancels most of that leakage (verified numerically: ~60-70% error
    reduction for windows entirely after inception, across tau = 0.5-5
    cycles) while a genuine 50/60 Hz sinusoid is preserved exactly
    (x[n] - x[n-half] = 2*x[n], since cos(theta-pi) = -cos(theta)), just
    needing a 180 deg phase correction and a matching halved amplitude scale.

    Falls back to plain mean-removal (rectangular window) when:
    - the required half-cycle of history before `start` isn't available
      (e.g. the very first windows of a record), or
    - `inception_idx` is given and the reference window [start-half,
      start-half+win) straddles it — verified numerically that in this
      specific case (reference window itself contains the fault-inception
      step discontinuity) half-cycle differencing is LESS accurate than
      plain rectangular+mean-removal, because the "half-cycle-earlier"
      sample is no longer a clean pre-fault or post-fault reference. Once
      the reference window is entirely on one side of inception, the
      differencing technique is strictly better and is used.
    """
    segment = np.asarray(samples[start:start + win], dtype=float)
    if len(segment) != win:
        return complex(np.nan, np.nan)

    half = win // 2
    n = np.arange(win, dtype=float)
    kernel = np.exp(-1j * 2.0 * np.pi * freq * n / sr)

    ref_start = start - half
    ref_end = ref_start + win  # exclusive
    ref_straddles_inception = (
        inception_idx is not None and ref_start < inception_idx < ref_end
    )

    if ref_start >= 0 and not ref_straddles_inception:
        prev = np.asarray(samples[ref_start:ref_end], dtype=float)
        if len(prev) == win:
            diff = segment - prev
            # x[n]-x[n-half] = 2*x[n] for a pure fundamental (half-cycle = pi
            # phase shift) -> divide raw estimate by 2, then rotate +180 deg
            # to undo the sign flip from that same shift.
            phasor = 2.0 * np.mean(diff * kernel) / 2.0
            return phasor * np.exp(1j * np.pi)

    segment = segment - float(np.mean(segment))
    return complex(2.0 * np.mean(segment * kernel))


def _window_thd_ratio(segment: np.ndarray, freq: float, sr: float, win: int) -> float:
    """Harmonic-to-fundamental RMS ratio for one analysis window.

    A clean 50/60 Hz current has ~0 harmonic content. CT saturation distorts
    the secondary current with flat-topping during the saturated portion of
    each cycle, which shows up as strong harmonic content (predominantly
    2nd/3rd/5th) riding on the fundamental. This ratio (analogous to THD, but
    computed directly from RMS energy rather than per-harmonic FFT bins,
    since the analysis window is exactly one cycle) is a standard,
    inexpensive proxy for saturation severity — verified numerically: clean
    sinusoid -> ~0, 90% hard-clip -> ~4%, 70% hard-clip -> ~14%.
    """
    if len(segment) != win or win < 4:
        return 0.0
    centered = segment - float(np.mean(segment))
    n = np.arange(win, dtype=float)
    kernel = np.exp(-1j * 2.0 * np.pi * freq * n / sr)
    fund = 2.0 * np.mean(centered * kernel)
    fund_rms = abs(fund) / np.sqrt(2.0)
    total_rms = float(np.sqrt(np.mean(centered ** 2)))
    if fund_rms <= 1e-9:
        return 0.0
    harmonic_rms_sq = max(total_rms ** 2 - fund_rms ** 2, 0.0)
    return float(np.sqrt(harmonic_rms_sq) / fund_rms)


def _smooth_locus_values(values: np.ndarray, passes: int = 2) -> np.ndarray:
    """Small display smoother that preserves endpoints and broad shape."""
    if len(values) < 5:
        return values

    smoothed = values.astype(float).copy()
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=float)
    kernel = kernel / np.sum(kernel)
    for _ in range(passes):
        padded = np.pad(smoothed, (2, 2), mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")
    smoothed[0] = values[0]
    smoothed[-1] = values[-1]
    return smoothed


def _despike_locus(r_arr: np.ndarray, x_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replace isolated one-window jumps with local medians."""
    if len(r_arr) < 7:
        return r_arr, x_arr

    r = r_arr.astype(float).copy()
    x = x_arr.astype(float).copy()
    step_mag = np.sqrt(np.diff(r) ** 2 + np.diff(x) ** 2)
    finite = step_mag[np.isfinite(step_mag)]
    if finite.size == 0:
        return r, x

    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    threshold = max(med + 8.0 * mad, med * 6.0, 1.0)

    for idx in range(1, len(r) - 1):
        jump_in = step_mag[idx - 1]
        jump_out = step_mag[idx] if idx < len(step_mag) else 0.0
        neighbor_gap = float(np.hypot(r[idx + 1] - r[idx - 1], x[idx + 1] - x[idx - 1]))
        if jump_in > threshold and jump_out > threshold and neighbor_gap < threshold:
            r[idx] = float(np.median(r[idx - 1:idx + 2]))
            x[idx] = float(np.median(x[idx - 1:idx + 2]))

    return r, x


def _compute_locus(
    comtrade_data: dict,
    loop: str,
    k0: float = 0.0,
    k0_angle_deg: float = 0.0,
    invert_i: bool = False,
    ct_ratio_override: Optional[float] = None,
    vt_ratio_override: Optional[float] = None,
) -> tuple[list[dict], dict]:
    """Returns (points, diagnostics).

    diagnostics carries data-quality signals a credible locus needs to
    disclose rather than silently smooth over: how many analysis windows
    were evaluated vs kept after outlier/validity filtering
    (`windows_evaluated`, `windows_kept`, `retention_pct` — a low retention
    means most of the record's Z estimates were unreliable and the plotted
    trajectory rests on a small fraction of the data), whether CT saturation
    was detected in the fault-current waveform (`ct_saturation_suspected`,
    `ct_saturation_thd_ratio`), and whether the half-cycle-differencing
    DC-offset rejection was active (`dc_offset_corrected` — False only for
    the pre-computed-complex-samples code path, which bypasses windowed DFT
    entirely).
    """
    comtrade_data = scope_payload(comtrade_data)  # multi-line DFR record -> its disturbed line only
    channels = comtrade_data["analog_channels"]
    time = np.array(comtrade_data["time"])
    mapping = LOOP_CHANNELS.get(loop, LOOP_CHANNELS["ZA"])
    voltage_scale = _voltage_to_volts_scale(channels)
    inception_idx, _timing_source, _timing_confidence = (
        _canonical_inception_idx(comtrade_data, time) if len(time) >= 4 else (None, "", 0.0)
    )

    if ct_ratio_override is not None and vt_ratio_override is not None and vt_ratio_override > 0:
        secondary_scale = ct_ratio_override / vt_ratio_override
    else:
        secondary_scale = _secondary_impedance_scale(channels)

    # See _detect_active_line_tag docstring: an external DFR CFG can record
    # two lines side by side (e.g. "IR BRINGIN 1" / "IR BRINGIN 2"). Compute
    # once per record and thread through every channel lookup below so the
    # locus is always built from the line that actually faulted.
    active_tag = _detect_active_line_tag(channels)

    v = _find_voltage_for_loop(channels, mapping, active_tag)
    if v is None:
        raise HTTPException(status_code=422, detail=f"Could not find voltage channel for loop {loop}")

    i_channels = []
    for candidate in mapping["i"]:
        current = _find_channel(channels, [candidate], active_tag)
        if current is None and candidate.startswith("I") and len(candidate) >= 2:
            current = _find_phase_current(channels, candidate[-1], active_tag)
        i_channels.append(current)
    i_channels = [c for c in i_channels if c is not None]
    if not i_channels:
        raise HTTPException(status_code=422, detail=f"Could not find current channel(s) for loop {loop}")

    if mapping.get("diff") and len(i_channels) == 2:
        i = i_channels[0] - i_channels[1]
    else:
        i = i_channels[0]

    if invert_i:
        i = -i

    if np.iscomplexobj(v) or np.iscomplexobj(i):
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(np.abs(i) > 0.01, (v * voltage_scale / i) * secondary_scale, np.nan + 1j * np.nan)
        r = np.real(z)
        x = np.imag(z)
    else:
        freq = float(comtrade_data.get("frequency", 50.0))
        sr = 1.0 / (time[1] - time[0]) if len(time) > 1 else 1000.0
        win = max(1, int(sr / freq))  # one cycle window
        step = max(1, win // 16)
        i_max_global = float(np.max(np.abs(i))) if len(i) > 0 else 1.0
        min_i = max(0.01, i_max_global * 0.01)
        k0_complex = k0 * np.exp(1j * np.radians(k0_angle_deg))
        i_n = None
        if loop in ("ZA", "ZB", "ZC") and k0 != 0.0:
            i_n = _find_channel(channels, ["IN", "I0", "3I0", "IRESIDUAL", "IEN", "IE", "IR"], active_tag)
            if i_n is None:
                ia = _find_phase_current(channels, "A", active_tag)
                ib = _find_phase_current(channels, "B", active_tag)
                ic = _find_phase_current(channels, "C", active_tag)
                if ia is not None and ib is not None and ic is not None:
                    i_n = ia + ib + ic
        r_list, x_list, t_list, thd_list = [], [], [], []
        windows_evaluated = 0
        for k in range(win - 1, len(time), step):
            s = k - win + 1
            v_w = v[s:k+1]
            i_w = i[s:k+1]
            if len(v_w) < 2 or np.max(np.abs(i_w)) < min_i:
                continue
            windows_evaluated += 1
            v_ph = _fundamental_phasor(v * voltage_scale, s, win, freq, sr, inception_idx)
            i_ph = _fundamental_phasor(i, s, win, freq, sr, inception_idx)
            if i_n is not None and len(i_n) == len(i):
                i_ph = i_ph + k0_complex * _fundamental_phasor(i_n, s, win, freq, sr, inception_idx)
            if not np.isfinite(abs(v_ph)) or not np.isfinite(abs(i_ph)) or abs(i_ph) < min_i:
                continue
            z = (v_ph / i_ph) * secondary_scale
            r_list.append(float(np.real(z)))
            x_list.append(float(np.imag(z)))
            t_list.append(float(time[k]))
            # Only meaningful once the fault current is actually flowing —
            # pre-fault load current has no saturation to speak of, and
            # scoring it would dilute the fault-window saturation signal.
            if inception_idx is None or k >= inception_idx:
                thd_list.append(_window_thd_ratio(i[s:k + 1], freq, sr, win))

        windows_kept_after_min_i = len(r_list)

        # IQR outlier removal on |Z| — drops wild inception transients
        # without killing valid fault points the way R² filtering does.
        if r_list:
            r_arr = np.array(r_list)
            x_arr = np.array(x_list)
            z_mag = np.sqrt(r_arr ** 2 + x_arr ** 2)
            q25, q75 = np.percentile(z_mag, 25), np.percentile(z_mag, 75)
            iqr = q75 - q25
            fence = q75 + 4.0 * iqr  # 4× IQR keeps most valid points
            mask = z_mag <= fence
            r_arr, x_arr = r_arr[mask], x_arr[mask]
            time = np.array(t_list)[mask]
            r_arr, x_arr = _despike_locus(r_arr, x_arr)
            r_arr = _smooth_locus_values(r_arr)
            x_arr = _smooth_locus_values(x_arr)
        else:
            r_arr = x_arr = np.array([])
            time = np.array([])
        r, x = r_arr, x_arr

    points = []
    for k in range(len(time)):
        rv, xv = float(r[k]), float(x[k])
        if np.isnan(rv) or np.isnan(xv):
            continue
        if abs(rv) > 1_000_000 or abs(xv) > 1_000_000:
            continue
        points.append({"t": float(time[k]), "r": rv, "x": xv})

    if np.iscomplexobj(v) or np.iscomplexobj(i):
        # Pre-computed complex COMTRADE (e.g. synthetic/replay sources) skip
        # the DFT windowing path entirely, so none of the per-window
        # diagnostics below apply.
        diagnostics = {
            "windows_evaluated": len(points),
            "windows_kept": len(points),
            "retention_pct": 100.0 if points else 0.0,
            "ct_saturation_suspected": False,
            "ct_saturation_thd_ratio": 0.0,
            "dc_offset_corrected": False,
        }
    else:
        retention_pct = (
            round(100.0 * len(points) / windows_kept_after_min_i, 1)
            if windows_kept_after_min_i > 0 else 0.0
        )
        thd_arr = np.array(thd_list) if thd_list else np.array([])
        # Threshold chosen from numerical calibration: a clean sinusoid scores
        # ~0, a mild (90%) hard-clip ~4%, a severe (70%) hard-clip ~14%. 6%
        # sits above normal fault-current harmonic content (CT/VT transients,
        # non-linear loads) but below the mild-saturation case, erring toward
        # not crying wolf on ordinary fault waveforms.
        sat_fraction = float(np.mean(thd_arr > 0.06)) if len(thd_arr) > 0 else 0.0
        diagnostics = {
            "windows_evaluated": windows_evaluated,
            "windows_kept": len(points),
            "retention_pct": retention_pct,
            # Flag only when a meaningful share of fault-window samples show
            # high harmonic content — a single noisy window shouldn't trigger
            # a saturation warning on an otherwise clean record.
            "ct_saturation_suspected": bool(sat_fraction > 0.2),
            "ct_saturation_thd_ratio": round(float(np.max(thd_arr)), 4) if len(thd_arr) > 0 else 0.0,
            "dc_offset_corrected": True,
        }

    return points, diagnostics


def _extract_features_from_payload(payload: dict) -> dict:
    """Auto-extract fault analysis features from a stored COMTRADE payload."""
    payload = scope_payload(payload)
    channels = payload.get("analog_channels", [])
    time = np.array(payload.get("time", []))

    empty = {
        "fault_inception_angle_deg": 0.0,
        "fault_duration_ms": 0.0,
        "prefault_load_a": 0.0,
        "impedance_at_trip_ohm": None,
        "waveform_asymmetry": 0.0,
        "dc_offset": 0.0,
        "ar_result": None,
    }

    if len(time) < 4:
        return empty

    frequency = float(payload.get("frequency") or 50)
    electrical = _compute_electrical_params(payload)
    phase = electrical.get("reference_phase")
    if phase is None or frequency <= 0:
        return empty
    active_tag = _detect_active_line_tag(channels)
    i = _find_phase_current(channels, phase, active_tag)
    if i is None:
        return empty

    window = build_event_window(payload)
    inception = window.inception_time_ms / 1000
    pre = i[(time >= inception - 1 / frequency) & (time < inception)]
    pre_rms = float(np.sqrt(np.mean(pre ** 2))) if inception - time[0] >= 1 / frequency and len(pre) >= 4 else 0.0
    shared = extract_ml_features(payload, "21", event_window=window)
    fault_duration_ms = shared["fault_duration_ms"]
    fia_deg = shared["inception_angle_degrees"]

    # DC offset and asymmetry from first fault cycle
    stop = inception + 1 / frequency
    if window.clearing_time_ms is not None:
        stop = min(stop, window.clearing_time_ms / 1000)
    fw = i[(time >= inception) & (time < stop)]
    dc_offset, asymmetry = 0.0, 0.0
    if len(fw) > 4:
        dc_component = float(np.mean(fw))
        ac_amp = float(np.sqrt(2) * np.sqrt(np.mean(fw ** 2)))
        dc_offset = float(np.clip(dc_component / ac_amp, -1.0, 1.0)) if ac_amp > 0 else 0.0
        pos, neg = float(np.max(fw)), float(np.min(fw))
        denom = pos + abs(neg)
        asymmetry = abs(pos - abs(neg)) / denom if denom > 0 else 0.0

    impedance_ohm = electrical.get("z_stable_ohm")
    ar_result = electrical.get("ar_status")
    if ar_result not in {"successful", "failed"}:
        ar_result = None

    return {
        "fault_inception_angle_deg": round(fia_deg, 1),
        "fault_duration_ms": round(max(fault_duration_ms, 0.0), 1),
        "prefault_load_a": round(pre_rms, 2),
        "impedance_at_trip_ohm": impedance_ohm,
        "waveform_asymmetry": round(asymmetry, 3),
        "dc_offset": round(dc_offset, 3),
        "ar_result": ar_result,
    }


def _episode_electrical_metrics(payload: dict, window) -> list[dict]:
    """Measure each phase on complete cycles of each recorded fault episode."""
    channels = payload.get("analog_channels", [])
    time = np.asarray(payload.get("time", []), dtype=float)
    frequency = float(payload.get("frequency") or 50)
    if (len(time) < 4 or not np.isfinite(frequency) or frequency <= 0
            or not np.isfinite(time).all() or np.any(np.diff(time) <= 0) or not window.fault_episodes):
        return []
    period = 1 / frequency
    tag = _detect_active_line_tag(channels)
    phases = {
        phase: (_pick_phase_channel(channels, "voltage", phase, tag),
                _pick_phase_channel(channels, "current", phase, tag))
        for phase in ("A", "B", "C")
    }
    phase_values = {
        phase: tuple(np.asarray(ch["samples"], dtype=float) if ch is not None and
                     len(ch["samples"]) == len(time) else None for ch in pair)
        for phase, pair in phases.items()
    }
    # A later episode can start on a dead line. Use the last healthy
    # pre-event cycle as the reference for all episodes of this recording.
    first_start = window.fault_episodes[0]["inception_time_ms"] / 1000
    baseline = (time >= first_start - period) & (time < first_start)
    baseline_available = window.method != "dead_time_recording" and first_start - time[0] >= period

    trips = []
    for channel in payload.get("status_channels", []):
        if not _is_operate_status(str(channel.get("name") or "")):
            continue
        values = np.asarray(channel.get("samples", [])[:len(time)]) != 0
        trips.extend(time[np.flatnonzero(~values[:-1] & values[1:]) + 1])
    result = []
    for episode in window.fault_episodes:
        start = episode["inception_time_ms"] / 1000
        clearing = episode.get("clearing_time_ms")
        end = min(clearing / 1000, time[-1]) if clearing is not None else None
        trip = min((at for at in trips if at >= start and (end is None or at <= end)), default=None)
        stop = min(end, trip) if end is not None and trip is not None else end if end is not None else trip
        segments = []
        if stop is not None:
            # Try a full cycle starting at +1 cycle, then +1.5 cycles.
            # Select the later qualified cycle, closest to trip.
            for delay in (1.5, 1.0):
                cycle_start = start + delay * period
                if cycle_start + period > stop + 1e-9:
                    continue
                mask = (time >= cycle_start) & (time < cycle_start + period)
                if np.count_nonzero(mask) < 4:
                    continue
                # Interpolate onto a uniform full cycle for the DFT, including
                # records whose sampling rate changes inside the episode.
                lo = np.searchsorted(time, cycle_start)
                hi = np.searchsorted(time, stop, side="left")
                count = np.count_nonzero(mask)
                grid = cycle_start + np.arange(count) * period / count
                if grid[-1] > time[hi - 1] + 1e-9:
                    continue
                indices = slice(max(0, lo - 1), min(hi, np.searchsorted(time, grid[-1]) + 1))
                basis = np.exp(-2j * np.pi * frequency * (grid - cycle_start))
                segments.append((cycle_start, indices, grid, basis))
        data = {}
        current_phasors = {}
        for phase, (voltage, current) in phase_values.items():
            values = {}
            data[phase] = values
            if end is None or end <= start:
                continue
            fault = (time >= start) & (time < end)
            if current is not None and fault.any() and np.isfinite(current[fault]).all():
                values["i_peak_a"] = round(float(np.max(np.abs(current[fault]))), 2)
            if voltage is not None and baseline_available and baseline.sum() >= 4 and fault.any():
                pre_rms = float(np.sqrt(np.mean(voltage[baseline] ** 2)))
                vt_primary = float(phases[phase][0].get("ct_primary") or 0)
                voltage_scale = 1 if str(phases[phase][0].get("unit", "kV")).upper() == "V" else 1000
                nominal = vt_primary / (voltage_scale * np.sqrt(3))
                fault_rms = float(np.sqrt(np.mean(voltage[fault] ** 2)))
                if pre_rms > max(1e-9, nominal * 0.2) and np.isfinite(fault_rms):
                    values["v_sag_pct"] = round(max(0.0, (1 - fault_rms / pre_rms) * 100), 1)
            impedances = []
            for cycle_start, indices, grid, basis in segments:
                if current is None:
                    break
                i = np.mean(np.interp(grid, time[indices], current[indices]) * basis)
                if not np.isfinite(i):
                    continue
                current_phasors.setdefault(cycle_start, {})[phase] = i * np.sqrt(2)
                if voltage is not None and abs(i) > 0.1:
                    v = np.mean(np.interp(grid, time[indices], voltage[indices]) * basis)
                    if np.isfinite(v):
                        voltage_scale = 1 if str(phases[phase][0].get("unit", "kV")).upper() == "V" else 1000
                        impedances.append((cycle_start, voltage_scale * v / i))
            if impedances:
                cycle_start, z = impedances[0]
                values.update(z_stable_ohm=round(float(abs(z)), 2),
                              z_min_ohm=round(float(min(abs(z) for _, z in impedances)), 2),
                              r_at_fault_ohm=round(float(z.real), 2),
                              x_at_fault_ohm=round(float(z.imag), 2),
                              z_angle_deg=round(float(np.angle(z, deg=True)), 1),
                              impedance_window_start_ms=round(cycle_start * 1000, 2))
                if z.imag != 0:
                    values["rx_ratio"] = round(float(z.real / z.imag), 3)
        faulted = [phase for phase in (episode.get("faulted_phases") or []) if phase in data]
        reference = max((phase for phase in faulted if "i_peak_a" in data[phase]),
                        key=lambda phase: data[phase]["i_peak_a"], default=None)
        symmetrical = {}
        for phasors in current_phasors.values():
            if len(phasors) != 3:
                continue
            ia, ib, ic = (phasors[phase] for phase in "ABC")
            rotation = np.exp(2j * np.pi / 3)
            symmetrical = {"i_zero_seq_a": round(float(abs(ia + ib + ic) / 3), 2),
                           "i_pos_seq_a": round(float(abs(ia + rotation * ib + rotation**2 * ic) / 3), 2),
                           "i_neg_seq_a": round(float(abs(ia + rotation**2 * ib + rotation * ic) / 3), 2)}
            break
        result.append({"episode_index": episode["episode_index"], "reference_phase": reference,
                       "symmetrical_components": symmetrical,
                       "inception_time_ms": episode["inception_time_ms"], "trip_time_ms": trip * 1000 if trip is not None else None,
                       "clearing_time_ms": clearing, "phases": data})
    return result


def _compute_electrical_params(payload: dict) -> dict:
    """Expose episode measurements with first-episode fields for existing panels."""
    payload = scope_payload(payload)
    window = build_event_window(payload)
    det = detect_fault_presence(payload)
    if det.no_fault:
        return {
            "no_fault": True,
            "no_fault_reasons": det.reasons,
            "peak_to_prefault_ratio": det.peak_to_prefault_ratio,
            "i0_i1_ratio": det.i0_i1_ratio,
            "i2_i1_ratio": det.i2_i1_ratio,
        }
    episodes = _episode_electrical_metrics(payload, window)
    sequence = window.sequence or {}
    attempts = sequence.get("reclose_attempts") or []
    result = {"no_fault": False, "episodes": episodes, "reclose_attempts": attempts,
              "timing_source": window.method, "timing_confidence": round(window.confidence, 3),
              "ar_status": sequence.get("restoration_outcome"),
              "impedance_kind": "phase_apparent_uncompensated",
              "impedance_note": "Impedansi semu fasa. Evaluasi loop tanah memerlukan kompensasi residual."}
    if not episodes:
        return result
    first = episodes[0]
    phase = first["reference_phase"]
    result.update(first["phases"].get(phase, {}))
    result.update(first["symmetrical_components"])
    result.update(reference_phase=phase, inception_time_ms=first["inception_time_ms"],
                  trip_time_ms=first["trip_time_ms"], fault_duration_ms=window.fault_duration_ms,
                  ar_dead_time_ms=attempts[0]["dead_time_ms"] if attempts else None)
    if first["trip_time_ms"] is not None:
        result["trip_time_source"] = "soe"
    for name, metrics in first["phases"].items():
        if "i_peak_a" in metrics:
            result[f"i_peak_i{name.lower()}_a"] = metrics["i_peak_a"]
    return result


def _evidence_based_fault_phases(payload: dict, row: dict) -> tuple[list[str], bool]:
    """Combined-evidence fault-phase determination — replaces a single
    waveform-amplitude threshold (which can't tell a genuine multi-phase
    fault apart from one healthy phase's mutual-coupling current, e.g. a
    real Kebumen-Gombong SLG-R record whose small IC perturbation used to
    get reported as a second faulted phase, C).

    Ground involvement (``to_ground``) is decided from 3I0/I1 alone — that
    ratio genuinely does distinguish "ground is/isn't part of this fault"
    (confirmed: an SLG and a DLG both show high 3I0; an LL fault does not).
    It does NOT and must not decide WHICH phase(s) are involved — that
    needs per-phase evidence, combined:

    - Digital trip/pole-open phase(s) (``digital_trip_phases`` /
      ``digital_cb_open_phases``): the relay's own operate decision — the
      strongest available evidence when present.
    - Per-phase ground-loop impedance magnitude (|V_phase / (I_phase +
      K0*3I0)|, K0=1 as a rough discriminator, not a calibrated relay
      setting): the loop actually seeing the fault has a small |Z|; a
      healthy phase's loop, even with some mutual-coupling current, sits
      far outside — this is the loop-comparison the source analysis
      argued for (Z_RG vs Z_TG), reusing the exact V/I phasor machinery
      _compute_locus already uses rather than re-deriving fault impedance
      from scratch.
    - Reclose evidence (single-pole AR success on a specific phase) is
      used ONLY as an optional corroborating boost, never as a
      requirement — a record can be truncated before reclose completes
      (or have no AR at all) and still be a perfectly clear single-phase
      fault; treating "no reclose evidence" as evidence AGAINST a phase
      would penalize truncated-but-otherwise-clear records for a gap in
      the recording, not a gap in the fault. Mirrors the same absence-is-
      not-evidence stance core/fault_detector.py already takes for
      truncated AR sequences (returns None, not False).

    Falls back to the plain per-phase amplitude threshold (previous
    behavior) when there isn't enough of the above evidence to do better
    (e.g. no voltage channels, single-line CFG without a residual current
    channel or computable 3I0) — never raises, never silently guesses past
    what the record actually supports.
    """
    payload = scope_payload(payload)
    channels = payload.get("analog_channels", [])
    time = np.array(payload.get("time", []))
    freq = float(payload.get("frequency", 50.0))
    if len(time) < 4:
        phases_str = row.get("faulted_phases", "") or "A"
        return [p for p in phases_str.split("+") if p], bool(row.get("is_ground_fault", False))

    to_ground = bool(row.get("is_ground_fault", False))

    active_tag = _detect_active_line_tag(channels)
    inception_idx, _src, _conf = _canonical_inception_idx(payload, time)
    sr = 1.0 / (time[1] - time[0]) if len(time) > 1 else freq * 20.0
    win = max(1, int(round(sr / freq)))
    voltage_scale = _voltage_to_volts_scale(channels)

    va = _find_phase_voltage(channels, "A", active_tag)
    vb = _find_phase_voltage(channels, "B", active_tag)
    vc = _find_phase_voltage(channels, "C", active_tag)
    ia = _find_phase_current(channels, "A", active_tag)
    ib = _find_phase_current(channels, "B", active_tag)
    ic = _find_phase_current(channels, "C", active_tag)
    i_n = _find_channel(channels, ["IN", "I0", "3I0", "IRESIDUAL", "IEN", "IE", "IR"], active_tag)
    if i_n is None and ia is not None and ib is not None and ic is not None:
        i_n = ia + ib + ic

    have_voltage = va is not None and vb is not None and vc is not None
    have_current = ia is not None and ib is not None and ic is not None

    if not have_current:
        phases_str = row.get("faulted_phases", "") or "A"
        return [p for p in phases_str.split("+") if p], to_ground

    # Evaluate one cycle a short way into the fault — same convention as
    # _compute_electrical_params (inception + win), avoids the inception
    # transient itself.
    s = min(inception_idx + win, max(0, len(time) - win))
    k0 = complex(1.0, 0.0)  # rough discriminator only — not a calibrated relay K0 setting.

    def _loop_z(v_arr, i_arr) -> Optional[complex]:
        if v_arr is None or i_arr is None:
            return None
        v_ph = _fundamental_phasor(v_arr * voltage_scale, s, win, freq, sr, inception_idx)
        i_ph = _fundamental_phasor(i_arr, s, win, freq, sr, inception_idx)
        if i_n is not None and len(i_n) == len(i_arr):
            i_ph = i_ph + k0 * _fundamental_phasor(i_n, s, win, freq, sr, inception_idx)
        if not np.isfinite(abs(v_ph)) or not np.isfinite(abs(i_ph)) or abs(i_ph) < 1e-9:
            return None
        return v_ph / i_ph

    z_by_phase: dict[str, Optional[complex]] = {}
    if have_voltage:
        z_by_phase = {"A": _loop_z(va, ia), "B": _loop_z(vb, ib), "C": _loop_z(vc, ic)}

    peak_current = {
        phase: float(np.max(np.abs(arr[inception_idx: inception_idx + win])))
        for phase, arr in (("A", ia), ("B", ib), ("C", ic))
        if arr is not None and len(arr) > inception_idx
    }
    digital_trip = set(row.get("digital_trip_phases") or [])
    digital_cb_open = set(row.get("digital_cb_open_phases") or [])
    digital_cb_close = set(row.get("digital_cb_close_phases") or [])  # reclose corroboration only

    support: dict[str, float] = {"A": 0.0, "B": 0.0, "C": 0.0}
    STRONG, MODERATE, WEAK = 3.0, 1.5, 0.5

    for phase in "ABC":
        if phase in digital_trip:
            support[phase] += STRONG
        if phase in digital_cb_open:
            support[phase] += STRONG
        if phase in digital_cb_close:
            # Corroboration only — reclosing this phase means it was the one
            # that opened, reinforcing (never substituting for) the trip
            # evidence above. Absence of this (no AR, or record truncated
            # before reclose) intentionally contributes nothing either way.
            support[phase] += WEAK

    z_mags = {p: abs(z) for p, z in z_by_phase.items() if z is not None}
    if len(z_mags) >= 2:
        min_z = min(z_mags.values())
        for phase, mag in z_mags.items():
            # A loop within 2x the smallest |Z| is "also consistent with
            # seeing the fault" (matches the source analysis's "both ground
            # loops consistent -> DLG candidate" case); anything further out
            # reads as the healthy phase's mutual-coupling residue.
            if mag <= min_z * 2.0:
                support[phase] += STRONG if mag <= min_z * 1.2 else MODERATE

    if peak_current:
        max_i = max(peak_current.values())
        if max_i > 0:
            for phase, i_mag in peak_current.items():
                if i_mag >= max_i * 0.5:
                    support[phase] += MODERATE
                elif i_mag >= max_i * 0.15:
                    support[phase] += WEAK

    # A phase needs at least one piece of real (non-corroboration-only)
    # evidence to be included — pure reclose evidence with nothing else
    # backing a phase isn't enough on its own.
    has_primary_evidence = {
        phase: (phase in digital_trip or phase in digital_cb_open or z_mags.get(phase) is not None
                or phase in peak_current)
        for phase in "ABC"
    }
    threshold = STRONG  # requires at least one strong signal, or two moderate ones
    faulted = sorted(
        phase for phase in "ABC"
        if has_primary_evidence[phase] and support[phase] >= threshold
    )

    if not faulted:
        # Not enough combined evidence to improve on the plain threshold —
        # fall back rather than report nothing.
        phases_str = row.get("faulted_phases", "") or "A"
        return [p for p in phases_str.split("+") if p], to_ground

    return faulted, to_ground


def _compute_fault_classification(payload: dict) -> dict:
    """Derive fault type code, phases, zone, trip and timing for the Jenis Gangguan panel."""
    payload = scope_payload(payload)
    time = np.array(payload.get("time", []))
    empty = {
        "fault_code": "Unknown",
        "phases": [],
        "phases_label": "-",
        "to_ground": False,
        "trip_type": None,
        "zone": None,
        "prefault_ms": 0.0,
        "fault_ms": 0.0,
        "total_ms": 0.0,
        "ar_status": None,
    }
    if len(time) < 4:
        return empty

    # Shared no-fault gate: if no real fault is present, don't report a fault
    # type/phase/timing — that would contradict the AI panel and the physics.
    det = detect_fault_presence(payload)
    if det.no_fault:
        return {
            **empty,
            "fault_code": "NONE",
            "no_fault": True,
            "total_ms": round(float((time[-1] - time[0]) * 1000), 1),
        }

    row = extract_ml_features(payload, "21")
    window = build_event_window(payload)
    total_ms = round(float((time[-1] - time[0]) * 1000), 1)
    fault_ms = float(row.get("fault_duration_ms", 0) or 0)
    prefault_ms = max(0.0, round(total_ms - fault_ms, 1))

    # F4 is the shared reasoning chain used by the record, incident and report.
    # Import locally: fault_reasoning itself uses our phasor helpers.
    from ..record_analysis import build_record_analysis

    reasoning = build_record_analysis("fault-classification", payload).reasoning
    phase_conclusion = next(
        (c for c in reasoning.get("conclusions", []) if c.get("key") == "phases"), {}
    )
    phase_value = phase_conclusion.get("value") or {}
    phases = [p for p in phase_value.get("phases", []) if p in ("A", "B", "C")]
    to_ground = bool(phase_value.get("ground", False))
    n_phases = len(phases)

    if n_phases >= 3:
        fault_code = "3Ph"
    elif n_phases == 2 and to_ground:
        fault_code = "DLG"
    elif n_phases == 2:
        fault_code = "LL"
    elif n_phases == 1 and to_ground:
        fault_code = "SLG"
    else:
        fault_code = "SL" if n_phases == 1 else "Unknown"

    trip_type = row.get("trip_type") or None
    if trip_type == "unknown":
        trip_type = None
    zone = row.get("zone_operated") or None

    ar_ok = row.get("reclose_successful")
    ar_status = "successful" if ar_ok is True else ("failed" if ar_ok is False else None)
    phases_label = "+".join(phases) + ("-N" if to_ground and n_phases < 3 else "")

    return {
        "fault_code": fault_code,
        "phases": phases,
        "phases_label": phases_label if phases_label else "-",
        "to_ground": to_ground,
        "trip_type": trip_type,
        "zone": zone,
        "prefault_ms": prefault_ms,
        "fault_ms": fault_ms,
        "total_ms": total_ms,
        "ar_status": ar_status,
        "no_fault": False,
        "timing_source": window.method,
        "timing_confidence": round(window.confidence, 3),
    }


def _inception_idx_from_payload(payload: dict) -> tuple[np.ndarray, int]:
    """Canonical fault-inception index, shared with electrical-params,
    extract-features, and AI feature extraction so locus-event / SOE rel_ms
    always aligns with the inception marker shown on the waveform plot."""
    time = np.array(payload.get("time", []))
    if len(time) < 4:
        return time, 0
    inception_idx, _timing_source, _timing_confidence = _canonical_inception_idx(payload, time)
    return time, inception_idx


# Curated key-event classification. Only protection-relevant channels become
# locus markers — full SOE stays in the dedicated SOE table.
_LOCUS_EVENT_RULES = [
    # (category, short label, substring keywords, regex keywords) — first rule
    # whose substring OR regex matches the upper-cased channel name wins.
    ("zone",     "Zone",  ["ZONE 1", "ZONE1", "ZONE 2", "ZONE2", "ZONE 3", "ZONE3"],
                          [r"\bZ[123]\b"]),
    ("trip",     "Trip",  ["TRIP", "OPRT", "OPERATE", "TRIPPING"], []),
    ("comms",    "Chan",  ["CHAN RECV", "CHAN. RECV", "SIG. SEND", "SIG SEND",
                           "DIST. CHAN", "CARRIER", "POTT", "PUTT"], []),
    ("reclose",  "AR",    ["A/R", "AR ", "RECLOS", "A R ", "AUTORECLOSE"],
                          [r"\b79\b"]),
    ("breaker",  "CB",    ["CB AUX", "52-A", "52A", "52-B", "52B",
                           "CB OPEN", "CB CLOSE", "PMT", "BREAKER"], []),
]


def _classify_locus_event(name: str) -> Optional[tuple[str, str]]:
    import re as _re
    upper = name.upper()
    for category, label, keywords, patterns in _LOCUS_EVENT_RULES:
        if any(kw in upper for kw in keywords):
            return category, label
        if any(_re.search(p, upper) for p in patterns):
            return category, label
    return None


def _compute_full_soe_events(payload: dict) -> dict:
    """All digital channel state transitions, anchored to fault inception.

    Unlike _compute_locus_events (which only keeps protection-relevant
    channels for the impedance overlay), this emits every 0<->1 transition
    across every digital channel — used by the PDF report's SOE table.
    On a multi-line DFR record only the analysed line's (and common) channels
    are listed.
    """
    payload = scope_payload(payload)
    time, inception_idx = _inception_idx_from_payload(payload)
    if len(time) == 0:
        return {"inception_time_ms": None, "events": [], "timing_source": "insufficient_data", "timing_confidence": 0.0}

    window = build_event_window(payload)
    inception_s = float(time[inception_idx]) if inception_idx < len(time) else float(time[0])
    events: list[dict] = []

    for sch in payload.get("status_channels", []):
        name = str(sch.get("name", "") or "").strip()
        if not name:
            continue
        samples = sch.get("samples") or []
        n = min(len(samples), len(time))
        if n < 2:
            continue

        classified = _classify_locus_event(name)
        if classified is not None:
            category, label = classified
        else:
            category, label = "other", ""

        prev = int(samples[0])
        for idx in range(1, n):
            val = int(samples[idx])
            if val != prev:
                t_s = float(time[idx])
                events.append({
                    "time_ms": round(t_s * 1000.0, 2),
                    "rel_ms": round((t_s - inception_s) * 1000.0, 2),
                    "channel": name,
                    "state": val,
                    "category": category,
                    "label": label,
                })
            prev = val

    events.sort(key=lambda e: (e["time_ms"], e["channel"]))
    return {
        "inception_time_ms": round(inception_s * 1000.0, 2),
        "events": events,
        "timing_source": window.method,
        "timing_confidence": round(window.confidence, 3),
    }


def _compute_locus_events(payload: dict) -> dict:
    """Curated digital events with timestamps, anchored to fault inception."""
    payload = scope_payload(payload)
    time, inception_idx = _inception_idx_from_payload(payload)
    if len(time) == 0:
        return {"inception_time_ms": None, "events": [], "timing_source": "insufficient_data", "timing_confidence": 0.0}

    window = build_event_window(payload)
    inception_s = float(time[inception_idx]) if inception_idx < len(time) else float(time[0])
    events: list[dict] = []

    for sch in payload.get("status_channels", []):
        name = str(sch.get("name", "") or "")
        classified = _classify_locus_event(name)
        if classified is None:
            continue
        category, label = classified
        samples = sch.get("samples") or []
        n = min(len(samples), len(time))
        if n < 2:
            continue
        prev = int(samples[0])
        for idx in range(1, n):
            val = int(samples[idx])
            if val != prev:
                t_s = float(time[idx])
                events.append({
                    "time_ms": round(t_s * 1000.0, 2),
                    "rel_ms": round((t_s - inception_s) * 1000.0, 2),
                    "channel": name,
                    "state": val,
                    "category": category,
                    "label": label,
                })
            prev = val

    events.sort(key=lambda e: (e["time_ms"], e["channel"]))
    return {
        "inception_time_ms": round(inception_s * 1000.0, 2),
        "events": events,
        "timing_source": window.method,
        "timing_confidence": round(window.confidence, 3),
    }


@router.get("/fault-classification")
async def fault_classification(analysis_id: str):
    """Classify fault type, phases, zone and trip for the Jenis Gangguan panel."""
    payload = load_analysis(analysis_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Analysis session not found or expired.")
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _compute_fault_classification, payload)
    return result


@router.get("/electrical-params")
async def electrical_params(analysis_id: str):
    """Compute extended electrical parameters for the fault analysis panel."""
    payload = load_analysis(analysis_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Analysis session not found or expired.")
    loop = asyncio.get_event_loop()
    params = await loop.run_in_executor(None, _compute_electrical_params, payload)
    return params


@router.get("/extract-features")
async def extract_features(analysis_id: str):
    """Auto-extract fault features from stored COMTRADE data."""
    payload = load_analysis(analysis_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Analysis session not found or expired.")
    loop = asyncio.get_event_loop()
    features = await loop.run_in_executor(None, _extract_features_from_payload, payload)
    return features


@router.get("/locus-events", response_model=LocusEventsResponse)
async def locus_events(analysis_id: str):
    """Curated key digital events (trip/zone/AR/CB/comms) with timestamps,
    used to overlay the protection sequence along the impedance locus."""
    payload = load_analysis(analysis_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Analysis session not found or expired.")
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _compute_locus_events, payload)
    return result


@router.get("/full-soe", response_model=LocusEventsResponse)
async def full_soe(analysis_id: str):
    """All digital channel transitions for the PDF report SOE table."""
    payload = load_analysis(analysis_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Analysis session not found or expired.")
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _compute_full_soe_events, payload)
    return result


@router.post("/locus", response_model=LocusResponse)
async def compute_locus(body: LocusAnalysisRequest):
    """Compute impedance locus (R-X trajectory) for the selected loop."""
    payload = load_analysis(body.analysis_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Analysis session not found or expired.")
    if detect_fault_presence(payload).no_fault:
        return LocusResponse(loop=body.loop, points=[], zones=body.zones, fault_inception_idx=None)

    loop = asyncio.get_event_loop()
    points, diagnostics = await loop.run_in_executor(
        None, partial(
            _compute_locus, payload, body.loop,
            body.k0, body.k0_angle_deg, body.invert_i,
            body.ct_ratio_override, body.vt_ratio_override,
        )
    )
    return LocusResponse(
        loop=body.loop,
        points=[LocusPoint(**p) for p in points],
        zones=body.zones,
        fault_inception_idx=None,
        diagnostics=LocusDiagnostics(**diagnostics),
    )


def _compute_locus_batch(
    payload: dict,
    loops: list[str],
    k0: float,
    k0_angle_deg: float,
    invert_i: bool,
    ct_ratio_override: Optional[float],
    vt_ratio_override: Optional[float],
) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    """Compute every requested loop from a single already-loaded payload."""
    out: dict[str, list[dict]] = {}
    diagnostics_out: dict[str, dict] = {}
    for loop in loops:
        try:
            out[loop], diagnostics_out[loop] = _compute_locus(
                payload, loop, k0, k0_angle_deg, invert_i,
                ct_ratio_override, vt_ratio_override,
            )
        except HTTPException:
            # A loop whose voltage/current channel is absent shouldn't fail the
            # whole batch — just return no points for it.
            out[loop] = []
            diagnostics_out[loop] = {}
    return out, diagnostics_out


@router.post("/locus-batch", response_model=LocusBatchResponse)
async def compute_locus_batch(body: LocusBatchRequest):
    """Compute all requested loops in one request. Loads/parses the stored
    COMTRADE payload once instead of once per loop — avoids the 6× redundant
    load that pushed large records past the client timeout."""
    payload = load_analysis(body.analysis_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Analysis session not found or expired.")
    if detect_fault_presence(payload).no_fault:
        return LocusBatchResponse(points_by_loop={loop_name: [] for loop_name in body.loops})

    loop = asyncio.get_event_loop()
    points_by_loop, diagnostics_by_loop = await loop.run_in_executor(
        None, partial(
            _compute_locus_batch, payload, body.loops,
            body.k0, body.k0_angle_deg, body.invert_i,
            body.ct_ratio_override, body.vt_ratio_override,
        )
    )
    return LocusBatchResponse(
        points_by_loop={
            loop_name: [LocusPoint(**p) for p in pts]
            for loop_name, pts in points_by_loop.items()
        },
        diagnostics_by_loop={
            loop_name: LocusDiagnostics(**d) if d else LocusDiagnostics()
            for loop_name, d in diagnostics_by_loop.items()
        },
    )


@router.post("/ai-analysis", response_model=AIFaultResult)
async def ai_fault_analysis(features: AIFaultFeatures):
    """Run LightGBM fault cause analysis for relay 21 (distance protection)."""
    if not features.analysis_id:
        raise HTTPException(status_code=422, detail="analysis_id is required for AI analysis.")
    payload = load_analysis(features.analysis_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Analysis session not found or expired.")
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, run_ml_prediction, payload, "21")
    return AIFaultResult(**result)
