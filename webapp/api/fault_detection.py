"""Shared no-fault gate — single source of truth for "is there a fault?".

A DFR record can be triggered by a fault-detector / superimposed-component
pickup (FD.Pkp / FD.DPFC.Pkp) that resets itself without any protection
operating. On such records there is no current step, no voltage sag, the system
stays balanced, and no .Op/.Trip/CB-open bit asserts. Classifying that as a
fault — or computing an impedance locus from load V/I — is meaningless.

This module operates directly on the stored COMTRADE *payload* (the dict shape
produced by the upload router), so every consumer (relay-21, relay-87L, the AI
classifier, electrical params, impedance locus, and the PDF report) shares one
definition of "no fault" regardless of which feature extractor it otherwise uses.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.line_selection import scope_payload

# Thresholds are unit-free (ratios), so they hold for primary OR secondary
# scaling. A genuine fault shows at least one of these.
CURRENT_STEP_RATIO = 2.0       # peak / prefault-RMS on the most-active phase
CURRENT_RMS_STEP_RATIO = 1.50  # max 1-cycle RMS / prefault-RMS
VOLTAGE_SAG_PU = 0.10          # fractional drop in faulted-phase RMS
HARD_VOLTAGE_SAG_PU = 0.25     # sag deep enough to count as hard evidence
I0_I1_RATIO = 0.20             # zero-sequence unbalance
# A single-phase-to-ground fault draws I0 = I1 = I2. A current step this
# large with that signature is a fault even when a stiff bus-side VT shows
# little sag (Rule F1.1 exception).
SLG_STEP_RATIO = 10.0
SLG_SEQUENCE_RATIO = 0.8
# A current step this large on a live line with no sag and no fault
# signature rose from a near-zero prefault: an energization capture.
ENERGIZATION_STEP_RATIO = 10.0
I2_I1_RATIO = 0.15             # negative-sequence unbalance
HARD_I0_I1_RATIO = 0.30
HARD_I2_I1_RATIO = 0.30


@dataclass
class FaultDetection:
    """Result of the shared no-fault gate."""
    is_fault: bool
    reasons: list[str] = field(default_factory=list)   # why we decided fault / no-fault
    peak_to_prefault_ratio: float = 0.0
    current_rms_step_ratio: float = 0.0
    voltage_sag_pu: float = 0.0
    i0_i1_ratio: float = 0.0
    i2_i1_ratio: float = 0.0
    protection_operated: bool = False
    # Why a rejected record is still worth keeping as context: "energization"
    # (current rises from near zero on a live line, e.g. a reclose or line
    # energization capture) or "voltage_loss" (line voltage collapses with no
    # current change, a breaker opening seen by a line-side VT). None otherwise.
    capture_kind: Optional[str] = None

    @property
    def no_fault(self) -> bool:
        return not self.is_fault


def _find_ch(channels: list, candidates: set[str]) -> Optional[np.ndarray]:
    for ch in channels:
        canon = (ch.get("canonical_name") or "").upper()
        name = (ch.get("name") or "").upper()
        if canon in candidates or name in candidates:
            return np.asarray(ch.get("samples") or [], dtype=float)
    return None


def _live_voltage_floor(channels: list) -> float:
    """Smallest prefault phase-voltage RMS that means the VT reads a live
    system rather than noise, in the record's own voltage unit."""
    unit = next(
        (str(ch.get("unit") or "").strip().lower() for ch in channels if ch.get("measurement") == "voltage"),
        "",
    )
    return {"kv": 1.0, "mv": 0.001}.get(unit, 10.0)


def _fundamental_phasor(seg: np.ndarray) -> complex:
    n = len(seg)
    if n < 2:
        return 0j
    k = np.arange(n)
    return complex(2.0 / n * np.dot(seg.astype(float), np.exp(-2j * np.pi * k / n)))


def _is_operate_status(name: str) -> bool:
    from core.status_signals import is_protection_operate
    return is_protection_operate(name)


def detect_fault_presence(payload: dict) -> FaultDetection:
    """Decide whether a COMTRADE payload actually contains a fault.

    Named distinctly from ``core.fault_detector.detect_fault`` (the CLI/training
    fault-event extractor) to avoid confusion: this one is the webapp no-fault
    gate and takes the stored COMTRADE *payload* dict.

    Conservative: ANY hard evidence (protection operated, current step, voltage
    sag, or sequence unbalance) ⇒ is_fault=True. Only when none is present do we
    return no-fault.
    """
    payload = scope_payload(payload)  # multi-line DFR record -> its disturbed line only
    channels = payload.get("analog_channels", [])
    status = payload.get("status_channels", [])
    time = np.asarray(payload.get("time", []), dtype=float)
    freq = float(payload.get("frequency", 50.0) or 50.0)

    if len(time) < 4:
        # Too little data to judge — treat as fault to avoid silently hiding it.
        return FaultDetection(is_fault=True, reasons=["data terlalu pendek untuk evaluasi"])

    sr = 1.0 / (time[1] - time[0]) if time[1] > time[0] else 1000.0
    cycle_n = max(4, int(sr / freq))

    ia = _find_ch(channels, {"IA", "IL1", "I1"})
    ib = _find_ch(channels, {"IB", "IL2", "I2"})
    ic = _find_ch(channels, {"IC", "IL3", "I3"})
    va = _find_ch(channels, {"VA", "VAN", "UA"})
    vb = _find_ch(channels, {"VB", "VBN", "UB"})
    vc = _find_ch(channels, {"VC", "VCN", "UC"})

    reasons: list[str] = []

    # 1) Protection operated?
    protection_operated = any(
        _is_operate_status(str(sch.get("name", "") or ""))
        and any(int(v) == 1 for v in (sch.get("samples") or []))
        for sch in status
    )
    if protection_operated:
        reasons.append("kanal proteksi beroperasi (TRIP/Op)")

    # 2) Current step on the most-active phase.
    peak_ratio = 0.0
    rms_step_ratio = 0.0
    currents = [arr for arr in (ia, ib, ic) if arr is not None and len(arr) >= 4]
    if currents:
        def step(arr: np.ndarray) -> tuple[float, float]:
            pre_n = min(2 * cycle_n, len(arr) // 4)
            pre = float(np.sqrt(np.mean(arr[:pre_n] ** 2))) if pre_n > 1 else 0.0
            if pre <= 0:
                return 0.0, 0.0
            peak = float(np.max(np.abs(arr)) / pre)
            scan_end = max(1, len(arr) - cycle_n)
            rms_values = [
                float(np.sqrt(np.mean(arr[i:i + cycle_n] ** 2)))
                for i in range(pre_n, scan_end)
                if len(arr[i:i + cycle_n]) == cycle_n
            ]
            rms_step = (max(rms_values) / pre) if rms_values else 0.0
            return peak, rms_step
        steps = [step(arr) for arr in currents]
        peak_ratio = max(item[0] for item in steps)
        rms_step_ratio = max(item[1] for item in steps)
    has_current_step = peak_ratio >= CURRENT_STEP_RATIO and rms_step_ratio >= CURRENT_RMS_STEP_RATIO
    if has_current_step:
        reasons.append(f"lonjakan arus {peak_ratio:.2f}× prefault")

    # 3) Voltage sag (deepest phase).
    sag_pu = 0.0
    voltage_live = False
    v_channels = [v for v in (va, vb, vc) if v is not None]
    if v_channels:
        pre_rms, fault_rms = [], []
        for v in v_channels:
            pre_n = min(2 * cycle_n, len(v) // 4)
            if pre_n > 1:
                pre_rms.append(float(np.sqrt(np.mean(v[:pre_n] ** 2))))
            # scan minimum 1-cycle RMS across the record
            mins = [float(np.sqrt(np.mean(v[i:i + cycle_n] ** 2)))
                    for i in range(0, max(1, len(v) - cycle_n), cycle_n)]
            if mins:
                fault_rms.append(min(mins))
        if pre_rms and fault_rms:
            pre_mean = float(np.mean(pre_rms))
            if pre_mean > 0:
                sag_pu = max(0.0, (pre_mean - min(fault_rms)) / pre_mean)
            # A VT reading only noise before the event carries no sag evidence.
            voltage_live = pre_mean >= _live_voltage_floor(channels)
    has_sag = sag_pu >= VOLTAGE_SAG_PU
    has_hard_sag = sag_pu >= HARD_VOLTAGE_SAG_PU
    if has_sag:
        reasons.append(f"voltage sag {sag_pu * 100:.1f}%")

    # 4) Sequence unbalance (fundamental phasors over the most-active window).
    i0_i1 = i2_i1 = 0.0
    if ia is not None and ib is not None and ic is not None:
        n = min(cycle_n, len(ia), len(ib), len(ic))
        if n >= 4:
            # window around the largest |i| sample
            ref = max((ia, ib, ic), key=lambda a: float(np.max(np.abs(a))))
            c = int(np.argmax(np.abs(ref)))
            s = max(0, min(c - n // 2, len(ref) - n))
            a = np.exp(1j * 2 * np.pi / 3)
            pa = _fundamental_phasor(ia[s:s + n])
            pb = _fundamental_phasor(ib[s:s + n])
            pc = _fundamental_phasor(ic[s:s + n])
            i0 = abs((pa + pb + pc) / 3.0)
            i1 = abs((pa + a * pb + a ** 2 * pc) / 3.0)
            i2 = abs((pa + a ** 2 * pb + a * pc) / 3.0)
            if i1 > 0:
                i0_i1 = i0 / i1
                i2_i1 = i2 / i1
    has_unbalance = i0_i1 > I0_I1_RATIO or i2_i1 > I2_I1_RATIO
    has_hard_unbalance = i0_i1 > HARD_I0_I1_RATIO or i2_i1 > HARD_I2_I1_RATIO
    if has_unbalance:
        reasons.append(f"ketidakseimbangan urutan (I0/I1 {i0_i1 * 100:.1f}%, I2/I1 {i2_i1 * 100:.1f}%)")

    # A small voltage dip or mild negative-sequence component is not enough by
    # itself. Sync/teleprotection/GPS disturbances can create exactly that kind
    # of analog blip while the SOE contains no protection operate. Only hard
    # evidence, or a strong combination of analog evidence, opens the gate.
    #
    # Rule F1.1 (docs/fault-reasoning-rules.md): a fault always pulls its
    # phase voltage down at the relay, so when the record has voltage channels
    # a current step counts only together with a sag. A step on normal
    # voltage is load or switching — e.g. a DFR triggered as a feeder current
    # rose from 3 A to 70 A with the breaker closed throughout.
    slg_signature = (
        has_current_step and peak_ratio >= SLG_STEP_RATIO
        and i0_i1 >= SLG_SEQUENCE_RATIO and i2_i1 >= SLG_SEQUENCE_RATIO
    )
    current_step_is_fault = has_current_step and (not voltage_live or has_sag or slg_signature)
    if slg_signature and voltage_live and not has_sag:
        reasons.append(
            f"pola gangguan satu fasa ke tanah (I0/I1 {i0_i1 * 100:.0f}%, I2/I1 {i2_i1 * 100:.0f}%) "
            f"dengan arus {peak_ratio:.1f}x prefault, walau sag kecil"
        )
    if has_current_step and not current_step_is_fault:
        reasons = [r for r in reasons if not r.startswith("lonjakan arus")]
    analog_hard_fault = (
        current_step_is_fault
        or (has_hard_sag and (has_hard_unbalance or peak_ratio >= 1.8))
        or (has_sag and has_hard_unbalance)
    )
    is_fault = protection_operated or analog_hard_fault
    capture_kind: Optional[str] = None
    if not is_fault:
        if voltage_live and has_current_step and peak_ratio >= ENERGIZATION_STEP_RATIO and not has_sag:
            capture_kind = "energization"
        elif (has_hard_sag and voltage_live and 0 < peak_ratio < CURRENT_STEP_RATIO
              and not has_hard_unbalance):
            # Current was measured and stayed put while the line voltage fell.
            # peak_ratio of 0 means no usable current channel: not evidence.
            capture_kind = "voltage_loss"
        current_text = (
            f"arus naik {peak_ratio:.2f}x prefault tanpa voltage sag — beban/switching, bukan gangguan"
            if has_current_step else
            f"arus tidak menunjukkan lonjakan gangguan sustained (peak {peak_ratio:.2f}x, RMS {rms_step_ratio:.2f}x prefault)"
        )
        # Say what was measured: a sag or an unbalance below the combination
        # the gate needs is still a sag or an unbalance.
        sag_text = (
            f"voltage sag {sag_pu * 100:.1f}%, tetapi tanpa lonjakan arus atau ketidakseimbangan yang cukup"
            if has_sag else
            f"tidak ada voltage sag kuat ({sag_pu * 100:.1f}%)"
        )
        unbalance_text = (
            f"ketidakseimbangan urutan (I0/I1 {i0_i1 * 100:.1f}%, I2/I1 {i2_i1 * 100:.1f}%), "
            "tetapi tanpa voltage sag yang cukup"
            if has_unbalance else
            f"sistem seimbang (I0/I1 {i0_i1 * 100:.1f}%, I2/I1 {i2_i1 * 100:.1f}%)"
        )
        reasons = [
            "tidak ada proteksi beroperasi",
            current_text,
            sag_text,
            unbalance_text,
        ]
        if capture_kind == "energization":
            reasons.append("arus naik dari hampir nol pada saluran bertegangan: rekaman energize atau reclose, dipakai sebagai konteks")
        elif capture_kind == "voltage_loss":
            reasons.append("tegangan saluran hilang tanpa perubahan arus: PMT terbuka terlihat dari VT sisi line, dipakai sebagai konteks")

    return FaultDetection(
        is_fault=is_fault,
        reasons=reasons,
        peak_to_prefault_ratio=round(peak_ratio, 2),
        current_rms_step_ratio=round(rms_step_ratio, 2),
        voltage_sag_pu=round(sag_pu, 3),
        i0_i1_ratio=round(i0_i1, 3),
        i2_i1_ratio=round(i2_i1, 3),
        protection_operated=protection_operated,
        capture_kind=capture_kind,
    )
