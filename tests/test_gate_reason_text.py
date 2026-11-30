"""The no-fault gate says what it measured when it rejects a record."""

import numpy as np

from webapp.api.fault_detection import detect_fault_presence

FS, F = 1000, 50


def _payload(ia, ib, ic, va, vb, vc):
    t = np.arange(len(ia)) / FS
    chans = []
    for name, data, unit in (("IA", ia, "A"), ("IB", ib, "A"), ("IC", ic, "A"),
                             ("VA", va, "kV"), ("VB", vb, "kV"), ("VC", vc, "kV")):
        chans.append({"id": name, "name": name, "canonical_name": name, "unit": unit, "phase": name[-1],
                      "measurement": "current" if unit == "A" else "voltage", "samples": list(map(float, data))})
    return {"frequency": F, "time": t.tolist(), "analog_channels": chans, "status_channels": [], "sampling_rate": FS}


def _wave(amp, phase_deg, n=400):
    t = np.arange(n) / FS
    return amp * np.sin(2 * np.pi * F * t + np.radians(phase_deg))


def test_a_deep_sag_without_current_is_reported_as_a_sag():
    i = [_wave(100, p) for p in (0, -120, 120)]
    v = []
    for p in (0, -120, 120):
        w = _wave(87, p)
        w[200:] *= 0.3  # line voltage collapses, no current change
        v.append(w)
    result = detect_fault_presence(_payload(*i, *v))
    assert not result.is_fault
    assert any(r.startswith("voltage sag 70") for r in result.reasons)
    assert not any(r.startswith("tidak ada voltage sag kuat") for r in result.reasons)


def test_balanced_quiet_record_keeps_the_balanced_wording():
    i = [_wave(100, p) for p in (0, -120, 120)]
    v = [_wave(87, p) for p in (0, -120, 120)]
    result = detect_fault_presence(_payload(*i, *v))
    assert not result.is_fault
    assert any(r.startswith("sistem seimbang") for r in result.reasons)


def _three(amp, n=400):
    return [_wave(amp, p, n) for p in (0, -120, 120)]


def test_a_line_voltage_collapse_without_current_is_a_voltage_loss_capture():
    i = _three(100)
    v = _three(87)
    for w in v:
        w[200:] *= 0.3
    result = detect_fault_presence(_payload(*i, *v))
    assert not result.is_fault and result.capture_kind == "voltage_loss"


def test_current_rising_from_near_zero_on_a_live_line_is_an_energization_capture():
    i = _three(100)
    for w in i:
        w[:200] *= 0.01
    v = _three(87)
    result = detect_fault_presence(_payload(*i, *v))
    assert not result.is_fault and result.capture_kind == "energization"


def test_a_strong_single_phase_to_ground_step_counts_without_sag():
    n = 400
    ia, ib, ic = _three(20, n)
    ia[200:] = _wave(2000, 0, n)[200:]  # phase A to ground, about 100x
    v = _three(87, n)
    v[0][200:] *= 0.95  # stiff bus-side VT: 5% sag only
    result = detect_fault_presence(_payload(ia, ib, ic, *v))
    assert result.is_fault
    assert result.capture_kind is None
    assert any("satu fasa ke tanah" in r for r in result.reasons)


def test_no_usable_current_is_not_a_voltage_loss_capture():
    i = [np.zeros(400) for _ in range(3)]
    v = _three(87)
    for w in v:
        w[200:] *= 0.3
    result = detect_fault_presence(_payload(*i, *v))
    assert not result.is_fault and result.capture_kind is None


def test_ml_evidence_text_tolerates_missing_features():
    import re
    from pathlib import Path
    text = Path("models/predict.py").read_text(encoding="utf-8")
    # A feature present with value None must not reach a numeric format spec.
    assert not re.search(r"\{row\.get\('[a-z0-9_]+', 0\):\.\d+f\}", text)
    from models.predict import _fmt_num
    assert _fmt_num(None, ".2f") == "-"
