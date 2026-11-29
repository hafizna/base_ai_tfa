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
