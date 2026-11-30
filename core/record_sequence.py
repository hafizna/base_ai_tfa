"""One chronology for a complete recording and its incident representation.

A contact returning proves closure; a subsequent refault/SOTF/reopen proves
restoration did not hold. Neither observation identifies a physical cause.
"""
import os
import re

import numpy as np

from .status_signals import is_protection_operate

# A reclose onto a permanent fault trips again within a few cycles (SOTF or
# zone 1, then the breaker). A close that carries load current and stays
# closed this long, with no trip, lockout or refault, held to the end of the
# record. That is NOT a successful reclose (rule F6.5: success needs the
# reclaim time), so it is reported beside the outcome, never as it.
MIN_HOLD_MS = float(os.getenv("TFA_AR_MIN_HOLD_MS", "300"))
# After a close, current below this fraction of the prefault load, with the
# voltage back, is line charging current, not load: the line is energized from
# this end but the far end has not closed (or failed to). On an overhead line
# (SUTT) charging is a few A per 10 km against hundreds of A of load. A cable
# (SKTT) charges far more, but SKTT carries no auto-reclose.
LOAD_RETURN_FRACTION = float(os.getenv("TFA_LOAD_RETURN_FRACTION", "0.25"))


def record_sequence(payload, window):
    time_ms = np.asarray(payload.get("time", []), dtype=float) * 1000
    episodes = window.fault_episodes
    closes = [float(e["time"]) * 1000 for e in window.reclose_events
              if e.get("time") is not None and e.get("cb_open_verified") is not False]
    sotf = []
    for channel in payload.get("status_channels", []):
        name = str(channel.get("name", ""))
        if not re.search(r"\b(?:SOTF|TOR)\b|TRIP\s+ON\s+RECLOSE", name.upper()):
            continue
        if re.search(r"\b(?:ENABLE|ARM|BLOCK|START|PICKUP)\b", name.upper()):
            continue  # enabling a SOTF function does not prove it tripped
        samples = np.asarray(channel.get("samples", []), dtype=int)
        for idx in np.flatnonzero(np.diff(samples) > 0) + 1:
            end = next((k for k in range(idx + 1, min(len(samples), len(time_ms))) if samples[k] == 0), len(time_ms) - 1)
            if idx < len(time_ms) and time_ms[end] - time_ms[idx] >= 5:
                at = float(time_ms[idx])
                if any(close - 1 <= at <= close + 1000 for close in closes):
                    sotf.append({"time_ms": at, "channel": name})
    refault = [e for e in episodes if e.get("after_reclose")]
    # A dead-time capture may lack the healthy waveform reference needed to
    # time a new fault. SOTF/TOR after a verified close is explicit evidence
    # of that later trip, without fabricating a waveform inception/duration.
    status_refault = bool(sotf and not refault)
    # A rolling waveform window can begin before the contact changes. If its
    # measured interval already contains the SOTF trip, count that episode once.
    unrepresented_status_refault = status_refault and not any(
        episode.get("inception_time_ms") is not None
        and episode.get("clearing_time_ms") is not None
        and episode["inception_time_ms"] <= trip["time_ms"] <= episode["clearing_time_ms"]
        for episode in episodes for trip in sotf
    )
    attempts, pole_dead_on = _reclose_attempts(payload, window, time_ms, refault, sotf)
    failed = any(a["outcome"] == "failed" for a in attempts)
    outcome = "failed" if failed else "successful" if attempts and all(
        a["outcome"] == "successful" for a in attempts
    ) else "unknown"
    timeline = []
    for e in episodes:
        timeline.append({"kind": "refault" if e.get("after_reclose") else "fault_inception",
                         "time_ms": e["inception_time_ms"], "episode_index": e["episode_index"]})
        if e.get("clearing_time_ms") is not None:
            timeline.append({"kind": "fault_cleared", "time_ms": e["clearing_time_ms"], "episode_index": e["episode_index"]})
    for attempt in attempts:
        for kind, field in (("pole_dead", "pole_dead_ms"), ("ar_close_command", "command_ms"),
                            ("breaker_reclosed", "contact_close_ms"), ("all_pole_dead", "all_pole_dead_ms"),
                            ("ar_lockout", "lockout_ms")):
            if attempt[field] is not None:
                timeline.append({"kind": kind, "time_ms": attempt[field], "episode_index": attempt["episode_index"]})
    timeline += [{"kind": "sotf_trip", **e} for e in sotf]
    timeline.sort(key=lambda e: e["time_ms"])
    recovery = {"voltage_recovered_ms": {}, "load_current_return_ms": {},
                "current_absence_is_breaker_open": False}
    trace = window._analog_trace
    if trace and closes:
        first_close = min(closes)
        for phase, spans in trace.phases.items():
            normal = next((span for index, span in enumerate(spans) if index > 0
                           and spans[index - 1].voltage in {"sag", "dead"} and span.voltage == "normal"
                           and span.start_ms >= first_close - 2 * trace.cycle_ms
                           and span.end_ms - span.start_ms >= 2 * trace.cycle_ms), None)
            if normal is not None:
                recovery["voltage_recovered_ms"][phase] = normal.start_ms
        charging = {}
        for event in trace.events:
            if event.kind == "current_return" and event.t_ms >= first_close - 2 * trace.cycle_ms:
                if _is_load(window, event.phase, event.value):
                    recovery["load_current_return_ms"].setdefault(event.phase, event.t_ms)
                else:
                    charging.setdefault(event.phase, event.value)
        if charging:
            recovery["charging_only_a"] = {p: a for p, a in charging.items()
                                           if p not in recovery["load_current_return_ms"]}
        voltage_back = set(recovery["voltage_recovered_ms"])
        load_back = set(recovery["load_current_return_ms"])
        # The far end's reclose decides whether load returns: voltage back with
        # no load means this end closed and the far end did not (yet).
        recovery["restoration_state"] = (
            "load_restored" if load_back
            else "energized_no_load" if voltage_back or recovery.get("charging_only_a")
            else "not_restored"
        )
    return {
        "episode_count": len(episodes) + int(unrepresented_status_refault), "mechanical_close_confirmed": any(a["contact_close_ms"] is not None for a in attempts),
        "restoration_outcome": outcome,
        # Unknown outcome, but the close carried load and held this long to the
        # end of the record (the longest such attempt); None otherwise.
        "held_to_record_end_ms": max((a["held_to_record_end_ms"] for a in attempts
                                      if a["held_to_record_end_ms"] is not None), default=None)
            if outcome == "unknown" else None,
        "reclose_attempts": attempts, "pole_dead_on_ms": pole_dead_on, "refault_after_reclose": bool(refault or status_refault),
        "refault_evidence": "waveform_after_reclose" if refault else "sotf_after_verified_close" if status_refault else None,
        "sotf_after_reclose": bool(sotf), "reclose_times_ms": closes,
        "sotf_trips": sotf, "timeline": timeline,
        "electrical_recovery": recovery,
        "interpretation": "RECLOSE_REFAULT_SOTF" if sotf else "RECLOSE_REFAULT" if refault
            else "RECLOSE_FAILED" if failed else "RECLOSE_SUCCESSFUL" if outcome == "successful" else "FAULT_EVENT",
    }



def _reclose_attempts(payload, window, time_ms, refaults, sotf):
    """Pair close commands and breaker contacts inside each recorded attempt."""
    commands, pole_dead, trips, all_dead, lockouts = [], [], [], [], []
    for channel in payload.get("status_channels", []):
        name = re.sub(r"[^A-Z0-9]+", " ", str(channel.get("name", "")).upper()).strip()
        samples = np.asarray(channel.get("samples", [])[:len(time_ms)]) != 0
        rises = time_ms[np.flatnonzero(~samples[:-1] & samples[1:]) + 1].tolist()
        if re.search(r"\b(?:A R|AR|AUTO RECLOSE|AUTO|RECLOSE|79) CLOSE(?: CMD| COMMAND)?$", name):
            commands.extend(rises)
        if re.search(r"\bPOLE DEAD(?: ON)?$", name):
            pole_dead.extend(rises)
            if "ALL POLE DEAD" in name:
                all_dead.extend(rises)
        if is_protection_operate(name):
            trips.extend(rises)
        if re.search(r"\b(?:A R|AR|AUTO RECLOSE|RECLOSE|79) LOCK ?OUT\b", name):
            lockouts.extend(rises)

    contacts = sorted(e for e in (
        float(event["time"]) * 1000 for event in window.reclose_events
        # A pole seen open and then carrying current again closed as surely as
        # a contact says so (#48): the waveform close counts as a close here.
        if event.get("source") in {"breaker_position", "waveform_phase"} and event.get("time") is not None
        and event.get("cb_open_verified", True) is not False
    ))
    # Waveform/status-only returns can anchor a partial capture with a
    # subsequent trip, but cannot prove the breaker stayed closed.
    returns = [float(e["time"]) * 1000 for e in window.reclose_events
               if e.get("time") is not None and e.get("cb_open_verified") is True]
    start = window.inception_time_ms
    commands = sorted({at for at in commands if start is None or at >= start})
    anchors = sorted(set(commands + [at for at in returns + contacts if not any(0 <= at - cmd <= 500 for cmd in commands)]))
    if not anchors and lockouts:
        anchors = sorted({at for at in lockouts if start is None or at >= start})
    reclaim = payload.get("ar_reclaim_time_ms", os.getenv("TFA_AR_RECLAIM_TIME_MS"))
    try:
        reclaim = float(reclaim)
    except (TypeError, ValueError):
        reclaim = None
    if reclaim is not None and not 0 < reclaim < np.inf:
        reclaim = None
    refault_times = [e["inception_time_ms"] for e in refaults if e.get("inception_time_ms") is not None]
    failed_edges = trips + all_dead + lockouts + [e["time_ms"] for e in sotf]
    attempts = []
    for index, anchor in enumerate(anchors):
        limit = anchors[index + 1] if index + 1 < len(anchors) else np.inf
        previous = anchors[index - 1] if index else (start if start is not None else -np.inf)
        command = anchor if anchor in commands else None
        close = next((at for at in contacts if anchor <= at < limit and at - anchor <= 500), None)
        observed_return = next((at for at in sorted(returns) if anchor <= at < limit and at - anchor <= 500), None)
        dead = min((at for at in pole_dead if previous < at < anchor), default=None)
        horizon = close + reclaim if close is not None and reclaim is not None else limit
        stop = min(limit, horizon)
        failure = min((at for at in failed_edges
                       if anchor < at <= stop and at < limit), default=None)
        if failure is None and close is not None:
            failure = next((event.get("reopen_time_ms") for event in window.reclose_events
                            if event.get("time", -1) * 1000 == close
                            and event.get("reopen_time_ms") is not None
                            and close < event["reopen_time_ms"] <= stop), None)
        if failure is None:
            # The rolling waveform onset can lead the physical close. Use it
            # only within the attempt and preserve the status trip when present.
            failure = min((max(at, close) if close is not None else at for at in refault_times
                           if anchor < at <= stop and at < limit), default=None)
        if anchor in lockouts:
            failure = anchor
        outcome = "failed" if failure is not None else "unknown"
        if outcome == "unknown" and close is not None and reclaim is not None and time_ms[-1] >= horizon and horizon < limit:
            outcome = "successful"
        if outcome == "unknown" and close is not None and any(
                event.get("source") == "waveform_phase" and event.get("success") is True
                and event.get("time") is not None and abs(float(event["time"]) * 1000 - close) < 1e-6
                for event in window.reclose_events):
            # The waveform close already watched the pole stay closed long enough.
            outcome = "successful"
        held_ms = None
        if outcome == "unknown" and close is not None and failure is None:
            span = float(min(limit, time_ms[-1]) - close)
            if span >= MIN_HOLD_MS and _current_returned(window, close, close + span):
                held_ms = span
        episodes = [e for e in window.fault_episodes if e["inception_time_ms"] < anchor]
        attempts.append({"episode_index": episodes[-1]["episode_index"] if episodes else None,
                         "pole_dead_ms": dead, "command_ms": command, "contact_close_ms": close,
                         "observed_return_ms": observed_return,
                         "dead_time_ms": round(command - dead, 2) if command is not None and dead is not None else None,
                         "reclaim_time_ms": reclaim, "failure_ms": failure,
                         "all_pole_dead_ms": min((at for at in all_dead if anchor < at < limit), default=None),
                         "lockout_ms": min((at for at in lockouts if anchor <= at < limit), default=None),
                         "outcome": outcome,
                         "held_to_record_end_ms": round(held_ms, 1) if held_ms is not None else None})
    return attempts, sorted(set(pole_dead))


def _load_reference(window):
    trace = getattr(window, "_analog_trace", None)
    if not trace:
        return {}
    # A record that starts with the line dead has no prefault load to compare.
    if (trace.reference or {}).get("starts_dead"):
        return {}
    return {p: v for p, v in ((trace.reference or {}).get("load_current") or {}).items() if v}


def _is_load(window, phase, amps):
    reference = _load_reference(window).get(phase)
    if reference is None or amps is None:
        return True          # nothing to compare against: any returned current counts
    return amps >= LOAD_RETURN_FRACTION * reference


def _current_returned(window, close_ms, until_ms):
    """Load current came back after the close, within the held interval. A
    contact reading closed while no current flows, or only charging current
    flows, does not show the reclose held."""
    trace = getattr(window, "_analog_trace", None)
    if not trace:
        return False
    margin = 2 * trace.cycle_ms
    return any(event.kind == "current_return" and close_ms - margin <= event.t_ms <= until_ms
               and _is_load(window, event.phase, event.value)
               for event in trace.events)
