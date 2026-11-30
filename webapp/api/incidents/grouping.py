"""Automatic incident grouping: propose which records belong to one incident.

Today an operator creates an incident and attaches records by hand. This
module takes a pile of records (one upload batch, one UPT folder, one day)
and proposes the groups, with the reason for every link, so the operator
reviews proposals instead of sorting files.

A link between two records is accepted only on evidence that one fault
produced both:

- ``same_recorder_sequence``: one recorder (one clock), records starting
  within ``SAME_RECORDER_WINDOW_S`` of each other. A trip, reclose and
  lockout of one bay often come out as several files.
- ``same_station_coincident``: two recorders at one substation whose fault
  starts agree within ``MAX_CLOCK_REMAINDER_S`` after a whole time-zone
  offset (relay and external DFR of the same bay, or two bays seeing one
  busbar fault).
- ``far_end_line_match``: recorders at two substations, where the line name
  of one record names the other substation, and the fault starts agree
  within ``MAX_CLOCK_REMAINDER_S`` after a whole time-zone offset.

With a network context (``context_registry``: SLD registry and crosswalk),
records resolve to GI codes. One code is one station, a crosswalk far-end
code is a line match, and two GIs related in the SLD link as
``far_end_sld_relation`` when their clocks agree.

Station names match on the full name or a PLN short code ("CGRLG" for
CIGERELENG). Weaker readings are reported but never merged on their own:

- ``phase_mismatch``: a same-station or far-end match whose two records
  read different fault phases (a wrongly mapped channel, or two faults).

- ``far_end_clock_drift``: the line names match and the fault phases agree,
  but the clocks disagree by more than ``MAX_CLOCK_REMAINDER_S`` (up to
  ``MAX_DRIFT_REVIEW_S``). This is the "K2 at 19 minutes" case: probably the
  same fault on a recorder whose clock drifted. It needs an operator.
- ``time_only_coincident``: two substations, fault starts within
  ``TIME_ONLY_WINDOW_S`` on the same clock, but nothing in the names ties
  the records to one line. Could be one fault seen across the grid, could be
  two faults.

Clock drift is learned, not guessed: when the same two recorders disagree
by the same amount (within ``CLOCK_LEARN_AGREE_S``) in at least
``CLOCK_LEARN_MIN_EVENTS`` separate events, that offset is taken as the
difference between their clocks, and every drift pair between them that fits
it is accepted as ``clock_corrected_match``. The learned offsets are returned
as ``clock_corrections`` for the operator to see.

Groups are deterministic: the same records always give the same
``group_key``, whatever order they come in.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional

from core.clock_offsets import MAX_CLOCK_REMAINDER_S, split_clock_offset

from .context_registry import ContextRegistry
from .models import IncidentRecord
from .time_axis import _axis_origin_s, clock_group, fault_phases, fault_start_s, own_start, station_of

SAME_RECORDER_WINDOW_S = 600.0
MAX_DRIFT_REVIEW_S = 3600.0
TIME_ONLY_WINDOW_S = 1.0
# A clock offset between two recorders counts as learned when at least
# CLOCK_LEARN_MIN_EVENTS separate events (more than an hour apart) show the
# same offset within CLOCK_LEARN_AGREE_S.
CLOCK_LEARN_MIN_EVENTS = 2
CLOCK_LEARN_AGREE_S = 2.0
_DRIFT_REASONS = ("far_end_clock_drift", "same_station_clock_drift")
_MIN_STATION_KEY_LEN = 4
# Header values left at a vendor default name no station or recorder: two
# records carrying them share nothing but the default.
_PLACEHOLDER_NAMES = {"NR", "STATIONNAME", "MICOM", "UNKNOWN", "STATION", "SUBSTATION", "RECORDER", "1"}

ACCEPTED_REASONS = ("same_recorder_sequence", "same_station_coincident", "far_end_line_match", "far_end_sld_relation",
                    "clock_corrected_match")
REVIEW_REASONS = ("far_end_clock_drift", "same_station_clock_drift", "time_only_coincident", "phase_mismatch")


def _station_key(name: Optional[str]) -> str:
    text = re.sub(r"\s+", " ", str(name or "").strip().upper())
    text = re.sub(r"\b\d+\s*KV\b", " ", text)                 # "GI 150KV KEBUMEN", "150kV GI Kalibakal"
    text = re.sub(r"\b(GITET|GIS|GI|ULTG)\b", " ", text)
    key = re.sub(r"[^A-Z0-9]", "", text)
    return "" if key in _PLACEHOLDER_NAMES else key


def _recorder(record: IncidentRecord) -> Optional[str]:
    """The recorder (clock) identity, or None when the header names its
    station only by a vendor default."""
    group = clock_group(record)
    if group is None:
        return None
    station = group.split(" | ", 1)[0]
    return group if _station_key(station) else None


def _is_abbreviation(code: str, full: str) -> bool:
    """Whether ``code`` is a PLN-style short code of ``full``: same first
    letter, its letters appear in order in ``full`` ("CGRLG" for CIGERELENG,
    "BMAYU" for BUMIAYU, "PRATU" for PELABUHANRATU)."""
    if len(code) < _MIN_STATION_KEY_LEN or len(code) >= len(full) or code[0] != full[0]:
        return False
    it = iter(full)
    return all(ch in it for ch in code)


def same_station_name(a: Optional[str], b: Optional[str]) -> bool:
    ka, kb = _station_key(a), _station_key(b)
    if not ka or not kb:
        return False
    return ka == kb or _is_abbreviation(ka, kb) or _is_abbreviation(kb, ka)


def _line_tokens(record: IncidentRecord) -> list[str]:
    """Words that may name the line: bay, recorder id, file name."""
    meta = (record.canonical_snapshot or {}).get("source_metadata") or {}
    parts = [record.bay_name, meta.get("rec_dev_id"), record.relay_id, meta.get("bay_name"), record.source_filename]
    text = " ".join(str(p or "") for p in parts).upper()
    return [t for t in re.split(r"[^A-Z]+", text) if len(t) >= _MIN_STATION_KEY_LEN]


def _names_station(record: IncidentRecord, station: str) -> bool:
    """Whether the record's line naming points at ``station`` (full name or
    short code), other than the record's own substation."""
    key = _station_key(station)
    if len(key) < _MIN_STATION_KEY_LEN:
        return False
    if same_station_name(station_of(record) or record.station_name, station):
        return False
    tokens = _line_tokens(record)
    if key in "".join(tokens):
        return True
    return any(t == key or _is_abbreviation(t, key) for t in tokens)


@dataclass
class _Facts:
    record: IncidentRecord
    rid: str
    station: str
    recorder: Optional[str]
    start: Optional[datetime]
    fault: Optional[datetime]
    phases: set[str]
    gi_code: Optional[str] = None
    far_codes: frozenset[str] = frozenset()


def _facts(record: IncidentRecord, context: Optional[ContextRegistry] = None) -> _Facts:
    start = own_start(record)
    t_fault = fault_start_s(record)
    fault = start + timedelta(seconds=t_fault - _axis_origin_s(record)) if start is not None and t_fault is not None else None
    return _Facts(
        record=record,
        rid=record.analysis_id,
        station=station_of(record) or (record.station_name or ""),
        recorder=_recorder(record),
        start=start,
        fault=fault,
        phases=fault_phases(record),
        **_context_of(record, context),
    )


def _context_of(record: IncidentRecord, context: Optional[ContextRegistry]) -> dict[str, Any]:
    if context is None or context.empty:
        return {}
    meta = (record.canonical_snapshot or {}).get("source_metadata") or {}
    station = str(meta.get("station_name") or record.station_name or "")
    dev = str(meta.get("rec_dev_id") or record.relay_id or "")
    line_text = " ".join(str(p or "") for p in (record.bay_name, record.source_filename))
    res = context.resolve(station, dev, line_text)
    return {"gi_code": res.gi_code, "far_codes": frozenset(res.far_codes)}


def _site(code: str) -> str:
    """One substation complex: the 500/150/70 kV buses of one site carry the
    same code with a voltage digit (KSGHN7 and KSGHN are both Kesugihan)."""
    return re.sub(r"\d+$", "", code.split("@")[0])


def _seconds(a: Optional[datetime], b: Optional[datetime]) -> Optional[float]:
    if a is None or b is None:
        return None
    try:
        return (a - b).total_seconds()
    except TypeError:  # one aware, one naive
        return None


def _phases_compatible(a: set[str], b: set[str]) -> bool:
    return not a or not b or bool(a & b)


def _link(a: _Facts, b: _Facts, context: Optional[ContextRegistry] = None) -> Optional[dict[str, Any]]:
    """The strongest reading that ties ``a`` and ``b`` to one fault, or None."""
    if a.gi_code and b.gi_code:
        same_station = _site(a.gi_code) == _site(b.gi_code)
    else:
        same_station = same_station_name(a.station, b.station)

    if a.recorder is not None and a.recorder == b.recorder:
        gap = _seconds(b.start, a.start)
        if gap is not None and abs(gap) <= SAME_RECORDER_WINDOW_S:
            return {"reason": "same_recorder_sequence", "gap_s": round(gap, 3)}
        return None

    difference = _seconds(a.fault, b.fault)
    if difference is None:
        return None
    remainder, zone = split_clock_offset(difference)
    zone_h = (zone / 3600.0) if zone else None
    phases_ok = _phases_compatible(a.phases, b.phases)
    # Ends of one line can read different fault phases when a channel is
    # mapped wrongly (an external DFR, a swapped CT), so a phase mismatch
    # sends an otherwise matching pair to review instead of dropping it.
    def reading(reason: str) -> dict[str, Any]:
        out = {"reason": reason, "clock_offset_s": round(remainder, 3), "zone_offset_h": zone_h}
        if not phases_ok:
            out = {**out, "reason": "phase_mismatch", "matched_as": reason,
                   "phases_a": sorted(a.phases), "phases_b": sorted(b.phases)}
        return out

    coded = bool(a.gi_code and b.gi_code)
    if same_station:
        if abs(remainder) <= MAX_CLOCK_REMAINDER_S:
            return reading("same_station_coincident")
        if coded and abs(remainder) <= MAX_DRIFT_REVIEW_S and phases_ok:
            return {"reason": "same_station_clock_drift", "clock_offset_s": round(remainder, 3), "zone_offset_h": zone_h}
        return None

    line_match = _names_station(a.record, b.station) or _names_station(b.record, a.station)
    if a.gi_code and b.gi_code and (a.gi_code in b.far_codes or b.gi_code in a.far_codes):
        line_match = True
    if not line_match and a.gi_code and b.gi_code and context is not None and context.connected(a.gi_code, b.gi_code):
        # Neighbouring GIs in the SLD, but no record says this is the line
        # between them: accept only on clocks that agree.
        if abs(remainder) <= MAX_CLOCK_REMAINDER_S:
            return reading("far_end_sld_relation")
        if abs(remainder) <= MAX_DRIFT_REVIEW_S and phases_ok:
            return {"reason": "far_end_clock_drift", "clock_offset_s": round(remainder, 3), "zone_offset_h": zone_h,
                    "basis": "sld_relation"}
        return None
    if line_match:
        if abs(remainder) <= MAX_CLOCK_REMAINDER_S:
            return reading("far_end_line_match")
        if abs(remainder) <= MAX_DRIFT_REVIEW_S and phases_ok:
            return {"reason": "far_end_clock_drift", "clock_offset_s": round(remainder, 3), "zone_offset_h": zone_h}
        return None

    if abs(difference) <= TIME_ONLY_WINDOW_S and phases_ok:
        return {"reason": "time_only_coincident", "clock_offset_s": round(difference, 3), "zone_offset_h": None}
    return None


class _UnionFind:
    def __init__(self, items: list[str]):
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


@dataclass
class ProposedGroup:
    group_key: str
    analysis_ids: list[str]
    stations: list[str]
    start_iso: Optional[str]
    links: list[dict[str, Any]] = field(default_factory=list)
    review: list[dict[str, Any]] = field(default_factory=list)
    status: str = "PROPOSED"          # PROPOSED | NEEDS_REVIEW | SINGLE_RECORD
    gi_codes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_key": self.group_key,
            "analysis_ids": self.analysis_ids,
            "stations": self.stations,
            "gi_codes": self.gi_codes,
            "start_iso": self.start_iso,
            "status": self.status,
            "links": self.links,
            "review": self.review,
        }


def _group_key(analysis_ids: list[str]) -> str:
    digest = hashlib.sha1("|".join(sorted(analysis_ids)).encode("utf-8")).hexdigest()
    return f"grp_{digest[:12]}"


def propose_groups(records: list[IncidentRecord], context: Optional[ContextRegistry] = None) -> dict[str, Any]:
    """Group ``records`` into proposed incidents.

    Returns ``{"groups": [...], "review_links": [...]}``. Accepted links merge
    groups. Review links stay between groups, and each group a review link
    touches is marked ``NEEDS_REVIEW``."""
    facts = sorted((_facts(r, context) for r in records), key=lambda f: f.rid)
    uf = _UnionFind([f.rid for f in facts])
    accepted: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []

    for i, a in enumerate(facts):
        for b in facts[i + 1:]:
            link = _link(a, b, context)
            if link is None:
                continue
            link = {"a": a.rid, "b": b.rid, **link}
            if link["reason"] in ACCEPTED_REASONS:
                accepted.append(link)
                uf.union(a.rid, b.rid)
            else:
                review.append(link)

    by_rid = {f.rid: f for f in facts}
    corrections = _learn_clock_offsets(review, by_rid)
    still_review = []
    for link in review:
        learned = _learned_for(link, by_rid, corrections)
        if learned is None:
            still_review.append(link)
            continue
        link = {**link, "reason": "clock_corrected_match", "drift_reason": link["reason"],
                "learned_offset_s": learned["offset_s"], "learned_from_events": learned["events"]}
        accepted.append(link)
        uf.union(link["a"], link["b"])
    review = still_review

    members: dict[str, list[_Facts]] = {}
    for f in facts:
        members.setdefault(uf.find(f.rid), []).append(f)

    groups: list[ProposedGroup] = []
    root_of_group: dict[str, ProposedGroup] = {}
    for root, group_facts in members.items():
        ids = sorted(f.rid for f in group_facts)
        starts = [f.start for f in group_facts if f.start is not None]
        try:
            earliest = min(starts) if starts else None
        except TypeError:
            earliest = None
        codes = sorted({f.gi_code for f in group_facts if f.gi_code})
        group = ProposedGroup(
            group_key=_group_key(ids),
            analysis_ids=ids,
            stations=sorted({f.station for f in group_facts if f.station}),
            start_iso=earliest.isoformat() if earliest else None,
            links=[l for l in accepted if uf.find(l["a"]) == root],
            status="SINGLE_RECORD" if len(ids) == 1 else "PROPOSED",
            gi_codes=codes,
        )
        groups.append(group)
        root_of_group[root] = group

    review_links = []
    for link in review:
        ga, gb = root_of_group[uf.find(link["a"])], root_of_group[uf.find(link["b"])]
        if ga is gb:
            continue  # already tied by stronger evidence
        link = {**link, "group_a": ga.group_key, "group_b": gb.group_key}
        review_links.append(link)
        for g in (ga, gb):
            g.review.append(link)
            g.status = "NEEDS_REVIEW"

    groups.sort(key=lambda g: (g.start_iso or "", g.group_key))
    return {
        "groups": [g.to_dict() for g in groups],
        "review_links": review_links,
        "clock_corrections": [
            {"recorder_a": ra, "recorder_b": rb, **{k: v for k, v in c.items() if k != "members"}}
            for (ra, rb), c in sorted(corrections.items())
        ],
    }


def _pair_offset(link: dict[str, Any], by_rid: dict[str, _Facts]) -> Optional[tuple[tuple[str, str], float]]:
    """(recorder pair in sorted order, offset of the first recorder's clock
    over the second's at this fault)."""
    a, b = by_rid[link["a"]], by_rid[link["b"]]
    if not a.recorder or not b.recorder or a.recorder == b.recorder:
        return None
    offset = float(link["clock_offset_s"])           # a.fault - b.fault after any whole time zone
    if a.recorder < b.recorder:
        return (a.recorder, b.recorder), offset
    return (b.recorder, a.recorder), -offset


def _learn_clock_offsets(review: list[dict[str, Any]], by_rid: dict[str, _Facts]) -> dict[tuple[str, str], dict[str, Any]]:
    """Recorder pairs whose clocks differ by the same amount in several
    separate events. One event is never enough: a single drifted pair can
    as well be two faults minutes apart."""
    samples: dict[tuple[str, str], list[tuple[float, Optional[datetime]]]] = {}
    for link in review:
        if link["reason"] not in _DRIFT_REASONS:
            continue
        found = _pair_offset(link, by_rid)
        if found is None:
            continue
        pair, offset = found
        samples.setdefault(pair, []).append((offset, by_rid[link["a"]].start))

    learned = {}
    for pair, items in samples.items():
        items.sort(key=lambda x: x[0])
        best: list[tuple[float, Optional[datetime]]] = []
        for i, (offset, _) in enumerate(items):
            cluster = [x for x in items[i:] if x[0] - offset <= CLOCK_LEARN_AGREE_S]
            if len(cluster) > len(best):
                best = cluster
        events: list[datetime] = []
        for _, start in sorted(best, key=lambda x: (x[1] is None, x[1] or datetime.min)):
            if start is None:
                continue
            if all(abs(_seconds(start, e) or 0.0) > 3600.0 for e in events):
                events.append(start)
        if len(events) >= CLOCK_LEARN_MIN_EVENTS:
            offsets = sorted(x[0] for x in best)
            learned[pair] = {
                "offset_s": round(offsets[len(offsets) // 2], 3),
                "events": len(events),
                "first_event_iso": events[0].isoformat(),
                "last_event_iso": events[-1].isoformat(),
                "members": best,
            }
    return learned


def _learned_for(link: dict[str, Any], by_rid: dict[str, _Facts],
                 corrections: dict[tuple[str, str], dict[str, Any]]) -> Optional[dict[str, Any]]:
    if link["reason"] not in _DRIFT_REASONS:
        return None
    found = _pair_offset(link, by_rid)
    if found is None or found[0] not in corrections:
        return None
    pair, offset = found
    learned = corrections[pair]
    if abs(offset - learned["offset_s"]) > CLOCK_LEARN_AGREE_S:
        return None
    return learned
