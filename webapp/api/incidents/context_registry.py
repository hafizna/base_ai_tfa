"""Network context for grouping: which substation a record is from, and which
substations its line reaches.

Two local sources, both optional and never committed to this repository
(they hold PLN network data):

- an SLD registry (``TFA_SLD_REGISTRY``): a JSON file with ``names``
  (GI code to name) and ``rel`` (``[from_code, to_code, kv]`` relations), as
  exported from the SLD engine;
- a crosswalk (``TFA_CROSSWALK``): an .xlsx or .csv with one row per
  COMTRADE header (station, rec_dev_id) giving the GI code and the far-end
  GI codes. Correction columns filled in by the unit win over the draft
  columns.

Without either file every lookup returns nothing and grouping falls back to
header names alone.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

_DROP = r"\b(GITET|GIS|GI|PLTA|PLTU|PLTGU|PLTP|ULTG|BUS|\d+\s*KV)\b"


def _key(name: str) -> str:
    text = re.sub(r"\(.*?\)", " ", str(name or "").upper())
    return re.sub(r"[^A-Z]", "", re.sub(_DROP, " ", text))


def _abbrev(code: str, full: str) -> bool:
    if len(code) < 4 or len(code) >= len(full) or code[0] != full[0]:
        return False
    it = iter(full)
    return all(ch in it for ch in code)


def _codes(text: str) -> list[str]:
    return [c.strip().upper() for c in re.split(r"[,;/|]", str(text or "")) if c.strip()]


@dataclass
class Resolution:
    gi_code: Optional[str] = None
    far_codes: set[str] = field(default_factory=set)
    source: str = ""                      # "crosswalk" | "registry" | ""


class ContextRegistry:
    def __init__(self, names: dict[str, str], relations: list[tuple[str, str, str]],
                 crosswalk: Optional[dict[tuple[str, str], tuple[Optional[str], set[str]]]] = None):
        self.names = {c.upper(): n for c, n in names.items()}
        self.adjacent: dict[str, set[str]] = {}
        for a, b, _kv in relations:
            a, b = a.upper(), b.upper()
            self.adjacent.setdefault(a, set()).add(b)
            self.adjacent.setdefault(b, set()).add(a)
        self.crosswalk = crosswalk or {}
        self._keys: dict[str, set[str]] = {}
        for code, name in self.names.items():
            bare = re.sub(r"[^A-Z]", "", code.split("@")[0])
            self._keys[code] = {k for k in (_key(name), bare) if k}

    @property
    def empty(self) -> bool:
        return not self.names and not self.crosswalk

    def lookup_text(self, text: str) -> list[str]:
        """GI codes a free-text mention names: whole name or code first, then
        a PLN short code. Codes qualified by UP2B (``X@JTM``) lose to the bare
        code when both match."""
        tokens = [t for t in re.split(r"[^A-Z]+", re.sub(_DROP, " ", str(text or "").upper())) if len(t) >= 4]
        joined = re.sub(r"[^A-Z]", "", str(text or "").upper())
        found = [c for c, ks in self._keys.items() if any(k in tokens or (len(k) >= 5 and k in joined) for k in ks)]
        if not found:
            found = [c for c, ks in self._keys.items() if any(_abbrev(t, k) for t in tokens for k in ks if len(k) >= 5)]
        bare = {c for c in found if "@" not in c}
        return sorted(c for c in found if "@" not in c or c.split("@")[0] not in bare)

    def resolve(self, station: str, rec_dev_id: str, line_text: str) -> Resolution:
        row = self.crosswalk.get((station.strip().upper(), rec_dev_id.strip().upper()))
        if row and row[0]:
            return Resolution(row[0], set(row[1]), "crosswalk")
        own = self.lookup_text(station)
        sites = {re.sub(r"\d+$", "", c.split("@")[0]) for c in own}
        if len(own) > 1 and len(sites) == 1:
            # Buses of one complex (KSGHN, KSGHN7): GITET or 500 kV picks the
            # 500 kV code, anything else the plain one.
            extra_high = bool(re.search(r"GITET|500\s*KV", station.upper()))
            own = sorted(own, key=lambda c: (not c.endswith("7")) if extra_high else c.endswith("7"))[:1]
        if len(own) != 1:
            return Resolution()
        code = own[0]
        far = {c for c in self.lookup_text(f"{rec_dev_id} {line_text}") if c != code and c in self.adjacent.get(code, set())}
        return Resolution(code, far, "registry")

    def connected(self, a: str, b: str) -> bool:
        return b in self.adjacent.get(a, set())


def _read_rows(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True, data_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    header = [str(h or "").strip() for h in next(rows)]
    return [{h: ("" if v is None else str(v)) for h, v in zip(header, r)} for r in rows]


def _crosswalk(path: Path, registry: ContextRegistry) -> dict[tuple[str, str], tuple[Optional[str], set[str]]]:
    out = {}
    for row in _read_rows(path):
        station = row.get("Station di header", "").strip().upper()
        if not station:
            continue
        dev = row.get("rec_dev_id", "").strip().upper()
        gi = (row.get("GI (koreksi)") or row.get("Kode GI") or "").strip()
        if gi and gi.upper() not in registry.names:          # a name typed by the unit
            hits = registry.lookup_text(gi)
            gi = hits[0] if len(hits) == 1 else gi
        far_text = row.get("GI ujung lain (koreksi)") or row.get("Kode GI ujung lain") or ""
        far = set()
        for item in _codes(far_text):
            far.add(item if item in registry.names else (registry.lookup_text(item) or [item])[0])
        out[(station, dev)] = (gi.upper() or None, far)
    return out


@lru_cache(maxsize=4)
def _load(registry_path: str, crosswalk_path: str) -> ContextRegistry:
    names, relations = {}, []
    if registry_path and Path(registry_path).is_file():
        data = json.loads(Path(registry_path).read_text(encoding="utf-8"))
        names = data.get("names") or {}
        relations = [tuple(r[:3]) for r in data.get("rel") or []]
    registry = ContextRegistry(names, relations)
    if crosswalk_path and Path(crosswalk_path).is_file():
        registry.crosswalk = _crosswalk(Path(crosswalk_path), registry)
    return registry


def load_context() -> ContextRegistry:
    return _load(os.getenv("TFA_SLD_REGISTRY", ""), os.getenv("TFA_CROSSWALK", ""))
