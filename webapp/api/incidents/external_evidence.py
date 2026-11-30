"""Evidence from outside the incident's own records, under one contract.

TFA is the evidence layer, not the answer layer. Fault cause and fault
location also come from other places: SMDE/RIFLE, a patrol report, a manual
export from a unit, TFA's own double-ended location. Each arrives as a
*claim* with the same shape, so the incident can lay them side by side with
its own readings, and so a source can change (a manual export today, an API
after integration) without the incident logic changing.

A claim::

    {
      "kind": "CAUSE" | "LOCATION" | "RECLOSE_OUTCOME",
      "source_system": "SMDE_RIFLE" | "PATROL" | "FIELD_INSPECTION" | "LOCAL_DE_FL"
                       | "LIGHTNING_DETECTION" | "MANUAL_IMPORT",
      "source_ref": "<id in the source system>",
      "observed_at_iso": "<when the source says the fault happened>",
      "gi_code": "<GI code, optional>", "far_gi_code": "<optional>",
      "line_name": "<optional>",
      "value": <CAUSE: label, LOCATION: {"distance_km", "from_gi_code", "tower"},
                RECLOSE_OUTCOME: "SUCCESSFUL" | "FAILED">,
      "uncertainty": <LOCATION: km, else null>,
      "status": "CONFIRMED" | "REPORTED",
    }

Rules the incident applies:

- Only a CONFIRMED cause from a patrol or field inspection confirms the root
  cause. Everything else is a reading next to the records' own.
- Two sources that disagree on the cause are reported, never resolved here.
- Locations are listed per source with their uncertainty. No source wins
  silently.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Protocol

CLAIM_KINDS = {"CAUSE", "LOCATION", "RECLOSE_OUTCOME"}
SOURCE_SYSTEMS = {"SMDE_RIFLE", "PATROL", "FIELD_INSPECTION", "LOCAL_DE_FL", "LIGHTNING_DETECTION", "MANUAL_IMPORT"}
CLAIM_STATUSES = {"CONFIRMED", "REPORTED"}
# Sources whose CONFIRMED cause is ground truth for the incident.
FIELD_SOURCES = {"PATROL", "FIELD_INSPECTION"}

# Evidence type each source is filed under (models.EVIDENCE_TYPES).
EVIDENCE_TYPE_FOR_SOURCE = {
    "SMDE_RIFLE": "EXTERNAL_SYSTEM",
    "PATROL": "PATROL_REPORT",
    "FIELD_INSPECTION": "FIELD_INSPECTION",
    "LOCAL_DE_FL": "REMOTE_END_COMTRADE",
    "LIGHTNING_DETECTION": "LIGHTNING_DETECTION",
    "MANUAL_IMPORT": "EXTERNAL_SYSTEM",
}


class ClaimError(ValueError):
    pass


def validate_claim(claim: dict[str, Any]) -> dict[str, Any]:
    """The claim with defaults filled in, or ClaimError naming what is wrong."""
    if not isinstance(claim, dict):
        raise ClaimError("claim must be an object.")
    kind = str(claim.get("kind", "")).upper()
    source = str(claim.get("source_system", "")).upper()
    status = str(claim.get("status", "REPORTED")).upper()
    if kind not in CLAIM_KINDS:
        raise ClaimError(f"Unknown claim kind '{claim.get('kind')}'.")
    if source not in SOURCE_SYSTEMS:
        raise ClaimError(f"Unknown source_system '{claim.get('source_system')}'.")
    if status not in CLAIM_STATUSES:
        raise ClaimError(f"Unknown claim status '{claim.get('status')}'.")
    value = claim.get("value")
    if kind == "LOCATION":
        if not isinstance(value, dict) or (value.get("distance_km") is None and not value.get("tower")):
            raise ClaimError("A LOCATION claim needs value.distance_km or value.tower.")
        if value.get("distance_km") is not None:
            value = {**value, "distance_km": float(value["distance_km"])}
    elif kind == "CAUSE":
        if not str(value or "").strip():
            raise ClaimError("A CAUSE claim needs a value.")
        value = str(value).strip().upper()
    elif kind == "RECLOSE_OUTCOME":
        value = str(value or "").strip().upper()
        if value not in {"SUCCESSFUL", "FAILED"}:
            raise ClaimError("A RECLOSE_OUTCOME claim value is SUCCESSFUL or FAILED.")
    uncertainty = claim.get("uncertainty")
    return {
        "kind": kind,
        "source_system": source,
        "source_ref": claim.get("source_ref"),
        "observed_at_iso": claim.get("observed_at_iso"),
        "gi_code": (claim.get("gi_code") or None),
        "far_gi_code": (claim.get("far_gi_code") or None),
        "line_name": claim.get("line_name"),
        "value": value,
        "uncertainty": float(uncertainty) if uncertainty not in (None, "") else None,
        "status": status,
    }


# --- Adapters ----------------------------------------------------------------

class ClaimAdapter(Protocol):
    """A source of claims. Today: a file from a unit. Later: an API."""

    source_system: str

    def fetch(self) -> list[dict[str, Any]]: ...


@dataclass
class ManualImportAdapter:
    """Claims from a CSV a unit exported (SMDE/RIFLE report, patrol log).

    Columns: kind, source_system, source_ref, observed_at_iso, gi_code,
    far_gi_code, line_name, value, distance_km, tower, uncertainty, status.
    ``value`` is used for CAUSE and RECLOSE_OUTCOME, ``distance_km`` and
    ``tower`` for LOCATION."""

    text: str
    source_system: str = "MANUAL_IMPORT"

    def fetch(self) -> list[dict[str, Any]]:
        claims, errors = [], []
        for line_no, row in enumerate(csv.DictReader(io.StringIO(self.text)), start=2):
            row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            kind = row.get("kind", "").upper()
            value: Any = row.get("value")
            if kind == "LOCATION":
                value = {"distance_km": row.get("distance_km") or None, "tower": row.get("tower") or None,
                         "from_gi_code": row.get("gi_code") or None}
            try:
                claims.append(validate_claim({
                    **row, "source_system": row.get("source_system") or self.source_system, "value": value,
                }))
            except (ClaimError, ValueError) as exc:
                errors.append({"line": line_no, "reason": str(exc)})
        self.errors = errors
        return claims


@dataclass
class RifleApiAdapter:
    """SMDE/RIFLE over an API. Not integrated yet: the integration waits on
    the change request. Returns nothing and says so, rather than pretending."""

    source_system: str = "SMDE_RIFLE"
    status: str = "NOT_INTEGRATED"

    def fetch(self) -> list[dict[str, Any]]:
        return []


# --- Assessment ---------------------------------------------------------------

def assess_external(claims: Iterable[dict[str, Any]], cause_assessment: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Lay external claims next to the incident's own cause reading.

    Returns the claims grouped by kind, whether the root cause is confirmed
    by the field, and where sources disagree with each other or with the
    records."""
    claims = [validate_claim(c) for c in claims]
    causes = [c for c in claims if c["kind"] == "CAUSE"]
    locations = [c for c in claims if c["kind"] == "LOCATION"]
    reclose = [c for c in claims if c["kind"] == "RECLOSE_OUTCOME"]

    confirmed = [c for c in causes if c["status"] == "CONFIRMED" and c["source_system"] in FIELD_SOURCES]
    confirmed_values = sorted({c["value"] for c in confirmed})
    root_cause = confirmed_values[0] if len(confirmed_values) == 1 else "UNCONFIRMED"

    lead = (cause_assessment or {}).get("leading_hypothesis")
    conflicts = []
    if len(confirmed_values) > 1:
        conflicts.append({"type": "FIELD_SOURCES_DISAGREE", "values": confirmed_values})
    external_values = sorted({c["value"] for c in causes})
    if len(external_values) > 1:
        conflicts.append({"type": "EXTERNAL_SOURCES_DISAGREE", "values": external_values})
    if lead:
        against = sorted({c["value"] for c in causes if c["value"] != str(lead).upper()})
        if against:
            conflicts.append({"type": "RECORDS_DISAGREE_WITH_EXTERNAL", "records": lead, "external": against})

    distances = [c["value"]["distance_km"] for c in locations if c["value"].get("distance_km") is not None]
    location_spread = round(max(distances) - min(distances), 3) if len(distances) > 1 else None

    return {
        "claims": claims,
        "cause_claims": causes,
        "location_claims": locations,
        "reclose_claims": reclose,
        "incident_root_cause": root_cause,
        "root_cause_basis": [c["source_ref"] for c in confirmed] if root_cause != "UNCONFIRMED" else [],
        "location_spread_km": location_spread,
        "conflicts": conflicts,
    }


def claims_from_evidence(evidence_items: Iterable[Any]) -> list[dict[str, Any]]:
    """The structured claims carried by an incident's evidence entries.
    Free-text evidence without a claim is left out."""
    out = []
    for item in evidence_items:
        claim = getattr(item, "claim", None)
        if claim:
            out.append(claim)
    return out
