"""Batch multi-COMTRADE upload — Stage 2.

Pairs uploaded files into COMTRADE records (.cfg+.dat by case-insensitive
stem within one folder, or one .cff each), parses them sequentially (bounded
— one record's waveform in memory at a time, matching the single-record
upload path), saves each as a Stage 0 analysis session, keeps its original
files with the incident (``raw_store``), and attaches it to an incident.

A whole folder may be uploaded: file names then carry their folder path
("CBF B DIAMETER 2_/DR/Monday ….CFG"). Two relays often name their records
alike, so pairing is per folder, and the folder path is kept because it says
which relay a record came from. Relay event lists (MiCOM ``.evt``) uploaded
alongside are kept with the incident under their folder path.

Default mode is atomic: if any file/pairing error occurs, nothing is saved
and nothing is attached. ``partial_success=True`` processes every valid pair
and reports per-file errors for the rest, without rolling back the valid
ones.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from core.cff_parser import CffParseError, parse_cff_bytes
from core.comtrade_parser import ComtradeRecord, parse_comtrade
from ..record_analysis import build_record_analysis
from ..routers.upload import _record_to_out  # reuse the exact Stage 0 payload shape
from ..storage import delete_analysis, save_analysis
from . import raw_store
from . import service as incident_service
from .service import IncidentServiceError

EVENT_SUFFIXES = (".evt",)


@dataclass
class UploadedFile:
    filename: str
    content_type: Optional[str]
    data: bytes


@dataclass
class PairingError:
    files: list[str]
    reason: str


@dataclass
class RecordPair:
    kind: str  # "cff" | "cfg_dat"
    files: list[UploadedFile]
    stem: str


@dataclass
class BatchRecordResult:
    analysis_id: Optional[str]
    incident_record_id: Optional[str]
    source_files: list[str]
    status: str  # "created" | "error"
    error: Optional[str] = None


@dataclass
class BatchUploadResult:
    incident_id: str
    records_created: list[BatchRecordResult] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    reconstruction_status: str = "not_run"
    event_files: list[str] = field(default_factory=list)


def _stem(filename: str) -> str:
    """Pairing key: the folder path and the case-insensitive file stem."""
    rel = raw_store.safe_relative_path(filename)
    folder, _, name = rel.rpartition("/")
    return f"{folder.casefold()}/{Path(name).stem.casefold()}" if folder else Path(name).stem.casefold()


def _suffix(filename: str) -> str:
    return Path(filename).suffix.casefold()


def pair_files(files: list[UploadedFile]) -> tuple[list[RecordPair], list[PairingError]]:
    """Pair uploaded files into COMTRADE records.

    Rules (spec section 1):
      1. .cfg/.dat paired by case-insensitive filename stem.
      2. Each .cff is its own record.
      3. Orphan .cfg -> error.
      4. Orphan .dat -> error.
      5. Duplicate same-stem pair in one request -> error.
      6. Every problem file is reported individually, not one generic failure.
    """
    cff_files = [f for f in files if _suffix(f.filename) == ".cff"]
    cfg_files = [f for f in files if _suffix(f.filename) == ".cfg"]
    dat_files = [f for f in files if _suffix(f.filename) == ".dat"]
    unsupported = [f for f in files if _suffix(f.filename) not in (".cff", ".cfg", ".dat", *EVENT_SUFFIXES)]

    pairs: list[RecordPair] = []
    errors: list[PairingError] = []

    for f in unsupported:
        errors.append(PairingError(files=[f.filename], reason=f"Unsupported file type '{_suffix(f.filename) or '(none)'}'."))

    for f in cff_files:
        pairs.append(RecordPair(kind="cff", files=[f], stem=_stem(f.filename)))

    cfg_by_stem: dict[str, list[UploadedFile]] = {}
    for f in cfg_files:
        cfg_by_stem.setdefault(_stem(f.filename), []).append(f)
    dat_by_stem: dict[str, list[UploadedFile]] = {}
    for f in dat_files:
        dat_by_stem.setdefault(_stem(f.filename), []).append(f)

    all_stems = sorted(set(cfg_by_stem) | set(dat_by_stem))
    for stem in all_stems:
        cfgs = cfg_by_stem.get(stem, [])
        dats = dat_by_stem.get(stem, [])

        if len(cfgs) > 1 or len(dats) > 1:
            errors.append(PairingError(
                files=[f.filename for f in cfgs + dats],
                reason=f"Duplicate files for stem '{stem}' — expected exactly one .cfg and one .dat.",
            ))
            continue
        if cfgs and not dats:
            errors.append(PairingError(files=[cfgs[0].filename], reason="Orphan .cfg file with no matching .dat file."))
            continue
        if dats and not cfgs:
            errors.append(PairingError(files=[dats[0].filename], reason="Orphan .dat file with no matching .cfg file."))
            continue

        pairs.append(RecordPair(kind="cfg_dat", files=[cfgs[0], dats[0]], stem=stem))

    return pairs, errors


def _parse_pair(pair: RecordPair) -> ComtradeRecord:
    if pair.kind == "cff":
        cff_file = pair.files[0]
        try:
            return parse_cff_bytes(cff_file.data, cff_file.filename)
        except CffParseError as exc:
            raise ValueError(f"Could not parse ABB CFF file '{cff_file.filename}'. {exc}") from exc

    cfg_file = next(f for f in pair.files if _suffix(f.filename) == ".cfg")
    dat_file = next(f for f in pair.files if _suffix(f.filename) == ".dat")
    with tempfile.TemporaryDirectory(prefix="dfr_batch_upload_") as tmp_dir:
        tmp = Path(tmp_dir)
        cfg_path = tmp / Path(raw_store.safe_relative_path(cfg_file.filename)).name
        dat_path = tmp / Path(raw_store.safe_relative_path(dat_file.filename)).name
        cfg_path.write_bytes(cfg_file.data)
        dat_path.write_bytes(dat_file.data)
        record = parse_comtrade(str(cfg_path), str(dat_path))
        if record is None:
            raise ValueError(f"Could not parse COMTRADE pair '{cfg_file.filename}' / '{dat_file.filename}'.")
        return record


def run_batch_upload(
    incident_id: str,
    files: list[UploadedFile],
    *,
    partial_success: bool = False,
    attachment_role: str = "UNKNOWN",
    bay_name: Optional[str] = None,
    protection_type: Optional[str] = None,
    override_warnings: bool = False,
) -> BatchUploadResult:
    """Pair, parse, save, and attach every valid record in ``files`` to
    ``incident_id``. Sequential processing keeps at most one record's
    waveform in memory at a time (bounded memory, per spec section 1/16).

    Atomic by default: if pairing produces any error, or parsing/attachment
    of any pair fails, no analysis is saved and nothing is attached — the
    incident is left exactly as it was. With ``partial_success=True``,
    already-successful records are kept and only the failing files are
    reported as errors.
    """
    incident_service.get_incident(incident_id)  # 404 if missing

    pairs, pairing_errors = pair_files(files)
    result = BatchUploadResult(incident_id=incident_id)

    if pairing_errors and not partial_success:
        result.errors = [{"files": e.files, "reason": e.reason} for e in pairing_errors]
        result.reconstruction_status = "aborted_atomic"
        return result

    result.errors = [{"files": e.files, "reason": e.reason} for e in pairing_errors]

    saved_analysis_ids: list[str] = []
    attached: list[BatchRecordResult] = []
    failures: list[BatchRecordResult] = []

    for pair in pairs:
        filenames = [raw_store.safe_relative_path(f.filename) for f in pair.files]
        analysis_id = None
        try:
            record = _parse_pair(pair)
            if record is None or record.total_samples <= 0:
                raise ValueError("Parsed record has no samples.")

            payload = _record_to_out(record)
            analysis_id = save_analysis(payload)
            saved_analysis_ids.append(analysis_id)
            raw_store.save_record_files(analysis_id, [(f.filename, f.data) for f in pair.files])

            incident_record = incident_service.attach_record(
                incident_id,
                analysis_id=analysis_id,
                attachment_role=attachment_role,
                bay_name=bay_name,
                protection_type=protection_type,
                source_filename=filenames[0] if pair.kind == "cff" else f"{filenames[0]}+{Path(filenames[1]).name}",
                override_warnings=override_warnings,
            )
            attached.append(BatchRecordResult(
                analysis_id=analysis_id,
                incident_record_id=incident_record.incident_record_id,
                source_files=filenames,
                status="created",
            ))
        except (ValueError, IncidentServiceError) as exc:
            if analysis_id:
                raw_store.delete_record_files(analysis_id)      # not attached: nothing to keep them for
            failures.append(BatchRecordResult(
                analysis_id=None,
                incident_record_id=None,
                source_files=filenames,
                status="error",
                error=str(exc),
            ))
        except Exception as exc:  # pragma: no cover - defensive; parser/attach must not crash the batch
            if analysis_id:
                raw_store.delete_record_files(analysis_id)
            failures.append(BatchRecordResult(
                analysis_id=None,
                incident_record_id=None,
                source_files=filenames,
                status="error",
                error=f"Unexpected error: {exc}",
            ))

    if failures and not partial_success:
        # Roll back: detach anything we attached and delete saved analyses
        # so the incident and analysis-session store are left unchanged.
        for rec in attached:
            try:
                incident_service.detach_record(incident_id, rec.incident_record_id)
            except IncidentServiceError:
                pass
        for analysis_id in saved_analysis_ids:
            delete_analysis(analysis_id)
            raw_store.delete_record_files(analysis_id)

        result.records_created = []
        result.errors = result.errors + [{"files": f.source_files, "reason": f.error} for f in failures]
        result.reconstruction_status = "aborted_atomic"
        return result

    result.event_files = [raw_store.save_event_file(incident_id, f.filename, f.data)
                          for f in files if _suffix(f.filename) in EVENT_SUFFIXES]
    result.records_created = attached
    result.errors = result.errors + [{"files": f.source_files, "reason": f.error} for f in failures]
    result.reconstruction_status = "completed" if attached and not failures else ("partial" if attached else "failed")
    return result


def ingest_and_propose(files: list[UploadedFile]) -> dict[str, Any]:
    """Analyse every record in ``files`` without attaching it anywhere, then
    propose which records belong to one incident.

    For a folder or a day of records from many bays: the operator reviews the
    proposed groups and turns each confirmed one into an incident
    (``create_incident_from_group``). Records that fail to pair or parse are
    reported and not kept."""
    pairs, pairing_errors = pair_files(files)
    errors = [{"files": e.files, "reason": e.reason} for e in pairing_errors]
    records = []
    for pair in pairs:
        filenames = [raw_store.safe_relative_path(f.filename) for f in pair.files]
        analysis_id = None
        try:
            record = _parse_pair(pair)
            if record is None or record.total_samples <= 0:
                raise ValueError("Parsed record has no samples.")
            payload = _record_to_out(record)
            analysis_id = save_analysis(payload)
            raw_store.save_record_files(analysis_id, [(f.filename, f.data) for f in pair.files])
            records.append({
                "analysis_id": analysis_id,
                "source_files": filenames,
                "source_filename": filenames[0] if pair.kind == "cff" else f"{filenames[0]}+{Path(filenames[1]).name}",
                "station_name": payload.get("station_name"),
                "rec_dev_id": payload.get("rec_dev_id"),
                "start_time_iso": payload.get("start_time_iso"),
            })
        except Exception as exc:  # one bad record must not stop the batch
            if analysis_id:
                raw_store.delete_record_files(analysis_id)
                delete_analysis(analysis_id)
            errors.append({"files": filenames, "reason": str(exc)})
    proposal = incident_service.propose_incident_groups([r["analysis_id"] for r in records]) if records else {
        "groups": [], "review_links": [], "clock_corrections": []}
    return {"records": records, "errors": errors, **proposal}
