"""
COMTRADE Parser
===============
Robust parser for IEEE C37.111 COMTRADE files (.cfg + .dat pairs).
Handles multiple relay vendors, converts to primary values, normalizes channel names.
"""

from dataclasses import dataclass, field
from typing import Optional, List
from pathlib import Path
import logging
import os
import re
import shutil
import tempfile
import numpy as np

try:
    from comtrade import Comtrade
except ImportError:
    raise ImportError("comtrade library not found. Install with: pip install comtrade")

from .channel_normalizer import normalize_channel_name, detect_manufacturer

logger = logging.getLogger(__name__)


def _windows_long_path(path: str | Path) -> str:
    """Return a Windows long-path-safe string when needed."""
    raw = str(path)
    if os.name != "nt":
        return raw
    if raw.startswith("\\\\?\\"):
        return raw
    if raw.startswith("\\\\"):
        return "\\\\?\\UNC\\" + raw.lstrip("\\")

    abs_raw = os.path.abspath(raw)
    if re.match(r"^[A-Za-z]:[\\/]", abs_raw):
        return "\\\\?\\" + abs_raw.replace("/", "\\")
    return raw


def _path_exists(path: str | Path) -> bool:
    """Path.exists() with a Windows long-path fallback."""
    raw = str(path)
    return Path(raw).exists() or Path(_windows_long_path(raw)).exists()


@dataclass
class AnalogChannel:
    """Represents a single analog channel with normalized metadata."""
    id: str                     # Original channel ID from .cfg
    name: str                   # Original channel name from .cfg
    canonical_name: str         # Normalized name (VA, IA, etc.)
    unit: str                   # Standardized: "kV" for voltage, "A" for current
    phase: Optional[str]        # "A", "B", "C", "N", or None
    measurement: str            # "voltage" or "current"
    ct_primary: float           # CT/VT primary value from .cfg (metadata only)
    ct_secondary: float         # CT/VT secondary value from .cfg (metadata only)
    scale_a: float              # Raw COMTRADE channel scale factor "a" (metadata)
    scale_b: float              # Raw COMTRADE channel offset "b" (metadata)
    samples: np.ndarray         # Waveform in PRIMARY values: kV for voltage, A for current
    pors: str = "P"             # COMTRADE P/S flag: values already primary ("P") or secondary ("S")


@dataclass
class StatusChannel:
    """Represents a digital/status channel."""
    id: str
    name: str
    samples: np.ndarray         # 0/1 values


@dataclass
class ComtradeRecord:
    """
    Complete parsed COMTRADE record with all metadata and waveforms.
    All analog channels are converted to primary values.
    """
    # Metadata
    station_name: str
    rec_dev_id: str            # Relay model identifier
    rev_year: str              # COMTRADE revision year
    sampling_rates: List[tuple]  # List of (rate_hz, end_sample) tuples
    trigger_time: float        # Trigger offset from recording start in seconds (0 if unknown)
    total_samples: int
    frequency: float           # Nominal frequency (should be 50 Hz for Indonesia)

    # Channel data
    analog_channels: List[AnalogChannel]
    status_channels: List[StatusChannel]
    time: np.ndarray           # Time axis in seconds (relative to trigger)

    # Source info
    cfg_path: str
    dat_path: Optional[str]

    # Absolute COMTRADE timing metadata (Stage 0). All optional — COMTRADE files
    # do not always carry a usable wall-clock timestamp, and we never guess one.
    # ISO 8601, no timezone conversion or inference applied — this is the naive
    # local datetime exactly as the CFG's date/time lines encode it.
    start_time_iso: Optional[str] = None
    trigger_time_iso: Optional[str] = None
    trigger_offset_s: float = 0.0      # Same value as trigger_time; kept as an explicit alias
    time_code: Optional[str] = None    # CFG line 2 "time_code" (COMTRADE 2013 timezone field)
    local_code: Optional[str] = None   # CFG line 2 "local_code"
    clock_quality: Optional[str] = None  # Sync/leap-second quality flag, if present in the CFG

    # Parsing diagnostics
    warnings: List[str] = field(default_factory=list)  # Any issues found during parsing


def parse_comtrade(cfg_path: str, dat_path: Optional[str] = None) -> Optional[ComtradeRecord]:
    """
    Parse a COMTRADE file pair (.cfg + .dat).

    Args:
        cfg_path: Path to .cfg file. Will auto-find .dat if not provided.
        dat_path: Optional explicit path to .dat file.

    Returns:
        ComtradeRecord with all channels in primary values, or None if unreadable.

    Note:
        - If .dat is missing, still parses .cfg metadata (returns empty samples with warning)
        - Never crashes - returns None only for truly unreadable files
        - All warnings are logged and stored in record.warnings
    """
    cfg_path = _windows_long_path(cfg_path)
    cfg_path_obj = Path(cfg_path)

    if not _path_exists(cfg_path):
        logger.error(f"CFG file not found: {cfg_path}")
        return None

    # Auto-find .dat file if not provided
    if dat_path is None:
        dat_path = _find_dat_file(cfg_path_obj)

    warnings = []

    try:
        # Use comtrade library for basic parsing
        com = Comtrade()

        # Handle encoding issues
        try:
            com.load(str(cfg_path_obj), str(dat_path) if dat_path else None)
        except UnicodeDecodeError:
            logger.warning(
                "Unicode decode failed for %s, retrying without optional sidecar files",
                cfg_path,
            )
            warnings.append("Optional COMTRADE sidecar could not be decoded - loaded CFG/DAT only")
            try:
                com = Comtrade()
                _load_without_optional_sidecars(com, cfg_path_obj, dat_path)
            except Exception as exc:
                # The CFG itself is not UTF-8 (e.g. "Ø" in a Sigra channel name).
                logger.warning("CFG/DAT-only load failed for %s (%s), retrying with sanitized CFG", cfg_path, exc)
                warnings.append("CFG is not UTF-8 - retrying with sanitized CFG")
                com = Comtrade()
                _load_with_sanitized_cfg(com, cfg_path_obj, dat_path)
        except Exception as exc:
            logger.warning(
                "Primary COMTRADE load failed for %s (%s), retrying with sanitized CFG copy",
                cfg_path,
                exc,
            )
            warnings.append("Primary COMTRADE parse failed - retrying with sanitized CFG")
            com = Comtrade()
            _load_with_sanitized_cfg(com, cfg_path_obj, dat_path)

        if dat_path is None or not _path_exists(dat_path):
            warnings.append("DAT file not found - metadata only")

        # Detect manufacturer
        manufacturer = detect_manufacturer(com.rec_dev_id, com.station_name)

        # Parse analog channels
        analog_channels = _parse_analog_channels(com, manufacturer, warnings)

        # Parse status channels
        status_channels = _parse_status_channels(com)

        # Extract time axis
        time = np.array(com.time) if hasattr(com, 'time') and len(com.time) > 0 else np.array([])

        # Extract sampling rates
        sampling_rates = []
        if hasattr(com.cfg, 'sample_rates') and len(com.cfg.sample_rates) > 0:
            for rate_info in com.cfg.sample_rates:
                if isinstance(rate_info, (list, tuple)) and len(rate_info) >= 2:
                    sampling_rates.append((float(rate_info[0]), int(rate_info[1])))
                else:
                    logger.warning(f"Unexpected sample_rates format: {rate_info}")
                    warnings.append(f"Unexpected sample rate format")

        # Get trigger offset from recording start (seconds).
        # The comtrade library stores start_time / trigger_time as datetime objects;
        # float(datetime) raises TypeError which we handle here.
        trigger_time = 0.0
        start_time_iso: Optional[str] = None
        trigger_time_iso: Optional[str] = None
        # NOTE: the `comtrade` library exposes these as `start_timestamp` /
        # `trigger_timestamp` properties (NOT `start_time` / `trigger_time` —
        # those attributes don't exist on Comtrade objects at all, so the old
        # `hasattr(com, 'start_time')` guard was always False and this block
        # silently never ran, for every file, regardless of vendor). The
        # properties default to datetime(1900, 1, 1) when the CFG's
        # COMTRADE-2013 timestamp line was empty/unparseable — treat that
        # sentinel as "no data" rather than a real 1900 timestamp.
        _EPOCH_SENTINEL_YEAR = 1900
        if hasattr(com, 'start_timestamp') and hasattr(com, 'trigger_timestamp'):
            try:
                from datetime import datetime as _dt
                st, tt = com.start_timestamp, com.trigger_timestamp
                if (
                    isinstance(st, _dt) and isinstance(tt, _dt)
                    and st.year != _EPOCH_SENTINEL_YEAR and tt.year != _EPOCH_SENTINEL_YEAR
                ):
                    offset = (tt - st).total_seconds()
                    if offset >= 0:
                        trigger_time = offset
                    # Absolute wall-clock timestamps, taken as-is from the CFG.
                    # No timezone is attached or inferred here (naive datetime.isoformat()).
                    start_time_iso = st.isoformat()
                    trigger_time_iso = tt.isoformat()
                elif isinstance(tt, (int, float)):
                    trigger_time = float(tt)
            except Exception:
                warnings.append("Could not parse trigger time offset")

        if start_time_iso is None or trigger_time_iso is None:
            warnings.append("Absolute COMTRADE start/trigger timestamp not available - timing is relative only")

        # Timezone / clock-quality metadata (COMTRADE 2013 CFG line 2: time_code,local_code).
        # These are NEVER inferred from station name or any other heuristic - null + warning
        # is the correct behavior when the CFG does not carry them.
        time_code: Optional[str] = None
        local_code: Optional[str] = None
        clock_quality: Optional[str] = None
        cfg_obj = getattr(com, "cfg", None)
        if cfg_obj is not None:
            # The bundled `comtrade` library only exposes these as private attributes
            # (no public property), and always initializes them to 0 even when the
            # CFG's COMTRADE-2013 line 2 was never actually present. We can't tell
            # "explicitly UTC" apart from "field absent" from this library, so treat
            # a present attribute as authoritative rather than guessing further.
            raw_time_code = getattr(cfg_obj, "_time_code", None)
            raw_local_code = getattr(cfg_obj, "_local_code", None)
            raw_clock_quality = getattr(cfg_obj, "_leap_second", None)
            if raw_time_code is not None:
                time_code = str(raw_time_code)
            if raw_local_code is not None:
                local_code = str(raw_local_code)
            if raw_clock_quality is not None:
                clock_quality = str(raw_clock_quality)
        if time_code is None and local_code is None:
            warnings.append("COMTRADE time_code/local_code not available - timezone unknown, not inferred")
        if clock_quality is None:
            warnings.append("Clock quality/sync source not available in this COMTRADE file")

        # Get frequency
        frequency = 50.0  # Default for Indonesia
        if hasattr(com, 'frequency') and com.frequency:
            frequency = float(com.frequency)
        elif hasattr(com.cfg, 'frequency') and com.cfg.frequency:
            frequency = float(com.cfg.frequency)

        # Validate frequency
        if not (45.0 <= frequency <= 65.0):
            warnings.append(f"Unusual frequency: {frequency} Hz (expected ~50 Hz)")

        # Create record
        record = ComtradeRecord(
            station_name=com.station_name or "UNKNOWN",
            rec_dev_id=com.rec_dev_id or "UNKNOWN",
            rev_year=str(com.rev_year) if hasattr(com, 'rev_year') else "1999",
            sampling_rates=sampling_rates,
            trigger_time=trigger_time,
            total_samples=len(time),
            frequency=frequency,
            analog_channels=analog_channels,
            status_channels=status_channels,
            time=time,
            cfg_path=str(cfg_path_obj),
            dat_path=str(dat_path) if dat_path else None,
            start_time_iso=start_time_iso,
            trigger_time_iso=trigger_time_iso,
            trigger_offset_s=trigger_time,
            time_code=time_code,
            local_code=local_code,
            clock_quality=clock_quality,
            warnings=warnings
        )

        logger.info(f"Successfully parsed {cfg_path_obj.name}: {len(analog_channels)} analog, {len(status_channels)} status channels")
        return record

    except Exception as e:
        logger.error(f"Failed to parse {cfg_path}: {e}", exc_info=True)
        return None


def _load_without_optional_sidecars(com: Comtrade, cfg_path: Path, dat_path: Optional[str]) -> None:
    """
    Retry COMTRADE loading from a temporary folder containing only CFG/DAT.

    Some field recordings ship `.INF` files encoded as UTF-16 or vendor-specific
    text that the upstream `comtrade` library always tries to open as UTF-8.
    Copying only the required pair lets us keep parsing the actual oscillography.
    """
    with tempfile.TemporaryDirectory(prefix="comtrade_no_sidecar_") as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        tmp_cfg = tmp_dir_path / cfg_path.name
        shutil.copy2(cfg_path, tmp_cfg)

        tmp_dat = None
        if dat_path and _path_exists(dat_path):
            tmp_dat = tmp_dir_path / Path(dat_path).name
            shutil.copy2(dat_path, tmp_dat)

        com.load(str(tmp_cfg), str(tmp_dat) if tmp_dat else None)


def _load_with_sanitized_cfg(com: Comtrade, cfg_path: Path, dat_path: Optional[str]) -> None:
    """
    Retry loading a COMTRADE pair after normalizing a few vendor-specific CFG quirks.

    Some field recordings use:
      - a first header line with extra trailing fields after the recorder/device ID
      - timestamps in the other day/month order than the bundled `comtrade`
        parser reads for the file's revision (it reads MM/DD/YYYY for 1991
        and DD/MM/YYYY for 1999 and later)

    The fallback keeps the original CFG/DAT content but rewrites only the parts that
    confuse the third-party parser.
    """
    date_re = re.compile(r"^(?P<first>\d{1,2})/(?P<second>\d{1,2})/(?P<year>\d{4})(?P<rest>,.*)$")

    with tempfile.TemporaryDirectory(prefix="comtrade_sanitized_") as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        tmp_cfg = tmp_dir_path / cfg_path.name
        tmp_dat = None

        cfg_lines = _read_cfg_lines(cfg_path)

        if cfg_lines:
            first_line_parts = [part.strip() for part in cfg_lines[0].split(",")]
            # The bundled parser accepts either "station,rec_dev_id" (2 fields,
            # pre-1999) or "station,rec_dev_id,rev_year" (3 fields) — anything
            # else (e.g. a trailing empty field from a stray comma) makes it
            # fall back to unpacking only 2 values and silently default
            # rev_year to REV_1991, which flips DD/MM/YYYY date parsing to
            # MM/DD/YYYY for every timestamp in the file. Truncating to the
            # first 2 fields (the old behavior here) throws away a real
            # rev_year field whenever more than 3 fields are present (e.g.
            # "NR,LINE_DISTANCE_RELAY,1999," from a trailing comma) and
            # induces exactly that corruption — keep the first 3 fields
            # instead so a genuine rev_year survives, and only drop the
            # header down to 2 fields when there wasn't a 3rd field to begin
            # with (a real 2-field pre-1999 header).
            if len(first_line_parts) > 3:
                if re.fullmatch(r"\d{4}", first_line_parts[-1]):
                    # "GI WONOSOBO_2,WADASLINTANG 1,2,1999": a comma inside the
                    # device name; the revision is the last field.
                    first_line_parts = [first_line_parts[0], " ".join(first_line_parts[1:-1]), first_line_parts[-1]]
                else:
                    first_line_parts = first_line_parts[:3]
                cfg_lines[0] = ",".join(first_line_parts)
            if len(first_line_parts) == 3 and first_line_parts[2] not in ("1991", "1999", "2013"):
                # Recorders write revisions the parser does not know ("1997"
                # from Sigra4, "19" from a Siemens 7SA522). Their dates are
                # day first, as in 1999 and later.
                first_line_parts[2] = "1999"
                cfg_lines[0] = ",".join(first_line_parts)
            # Swap a date only when the order the parser will read it in puts
            # a value above 12 in the month: "26/05/2025" stays as it is in a
            # 1999 file ("NR,LINE_DISTANCE_RELAY,1999," from a NARI PCS-902)
            # and becomes "05/26/2025" in a 1991 one.
            modern = len(first_line_parts) >= 3 and first_line_parts[2] in ("1999", "2001", "2013")

            for idx, line in enumerate(cfg_lines):
                match = date_re.match(line)
                if not match:
                    continue
                first = int(match.group("first"))
                second = int(match.group("second"))
                month_as_read, other = (second, first) if modern else (first, second)
                if month_as_read > 12 and other <= 12:
                    cfg_lines[idx] = (
                        f"{second:02d}/{first:02d}/{match.group('year')}{match.group('rest')}"
                    )

        cfg_lines = _repair_cfg_layout(cfg_lines)
        tmp_cfg.write_text("\n".join(cfg_lines), encoding="utf-8")

        if dat_path and _path_exists(dat_path):
            tmp_dat = tmp_dir_path / Path(dat_path).name
            shutil.copy2(dat_path, tmp_dat)

        com.load(str(tmp_cfg), str(tmp_dat) if tmp_dat else None)



def _read_cfg_lines(cfg_path: Path) -> list[str]:
    """CFG lines as text: UTF-8 when it is, else Windows-1252 / Latin-1 (some
    recorders write "Ø" or "°" in channel names in a legacy code page)."""
    try:
        raw = cfg_path.read_bytes()
    except Exception:
        return []
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore").splitlines()


_NEGATIVE_FRACTION_RE = re.compile(r"^(?P<head>.*\d{1,2}:\d{1,2}:)(?P<sec>\d{1,2})\.-(?P<frac>\d{1,9})(?P<tail>\s*)$")


def _fix_negative_fraction(line: str) -> str:
    """"22:14:11.-267000" (seen from some line differential relays) is
    11 s minus 0.267 s: write it as "22:14:10.733000"."""
    match = _NEGATIVE_FRACTION_RE.match(line)
    if not match:
        return line
    sec = int(match.group("sec"))
    frac = match.group("frac")
    if sec == 0:
        return line  # borrowing across a minute is not attempted
    borrowed = 10 ** len(frac) - int(frac)
    if borrowed == 10 ** len(frac):
        return f"{match.group('head')}{sec:02d}.{0:0{len(frac)}d}{match.group('tail')}"
    return f"{match.group('head')}{sec - 1:02d}.{borrowed:0{len(frac)}d}{match.group('tail')}"


def _repair_cfg_layout(lines: list[str]) -> list[str]:
    """Repair layout quirks the bundled parser cannot read.

    - Analog lines whose optional ``primary,secondary,PS`` fields are empty
      ("...,-16384,16384,,,") get ``1,1,P``.
    - A missing line-frequency line (the sample-rate count directly after
      the last status channel) gets 50 Hz inserted.
    - Negative fractional seconds in the start/trigger times are rewritten.
    """
    if len(lines) < 2:
        return lines
    counts = [part.strip() for part in lines[1].split(",")]
    try:
        n_analog = int(re.sub(r"\D", "", counts[1]))
        n_status = int(re.sub(r"\D", "", counts[2]))
    except (IndexError, ValueError):
        return lines
    out = list(lines)
    for idx in range(2, min(len(out), 2 + n_analog)):
        parts = out[idx].split(",")
        if len(parts) >= 10:
            while len(parts) < 13:
                parts.append("")
            defaults = {10: "1", 11: "1", 12: "P"}
            for pos, value in defaults.items():
                if not parts[pos].strip():
                    parts[pos] = value
            out[idx] = ",".join(parts[:13])
    freq_idx = 2 + n_analog + n_status
    if freq_idx + 1 < len(out):
        current, following = out[freq_idx].strip(), out[freq_idx + 1].strip()
        if current.isdigit() and "," in following and "/" not in following:
            out.insert(freq_idx, "50")
    return [_fix_negative_fraction(line) for line in out]

def _find_dat_file(cfg_path: Path) -> Optional[str]:
    """Auto-find .dat file corresponding to .cfg file."""
    # Try same stem with .dat extension
    for ext in ['.dat', '.DAT']:
        dat_candidate = cfg_path.with_suffix(ext)
        if _path_exists(dat_candidate):
            return _windows_long_path(dat_candidate)

    logger.warning(f"No .dat file found for {cfg_path.name}")
    return None


def _parse_analog_channels(com: Comtrade, manufacturer: str, warnings: List[str]) -> List[AnalogChannel]:
    """Parse and normalize analog channels.

    Note: The comtrade library already converts samples to primary values using the
    multiplier 'a' from the .cfg file. We do NOT need to apply the primary/secondary
    ratio again - doing so would cause values to be 100x-1000x too large.
    """
    analog_channels = []

    # Decide already-primary per CT GROUP, not per channel. The old per-channel
    # test (max_abs > ct_primary*0.5) mis-fired on a healthy phase: in an NR/NARI
    # record where `a` already encodes primary (pors='S'), the faulted phase
    # (e.g. ib peak ~20kA) exceeds the threshold and is left alone, but a healthy
    # phase (e.g. ic peak ~2kA) falls below it and gets multiplied by ct_primary
    # again → 2kA × 4000 = 8MA. Grouping by (ct_primary, ct_secondary, unit) and
    # treating the whole group as already-primary if ANY member looks primary
    # keeps the phases consistent.
    group_already_primary: dict = {}
    for gi in range(len(com.analog_channel_ids)):
        try:
            g_pors = (getattr(com.cfg.analog_channels[gi], 'pors', 'P') or 'P').upper().strip()
            if g_pors != 'S':
                continue
            g_pri = float(getattr(com.cfg.analog_channels[gi], 'primary', 1.0) or 1.0)
            g_sec = float(getattr(com.cfg.analog_channels[gi], 'secondary', 1.0) or 1.0)
            if g_pri <= 0 or g_sec <= 0 or g_pri == g_sec:
                continue
            g_unit = (getattr(com.cfg.analog_channels[gi], 'uu', '') or '').strip().lower()
            if gi < len(com.analog):
                g_max = float(np.max(np.abs(np.asarray(com.analog[gi], dtype=float)))) if len(com.analog[gi]) else 0.0
            else:
                g_max = 0.0
            key = (g_pri, g_sec, g_unit)
            if g_max > g_pri * 0.5:
                group_already_primary[key] = True
            elif key not in group_already_primary:
                group_already_primary[key] = False
        except Exception:
            continue

    for i, ch_id in enumerate(com.analog_channel_ids):
        try:
            # Get channel info
            ch_name = com.cfg.analog_channels[i].name if hasattr(com.cfg, 'analog_channels') else ch_id
            ch_unit = com.cfg.analog_channels[i].uu if hasattr(com.cfg, 'analog_channels') else ""

            # COMTRADE 1997 / non-standard files sometimes store a generic type
            # ("Voltage", "Current", or numbered variants like "Current1"/"Current2"
            # used to distinguish CT sides on a line-diff record) as the channel
            # name, while the actual phase identifier (Va, Vb, Vc, Ia, Ib, Ic, 3I0,
            # Ia1, 3I01) lives in the ph field. Use ph as the effective name so
            # normalization can extract phase info.
            if hasattr(com.cfg.analog_channels[i], 'ph'):
                ph_hint = (com.cfg.analog_channels[i].ph or "").strip()
                # Strip trailing digits ("Current1" -> "CURRENT") before matching,
                # so vendor-numbered generic names also fall through to ph.
                name_stem = re.sub(r'\d+$', '', ch_name.strip()).upper()
                if ph_hint and name_stem in ('VOLTAGE', 'CURRENT', 'V', 'I', 'A', 'U', ''):
                    ch_name = ph_hint

            # Get CT/VT ratios (for validation/metadata only)
            ct_primary = 1.0
            ct_secondary = 1.0

            if hasattr(com.cfg.analog_channels[i], 'primary'):
                ct_primary = float(com.cfg.analog_channels[i].primary)
            if hasattr(com.cfg.analog_channels[i], 'secondary'):
                ct_secondary = float(com.cfg.analog_channels[i].secondary)
            scale_a = 1.0
            scale_b = 0.0
            if hasattr(com.cfg.analog_channels[i], 'a'):
                try:
                    scale_a = float(com.cfg.analog_channels[i].a)
                except Exception:
                    scale_a = 1.0
            if hasattr(com.cfg.analog_channels[i], 'b'):
                try:
                    scale_b = float(com.cfg.analog_channels[i].b)
                except Exception:
                    scale_b = 0.0

            # Handle case where ct_secondary is 0
            if ct_secondary == 0:
                ct_secondary = 1.0
                warnings.append(f"Channel {ch_name}: secondary = 0, treating as 1:1 ratio")

            # Get PS flag: 'P' = values already in primary units, 'S' = secondary units
            pors = getattr(com.cfg.analog_channels[i], 'pors', 'P')
            pors = (pors or 'P').upper().strip()

            # Get samples from comtrade library (applies a*raw + b, may be primary or secondary)
            if i < len(com.analog):
                samples_primary = np.array(com.analog[i], dtype=float)
            else:
                samples_primary = np.array([], dtype=float)
                warnings.append(f"Channel {ch_name}: no sample data")

            # If recorded in secondary units, convert to primary now.
            # Guard: some relays (e.g. NARI/NR PCS-9xx) embed the full CT/VT
            # ratio inside the `a` multiplier but still write PS='S' in the CFG.
            # If the samples already exceed 10× the rated secondary value they
            # are clearly in primary units — applying the ratio again would
            # inflate them by another 1000–4000×.
            #
            # Additional guard for Siemens 7UT612-style per-unit recordings:
            # when the unit explicitly says I/In, I/InS, pu, or p.u., samples are
            # already dimensionless per-unit-of-rated-current. Multiplying by
            # ct_primary/ct_secondary would inflate a 1.0 pu sample to 300 A,
            # which is meaningless without knowing the winding's nominal current.
            unit_norm = ch_unit.strip().lower().replace(" ", "")
            is_per_unit_unit = unit_norm in {"pu", "p.u.", "in", "i/in", "i/ins", "u/un", "u/uns"}
            if pors == 'S' and ct_primary > 0 and ct_secondary > 0 and ct_primary != ct_secondary and not is_per_unit_unit:
                max_abs = float(np.max(np.abs(samples_primary))) if len(samples_primary) > 0 else 0.0
                # Guard: some relays (e.g. NARI/NR PCS-9xx) embed the full CT/VT
                # ratio inside `a` but still write PS='S'. Their samples will already
                # be in primary-magnitude territory (>> ct_primary/2).
                # Decide per CT GROUP (precomputed above) so a healthy low-current
                # phase shares the same verdict as its faulted sibling — otherwise
                # the healthy phase alone gets the ratio re-applied (×ct_primary).
                group_key = (ct_primary, ct_secondary, ch_unit.strip().lower())
                already_primary = group_already_primary.get(group_key, max_abs > ct_primary * 0.5)
                if already_primary:
                    warnings.append(
                        f"Channel {ch_name}: pors=S but max value ({max_abs:.1f}) >> "
                        f"primary/2 ({ct_primary * 0.5:.1f}) — skipping ratio "
                        f"conversion (a-factor already encodes primary units)"
                    )
                else:
                    samples_primary = samples_primary * (ct_primary / ct_secondary)
                    warnings.append(f"Channel {ch_name}: pors=S, applied ratio {ct_primary}/{ct_secondary} to convert to primary")

            # Normalize channel name
            norm = normalize_channel_name(ch_name, ch_unit, manufacturer)

            # Normalize units: convert V to kV for voltage, keep A for current
            # IMPORTANT: Check case-sensitive first to distinguish mV/mA from MV/MA!
            normalized_unit = ch_unit
            unit_stripped = ch_unit.strip()
            unit_upper = unit_stripped.upper()

            # Skip control signals (mV, mA) - don't normalize these
            if unit_stripped in ['mV', 'mA']:
                # Leave as-is
                pass
            elif norm['measurement'] == 'voltage':
                if unit_upper == 'V':
                    # Convert volts to kilovolts (for power system voltages)
                    samples_primary = samples_primary / 1000.0
                    normalized_unit = 'kV'
                elif unit_upper == 'KV':
                    normalized_unit = 'kV'
                elif unit_upper == 'MV' and unit_stripped != 'mV':
                    # Megavolts to kilovolts (rare, but possible)
                    # But make sure it's not millivolts (mV)!
                    samples_primary = samples_primary * 1000.0
                    normalized_unit = 'kV'
            elif norm['measurement'] == 'current':
                # Current normalization to A (amps)
                if unit_upper == 'KA':
                    # Kiloamps to amps
                    samples_primary = samples_primary * 1000.0
                    normalized_unit = 'A'
                elif unit_upper == 'A':
                    normalized_unit = 'A'
                elif is_per_unit_unit:
                    # Keep per-unit-of-rated-current samples as-is and label them "pu".
                    # Used by Siemens 7UT-family recordings (I/InS, I/In).
                    normalized_unit = 'pu'
                # mA already handled above

            # Validate CT/VT ratios (warn if unusual)
            ratio = ct_primary / ct_secondary
            if norm['measurement'] == 'voltage' and ratio != 1.0:
                # Common VT secondaries: 100V, 110V, 125V
                # So primary/secondary should be like 1500, 1364, 1200 for 150kV system
                # Or 700, 636, 560 for 70kV system
                if ct_secondary not in [1, 100, 110, 125, 120]:
                    warnings.append(f"Channel {ch_name}: unusual VT secondary ({ct_secondary}V) - expected 100, 110, or 125V")
            elif norm['measurement'] == 'current' and ratio != 1.0:
                # Common CT secondaries: 1A or 5A
                if ct_secondary not in [1, 5]:
                    warnings.append(f"Channel {ch_name}: unusual CT secondary ({ct_secondary}A) - expected 1A or 5A")
                # Primary should be in hundreds or thousands
                if ct_primary < 100 and ct_primary != 1:
                    warnings.append(f"Channel {ch_name}: unusual CT primary ({ct_primary}A) - typically 100A or higher")

            # Validate value ranges (only for power system measurements, not control signals)
            if len(samples_primary) > 0:
                max_val = np.max(np.abs(samples_primary))
                if norm['measurement'] == 'voltage' and normalized_unit == 'kV':
                    # Reasonable range: 1 kV to 500 kV for transmission systems
                    # Skip validation for mV/mA channels (control signals)
                    if max_val < 1.0:
                        warnings.append(f"Channel {ch_name}: voltage too low ({max_val:.1f} kV) - check scaling")
                    elif max_val > 500:
                        warnings.append(f"Channel {ch_name}: voltage too high ({max_val:.1f} kV) - check scaling")
                elif norm['measurement'] == 'current' and normalized_unit == 'A':
                    # Reasonable range: 0.1 A to 50 kA
                    if max_val > 50000:
                        warnings.append(f"Channel {ch_name}: current too high ({max_val:.1f} A) - check scaling")

            # Create channel object
            channel = AnalogChannel(
                id=ch_id,
                name=ch_name,
                canonical_name=norm['canonical_name'],
                unit=normalized_unit,
                phase=norm['phase'],
                measurement=norm['measurement'],
                ct_primary=ct_primary,
                ct_secondary=ct_secondary,
                scale_a=scale_a,
                scale_b=scale_b,
                samples=samples_primary,
                pors=pors,
            )

            analog_channels.append(channel)

        except Exception as e:
            logger.warning(f"Failed to parse analog channel {i} ({ch_id}): {e}")
            warnings.append(f"Skipped analog channel {ch_id}: {str(e)}")

    return analog_channels


def _parse_status_channels(com: Comtrade) -> List[StatusChannel]:
    """Parse digital/status channels."""
    status_channels = []

    for i, ch_id in enumerate(com.status_channel_ids):
        try:
            ch_name = com.cfg.status_channels[i].name if hasattr(com.cfg, 'status_channels') else ch_id

            # Get samples
            if i < len(com.status):
                samples = np.array(com.status[i], dtype=int)
            else:
                samples = np.array([], dtype=int)

            channel = StatusChannel(
                id=ch_id,
                name=ch_name,
                samples=samples
            )

            status_channels.append(channel)

        except Exception as e:
            logger.warning(f"Failed to parse status channel {i} ({ch_id}): {e}")

    return status_channels
