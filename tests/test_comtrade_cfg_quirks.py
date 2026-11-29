"""CFG quirks seen in UIT JBT field recordings that the bundled parser cannot read."""

from pathlib import Path

import numpy as np

from core.comtrade_parser import (
    _fix_negative_fraction,
    _read_cfg_lines,
    _repair_cfg_layout,
    parse_comtrade,
)


def test_negative_fractional_seconds_borrow_from_the_second():
    assert _fix_negative_fraction("04/23/23,22:14:11.-267000") == "04/23/23,22:14:10.733000"
    assert _fix_negative_fraction("12/24/24,10:35:03.-93000") == "12/24/24,10:35:02.07000"
    assert _fix_negative_fraction("24/12/2024,10:35:03.093000") == "24/12/2024,10:35:03.093000"


def test_empty_primary_secondary_fields_and_missing_frequency_are_filled():
    lines = [
        "X,REL,1999", "1,1A,1D",
        "1,Ia,a,0,A,0.005,0.0,0.0,-16384,16384,,,",
        "1,TRIP,,,0",
        "1", "1200,2760",
        "23/04/2023,22:14:11.-267000", "23/04/2023,22:14:12.033000", "ASCII",
    ]
    out = _repair_cfg_layout(lines)
    assert out[2].endswith("-16384,16384,1,1,P")
    assert out[4:6] == ["50", "1"]
    assert out[7] == "23/04/2023,22:14:10.733000"


def test_a_cfg_in_a_legacy_code_page_keeps_its_characters(tmp_path):
    cfg = tmp_path / "sigra.cfg"
    cfg.write_bytes("Fault record exported by Sigra4,,1997\n0,0A,1D\n1,21 Pickup ØA,,0\n".encode("cp1252"))
    assert _read_cfg_lines(cfg)[2] == "1,21 Pickup ØA,,0"


def _write_pair(folder: Path, header: str, start: str, encoding: str = "utf-8") -> Path:
    n = 40
    cfg = folder / "rec.cfg"
    cfg.write_bytes("\n".join([
        header, "2,1A,1D",
        "1,IA,,,A,1.0,0.0,0.0,-99999,99999,1,1,P",
        "1,21 Pickup ØA,,,0",
        "50", "1", f"1000,{n}",
        start, start, "ASCII", "1",
    ]).encode(encoding))
    (folder / "rec.dat").write_text("\n".join(
        f"{i + 1},{i * 1000},{int(100 * np.sin(2 * np.pi * 50 * i / 1000))},0" for i in range(n)))
    return cfg


def test_a_sigra_style_file_with_revision_1997_and_a_day_first_date_parses(tmp_path):
    cfg = _write_pair(tmp_path, "Fault record exported by Sigra4,,1997", "22/03/2023,01:38:02.903000", "cp1252")
    record = parse_comtrade(str(cfg))
    assert record is not None and len(record.time) == 40
    assert record.start_time_iso.startswith("2023-03-22")


def test_a_comma_inside_the_device_name_keeps_the_revision(tmp_path):
    cfg = _write_pair(tmp_path, "GI WONOSOBO_2,WADASLINTANG 1,2,1999", "28/04/2023,11:25:07.680256")
    record = parse_comtrade(str(cfg))
    assert record is not None and record.start_time_iso.startswith("2023-04-28")
