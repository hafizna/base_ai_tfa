"""Reading order, protection findings and figure layout in the distance report."""

import base64
import io

from PIL import Image as PILImage
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import KeepTogether, Paragraph, Table

from tests.test_single_record_context import full_reclose_refault_payload
from webapp.api.record_analysis import build_record_analysis
from webapp.api.routers import report
from webapp.api.routers.report import (
    ChartImage,
    ReportRequest,
    SoeEvent,
    _build_context_section,
    _build_locus_section,
    _build_styles,
    _fit_text,
)


def _texts(flowables):
    """(style name, plain text) of every paragraph, in print order."""
    for flowable in flowables:
        if isinstance(flowable, KeepTogether):
            yield from _texts(flowable._content)
        elif isinstance(flowable, Paragraph):
            yield flowable.style.name, flowable.getPlainText()
        elif isinstance(flowable, Table):
            for row in flowable._cellvalues:
                for cell in row:
                    yield from _texts(cell if isinstance(cell, list) else [cell])


def _png_b64() -> str:
    buf = io.BytesIO()
    PILImage.new("RGB", (140, 90), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _locus_charts() -> list[ChartImage]:
    return [
        ChartImage(id="impedance_locus_ground", title="Impedance Locus — Phase-to-Ground (ZA, ZB, ZC)", image_b64=_png_b64()),
        ChartImage(id="impedance_locus_phase", title="Impedance Locus — Phase-to-Phase (ZAB, ZBC, ZCA)", image_b64=_png_b64()),
    ]


def test_context_block_is_one_table_of_labelled_rows():
    analysis = build_record_analysis("layout", full_reclose_refault_payload())
    (block,) = _build_context_section(_build_styles(), analysis, "SECTION 2")
    kicker, title, table = block._content
    assert (kicker.getPlainText(), title.getPlainText()) == ("SECTION 2", "Urutan Proteksi")
    rows = [(label.getPlainText(), [p.getPlainText() for p in cell]) for label, cell in table._cellvalues]
    assert [label for label, _ in rows] == ["EPISODE GANGGUAN", "EPISODE GANGGUAN", "ARUS GANGGUAN", "ARUS GANGGUAN", "AUTO-RECLOSE"]
    assert rows[1][1][0].startswith("Episode 2")
    assert "setelah reclose" in rows[1][1][0]
    assert rows[2][1][1].startswith("Fasa S")
    assert rows[-1][1][0] == "Gagal reclose"
    assert any(line.startswith("CB menutup pada") for line in rows[-1][1])
    assert "Dead time hingga A/R Close 947.50 ms." in rows[-1][1]


def test_locus_figures_share_one_header_and_stay_with_their_images():
    blocks = _build_locus_section(_build_styles(), "SECTION 5", _locus_charts())

    first, gap, second = blocks
    assert isinstance(first, KeepTogether) and isinstance(second, KeepTogether)
    assert [text for _style, text in _texts([first])] == [
        "SECTION 5",
        "Impedance Locus",
        "Lintasan apparent impedance pada bidang R-X (ohm sekunder), dikelompokkan menurut fault loop.",
        "Phase-to-Ground · ZA, ZB, ZC",
    ]
    assert [text for _style, text in _texts([second])] == ["Phase-to-Phase · ZAB, ZBC, ZCA"]
    # Each figure line is followed by its image in the same block.
    assert type(first._content[-1]).__name__ == "Image"
    assert type(second._content[-1]).__name__ == "Image"


def test_sections_are_numbered_in_print_order_and_an_empty_one_takes_no_number(monkeypatch):
    stories = []
    monkeypatch.setattr(report.BaseDocTemplate, "build", lambda self, story: stories.append(story))
    payload = full_reclose_refault_payload()
    soe = [SoeEvent(time_ms=510.0, rel_ms=10.0, channel="DIST Trip B", state=1, category="trip")]
    ai = {"cause_ranking": [{"cause": "PETIR", "label": "Petir / Lightning", "confidence": 0.9}], "evidence": [], "fault_type": "transient"}

    report._build_pdf(payload, ReportRequest(relay_type="21", ai_analysis=ai, soe_events=soe, charts=_locus_charts()), "layout")
    report._build_pdf(payload, ReportRequest(relay_type="21", soe_events=soe), "layout")

    def headers(story):
        texts = list(_texts(story))
        return [(text, texts[i + 1][1]) for i, (style, text) in enumerate(texts) if style == "section_kicker"]

    first = [text for _, text in _texts(stories[0])]
    assert first[:3] == ["KESIMPULAN PROTEKSI", "Gagal reclose", "Gangguan satu fasa ke tanah pada fasa S. Single-pole trip."]
    assert any("SOTF/TOR trip" in text and "setelah CB menutup" in text for text in first[:5])
    assert {"SLG | Fasa S", "Jenis trip", "Durasi gangguan", "Dead time", "947.50 ms"} <= set(first)
    assert headers(stories[0]) == [
        ("SECTION 1", "Diagram Waveform"),
        ("SECTION 2", "Urutan Proteksi"),
        ("SECTION 3", "Fault Electrical Characteristics"),
        ("SECTION 4", "Sequence of Events (SOE)"),
        ("SECTION 5", "Analisis Penyebab"),
        ("SECTION 6", "Impedance Locus"),
    ]
    assert headers(stories[1]) == [
        ("SECTION 1", "Diagram Waveform"),
        ("SECTION 2", "Urutan Proteksi"),
        ("SECTION 3", "Fault Electrical Characteristics"),
        ("SECTION 4", "Sequence of Events (SOE)"),
    ]


def test_a_long_station_name_is_set_smaller_then_cut_to_fit():
    canvas = Canvas(io.BytesIO())
    assert _fit_text(canvas, "NEW CILEUNGSI", "Helvetica-Bold", 12, 9, 240) == ("NEW CILEUNGSI", 12)

    name = "Reclose_Bay_Juishin02   Folder   7SA522 V4.7 Var"
    text, size = _fit_text(canvas, name, "Helvetica-Bold", 12, 9, 240)
    assert text == name and 9 <= size < 12
    assert canvas.stringWidth(text, "Helvetica-Bold", size) <= 240

    text, size = _fit_text(canvas, name * 3, "Helvetica-Bold", 12, 9, 240)
    assert size == 9 and text.endswith("…")
    assert canvas.stringWidth(text, "Helvetica-Bold", size) <= 240
