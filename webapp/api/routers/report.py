"""PDF report generator — structured A4 PDF for fault analysis (Opsi A2).

Backend assembles fault classification, electrical params, SOE, and AI
fault analysis into a ReportLab PDF. Charts are sent by the frontend as base64
PNGs (already-rendered Plotly figures) and embedded directly — avoids
duplicating chart logic in matplotlib.

Layout (relay 21 — Distance):
    Header bar (PLN logo + title + metadata)
    KONKLUSI callout (fault summary)
    Analisis AI (cause ranking + evidence)
    Parameter Elektrikal (table)
    Sequence of Events (table)
    Diagram Waveform (report-native composite, ABB-style stacked strips)
    Optional Binary Time Diagram (ABB-style compact timing)
    Visualisasi locus last (charts from frontend)
    Footer (analysis ID + page N of M)

Digital channels are summarized in the SOE table; the binary timing diagram
is opt-in (ReportRequest.include_binary_diagram).
"""

from __future__ import annotations

import asyncio
import base64
import io
from datetime import datetime
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    Image,
    KeepTogether,
    PageTemplate,
    PageBreak,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from ..storage import load_analysis
from ..fault_detection import detect_fault_presence
from ..record_analysis import build_record_analysis
from core.line_selection import scope_payload
from .relay_21 import _compute_electrical_params, _compute_fault_classification
from .relay_87l import _compute_diff_restraint, _line_diff_evidence
from .relay_87t import _compute_87t
from .relay_ocr import _find_max_current, _trip_time

router = APIRouter(prefix="/api/report", tags=["report"])

ASSETS_DIR = Path(__file__).parent.parent / "assets"
LOGO_PATH = ASSETS_DIR / "pln-1429x512.png"

BRAND_NAVY = colors.HexColor("#0f172a")
BRAND_BLUE = colors.HexColor("#2563eb")
BRAND_SLATE = colors.HexColor("#475569")
BRAND_MUTED = colors.HexColor("#64748b")
BRAND_BORDER = colors.HexColor("#cbd5e1")
BRAND_BG_SOFT = colors.HexColor("#f1f5f9")
BRAND_BG_HIGHLIGHT = colors.HexColor("#eff6ff")

SEVERITY_HEX = {
    "verdict":  "#1d4ed8",
    "critical": "#b91c1c",
    "warning":  "#b45309",
    "notable":  "#0f766e",
    "info":     "#475569",
}
SEVERITY_BG = {
    "verdict":  colors.HexColor("#eff6ff"),
    "critical": colors.HexColor("#fef2f2"),
    "warning":  colors.HexColor("#fffbeb"),
    "notable":  colors.HexColor("#f0fdfa"),
    "info":     colors.HexColor("#f8fafc"),
}

PAGE_W, PAGE_H = A4
MARGIN = 15 * mm


class ChartImage(BaseModel):
    id: str
    title: str
    image_b64: str  # base64 PNG (no data: prefix)


class SoeEvent(BaseModel):
    time_ms: float
    rel_ms: Optional[float] = None
    channel: str
    state: int
    category: Optional[str] = None
    label: Optional[str] = None


class ReportRequest(BaseModel):
    relay_type: str
    ai_analysis: Optional[dict] = None
    charts: list[ChartImage] = []
    soe_events: list[SoeEvent] = []
    relay_settings: Optional[dict] = None
    # Digital channels are summarized in the SOE table; the binary timing
    # diagram is opt-in and hidden by default.
    include_binary_diagram: bool = False


# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------

def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    styles: dict[str, ParagraphStyle] = {}

    styles["kicker"] = ParagraphStyle(
        "kicker",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        textColor=BRAND_BLUE,
        leading=10,
        spaceAfter=2,
    )
    styles["title"] = ParagraphStyle(
        "title",
        parent=base["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        textColor=BRAND_NAVY,
        leading=18,
        spaceAfter=2,
    )
    styles["subtitle"] = ParagraphStyle(
        "subtitle",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=BRAND_SLATE,
        leading=12,
    )
    styles["section"] = ParagraphStyle(
        "section",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10,
        textColor=BRAND_NAVY,
        leading=12,
        spaceBefore=4,
        spaceAfter=4,
    )
    styles["section_kicker"] = ParagraphStyle(
        "section_kicker",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7,
        textColor=BRAND_BLUE,
        leading=9,
        spaceAfter=1,
    )
    styles["body"] = ParagraphStyle(
        "body",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=BRAND_NAVY,
        leading=12,
        alignment=TA_LEFT,
    )
    styles["body_muted"] = ParagraphStyle(
        "body_muted",
        parent=styles["body"],
        textColor=BRAND_MUTED,
        fontSize=8.5,
    )
    styles["conclusion_kicker"] = ParagraphStyle(
        "conclusion_kicker",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        textColor=BRAND_BLUE,
        leading=10,
        spaceAfter=2,
    )
    styles["conclusion_head"] = ParagraphStyle(
        "conclusion_head",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=19,
        textColor=BRAND_NAVY,
        leading=23,
        spaceAfter=4,
    )
    styles["conclusion_body"] = ParagraphStyle(
        "conclusion_body",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=BRAND_NAVY,
        leading=13,
    )
    styles["row_label"] = ParagraphStyle(
        "row_label",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=6.5,
        textColor=BRAND_MUTED,
        leading=12,
    )
    styles["row_head"] = ParagraphStyle(
        "row_head",
        parent=styles["body"],
        fontName="Helvetica-Bold",
    )
    styles["row_detail"] = ParagraphStyle(
        "row_detail",
        parent=styles["body_muted"],
        leading=11,
    )
    styles["figure_head"] = ParagraphStyle(
        "figure_head",
        parent=styles["body"],
        fontName="Helvetica-Bold",
    )
    return styles


# ---------------------------------------------------------------------------
# Formatters
# ---------------------------------------------------------------------------

def _format_datetime() -> str:
    months_id = [
        "Januari", "Februari", "Maret", "April", "Mei", "Juni",
        "Juli", "Agustus", "September", "Oktober", "November", "Desember",
    ]
    now = datetime.now()
    return f"{now.day} {months_id[now.month - 1]} {now.year}, {now.strftime('%H:%M')} WIB"


def _format_number(value, suffix: str = "", digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _safe_text(value) -> str:
    return xml_escape(str(value if value is not None else ""))


def _format_duration_ms(time_arr: list) -> str:
    if not time_arr or len(time_arr) < 2:
        return "—"
    return f"{(time_arr[-1] - time_arr[0]) * 1000:.1f} ms"


RELAY_LABELS = {
    "LINE": "21 / 87L - Line Protection",
    "21": "21 — Distance Protection",
    "87L": "87L — Line Differential",
    "CCP": "CCP / Stub Differential",
    "87T": "87T — Transformer Differential",
    "OCR": "50/51 — Overcurrent",
    "REF": "REF / GFR / SBEF",
    "SBEF": "SBEF / Ground Fault",
    "TWS_FL": "TWS FL — Traveling Wave Fault Locator",
}


# ---------------------------------------------------------------------------
# Header / footer painter (drawn on every page via PageTemplate)
# ---------------------------------------------------------------------------

def _fit_text(canvas: Canvas, text: str, font: str, size: float, min_size: float, width: float) -> tuple[str, float]:
    """``text`` at the largest size down to ``min_size`` that fits ``width``,
    cut with an ellipsis when even ``min_size`` is too wide."""
    while size > min_size and canvas.stringWidth(text, font, size) > width:
        size -= 0.5
    if canvas.stringWidth(text, font, size) > width:
        while text and canvas.stringWidth(text + "…", font, size) > width:
            text = text[:-1]
        text = text.rstrip() + "…"
    return text, size


class _HeaderFooter:
    """The header and footer every report shares. A report from another
    process than the distance engine (fault-location reports) passes its own
    kicker, an accent colour drawn as a bar above the header on every page,
    and its own footer text; a report about something other than one analysis
    (an incident) names its own identifier."""

    def __init__(
        self,
        station: str,
        device: str,
        analysis_id: str,
        relay_label: str,
        timestamp: str,
        *,
        kicker: str = "LAPORAN ANALISIS GANGGUAN COMTRADE",
        accent: Optional[colors.Color] = None,
        footer_left: Optional[str] = None,
        id_label: str = "ANALYSIS ID",
    ):
        self.station = station or "—"
        self.device = device or "—"
        self.analysis_id = analysis_id
        self.relay_label = relay_label
        self.timestamp = timestamp
        self.kicker = kicker
        self.accent = accent
        self.footer_left = footer_left
        self.id_label = id_label

    def on_page(self, canvas: Canvas, _doc):
        canvas.saveState()

        # Header band: logo (left) + title block (right)
        header_top = PAGE_H - MARGIN
        header_height = 22 * mm

        if self.accent is not None:
            canvas.setFillColor(self.accent)
            canvas.rect(MARGIN, header_top + 3 * mm, PAGE_W - 2 * MARGIN, 1.6 * mm, stroke=0, fill=1)

        if LOGO_PATH.exists():
            logo_h = 12 * mm
            logo_w = logo_h * (1429 / 512)  # preserve aspect ratio
            canvas.drawImage(
                str(LOGO_PATH),
                MARGIN,
                header_top - logo_h - 1 * mm,
                width=logo_w,
                height=logo_h,
                preserveAspectRatio=True,
                mask="auto",
            )
            text_left = MARGIN + logo_w + 5 * mm
        else:
            text_left = MARGIN

        canvas.setFillColor(self.accent if self.accent is not None else BRAND_BLUE)
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.drawString(text_left, header_top - 3.5 * mm, self.kicker)

        # The title lines end before the right meta block: a long COMTRADE
        # station name is set smaller, then cut, rather than run under the ID.
        meta_w = max(
            canvas.stringWidth(self.analysis_id, "Helvetica", 8),
            canvas.stringWidth(self.timestamp, "Helvetica", 8),
        )
        text_w = PAGE_W - MARGIN - meta_w - 6 * mm - text_left

        canvas.setFillColor(BRAND_NAVY)
        station, size = _fit_text(canvas, self.station, "Helvetica-Bold", 12, 9, text_w)
        canvas.setFont("Helvetica-Bold", size)
        canvas.drawString(text_left, header_top - 8 * mm, station)

        canvas.setFillColor(BRAND_SLATE)
        line, size = _fit_text(canvas, f"{self.relay_label}  |  {self.device}", "Helvetica", 8.5, 7, text_w)
        canvas.setFont("Helvetica", size)
        canvas.drawString(text_left, header_top - 12 * mm, line)

        # Right meta block (analysis ID + timestamp)
        canvas.setFillColor(BRAND_MUTED)
        canvas.setFont("Helvetica-Bold", 6.5)
        canvas.drawRightString(PAGE_W - MARGIN, header_top - 3.5 * mm, self.id_label)
        canvas.setFillColor(BRAND_NAVY)
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(PAGE_W - MARGIN, header_top - 6 * mm, self.analysis_id)

        canvas.setFillColor(BRAND_MUTED)
        canvas.setFont("Helvetica-Bold", 6.5)
        canvas.drawRightString(PAGE_W - MARGIN, header_top - 10 * mm, "DICETAK")
        canvas.setFillColor(BRAND_NAVY)
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(PAGE_W - MARGIN, header_top - 12.5 * mm, self.timestamp)

        # Divider under header
        canvas.setStrokeColor(BRAND_BORDER)
        canvas.setLineWidth(0.6)
        divider_y = header_top - header_height
        canvas.line(MARGIN, divider_y, PAGE_W - MARGIN, divider_y)

        # Footer
        footer_y = MARGIN - 5 * mm
        canvas.setStrokeColor(BRAND_BORDER)
        canvas.setLineWidth(0.4)
        canvas.line(MARGIN, footer_y + 4 * mm, PAGE_W - MARGIN, footer_y + 4 * mm)

        canvas.setFillColor(BRAND_MUTED)
        canvas.setFont("Helvetica", 7.5)
        canvas.drawString(MARGIN, footer_y, self.footer_left or f"Analysis ID: {self.analysis_id}")
        canvas.drawRightString(
            PAGE_W - MARGIN,
            footer_y,
            f"Halaman {canvas.getPageNumber()}",
        )
        if self.footer_left is None:
            canvas.drawCentredString(PAGE_W / 2, footer_y, "TFA Analisis")

        canvas.restoreState()


# ---------------------------------------------------------------------------
# Protection sequence and waveform measurements.
# ---------------------------------------------------------------------------

_PLN_PHASE = {"A": "R", "B": "S", "C": "T"}
_CAUSE_LABELS = {
    "PETIR": "Petir", "BENDA_ASING": "Benda asing", "LAYANG": "Layang-layang",
    "POHON": "Vegetasi", "HEWAN": "Kontak hewan", "PERALATAN": "Peralatan",
    "KONDUKTOR": "Konduktor",
}


def _current_text(value: float, unit: str) -> str:
    if unit.strip().upper() == "A" and abs(value) >= 1000:
        return f"{value / 1000:.1f} kA"
    return f"{value:.1f} {unit}".strip()


def _build_context_section(styles: dict, context, kicker: str) -> list:
    window = context.event_window
    sequence = window.sequence if window else {}
    inception = window.inception_time_ms if window else None
    episodes = context.fault_episodes
    attempts = sequence.get("reclose_attempts") or []
    if not episodes and not attempts:
        return []
    rows = []
    for episode in episodes:
        details = []
        start = episode.get("inception_time_ms")
        stop = episode.get("clearing_time_ms")
        duration = episode.get("fault_duration_ms")
        if start is not None and stop is not None and inception is not None:
            details.append(f"Arus gangguan tercatat dari {start - inception:+.1f} hingga {stop - inception:+.1f} ms.")
        if duration is not None:
            details.append(f"Durasi {duration:.1f} ms.")
        heading = f"Episode {episode['episode_index'] + 1}"
        if episode.get("after_reclose"):
            heading += ", setelah reclose"
        rows.append(("Episode gangguan", [heading], details))

    for signature in context.episode_signatures.get("episodes") or []:
        measurements = []
        for channel in signature.get("channels", []):
            phase = channel.get("phase")
            if channel["measurement"] != "current" or phase not in signature.get("faulted_phases", []):
                continue
            unit = channel.get("unit") or ""
            measurements.append(
                f"Fasa {_PLN_PHASE.get(phase, phase)}, {_current_text(channel['peak_abs'], unit)} puncak"
                f", {_current_text(channel['rms'], unit)} RMS"
            )
        if measurements:
            rows.append(("Arus gangguan", [f"Episode {signature['episode_index'] + 1}"], measurements))

    for attempt in attempts:
        status = {"failed": "Gagal reclose", "successful": "Berhasil reclose"}.get(
            attempt["outcome"], "Hasil reclose belum terverifikasi")
        details = []
        if inception is not None:
            for field, label in (("pole_dead_ms", "Pole Dead ON"), ("command_ms", "Perintah A/R Close"),
                                 ("contact_close_ms", "CB menutup"), ("failure_ms", "Kegagalan reclose terdeteksi"),
                                 ("all_pole_dead_ms", "All Pole Dead ON"), ("lockout_ms", "A/R lockout")):
                at = attempt.get(field)
                if at is not None:
                    details.append(f"{label} pada {at - inception:+.1f} ms.")
        if attempt.get("dead_time_ms") is not None:
            details.append(f"Dead time hingga A/R Close {attempt['dead_time_ms']:.2f} ms.")
        rows.append(("Auto-reclose", [status], details))

    label_w = 34 * mm
    table = Table(
        [
            [
                Paragraph(xml_escape(label.upper()), styles["row_label"]),
                [Paragraph(xml_escape(text), styles["row_head"]) for text in findings]
                + [Paragraph(xml_escape(text), styles["row_detail"]) for text in evidence],
            ]
            for label, findings, evidence in rows
        ],
        colWidths=[label_w, PAGE_W - 2 * MARGIN - label_w],
        hAlign="LEFT",
    )
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        # The smaller label sits on the same baseline as the finding beside it.
        ("TOPPADDING", (0, 0), (0, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("BACKGROUND", (0, 0), (0, -1), BRAND_BG_SOFT),
        ("LINEBELOW", (0, 0), (-1, -2), 0.25, BRAND_BORDER),
        ("BOX", (0, 0), (-1, -1), 0.4, BRAND_BORDER),
    ]))
    return [KeepTogether(_section_header(styles, kicker, "Urutan Proteksi") + [table])]


# ---------------------------------------------------------------------------
# Conclusion (KONKLUSI) callout — the headline summary at the top
# ---------------------------------------------------------------------------

def _build_conclusion(styles: dict, fault_class: dict, ai_analysis: Optional[dict], elec: dict, event_window) -> Table:
    """Lead with the protection finding and the evidence that changes the conclusion."""
    ai = ai_analysis or {}
    fault_code = fault_class.get("fault_code")
    no_fault = bool(ai.get("no_fault") or fault_class.get("no_fault") or fault_code == "NONE")
    attempts = elec.get("reclose_attempts") or []
    outcome = fault_class.get("ar_status")
    zone = str(fault_class.get("zone") or "")
    zone_label = f"Zone {zone[1:]}" if zone.startswith("Z") and zone[1:].isdigit() else zone
    phases = ", ".join({"A": "R", "B": "S", "C": "T"}.get(p, p) for p in fault_class.get("phases") or [])
    fault_name = {
        "SLG": "Gangguan satu fasa ke tanah",
        "DLG": "Gangguan dua fasa ke tanah",
        "LL": "Gangguan antarfasa",
        "3Ph": "Gangguan tiga fasa",
        "SL": "Gangguan satu fasa",
    }.get(fault_code, "Gangguan terdeteksi")
    fault_label = f"{fault_name} pada fasa {phases}" if phases else fault_name
    if ai.get("record_kind") == "reclose_capture" or (event_window and event_window.method == "dead_time_recording"):
        headline = "Rekaman reclose"
        finding = "Rekaman dimulai saat CB masih dalam dead time."
    elif no_fault:
        headline = "Gangguan tidak terdeteksi"
        finding = ""
    else:
        headline = {
            "failed": "Gagal reclose",
            "successful": "Berhasil reclose",
        }.get(outcome, "Hasil reclose belum terverifikasi" if attempts else fault_label)
        trip = {"single_pole": "single-pole trip", "three_pole": "three-pole trip"}.get(fault_class.get("trip_type"))
        protection = f"{zone_label} memicu {trip}" if zone_label and trip else zone_label or (trip or "").capitalize()
        finding = f"{fault_label}. {protection}." if protection else f"{fault_label}."
        if headline == fault_label:
            finding = f"{protection}." if protection else ""
    rows = [Paragraph("KESIMPULAN PROTEKSI", styles["conclusion_kicker"]),
            Paragraph(xml_escape(headline), styles["conclusion_head"])]
    if finding:
        rows.append(Paragraph(xml_escape(finding), styles["conclusion_body"]))

    attempt = next((item for item in attempts if item.get("outcome") == "failed"), attempts[0] if attempts else {})
    closed = attempt.get("contact_close_ms")
    failed = attempt.get("failure_ms")
    sotf_trips = (event_window.sequence or {}).get("sotf_trips", []) if event_window else []
    if outcome == "failed" and closed is not None and failed is not None and failed >= closed:
        operation = "SOTF/TOR trip" if any(trip["time_ms"] == failed for trip in sotf_trips) else "Kegagalan reclose terdeteksi"
        evidence = f"{operation} {failed - closed:.1f} ms setelah CB menutup."
        if attempt.get("all_pole_dead_ms") is not None:
            evidence += " Ketiga pole CB terbuka."
        rows.append(Paragraph(xml_escape(evidence), styles["conclusion_body"]))
    elif outcome == "successful":
        rows.append(Paragraph("CB tetap tertutup selama reclaim time yang dikonfigurasi.", styles["conclusion_body"]))

    ranking = ai.get("cause_ranking") or []
    if ranking and not no_fault:
        top = ranking[0]
        label = _CAUSE_LABELS.get(top.get("cause"), top.get("label") or top.get("cause") or "")
        score = top.get("confidence")
        score_kind = "skor aturan" if (ai.get("cause_assessment") or {}).get("confidence_kind") == "rule_heuristic" else "skor model"
        cause = f"{label} ({score:.1%} {score_kind})." if isinstance(score, (int, float)) else f"{label}."
        if top.get("cause") == "PETIR":
            cause += " Perlu verifikasi dengan data LDS."
        rows += [Spacer(1, 10), Paragraph("HIPOTESIS PENYEBAB", styles["conclusion_kicker"]),
                 Paragraph(xml_escape(cause), styles["conclusion_body"])]

    width = PAGE_W - 2 * MARGIN
    cells = [rows]
    widths = [width]
    if not no_fault:
        duration = elec.get("fault_duration_ms")
        dead_time = attempt.get("dead_time_ms")
        trip = {"single_pole": "Single-pole", "three_pole": "Three-pole"}.get(fault_class.get("trip_type"))
        metrics = [
            ("Jenis gangguan", f"{fault_code} | Fasa {phases}" if phases else fault_name),
            ("Zone", zone_label),
            ("Jenis trip", trip),
            ("Durasi gangguan", f"{duration:.1f} ms" if duration is not None else None),
            ("Dead time", f"{dead_time:.2f} ms" if dead_time is not None else None),
        ]
        facts = [[Paragraph(xml_escape(label), styles["body_muted"]),
                  Paragraph(f"<b>{xml_escape(value)}</b>", styles["body"])]
                 for label, value in metrics if value]
        if facts:
            summary = Table(facts, colWidths=[36 * mm, 30 * mm], hAlign="LEFT")
            summary.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, -2), 0.35, BRAND_BORDER),
            ]))
            cells.append(summary)
            widths = [width - 77 * mm, 77 * mm]
    table = Table([cells], colWidths=widths, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 15),
        ("RIGHTPADDING", (0, 0), (-1, -1), 15),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("BACKGROUND", (0, 0), (-1, -1), BRAND_BG_SOFT),
        ("LINEBEFORE", (0, 0), (0, 0), 2.4, colors.HexColor("#B42318") if outcome == "failed" else BRAND_BLUE),
    ]))
    return table


# ---------------------------------------------------------------------------
# Section tables
# ---------------------------------------------------------------------------

def _section_header(styles: dict, kicker: str, title: str) -> list:
    return [
        Paragraph(kicker, styles["section_kicker"]),
        Paragraph(title, styles["section"]),
    ]


def _kv_table(rows: list[tuple[str, str]], col_widths: tuple[float, float] = (45 * mm, 50 * mm)) -> Table:
    data = []
    for label, value in rows:
        data.append([
            label,
            value if value not in (None, "") else "—",
        ])
    table = Table(data, colWidths=col_widths, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8.5),
        ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 8),
        ("TEXTCOLOR", (0, 0), (0, -1), BRAND_MUTED),
        ("TEXTCOLOR", (1, 0), (1, -1), BRAND_NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -2), 0.25, BRAND_BORDER),
        ("BOX", (0, 0), (-1, -1), 0.4, BRAND_BORDER),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, BRAND_BG_SOFT]),
    ]))
    return table


def _default_diff_params() -> dict:
    return {
        "device_type": "SP5",
        "idiff_pickup": 0.20,
        "slope1": 0.30,
        "intersection1": 0.30,
        "slope2": 0.70,
        "intersection2": 2.50,
        "idiff_fast": 7.50,
    }


def _build_generic_conclusion(styles: dict, payload: dict, relay_label: str, ai_analysis: Optional[dict]) -> Table:
    duration = _format_duration_ms(payload.get("time", []))
    narrative_lines = [
        f"<b>Jenis analisis:</b> {_safe_text(relay_label)}",
        f"<b>Durasi rekaman:</b> {_safe_text(duration)}",
        f"<b>Kanal:</b> {len(payload.get('analog_channels', []))} analog / {len(payload.get('status_channels', []))} digital",
    ]

    no_fault = bool(ai_analysis.get("no_fault")) if ai_analysis else False

    if ai_analysis and not no_fault:
        cause_ranking = ai_analysis.get("cause_ranking") or []
        top = cause_ranking[0] if isinstance(cause_ranking, list) and cause_ranking else None
        if isinstance(top, dict):
            label = top.get("label") or top.get("cause")
            conf = top.get("confidence")
            if label:
                line = f"<b>Hipotesis penyebab (AI):</b> {_safe_text(label)}"
                if isinstance(conf, (int, float)):
                    pct = conf * 100 if conf <= 1 else conf
                    line += f" <font color='#64748b'>(confidence {pct:.0f}%)</font>"
                narrative_lines.append(line)

    if no_fault:
        narrative_lines.append(
            "<b>Status:</b> <font color='#16a34a'>TIDAK ADA GANGGUAN</font> — "
            "rekaman ter-trigger tanpa proteksi bekerja (kemungkinan pickup fault detector "
            "yang reset sendiri). Klasifikasi penyebab tidak dijalankan."
        )

    summary_chips = [
        ("RELAY", relay_label),
        ("STATION", payload.get("station_name") or "N/A"),
        ("DEVICE", payload.get("rec_dev_id") or "N/A"),
        ("SAMPLES", str(payload.get("total_samples", 0))),
    ]

    chips_table = Table(
        [[
            Paragraph(f"<font size=6.5 color='#64748b'><b>{label}</b></font>", styles["body"]),
            Paragraph(f"<font size=9.5 color='#0f172a'><b>{_safe_text(value)}</b></font>", styles["body"]),
        ] for label, value in summary_chips],
        colWidths=[24 * mm, 48 * mm],
        hAlign="LEFT",
    )
    chips_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LINEBELOW", (0, 0), (-1, -2), 0.3, BRAND_BORDER),
    ]))

    narrative_cells = [
        Paragraph("KONKLUSI", styles["conclusion_kicker"]),
        Paragraph(
            "TIDAK ADA GANGGUAN" if no_fault else "Ringkasan Analisis COMTRADE",
            styles["conclusion_head"],
        ),
    ]
    for line in narrative_lines:
        narrative_cells.append(Paragraph(line, styles["conclusion_body"]))
        narrative_cells.append(Spacer(1, 2))

    # Full width and left-aligned, the same edges as the tables above and below it.
    inner = Table(
        [[narrative_cells, chips_table]],
        colWidths=[(PAGE_W - 2 * MARGIN) * 0.55, (PAGE_W - 2 * MARGIN) * 0.45],
        hAlign="LEFT",
    )
    inner.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, 0), (-1, -1), BRAND_BG_HIGHLIGHT),
        ("BOX", (0, 0), (-1, -1), 0.6, BRAND_BLUE),
    ]))
    return inner


def _build_metadata_section(styles: dict, payload: dict) -> list:
    duration = _format_duration_ms(payload.get("time", []))
    sampling = payload.get("sampling_rates") or [[0]]
    sr = sampling[0][0] if sampling and sampling[0] else "—"
    freq = payload.get("frequency", "—")

    rows = [
        ("Station", payload.get("station_name") or "—"),
        ("Device ID", payload.get("rec_dev_id") or "—"),
        ("Durasi rekaman", duration),
        ("Total sample", f"{payload.get('total_samples', 0):,}".replace(",", ".")),
        ("Sampling rate", f"{sr} Hz"),
        ("Frekuensi nominal", f"{freq} Hz"),
        ("Kanal analog", f"{len(payload.get('analog_channels', []))} kanal"),
        ("Kanal digital", f"{len(payload.get('status_channels', []))} kanal"),
    ]
    return _section_header(styles, "SECTION 1", "Metadata Rekaman") + [_kv_table(rows)]


def _event_center_ms(payload: dict) -> float:
    time_values = payload.get("time") or []
    if not time_values:
        return 0.0

    trigger_ms = float(payload.get("trigger_time") or 0.0) * 1000.0
    if 0 < trigger_ms < float(time_values[-1]) * 1000.0:
        return trigger_ms

    for status in payload.get("status_channels", []):
        samples = status.get("samples") or []
        n = min(len(samples), len(time_values))
        if n < 2:
            continue
        previous = int(samples[0])
        for idx in range(1, n):
            value = int(samples[idx])
            if value != previous:
                return float(time_values[idx]) * 1000.0
            previous = value

    return float(time_values[0]) * 1000.0


def _status_activity_score(channel: dict) -> tuple[int, int, str]:
    samples = channel.get("samples") or []
    on_count = int(sum(1 for value in samples if int(value) == 1))
    transitions = sum(1 for idx in range(1, len(samples)) if samples[idx] != samples[idx - 1])
    return (-transitions, -on_count, str(channel.get("name") or channel.get("id") or ""))


def _digital_segments(time_ms: np.ndarray, samples: list, start_ms: float, end_ms: float) -> list[tuple[float, float]]:
    n = min(len(samples), len(time_ms))
    if n < 2:
        return []

    segments: list[tuple[float, float]] = []
    active_start: Optional[float] = None
    previous = int(samples[0])
    if previous == 1:
        active_start = float(time_ms[0])

    for idx in range(1, n):
        value = int(samples[idx])
        t_ms = float(time_ms[idx])
        if value != previous:
            if value == 1:
                active_start = t_ms
            elif active_start is not None:
                segments.append((active_start, t_ms))
                active_start = None
            previous = value

    if active_start is not None:
        segments.append((active_start, float(time_ms[n - 1])))

    clipped: list[tuple[float, float]] = []
    for left, right in segments:
        left = max(left, start_ms)
        right = min(right, end_ms)
        if right > left:
            clipped.append((left, right - left))
    return clipped


# ---------------------------------------------------------------------------
# Diagram Waveform — ABB-style report-native composite (replaces the per
# channel webapp waveform screenshots). All important analog channels are
# stacked into one tightly packed image with local per-row scaling, units on
# the left, channel labels on the right, a thin grid, and a red trigger line;
# the time window is cropped to ~-20..+200 ms around the event.
# ---------------------------------------------------------------------------

# Preferred channel order, ABB-style: phase currents, neutral current, then
# phase voltages and neutral voltage. Relay-specific extras are appended.
ANALOG_DIAGRAM_ORDER = ("IA", "IB", "IC", "IN", "VA", "VB", "VC", "VN")
MAX_DIAGRAM_CHANNELS = 14
_WAVEFORM_TRACE = "#0369a1"
_WAVEFORM_EVENTS = {"inception": ("#d40000", "-"), "reclose": ("#b45309", "--"),
                    "sotf": ("#7c3aed", ":"), "trip": ("#555f6c", "--")}



def _select_analog_diagram_channels(payload: dict, relay_type: str) -> list[dict]:
    """Pick the analog channels worth stacking into the report diagram.

    Prefers canonical phase/neutral channels; for differential relays also
    appends Idiff/Irestraint. Falls back to raw voltage/current channels when
    canonical-name detection was poor (common for transformer/vendor files).
    """
    channels = payload.get("analog_channels") or []
    if not channels:
        return []

    by_canon: dict[str, dict] = {}
    for ch in channels:
        canon = str(ch.get("canonical_name") or "").upper()
        if canon and canon not in by_canon:
            by_canon[canon] = ch

    selected: list[dict] = []
    seen: set = set()

    def _add(ch: Optional[dict]) -> None:
        if not ch:
            return
        marker = (ch.get("id"), ch.get("name"))
        if marker in seen:
            return
        seen.add(marker)
        selected.append(ch)

    for canon in ANALOG_DIAGRAM_ORDER:
        _add(by_canon.get(canon))

    # Differential relays: include relay-computed diff / restraint magnitudes.
    if relay_type in ("LINE", "87L", "CCP", "87T", "REF"):
        for ch in channels:
            canon = str(ch.get("canonical_name") or "").upper()
            if canon.startswith("IDIFF") or canon.startswith("IREST") or "IBIAS" in canon:
                _add(ch)

    # Fallback: canonical detection missed too much — take raw channels by type.
    if len(selected) < 3:
        currents = [c for c in channels if c.get("measurement") == "current"]
        voltages = [c for c in channels if c.get("measurement") == "voltage"]
        for ch in currents[:8] + voltages[:4]:
            _add(ch)

    return selected[:MAX_DIAGRAM_CHANNELS]


def _nice_peak(value: float) -> float:
    """Round a magnitude up to a clean 1/2/2.5/5-style tick value."""
    import math

    v = abs(float(value))
    if v <= 0 or not math.isfinite(v):
        return 1.0
    exp = math.floor(math.log10(v))
    base = 10.0 ** exp
    for mult in (1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10):
        if v <= mult * base + 1e-9:
            return mult * base
    return 10 * base


def _fmt_peak(value: float) -> str:
    """Compact tick label so a per-row scale fits in a few points of width."""
    v = float(value)
    a = abs(v)
    if a >= 1000:
        scaled = v / 1000.0
        return f"{scaled:.0f}k" if abs(scaled) >= 10 or scaled == int(scaled) else f"{scaled:.1f}k"
    if a >= 10:
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _render_analog_time_diagram(payload: dict, channels: list[dict], center_ms: float, event_window=None) -> bytes:
    """Render the stacked ABB-style analog time diagram as a PNG."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure

    time_values = np.asarray(payload.get("time") or [], dtype=float) * 1000.0
    if time_values.size < 2 or not channels:
        return b""

    rel_time = time_values - center_ms
    start_ms = max(float(rel_time[0]), -20.0)
    end_ms = min(float(rel_time[-1]), 200.0)
    events = _waveform_events(payload, time_values, center_ms, event_window)
    if event_window:
        milestones = [at for at, _ in events]
        milestones.extend(e.get("clearing_time_ms") or e["inception_time_ms"] for e in event_window.fault_episodes)
        end_ms = min(float(rel_time[-1]), max(200., max(milestones) - center_ms + 60))
    if end_ms <= start_ms + 5:
        start_ms = float(rel_time[0])
        end_ms = float(rel_time[-1])

    n = len(channels)
    row_h = 0.46
    fig_h = max(2.2, 0.7 + row_h * n)
    fig = Figure(figsize=(7.6, fig_h), dpi=180)
    axes = fig.subplots(n, 1, squeeze=False)[:, 0]

    for ax, channel in zip(axes, channels):
        samples = np.asarray(channel.get("samples") or [], dtype=float)
        m = min(samples.size, rel_time.size)
        x = rel_time[:m]
        y = samples[:m]
        window = (x >= start_ms) & (x <= end_ms)
        xw = x[window]
        yw = y[window]
        ax.plot(xw, yw, color=_WAVEFORM_TRACE, linewidth=0.6)
        _draw_waveform_events(ax, events, center_ms, start_ms, end_ms)

        peak = _nice_peak(float(np.max(np.abs(yw))) if yw.size else 1.0)
        ax.set_ylim(-peak, peak)
        ax.set_yticks([-peak, peak])
        ax.set_yticklabels([_fmt_peak(-peak), _fmt_peak(peak)], fontsize=5.2)

        unit = str(channel.get("unit") or "")
        ax.set_ylabel(unit, fontsize=6.5, rotation=0, ha="right", va="center", labelpad=12, color="#333333")

        name = str(channel.get("name") or channel.get("canonical_name") or channel.get("id") or "")
        ax.text(
            1.006, 0.5, name[:34],
            transform=ax.transAxes, va="center", ha="left",
            fontsize=6.2, color="#111111",
        )

        ax.grid(True, axis="both", color="#9aa0a6", linestyle=":", linewidth=0.4)
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)
            spine.set_color("#444444")
        ax.set_xlim(start_ms, end_ms)
        ax.tick_params(axis="y", length=2, pad=1)

    top = axes[0]
    top.xaxis.set_ticks_position("top")
    top.xaxis.set_label_position("top")
    top.set_xlabel("ms", fontsize=7, labelpad=3)
    top.tick_params(axis="x", labelsize=6, length=2, pad=1, top=True, labeltop=True, bottom=False, labelbottom=False)
    for ax in axes[1:]:
        ax.tick_params(axis="x", length=2, labeltop=False, labelbottom=False)

    top_pad = min(0.45, 0.6 / fig_h)
    fig.subplots_adjust(left=0.10, right=0.80, top=1 - top_pad, bottom=0.05, hspace=0.20)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor="white")
    return buf.getvalue()


def _waveform_events(payload, time_ms, center_ms, window):
    from core.status_signals import is_protection_operate

    episodes = window.fault_episodes if window else []
    sequence = (window.sequence or {}) if window else {}
    events = [(e["inception_time_ms"], "inception") for e in episodes]
    if not events:
        events.append((center_ms, "inception"))
    attempts = sequence.get("reclose_attempts") or []
    events.extend((a["contact_close_ms"], "reclose") for a in attempts if a.get("contact_close_ms") is not None)
    events.extend((trip["time_ms"], "sotf") for trip in sequence.get("sotf_trips", []))
    operates = []
    for channel in payload.get("status_channels", []):
        if is_protection_operate(str(channel.get("name") or "")):
            states = np.asarray(channel.get("samples") or [])[:len(time_ms)] != 0
            operates.extend(time_ms[np.flatnonzero(~states[:-1] & states[1:]) + 1])
    specialized = {time for time, _ in events}
    for episode in episodes:
        start = episode["inception_time_ms"]
        stop = episode.get("clearing_time_ms")
        trip = min((at for at in operates if at >= start and (stop is None or at <= stop)), default=None)
        if trip is not None and trip not in specialized:
            events.append((trip, "trip"))
    return events


def _draw_waveform_events(ax, events, anchor, start, stop):
    for time, kind in events:
        if start <= time - anchor <= stop:
            color, line = _WAVEFORM_EVENTS[kind]
            ax.axvline(time - anchor, color=color, linestyle=line, linewidth=.7, zorder=3)


def _render_fault_waveform_detail(payload, channels, relay_type, window):
    """Compare the first fault and the first post-reclose fault on shared scales."""
    if not window or not window.fault_episodes:
        return b"", ""
    from matplotlib.figure import Figure

    time = np.asarray(payload.get("time") or [], dtype=float) * 1000
    first = window.fault_episodes[0]
    second = next((episode for episode in window.fault_episodes[1:] if episode.get("after_reclose")), None)
    episodes = [first, second] if second else [first]
    events = _waveform_events(payload, time, first["inception_time_ms"], window)
    starts = [e["inception_time_ms"] for e in episodes]
    anchors = starts.copy()
    if second:
        closes = [t for t, kind in events if kind == "reclose"]
        if closes:
            anchors[1] = min(closes, key=lambda at: abs(at - starts[1]))
    phases = set(first.get("faulted_phases") or [])
    if second:
        phases.update(second.get("faulted_phases") or [])
    phase = next(iter(phases)) if len(phases) == 1 else None
    by_name = {str(c.get("canonical_name") or "").upper(): c for c in channels}
    if relay_type in {"LINE", "87L", "87T", "CCP", "REF"}:
        diff = next((name for name in by_name if name.startswith("IDIFF") and (not phase or name.endswith(phase))), None)
        restraint = next((name for name in by_name if ("IREST" in name or "IBIAS" in name)
                          and (not phase or name.endswith(phase))), None)
    else:
        diff = restraint = None
    detail = [by_name[name] for name in (diff or f"I{phase}", restraint or f"V{phase}") if name in by_name]
    if not detail and not phase:
        detail = [c for c in channels if str(c.get("canonical_name") or "").upper() in {"IA", "IB", "IC"}][:3]
    if not detail:
        detail = channels[:2]

    left = min(-20.0, *(start - anchor - 5 for start, anchor in zip(starts, anchors)))
    right = max(85.0, *((e.get("clearing_time_ms") or start) - anchor + 10
                        for e, start, anchor in zip(episodes, starts, anchors)))
    trace_sets = []
    for channel in detail:
        values = np.asarray(channel.get("samples") or [], dtype=float)
        x = time[:len(values)]
        values = values[:len(x)]
        masks = [(x >= anchor + left) & (x <= anchor + right) for anchor in anchors]
        finite = np.concatenate([values[mask & np.isfinite(values)] for mask in masks])
        if finite.size:
            trace_sets.append((channel, x, values, masks, _nice_peak(np.max(np.abs(finite)))))
    if not trace_sets:
        return b"", ""

    fig = Figure(figsize=(7.6, 0.6 + .60 * len(trace_sets)), dpi=180)
    axes = fig.subplots(len(trace_sets), len(episodes), squeeze=False)
    for row, (channel, x, values, masks, peak) in enumerate(trace_sets):
        name = str(channel.get("canonical_name") or channel.get("name") or "")
        unit = str(channel.get("unit") or "")
        for col, (anchor, mask, ax) in enumerate(zip(anchors, masks, axes[row])):
            ax.plot(x[mask] - anchor, values[mask], color=_WAVEFORM_TRACE, linewidth=.7)
            _draw_waveform_events(ax, events, anchor, left, right)
            ax.set(xlim=(left, right), ylim=(-peak, peak), yticks=[-peak, 0, peak])
            ax.set_yticklabels([_fmt_peak(-peak), "0", _fmt_peak(peak)], fontsize=5.5)
            if col == 0:
                ax.set_ylabel(f"{name} ({unit})", fontsize=6)
            if row == 0:
                title = "Gangguan terekam" if window.method == "dead_time_recording" else "Gangguan awal"
                ax.set_title(title if col == 0 else "Setelah reclose", fontsize=8)
            if row == len(trace_sets) - 1:
                ax.set_xlabel("ms dari CB close" if col and anchor != starts[col] else "ms dari awal gangguan", fontsize=6.5)
            else:
                ax.tick_params(labelbottom=False)
            ax.tick_params(axis="both", labelsize=6, length=2, pad=1)
            ax.grid(True, axis="both", color="#9aa0a6", linestyle=":", linewidth=.4)
            for spine in ax.spines.values():
                spine.set_linewidth(.4)
                spine.set_color("#444444")
    fig.subplots_adjust(left=.105, right=.98, top=.86, bottom=.20, hspace=.22, wspace=.20)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor="white")
    note = "Skala waktu dan amplitudo setiap kanal sama di kedua panel." if second else ""
    return buf.getvalue(), note


def _build_analog_time_diagram_section(styles: dict, kicker: str, payload: dict, relay_type: str, event_window=None) -> list:
    channels = _select_analog_diagram_channels(payload, relay_type)
    if not channels:
        return []
    if event_window is None:
        from core.event_analysis import build_event_window
        event_window = build_event_window(payload)
    center_ms = _event_center_ms(payload)
    if event_window and event_window.inception_time_ms is not None:
        center_ms = event_window.inception_time_ms
    raw = _render_analog_time_diagram(payload, channels, center_ms, event_window)
    if not raw:
        return []

    flowables: list = _section_header(styles, kicker, "Diagram Waveform")
    events = _waveform_events(payload, np.asarray(payload["time"]) * 1000, center_ms, event_window)
    labels = {"inception": "merah untuk awal gangguan" if event_window and event_window.fault_episodes else "merah untuk trigger",
              "reclose": "jingga untuk CB close", "sotf": "ungu untuk SOTF/TOR", "trip": "abu-abu untuk trip"}
    span_note = "Penanda waktu " + ", ".join(labels[kind] for kind in labels if any(k == kind for _, k in events)) + "."
    if relay_type in {"21", "LINE"}:
        span_note += " Kanal A, B, dan C masing-masing mewakili fasa R, S, dan T."
    detail, note = _render_fault_waveform_detail(payload, channels, relay_type, event_window)
    flowables.append(Paragraph(span_note, styles["body_muted"]))
    flowables.append(Spacer(1, 4))

    for is_detail, data, limit in ((False, raw, 102 if detail else 162), (True, detail, 51)):
        if not data:
            continue
        if is_detail:
            flowables.append(Paragraph("<b>Detail gangguan</b>" + (f" {note}" if note else ""), styles["body_muted"]))
        img = Image(io.BytesIO(data))
        scale = min((PAGE_W - 2 * MARGIN - 12) / img.imageWidth, limit * mm / img.imageHeight)
        img.drawWidth = img.imageWidth * scale
        img.drawHeight = img.imageHeight * scale
        img.hAlign = "LEFT"
        flowables.append(img)
    return [KeepTogether(flowables)]


def _render_binary_time_diagram(payload: dict, channels: list[dict], page_no: int) -> bytes:
    """Render an ABB-style compact binary channel timing diagram as a PNG."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure

    time_values = np.asarray(payload.get("time") or [], dtype=float) * 1000.0
    if time_values.size < 2 or not channels:
        return b""

    center_ms = _event_center_ms(payload)
    rel_time = time_values - center_ms
    start_ms = max(float(rel_time[0]), -20.0)
    end_ms = min(float(rel_time[-1]), 240.0)
    if end_ms <= start_ms + 5:
        start_ms = float(rel_time[0])
        end_ms = float(rel_time[-1])

    row_h = 0.24
    fig_h = max(2.4, 0.9 + row_h * len(channels))
    fig = Figure(figsize=(7.6, fig_h), dpi=180)
    ax = fig.subplots(1, 1)

    y_positions = list(range(len(channels)))
    for row_idx, channel in enumerate(channels):
        samples = channel.get("samples") or []
        segments = _digital_segments(rel_time, samples, start_ms, end_ms)
        if segments:
            ax.broken_barh(
                segments,
                (row_idx - 0.12, 0.24),
                facecolors="#008000",
                edgecolors="#008000",
                linewidth=0.4,
            )

    ax.axvline(0, color="#ff0000", linewidth=0.8)
    ax.set_xlim(start_ms, end_ms)
    ax.set_ylim(-0.6, len(channels) - 0.4)
    ax.invert_yaxis()
    ax.set_yticks(y_positions)
    ax.set_yticklabels([])
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("ms", fontsize=7, labelpad=4)
    ax.tick_params(axis="x", labelsize=6, length=2, pad=1)
    ax.tick_params(axis="y", length=0)
    ax.grid(True, which="major", axis="both", color="#5f5f5f", linestyle=":", linewidth=0.45)

    for row_idx, channel in enumerate(channels):
        name = str(channel.get("name") or channel.get("id") or "")
        ax.text(
            1.005,
            row_idx,
            name[:38],
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=6.2,
            color="#111111",
        )

    for spine in ax.spines.values():
        spine.set_linewidth(0.45)
        spine.set_color("#111111")

    fig.suptitle(f"Binary Time Diagram {page_no}", x=0.01, y=0.995, ha="left", va="top", fontsize=9, fontweight="bold")
    fig.subplots_adjust(left=0.08, right=0.78, top=0.86, bottom=0.08)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor="white")
    return buf.getvalue()


def _build_binary_time_diagram_section(styles: dict, kicker: str, payload: dict) -> list:
    status_channels = [
        ch for ch in payload.get("status_channels", [])
        if any(int(value) == 1 for value in (ch.get("samples") or []))
    ]
    status_channels = sorted(status_channels, key=_status_activity_score)
    if not status_channels:
        return []

    flowables: list = []
    channels_per_page = 30
    chunks = [
        status_channels[idx: idx + channels_per_page]
        for idx in range(0, len(status_channels), channels_per_page)
    ]

    for idx, chunk in enumerate(chunks, start=1):
        if idx > 1:
            flowables.append(PageBreak())
        flowables.extend(_section_header(styles, kicker, "Binary Time Diagram"))
        if idx == 1:
            flowables.append(Paragraph(
                "Kanal digital aktif dirender ringkas seperti disturbance report. Garis merah menunjukkan trigger/event reference.",
                styles["body_muted"],
            ))
            flowables.append(Spacer(1, 4))

        raw = _render_binary_time_diagram(payload, chunk, idx)
        if not raw:
            continue
        img = Image(io.BytesIO(raw))
        max_w = PAGE_W - 2 * MARGIN
        max_h = 190 * mm
        aspect = img.imageHeight / img.imageWidth if img.imageWidth else 1
        target_w = max_w
        target_h = target_w * aspect
        if target_h > max_h:
            target_h = max_h
            target_w = target_h / aspect if aspect > 0 else max_w
        img.drawWidth = target_w
        img.drawHeight = target_h
        img.hAlign = "LEFT"
        flowables.append(img)
        flowables.append(Spacer(1, 8))

    return flowables


def _build_electrical_section(styles: dict, kicker: str, elec: dict) -> list:
    if not elec:
        return []
    timing_source = {"status_waveform_episodes": "relay status + waveform", "status_channel": "relay status",
                     "status_waveform_aligned": "relay status + waveform"}.get(elec.get("timing_source"))
    phase = _PLN_PHASE.get(elec.get("reference_phase"), elec.get("reference_phase") or "?")
    rows = [
        (
            "Awal gangguan",
            (
                f"{elec['inception_time_ms']:.1f} ms ({timing_source})"
                if elec.get("inception_time_ms") is not None and timing_source
                else (f"{elec['inception_time_ms']:.1f} ms" if elec.get("inception_time_ms") is not None else "—")
            ),
        ),
        ("Durasi gangguan", f"{elec['fault_duration_ms']:.1f} ms" if elec.get("fault_duration_ms") is not None else "—"),
        ("Trip time", f"{elec['trip_time_ms']:.1f} ms ({elec.get('trip_time_source', '—')})" if elec.get("trip_time_ms") is not None else "—"),
        ("Dead time hingga A/R Close", f"{elec['ar_dead_time_ms']:.2f} ms" if elec.get("ar_dead_time_ms") is not None else "—"),
        ("Arus puncak, fasa R", _format_number(elec.get("i_peak_ia_a"), " A")),
        ("Arus puncak, fasa S", _format_number(elec.get("i_peak_ib_a"), " A")),
        ("Arus puncak, fasa T", _format_number(elec.get("i_peak_ic_a"), " A")),
        (f"Voltage sag, fasa {phase}", _format_number(elec.get("v_sag_pct"), " %", 1)),
        ("Positive-sequence current", _format_number(elec.get("i_pos_seq_a"), " A")),
        ("Negative-sequence current", _format_number(elec.get("i_neg_seq_a"), " A")),
        ("Zero-sequence current", _format_number(elec.get("i_zero_seq_a"), " A")),
        (f"Apparent impedance, fasa {phase}", _format_number(elec.get("z_stable_ohm"), " Ω")),
        ("Minimum apparent impedance", _format_number(elec.get("z_min_ohm"), " Ω")),
        ("Apparent resistance (R)", _format_number(elec.get("r_at_fault_ohm"), " Ω")),
        ("Apparent reactance (X)", _format_number(elec.get("x_at_fault_ohm"), " Ω")),
        ("Impedance angle", _format_number(elec.get("z_angle_deg"), " °", 1)),
    ]

    # Two-column layout for compactness
    half = (len(rows) + 1) // 2
    left_rows = rows[:half]
    right_rows = rows[half:]
    while len(right_rows) < len(left_rows):
        right_rows.append(("", ""))

    pair_data = []
    col_w = 50 * mm
    val_w = 35 * mm
    for (ll, lv), (rl, rv) in zip(left_rows, right_rows):
        pair_data.append([ll, Paragraph(xml_escape(str(lv)), styles["body_muted"]), rl, Paragraph(xml_escape(str(rv)), styles["body_muted"])])

    pair_table = Table(
        pair_data,
        colWidths=[col_w, val_w, col_w, val_w],
        hAlign="LEFT",
    )
    pair_table.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8.5),
        ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 8),
        ("FONT", (2, 0), (2, -1), "Helvetica-Bold", 8),
        ("TEXTCOLOR", (0, 0), (0, -1), BRAND_MUTED),
        ("TEXTCOLOR", (2, 0), (2, -1), BRAND_MUTED),
        ("TEXTCOLOR", (1, 0), (1, -1), BRAND_NAVY),
        ("TEXTCOLOR", (3, 0), (3, -1), BRAND_NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -2), 0.25, BRAND_BORDER),
        ("LINEAFTER", (1, 0), (1, -1), 0.4, BRAND_BORDER),
        ("BOX", (0, 0), (-1, -1), 0.4, BRAND_BORDER),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, BRAND_BG_SOFT]),
    ]))
    notes = [Paragraph("Apparent phase impedance adalah rasio fasor V/I pada fasa yang sama. Ground-loop impedance memakai kompensasi arus residual.", styles["body_muted"])] if elec.get("impedance_note") else []

    details = []
    for episode in elec.get("episodes", []):
        block = [Paragraph(f"<b>Episode {episode['episode_index'] + 1}</b>", styles["body"])]
        for phase, metrics in episode["phases"].items():
            peak = _format_number(metrics.get("i_peak_a"), " A")
            sag = _format_number(metrics.get("v_sag_pct"), " %", 1)
            impedance = _format_number(metrics.get("z_stable_ohm"), " " + chr(937))
            block.append(Paragraph(f"Fasa {_PLN_PHASE.get(phase, phase)} | Arus puncak {peak} | Voltage sag {sag} | Apparent impedance {impedance}",
                                   styles["body_muted"]))
        details.append(KeepTogether(block))
    return _section_header(styles, kicker, "Fault Electrical Characteristics") + [pair_table] + notes + details


def _build_ai_analysis_section(styles: dict, kicker: str, ai_analysis: Optional[dict], *, distance_report: bool = False) -> list:
    """Render the AI fault-cause analysis as its own PDF section.

    Includes top-N cause ranking (with confidence bars) and the structured
    evidence list (color-coded by severity). Returns [] when no AI payload.
    """
    if not ai_analysis:
        return []

    cause_ranking = ai_analysis.get("cause_ranking") or []
    evidence = ai_analysis.get("evidence") or []
    if distance_report:
        evidence = [item for item in evidence if isinstance(item, dict)
                    and item.get("severity") in {"critical", "warning"} and item.get("kind") != "context"]
    fault_type = ai_analysis.get("fault_type")

    if not cause_ranking and not evidence and (distance_report or not fault_type):
        return []

    flowables: list = []
    flowables.extend(_section_header(styles, kicker, "Analisis Penyebab" if cause_ranking else "Bukti Diagnostik"))

    # Cause ranking table
    if isinstance(cause_ranking, list) and cause_ranking:
        top_n = cause_ranking
        header = [
            Paragraph("<b>#</b>", styles["body_muted"]),
            Paragraph("<b>Kode</b>", styles["body_muted"]),
            Paragraph("<b>Hipotesis</b>", styles["body_muted"]),
            Paragraph("<b>Skor</b>", styles["body_muted"]),
        ]
        data = [header]
        for idx, item in enumerate(top_n, start=1):
            if not isinstance(item, dict):
                continue
            cause = str(item.get("cause") or "—")
            label = str(item.get("label") or cause)
            if distance_report:
                label = _CAUSE_LABELS.get(cause, label)
            conf = item.get("confidence")
            if isinstance(conf, (int, float)):
                pct = conf * 100 if conf <= 1 else conf
                conf_str = f"{pct:.1f}%"
            else:
                conf_str = "—"
            data.append([
                Paragraph(str(idx), styles["body"]),
                Paragraph(cause, styles["body"]),
                Paragraph(label, styles["body"]),
                Paragraph(f"<b>{conf_str}</b>", styles["body"]),
            ])

        rank_table = Table(
            data,
            colWidths=[10 * mm, 35 * mm, (PAGE_W - 2 * MARGIN) - 10 * mm - 35 * mm - 28 * mm, 28 * mm],
            hAlign="LEFT",
        )
        rank_table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("BACKGROUND", (0, 0), (-1, 0), BRAND_BG_SOFT),
            ("LINEBELOW", (0, 0), (-1, -2), 0.25, BRAND_BORDER),
            ("BOX", (0, 0), (-1, -1), 0.4, BRAND_BORDER),
            # Highlight the top row
            ("BACKGROUND", (0, 1), (-1, 1), BRAND_BG_HIGHLIGHT),
            ("FONT", (0, 1), (-1, 1), "Helvetica-Bold", 9),
        ]))
        flowables.append(rank_table)
        flowables.append(Spacer(1, 6))

    if distance_report and cause_ranking:
        note = "Peringkat hipotesis berdasarkan sinyal rekaman. Verifikasi penyebab dengan bukti kejadian."
        if cause_ranking[0].get("cause") == "PETIR":
            note = ("Data LDS diperlukan untuk menilai sambaran dan membedakan "
                    "shielding failure dari backflashover.")
        flowables.append(Paragraph(note, styles["body_muted"]))

    # Evidence list — structured items with severity coloring
    if isinstance(evidence, list) and evidence:
        flowables.append(Paragraph("<b>Bukti pendukung</b>", styles["body"]))
        flowables.append(Spacer(1, 2))

        rows = []
        for item in evidence:
            if isinstance(item, dict):
                text = (item.get("text") or "").strip()
                severity = (item.get("severity") or "info").lower()
                kind = item.get("kind")
            elif isinstance(item, str):
                text = item.strip()
                severity = "info"
                kind = None
            else:
                continue
            if not text:
                continue

            sev_hex = SEVERITY_HEX.get(severity, SEVERITY_HEX["info"])
            sev_bg = SEVERITY_BG.get(severity, SEVERITY_BG["info"])
            sev_chip = Paragraph(
                f"<font color='{sev_hex}'><b>{severity.upper()}</b></font>",
                styles["body_muted"],
            )
            body_text = text
            if kind:
                body_text += f" <font color='#64748b'>· {kind}</font>"
            rows.append((sev_chip, Paragraph(body_text, styles["body"]), sev_bg))

        if rows:
            ev_data = [[chip, body] for chip, body, _ in rows]
            ev_table = Table(
                ev_data,
                colWidths=[20 * mm, (PAGE_W - 2 * MARGIN) - 20 * mm],
                hAlign="LEFT",
            )
            style_cmds = [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("BOX", (0, 0), (-1, -1), 0.4, BRAND_BORDER),
                ("LINEBELOW", (0, 0), (-1, -2), 0.25, BRAND_BORDER),
            ]
            for i, (_, _, bg) in enumerate(rows):
                style_cmds.append(("BACKGROUND", (0, i), (-1, i), bg))
            ev_table.setStyle(TableStyle(style_cmds))
            flowables.append(ev_table)

    return flowables


def _build_diff_relay_section(styles: dict, payload: dict, relay_type: str, settings: Optional[dict], kicker: str = "RELAY") -> list:
    det = detect_fault_presence(payload)
    if det.no_fault:
        title = "Transformer Differential Summary" if relay_type in ("87T", "REF") else "87L Differential Summary"
        rows = [
            ("Relay type", relay_type),
            ("Operate status", "NOT_OPERATED"),
            ("Data mode", "NO_FAULT"),
            ("Gate reasons", "; ".join(det.reasons)),
        ]
        return _section_header(styles, kicker, title) + [_kv_table(rows, (40 * mm, 85 * mm))]

    params = _default_diff_params()
    diff_settings = (settings or {}).get("diff") if isinstance(settings, dict) else None
    if isinstance(diff_settings, dict):
        params.update({k: v for k, v in diff_settings.items() if k in params})

    try:
        result = _compute_87t(payload, params) if relay_type in ("87T", "REF") else _compute_diff_restraint(payload, params)
    except Exception as exc:
        return _section_header(styles, kicker, "Differential / Restraint") + [
            Paragraph(f"<i>Ringkasan differential tidak dapat dihitung: {_safe_text(exc)}</i>", styles["body_muted"])
        ]

    operated_status = result.get("operated_status") or "N/A"
    phases = result.get("operated_phases") or []
    samples = result.get("samples") or []
    max_diff = max((float(s.get("i_diff") or 0) for s in samples), default=0.0)
    max_rest = max((float(s.get("i_rest") or 0) for s in samples), default=0.0)

    title = "87L Differential Summary" if relay_type == "LINE" else "Differential / Restraint Summary"
    rows = [
        ("Relay type", relay_type),
        ("Operate status", operated_status),
        ("Operated phases", ", ".join(phases) if phases else "N/A"),
        ("Max I-diff", _format_number(max_diff, " pu", 3)),
        ("Max I-restraint", _format_number(max_rest, " pu", 3)),
        ("I-DIFF> pickup", _format_number(params.get("idiff_pickup"), " pu", 2)),
        ("Slope 1 / Slope 2", f"{float(params.get('slope1', 0)):.2f} / {float(params.get('slope2', 0)):.2f}"),
        ("I-DIFF>> fast", _format_number(params.get("idiff_fast"), " pu", 2)),
    ]
    return _section_header(styles, kicker, title) + [_kv_table(rows, (55 * mm, 70 * mm))]


def _build_ocr_section(styles: dict, payload: dict, settings: Optional[dict], kicker: str = "RELAY") -> list:
    if not isinstance(settings, dict):
        return []
    ocr = settings.get("ocr")
    if not isinstance(ocr, dict):
        return []

    curve_type = str(ocr.get("curve_type") or "NI")
    try:
        pickup = float(ocr.get("is_pickup_a"))
        tms = float(ocr.get("tms"))
    except (TypeError, ValueError):
        return []

    measured = ocr.get("measured_current_a")
    if not isinstance(measured, (int, float)):
        measured = _find_max_current(
            payload.get("analog_channels", []),
            payload.get("time", []),
            float(payload.get("frequency") or 50.0),
        )

    ratio = float(measured) / pickup if pickup > 0 else None
    trip_time = ocr.get("measured_trip_time_s")
    if not isinstance(trip_time, (int, float)) and ratio is not None:
        trip_time = _trip_time(ratio, tms, curve_type)

    rows = [
        ("Curve", curve_type),
        ("Pickup Is", _format_number(pickup, " A", 2)),
        ("TMS", _format_number(tms, "", 3)),
        ("Max 1-cycle RMS", _format_number(measured, " A", 2)),
        ("I / Is", _format_number(ratio, " x", 2) if ratio is not None else "N/A"),
        ("Theoretical trip time", _format_number(trip_time, " s", 3) if trip_time is not None else "N/A"),
    ]
    return _section_header(styles, kicker, "Overcurrent / SBEF Setting Summary") + [_kv_table(rows, (55 * mm, 70 * mm))]


def _build_relay_specific_section(styles: dict, payload: dict, relay_type: str, settings: Optional[dict], kicker: str = "RELAY") -> list:
    if relay_type == "LINE" and not _line_diff_evidence(payload)["has_87l"]:
        # F5.8, as in the line workspace: no 87L summary without 87L evidence
        # (computed from local currents alone it reads as a huge Idiff).
        return []
    if relay_type in ("LINE", "87L", "CCP", "87T", "REF"):
        return _build_diff_relay_section(styles, payload, relay_type, settings, kicker)
    if relay_type in ("OCR", "SBEF"):
        return _build_ocr_section(styles, payload, settings, kicker)
    return []


CATEGORY_HEX = {
    "trip":    "#dc2626",
    "zone":    "#7c3aed",
    "reclose": "#0891b2",
    "breaker": "#ea580c",
    "comms":   "#16a34a",
    "other":   "#64748b",
}
CATEGORY_LABEL = {
    "trip":    "Trip",
    "zone":    "Zone",
    "reclose": "Auto-Reclose",
    "breaker": "Circuit breaker",
    "comms":   "Teleprotection",
    "other":   "Other",
}


def _build_soe_section(styles: dict, kicker: str, events: list) -> list:
    """Render Sequence of Events as a tabular section.

    Replaces the digital-status strip plot — table form is more readable in a
    static PDF and preserves precise timestamps.
    """
    if not events:
        return []

    flowables: list = []
    flowables.extend(_section_header(styles, kicker, "Sequence of Events (SOE)"))

    header = [
        Paragraph("<b>Time (ms)</b>", styles["body_muted"]),
        Paragraph("<b>Δt (ms)</b>", styles["body_muted"]),
        Paragraph("<b>Kanal</b>", styles["body_muted"]),
        Paragraph("<b>State</b>", styles["body_muted"]),
        Paragraph("<b>Kategori</b>", styles["body_muted"]),
        Paragraph("<b>Catatan</b>", styles["body_muted"]),
    ]
    data = [header]

    for ev in events:
        if hasattr(ev, "model_dump"):
            ev = ev.model_dump()
        elif hasattr(ev, "dict"):
            ev = ev.dict()
        if not isinstance(ev, dict):
            continue

        time_ms = ev.get("time_ms")
        rel_ms = ev.get("rel_ms")
        channel = str(ev.get("channel") or "—")
        state = ev.get("state")
        category = (ev.get("category") or "other").lower()
        label = ev.get("label") or ""

        time_str = f"{time_ms:.2f}" if isinstance(time_ms, (int, float)) else "—"
        rel_str = f"{rel_ms:+.2f}" if isinstance(rel_ms, (int, float)) else "—"
        state_str = "ON (1)" if state == 1 else ("OFF (0)" if state == 0 else "—")
        cat_hex = CATEGORY_HEX.get(category, CATEGORY_HEX["other"])
        cat_label = CATEGORY_LABEL.get(category, category)

        data.append([
            Paragraph(time_str, styles["body"]),
            Paragraph(rel_str, styles["body_muted"]),
            Paragraph(channel, styles["body"]),
            Paragraph(state_str, styles["body"]),
            Paragraph(f"<font color='{cat_hex}'><b>{cat_label}</b></font>", styles["body"]),
            Paragraph(label or "", styles["body"]),
        ])

    usable = PAGE_W - 2 * MARGIN
    soe_table = Table(
        data,
        colWidths=[
            18 * mm,  # time
            18 * mm,  # delta
            50 * mm,  # channel
            18 * mm,  # state
            34 * mm,  # category
            usable - (18 + 18 + 50 + 18 + 34) * mm,  # label fills the rest
        ],
        hAlign="LEFT",
        repeatRows=1,
    )
    soe_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("BACKGROUND", (0, 0), (-1, 0), BRAND_BG_SOFT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BRAND_BG_SOFT]),
        ("LINEBELOW", (0, 0), (-1, -2), 0.2, BRAND_BORDER),
        ("BOX", (0, 0), (-1, -1), 0.4, BRAND_BORDER),
    ]))
    flowables.append(soe_table)
    return flowables


def _chart_image(styles: dict, chart: ChartImage, max_height_mm: float):
    """Decode the base64 PNG into an Image sized to the frame width, or a
    note in its place when it cannot be decoded."""
    try:
        raw = base64.b64decode(chart.image_b64)
    except Exception:
        return Paragraph(
            f"<i>Chart tidak dapat dimuat ({_safe_text(chart.id)}).</i>",
            styles["body_muted"],
        )

    buf = io.BytesIO(raw)
    img = Image(buf)
    # Scale to fit page width while respecting max height
    max_w = PAGE_W - 2 * MARGIN
    max_h = max_height_mm * mm
    aspect = img.imageHeight / img.imageWidth if img.imageWidth else 1
    target_w = max_w
    target_h = target_w * aspect
    if target_h > max_h:
        target_h = max_h
        target_w = target_h / aspect if aspect > 0 else max_w
    img.drawWidth = target_w
    img.drawHeight = target_h
    img.hAlign = "LEFT"
    return img


def _build_chart_block(styles: dict, kicker: str, chart: ChartImage, max_height_mm: float = 90) -> list:
    """A chart under its own section header, kept on one page with it."""
    return [KeepTogether(_section_header(styles, kicker, chart.title) + [_chart_image(styles, chart, max_height_mm)])]


# Each locus figure is named by its loop family and the loops it draws,
# under one "Impedance Locus" header, rather than by the page's chart title.
LOCUS_FIGURES = {
    "impedance_locus":        ("R-X Trajectory", ""),
    "impedance_locus_ground": ("Phase-to-Ground", "ZA, ZB, ZC"),
    "impedance_locus_phase":  ("Phase-to-Phase", "ZAB, ZBC, ZCA"),
}


def _build_locus_section(styles: dict, kicker: str, charts: list[ChartImage]) -> list:
    """The impedance locus charts under one section header. Each figure's
    name sits on a ruled line right above its image and is kept on one page
    with it; the section header stays with the first figure."""
    figures = []
    for chart in charts:
        name, loops = LOCUS_FIGURES.get(chart.id, (chart.title, ""))
        text = _safe_text(name)
        if loops:
            text += f" <font name='Helvetica' color='#64748b'>· {_safe_text(loops)}</font>"
        head = Table([[Paragraph(text, styles["figure_head"])]], colWidths=[PAGE_W - 2 * MARGIN], hAlign="LEFT")
        head.setStyle(TableStyle([
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, BRAND_BORDER),
        ]))
        figures.append([head, Spacer(1, 4), _chart_image(styles, chart, 150)])
    if not figures:
        return []

    header = _section_header(styles, kicker, "Impedance Locus") + [
        Paragraph("Lintasan apparent impedance pada bidang R-X (ohm sekunder), dikelompokkan menurut fault loop.", styles["body_muted"]),
        Spacer(1, 6),
    ]
    blocks = [KeepTogether(header + figures[0])]
    for figure in figures[1:]:
        blocks += [Spacer(1, 12), KeepTogether(figure)]
    return blocks


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def _build_pdf(payload: dict, request: ReportRequest, analysis_id: str) -> bytes:
    relay_type = request.relay_type.upper() if request.relay_type else "21"
    if relay_type == "TWS_FL" or payload.get("source_type") == "tws_cdb":
        # A traveling-wave location is a different process than this report's
        # distance engine; it has its own report on the shared template.
        from .location_report import build_tws_pdf
        return build_tws_pdf(payload, request.charts, analysis_id)

    # A DFR recording two lines in one file is reported on its disturbed line:
    # waveform/binary diagrams, electrical summary and classification alike.
    payload = scope_payload(payload)
    is_line_distance = relay_type in ("21", "LINE")
    relay_label = RELAY_LABELS.get(relay_type, relay_type)
    timestamp = _format_datetime()
    station = payload.get("station_name") or "Stasiun Tidak Diketahui"
    device = payload.get("rec_dev_id") or "Device Tidak Diketahui"

    ai_analysis = request.ai_analysis
    if is_line_distance and ai_analysis is not None:
        from ..ml_predict import run_ml_prediction

        ai_analysis = run_ml_prediction(payload, relay_type)
    no_fault = bool(ai_analysis.get("no_fault")) if ai_analysis else False

    fault_class = _compute_fault_classification(payload) if is_line_distance else None
    elec = _compute_electrical_params(payload) if is_line_distance and not no_fault else {}

    buf = io.BytesIO()
    header_top_clearance = 22 * mm + 4 * mm  # header band + gap
    footer_clearance = 10 * mm
    frame = Frame(
        MARGIN,
        MARGIN + footer_clearance,
        PAGE_W - 2 * MARGIN,
        PAGE_H - 2 * MARGIN - header_top_clearance - footer_clearance,
        showBoundary=0,
    )
    hf = _HeaderFooter(station, device, analysis_id, relay_label, timestamp)
    doc = BaseDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
        title=f"Laporan Analisis Gangguan — {station}",
        author="TFA Analisis",
    )
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=hf.on_page)])

    styles = _build_styles()

    story: list = []
    event_window = None
    if is_line_distance:
        context = build_record_analysis(analysis_id, payload)
        event_window = context.event_window
    if is_line_distance and fault_class is not None:
        story.append(_build_conclusion(styles, fault_class, ai_analysis, elec, event_window))
    else:
        story.append(_build_generic_conclusion(styles, payload, relay_label, ai_analysis))
    story.append(Spacer(1, 15))

    chart_titles = {
        "waveform_strip":      "Strip Waveform & Locus Events",
        "waveform_voltage":    "Waveform Tegangan",
        "waveform_current":    "Waveform Arus",
        "diff_restraint":      "Diff / Restraint Plot",
        "overcurrent_overlay": "Overcurrent Overlay",
    }

    # The composite Diagram Waveform replaces the per-channel webapp
    # waveform screenshots — drop those so the PDF stays a concise summary.
    redundant_chart_ids = {"waveform_voltage", "waveform_current", "waveform_strip"}

    visible_charts = [
        chart for chart in request.charts
        if chart.id not in redundant_chart_ids and not chart.id.startswith("waveform_analog_")
    ]
    non_locus_charts = [chart for chart in visible_charts if chart.id not in LOCUS_FIGURES]
    # No fault → no meaningful impedance locus; drop those charts entirely.
    locus_charts = [] if no_fault else [chart for chart in visible_charts if chart.id in LOCUS_FIGURES]

    # The body sections in print order, each built under the SECTION number
    # it takes; a section with nothing to print takes no number.
    if is_line_distance:
        sections = [
            lambda kicker: _build_analog_time_diagram_section(styles, kicker, payload, relay_type, event_window),
            lambda kicker: _build_context_section(styles, context, kicker),
            lambda kicker: _build_electrical_section(styles, kicker, elec),
            lambda kicker: _build_relay_specific_section(styles, payload, relay_type, request.relay_settings, kicker),
            lambda kicker: _build_soe_section(styles, kicker, request.soe_events),
            lambda kicker: _build_ai_analysis_section(styles, kicker, ai_analysis, distance_report=True),
        ]
    else:
        sections = [
            lambda kicker: _build_ai_analysis_section(styles, kicker, ai_analysis),
            lambda kicker: _build_relay_specific_section(styles, payload, relay_type, request.relay_settings, kicker),
            lambda kicker: _build_soe_section(styles, kicker, request.soe_events),
            lambda kicker: _build_analog_time_diagram_section(styles, kicker, payload, relay_type, event_window),
        ]
    sections += [
        *[
            lambda kicker, chart=chart: _build_chart_block(
                styles,
                kicker,
                ChartImage(id=chart.id, title=chart.title or chart_titles.get(chart.id, chart.id), image_b64=chart.image_b64),
            )
            for chart in non_locus_charts
        ],
        # Digital transitions are already represented by SOE. Keep the binary
        # timing view as an optional bottom section for cases that need it.
        lambda kicker: _build_binary_time_diagram_section(styles, kicker, payload) if request.include_binary_diagram else [],
        lambda kicker: _build_locus_section(styles, kicker, locus_charts),
    ]
    number = 1
    for build in sections:
        flowables = build(f"SECTION {number}")
        if flowables:
            # A section starts on the next page when too little room is left
            # for its header and the first rows under it.
            story += [CondPageBreak(40 * mm), *flowables, Spacer(1, 8)]
            number += 1

    doc.build(story)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@router.post("/{analysis_id}")
async def generate_report(analysis_id: str, body: ReportRequest):
    """Generate a structured PDF report for the analysis session."""
    payload = load_analysis(analysis_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Analysis session not found or expired.")

    loop = asyncio.get_event_loop()
    try:
        pdf_bytes = await loop.run_in_executor(None, _build_pdf, payload, body, analysis_id)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Failed to generate report: {exc}") from exc

    station_slug = (payload.get("station_name") or "report").replace(" ", "_").replace("/", "-")
    filename = f"laporan_gangguan_{station_slug}_{analysis_id[:8]}.pdf"

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )
