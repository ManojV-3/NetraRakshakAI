"""Downloadable bilingual (English / Kannada) PDF screening report generator for NetraRakshak AI."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.netrarakshak.config import AI_SCREENING_DISCLAIMER
from src.netrarakshak.explainability import GRADCAM_LIMITATIONS_NOTE
from src.netrarakshak.quality_assessment import summarize_quality_assistant
from src.netrarakshak.web.kannada_pdf_renderer import (
    render_bilateral_kannada_pdf,
    render_single_screening_kannada_pdf,
)
from src.netrarakshak.web.pdf_translations import get_pdf_text, localize_pdf_value

_FONTS_REGISTERED: dict[str, tuple[str, str]] = {}


def _resolve_pdf_fonts(language: str) -> tuple[str, str]:
    """Return (regular_font, bold_font) supporting Unicode Kannada when language='kn'."""
    norm = "kn" if str(language or "").strip().lower().startswith("kn") else "en"
    if norm != "kn":
        return ("Helvetica", "Helvetica-Bold")
    if "kn" in _FONTS_REGISTERED:
        return _FONTS_REGISTERED["kn"]

    bundled_dir = Path(__file__).resolve().parent / "static" / "fonts"
    noto_reg = bundled_dir / "NotoSansKannada-Regular.ttf"
    noto_bold = bundled_dir / "NotoSansKannada-Bold.ttf"
    win_nirmala = Path(r"C:\Windows\Fonts\Nirmala.ttc")

    try:
        if noto_reg.exists():
            pdfmetrics.registerFont(TTFont("NotoSansKannada", str(noto_reg)))
            bold_name = "NotoSansKannada-Bold" if noto_bold.exists() else "NotoSansKannada"
            if noto_bold.exists():
                pdfmetrics.registerFont(TTFont("NotoSansKannada-Bold", str(noto_bold)))
            pdfmetrics.registerFontFamily(
                "NotoSansKannada",
                normal="NotoSansKannada",
                bold=bold_name,
                italic="NotoSansKannada",
                boldItalic=bold_name,
            )
            _FONTS_REGISTERED["kn"] = ("NotoSansKannada", bold_name)
            return _FONTS_REGISTERED["kn"]

        if win_nirmala.exists():
            pdfmetrics.registerFont(TTFont("NirmalaUI", str(win_nirmala), subfontIndex=0))
            pdfmetrics.registerFont(TTFont("NirmalaUI-Bold", str(win_nirmala), subfontIndex=1))
            pdfmetrics.registerFontFamily(
                "NirmalaUI",
                normal="NirmalaUI",
                bold="NirmalaUI-Bold",
                italic="NirmalaUI",
                boldItalic="NirmalaUI-Bold",
            )
            _FONTS_REGISTERED["kn"] = ("NirmalaUI", "NirmalaUI-Bold")
            return _FONTS_REGISTERED["kn"]
    except Exception:
        pass

    return ("Helvetica", "Helvetica-Bold")


def _prepare_preview_image_buffer(image_bytes: bytes | None) -> io.BytesIO | None:
    """Decode uploaded image bytes transiently and render a crisp 256x256 PNG buffer."""
    if not image_bytes:
        return None
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return None
    resized = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".png", resized)
    if not ok:
        return None
    return io.BytesIO(encoded.tobytes())


def _decode_data_url_bytes(data_url: str | None) -> bytes | None:
    """Decode a base64 PNG/JPEG data URL safely into raw bytes."""
    if not isinstance(data_url, str) or "," not in data_url:
        return None
    try:
        _, b64_part = data_url.split(",", 1)
        return base64.b64decode(b64_part, validate=True)
    except Exception:
        return None


def _decode_data_url_preview(data_url: str | None) -> io.BytesIO | None:
    """Decode a base64 PNG/JPEG data URL safely into a 256x256 PNG buffer for PDF."""
    raw = _decode_data_url_bytes(data_url)
    return _prepare_preview_image_buffer(raw) if raw else None


def _build_pdf_styles(language: str, prefix: str = "NR") -> dict[str, Any]:
    """Construct consistent ReportLab ParagraphStyles using fonts matching the requested language."""
    font_reg, font_bold = _resolve_pdf_fonts(language)
    base = getSampleStyleSheet()
    return {
        "font_reg": font_reg,
        "font_bold": font_bold,
        "title": ParagraphStyle(
            f"{prefix}Title",
            parent=base["Heading1"],
            fontName=font_bold,
            fontSize=17,
            leading=22,
            textColor=colors.HexColor("#0f3d5e"),
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            f"{prefix}Subtitle",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#475569"),
            spaceAfter=9,
        ),
        "section": ParagraphStyle(
            f"{prefix}Section",
            parent=base["Heading2"],
            fontName=font_bold,
            fontSize=11.5,
            leading=15,
            textColor=colors.HexColor("#0f3d5e"),
            spaceBefore=9,
            spaceAfter=5,
        ),
        "warning": ParagraphStyle(
            f"{prefix}Warning",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=9.0,
            leading=13,
            textColor=colors.HexColor("#7f1d1d"),
        ),
        "body": ParagraphStyle(
            f"{prefix}Body",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=8.8,
            leading=12.5,
            textColor=colors.HexColor("#1e293b"),
        ),
        "cell_label": ParagraphStyle(
            f"{prefix}CellLabel",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=8.6,
            leading=11.8,
            textColor=colors.HexColor("#0f172a"),
        ),
        "cell_val": ParagraphStyle(
            f"{prefix}CellVal",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=8.6,
            leading=11.8,
            textColor=colors.HexColor("#0f172a"),
        ),
        "cell_header": ParagraphStyle(
            f"{prefix}CellHeader",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=8.6,
            leading=11.8,
            textColor=colors.white,
        ),
    }


def _kv_table(
    rows: list[tuple[str, Any]],
    col_widths: list[float],
    st: dict[str, Any],
    font_size: float = 8.8,
) -> Table:
    """Render a wrapped two-column key-value table with localized Unicode font safety."""
    table_data = [
        [
            Paragraph(xml_escape(str(k)), st["cell_label"]),
            Paragraph(xml_escape(str(v)), st["cell_val"]),
        ]
        for k, v in rows
    ]
    tbl = Table(table_data, colWidths=col_widths)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, 0), (0, -1), st["font_bold"]),
                ("FONTNAME", (1, 0), (1, -1), st["font_reg"]),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def build_screening_pdf(
    prediction: dict[str, Any],
    image_bytes: bytes | None = None,
    language: str = "en",
) -> bytes:
    """Render an in-memory PDF screening report without retaining user images."""
    lang = "kn" if str(language or "").strip().lower().startswith("kn") else "en"
    if lang == "kn":
        explainability = prediction.get("explainability") or {}
        vis = explainability.get("visualizations") or {}
        raw_bytes = image_bytes or _decode_data_url_bytes(vis.get("original_image"))
        overlay_bytes = _decode_data_url_bytes(vis.get("overlay"))
        return render_single_screening_kannada_pdf(
            prediction,
            raw_preview_buf=_prepare_preview_image_buffer(raw_bytes),
            overlay_preview_buf=_prepare_preview_image_buffer(overlay_bytes),
            ai_disclaimer=str(prediction.get("disclaimer", AI_SCREENING_DISCLAIMER)),
        )
    st = _build_pdf_styles(lang, prefix="NR")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=get_pdf_text(lang, "doc_title_single"),
    )

    story: list[Any] = []
    story.append(Paragraph(xml_escape(get_pdf_text(lang, "title_single")), st["title"]))
    story.append(Paragraph(xml_escape(get_pdf_text(lang, "subtitle_single")), st["subtitle"]))

    disclaimer_text = str(prediction.get("disclaimer", AI_SCREENING_DISCLAIMER))
    if lang == "kn":
        disclaimer_text = f"{get_pdf_text(lang, 'single_limit_1')} ({disclaimer_text})"
    banner_table = Table(
        [[Paragraph(f"<b>{xml_escape(get_pdf_text(lang, 'important_notice'))}</b> {xml_escape(disclaimer_text)}", st["warning"])]],
        colWidths=[174 * mm],
    )
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#dc2626")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(banner_table)
    story.append(Spacer(1, 8))

    model_info = prediction.get("model_info", {})
    dr_scr = prediction.get("dr_screening") or {}
    conf_analysis = prediction.get("confidence_analysis") or {}
    cal_info = conf_analysis.get("calibration_info") or {}
    reliability = prediction.get("reliability_assessment") or {}
    explainability = prediction.get("explainability") or {}
    vis = explainability.get("visualizations") or {}

    cal_label = (
        get_pdf_text(lang, "cal_yes", temp=f"{float(cal_info.get('temperature', 1.0)):.4f}")
        if cal_info.get("calibrated")
        else get_pdf_text(lang, "cal_no")
    )
    meta_rows = [
        (get_pdf_text(lang, "pred_ref"), str(prediction.get("prediction_id", "N/A"))),
        (get_pdf_text(lang, "analysis_time"), str(prediction.get("timestamp_utc", "N/A"))),
        (get_pdf_text(lang, "binary_outcome"), localize_pdf_value(lang, dr_scr.get("status", "N/A"))),
        (
            get_pdf_text(lang, "binary_score"),
            (
                f"{float(dr_scr.get('binary_dr_percentage', 0.0)):.2f}% "
                f"(5-Class P(1..4) = {float(dr_scr.get('multiclass_dr_percentage', 0.0)):.2f}%)"
                if dr_scr
                else "N/A"
            ),
        ),
        (
            get_pdf_text(lang, "pred_grade"),
            f"Class {prediction.get('predicted_class')} — {localize_pdf_value(lang, prediction.get('predicted_label'))}",
        ),
        (get_pdf_text(lang, "raw_top_score"), f"{float(prediction.get('confidence_percentage', 0.0)):.2f}%"),
        (get_pdf_text(lang, "cal_status"), cal_label),
        (
            get_pdf_text(lang, "model_ckpt"),
            f"{model_info.get('architecture', 'EfficientNet-B0')} "
            f"[{model_info.get('checkpoint_key', 'baseline')}] · "
            f"{'x'.join(str(x) for x in model_info.get('input_size', [224, 224]))} px",
        ),
        (get_pdf_text(lang, "exec_device"), str(model_info.get("device", "N/A"))),
    ]
    story.append(Paragraph(xml_escape(get_pdf_text(lang, "section_summary")), st["section"]))
    story.append(_kv_table(meta_rows, [56 * mm, 118 * mm], st, font_size=9.0))

    raw_bytes = image_bytes or _decode_data_url_bytes(vis.get("original_image"))
    overlay_bytes = _decode_data_url_bytes(vis.get("overlay"))
    preview_buf = _prepare_preview_image_buffer(raw_bytes)
    overlay_buf = _prepare_preview_image_buffer(overlay_bytes)

    if preview_buf is not None or overlay_buf is not None:
        story.append(Paragraph(xml_escape(get_pdf_text(lang, "section_xai")), st["section"]))
        img_cells: list[Any] = []
        cap_cells: list[Any] = []
        col_widths: list[float] = []
        if preview_buf is not None:
            img_cells.append(RLImage(preview_buf, width=54 * mm, height=54 * mm))
            cap_cells.append(Paragraph(f"<b>{xml_escape(get_pdf_text(lang, 'orig_uploaded'))}</b>", st["body"]))
            col_widths.append(87 * mm)
        if overlay_buf is not None:
            img_cells.append(RLImage(overlay_buf, width=54 * mm, height=54 * mm))
            cap_cells.append(
                Paragraph(
                    f"<b>{xml_escape(get_pdf_text(lang, 'gradcam_overlay'))}</b> ({xml_escape(str(explainability.get('target_layer', 'features[-1]')))})",
                    st["body"],
                )
            )
            col_widths.append(87 * mm)
        if len(col_widths) == 1:
            col_widths = [174 * mm]
        img_table = Table([img_cells, cap_cells], colWidths=col_widths)
        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f8fafc")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(img_table)
        story.append(Spacer(1, 4))
        lim_text = (
            get_pdf_text(lang, "single_limit_3")
            if lang == "kn"
            else str(explainability.get("limitations_note", GRADCAM_LIMITATIONS_NOTE))
        )
        story.append(Paragraph(f"<i>{xml_escape(lim_text)}</i>", st["body"]))

    if conf_analysis or reliability:
        story.append(Paragraph(xml_escape(get_pdf_text(lang, "section_rel")), st["section"]))
        rel_rows = [
            (get_pdf_text(lang, "rel_class"), localize_pdf_value(lang, reliability.get("status", "N/A"))),
            (get_pdf_text(lang, "conf_cat"), localize_pdf_value(lang, conf_analysis.get("confidence_category", "N/A"))),
            (get_pdf_text(lang, "uncert_ind"), localize_pdf_value(lang, conf_analysis.get("uncertainty_level", "N/A"))),
            (
                get_pdf_text(lang, "top_cal_score"),
                f"{float(conf_analysis.get('max_score', prediction.get('confidence', 0.0))) * 100.0:.2f}%",
            ),
            (
                get_pdf_text(lang, "top_two_margin"),
                f"{float(conf_analysis.get('top_two_margin', 0.0)) * 100.0:.2f}%",
            ),
            (
                get_pdf_text(lang, "entropy_lbl"),
                f"{float(conf_analysis.get('shannon_entropy', 0.0)):.4f} "
                f"(norm: {float(conf_analysis.get('normalized_entropy', 0.0)):.4f})",
            ),
            (get_pdf_text(lang, "rel_rationale"), "; ".join(reliability.get("reasons", [])) or "N/A"),
            (
                get_pdf_text(lang, "rec_action"),
                str(reliability.get("recommended_action") or get_pdf_text(lang, "default_action")),
            ),
        ]
        story.append(_kv_table(rel_rows, [56 * mm, 118 * mm], st, font_size=8.8))

    story.append(Paragraph(xml_escape(get_pdf_text(lang, "section_scores")), st["section"]))
    score_rows: list[list[Any]] = [
        [
            Paragraph(xml_escape(get_pdf_text(lang, "col_class")), st["cell_header"]),
            Paragraph(xml_escape(get_pdf_text(lang, "col_category")), st["cell_header"]),
            Paragraph(xml_escape(get_pdf_text(lang, "col_raw")), st["cell_header"]),
            Paragraph(xml_escape(get_pdf_text(lang, "col_cal")), st["cell_header"]),
        ]
    ]
    for item in prediction.get("class_scores", []):
        cal_pct = item.get("calibrated_percentage", item.get("percentage", 0.0))
        score_rows.append(
            [
                str(item.get("class_id")),
                Paragraph(xml_escape(localize_pdf_value(lang, item.get("label"))), st["cell_val"]),
                f"{float(item.get('percentage', 0.0)):.2f}%",
                f"{float(cal_pct):.2f}%",
            ]
        )
    score_table = Table(score_rows, colWidths=[18 * mm, 76 * mm, 40 * mm, 40 * mm])
    score_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f3d5e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), st["font_bold"]),
                ("FONTNAME", (0, 1), (-1, -1), st["font_reg"]),
                ("FONTSIZE", (0, 0), (-1, -1), 9.0),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(score_table)

    qa = prediction.get("quality_assessment")
    if isinstance(qa, dict) and isinstance(qa.get("measurements"), dict):
        story.append(Paragraph(xml_escape(get_pdf_text(lang, "section_qa")), st["section"]))
        meas = qa["measurements"]
        blur = meas.get("blur", {})
        bright = meas.get("brightness", {})
        contrast = meas.get("contrast", {})
        fov = meas.get("field_of_view", {})
        dims = meas.get("dimensions", {})
        qa_rows = [
            (
                get_pdf_text(lang, "qa_overall"),
                f"{localize_pdf_value(lang, qa.get('status', 'N/A'))} ({qa.get('processing_time_ms', 0)} ms)",
            ),
            (get_pdf_text(lang, "qa_blur"), f"{blur.get('label', 'N/A')} (Laplacian var={blur.get('laplacian_variance', 'N/A')})"),
            (get_pdf_text(lang, "qa_bright"), f"{bright.get('label', 'N/A')} (ROI mean={bright.get('mean_brightness', 'N/A')})"),
            (get_pdf_text(lang, "qa_contrast"), f"{contrast.get('label', 'N/A')} (std={contrast.get('grayscale_std', 'N/A')})"),
            (get_pdf_text(lang, "qa_fov"), f"{fov.get('label', 'N/A')} (black border={fov.get('black_border_pct', 'N/A')}%)"),
            (get_pdf_text(lang, "qa_dims"), f"{dims.get('width', '?')} x {dims.get('height', '?')} px ({dims.get('channels', '?')} ch)"),
        ]
        story.append(_kv_table(qa_rows, [56 * mm, 118 * mm], st, font_size=8.8))
        story.append(Spacer(1, 4))
        qa_note = get_pdf_text(lang, "qa_default_note") if lang == "kn" else str(qa.get("disclaimer", get_pdf_text("en", "qa_default_note")))
        story.append(
            Paragraph(
                f"<i>{xml_escape(get_pdf_text(lang, 'qa_note_prefix'))} {xml_escape(qa_note)}</i>",
                st["body"],
            )
        )

    story.append(Paragraph(xml_escape(get_pdf_text(lang, "section_limits_single")), st["section"]))
    for key in ("single_limit_1", "single_limit_2", "single_limit_3", "single_limit_4", "single_limit_5"):
        story.append(Paragraph(xml_escape(get_pdf_text(lang, key)), st["body"]))
        story.append(Spacer(1, 2))

    doc.build(story)
    return buffer.getvalue()


def _append_eye_section_to_story(
    story: list[Any],
    eye_heading: str,
    eye_payload: dict[str, Any],
    eye_image_bytes: bytes | None,
    st: dict[str, Any],
    language: str = "en",
) -> None:
    """Append an independent Left Eye (OS) or Right Eye (OD) report section."""
    lang = "kn" if str(language or "").strip().lower().startswith("kn") else "en"
    story.append(Paragraph(xml_escape(eye_heading), st["section"]))
    status = str(eye_payload.get("status", "NOT_PROVIDED"))
    if not eye_payload.get("provided", False) or status == "NOT_PROVIDED":
        not_prov_tbl = Table(
            [
                [
                    Paragraph(
                        f"<b>{xml_escape(get_pdf_text(lang, 'status_not_provided'))}</b> — {xml_escape(get_pdf_text(lang, 'not_provided_desc'))}",
                        st["body"],
                    )
                ]
            ],
            colWidths=[174 * mm],
        )
        not_prov_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#94a3b8")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(not_prov_tbl)
        story.append(Spacer(1, 6))
        return

    if status == "FAILED":
        err_msg = str(eye_payload.get("error", "Image failed validation or inference."))
        fail_tbl = Table(
            [
                [
                    Paragraph(
                        f"<b>{xml_escape(get_pdf_text(lang, 'status_failed'))}</b> — {xml_escape(err_msg)}",
                        st["warning"],
                    )
                ]
            ],
            colWidths=[174 * mm],
        )
        fail_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#dc2626")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(fail_tbl)
        story.append(Spacer(1, 6))
        return

    res = eye_payload.get("result") or {}
    dr_scr = res.get("dr_screening") or {}
    conf = res.get("confidence_analysis") or {}
    cal = conf.get("calibration_info") or {}
    rel = res.get("reliability_assessment") or {}
    qa = res.get("quality_assessment") or {}
    xai = res.get("explainability") or {}
    vis = xai.get("visualizations") or {}

    raw_bytes = eye_image_bytes or _decode_data_url_bytes(vis.get("original_image"))
    overlay_bytes = _decode_data_url_bytes(vis.get("overlay"))
    orig_buf = _prepare_preview_image_buffer(raw_bytes)
    cam_buf = _prepare_preview_image_buffer(overlay_bytes)

    if orig_buf is not None or cam_buf is not None:
        img_cells: list[Any] = []
        cap_cells: list[Any] = []
        col_widths: list[float] = []
        if orig_buf is not None:
            img_cells.append(RLImage(orig_buf, width=48 * mm, height=48 * mm))
            cap_cells.append(
                Paragraph(f"<b>{xml_escape(eye_heading)} — {xml_escape(get_pdf_text(lang, 'orig_suffix'))}</b>", st["body"])
            )
            col_widths.append(87 * mm)
        if cam_buf is not None:
            img_cells.append(RLImage(cam_buf, width=48 * mm, height=48 * mm))
            cap_cells.append(
                Paragraph(f"<b>{xml_escape(eye_heading)} — {xml_escape(get_pdf_text(lang, 'gradcam_suffix'))}</b>", st["body"])
            )
            col_widths.append(87 * mm)
        if len(col_widths) == 1:
            col_widths = [174 * mm]
        img_tbl = Table([img_cells, cap_cells], colWidths=col_widths)
        img_tbl.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f8fafc")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(img_tbl)
        story.append(Spacer(1, 5))

    cal_text = (
        get_pdf_text(lang, "cal_short_yes", temp=f"{float(cal.get('temperature', 1.0)):.4f}")
        if cal.get("calibrated")
        else get_pdf_text(lang, "cal_short_no")
    )
    issues_txt = "; ".join(qa.get("detected_issues") or []) or get_pdf_text(lang, "none_detected")
    summary_rows = [
        (get_pdf_text(lang, "eye_outcome"), localize_pdf_value(lang, dr_scr.get("status", "N/A"))),
        (
            get_pdf_text(lang, "eye_binary_nodr"),
            f"DR: {float(dr_scr.get('binary_dr_percentage', 0.0)):.2f}% (5-cls P(1..4): {float(dr_scr.get('multiclass_dr_percentage', 0.0)):.2f}%) · No DR: {float(res.get('no_dr_percentage', 0.0)):.2f}%",
        ),
        (
            get_pdf_text(lang, "eye_grade"),
            f"Class {res.get('predicted_class')} — {localize_pdf_value(lang, res.get('predicted_label'))} ({float(res.get('confidence_percentage', 0.0)):.2f}%)",
        ),
        (
            get_pdf_text(lang, "eye_conf_unc"),
            f"{localize_pdf_value(lang, conf.get('confidence_category', 'N/A'))} · {localize_pdf_value(lang, conf.get('uncertainty_level', 'N/A'))} · Entropy={float(conf.get('normalized_entropy', 0.0)):.3f}",
        ),
        (get_pdf_text(lang, "cal_status"), cal_text),
        (
            get_pdf_text(lang, "eye_qa"),
            f"{localize_pdf_value(lang, qa.get('status', 'N/A'))} · {issues_txt}",
        ),
        (
            get_pdf_text(lang, "eye_rel"),
            f"{localize_pdf_value(lang, rel.get('status', 'N/A'))} — {'; '.join(rel.get('reasons') or [])}",
        ),
    ]
    story.append(_kv_table(summary_rows, [52 * mm, 122 * mm], st, font_size=8.6))
    story.append(Spacer(1, 5))

    score_rows: list[list[Any]] = [
        [
            Paragraph(xml_escape(get_pdf_text(lang, "col_class")), st["cell_header"]),
            Paragraph(xml_escape(get_pdf_text(lang, "col_category")), st["cell_header"]),
            Paragraph(xml_escape(get_pdf_text(lang, "col_raw")), st["cell_header"]),
            Paragraph(xml_escape(get_pdf_text(lang, "col_cal_short")), st["cell_header"]),
        ]
    ]
    for item in res.get("class_scores", []):
        cal_pct = item.get("calibrated_percentage", item.get("percentage", 0.0))
        score_rows.append(
            [
                str(item.get("class_id")),
                Paragraph(xml_escape(localize_pdf_value(lang, item.get("label"))), st["cell_val"]),
                f"{float(item.get('percentage', 0.0)):.2f}%",
                f"{float(cal_pct):.2f}%",
            ]
        )
    stbl = Table(score_rows, colWidths=[18 * mm, 76 * mm, 40 * mm, 40 * mm])
    stbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f3d5e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), st["font_bold"]),
                ("FONTNAME", (0, 1), (-1, -1), st["font_reg"]),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(stbl)
    story.append(Spacer(1, 5))

    qa_asst = qa.get("assistant") or summarize_quality_assistant(qa)
    qa_params = qa_asst.get("parameters") or []
    if qa_params:
        story.append(
            Paragraph(
                f"<b>{xml_escape(get_pdf_text(lang, 'qa_table_heading', eye_heading=eye_heading, status=localize_pdf_value(lang, qa.get('status', 'N/A'))))}</b>",
                st["body"],
            )
        )
        story.append(Spacer(1, 2))
        qa_rows: list[list[Any]] = [
            [
                Paragraph(xml_escape(get_pdf_text(lang, "qa_col_param")), st["cell_header"]),
                Paragraph(xml_escape(get_pdf_text(lang, "qa_col_status")), st["cell_header"]),
                Paragraph(xml_escape(get_pdf_text(lang, "qa_col_detail")), st["cell_header"]),
            ]
        ]
        for p in qa_params:
            det_text = "; ".join(p.get("explanations") or []) or str(p.get("detail") or p.get("status_label") or "")
            qa_rows.append(
                [
                    Paragraph(f"<b>{xml_escape(localize_pdf_value(lang, p.get('parameter', '')))}</b>", st["body"]),
                    Paragraph(xml_escape(localize_pdf_value(lang, p.get("status_label", p.get("status", "N/A")))), st["body"]),
                    Paragraph(xml_escape(det_text), st["body"]),
                ]
            )
        q_tbl = Table(qa_rows, colWidths=[40 * mm, 28 * mm, 106 * mm])
        q_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), st["font_bold"]),
                    ("FONTNAME", (0, 1), (-1, -1), st["font_reg"]),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ]
            )
        )
        story.append(q_tbl)

        actions = qa_asst.get("retake_suggestions") or qa.get("recommendations") or []
        if actions:
            story.append(Spacer(1, 3))
            story.append(
                Paragraph(
                    f"<b>{xml_escape(get_pdf_text(lang, 'qa_suggested_actions'))}</b> {xml_escape('; '.join(actions))}",
                    st["body"],
                )
            )
        story.append(Spacer(1, 2))
        story.append(Paragraph(f"<i>{xml_escape(get_pdf_text(lang, 'qa_non_clinical_note'))}</i>", st["body"]))

    story.append(Spacer(1, 6))


def build_bilateral_screening_pdf(
    bilateral: dict[str, Any],
    left_image_bytes: bytes | None = None,
    right_image_bytes: bytes | None = None,
    language: str = "en",
) -> bytes:
    """Render an A4 bilateral retinal screening report covering Left (OS) and Right (OD) eyes independently."""
    lang = "kn" if str(language or "").strip().lower().startswith("kn") else "en"
    if lang == "kn":
        left_res = (bilateral.get("left_eye") or {}).get("result") or {}
        right_res = (bilateral.get("right_eye") or {}).get("result") or {}
        l_vis = ((left_res.get("explainability") or {}).get("visualizations")) or {}
        r_vis = ((right_res.get("explainability") or {}).get("visualizations")) or {}
        l_raw = left_image_bytes or _decode_data_url_bytes(l_vis.get("original_image"))
        l_ov = _decode_data_url_bytes(l_vis.get("overlay"))
        r_raw = right_image_bytes or _decode_data_url_bytes(r_vis.get("original_image"))
        r_ov = _decode_data_url_bytes(r_vis.get("overlay"))
        return render_bilateral_kannada_pdf(
            bilateral,
            left_raw_buf=_prepare_preview_image_buffer(l_raw),
            left_overlay_buf=_prepare_preview_image_buffer(l_ov),
            right_raw_buf=_prepare_preview_image_buffer(r_raw),
            right_overlay_buf=_prepare_preview_image_buffer(r_ov),
        )
    st = _build_pdf_styles(lang, prefix="NRB")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=get_pdf_text(lang, "doc_title_bilateral"),
    )

    story: list[Any] = []
    story.append(Paragraph(xml_escape(get_pdf_text(lang, "title_bilateral")), st["title"]))
    story.append(Paragraph(xml_escape(get_pdf_text(lang, "subtitle_bilateral")), st["subtitle"]))

    disclaimer_text = str(bilateral.get("disclaimer", AI_SCREENING_DISCLAIMER))
    if lang == "kn":
        disclaimer_text = f"{get_pdf_text(lang, 'bi_limit_1')} ({disclaimer_text})"
    banner_table = Table(
        [[Paragraph(f"<b>{xml_escape(get_pdf_text(lang, 'important_notice'))}</b> {xml_escape(disclaimer_text)}", st["warning"])]],
        colWidths=[174 * mm],
    )
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#dc2626")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(banner_table)
    story.append(Spacer(1, 6))

    pinfo = bilateral.get("patient_info") or {}
    patient_rows: list[tuple[str, Any]] = [
        (get_pdf_text(lang, "screening_ref"), str(bilateral.get("screening_id", "N/A"))),
        (get_pdf_text(lang, "record_id"), str(pinfo.get("patient_id") or get_pdf_text(lang, "not_specified"))),
        (get_pdf_text(lang, "patient_name"), str(pinfo.get("patient_name") or get_pdf_text(lang, "not_provided_val"))),
        (get_pdf_text(lang, "age_gender"), f"{pinfo.get('age') or '—'} / {pinfo.get('gender') or '—'}"),
        (get_pdf_text(lang, "screening_date"), str(pinfo.get("screening_date") or "N/A")),
        (get_pdf_text(lang, "camera_model"), str(pinfo.get("camera_model") or get_pdf_text(lang, "unspecified"))),
        (get_pdf_text(lang, "overall_status"), localize_pdf_value(lang, bilateral.get("overall_status") or "N/A")),
        (get_pdf_text(lang, "clinical_notes"), str(pinfo.get("notes") or get_pdf_text(lang, "none_val"))),
    ]
    op_rev = bilateral.get("operator_review")
    if isinstance(op_rev, dict) and op_rev.get("outcome"):
        patient_rows.append(
            (
                get_pdf_text(lang, "operator_review"),
                f"{op_rev.get('outcome')} (Operator: {op_rev.get('operator_id') or get_pdf_text(lang, 'not_specified')} · {op_rev.get('review_notes') or get_pdf_text(lang, 'none_val')})",
            )
        )
    story.append(Paragraph(xml_escape(get_pdf_text(lang, "section_patient")), st["section"]))
    story.append(_kv_table(patient_rows, [52 * mm, 122 * mm], st, font_size=8.8))

    comp_rows = bilateral.get("comparison") or []
    if comp_rows:
        story.append(Paragraph(xml_escape(get_pdf_text(lang, "section_comparison")), st["section"]))
        ctbl_data: list[list[Any]] = [
            [
                Paragraph(xml_escape(get_pdf_text(lang, "col_param")), st["cell_header"]),
                Paragraph(xml_escape(get_pdf_text(lang, "col_left_eye")), st["cell_header"]),
                Paragraph(xml_escape(get_pdf_text(lang, "col_right_eye")), st["cell_header"]),
            ]
        ]
        for r in comp_rows:
            ctbl_data.append(
                [
                    Paragraph(f"<b>{xml_escape(localize_pdf_value(lang, r.get('parameter', '')))}</b>", st["body"]),
                    Paragraph(xml_escape(localize_pdf_value(lang, r.get("left_eye", "Not Provided"))), st["body"]),
                    Paragraph(xml_escape(localize_pdf_value(lang, r.get("right_eye", "Not Provided"))), st["body"]),
                ]
            )
        ctbl = Table(ctbl_data, colWidths=[44 * mm, 65 * mm, 65 * mm])
        ctbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f3d5e")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), st["font_bold"]),
                    ("FONTNAME", (0, 1), (-1, -1), st["font_reg"]),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(ctbl)

    _append_eye_section_to_story(
        story,
        get_pdf_text(lang, "left_eye_heading"),
        bilateral.get("left_eye") or {},
        left_image_bytes,
        st,
        language=lang,
    )
    _append_eye_section_to_story(
        story,
        get_pdf_text(lang, "right_eye_heading"),
        bilateral.get("right_eye") or {},
        right_image_bytes,
        st,
        language=lang,
    )

    story.append(Paragraph(xml_escape(get_pdf_text(lang, "section_limits_bilateral")), st["section"]))
    lim_notes = [
        get_pdf_text(lang, "bi_limit_1"),
        get_pdf_text(lang, "bi_limit_2"),
        get_pdf_text(lang, "single_limit_3") if lang == "kn" else f"3. {GRADCAM_LIMITATIONS_NOTE}",
        get_pdf_text(lang, "bi_limit_4"),
    ]
    for ln in lim_notes:
        story.append(Paragraph(xml_escape(ln), st["body"]))
        story.append(Spacer(1, 2))

    doc.build(story)
    return buffer.getvalue()
