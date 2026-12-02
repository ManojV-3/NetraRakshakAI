"""Shaped Kannada (ಕನ್ನಡ) PDF renderer using fpdf2 + uharfbuzz and bundled Noto Sans Kannada fonts."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from fpdf import FPDF

from src.netrarakshak.explainability import GRADCAM_LIMITATIONS_NOTE
from src.netrarakshak.quality_assessment import summarize_quality_assistant
from src.netrarakshak.web.pdf_translations import get_pdf_text, localize_pdf_value

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_ASSETS_FONTS_DIR = _PROJECT_ROOT / "assets" / "fonts"
_STATIC_FONTS_DIR = Path(__file__).resolve().parent / "static" / "fonts"

_CMAP_BFCHAR_RE = re.compile(r"(\d+)\s+beginbfchar\s*(.*?)\s*endbfchar", re.DOTALL)
_CMAP_BFRANGE_RE = re.compile(r"(\d+)\s+beginbfrange\s*(.*?)\s*endbfrange", re.DOTALL)
_CMAP_ENTRY_RE = re.compile(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>")


def _resolve_bundled_fonts() -> tuple[Path, Path, Path | None, Path | None]:
    """Locate bundled NotoSansKannada and NotoSans TTF files."""
    kn_reg = _ASSETS_FONTS_DIR / "NotoSansKannada-Regular.ttf"
    if not kn_reg.exists():
        kn_reg = _STATIC_FONTS_DIR / "NotoSansKannada-Regular.ttf"
    kn_bold = _ASSETS_FONTS_DIR / "NotoSansKannada-Bold.ttf"
    if not kn_bold.exists():
        kn_bold = _STATIC_FONTS_DIR / "NotoSansKannada-Bold.ttf"
    if not kn_reg.exists():
        raise FileNotFoundError("Bundled NotoSansKannada-Regular.ttf not found in assets/fonts or static/fonts.")
    if not kn_bold.exists():
        kn_bold = kn_reg

    lat_reg = _ASSETS_FONTS_DIR / "NotoSans-Regular.ttf"
    lat_bold = _ASSETS_FONTS_DIR / "NotoSans-Bold.ttf"
    return (
        kn_reg,
        kn_bold,
        lat_reg if lat_reg.exists() else None,
        lat_bold if lat_bold.exists() else (lat_reg if lat_reg.exists() else None),
    )


def _patch_tounicode_cmap(raw_pdf: bytes) -> bytes:
    """Fill omitted multi-glyph HarfBuzz cluster CIDs with <FEFF> so PDF viewers extract clean Kannada text."""
    doc = fitz.open(stream=raw_pdf, filetype="pdf")
    try:
        modified = False
        for xref in range(1, doc.xref_length()):
            if not doc.xref_is_stream(xref):
                continue
            stream_bytes = doc.xref_stream(xref)
            if not stream_bytes or b"begincmap" not in stream_bytes or b"beginbfchar" not in stream_bytes:
                continue
            text = stream_bytes.decode("latin1", errors="ignore")
            mapped_cids: set[int] = set()
            existing_pairs: list[tuple[int, str]] = []

            for _, body in _CMAP_BFCHAR_RE.findall(text):
                for cid_hex, uni_hex in _CMAP_ENTRY_RE.findall(body):
                    cid = int(cid_hex, 16)
                    mapped_cids.add(cid)
                    existing_pairs.append((cid, uni_hex.upper()))

            for _, body in _CMAP_BFRANGE_RE.findall(text):
                for s_hex, e_hex in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", body):
                    for cid in range(int(s_hex, 16), int(e_hex, 16) + 1):
                        mapped_cids.add(cid)

            if not existing_pairs:
                continue

            max_cid = max(mapped_cids)
            added = False
            for cid in range(1, max_cid + 1):
                if cid not in mapped_cids:
                    existing_pairs.append((cid, "FEFF"))
                    added = True
            if not added:
                continue

            existing_pairs.sort(key=lambda item: item[0])
            blocks: list[str] = []
            for start in range(0, len(existing_pairs), 90):
                chunk = existing_pairs[start : start + 90]
                lines = [f"<{cid:04x}> <{uni}>" for cid, uni in chunk]
                blocks.append(f"{len(chunk)} beginbfchar\n" + "\n".join(lines) + "\nendbfchar")

            new_text = _CMAP_BFCHAR_RE.sub("", text)
            new_text = new_text.replace("endcmap", "\n".join(blocks) + "\nendcmap", 1)
            doc.update_stream(xref, new_text.encode("latin1"))
            modified = True

        return doc.tobytes(deflate=True) if modified else raw_pdf
    finally:
        doc.close()


class _KannadaReportPDF(FPDF):
    """Configured A4 FPDF document using bundled NotoSansKannada + uharfbuzz shaping."""

    def __init__(self, doc_title: str) -> None:
        super().__init__(format="A4", unit="mm")
        self.set_margins(18, 16, 18)
        self.set_auto_page_break(auto=True, margin=16)
        self.set_title(doc_title)

        kn_reg, kn_bold, lat_reg, lat_bold = _resolve_bundled_fonts()
        self.add_font("NotoKannada", style="", fname=str(kn_reg))
        self.add_font("NotoKannada", style="B", fname=str(kn_bold))
        if lat_reg is not None:
            self.add_font("NotoLatin", style="", fname=str(lat_reg))
            self.add_font("NotoLatin", style="B", fname=str(lat_bold or lat_reg))
            self.set_fallback_fonts(["NotoLatin"])

        self.set_text_shaping(use_shaping_engine=True, script="knda", language="kan")
        self.add_page()

    @property
    def content_width(self) -> float:
        return self.w - self.l_margin - self.r_margin

    def ensure_space(self, needed_h: float) -> None:
        if self.get_y() + needed_h > self.page_break_trigger:
            self.add_page()

    def draw_header(self, title: str, subtitle: str) -> None:
        self.set_x(self.l_margin)
        self.set_font("NotoKannada", style="B", size=15)
        self.set_text_color(15, 61, 94)
        self.multi_cell(self.content_width, 7.5, title, new_x="LMARGIN", new_y="NEXT")
        self.set_x(self.l_margin)
        self.set_font("NotoKannada", style="", size=9.2)
        self.set_text_color(71, 85, 105)
        self.multi_cell(self.content_width, 5.2, subtitle, new_x="LMARGIN", new_y="NEXT")
        self.ln(2.5)

    def draw_section(self, heading: str) -> None:
        self.ensure_space(16)
        self.ln(2.5)
        self.set_x(self.l_margin)
        self.set_font("NotoKannada", style="B", size=11)
        self.set_text_color(15, 61, 94)
        self.multi_cell(self.content_width, 6.2, heading, new_x="LMARGIN", new_y="NEXT")
        self.ln(1.2)

    def draw_callout_box(
        self,
        text: str,
        *,
        bg: tuple[int, int, int] = (254, 242, 242),
        border: tuple[int, int, int] = (220, 38, 38),
        fg: tuple[int, int, int] = (127, 29, 29),
        font_size: float = 8.8,
        bold: bool = False,
    ) -> None:
        self.set_font("NotoKannada", style="B" if bold else "", size=font_size)
        pad_x, pad_y, line_h = 3.2, 2.6, 4.9
        lines = self.multi_cell(self.content_width - 2 * pad_x, line_h, text, dry_run=True, output="LINES")
        box_h = max(1, len(lines)) * line_h + 2 * pad_y
        self.ensure_space(box_h + 2)
        x0, y0 = self.l_margin, self.get_y()
        self.set_fill_color(*bg)
        self.set_draw_color(*border)
        self.set_line_width(0.35)
        self.rect(x0, y0, self.content_width, box_h, style="DF")
        self.set_text_color(*fg)
        self.set_xy(x0 + pad_x, y0 + pad_y)
        self.multi_cell(self.content_width - 2 * pad_x, line_h, text, new_x="LMARGIN", new_y="NEXT")
        self.set_xy(self.l_margin, y0 + box_h + 2.5)

    def draw_body(self, text: str, *, italic_tint: bool = False, size: float = 8.6) -> None:
        self.set_font("NotoKannada", style="", size=size)
        if italic_tint:
            self.set_text_color(71, 85, 105)
        else:
            self.set_text_color(30, 41, 59)
        line_h = 4.9 if size <= 8.8 else 5.2
        lines = self.multi_cell(self.content_width, line_h, text, dry_run=True, output="LINES")
        self.ensure_space(max(1, len(lines)) * line_h + 1.5)
        self.set_x(self.l_margin)
        self.multi_cell(self.content_width, line_h, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(0.8)

    def draw_table(
        self,
        rows: list[list[str]],
        col_widths: list[float],
        *,
        has_header: bool = False,
        header_bg: tuple[int, int, int] = (15, 61, 94),
        first_col_bold: bool = False,
        alignments: list[str] | None = None,
        font_size: float = 8.4,
    ) -> None:
        if not rows:
            return
        pad_x, pad_y, line_h = 2.4, 2.0, 4.6

        def _measure_row(cells: list[str], is_hdr: bool) -> tuple[float, list[str]]:
            max_lines = 1
            for idx, raw in enumerate(cells):
                style = "B" if (is_hdr or (first_col_bold and idx == 0)) else ""
                self.set_font("NotoKannada", style=style, size=font_size)
                avail_w = max(8.0, col_widths[idx] - 2 * pad_x)
                wrapped = self.multi_cell(avail_w, line_h, str(raw), dry_run=True, output="LINES")
                max_lines = max(max_lines, len(wrapped) if wrapped else 1)
            return max_lines * line_h + 2 * pad_y, cells

        def _render_row(cells: list[str], row_h: float, is_hdr: bool, stripe_idx: int) -> None:
            x_cur = self.l_margin
            y_cur = self.get_y()
            if is_hdr:
                bg = header_bg
                fg = (255, 255, 255)
            else:
                bg = (255, 255, 255) if stripe_idx % 2 == 0 else (248, 250, 252)
                fg = (15, 23, 42)

            self.set_draw_color(203, 213, 225)
            self.set_line_width(0.22)
            for idx, raw in enumerate(cells):
                w = col_widths[idx]
                self.set_fill_color(*bg)
                self.rect(x_cur, y_cur, w, row_h, style="DF")
                style = "B" if (is_hdr or (first_col_bold and idx == 0)) else ""
                self.set_font("NotoKannada", style=style, size=font_size)
                self.set_text_color(*fg)
                self.set_xy(x_cur + pad_x, y_cur + pad_y)
                align = alignments[idx] if alignments and idx < len(alignments) else "L"
                self.multi_cell(max(8.0, w - 2 * pad_x), line_h, str(raw), align=align)
                x_cur += w
            self.set_xy(self.l_margin, y_cur + row_h)

        header_row = rows[0] if has_header else None
        data_rows = rows[1:] if has_header else rows

        if header_row is not None:
            hdr_h, _ = _measure_row(header_row, True)
            first_data_h = _measure_row(data_rows[0], False)[0] if data_rows else 0.0
            self.ensure_space(hdr_h + first_data_h)
            _render_row(header_row, hdr_h, True, 0)

        for r_idx, row in enumerate(data_rows):
            row_h, _ = _measure_row(row, False)
            if self.get_y() + row_h > self.page_break_trigger:
                self.add_page()
                if header_row is not None:
                    hdr_h, _ = _measure_row(header_row, True)
                    _render_row(header_row, hdr_h, True, 0)
            _render_row(row, row_h, False, r_idx)

        self.ln(2.2)

    def draw_image_pair(self, items: list[tuple[io.BytesIO, str]]) -> None:
        if not items:
            return
        img_size = 46.0 if len(items) == 2 else 54.0
        col_w = self.content_width / len(items)
        cap_line_h = 4.6
        cap_heights = []
        self.set_font("NotoKannada", style="B", size=8.4)
        for _, caption in items:
            lines = self.multi_cell(col_w - 6, cap_line_h, caption, dry_run=True, output="LINES")
            cap_heights.append(max(1, len(lines)) * cap_line_h + 4.0)
        total_h = img_size + 6.0 + max(cap_heights)
        self.ensure_space(total_h + 2)

        y0 = self.get_y()
        x0 = self.l_margin
        img_box_h = img_size + 6.0
        cap_box_h = max(cap_heights)
        self.set_draw_color(203, 213, 225)
        self.set_line_width(0.25)

        for idx, (buf, caption) in enumerate(items):
            cx = x0 + idx * col_w
            self.set_fill_color(255, 255, 255)
            self.rect(cx, y0, col_w, img_box_h, style="DF")
            buf.seek(0)
            self.image(buf, x=cx + (col_w - img_size) / 2.0, y=y0 + 3.0, w=img_size, h=img_size)

            self.set_fill_color(248, 250, 252)
            self.rect(cx, y0 + img_box_h, col_w, cap_box_h, style="DF")
            self.set_font("NotoKannada", style="B", size=8.4)
            self.set_text_color(15, 23, 42)
            self.set_xy(cx + 3.0, y0 + img_box_h + 2.0)
            self.multi_cell(col_w - 6.0, cap_line_h, caption, align="C")

        self.set_xy(self.l_margin, y0 + total_h + 2.5)


def render_single_screening_kannada_pdf(
    prediction: dict[str, Any],
    *,
    raw_preview_buf: io.BytesIO | None,
    overlay_preview_buf: io.BytesIO | None,
    ai_disclaimer: str,
) -> bytes:
    """Render an A4 Kannada single-eye screening PDF with shaped HarfBuzz glyphs and patched ToUnicode."""
    lang = "kn"
    pdf = _KannadaReportPDF(get_pdf_text(lang, "doc_title_single"))
    pdf.draw_header(get_pdf_text(lang, "title_single"), get_pdf_text(lang, "subtitle_single"))

    pdf.draw_callout_box(f"{get_pdf_text(lang, 'important_notice')} {get_pdf_text(lang, 'single_limit_1')}")

    model_info = prediction.get("model_info", {})
    dr_scr = prediction.get("dr_screening") or {}
    conf_analysis = prediction.get("confidence_analysis") or {}
    cal_info = conf_analysis.get("calibration_info") or {}
    reliability = prediction.get("reliability_assessment") or {}
    explainability = prediction.get("explainability") or {}

    cal_label = (
        get_pdf_text(lang, "cal_yes", temp=f"{float(cal_info.get('temperature', 1.0)):.4f}")
        if cal_info.get("calibrated")
        else get_pdf_text(lang, "cal_no")
    )
    meta_rows = [
        [get_pdf_text(lang, "pred_ref"), str(prediction.get("prediction_id", "N/A"))],
        [get_pdf_text(lang, "analysis_time"), str(prediction.get("timestamp_utc", "N/A"))],
        [get_pdf_text(lang, "binary_outcome"), localize_pdf_value(lang, dr_scr.get("status", "N/A"))],
        [
            get_pdf_text(lang, "binary_score"),
            (
                f"{float(dr_scr.get('binary_dr_percentage', 0.0)):.2f}% "
                f"(5-Class P(1..4) = {float(dr_scr.get('multiclass_dr_percentage', 0.0)):.2f}%)"
                if dr_scr
                else "N/A"
            ),
        ],
        [
            get_pdf_text(lang, "pred_grade"),
            f"Class {prediction.get('predicted_class')} — {localize_pdf_value(lang, prediction.get('predicted_label'))}",
        ],
        [get_pdf_text(lang, "raw_top_score"), f"{float(prediction.get('confidence_percentage', 0.0)):.2f}%"],
        [get_pdf_text(lang, "cal_status"), cal_label],
        [
            get_pdf_text(lang, "model_ckpt"),
            f"{model_info.get('architecture', 'EfficientNet-B0')} "
            f"[{model_info.get('checkpoint_key', 'baseline')}] · "
            f"{'x'.join(str(x) for x in model_info.get('input_size', [224, 224]))} px",
        ],
        [get_pdf_text(lang, "exec_device"), localize_pdf_value(lang, str(model_info.get("device", "N/A")))],
    ]
    pdf.draw_section(get_pdf_text(lang, "section_summary"))
    pdf.draw_table(meta_rows, [58.0, pdf.content_width - 58.0], first_col_bold=True, font_size=8.6)

    imgs: list[tuple[io.BytesIO, str]] = []
    if raw_preview_buf is not None:
        imgs.append((raw_preview_buf, get_pdf_text(lang, "orig_uploaded")))
    if overlay_preview_buf is not None:
        layer_txt = str(explainability.get("target_layer", "features[-1]"))
        imgs.append((overlay_preview_buf, f"{get_pdf_text(lang, 'gradcam_overlay')} ({layer_txt})"))
    if imgs:
        pdf.draw_section(get_pdf_text(lang, "section_xai"))
        pdf.draw_image_pair(imgs)
        pdf.draw_body(get_pdf_text(lang, "single_limit_3"), italic_tint=True, size=8.4)

    if conf_analysis or reliability:
        pdf.draw_section(get_pdf_text(lang, "section_rel"))
        reasons_txt = "; ".join(localize_pdf_value(lang, r) for r in (reliability.get("reasons") or [])) or "N/A"
        rec_action_raw = reliability.get("recommended_action")
        rec_action_txt = localize_pdf_value(lang, rec_action_raw) if rec_action_raw else get_pdf_text(lang, "default_action")
        rel_rows = [
            [get_pdf_text(lang, "rel_class"), localize_pdf_value(lang, reliability.get("status", "N/A"))],
            [get_pdf_text(lang, "conf_cat"), localize_pdf_value(lang, conf_analysis.get("confidence_category", "N/A"))],
            [get_pdf_text(lang, "uncert_ind"), localize_pdf_value(lang, conf_analysis.get("uncertainty_level", "N/A"))],
            [get_pdf_text(lang, "top_cal_score"), f"{float(conf_analysis.get('max_score', prediction.get('confidence', 0.0))) * 100.0:.2f}%"],
            [get_pdf_text(lang, "top_two_margin"), f"{float(conf_analysis.get('top_two_margin', 0.0)) * 100.0:.2f}%"],
            [
                get_pdf_text(lang, "entropy_lbl"),
                f"{float(conf_analysis.get('shannon_entropy', 0.0)):.4f} (norm: {float(conf_analysis.get('normalized_entropy', 0.0)):.4f})",
            ],
            [get_pdf_text(lang, "rel_rationale"), reasons_txt],
            [get_pdf_text(lang, "rec_action"), rec_action_txt],
        ]
        pdf.draw_table(rel_rows, [58.0, pdf.content_width - 58.0], first_col_bold=True, font_size=8.5)

    pdf.draw_section(get_pdf_text(lang, "section_scores"))
    score_rows: list[list[str]] = [
        [
            get_pdf_text(lang, "col_class"),
            get_pdf_text(lang, "col_category"),
            get_pdf_text(lang, "col_raw"),
            get_pdf_text(lang, "col_cal"),
        ]
    ]
    for item in prediction.get("class_scores", []):
        cal_pct = item.get("calibrated_percentage", item.get("percentage", 0.0))
        score_rows.append(
            [
                str(item.get("class_id")),
                localize_pdf_value(lang, item.get("label")),
                f"{float(item.get('percentage', 0.0)):.2f}%",
                f"{float(cal_pct):.2f}%",
            ]
        )
    pdf.draw_table(
        score_rows,
        [18.0, 76.0, 40.0, pdf.content_width - 134.0],
        has_header=True,
        alignments=["C", "L", "R", "R"],
        font_size=8.6,
    )

    qa = prediction.get("quality_assessment")
    if isinstance(qa, dict) and isinstance(qa.get("measurements"), dict):
        pdf.draw_section(get_pdf_text(lang, "section_qa"))
        meas = qa["measurements"]
        blur = meas.get("blur", {})
        bright = meas.get("brightness", {})
        contrast = meas.get("contrast", {})
        fov = meas.get("field_of_view", {})
        dims = meas.get("dimensions", {})
        qa_rows = [
            [get_pdf_text(lang, "qa_overall"), f"{localize_pdf_value(lang, qa.get('status', 'N/A'))} ({qa.get('processing_time_ms', 0)} ms)"],
            [get_pdf_text(lang, "qa_blur"), f"{localize_pdf_value(lang, blur.get('label', 'N/A'))} (Laplacian var={blur.get('laplacian_variance', 'N/A')})"],
            [get_pdf_text(lang, "qa_bright"), f"{localize_pdf_value(lang, bright.get('label', 'N/A'))} (ROI mean={bright.get('mean_brightness', 'N/A')})"],
            [get_pdf_text(lang, "qa_contrast"), f"{localize_pdf_value(lang, contrast.get('label', 'N/A'))} (std={contrast.get('grayscale_std', 'N/A')})"],
            [get_pdf_text(lang, "qa_fov"), f"{localize_pdf_value(lang, fov.get('label', 'N/A'))} (black border={fov.get('black_border_pct', 'N/A')}%)"],
            [get_pdf_text(lang, "qa_dims"), f"{dims.get('width', '?')} x {dims.get('height', '?')} px ({dims.get('channels', '?')} ch)"],
        ]
        pdf.draw_table(qa_rows, [58.0, pdf.content_width - 58.0], first_col_bold=True, font_size=8.5)
        qa_note = localize_pdf_value(lang, qa.get("summary_note") or "") or get_pdf_text(lang, "qa_default_note")
        pdf.draw_body(f"{get_pdf_text(lang, 'qa_note_prefix')} {qa_note}", italic_tint=True, size=8.4)

    pdf.draw_section(get_pdf_text(lang, "section_limits_single"))
    for k in ("single_limit_1", "single_limit_2", "single_limit_3", "single_limit_4", "single_limit_5"):
        pdf.draw_body(get_pdf_text(lang, k), size=8.5)

    return _patch_tounicode_cmap(bytes(pdf.output()))


def render_bilateral_kannada_pdf(
    bilateral: dict[str, Any],
    *,
    left_raw_buf: io.BytesIO | None,
    left_overlay_buf: io.BytesIO | None,
    right_raw_buf: io.BytesIO | None,
    right_overlay_buf: io.BytesIO | None,
) -> bytes:
    """Render an A4 Kannada bilateral screening PDF with shaped HarfBuzz glyphs and patched ToUnicode."""
    lang = "kn"
    pdf = _KannadaReportPDF(get_pdf_text(lang, "doc_title_bilateral"))
    pdf.draw_header(get_pdf_text(lang, "title_bilateral"), get_pdf_text(lang, "subtitle_bilateral"))
    pdf.draw_callout_box(f"{get_pdf_text(lang, 'important_notice')} {get_pdf_text(lang, 'bi_limit_1')}")

    pinfo = bilateral.get("patient_info") or {}
    mode_val = (
        get_pdf_text(lang, "offline_mode_val")
        if bilateral.get("offline_mode") or bilateral.get("sync_status") == "OFFLINE_AI_COMPLETED"
        else get_pdf_text(lang, "online_mode_val")
    )
    gender_loc = localize_pdf_value(lang, pinfo.get("gender") or "") or "—"
    patient_rows = [
        [get_pdf_text(lang, "screening_ref"), str(bilateral.get("screening_id", "N/A"))],
        [get_pdf_text(lang, "record_id"), str(pinfo.get("patient_id") or get_pdf_text(lang, "not_specified"))],
        [get_pdf_text(lang, "patient_name"), str(pinfo.get("patient_name") or get_pdf_text(lang, "not_provided_val"))],
        [get_pdf_text(lang, "age_gender"), f"{pinfo.get('age') or '—'} / {gender_loc}"],
        [get_pdf_text(lang, "screening_date"), str(pinfo.get("screening_date") or "N/A")],
        [get_pdf_text(lang, "camera_model"), str(pinfo.get("camera_model") or get_pdf_text(lang, "unspecified"))],
        [get_pdf_text(lang, "offline_mode_lbl"), mode_val],
        [get_pdf_text(lang, "overall_status"), localize_pdf_value(lang, bilateral.get("overall_status") or "N/A")],
        [get_pdf_text(lang, "clinical_notes"), str(pinfo.get("notes") or get_pdf_text(lang, "none_val"))],
    ]
    op_rev = bilateral.get("operator_review")
    if isinstance(op_rev, dict) and op_rev.get("outcome"):
        patient_rows.append(
            [
                get_pdf_text(lang, "operator_review"),
                f"{localize_pdf_value(lang, op_rev.get('outcome'))} "
                f"({get_pdf_text(lang, 'operator_label')}: {op_rev.get('operator_id') or get_pdf_text(lang, 'not_specified')} · "
                f"{op_rev.get('review_notes') or get_pdf_text(lang, 'none_val')})",
            ]
        )
    pdf.draw_section(get_pdf_text(lang, "section_patient"))
    pdf.draw_table(patient_rows, [54.0, pdf.content_width - 54.0], first_col_bold=True, font_size=8.6)

    comp_rows = bilateral.get("comparison") or []
    if comp_rows:
        pdf.draw_section(get_pdf_text(lang, "section_comparison"))
        ctbl_data = [
            [
                get_pdf_text(lang, "col_param"),
                get_pdf_text(lang, "col_left_eye"),
                get_pdf_text(lang, "col_right_eye"),
            ]
        ]
        for r in comp_rows:
            ctbl_data.append(
                [
                    localize_pdf_value(lang, r.get("parameter", "")),
                    localize_pdf_value(lang, r.get("left_eye", "Not Provided")),
                    localize_pdf_value(lang, r.get("right_eye", "Not Provided")),
                ]
            )
        rem_w = (pdf.content_width - 46.0) / 2.0
        pdf.draw_table(ctbl_data, [46.0, rem_w, rem_w], has_header=True, first_col_bold=True, font_size=8.4)

    for eye_key, heading_key, rbuf, obuf in (
        ("left_eye", "left_eye_heading", left_raw_buf, left_overlay_buf),
        ("right_eye", "right_eye_heading", right_raw_buf, right_overlay_buf),
    ):
        eye_heading = get_pdf_text(lang, heading_key)
        eye_payload = bilateral.get(eye_key) or {}
        pdf.draw_section(eye_heading)
        status = eye_payload.get("status", "NOT_PROVIDED")

        if status == "NOT_PROVIDED":
            pdf.draw_callout_box(
                f"{get_pdf_text(lang, 'status_not_provided')} — {get_pdf_text(lang, 'not_provided_desc')}",
                bg=(248, 250, 252),
                border=(148, 163, 184),
                fg=(15, 23, 42),
            )
            continue

        if status == "FAILED":
            err_msg = localize_pdf_value(lang, str(eye_payload.get("error", "Image failed validation or inference.")))
            pdf.draw_callout_box(f"{get_pdf_text(lang, 'status_failed')} — {err_msg}")
            continue

        res = eye_payload.get("result") or {}
        dr_scr = res.get("dr_screening") or {}
        conf = res.get("confidence_analysis") or {}
        cal = conf.get("calibration_info") or {}
        rel = res.get("reliability_assessment") or {}
        qa = res.get("quality_assessment") or {}
        model_info = res.get("model_info") or {}

        imgs: list[tuple[io.BytesIO, str]] = []
        if rbuf is not None:
            imgs.append((rbuf, f"{eye_heading} — {get_pdf_text(lang, 'orig_suffix')}"))
        if obuf is not None:
            imgs.append((obuf, f"{eye_heading} — {get_pdf_text(lang, 'gradcam_suffix')}"))
        if imgs:
            pdf.draw_image_pair(imgs)

        cal_text = (
            get_pdf_text(lang, "cal_short_yes", temp=f"{float(cal.get('temperature', 1.0)):.4f}")
            if cal.get("calibrated")
            else get_pdf_text(lang, "cal_short_no")
        )
        issues_loc = "; ".join(localize_pdf_value(lang, i) for i in (qa.get("detected_issues") or [])) or get_pdf_text(lang, "none_detected")
        rel_reasons_loc = "; ".join(localize_pdf_value(lang, r) for r in (rel.get("reasons") or [])) or get_pdf_text(lang, "none_val")

        summary_rows = [
            [get_pdf_text(lang, "eye_outcome"), localize_pdf_value(lang, dr_scr.get("status", "N/A"))],
            [
                get_pdf_text(lang, "eye_binary_nodr"),
                f"DR: {float(dr_scr.get('binary_dr_percentage', 0.0)):.2f}% (5-cls P(1..4): {float(dr_scr.get('multiclass_dr_percentage', 0.0)):.2f}%) · No DR: {float(res.get('no_dr_percentage', 0.0)):.2f}%",
            ],
            [
                get_pdf_text(lang, "eye_grade"),
                f"Class {res.get('predicted_class')} — {localize_pdf_value(lang, res.get('predicted_label'))} ({float(res.get('confidence_percentage', 0.0)):.2f}%)",
            ],
            [
                get_pdf_text(lang, "eye_conf_unc"),
                f"{localize_pdf_value(lang, conf.get('confidence_category', 'N/A'))} · "
                f"{localize_pdf_value(lang, conf.get('uncertainty_level', 'N/A'))} · "
                f"Entropy={float(conf.get('normalized_entropy', 0.0)):.3f}",
            ],
            [get_pdf_text(lang, "cal_status"), cal_text],
            [get_pdf_text(lang, "eye_qa"), f"{localize_pdf_value(lang, qa.get('status', 'N/A'))} · {issues_loc}"],
            [get_pdf_text(lang, "eye_rel"), f"{localize_pdf_value(lang, rel.get('status', 'N/A'))} — {rel_reasons_loc}"],
        ]
        if model_info:
            summary_rows.append(
                [
                    get_pdf_text(lang, "section_tech_details"),
                    f"{model_info.get('architecture', 'EfficientNet-B0')} · {localize_pdf_value(lang, model_info.get('device', 'cpu'))}",
                ]
            )
        pdf.draw_table(summary_rows, [54.0, pdf.content_width - 54.0], first_col_bold=True, font_size=8.4)

        score_rows: list[list[str]] = [
            [
                get_pdf_text(lang, "col_class"),
                get_pdf_text(lang, "col_category"),
                get_pdf_text(lang, "col_raw"),
                get_pdf_text(lang, "col_cal_short"),
            ]
        ]
        for item in res.get("class_scores", []):
            cal_pct = item.get("calibrated_percentage", item.get("percentage", 0.0))
            score_rows.append(
                [
                    str(item.get("class_id")),
                    localize_pdf_value(lang, item.get("label")),
                    f"{float(item.get('percentage', 0.0)):.2f}%",
                    f"{float(cal_pct):.2f}%",
                ]
            )
        pdf.draw_table(
            score_rows,
            [18.0, 76.0, 40.0, pdf.content_width - 134.0],
            has_header=True,
            alignments=["C", "L", "R", "R"],
            font_size=8.4,
        )

        qa_asst = qa.get("assistant") or summarize_quality_assistant(qa)
        qa_params = qa_asst.get("parameters") or []
        if qa_params:
            pdf.draw_body(
                get_pdf_text(
                    lang,
                    "qa_table_heading",
                    eye_heading=eye_heading,
                    status=localize_pdf_value(lang, qa.get("status", "N/A")),
                ),
                size=8.6,
            )
            qa_rows: list[list[str]] = [
                [
                    get_pdf_text(lang, "qa_col_param"),
                    get_pdf_text(lang, "qa_col_status"),
                    get_pdf_text(lang, "qa_col_detail"),
                ]
            ]
            for p in qa_params:
                expls = [localize_pdf_value(lang, e) for e in (p.get("explanations") or [])]
                det_text = "; ".join(expls) or localize_pdf_value(lang, str(p.get("detail") or p.get("status_label") or ""))
                qa_rows.append(
                    [
                        localize_pdf_value(lang, p.get("parameter", "")),
                        localize_pdf_value(lang, p.get("status_label", p.get("status", "N/A"))),
                        det_text,
                    ]
                )
            pdf.draw_table(
                qa_rows,
                [42.0, 28.0, pdf.content_width - 70.0],
                has_header=True,
                header_bg=(30, 58, 95),
                first_col_bold=True,
                font_size=8.1,
            )

        recs = qa.get("recommendations") or []
        if recs:
            rec_loc = "; ".join(localize_pdf_value(lang, r) for r in recs)
            pdf.draw_body(f"{get_pdf_text(lang, 'qa_suggested_actions')} {rec_loc}", size=8.4)
        pdf.draw_body(get_pdf_text(lang, "qa_non_clinical_note"), italic_tint=True, size=8.2)

    pdf.draw_section(get_pdf_text(lang, "section_limits_bilateral"))
    for lim in (
        get_pdf_text(lang, "bi_limit_1"),
        get_pdf_text(lang, "bi_limit_2"),
        get_pdf_text(lang, "single_limit_3"),
        get_pdf_text(lang, "bi_limit_4"),
    ):
        pdf.draw_body(lim, size=8.4)

    return _patch_tounicode_cmap(bytes(pdf.output()))
