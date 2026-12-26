"""Unit tests for CV upload parser, section splitter, contact masking, and HTML XSS escaping."""

from __future__ import annotations

import docx
from fpdf import FPDF
import pytest

from app import _render_metadata_and_skills, _render_probability_bars, _render_sections, _render_what_model_read
from src.ats.serving.parse import (
    MAX_FILE_BYTES,
    MAX_TEXT_CHARS,
    ParseError,
    extract_display_metadata,
    mask_contact_info,
    normalize_extracted_text,
    split_sections,
    validate_and_extract_text,
)


def _make_pdf_bytes(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for page_text in pages:
        pdf.add_page()
        if page_text:
            pdf.multi_cell(0, 8, page_text)
    return bytes(pdf.output())


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    import io

    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_parse_normal_pdf_docx_txt(tmp_path):
    cv_lines = [
        "Summary",
        "Backend engineer with 4 years of Python and FastAPI experience.",
        "Experience",
        "Software Engineer at Example Corp (2022-2026)",
        "Education",
        "Bachelor of Science in Computer Science",
        "Skills",
        "Python, FastAPI, Docker, PostgreSQL, SQL",
    ]
    pdf_path = tmp_path / "cv.pdf"
    pdf_path.write_bytes(_make_pdf_bytes(["\n".join(cv_lines)]))
    txt_pdf, meta_pdf = validate_and_extract_text(pdf_path)
    assert meta_pdf["file_type"] == "pdf"
    assert meta_pdf["page_count"] == 1
    assert "FastAPI" in txt_pdf
    secs = split_sections(txt_pdf)
    assert [s["name"] for s in secs] == ["Summary", "Experience", "Education", "Skills"]

    docx_path = tmp_path / "cv.docx"
    docx_path.write_bytes(_make_docx_bytes(cv_lines))
    txt_docx, meta_docx = validate_and_extract_text(docx_path)
    assert meta_docx["file_type"] == "docx"
    assert "PostgreSQL" in txt_docx

    txt_path = tmp_path / "cv.txt"
    txt_path.write_text("\n".join(cv_lines), encoding="utf-8")
    txt_plain, meta_txt = validate_and_extract_text(txt_path)
    assert meta_txt["file_type"] == "txt"
    assert "Bachelor" in txt_plain


def test_split_sections_no_headings():
    text = "Experienced engineer working on distributed systems and data pipelines."
    secs = split_sections(text)
    assert len(secs) == 1
    assert secs[0]["name"] == "unsectioned"


def test_empty_file_rejected(tmp_path):
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_bytes(b"")
    with pytest.raises(ParseError, match="empty"):
        validate_and_extract_text(empty_txt)


def test_scanned_style_pdf_rejected(tmp_path):
    scanned_pdf = tmp_path / "scanned.pdf"
    scanned_pdf.write_bytes(_make_pdf_bytes([""]))
    with pytest.raises(ParseError, match="No text found \\(scanned CVs need OCR, not supported\\)"):
        validate_and_extract_text(scanned_pdf)


def test_oversized_file_rejected(tmp_path):
    big = tmp_path / "big.txt"
    big.write_bytes(b"a" * (MAX_FILE_BYTES + 1))
    with pytest.raises(ParseError, match="5 MB"):
        validate_and_extract_text(big)


def test_wrong_type_and_signature_rejected(tmp_path):
    exe = tmp_path / "bad.exe"
    exe.write_bytes(b"MZ...")
    with pytest.raises(ParseError, match="Unsupported file type"):
        validate_and_extract_text(exe)

    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_bytes(b"Not really a PDF")
    with pytest.raises(ParseError, match="Invalid PDF signature"):
        validate_and_extract_text(fake_pdf)

    fake_docx = tmp_path / "fake.docx"
    fake_docx.write_bytes(b"Not a zip archive")
    with pytest.raises(ParseError, match="Invalid DOCX signature"):
        validate_and_extract_text(fake_docx)


def test_very_long_text_capped():
    long_text = "python " * 15000
    cleaned, truncated = normalize_extracted_text(long_text)
    assert truncated is True
    assert len(cleaned) == MAX_TEXT_CHARS


def test_contact_masking_and_metadata():
    raw = "Contact me at jane.doe@example.com or +1-555-123-4567 or https://linkedin.com/in/janedoe"
    masked = mask_contact_info(raw)
    assert "jane.doe@example.com" not in masked
    assert "555-123-4567" not in masked
    assert "linkedin.com" not in masked
    meta = extract_display_metadata("5 years experience Python Docker Bachelor of Science")
    assert meta["years_experience"] >= 5.0
    assert "python" in meta["skills_found"]


def test_xss_strings_escaped_in_html_renderers():
    xss = '<script>alert("xss")</script> <img src=x onerror=alert(1)>'
    fake_result = {
        "verdict": "Good Fit",
        "composite_fit_index": 80.0,
        "temperature": 1.89,
        "probabilities": {"Good Fit": 0.7, "Potential Fit": 0.2, "No Fit": 0.1},
        "warnings": [xss],
        "metadata": {
            "word_count": 25,
            "years_experience": 3.0,
            "highest_degree": xss,
            "skills_found": ["python"],
        },
        "jd_skill_coverage": {"matched": [xss], "missing": [xss]},
        "sections": [{"name": "Summary", "content": xss}],
        "what_model_read": {
            "limitation": "The model reads only the beginning of each document (about the first 256 word-pieces).",
            "resume": {"pct_read": 100.0, "visible_wordpieces": 10, "total_wordpieces": 10, "read_preview": xss, "ignored_preview": ""},
            "jd": {"pct_read": 100.0, "visible_wordpieces": 10, "total_wordpieces": 10, "read_preview": xss, "ignored_preview": ""},
        },
    }
    for html_out in (
        _render_probability_bars(fake_result),
        _render_metadata_and_skills(fake_result),
        _render_sections(fake_result),
        _render_what_model_read(fake_result),
    ):
        assert "<script>" not in html_out
        assert "<img " not in html_out
        assert "&lt;script&gt;" in html_out
        assert "&lt;img " in html_out

