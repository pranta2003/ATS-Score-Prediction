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
        "expected_fit_index": 80.0,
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


def test_phone_masking_preserves_year_ranges_and_masks_real_phones():
    sample = (
        "Experience (2022-2026), earlier role 2018-2022 and 2018 - 2022, "
        "Jan 2019 - Mar 2021, 2020-present. "
        "Phones: +880 1712-345678, +1 555 123 4567, (555) 123-4567, 555-123-4567, 01712345678."
    )
    masked = mask_contact_info(sample)
    for yr in ("(2022-2026)", "2018-2022", "2018 - 2022", "Jan 2019 - Mar 2021", "2020-present"):
        assert yr in masked
    for ph in ("+880 1712-345678", "+1 555 123 4567", "(555) 123-4567", "555-123-4567", "01712345678"):
        assert ph not in masked
    assert masked.count("[PHONE REDACTED]") == 5


@pytest.mark.parametrize(
    "text,expected",
    [
        ("B.S. in Computer Science", "Bachelor's"),
        ("BS Computer Engineering", "Bachelor's"),
        ("B.Sc. in Mathematics", "Bachelor's"),
        ("BSc Physics", "Bachelor's"),
        ("B.Tech in IT", "Bachelor's"),
        ("B.E. Mechanical", "Bachelor's"),
        ("Bachelor of Science", "Bachelor's"),
        ("M.S. in Data Science", "Master's"),
        ("M.Sc. Statistics", "Master's"),
        ("MBA Finance", "Master's"),
        ("M.Tech AI", "Master's"),
        ("Master of Engineering", "Master's"),
        ("Ph.D in Machine Learning", "Doctorate / PhD"),
        ("PhD Chemistry", "Doctorate / PhD"),
        ("Diploma in Web Development", "Associate / Diploma"),
        ("Associate Degree in Business", "Associate / Diploma"),
    ],
)
def test_degree_detection_variants(text, expected):
    meta = extract_display_metadata(text)
    assert meta["highest_degree"] == expected


def test_docx_zip_bomb_rejected(tmp_path):
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", "<w:document><w:body><w:p>Hello</w:p></w:body></w:document>")
        zf.writestr("word/bomb.txt", b"A" * (31 * 1024 * 1024))
    bomb = tmp_path / "bomb.docx"
    bomb.write_bytes(buf.getvalue())
    assert bomb.stat().st_size < MAX_FILE_BYTES
    with pytest.raises(ParseError, match="30 MB|compression ratio|zip bomb"):
        validate_and_extract_text(bomb)


def test_pdf_10000_pages_rejected_quickly(tmp_path):
    import time

    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(10_000):
        writer.add_blank_page(width=72, height=72)
    big_pdf = tmp_path / "ten_thousand_pages.pdf"
    with open(big_pdf, "wb") as f:
        writer.write(f)

    t0 = time.perf_counter()
    with pytest.raises(ParseError, match="page"):
        validate_and_extract_text(big_pdf)
    assert (time.perf_counter() - t0) < 15.0


def test_extraction_timeout_returns_friendly_error(monkeypatch, tmp_path):
    import time
    import src.ats.serving.parse as parse_mod

    p = tmp_path / "slow.pdf"
    p.write_bytes(_make_pdf_bytes(["Summary\nSenior Engineer"]))

    def _slow(_raw):
        time.sleep(0.5)
        return "slow", 1

    monkeypatch.setattr(parse_mod, "_extract_pdf_text", _slow)
    with pytest.raises(ParseError, match="timed out"):
        validate_and_extract_text(p, timeout_seconds=0.05)


def test_skills_vocab_and_aliases_no_generic_words():
    from src.ats.serving.pipeline import SYNTHETIC_SAMPLES
    from src.ats.serving.skills import extract_serving_skills, load_skills_vocab

    vocab = load_skills_vocab()
    assert 500 <= len(vocab) <= 2000

    aliased = extract_serving_skills("Built ML pipelines with JS, K8s, sklearn, and Postgres.")
    assert {"machine learning", "javascript", "kubernetes", "scikit-learn", "postgresql"}.issubset(aliased)

    forbidden = {"and", "the", "for", "years", "synthetic", "senior", "description", "hiring", "strongly", "related", "field", "computer", "science"}
    for sample in SYNTHETIC_SAMPLES.values():
        r_skills = extract_serving_skills(sample["resume"])
        j_skills = extract_serving_skills(sample["jd"])
        assert not (r_skills & forbidden)
        assert not (j_skills & forbidden)


def test_true_skills_count_not_capped_at_40():
    from src.ats.serving.skills import load_skills_vocab

    vocab = load_skills_vocab()
    many = ", ".join(vocab[:55])
    meta = extract_display_metadata(f"Skills: {many}")
    assert meta["skills_count"] >= 45
    assert len(meta["skills_found"]) == 40


def test_token_window_uses_254_usable_wordpieces():
    from src.ats.serving.pipeline import _compute_token_window

    class _FakeTok:
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
            words = text.split()
            ids = list(range(len(words)))
            offsets = []
            pos = 0
            for w in words:
                idx = text.index(w, pos)
                offsets.append((idx, idx + len(w)))
                pos = idx + len(w)
            return {"input_ids": ids, "offset_mapping": offsets}

    class _FakeModel:
        tokenizer = _FakeTok()

    long_txt = " ".join(f"w{i}" for i in range(300))
    win = _compute_token_window(long_txt, max_wp=254, model=_FakeModel())
    assert win["visible_wordpieces"] == 254
    assert win["total_wordpieces"] == 300
    assert win["truncated"] is True


def test_normalize_extracted_text_is_idempotent():
    tricky = "VLCT for IC Testing- \nATE\n\n\nSummary  \t  Engineer"
    n1, _ = normalize_extracted_text(tricky)
    n2, _ = normalize_extracted_text(n1)
    assert n1 == n2


def test_normalize_preserves_hyphen_newline_for_non_pdf(tmp_path):
    """Regression test for B04 train/serve skew: non-PDF normalization must not merge hyphen-newline tokens."""
    from src.ats.serving.parse import _repair_pdf_soft_hyphens

    raw = "VLCT for IC Testing-\n   ATE\n   Programming Languages"
    norm, _ = normalize_extracted_text(raw)
    assert "TestingATE" not in norm
    assert "Testing-\nATE" in norm

    # TXT upload must match pasted normalization without merging tokens
    txt_file = tmp_path / "cv.txt"
    txt_file.write_text(raw, encoding="utf-8")
    txt_out, _ = validate_and_extract_text(txt_file)
    assert txt_out == norm

    # PDF-only helper still repairs line-wrap soft hyphens
    repaired = _repair_pdf_soft_hyphens("Experi-\nence in Python")
    assert "Experience in Python" in repaired



