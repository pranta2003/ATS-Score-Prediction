"""CV file validation, text extraction, normalization, and rule-based section splitting.

Cleanup is intentionally limited to whitespace, line-break, and soft-hyphenation normalization.
No CV or JD content is written to persistent storage or logged.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Any

from src.ats.rubric import (
    extract_degree_level,
    extract_keywords,
    extract_years_experience,
)

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_PDF_PAGES = 10
MAX_TEXT_CHARS = 50_000

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

_SECTION_ALIASES: list[tuple[str, tuple[str, ...]]] = [
    ("Summary", ("summary", "objective", "profile", "professional summary", "career objective", "about me")),
    ("Experience", ("experience", "work history", "work experience", "professional experience", "employment", "employment history")),
    ("Education", ("education", "academic background", "qualifications", "academic qualifications")),
    ("Skills", ("skills", "technical skills", "core competencies", "competencies", "technologies")),
    ("Projects", ("projects", "key projects", "selected projects")),
    ("Certifications", ("certifications", "certificates", "licenses", "licenses & certifications")),
    ("Languages", ("languages", "language skills")),
    ("Contact", ("contact", "contact information", "contact details", "personal details")),
]

_HEADING_LOOKUP: dict[str, str] = {}
for _canonical, _aliases in _SECTION_ALIASES:
    for _alias in _aliases:
        _HEADING_LOOKUP[_alias] = _canonical

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-().]{7,}\d)")
_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+|linkedin\.com/\S+|github\.com/\S+)", re.IGNORECASE)


class ParseError(ValueError):
    """Raised when an uploaded CV/JD file fails validation or text extraction."""


def normalize_extracted_text(text: str, max_chars: int = MAX_TEXT_CHARS) -> tuple[str, bool]:
    """Normalize line breaks, soft hyphenation, and excess whitespace; cap length."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    # Join soft-hyphenated words split across line breaks
    cleaned = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", cleaned)
    # Collapse horizontal whitespace per line
    cleaned = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n"))
    # Collapse 3+ consecutive newlines to 2
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    truncated = len(cleaned) > max_chars
    if truncated:
        cleaned = cleaned[:max_chars]
    return cleaned, truncated


def _read_bytes_and_ext(file_input: str | Path | bytes, filename: str | None = None) -> tuple[bytes, str]:
    if isinstance(file_input, (bytes, bytearray)):
        raw = bytes(file_input)
        ext = Path(filename or "").suffix.lower()
    else:
        p = Path(file_input)
        if not p.exists() or not p.is_file():
            raise ParseError("Uploaded file could not be read.")
        ext = (Path(filename).suffix if filename else p.suffix).lower()
        if p.stat().st_size > MAX_FILE_BYTES:
            raise ParseError("File exceeds maximum allowed size of 5 MB.")
        raw = p.read_bytes()

    if len(raw) == 0:
        raise ParseError("Uploaded file is empty.")
    if len(raw) > MAX_FILE_BYTES:
        raise ParseError("File exceeds maximum allowed size of 5 MB.")
    if ext not in ALLOWED_EXTENSIONS:
        raise ParseError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")
    return raw, ext


def validate_and_extract_text(
    file_input: str | Path | bytes,
    filename: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Validate file extension and content signature, then extract normalized text."""
    raw, ext = _read_bytes_and_ext(file_input, filename=filename)
    meta: dict[str, Any] = {"file_type": ext.lstrip("."), "page_count": None, "truncated_by_cap": False}

    if ext == ".pdf":
        if not raw[:1024].lstrip().startswith(b"%PDF-"):
            raise ParseError("Invalid PDF signature: file content does not match .pdf extension.")
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(raw))
        except Exception as exc:
            raise ParseError(f"Could not read PDF file: {exc}") from exc

        if reader.is_encrypted:
            raise ParseError("Encrypted PDFs are not supported. Please upload an unencrypted PDF.")

        num_pages = len(reader.pages)
        if num_pages > MAX_PDF_PAGES:
            raise ParseError(f"PDF has {num_pages} pages, exceeding the {MAX_PDF_PAGES}-page limit.")
        meta["page_count"] = num_pages

        page_texts = [(page.extract_text() or "").strip() for page in reader.pages]
        combined = "\n\n".join(t for t in page_texts if t)
        if not combined.strip():
            raise ParseError("No text found (scanned CVs need OCR, not supported)")

        text, truncated = normalize_extracted_text(combined)
        meta["truncated_by_cap"] = truncated
        return text, meta

    if ext == ".docx":
        if not raw.startswith(b"PK\x03\x04"):
            raise ParseError("Invalid DOCX signature: file content does not match .docx extension.")
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise ParseError("Invalid DOCX archive: missing word/document.xml.")
        except zipfile.BadZipFile as exc:
            raise ParseError("Invalid DOCX file: corrupted zip container.") from exc

        import docx

        try:
            doc = docx.Document(io.BytesIO(raw))
        except Exception as exc:
            raise ParseError(f"Could not parse DOCX file: {exc}") from exc

        parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(c.text.strip() for c in row.cells if c.text and c.text.strip())
                if row_txt:
                    parts.append(row_txt)

        combined = "\n".join(parts)
        if not combined.strip():
            raise ParseError("No text found in DOCX file.")

        text, truncated = normalize_extracted_text(combined)
        meta["truncated_by_cap"] = truncated
        return text, meta

    # .txt
    if b"\x00" in raw:
        raise ParseError("Invalid TXT file: binary content detected.")
    try:
        decoded = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = raw.decode("cp1252", errors="replace")

    if not decoded.strip():
        raise ParseError("Uploaded TXT file is empty.")

    text, truncated = normalize_extracted_text(decoded)
    meta["truncated_by_cap"] = truncated
    return text, meta


def mask_contact_info(text: str) -> str:
    """Mask emails, phone numbers, and URLs for display-only output."""
    masked = _EMAIL_RE.sub("[EMAIL REDACTED]", text)
    masked = _URL_RE.sub("[URL REDACTED]", masked)
    masked = _PHONE_RE.sub("[PHONE REDACTED]", masked)
    return masked


def split_sections(text: str) -> list[dict[str, str]]:
    """Split CV text into ordered sections using rule-based heading detection."""
    lines = text.split("\n")
    sections: list[dict[str, str]] = []
    current_name = "unsectioned"
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        candidate = re.sub(r"[:\-–—|#*\s]+$", "", stripped).strip().lower()
        canonical = _HEADING_LOOKUP.get(candidate)
        if canonical and len(stripped) <= 45:
            if current_lines and "\n".join(current_lines).strip():
                sections.append({"name": current_name, "content": "\n".join(current_lines).strip()})
            current_name = canonical
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        sections.append({"name": current_name, "content": "\n".join(current_lines).strip()})

    if not sections and text.strip():
        sections.append({"name": "unsectioned", "content": text.strip()})

    return sections


def extract_display_metadata(text: str, sections: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """Extract display-only metadata (word count, years, degree, skills) without storing CV text."""
    words = text.split()
    degree_lvl = extract_degree_level(text)
    degree_names = {0: "Not detected", 1: "Associate / Diploma", 2: "Bachelor's", 3: "Master's", 4: "Doctorate / PhD"}
    skills = sorted(extract_keywords(text))
    return {
        "word_count": len(words),
        "years_experience": extract_years_experience(text),
        "highest_degree": degree_names.get(degree_lvl, "Not detected"),
        "skills_found": skills[:40],
        "section_names": [s["name"] for s in (sections or split_sections(text))],
    }

