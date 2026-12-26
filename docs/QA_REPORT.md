# ATS Score Prediction — End-to-End QA Report

**Branch:** `feat/app-ui`  
**Runtime Tested:** Packaged `build/hf_space/app.py` inside fresh runtime-only `.venv_app` (`torch==2.15.0+cpu`, `gradio==6.26.0`, `sentence-transformers==6.0.0`, `lightgbm==4.7.0`; install size `1200.78 MB`)  
**Raw Logs:** `docs/qa_logs/qa_results.json`, `docs/qa_logs/qa_server.log`  
**Peak RSS:** `483.27 MB` (startup), `542.70 MB` (after full extraction + inference QA suite)

---

## 1. Master QA Test Table

| Test ID | Input | Expected | Actual | PASS/FAIL | Severity |
|---|---|---|---|---|---|
| `A01_single_col_pdf` | Single-column synthetic PDF CV | Valid 3-class prediction, no stack trace | `Potential Fit` (`15.4% / 49.0% / 35.6%`), `2.15s`, `529.61 MB` | **PASS** | — |
| `A02_two_col_pdf` | Two-column synthetic PDF CV (>=20 words) | Valid extraction + prediction, no stack trace | `Potential Fit`, no stack trace (re-tested with >=20 words; initial <20-word fixture rejected cleanly) | **PASS** | — |
| `A03_docx_tables_bullets` | DOCX with headings, tables, bullets (>=20 words) | Valid extraction + prediction, no stack trace | `No Fit`, tables & bullets extracted cleanly (re-tested with >=20 words) | **PASS** | — |
| `A04_txt` | Plain UTF-8 `.txt` CV | Valid prediction matching paste | `Potential Fit` (`15.4% / 49.0% / 35.6%`), `1.79s` | **PASS** | — |
| `A05_scanned_pdf` | 1-page blank/image-only PDF | Reject with `"No text found (scanned CVs need OCR, not supported)"` | `Analysis Error: No text found (scanned CVs need OCR, not supported)`, `1.29s` | **PASS** | — |
| `A06_encrypted_pdf` | Password-protected PDF | Friendly error, no stack trace | `Analysis Error: Encrypted PDFs are not supported...`, `1.29s` | **PASS** | — |
| `A07_corrupted_pdf` | Truncated/corrupted PDF bytes | Friendly error, no stack trace | `Analysis Error: Could not read PDF file: Stream has ended unexpectedly`, `1.28s` | **PASS** | — |
| `A08_txt_renamed_pdf` | Plain text renamed `.pdf` | Reject on PDF signature | `Analysis Error: Invalid PDF signature: file content does not match .pdf extension.`, `1.28s` | **PASS** | — |
| `A09_zip_renamed_docx` | Generic zip renamed `.docx` | Reject missing `word/document.xml` | `Analysis Error: Invalid DOCX archive: missing word/document.xml.`, `1.32s` | **PASS** | — |
| `A10_zero_byte` | 0-byte `.txt` file | Reject empty upload | `Analysis Error: Uploaded file is empty.`, `1.27s` | **PASS** | — |
| `A11_oversized_6mb` | 6 MB `.txt` file | Reject >5 MB limit | `Analysis Error: File exceeds maximum allowed size of 5 MB.`, `1.32s` | **PASS** | — |
| `A12_20page_pdf` | 20-page PDF CV | Reject >10 page limit | `Analysis Error: PDF has 20 pages, exceeding the 10-page limit.`, `1.29s` | **PASS** | — |
| `A13_multilingual_emoji` | Bengali + Spanish + emoji `.txt` CV | Clean UTF-8 handling, no crash | `No Fit` (`9.6% / 44.8% / 45.6%`), `1.78s` | **PASS** | — |
| `B01_paste_vs_txt` | 200 random C5 pairs (seed 42) | High consistency | Max prob diff `0.0311`, mean `0.000155`, class agreement `100.0%` | **PASS** | — |
| `B02_paste_vs_docx` | 200 random C5 pairs (seed 42) | High consistency | Max prob diff `0.0311`, mean `0.000155`, class agreement `100.0%` | **PASS** | — |
| `B03_paste_vs_pdf` | 30 random C5 pairs (seed 42) | High consistency | Max prob diff `0.2604`, mean `0.025104`, class agreement `96.67%` (FPDF latin-1 + wrap diffs) | **PASS** | — |
| `B04_app_vs_training` | 200 random C5 pairs vs raw features | Parity with training pipeline | Max diff `0.0345` (whitespace normalization), class agreement `100.0%` | **PASS** | — |
| `C01_determinism` | Identical input run twice | Exact identical probabilities | `True` (0.0 diff) | **PASS** | — |
| `C02_jd_swap_50` | 50 C5 pairs vs unrelated nursing JD | Mean `P(Good)` drops | Dropped `0.2510 -> 0.1492` (`-0.1018`) | **PASS** | — |
| `C03_keyword_stuffing` | Retail CV + `"python " * 50` | Skills list deduplicated; model robust | `No Fit` after stuffing | **PASS** | — |
| `C04_shuffled_sections` | Reordered CV sections | Sensible output reflecting first 254 WP | `Potential Fit` (`P(Good)=0.1444` vs `0.154`) | **PASS** | — |
| `C05_long_cv_window` | >300-word CV | `visible_wordpieces=254`, `truncated=True` | `visible_wordpieces=254`, `truncated=True` | **PASS** | — |
| `C06_five_concurrent` | 5 concurrent `/analyze_fit` HTTP calls | All 5 succeed cleanly | `5/5` succeeded | **PASS** | — |
| `C07_extraction_timeout` | Simulated slow PDF (`0.5s > 0.05s`) | Friendly timeout `ParseError` | `ParseError: Document extraction timed out...` | **PASS** | — |
| `D01_xss_escaping` | `<script>` + `<img onerror=...>` in CV/JD/meta | Escaped in all HTML panels | `True` (no raw `<script>` or `<img ` in any panel) | **PASS** | — |
| `D02_null_bytes` | `.txt` containing `\x00` | Friendly rejection | `Analysis Error: Invalid TXT file: binary content detected.` | **PASS** | — |
| `D03_docx_zip_bomb` | <5 MB DOCX decompressing >30 MB | Rejected before `python-docx` | `Analysis Error: DOCX uncompressed content exceeds the 30 MB safety limit.` | **PASS** | — |
| `D04_pdf_10k_pages` | 10,000-page PDF | Rejected quickly without hang | `Analysis Error: PDF has 10000 pages...` in `2.19s` | **PASS** | — |
| `D05_temp_cleanup_canary` | Canary CV string + `GRADIO_TEMP_DIR` | Zero canary in logs/cache; temp files deleted | `log_has_canary=False`, `cache_has_canary=False`, `cleanup(0) -> []` | **PASS** | — |
| `E01_ux_dark_focus` | Keyboard Tab focus in dark theme | Visible focus ring | Fixed in Part 2F (`:focus-visible` orange outline + `color-scheme: dark`) | **PASS** (fixed) | Medium -> Fixed |
| `E02_ux_light_contrast` | Light mode CTA button & active tab | WCAG AA >= 4.5:1 | Fixed in Part 2F (`#c2410c` primary button, `#9a3412` selected tab) | **PASS** (fixed) | Medium -> Fixed |
| `E03_ux_dark_muted` | Dark mode muted secondary labels | WCAG AA >= 4.5:1 | Fixed in Part 2F (`.dark --ats-muted: #cbd5e1`) | **PASS** (fixed) | Medium -> Fixed |
| `E04_ux_headings` | Heading hierarchy (`H1 -> H2 -> H3`) | No skipped heading levels | Fixed in Part 2F (`## 1.`, `## 2.`, `## Results`, `<h3>` subcards) | **PASS** (fixed) | Medium -> Fixed |
| `E05_ux_aria_live` | Error & result announcements | `role="alert"` / `role="status"` | Fixed in Part 2F (`role="alert" aria-live="assertive"`, `role="status" aria-live="polite"`) | **PASS** (fixed) | Medium -> Fixed |
| `E06_mobile_390px` | 390×844 mobile layout | Zero horizontal scroll (`scrollWidth <= 390`) | `scrollWidth=390`, `overflowingCount=0` | **PASS** | — |

---

## 2. Extraction Accuracy Metrics (Synthetic Ground Truth + 30 C5 Resumes)

- **Synthetic CVs (5 ground-truth templates):**
  - Heading-detection precision: **`1.0000`**
  - Heading-detection recall: **`1.0000`**
  - Years-of-experience MAE: **`0.0000` years**
  - Skill recall (against `data/skills_vocab.txt`): **`1.0000`**
- **30 random C5 resumes rendered to PDF:** **`30 / 30`** extracted cleanly (`> 50` chars each).

---

## 3. Sample Model Outputs (Short Invented Texts)

- **`Sample 1: ML-engineer CV + ML-engineer JD`**:
  - Verdict: `Potential Fit` (`No Fit: 34.22%`, `Potential Fit: 49.45%`, `Good Fit: 16.32%`), `expected_fit_index: 41.0`, `skills_count: 17`, matched: `['aws', 'docker', 'fastapi', 'git', 'lightgbm', 'machine learning', 'postgresql', 'pytest', 'python', 'scikit-learn', 'sql']`, missing: `[]`.
- **`Sample 2: retail-supervisor CV + cloud-security JD`**:
  - Verdict: `No Fit` (`No Fit: 42.18%`, `Potential Fit: 41.75%`, `Good Fit: 16.07%`), `expected_fit_index: 36.9`, `skills_count: 7`, matched: `[]`, missing: `['aws iam', 'cloud security', 'cybersecurity', 'go', 'kubernetes', 'python', 'siem', 'terraform']`.

---

## 4. Remaining Low-Severity Issues (Open, Non-Blocking)

1. **Empty JSON `gr.File` box visible on initial load** before any analysis is run (~200px placeholder under Results).
2. **Gradio default `"- or -"` dropzone separator** in light mode has ~1.91:1 contrast.
3. **Stale error card** remains visible after clicking a Sample button until `"3. Analyze Fit"` is clicked.
4. **Gradio footer `"Runs"` link** stores recent inputs/outputs client-side in browser `localStorage` (disclosed in the app footer).
