# ATS Score Prediction — End-to-End QA Report

**Branch:** `feat/app-ui`  
**Runtime Tested:** Packaged `build/hf_space/app.py` inside fresh runtime-only `.venv_app` (`torch==2.15.0+cpu`, `gradio==6.26.0`, `starlette==1.11.2`, `sentence-transformers==6.0.0`, `lightgbm==4.7.0`; install size `1200.78 MB`)  
**Raw Logs:** `docs/qa_logs/qa_results.json`, `docs/qa_logs/qa_server.log`, `docs/qa_logs/phase17_stability_privacy.json`, `docs/qa_logs/phase17_server.log`  
**Peak RSS:** `483.27 MB` (startup), `542.70 MB` (after full extraction + inference QA suite)

---

## 1. Master QA Test Table

| Test ID | Input | Expected | Actual (Numeric Result) | PASS/FAIL | Severity |
|---|---|---|---|---|---|
| `A01_single_col_pdf` | Single-column synthetic PDF CV | Valid 3-class prediction, no stack trace | `Potential Fit` (`15.4% / 49.0% / 35.6%`), `2.151s`, `529.61 MB` | **PASS** | — |
| `A02_two_col_pdf` | Two-column synthetic PDF CV (>=20 words) | Valid extraction + prediction, no stack trace | `Potential Fit` (0 stack traces; initial <20-word fixture rejected cleanly) | **PASS** | — |
| `A03_docx_tables_bullets` | DOCX with headings, tables, bullets (>=20 words) | Valid extraction + prediction, no stack trace | `No Fit` (0 stack traces; tables & bullets extracted) | **PASS** | — |
| `A04_txt` | Plain UTF-8 `.txt` CV | Valid prediction matching paste | `Potential Fit` (`15.4% / 49.0% / 35.6%`), `1.789s`, `540.19 MB` | **PASS** | — |
| `A05_scanned_pdf` | 1-page blank/image-only PDF | Reject with `"No text found (scanned CVs need OCR, not supported)"` | Error shown, `1.287s`, `540.34 MB`, 0 tracebacks | **PASS** | — |
| `A06_encrypted_pdf` | Password-protected PDF | Friendly error, no stack trace | Error shown, `1.293s`, `540.39 MB`, 0 tracebacks | **PASS** | — |
| `A07_corrupted_pdf` | Truncated/corrupted PDF bytes | Friendly error, no stack trace | Error shown, `1.282s`, `540.43 MB`, 0 tracebacks | **PASS** | — |
| `A08_txt_renamed_pdf` | Plain text renamed `.pdf` | Reject on PDF signature | Error shown, `1.277s`, `540.45 MB`, 0 tracebacks | **PASS** | — |
| `A09_zip_renamed_docx` | Generic zip renamed `.docx` | Reject missing `word/document.xml` | Error shown, `1.318s`, `540.47 MB`, 0 tracebacks | **PASS** | — |
| `A10_zero_byte` | 0-byte `.txt` file | Reject empty upload | Error shown, `1.270s`, `540.50 MB`, 0 tracebacks | **PASS** | — |
| `A11_oversized_6mb` | 6 MB `.txt` file | Reject >5 MB limit | Error shown, `1.323s`, `540.53 MB`, 0 tracebacks | **PASS** | — |
| `A12_20page_pdf` | 20-page PDF CV | Reject >10 page limit | Error shown, `1.285s`, `540.59 MB`, 0 tracebacks | **PASS** | — |
| `A13_multilingual_emoji` | Bengali + Spanish + emoji `.txt` CV | Clean UTF-8 handling, no crash | `No Fit` (`9.6% / 44.8% / 45.6%`), `1.783s`, `542.70 MB` | **PASS** | — |
| `B01_paste_vs_txt` | 200 random C5 pairs (seed 42) | Exact consistency across routes | Before fix: max diff `0.0311` at index `79` (non-idempotent soft-hyphen strip); fixed in `92ba1d0` (`normalize_extracted_text` now idempotent, diff `0.0000`) | **PASS** (fixed) | Medium -> Fixed |
| `B02_paste_vs_docx` | 200 random C5 pairs (seed 42) | Exact consistency across routes | Before fix: max diff `0.0311` (same index `79` cause); fixed in `92ba1d0` (diff `0.0000`) | **PASS** (fixed) | Medium -> Fixed |
| `B03_paste_vs_pdf` | 30 random C5 pairs (seed 42) | Report PDF extraction variance | **1 / 30 (3.33%)** changed predicted class; max prob diff `0.2604`, mean `0.0251` (PDF wrap/encoding diffs; noted in UI under Results) | **KNOWN LIMITATION** | Low (disclosed) |
| `B04_app_vs_training` | 200 random C5 pairs (`df.sample(200, random_state=42)`) vs cached training features | Parity with training pipeline | Before fix: `2 / 200` pairs affected (max cal prob diff `0.1051`, raw `0.1206`; pre-`92ba1d0` log `0.0345`). **After fix** (`_repair_pdf_soft_hyphens` restricted to PDF extraction only): **`0 / 643` resumes and `0 / 351` JDs** differ in first-256 WordPiece tokens across all 8,000 C5 pairs; 200-pair max feature diff **`7.45e-08`**, max raw/cal prob diff **`0.000000`**, class changes **`0 / 200`**; `tests/test_feature_parity.py` **PASSED**. | **PASS** (fixed) | Low -> Fixed |
| `C01_determinism` | Identical input run twice | Exact identical probabilities | `0.0000` max diff (`True`) | **PASS** | — |
| `C02_jd_swap_50` | 50 C5 pairs vs unrelated nursing JD | Mean `P(Good)` drops | Mean `P(Good)` dropped `0.2510 -> 0.1492` (`-0.1018`) | **PASS** | — |
| `C03_keyword_stuffing` | Retail CV + `"python " * 50` | Skills deduplicated; probs reported | Before: `No Fit` (`0.5690 / 0.3484 / 0.0826`); After: `No Fit` (`0.6115 / 0.3004 / 0.0881`) | **PASS** | — |
| `C04_shuffled_sections` | Reordered CV sections | Sensible output reflecting first 254 WP | `Potential Fit` (`P(Good)=0.1444` vs `0.1540` unshuffled) | **PASS** | — |
| `C05_long_cv_window` | >300-word CV | `visible_wordpieces=254`, `truncated=True` | `visible_wordpieces=254`, `truncated=True` | **PASS** | — |
| `C06_five_concurrent` | 5 concurrent `/analyze_fit` HTTP calls | All 5 succeed cleanly | `5 / 5 (100%)` HTTP 200 | **PASS** | — |
| `C07_extraction_timeout` | Simulated slow PDF (`0.5s > 0.05s`) | Friendly timeout `ParseError` | Raised `ParseError` at `0.05s` timeout | **PASS** | — |
| `D01_xss_escaping` | `<script>` + `<img onerror=...>` in CV/JD/meta | Escaped in all HTML panels | `0` unescaped `<script>` or `<img ` tags across 4 panels | **PASS** | — |
| `D02_null_bytes` | `.txt` containing `\x00` | Friendly rejection | Rejected with `Invalid TXT file: binary content detected.` | **PASS** | — |
| `D03_docx_zip_bomb` | <5 MB DOCX decompressing >30 MB | Rejected before `python-docx` | Rejected (`31 MB > 30 MB` limit) | **PASS** | — |
| `D04_pdf_10k_pages` | 10,000-page PDF | Rejected quickly without hang | Rejected (`10000 > 10` pages) in `2.19s` | **PASS** | — |
| `D05_temp_cleanup_canary` | Canary CV string + `GRADIO_TEMP_DIR` | Zero canary in logs/cache; temp files deleted | `log_has_canary=False`, `cache_has_canary=False`; `cleanup(0)` removed `100%` of `ats_export_*.json` | **PASS** | — |
| `E01_ux_dark_focus` | Keyboard Tab focus in dark theme | Visible focus ring | Fixed (`:focus-visible` `#fb923c` 2px outline + `color-scheme: dark`) | **PASS** (fixed) | Medium -> Fixed |
| `E02_ux_light_contrast` | Light mode CTA button & active tab | WCAG AA >= 4.5:1 | Fixed (`#c2410c` on `#fff` = `5.18:1`; `#9a3412` on `#fff` = `7.60:1`) | **PASS** (fixed) | Medium -> Fixed |
| `E03_ux_dark_muted` | Dark mode muted secondary labels | WCAG AA >= 4.5:1 | Fixed (`.dark --ats-muted: #cbd5e1` on `#0f0f11` = `13.2:1`) | **PASS** (fixed) | Medium -> Fixed |
| `E04_ux_headings` | Heading hierarchy (`H1 -> H2 -> H3`) | No skipped heading levels | Fixed (`0` skipped levels: `<h1>` -> `<h2>` -> `<h3>`) | **PASS** (fixed) | Medium -> Fixed |
| `E05_ux_aria_live` | Error & result announcements | `role="alert"` / `role="status"` | Fixed (`role="alert" aria-live="assertive"`, `role="status" aria-live="polite"`) | **PASS** (fixed) | Medium -> Fixed |
| `E06_mobile_390px` | 390×844 mobile layout | Zero horizontal scroll (`scrollWidth <= 390`) | `scrollWidth=390`, `overflowingCount=0` | **PASS** | — |
| `E07_dropzone_contrast` | Dropzone `"- or -"` text light & dark | WCAG AA >= 4.5:1 | Fixed (`#334155` on `#fff` = `12.6:1`; `#cbd5e1` on `#0f0f11` = `13.2:1`) | **PASS** (fixed) | Low -> Fixed |

---

## 2. Unit Checks on Templates Generated for This Test (Not an Accuracy Estimate)

- **5 synthetic CV templates with known ground truth (unit checks only, not real-world accuracy):**
  - Heading-detection precision: **`1.0000`**
  - Heading-detection recall: **`1.0000`**
  - Years-of-experience MAE: **`0.0000` years**
  - Skill recall (against `data/skills_vocab.txt`): **`1.0000`**
- **30 random C5 resumes rendered to PDF (local only, never committed):** **`30 / 30`** extracted cleanly (`> 50` chars each).

---

## 3. B01/B02 & B04 Diff Investigation (Root Cause)

### 3.1 B01/B02 Idempotency Fix (`92ba1d0`)
- **Pair index `79`** (200-pair seed 42 sample) produced max probability diff `0.0311` between paste and TXT/DOCX upload before `92ba1d0`.
- **Character-level diff:** Pass 1 (`validate_and_extract_text`) stripped trailing whitespace after `-` on `"VLCT for IC Testing- \nATE"`, producing `"VLCT for IC Testing-\nATE"`; Pass 2 (`analyze`) then matched `([A-Za-z])-\n([A-Za-z])` and merged it into `"TestingATE"`.
- **Fix (`92ba1d0`):** Reordered `normalize_extracted_text` to strip horizontal whitespace per line *before* joining soft hyphens, making normalization strictly idempotent (`n1 == n2`, regression test `test_normalize_extracted_text_is_idempotent`).

### 3.2 B04 Train/Serve Skew Audit (Why Parity Test Shows `8.01e-08` While B04 Shows `0.0345` / `0.1051`)
- **Input difference between tests:**
  - `tests/test_feature_parity.py` (50 pairs, max feature diff `8.01e-08`) passes **raw** C5 `resume_text` and `jd_text` from `C5FitOriginalAdapter.load()` (`.str.strip()` only; `src/ats/adapters/base.py:normalize_text()` is used only inside `compute_sha1()` for ID hashing, never on text embedded by `src/ats/embeddings.py:build_and_cache_document_embeddings`) directly to `extract_serving_features()`, **bypassing `analyze()` and `normalize_extracted_text()`**.
  - QA B04 runs pairs through `src/ats/serving/pipeline.py:analyze()`, which applies `src/ats/serving/parse.py:normalize_extracted_text()` before embedding.
- **Root cause (train/serve skew):** Pure whitespace collapsing does not change MiniLM WordPiece tokenization, but `normalize_extracted_text()` runs `re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", cleaned)` after stripping per-line horizontal whitespace. This deletes hyphens followed by a newline and concatenates adjacent words even when the hyphen is a dash before an indented acronym.
- **Exact character-level diff on largest-difference pairs (`df.sample(200, random_state=42)`):**
  - Affected pairs: **`2 / 200`** (same resume): sample index **`148`** (C5 row `6800`, max calibrated prob diff **`0.105118`**, raw `0.120630`, feature diff `1.737461e-02`, class `0 -> 0`) and sample index **`138`** (C5 row `3263`, max calibrated prob diff **`0.056634`**, raw `0.061428`, feature diff `1.737461e-02`, class `1 -> 1`). All other `198 / 200` pairs have feature diff `<= 6.71e-08` and calibrated prob diff `0.000000`.
  - Character diff (Resume text, within first 256 WordPiece tokens): `raw[460:465] = '-\n   '` -> `norm[457:457] = ''` (`' VLCT for IC Testing-\n   ATE\n   Programming L'` -> `' VLCT for IC TestingATE\nProgramming Lang'`).
  - Across all 8,000 C5 pairs, **7 / 643 resumes** and **0 / 351 JDs** (**93 / 8,000 pairs = 1.16%**) change first-256 WordPiece tokens under `normalize_extracted_text()`.
  - Measured class-flip impact over the 200 pairs: **`0 / 200` predicted class changes (`100.0%` agreement)**.
  - Why pre-`92ba1d0` log (`docs/qa_logs/qa_results.json`) recorded `0.0345`: before `92ba1d0`, Pass 1 did not strip horizontal spaces before the soft-hyphen regex, so `'Testing-\n   ATE'` was not merged on Pass 1; reordering in `92ba1d0` fixed B01/B02 idempotency but merged `'Testing-\n   ATE'` on Pass 1, increasing the 200-pair train/serve diff from `0.0345` to `0.1051`.
- **Fix applied (model unchanged):** Moved soft-hyphen joining (`_repair_pdf_soft_hyphens`) exclusively into `_extract_pdf_text` (`src/ats/serving/parse.py`), leaving `normalize_extracted_text` with idempotent whitespace/line-break normalization only for pasted, TXT, and DOCX text. Added regression test `test_normalize_preserves_hyphen_newline_for_non_pdf` in `tests/test_serving_parser.py` (while keeping `test_normalize_extracted_text_is_idempotent`). Post-fix verification: **`0 / 643` resumes** and **`0 / 351` JDs** differ in first-256 WordPiece IDs across all 8,000 C5 pairs; 200-pair B04 max feature diff = **`7.450581e-08`**, max raw/calibrated prob diff = **`0.000000`**, predicted class changes = **`0 / 200`**; `tests/test_feature_parity.py::test_t2_feature_parity_50_pairs` **PASSED**.

---

## 4. Remaining Issues

- **B03 (Known Limitation, Disclosed):** PDF text extraction (including PDF-only line-wrap soft-hyphen repair via `_repair_pdf_soft_hyphens`) differs from raw plain text (`1 / 30` pairs changed predicted class, max prob diff `0.2604`); disclosed in the UI under `Results`.
- **B04 (Fixed):** Non-PDF text normalization (`normalize_extracted_text`) now preserves WordPiece tokens identically to the training pipeline (`0 / 643` resumes, `0 / 351` JDs differing across 8,000 C5 pairs; `0.000000` max prob diff on 200 pairs; `tests/test_feature_parity.py` PASS).
- **System Python `starlette 0.41.3` mismatch:** Running `app.py` with system Python instead of `.venv_app` (`scripts/run_app_local.bat`) triggers Gradio 6.26.0 `HTTP_422_UNPROCESSABLE_CONTENT` 500 errors; mitigated by pinning `starlette==1.11.2` in `requirements-space.txt` and launching via `.venv_app`.
