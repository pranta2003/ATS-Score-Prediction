# Reproducibility Guide (Clean-Clone & Provenance)

This guide documents the exact commands tested in a clean clone (`C:\Users\Hp\Backups\ats_clean_clone`) on Python `3.13` (`.python-version`) without Kaggle access, the findings observed, and which upstream artifacts require external datasets or Kaggle compute to regenerate from scratch.

---

## 1. Clean-Clone Verification Commands (Laptop, No Kaggle)

```powershell
# 1. Clone with LF line endings preserved on Windows (prevents CRLF SHA-256 drift on JSON artifacts)
git clone -c core.autocrlf=false https://github.com/pranta2003/ATS-Score-Prediction ats_clean_clone
cd ats_clean_clone

# 2. Check out chore/phase14 and merge feat/app-ui locally (no push)
git checkout chore/phase14
git merge origin/feat/app-ui --no-edit

# 3. Create a Python 3.13 virtual environment
python -m venv .venv_clean
# Full CI-equivalent environment (includes torch/transformers for test_feature_parity.py collection):
.venv_clean\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
# Lightweight laptop alternative (no PyTorch download; pair with --ignore=tests/test_feature_parity.py):
# .venv_clean\Scripts\python.exe -m pip install -r requirements-dev.txt scikit-learn joblib gradio==6.26.0 starlette==1.11.2

# 4. Run fast unit tests
.venv_clean\Scripts\python.exe -m pytest -m "not heavy" -q
# (If using the lightweight alternative above: add --ignore=tests/test_feature_parity.py)

# 5. Regenerate summary documents & app benchmark panel from committed result files
.venv_clean\Scripts\python.exe scripts/make_judge_packet.py
.venv_clean\Scripts\python.exe scripts/build_benchmark_summary.py
.venv_clean\Scripts\python.exe scripts/update_paper_numbers_binary.py
.venv_clean\Scripts\python.exe scripts/generate_readme.py

# 6. Check for any drift against committed outputs
git diff --stat
```

---

## 2. Clean-Clone Audit Findings (Observed 2026-12-29)

1. **`reports/JUDGE_PACKET.md` and `models/benchmark_summary.json`:** Regenerated with **0 bytes diff** (`make_judge_packet.py` and `build_benchmark_summary.py` are fully deterministic from committed JSONs).
2. **`scripts/generate_paper_numbers.py` vs committed `reports/PAPER_NUMBERS.md`:** Running the legacy `scripts/generate_paper_numbers.py` produces `1 file changed, 6 insertions(+), 37 deletions(-)` because that script still uses the Phase 11 template and predates the Phase 14–17 additions (Section 4 primary outer-fold ECE mean±SD, Section 5 rubric sample counts, Section 6 token-visibility fractions, Section 7 binary tasks updated by `scripts/update_paper_numbers_binary.py`, and Section 8 S1/S2 reconciliation). Use `scripts/update_paper_numbers_binary.py` to refresh Section 7 without overwriting Sections 4–6 and 8.
3. **`requirements-dev.txt` alone:** Installing *only* `requirements-dev.txt` omits runtime dependencies (`gradio`, `joblib`, `scikit-learn`, `transformers`), causing 4 pytest collection errors (`test_app_qa.py`, `test_serving_parser.py`, `test_t3_features.py`, `test_feature_parity.py`). Installing `requirements.txt` + `requirements-dev.txt` (as in `.github/workflows/ci.yml`) resolves all imports.
4. **Windows `core.autocrlf=true`:** Without `-c core.autocrlf=false`, Git checks out `reports/c2_ablation_results.json` with CRLF, triggering a SHA-256 mismatch in `tests/test_artifact_manifest.py` (`e3e18fb0...` vs LF `9bf1d024...`).

---

## 3. What Can Be Regenerated Locally vs. What Requires Data or Kaggle

| Output / Artifact | Regenerable Offline on Laptop? | Requirement / Upstream Provenance |
|---|---|---|
| `reports/JUDGE_PACKET.md`, `models/benchmark_summary.json`, `README.md`, `reports/PAPER_NUMBERS.md` (Sec 7) | **Yes** | Committed JSONs in `reports/` and `results/` |
| `results/binary_tasks_results.json`, `results/s3_binary_tasks_results.json` | **Yes** (~30 s) | Committed OOF predictions `results/c5_lightgbm_oof_predictions.parquet` and `results/s3_predictions.parquet` (`scripts/compute_binary_tasks.py`, `scripts/compute_s3_binary_tasks.py`) |
| `reports/triage_results/control*.json` | Needs local CSVs | Requires `train.csv` and `validation.csv` from Hugging Face (`0xnbk/resume-ats-score-v1-en`) placed in `<repo>/data` or `ATS_DATA_DIR` |
| `reports/j1_sweep_results.json`, `reports/c5_verification_results.json`, `reports/c5_feature_ablation_results.json`, `results/leakage_comparison_results.json`, `results/s3_predictions.parquet` | Needs Kaggle CPU + HF dataset | Committed copies were produced on Kaggle Cloud (exact kernel slugs & SHA-256 hashes audited in `harness/ARTIFACT_MANIFEST.json` and `docs/ARTIFACT_VERIFICATION.txt`) |
| `reports/ce_vs_bi_results.json`, `reports/cross_encoder_results.json` | Needs Kaggle T4 GPU | Committed copies produced on Kaggle 2×T4 GPU (`prantakumerpandit390/ats-c5-scen-mod-bd47431f`, ~527 s) |
| `models/c5_lightgbm_final.joblib` & `models/c5_lightgbm_final_meta.json` | Needs HF C5 dataset + embeddings | Trained on full 8,000-pair C5 (`cnamuangtoun/resume-job-description-fit`) with `all-MiniLM-L6-v2` embeddings and LightGBM `4.7.0` |
