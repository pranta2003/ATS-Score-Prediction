# Reproducibility Guide (Clean-Clone & Provenance)

This guide documents the exact commands to reproduce and verify all reports, tests, and artifact hashes in a clean clone on Python `3.13` (`.python-version`) without Kaggle access, and lists which upstream artifacts require external datasets or Kaggle compute.

---

## 1. Clean-Clone Verification Commands (Laptop, No Kaggle)

```powershell
# 1. Clone (works under Windows default core.autocrlf=true thanks to .gitattributes)
git clone -c core.autocrlf=true https://github.com/pranta2003/ATS-Score-Prediction ats_clean_clone
cd ats_clean_clone

# 2. Check out chore/phase14 and merge feat/app-ui locally (no push)
git checkout chore/phase14
git merge origin/feat/app-ui --no-edit

# 3. Create a Python 3.13 virtual environment and install requirements-dev.txt alone
python -m venv .venv_clean
.venv_clean\Scripts\python.exe -m pip install -r requirements-dev.txt

# 4. Run all fast unit tests (including test_artifact_manifest)
.venv_clean\Scripts\python.exe -m pytest -m "not heavy" -q

# 5. Regenerate all derived documents & summaries via the single idempotent entrypoint
.venv_clean\Scripts\python.exe scripts/make_all.py

# 6. Confirm zero drift against committed outputs
git diff --stat
```

*(To install the local pre-push test gate: run `scripts\install_hooks.bat`, which configures `core.hooksPath=.githooks`.)*

---

## 2. What Can Be Regenerated Locally vs. What Requires Data or Kaggle

| Output / Artifact | Regenerable Offline on Laptop? | Requirement / Upstream Provenance |
|---|---|---|
| `reports/PAPER_NUMBERS.md`, `reports/JUDGE_PACKET.md`, `models/benchmark_summary.json`, `README.md` | **Yes** (`python scripts/make_all.py`) | Committed JSONs in `reports/` and `results/` (0 bytes diff) |
| `results/binary_tasks_results.json`, `results/s3_binary_tasks_results.json` | **Yes** (~30 s) | Committed OOF predictions `results/c5_lightgbm_oof_predictions.parquet` and `results/s3_predictions.parquet` (`scripts/compute_binary_tasks.py`, `scripts/compute_s3_binary_tasks.py`) |
| `reports/triage_results/control*.json` | Needs local CSVs | Requires `train.csv` and `validation.csv` from Hugging Face (`0xnbk/resume-ats-score-v1-en`) placed in `<repo>/data` or `ATS_DATA_DIR` |
| `reports/j1_sweep_results.json`, `reports/c5_verification_results.json`, `reports/c5_feature_ablation_results.json`, `results/leakage_comparison_results.json`, `results/s3_predictions.parquet` | Needs Kaggle CPU + HF dataset | Committed copies were produced on Kaggle Cloud (exact kernel slugs & SHA-256 hashes audited in `harness/ARTIFACT_MANIFEST.json` and `docs/ARTIFACT_VERIFICATION.txt`) |
| `reports/ce_vs_bi_results.json`, `reports/cross_encoder_results.json` | Needs Kaggle T4 GPU | Committed copies produced on Kaggle 2×T4 GPU (`prantakumerpandit390/ats-c5-scen-mod-bd47431f`, ~527 s) |
| `models/c5_lightgbm_final.joblib` & `models/c5_lightgbm_final_meta.json` | Needs HF C5 dataset + embeddings | Trained on full 8,000-pair C5 (`cnamuangtoun/resume-job-description-fit`) with `all-MiniLM-L6-v2` embeddings and LightGBM `4.7.0` |
