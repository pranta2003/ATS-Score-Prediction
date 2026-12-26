# Repository Cleanup Plan (Plan Only — No Deletions Executed)

**Branch:** `docs/cleanup-plan`  
**Date:** 2026-12-26  
**Scope:** Classification of all 197 tracked files (`git ls-files`), 0 ignored-but-tracked files (`git ls-files -i -c --exclude-standard`), all untracked/ignored local directories, external Phase 1/Downloads artifacts, and open PRs/branches.

---

## 1. Classification Summary

### A. `KEEP-core` (Must Never Be Deleted)
- **Root config & serving:** `.gitattributes`, `.gitignore`, `.python-version`, `README.md`, `app.py`, `pytest.ini`, `requirements.txt`, `requirements-dev.txt`
- **CI workflows:** `.github/workflows/python-app.yml`, `.github/workflows/heavy-tests.yml`
- **Production model & metadata:** `models/c5_lightgbm_final.joblib`, `models/c5_lightgbm_final_meta.json`
- **Source package (`src/` — 19 files):** `src/ats/__init__.py`, `src/ats/audit.py`, `src/ats/embeddings.py`, `src/ats/evaluation.py`, `src/ats/modeling.py`, `src/ats/provenance.py`, `src/ats/rubric.py`, `src/ats/adapters/*` (9 files), `src/ats/serving/*` (3 files: `__init__.py`, `parse.py`, `pipeline.py`)
- **Governance & manifest (`harness/` — 5 files):** `harness/AGENT_RULES.md`, `harness/ARTIFACT_MANIFEST.json`, `harness/CLAIMS.md`, `harness/DECISIONS.md`, `harness/TASK_BOARD.md`
- **Tests (`tests/` — 18 files):** All CI and heavy verification tests (`test_adapters.py`, `test_app_qa.py`, `test_artifact_manifest.py`, `test_c2_ablation.py`, `test_c5_feature_ablation.py`, `test_ce_study.py`, `test_claims.py`, `test_cross_encoder.py`, `test_experiment_runner.py`, `test_feature_parity.py`, `test_gradio_smoke.py`, `test_judge_packet.py`, `test_kaggle_bridge.py`, `test_rubric_scorer.py`, `test_rubric_validation.py`, `test_serving_parser.py`, `test_t3_features.py`, `conftest.py`)
- **Split IDs (`splits/` — 6 files):** `c5_S2_seed42.json`, `c5_S2_seed43.json`, `c5_S2_seed44.json`, `c5_S3_seed42.json`, `c5_S3_seed43.json`, `c5_S3_seed44.json`
- **Configs (`configs/` — 10 files) & Scripts (`scripts/` — 26 files):** All experiment/reproduction/serving scripts and YAML configs
- **Documentation (`docs/` — 11 files):** `CI_DIAGNOSIS.md`, `CLEANUP_PLAN.md`, `HF_SPACES_GUIDE.md`, `KAGGLE_PROBE.md`, `KAGGLE_RUNS.md`, `MISSING_STATISTICS.md`, `PAPER_CORRECTIONS.md`, `PAPER_OUTLINE.md`, `PREREG_BINARY.md`, `RELATED_RESULTS.md`, `RENDER_DIAGNOSIS.md`
- **Repro notebook (`notebooks/` — 1 file):** `notebooks/reproduce_paper_results.ipynb`
- **External credentials (outside repo):** `C:\Users\Hp\.kaggle` (`access_token`, `credentials.json`) — **NEVER delete**

### B. `KEEP-results` (Cited by `PAPER_NUMBERS.md` or `JUDGE_PACKET.md`)
- **`reports/` (35 files):** `JUDGE_PACKET.md`, `PAPER_NUMBERS.md`, `LEAKAGE_COMPARISON.md`, `MISSING_STATISTICS.md`, `DATASET_TRIAGE.md`, `PHASE3_REPORT.md`, `C2_RUBRIC_ABLATION.md`, `C5_FEATURE_ABLATION.md`, `CROSS_ENCODER.md`, `T3_INVESTIGATION.md`, `baseline_audit_report.json`, `c2_ablation_results.json`, `c5_feature_ablation_results.json`, `c5_verification_results.json`, `ce_vs_bi_results.json`, `cross_encoder_results.json`, `j1_sweep_results.json`, `like_for_like_biencoder.json`, `probe_results.json`, `rubric_validation_results.json`, `triage_results/*`, `figures/fig1..fig4.png`
- **`results/` (52 tracked files):** `binary_tasks_results.json`, `c5_leakage_oof_predictions.parquet`, `c5_lightgbm_oof_predictions.parquet`, `leakage_comparison_results.json`, `missing_statistics.json`, `c5_feature_ablation/*`, `c5_verification/*`, `ce_vs_bi/*`, `cross_encoder/*`, `j1_sweep/*`

### C. `ARCHIVE` (Move to `legacy/` — Only After Merging #30 & #27)
| Path | Target | Reference Evidence (`git grep`) |
|---|---|---|
| `ats-score-prediction-project.ipynb` | `legacy/ats-score-prediction-project.ipynb` | 0 references in `.github/`, `scripts/`, `src/`, `tests/`, `docs/`, `reports/` |
| `ats_xgboost_model.pkl` | `legacy/ats_xgboost_model.pkl` | Referenced only by `scripts/profile_inference_memory.py:48,69,105` (historical Phase 1 XGBoost profiler; archive together) |
| `scripts/profile_inference_memory.py` | `legacy/profile_inference_memory.py` | Historical Phase 1 XGBoost memory profiler; not imported by `app.py` or `tests/` |
| `C:\Users\Hp\Downloads\ats_v2\` (scripts & reports only, **not** `.npy` caches) | **COPY** to `analysis/phase1/` first | Preserves Phase 1 scripts (`00..09`, `build_embeddings.py`, `preprocess.py`) and `reports/` in git before removing `Downloads\ats_v2` |

### D. `DELETE` (Safe to Remove Later — Untracked/Ignored/External Clutter)
| Path | Size / Count | Reference Evidence |
|---|---:|---|
| `scratch/` (incl. `ci_proof_venv/` 447.37 MB, `kaggle_check_probe/`, 9 `*.py` scripts) | 447.42 MB | 0 references in `src/`, `scripts/`, `tests/`, `.github/` |
| `scratch_compare_prs.py`, `scratch_measure_latency.py`, `scratch_test_5pairs.py` | < 0.01 MB | 0 references in `src/`, `scripts/`, `tests/`, `.github/` |
| `.kilocodeignore`, `.rooignore` | < 0.01 MB | 0 references anywhere in repo (IDE clutter) |
| `results/failed_c5_scen_lightgbm_c3e03ea7/`, `results/failed_leakage_v2/` | 0.78 MB | Untracked failed Kaggle staging copies; 0 references |
| `results/c5_scen_lightgbm_c3e03ea7/` (incl. 2 duplicate `c5_leakage_oof_predictions.parquet` files) | 1.16 MB | Untracked duplicate of tracked `results/c5_leakage_oof_predictions.parquet` |
| `results/c5_s1_cold_resume_lightgbm_*` (untracked run folders) | ~0.15 MB | Untracked local test runs; 0 references |
| `cache/` (`cache/embeddings/*.npy`, 84.97 MB) | 84.97 MB | **KEEP until paper is submitted** (regenerable from `src/ats/embeddings.py`, keep locally until submission) |
| `.kaggle_kernels/` | 1.72 MB | Git-ignored Kaggle staging bundles; **before deleting**, resolve `harness/ARTIFACT_MANIFEST.json` entry `.kaggle_kernels/probe_cpu_out/probe_results.json` (move to `reports/` with same SHA-256 `03fb8f6e...` or drop entry) |
| `C:\Users\Hp\Downloads\ats-score-prediction-project.ipynb`, `ats-score-prediction-project (1).ipynb` | 0.16 MB | Older duplicate copies of tracked `ats-score-prediction-project.ipynb` |

### E. `KEEP-external` (Never Delete — Move to `ATS_DATA_DIR`, Then Archive)
| Path | Size | Action / Evidence |
|---|---:|---|
| `C:\Users\Hp\Downloads\train.csv`, `validation.csv` | 51.50 MB | **NEVER DELETE.** Move into `ATS_DATA_DIR` (`<repo>/data/`), then archive a backup copy; `src/ats/adapters/control.py` reads from `ATS_DATA_DIR`. |

---

## 2. Branches & Open PRs (Only After PR #30 and PR #27 Merge)

- **14 local-only branches** (all verified ancestors of `origin/*`; 0 unpushed unique commits):
  `chore/kaggle-organization`, `chore/reports-and-final-docs`, `docs/dataset-triage`, `docs/final-reconciliation`, `docs/paper-package`, `exp/c5-verification`, `exp/dataset-triage`, `exp/j1-c5-sweep`, `feat/app-v2-qa`, `feat/rubric-scorer`, `fix/ci`, `fix/missing-statistics`, `fix/report-integrity`, `fix/t3-investigation`
- **PRs #17–#29:** Close/delete remote branches **only after** PR #30 (`release/final-package`) and PR #27 (`feat/app-final-model`) are merged into `main`.

---

## 3. Proposed `.gitignore` Additions

```gitignore
# Scratch, virtual environments, and failed local/Kaggle runs
scratch/
*venv*/
results/failed_*/
results/c5_s1_cold_resume_lightgbm_*/
results/c5_scen_lightgbm_*/
```

---

## 4. Exact Cleanup Commands (Execute Later, One Commit Per Category; PowerShell + Git)

```powershell
# Category 0 (External Data — NEVER DELETE): Move CSVs into ATS_DATA_DIR (<repo>\data\) and archive
New-Item -ItemType Directory -Force data | Out-Null
Move-Item "C:\Users\Hp\Downloads\train.csv", "C:\Users\Hp\Downloads\validation.csv" "data\"

# Category 1: Copy Phase 1 scripts & reports into analysis/phase1/ (exclude .npy caches)
New-Item -ItemType Directory -Force analysis\phase1\scripts, analysis\phase1\reports | Out-Null
Copy-Item "C:\Users\Hp\Downloads\ats_v2\scripts\*.py" "analysis\phase1\scripts\"
Copy-Item -Recurse "C:\Users\Hp\Downloads\ats_v2\reports\*" "analysis\phase1\reports\"
git add analysis/phase1
git commit -m "docs(phase1): archive Phase 1 scripts and reports under analysis/phase1"

# Category 2: Archive legacy Phase 1 root artifacts
New-Item -ItemType Directory -Force legacy | Out-Null
git mv ats-score-prediction-project.ipynb legacy/ats-score-prediction-project.ipynb
git mv ats_xgboost_model.pkl legacy/ats_xgboost_model.pkl
git mv scripts/profile_inference_memory.py legacy/profile_inference_memory.py
git commit -m "chore(archive): move legacy Phase 1 notebook and XGBoost artifacts to legacy/"

# Category 3: Update .gitignore (after adding entries above)
git add .gitignore
git commit -m "chore(gitignore): ignore scratch/, *venv*/, and failed/untracked run folders"

# Category 4: Resolve .kaggle_kernels manifest entry BEFORE removing .kaggle_kernels/ (keep cache/ until paper submission)
Copy-Item ".kaggle_kernels\probe_cpu_out\probe_results.json" "reports\probe_cpu_results.json"
# Update harness/ARTIFACT_MANIFEST.json path to reports/probe_cpu_results.json (same SHA-256) before deleting .kaggle_kernels/
Remove-Item -Recurse -Force -WhatIf scratch\, scratch_compare_prs.py, scratch_measure_latency.py, scratch_test_5pairs.py, .kilocodeignore, .rooignore, results\failed_*, results\c5_scen_lightgbm_c3e03ea7, results\c5_s1_cold_resume_lightgbm_*, .kaggle_kernels\

# Category 5: Delete merged local-only branches (ONLY after #30 and #27 merge)
# git branch -d chore/kaggle-organization chore/reports-and-final-docs docs/dataset-triage docs/final-reconciliation docs/paper-package exp/c5-verification exp/dataset-triage exp/j1-c5-sweep feat/app-v2-qa feat/rubric-scorer fix/ci fix/missing-statistics fix/report-integrity fix/t3-investigation
```
