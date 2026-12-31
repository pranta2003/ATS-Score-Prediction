# LightGBM Model Configurations & Hyperparameter Audit

This document discloses the exact LightGBM hyperparameter configurations, fold/seed assignment rules, and parameter provenance for every committed result file that feeds a report table, plus the served production model.

---

## 1. Config Tag Legend

| Config Tag | LightGBM Hyperparameters | Used In |
|---|---|---|
| **A** | `n_estimators=200`, `max_depth=5`, `num_leaves=31`, `learning_rate=0.05` | Canonical J1 sweep, S3 20-seed predictions & S3 binary tasks, single-split like-for-like bi-encoder |
| **B** | `n_estimators=300`, `max_depth=6`, `num_leaves=31`, `learning_rate=0.05`, `random_state=42` | Feature ablation (T1–T5), leakage comparison, missing statistics / S1–S2 OOF predictions, S1–S2 binary tasks, **served final model** |
| **V** | `n_estimators=100`, LightGBM defaults (`max_depth=-1`, `num_leaves=31`, `learning_rate=0.1`) | Early verification gate (`scripts/verify_c5.py`) |
| **CE-Bi** | `n_estimators=300`, `max_depth=5`, `num_leaves=31` (default), `learning_rate=0.05`, `random_state=seed` | 3-seed cross-encoder vs bi-encoder study (`scripts/run_cross_encoder_study.py`) |

---

## 2. Per-Artifact Configuration Table

| Result File / Artifact | Config Tag | Generator Script | LightGBM Parameters | Fold / Seed Assignment & Label Mapping | Parameter Origin |
|---|---|---|---|---|---|
| `reports/j1_sweep_results.json` | **A** | `scripts/run_j1_sweep.py` | `objective="multiclass"`, `num_class=3`, `n_estimators=200`, `max_depth=5`, `num_leaves=31`, `learning_rate=0.05`, `random_state=seed`, `n_jobs=-1` | S1/S2: deterministic `GroupKFold(n_splits=5)` on `resume_id` / `jd_id`, averaged over 5 model seeds (`42..46`). S3: 20 disjoint bipartition seeds (`42..61`), `ceil(0.15 * n)` resumes & JDs held out, `random_state=seed`. Alphabetical labels (`Good Fit=0, No Fit=1, Potential Fit=2`). | Origin not documented (hardcoded in `scripts/run_j1_sweep.py`; later cited as canonical J1 in `docs/PREREG_BINARY_S3.md`). |
| `reports/c5_verification_results.json` | **V** | `scripts/verify_c5.py` | `objective="multiclass"`, `num_class=3`, `n_estimators=100`, `random_state=seed`, `n_jobs=-1` (defaults: `max_depth=-1`, `num_leaves=31`, `learning_rate=0.1`) | S1/S2: deterministic `GroupKFold(n_splits=5)` (`seed=42`). S3: 5 disjoint bipartition seeds (`42..46`), `ceil(0.15 * n)` holdout, `random_state=s`. Alphabetical labels (`Good Fit=0, No Fit=1, Potential Fit=2`). | Origin not documented (hardcoded baseline in initial verification gate commit `3e04774`). |
| `reports/c5_feature_ablation_results.json` | **B** | `scripts/run_c5_feature_ablation.py` | `objective="multiclass"`, `num_class=3`, `n_estimators=300`, `max_depth=6`, `num_leaves=31`, `learning_rate=0.05`, `random_state=42`, `n_jobs=2` | S1/S2: deterministic `GroupKFold(n_splits=5)` (`random_state=42`). S3: 20 disjoint bipartition seeds (`42..61`), `int(0.15 * n)` (floor) holdout, fixed `random_state=42` for LightGBM. Ordinal labels (`No Fit=0, Potential Fit=1, Good Fit=2`). | Origin not documented (hardcoded in commit `e8e1084`; differs from J1 `200/5` without an ADR). |
| `results/leakage_comparison_results.json` | **B** | `scripts/run_leakage_comparison.py` | `objective="multiclass"`, `num_class=3`, `n_estimators=300`, `max_depth=6`, `num_leaves=31`, `learning_rate=0.05`, `random_state=42`, `n_jobs=-1` | Random: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. S1/S2: deterministic `GroupKFold(n_splits=5)` on `resume_id` / `jd_id`. Ordinal labels (`No Fit=0, Potential Fit=1, Good Fit=2`). | Copied from Config B (`scripts/run_c5_feature_ablation.py`); original motivation for `300/6` vs `200/5` not documented. |
| `results/missing_statistics.json` | **B** | `scripts/compute_missing_statistics.py` | `objective="multiclass"`, `num_class=3`, `n_estimators=300`, `max_depth=6`, `num_leaves=31`, `learning_rate=0.05`, `random_state=42`, `n_jobs=-1` | S1/S2: deterministic `GroupKFold(n_splits=5)` on `resume_id` / `jd_id`; generates `results/c5_lightgbm_oof_predictions.parquet` and `cache/s2_resume_only_oof_probs_*.npy` locally. Ordinal labels (`No Fit=0, Potential Fit=1, Good Fit=2`). | Comment in `scripts/compute_missing_statistics.py` line 162 states: *"Exact frozen LightGBM parameters from run_c5_feature_ablation.py"*. |
| `results/binary_tasks_results.json` | **B** | `scripts/compute_binary_tasks.py` | No model fitted; consumes `results/c5_lightgbm_oof_predictions.parquet` produced by `scripts/compute_missing_statistics.py` (**Config B**: `300/6/31/0.05`). | S1/S2: pooled 8,000 OOF predictions from `GroupKFold(n_splits=5)`; 1,000-resample cluster bootstrap on `resume_id` (S1) / `jd_id` (S2), `seed=42`. | Inherited from `results/c5_lightgbm_oof_predictions.parquet` (Config B). |
| `results/s3_predictions_summary.json` | **A** | `scripts/run_s3_predictions.py` | `objective="multiclass"`, `num_class=3`, `n_estimators=200`, `max_depth=5`, `num_leaves=31`, `learning_rate=0.05`, `random_state=s`, `n_jobs=-1` | S3: 20 disjoint bipartition seeds (`42..61`), `ceil(0.15 * n)` holdout, `random_state=s`; writes `results/s3_predictions.parquet` (`n=3,610`). Ordinal labels (`No Fit=0, Potential Fit=1, Good Fit=2`). | Explicitly matched to canonical J1 (`scripts/run_j1_sweep.py`) per `docs/PREREG_BINARY_S3.md`. |
| `results/s3_binary_tasks_results.json` | **A** | `scripts/compute_s3_binary_tasks.py` | No model fitted; consumes `results/s3_predictions.parquet` produced by `scripts/run_s3_predictions.py` (**Config A**: `200/5/31/0.05`). | S3: pooled 20-seed predictions (`n=3,610`); 1,000-resample cluster bootstrap on `resume_id` (primary) and `jd_id` (secondary, wider, used in tables), `seed=42`. | Inherited from `results/s3_predictions.parquet` (Config A). |
| `models/c5_lightgbm_final_meta.json` (served model) | **B** | `scripts/train_final_model.py` | `objective="multiclass"`, `num_class=3`, `n_estimators=300`, `max_depth=6`, `num_leaves=31`, `learning_rate=0.05`, `random_state=42`, `n_jobs=-1` | Fitted once on all 8,000 C5 pairs (`lightgbm==4.7.0`, local CPU); temperature `T=1.89` (median S2 outer-fold temperature from `results/missing_statistics.json`). Ordinal labels (`No Fit=0, Potential Fit=1, Good Fit=2`). | Copied from Config B (`compute_missing_statistics.py` / `run_c5_feature_ablation.py`). Note: `docs/KAGGLE_RUNS.md` erroneously describes this as J1 hyperparameters; it is Config B (`300/6`), not Config A (`200/5`). |
| `reports/ce_vs_bi_results.json` | **CE-Bi** | `scripts/run_cross_encoder_study.py` | `objective="multiclass"`, `num_class=3`, `n_estimators=300`, `max_depth=5`, `num_leaves=31` (default), `learning_rate=0.05`, `random_state=seed`, `n_jobs=-1` | S2: `GroupShuffleSplit(test_size=0.2)` on `jd_id`; S3: 20% disjoint resumes & JDs; 3 split seeds (`42, 43, 44`). Evaluated on T2 Dense + TF-IDF cosine (`1,538-d`). | Origin not documented (hardcoded in commit `1f987be`). |
| `reports/like_for_like_biencoder.json` | **A** | `scripts/evaluate_like_for_like_biencoder.py` | `objective="multiclass"`, `num_class=3`, `n_estimators=200`, `max_depth=5`, `num_leaves=31`, `learning_rate=0.05`, `random_state=42`, `n_jobs=-1` | S2: `GroupShuffleSplit(test_size=0.2, random_state=42)` (`n=1,259`); S3: 20% disjoint holdout (`seed=42`, `n=272`). Evaluated on T2 Dense + late interaction. | Matched to J1 Config A (`200/5`). |

*(Note: Unused YAML templates `configs/c5_s1_lightgbm.yaml`, `configs/c5_s2_lightgbm.yaml`, `configs/c5_s3_lightgbm.yaml` specify `n_estimators=250, max_depth=6, num_leaves=31, learning_rate=0.05`; none of the committed C5 result JSONs above were generated by `scripts/run_experiment.py` with those YAMLs.)*

---

## 3. Observed Metric Differences Between Config A (200/5) and Config B (300/6)

All comparisons below are read directly from committed result files (no new runs):

| Scenario | Metric | Config A (`j1_sweep_results.json`) | Config B (`c5_feature_ablation` / `leakage_comparison` / `binary_tasks` OOF) | Largest Observed Diff (B − A) |
|---|---|---|---|---|
| **S1: Cold-Resume** | Accuracy | `66.03%` (`0.66025`) | `66.58%` (Abl) / `66.16%` (Leak) / `66.50%` (OOF) | **+0.55 pp** (`66.03%` vs `66.58%`; `+0.48 pp` vs OOF `66.50%`) |
| **S1: Cold-Resume** | Macro-F1 | `63.13%` (`0.63131`) | `63.74%` (Abl) / `63.40%` (Leak) / `63.85%` (OOF) | **+0.72 pp** (`63.13%` vs `63.85%`) |
| **S1: Cold-Resume** | Macro ROC-AUC | `0.8317` | `0.8315` (Abl) / `0.8307` (Leak) / `0.8351` (OOF) | **+0.0034** (`0.8317` vs `0.8351`) |
| **S2: Cold-JD** | Accuracy | `55.45%` (`0.55450`) | `55.99%` (Abl) / `56.20%` (Leak) / `55.59%` (OOF) | **+0.75 pp** (`55.45%` vs `56.20%`) |
| **S2: Cold-JD** | Macro-F1 | `43.84%` (`0.43843`) | `44.97%` (Abl) / `45.70%` (Leak) / `44.32%` (OOF) | **+1.86 pp** (`43.84%` vs `45.70%`) |
| **S2: Cold-JD** | Macro ROC-AUC | `0.7267` | `0.7290` (Abl) / `0.7294` (Leak) / `0.7180` (OOF) | **-0.0087** (`0.7267` vs `0.7180`; `+0.0027` vs `0.7294`) |
| **S3: Double-Cold (20 seeds)** | Accuracy | `51.15%` (`0.51152`) | `51.66%` (Abl) | **+0.51 pp** (`51.15%` vs `51.66%`) |
| **S3: Double-Cold (20 seeds)** | Macro-F1 | `37.51%` (`0.37506`) | `38.46%` (Abl) | **+0.95 pp** (`37.51%` vs `38.46%`) |
| **S3: Double-Cold (20 seeds)** | Macro ROC-AUC | `0.6691` | `0.6704` (Abl) | **+0.0014** (`0.6691` vs `0.6704`) |

Across all committed result files, the largest observed accuracy difference between Config A (`200/5`) and Config B (`300/6`) is **+0.75 pp on S2** (`55.45%` vs `56.20%`; `+0.55 pp` on S1, `+0.51 pp` on S3), and the largest Macro-F1 difference is **+1.86 pp on S2** (`43.84%` vs `45.70%`). Minor run-to-run variance even within Config B (`66.58%` / `66.16%` / `66.50%` on S1; `55.99%` / `56.20%` / `55.59%` on S2) also reflects `lightgbm` version (`4.6.0` on Kaggle vs `4.7.0` locally), thread count (`n_jobs=2` vs `-1`), and local vs Kaggle embedding cache floating-point differences.

---

## 4. Hyperparameter Search Audit (Did Any HPO Touch C5 Test Folds?)

**No hyperparameter search (`Optuna`, `GridSearchCV`, `RandomizedSearchCV`, `Hyperopt`, or `BayesSearchCV`) was ever executed on C5 or touched any C5 test fold.**

Verification command and raw output on `chore/phase14`:

```text
$ git grep -n -i -E "optuna|gridsearch|randomizedsearch|hyperopt|bayessearch|param_grid|param_distributions" -- src/ scripts/ configs/ docs/ harness/ reports/ results/
docs/KAGGLE_PROBE.md:49:| `optuna` | 5.0.0 | 5.0.0 | 4.2.1 | Ready |
harness/AGENT_RULES.md:10:  - Permitted tasks: all sweeps, multi-seed benchmarks (J1), feature ablations (J2), transformer fine-tuning / cross-encoders (J3), Optuna searches (J4).
reports/probe_cpu_results.json:34:    "optuna": "5.0.0",
reports/probe_results.json:37:    "optuna": "5.0.0",
scripts/kaggle_probe_script.py:68:        "optuna",
```

Repository-wide history search (`git log --all --oneline -S "GridSearch"` / `"RandomizedSearch"` / `"create_study"`) returns only a single pre-C5 notebook commit (`80437be`, 2026-08-31, `ats-score-prediction-project.ipynb` on the legacy Control dataset). Planned job `J4` (Optuna search) was never run.
