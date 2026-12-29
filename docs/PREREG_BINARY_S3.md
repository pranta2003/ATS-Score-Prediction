> **Amendments:** Post-registration changes to Task 2 primary score and S3 bootstrap clustering are logged in [`docs/PREREG_AMENDMENTS.md`](PREREG_AMENDMENTS.md).

# Pre-Registration: S3 Double-Cold Binary & 3-Class Evaluation on C5

**Date:** 2026-12-26  
**Branch:** `chore/phase14`  
**Status:** Pre-registered **before** executing Kaggle CPU job `prantakumerpandit390/ats-c5-s3-predictions-cpu`.

---

## 1. Protocol & Purpose

Re-run the canonical J1 Scenario S3 (Double-Cold, 20 independent seeds `42..61`, 15% disjoint resume and JD holdout per seed, T2 Dense features, canonical J1 LightGBM hyperparameters: `n_estimators=200`, `max_depth=5`, `num_leaves=31`, `learning_rate=0.05`, `random_state=seed`) on Kaggle CPU **solely to save per-seed test predictions** (`results/s3_predictions.parquet`).

---

## 2. Tasks & Metrics

1. **Task 1 — 3-Class (Primary, Unchanged):** `No Fit` (0), `Potential Fit` (1), `Good Fit` (2).
2. **Task 2 — Binary: Good Fit vs. No Fit:** `Potential Fit` rows excluded (disclosed); score = `P(Good Fit) / (P(Good Fit) + P(No Fit))`, threshold `0.5`.
3. **Task 3 — Binary: Fit vs. No Fit:** `Potential Fit` + `Good Fit` merged as `1` vs `No Fit` (`0`); score = `P(Potential Fit) + P(Good Fit)`, threshold `0.5`.

Metrics for each task: **Accuracy**, **Balanced Accuracy**, **Macro-F1**, **ROC-AUC** (OvR macro for 3-class; binary ROC-AUC for Tasks 2 & 3).

---

## 3. Pooling, CIs, and Baselines

- **Pooling:** All 20 seeds' test-set predictions are pooled and evaluated with a **1,000-resample cluster bootstrap** (clustered by `(seed, resume_id)` so each seed's disjoint entity group is respected).
- **Baselines:** **Majority class** (per-seed training-set mode). **JD-prior and resume-prior baselines are undefined for S3** because both resumes and job descriptions in the S3 test set are strictly unseen in training.
- **Consistency Check:** Verify that the 3-class pooled/mean S3 accuracy and AUC match the canonical J1 S3 sweep (`reports/j1_sweep_results.json`: Acc `0.5115`, Macro-F1 `0.3751`, AUC `0.6691`) within 1 percentage point.
