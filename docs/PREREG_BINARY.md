> **Amendments:** Post-registration clarifications and amendments are logged in [`docs/PREREG_AMENDMENTS.md`](PREREG_AMENDMENTS.md).

# Pre-Registration: Binary Reformulations & 3-Class Comparison on C5

**Date:** 2026-12-26  
**Branch:** `chore/phase14`  
**Status:** Pre-registered **before** computing binary task metrics from saved out-of-fold (OOF) predictions (`results/c5_lightgbm_oof_predictions.parquet`).

---

## 1. Tasks Defined

1. **Task 1 — 3-Class (Primary, Unchanged):**
   - Classes: `No Fit` (0), `Potential Fit` (1), `Good Fit` (2).
   - Predictions: `argmax` of saved OOF probabilities `[P(No Fit), P(Potential Fit), P(Good Fit)]`.
2. **Task 2 — Binary: Good Fit vs. No Fit (`Potential Fit` Excluded):**
   - Subset: All C5 rows with `y_true in {0, 2}`; `Potential Fit` (`y_true == 1`) rows are **excluded** (and sample count disclosed).
   - Positive class: `Good Fit` (1); Negative class: `No Fit` (0).
   - Continuous score: `P(Good Fit)` (and conditional probability `P(Good Fit) / (P(Good Fit) + P(No Fit))` with decision threshold `0.5`, equivalent to `P(Good Fit) >= P(No Fit)`).
3. **Task 3 — Binary: Fit vs. No Fit (`Potential Fit` + `Good Fit` Merged):**
   - All 8,000 C5 pairs retained.
   - Positive class: `Fit` (`Potential Fit` or `Good Fit`, `y_true in {1, 2}`); Negative class: `No Fit` (`y_true == 0`).
   - Continuous score: `P(Potential Fit) + P(Good Fit)` with decision threshold `0.5`.

---

## 2. Metrics & Confidence Intervals

For every task (1, 2, 3), report:
- **Accuracy**
- **Balanced Accuracy**
- **Macro-F1**
- **ROC-AUC** (One-vs-Rest macro ROC-AUC for 3-class; binary ROC-AUC for Tasks 2 and 3)

Uncertainty: **95% cluster-bootstrap confidence intervals** (1,000 resamples):
- **S1 (Cold-Resume):** clustered by `resume_id`.
- **S2 (Cold-JD):** clustered by `jd_id`.

---

## 3. Scenarios & Baselines

- **Scenarios:** `S1 (Cold-Resume)` and `S2 (Cold-JD)` from saved OOF predictions in `results/c5_lightgbm_oof_predictions.parquet`. **S3 (Double-Cold) is not evaluated** because per-seed saved OOF predictions do not exist for the 20-seed LightGBM sweep.
- **Baselines:**
  - **Majority Class:** Most frequent class in each training fold.
  - **JD-Prior (S1 only):** Out-of-fold empirical class distribution per `jd_id` computed strictly from OTHER pairs in the training folds (never using the candidate's own label).
  - **Resume-Prior (S2 only):** Out-of-fold empirical class distribution per `resume_id` computed strictly from OTHER pairs in the training folds (never using the candidate's own label).

---

## 4. Reporting Commitment

All three tasks, all four metrics, and all applicable baselines for S1 and S2 will be reported in full; no task or metric will be selected post-hoc. Phase 13 Steps 1–3 (whole-document embeddings, relational features, LLM extraction) are **NOT RUN** by user decision.
