# Pre-Registration Amendments Log

This document records every post-registration change made to the binary evaluation protocols originally pre-registered in [`docs/PREREG_BINARY.md`](PREREG_BINARY.md) (committed `2026-12-26`, `cdc9265a`) and [`docs/PREREG_BINARY_S3.md`](PREREG_BINARY_S3.md) (committed `2026-12-26`, `d01cbdca`). The original pre-registration files remain intact except for a one-line pointer added at the top of each file.

---

## Amendment History (Dated from `git log`)

### Amendment 1 — Addition of S3 Pre-Registration & Paired Difference CIs (`2026-12-26`)
- **Commits:** `d01cbdca` (`2026-12-26 10:55:09 +0600`), `ab390f1a` (`2026-12-26 11:02:12 +0600`), `1569c558` (`2026-12-26 20:30:31 +0600`)
- **What changed:**
  1. `docs/PREREG_BINARY.md` (Section 3) originally stated that S3 (Double-Cold) would not be evaluated because per-seed saved predictions did not exist. Later on `2026-12-26` (`d01cbdca`), `docs/PREREG_BINARY_S3.md` was pre-registered **before** executing Kaggle CPU job `prantakumerpandit390/ats-score-c5-s3-20-seed-predictions-cpu` to save `results/s3_predictions.parquet`.
  2. Paired cluster-bootstrap differences `(Model - Prior)` for S1/S2 (`ab390f1a` in `scripts/compute_binary_tasks.py`) and `(Model - Majority)` for S3 (`1569c558` in `scripts/compute_s3_binary_tasks.py`) were added for both accuracy and ROC-AUC. These were not listed in the original pre-registrations and were added strictly as stricter uncertainty diagnostics without altering any task or point estimate.

### Amendment 2 — S3 Cluster-Bootstrap Grouping Unit (`2026-12-26`)
- **Commit:** `1569c558` (`2026-12-26 20:30:31 +0600`) — `scripts/compute_s3_binary_tasks.py`
- **Original specification (`docs/PREREG_BINARY_S3.md`, Section 3):** 1,000-resample cluster bootstrap clustered by `(seed, resume_id)`.
- **Amended implementation:** Clustered by `resume_id` (primary, `616` unique resumes) and `jd_id` (secondary, `336` unique JDs). Because the same `resume_id` and `jd_id` entities recur across the 20 random seeds, clustering by `(seed, resume_id)` treated repeated evaluations of the same entity as independent and produced artificially narrow CIs.
- **Reporting rule:** For all headline tables (`README.md`, `reports/PAPER_NUMBERS.md`, `reports/JUDGE_PACKET.md`), the **wider** of the `resume_id` and `jd_id` intervals is reported (`jd_id` is wider across all 3 tasks and all 4 metrics). All three clustering schemes (`seed_plus_resume_id_legacy`, `resume_id_primary`, `jd_id_secondary`) are retained in `results/s3_binary_tasks_results.json` under `by_cluster_scheme`.

### Amendment 3 — Primary Continuous Score for Task 2 (`Good Fit` vs `No Fit`) (`2026-12-27`)
- **Commit:** `e438e1b6` (`2026-12-27 20:49:46 +0600`) — `scripts/compute_binary_tasks.py` and `scripts/compute_s3_binary_tasks.py`
- **Original specifications:**
  - `docs/PREREG_BINARY.md` (Section 1, Task 2) listed `P(Good Fit)` and conditional probability `P(Good Fit) / (P(Good Fit) + P(No Fit))` with decision threshold `0.5` (equivalent to `P(Good Fit) >= P(No Fit)`). The initial script (`6f567286`, `2026-12-26`) used the conditional probability for ROC-AUC.
  - `docs/PREREG_BINARY_S3.md` (Section 2, Task 2) specified `score = P(Good Fit) / (P(Good Fit) + P(No Fit))` with threshold `0.5`.
- **Amended implementation:** Both `scripts/compute_binary_tasks.py` and `scripts/compute_s3_binary_tasks.py` were unified to report **`P(Good Fit)` as the primary ROC-AUC score** (`roc_auc`) and **`P(Good Fit) / (P(No Fit) + P(Good Fit))` as the secondary ROC-AUC score** (`roc_auc_conditional_secondary`), with **both** reported in every binary summary table across `README.md`, `reports/PAPER_NUMBERS.md`, `reports/JUDGE_PACKET.md`, and `docs/PAPER_OUTLINE.md`.
- **Note on decision rule:** The binary class prediction rule for Task 2 (`pred2`) remains `P(Good Fit) >= P(No Fit)` (equivalent to conditional probability $\ge 0.5$) in both scripts, rather than `P(Good Fit) >= 0.5`, so Accuracy, Balanced Accuracy, and Macro-F1 are unchanged by the ROC-AUC score unification.

---

## Definition Diff: Original Pre-Registrations vs. Final Scripts

| Aspect | Original Pre-Registration (`PREREG_BINARY.md` / `PREREG_BINARY_S3.md`) | Final Script Implementation (`compute_binary_tasks.py` / `compute_s3_binary_tasks.py`) | Status |
|---|---|---|---|
| **Task 1 (3-class) definition** | `argmax` of `[P(No Fit), P(Potential Fit), P(Good Fit)]` | Matches (`np.argmax(probs, axis=1)`) | Unchanged |
| **Task 2 (`Good Fit` vs `No Fit`) continuous score for ROC-AUC** | S1/S2: `P(Good Fit)` (and conditional); S3: conditional `P(Good)/(P(No)+P(Good))` | Primary: `P(Good Fit)`; Secondary: `P(Good)/(P(No)+P(Good))` (`roc_auc_conditional_secondary`), both reported everywhere | **Amended (`2026-12-27`, `e438e1b6`)** |
| **Task 2 (`Good Fit` vs `No Fit`) decision rule** | Threshold `0.5` on conditional probability (`P(Good) >= P(No)`) | `P(Good) >= P(No)` in both scripts (unchanged when primary ROC-AUC score switched to `P(Good)`) | Unchanged (clarified) |
| **Task 3 (`Fit` vs `No Fit`) score & threshold** | `P(Potential Fit) + P(Good Fit)`, threshold `0.5` | Matches (`s3 = probs[:, 1] + probs[:, 2]`, `s3 >= 0.5`) | Unchanged |
| **S1 / S2 bootstrap clustering** | 1,000 resamples clustered by `resume_id` (S1) / `jd_id` (S2) | Matches (`n_boot=1000`, `seed=42`) | Unchanged |
| **S3 bootstrap clustering** | 1,000 resamples clustered by `(seed, resume_id)` | `resume_id` (primary) and `jd_id` (secondary, wider, used in headline tables); legacy `(seed, resume_id)` retained in JSON | **Amended (`2026-12-26`, `1569c558`)** |
| **Paired difference CIs (`Model - Prior` / `Model - Majority`)** | Not specified in original preregs | Added 1,000-resample paired cluster-bootstrap CIs for $\Delta$Acc and $\Delta$AUC | **Additive (`2026-12-26`, `ab390f1a` / `1569c558`)** |
| **S3 majority baseline on Tasks 2 & 3** | "Per-seed training-set mode" (3-class mode) | One-hot encoding of per-seed 3-class mode (`maj_pred` = `No Fit` in all seeds), yielding `66.47%` Acc on Task 2 (`n=2,678`) and `49.31%` Acc on Task 3 (`n=3,610`) | Implementation detail documented |
| **Underlying LightGBM config** | `PREREG_BINARY.md` did not state OOF config (OOF used Config B `300/6`); `PREREG_BINARY_S3.md` specified Config A (`200/5`) | S1/S2 OOF uses Config B (`300/6`); S3 uses Config A (`200/5`). Disclosed in [`docs/MODEL_CONFIGS.md`](MODEL_CONFIGS.md). | Cross-referenced |

---

## Pre-Registration Timing Evidence (`git log --follow --date=iso`)

Chronological commit record verifying that each pre-registration file was committed **before** its corresponding result artifacts were first added:

| Event | File | Commit SHA | Commit Timestamp (ISO 8601) | Commit Subject |
|---|---|---|---|---|
| **1. S1/S2 Prereg Committed** | `docs/PREREG_BINARY.md` | `cdc9265a97e8ddbe6f41be867bdbdabdc94c5c70` | `2026-12-26 07:03:40 +0600` | `docs(prereg): pre-register binary tasks (Good-vs-No-Fit, Fit-vs-No-Fit) before computation` |
| **2. S1/S2 Results First Added** | `results/binary_tasks_results.json` | `6f567286b55f3d7f14056745f5771f1760c6c744` | `2026-12-26 07:24:11 +0600` | `feat(binary): compute pre-registered binary tasks with CIs and add RELATED_RESULTS.md` |
| **3. S3 Prereg Committed** | `docs/PREREG_BINARY_S3.md` | `d01cbdca7a6af1aa48bd8ecd6818957454101c6a` | `2026-12-26 10:55:09 +0600` | `docs(prereg): pre-register S3 binary evaluation and add S3 prediction script` |
| **4. S3 Predictions & Results First Added** | `results/s3_predictions.parquet`, `results/s3_binary_tasks_results.json` | `84b16a5e838066ca7316aadb42822be29b53b5d2` | `2026-12-26 11:23:28 +0600` | `feat(s3): add S3 binary results, reconciliation table, paired CIs, and CI trigger on chore/phase14` |
| **5. Amendment Pointers Added** | `docs/PREREG_BINARY.md`, `docs/PREREG_BINARY_S3.md` | `ce4b180511ebe3ed041846761e2a68a34ec9b6b6` | `2026-12-30 02:42:18 +0600` | `docs: disclose LightGBM configs, log prereg amendments, verify related results, refine outline & README` |
