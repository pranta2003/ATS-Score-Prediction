# Academic Research Paper Outline & Publication Package

**Title:** Unmasking Leakage, Generalization Barriers, and Evaluation Baselines in Automated Resume Screening (ATS)  
**Authors:** Pranta Kumer Pandit, Md Abu Nasr Farabi, Mesbaul Hossain Limon  
**Artifact Venue:** Empirical Machine Learning / NLP in Recruitment Systems  
**Date:** December 26, 2026  

---

## 1. Abstract

Automated Applicant Tracking Systems (ATS) increasingly employ pre-trained language models to rank candidate resumes against job descriptions (JDs). Prior student notebooks and un-grouped benchmarks frequently report regression fits of $R^2 \approx 0.40$ or high classification accuracies on un-grouped splits without examining whether models learn genuine alignment semantics or exploit task-irrelevant base rates. In this work, we conduct an audit of standard ATS benchmarks (`0xnbk/resume-ats-score-v1-en`, `cnamuangtoun/resume-job-description-fit`, and candidate corpus variants) spanning 8,000 resume-job pairs. 

We reveal four structural pathologies:
1. **Data Leakage and Split Corruption**: Random cross-validation leaks identical resumes and job descriptions across splits, inflating apparent accuracy by a measured **7.00 percentage points** over cold-resume evaluation (73.16% vs 66.16%) and by **16.96 percentage points** over cold-JD evaluation (73.16% vs 56.20%) on identical features and models.
2. **Artificial Target Artifacts**: The original project's $R^2$ of 0.43 came from a random pair-level split; our Phase 1 grouped split yielded $R^2 = 0.2717$ (`reports/baseline_audit_report.json`).
3. **The Generalization Cliff**: Under rigorous cold-entity protocols, 3-class accuracy drops monotonically from **66.03%** (S1: Cold Resume) to **55.45%** (S2: Cold JD) and **51.15%** (S3: Double-Cold J1 mean; **51.11%** [48.38%, 54.14%] pooled across 20 seeds). Under S3, 3-class accuracy is **not distinguishable from the 49.31% majority baseline** (paired $\Delta\text{Acc} = +1.80\text{ pp}$ `[-0.30, +3.91 pp]`, `results/s3_binary_tasks_results.json`, `paired_diff_vs_majority_jd_id.task1_3class`), whereas collapsing to binary Fit-vs-No-Fit rises above baseline at **61.77%** [59.34%, 64.38%] accuracy (paired $\Delta\text{Acc} = +12.47\text{ pp}$ `[+8.98, +16.02 pp]`) and **0.7003** [0.6711, 0.7323] ROC-AUC (`README.md`, `results/s3_binary_tasks_results.json`).
4. **Architecture & Training Setup Comparison under Truncation**: Both the bi-encoder (`all-MiniLM-L6-v2` at 256 word-pieces per document, ~512 total across resume + JD) and the cross-encoder (`MiniLM-L6` at 512 word-pieces per pair) read only the beginning of each document—nothing is chunk-pooled. Under this matched ~500-token budget, frozen bi-encoder embeddings + LightGBM outperform fine-tuned MiniLM-L6 cross-encoders ($\Delta \text{AUC} = +0.1716$, paired CI strictly excludes zero; based on 3 split seeds), reflecting architecture and training setup differences rather than length handling.

We provide an open-source reproduction suite, an interpretable decoupled rubric baseline, and temperature-calibrated serving guidelines.

---

## 2. Paper Structure & Section Blueprint

### Section 1: Introduction
- Motivation: Proliferation of neural ATS matchers in talent acquisition pipelines.
- The 90% Accuracy Fallacy: Distinguishing authentic multi-class discrimination from non-representative synthetic benchmarks and majority-class guessing.
- Summary of Contributions:
  - Forensic audit of public ATS benchmark corpora (C1 through C5 and Control).
  - Formal definition and empirical evaluation of 3 cold-entity generalization regimes: S1 (Cold Resume), S2 (Cold JD), and S3 (Double Cold).
  - Feature ablation quantifying lexical, dense, late-interaction, and rubric signals.
  - Rigorous within-JD ranking evaluation using NDCG@5 and binary good-vs-no-fit separation.
  - Decoupled, explainable rule-based rubric baseline.

### Section 2: Forensic Diagnosis of Prior Baselines
- Audit of `0xnbk/resume-ats-score-v1-en`:
  - 100 duplicates after whitespace/case normalization (raw-text exact duplicates: 0) across train and validation sets.
  - Regression binned accuracy (44.98%) vs Direct 3-class classification (65.81%).
  - Separator token (`" SEP "`) artifacts and leakage dynamics.
- Triage across candidate benchmarks C1–C5:
  - Severe JD bottleneck in C1 (only 23 unique JDs across 2,384 pairs).
  - Selection of C5 (`cnamuangtoun/resume-job-description-fit`) as primary benchmark (643 resumes, 351 JDs, 8,000 pairs).

### Section 3: Generalization Regimes & Experimental Setup
- Mathematical formulations of GroupKFold partitions:
  - S1: Grouping on `resume_id` (JD priors repeat).
  - S2: Grouping on `jd_id` (resume priors repeat).
  - S3: Strictly disjoint bipartition of both resumes and JDs over 20 random seeds.
- Statistical Significance: Cluster-bootstrap confidence intervals (1,000 resamples) with paired hypothesis testing.
- Remote Kaggle Execution Framework: Zero-drift execution scripts, caching architecture, and artifact checksum verification.

### Section 4: Results & Empirical Findings
- **Like-for-Like Leakage Quantification**: Direct comparison of identical T2 Dense + LightGBM models showing random splitting inflates accuracy by **+7.00 pp** [5.48, 8.58 pp] vs S1 and **+16.96 pp** [14.58, 19.44 pp] vs S2, with Macro-F1 inflated by **+25.05 pp** [21.72, 28.41 pp] over S2 (`reports/LEAKAGE_COMPARISON.md`).
- **Generalization Hierarchy**: Fig 1 presentation demonstrating the drop from S1 (66.03%) to S2 (55.45%) and S3 (51.15%–51.66%).
- **S1 JD Base-Rate Finding**: Under Cold-Resume (S1), the JD marginal prior alone achieves **60.21%** accuracy (`reports/j1_sweep_results.json`; OOF JD-prior `60.06%`), showing that models evaluated on S1 heavily exploit repeated JD base rates that vanish when predicting on unseen JDs (S2/S3).
- **Pre-Registered Binary Reformulations (S1 / S2 / S3)** *(see `docs/PREREG_BINARY.md`, `docs/PREREG_BINARY_S3.md`, and post-registration amendments in [`docs/PREREG_AMENDMENTS.md`](PREREG_AMENDMENTS.md); LightGBM configuration differences between Config A `200/5` and Config B `300/6` are disclosed in [`docs/MODEL_CONFIGS.md`](MODEL_CONFIGS.md); primary score = `P(Good Fit)` for Good-vs-No-Fit, `P(Potential)+P(Good)` for Fit-vs-No-Fit; conditional-normalized `P(Good)/(P(No)+P(Good))` shown as secondary)*:
  - **S1 (Cold-Resume, n=8,000 OOF)**: Good vs No Fit (6,000 pairs) Acc `81.30%` / Primary AUC `0.8949` [0.8770, 0.9114] (Cond-Norm secondary `0.8965`; vs JD-Prior `77.02%` / `0.8488`, Majority `66.67%`); Fit vs No Fit Acc `70.73%` / AUC `0.7869` (vs JD-Prior `63.96%` / `0.6838`, Majority `50.00%`).
  - **S2 (Cold-JD, n=8,000 OOF)**: Good vs No Fit Acc `72.05%` / Primary AUC `0.7570` [0.7207, 0.7911] (Cond-Norm secondary `0.7774`; vs Resume-Prior `66.07%` / `0.6589`, Majority `66.67%`); Fit vs No Fit Acc `65.44%` / AUC `0.7585` (vs Resume-Prior `61.15%` / `0.6544`, Majority `50.00%`).
  - **S3 (Double-Cold, 20 seeds pooled, n=3,610)**: 3-class Acc `51.11%` / AUC `0.6672` (Majority `49.31%`); Good vs No Fit (n=2,678) Acc `68.82%` / Primary AUC `0.6931` [0.6528, 0.7333] (Cond-Norm secondary `0.7117`; Majority `66.47%`); Fit vs No Fit Acc `61.77%` / AUC `0.7003` (Majority `49.31%`); JD/resume priors undefined.
- **Feature Tier Ablation**: Fig 2 presentation comparing T1 (Lexical), T2 (Dense), T3 (Late Interaction), T4 (Lex+Dense), and T5 (Full), confirming T2 Dense is the most parsimonious foundation.
- **Cross-Encoder vs Bi-Encoder Study**: Both models see roughly the first 500 tokens (~256 word-pieces per document for the bi-encoder; 512 for the pair cross-encoder), so the comparison reflects architecture/training setup (frozen embeddings + LightGBM vs fine-tuned MiniLM-L6 cross-encoder), not length handling (Fig 4; based on 3 split seeds).
- **Within-JD Ranking & Calibration**: NDCG@5 performance (0.7534 on S2) and temperature scaling reducing outer-fold ECE mean $\pm$ SD on S2 from $0.1337 \pm 0.0240$ to $0.0486 \pm 0.0195$ (pooled 8,000-pair ECE: 0.1333 to 0.0357; Fig 3).

### Section 5: Transparent Rule-Based Alternative (Rubric Scorer)
- Why black-box neural scores fail recruiter explainability standards.
- Architecture of the deterministic rubric engine: keyword match with diminishing returns, regex experience extraction, degree hierarchy, and seniority scoring.
- Independent Formatting Audit: Decoupling formatting hygiene from candidate qualification match score.
- Empirical Rubric Findings & Post-Hoc Cleaned-Vocabulary Control: The original hand-built rubric (`src/ats/rubric.py`) scored at chance on a pooled evaluation metric (2,000-pair C5 sample: binary Good-vs-No-Fit AUC `0.481`, Spearman $r = -0.017$, within-JD AUC `0.5045`; `reports/rubric_validation_results.json`). A cleaned-vocabulary coverage score (`data/skills_vocab.txt`, `src/ats/serving/skills.py`) was evaluated afterwards on a different metric (S2 within-JD Good-vs-No-Fit AUC over the 137 eligible JDs matching `results/missing_statistics.json`, using saved OOF predictions only with 1,000 JD-bootstrap resamples, `seed=42`; committed in `results/rubric_coverage_within_jd.json` and `reports/PAPER_NUMBERS.md` Section 5): (a) JD-relative skill-coverage fraction AUC = `0.6942` `[0.6617, 0.7280]`; (b) resume plain skill count AUC = `0.5917` `[0.5558, 0.6274]`; (c) resume word count AUC = `0.4267` `[0.3894, 0.4657]`; paired difference (a) − (b) = `+0.1026` `[+0.0586, +0.1506]`. Against the saved S2 LightGBM OOF models (`results/missing_statistics.json`), paired JD-bootstrap differences (`results/rubric_coverage_within_jd.json`) show cleaned-vocabulary coverage is **statistically indistinguishable from resume-only LightGBM** (`0.6662` `[0.6272, 0.7063]`; paired coverage − resume-only = `+0.0280` `[-0.0258, +0.0815]`, 95% CI includes zero) and **statistically significantly below the full T2 Dense LightGBM model** (`0.7524` `[0.7172, 0.7850]`; paired coverage − full = `-0.0582` `[-0.0998, -0.0195]`, 95% CI excludes zero).

### Section 6: Discussion & Production Deployment
- Low-memory deployment: Port-first startup and background loading to prevent cloud container port scan timeouts.

#### Application
- The Gradio CV-upload prototype (`app.py`) serves the calibrated T2 Dense LightGBM model (`T=1.89`) with display-only parsing and skill-coverage chips; it has **not** been validated on uploaded CV layouts (PDF/DOCX extraction artifacts, two-column layouts) and has **not** undergone a formal demographic fairness audit.

---

## 3. Limitations & Threats to Validity

1. **Sequence truncation (both models)**:
   - 99.58% of resume-job pairs in C5 exceed the 512-token limit of the fine-tuned cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, mean pair length 1,677 tokens under the MiniLM WordPiece tokenizer), while the frozen bi-encoder (`sentence-transformers/all-MiniLM-L6-v2`) independently truncates each document at 256 WordPiece tokens.
   - Longest-first truncation disproportionately drops text from either the resume or JD. Consequently, findings demonstrating bi-encoder superiority are strictly restricted to *this cross-encoder setup (`cross-encoder/ms-marco-MiniLM-L-6-v2`, 512 tokens)*. Long-context models (e.g. 8k+ token cross-encoders) may exhibit different trade-offs.

2. **Dataset Provenance & Recruiter Subjectivity**:
   - The primary dataset C5 lacks detailed annotation guidelines and demographic metadata on annotators.
   - Prior human-agreement work on resume screening (`arXiv:2512.20164`, `docs/RELATED_RESULTS.md`) reports low inter-annotator agreement ($\kappa = 0.122$ three-class, $\kappa = 0.167$ binary) on 61 pairs; however, that study used **different resume–job pairs and different annotators, not C5's**, so it is indicative of general task subjectivity rather than a direct measurement of C5 label noise.

3. **Single Pretrained Embedding Backbone**:
   - All dense feature evaluations were grounded on `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) to maintain strict workstation and free-tier serving feasibility.
   - Larger modern architectures (e.g., 7B parameter instruction-tuned embedding models) were not benchmarked.

4. **Exploratory Scope of Secondary Datasets**:
   - C2 (`netsol/resume-score-details`) contains continuous rubric scores but is constrained by only 26 unique job descriptions among valid continuous rows, limiting generalizability.

5. **LightGBM Configuration Heterogeneity & Pre-Registration Amendments**:
   - Sweeps across the repository use two primary LightGBM hyperparameter sets — Config A (`n_estimators=200, max_depth=5`, canonical J1 and S3 binary predictions) and Config B (`n_estimators=300, max_depth=6`, ablation, leakage comparison, S1/S2 OOF binary tasks, and the served production model) — plus Config V (`n_estimators=100`, early verification gate). Full configuration mapping, fold/seed rules, and observed cross-config differences (largest accuracy diff `+0.75 pp` on S2) are disclosed in [`docs/MODEL_CONFIGS.md`](MODEL_CONFIGS.md).
   - Post-registration changes to binary evaluation protocols (unifying Task 2 primary ROC-AUC to `P(Good Fit)` while retaining conditional-normalized AUC as secondary, and updating S3 cluster-bootstrap grouping from `(seed, resume_id)` to `resume_id` / `jd_id` with wider-CI reporting) are dated and logged in [`docs/PREREG_AMENDMENTS.md`](PREREG_AMENDMENTS.md).

---

## 4. Publication Figures Reference

| Figure | Source File | Description |
|:---:|---|---|
| **Figure 1** | `reports/figures/fig1_generalization_hierarchy.png` | Accuracy across S1, S2, S3 with 95% cluster-bootstrap error bars vs majority baseline. |
| **Figure 2** | `reports/figures/fig2_feature_ablation.png` | Grouped bar chart comparing T1 through T5 on S1 and S2 scenarios. |
| **Figure 3** | `reports/figures/fig3_calibration_reliability.png` | 10-bin reliability diagram before and after temperature scaling on S2. |
| **Figure 4** | `reports/figures/fig4_token_truncation_distribution.png` | Token length histogram showing 99.58% of pairs exceed 512 tokens (both models truncate to ~500 tokens). |
