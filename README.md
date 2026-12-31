# ATS Score Prediction (Research Prototype & Benchmark Audit)

An empirical audit and calibrated 3-class resume–job-description fit prototype (`No Fit`, `Potential Fit`, `Good Fit`) built on `cnamuangtoun/resume-job-description-fit` (C5: 8,000 pairs, 643 unique resumes, 351 unique job descriptions) using frozen `all-MiniLM-L6-v2` bi-encoder interaction features (`T2 Dense`) and temperature-calibrated LightGBM (`T=1.89`, calibrated for unseen job descriptions).

## Key Findings

- **Split Leakage Inflation (`results/leakage_comparison_results.json`):** On identical features and model, random pair splitting reaches **73.16%** accuracy vs **66.16%** under S1 Cold-Resume (paired gap **+7.00 pp** [5.48, 8.58 pp]) and **56.20%** under S2 Cold-JD (paired gap **+16.96 pp** [14.58, 19.44 pp]).
- **JD Base-Rate Effect (`reports/j1_sweep_results.json`):** Under S1 Cold-Resume, a JD marginal-prior baseline alone achieves **60.21%** [57.99%, 62.46%] accuracy (vs 50.00% majority), showing that repeated job descriptions carry strong label base rates that disappear on unseen JDs (S2/S3).
- **Double-Cold 3-Class Ceiling (`reports/j1_sweep_results.json`, `results/s3_binary_tasks_results.json`):** Under S3 Double-Cold, 3-class accuracy (**51.15%** J1 mean; **51.11%** [48.38%, 54.14%] pooled) is not distinguishable from the **49.31%** majority baseline (paired $\Delta$Acc **+1.80 pp** [-0.30, 3.91 pp], 95% CI includes zero).
- **Double-Cold Binary Fit Signal (`results/s3_binary_tasks_results.json`):** Under S3 Double-Cold (20 seeds pooled), collapsing to Fit-vs-No-Fit reaches **61.77%** [59.34%, 64.38%] accuracy vs **49.31%** majority (paired $\Delta$Acc **+12.47 pp** [8.98, 16.02 pp], ROC-AUC **0.7003** [0.6711, 0.7323]).

---

## Three-Scenario 3-Class Results (Canonical J1, `reports/j1_sweep_results.json`)

Config tags ([`docs/MODEL_CONFIGS.md`](docs/MODEL_CONFIGS.md)): **A** = LightGBM `200/5`, **B** = LightGBM `300/6`.

| Scenario | Config | LightGBM Acc (95% CI) | Macro-F1 | Macro ROC-AUC | Majority Baseline | Entity-Prior Baseline |
|---|---|---|---|---|---|---|
| **S1: Cold-Resume** (5-fold `resume_id`) | **A** | **66.03%** [63.75%, 68.37%] | 63.13% | 0.8317 | 50.00% | JD-Prior: 60.21% [57.99%, 62.46%] |
| **S2: Cold-JD** (5-fold `jd_id`) | **A** | **55.45%** [53.36%, 57.89%] | 43.84% | 0.7267 | 50.00% | Resume-Prior: 49.35% [47.37%, 51.58%] |
| **S3: Double-Cold** (20 disjoint seeds) | **A** | **51.15%** [39.21%, 63.38%] | 37.51% | 0.6691 | 49.23% | Undefined (both unseen) |

---

## Pre-Registered Binary Results (`results/binary_tasks_results.json`, `results/s3_binary_tasks_results.json`)

Primary score: `P(Good Fit)` for Good-vs-No-Fit (`Potential Fit` excluded) and `P(Potential Fit) + P(Good Fit)` for Fit-vs-No-Fit. Conditional-normalized `P(Good)/(P(No)+P(Good))` is shown as secondary (`Cond-Norm`). Post-registration amendments are documented in [`docs/PREREG_AMENDMENTS.md`](docs/PREREG_AMENDMENTS.md).

| Scenario | Config | Good vs No Fit Acc (95% CI) | Good vs No Fit Primary AUC (95% CI) | Cond-Norm AUC (sec) | Fit vs No Fit Acc (95% CI) | Fit vs No Fit AUC (95% CI) | Baseline Reference |
|---|---|---|---|---|---|---|---|
| **S1 (Cold-Resume, n=8k)** | **B** | 81.30% [79.39%, 83.19%] | **0.8949** [0.8770, 0.9114] | 0.8965 | 70.73% [68.53%, 72.75%] | **0.7869** [0.7601, 0.8113] | JD-Prior AUC: 0.8488 / 0.6838 |
| **S2 (Cold-JD, n=8k)** | **B** | 72.05% [68.55%, 75.65%] | **0.7570** [0.7207, 0.7911] | 0.7774 | 65.44% [63.18%, 67.50%] | **0.7585** [0.7325, 0.7828] | Resume-Prior AUC: 0.6589 / 0.6544 |
| **S3 (Double-Cold, 20-seed)** | **A** | 68.82% [64.49%, 73.36%] | **0.6931** [0.6528, 0.7333] | 0.7117 | 61.77% [59.34%, 64.38%] | **0.7003** [0.6711, 0.7323] | Majority Acc: 66.47% / 49.31% |

---

## Limitations

- **Undocumented label provenance:** The C5 dataset has no official annotation guidelines or annotator metadata; this prototype is for research only and **not for hiring decisions**.
- **Sequence truncation:** `all-MiniLM-L6-v2` reads only the beginning of each document (**about the first 250 word-pieces**; 254 usable WordPiece tokens after `[CLS]`/`[SEP]`).
- **Not validated on uploaded CVs:** Uploaded PDF/DOCX layouts differ from the benchmark's plain text; two-column PDFs and extraction differences can change predictions.
- **No demographic fairness audit:** No formal disparate-impact or subgroup fairness audit has been conducted across protected attributes.
- **Close-call predictions:** When the top two class probabilities differ by less than `0.05` or the top probability is below `0.45`, the app displays: *"Close call: the model is not confident; treat this as undecided."*
- **Model configuration difference ([`docs/MODEL_CONFIGS.md`](docs/MODEL_CONFIGS.md)):** The served model uses LightGBM `n_estimators=300, max_depth=6` (Config B) rather than the canonical J1 sweep's `n_estimators=200, max_depth=5` (Config A); across committed result files, the largest observed accuracy difference between configurations is **+0.75 pp** on S2 (55.45% vs 56.20%; S1 66.03% vs 66.57% ablation / 66.50% OOF; Macro-F1 largest diff **+1.86 pp** on S2).

---

## Run Locally

```bat
scripts\run_app_local.bat
```

This builds `build/hf_space/`, creates `.venv_app` from `requirements-space.txt` (CPU PyTorch + pinned `gradio==6.26.0` & `starlette==1.11.2`), verifies the Starlette version, and launches the Gradio UI at `http://127.0.0.1:7860/`.

- **Privacy:** Uploaded files and export JSONs are held in temporary storage (`GRADIO_TEMP_DIR`) and deleted within 10 minutes (`delete_cache=(300, 300)`); CV text is never written to server logs; browser run history (`Runs`) is disabled (`run_history=False`).
- **Primary Host:** Hugging Face Spaces (`docs/HF_SPACES_GUIDE.md`). Render's free 512 MB tier is not expected to fit the runtime dependencies.
- **Reproducibility & Data Setup:** See [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for clean-clone verification commands, `scripts/make_all.py`, and `ATS_DATA_DIR` / Kaggle provenance.

---

## License

MIT License.
