"""Generate the concise top-level README.md strictly from committed result JSON artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _pp(v: float) -> str:
    return f"{v * 100:+.2f} pp"


def _ci_pct(ci: list[float]) -> str:
    return f"[{ci[0] * 100:.2f}%, {ci[1] * 100:.2f}%]"


def _ci_pp(ci: list[float]) -> str:
    return f"[{ci[0] * 100:.2f}, {ci[1] * 100:.2f} pp]"


def _f4(v: float) -> str:
    return f"{v:.4f}"


def _ci4(ci: list[float]) -> str:
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def build_readme() -> str:
    j1 = json.loads((ROOT / "reports" / "j1_sweep_results.json").read_text(encoding="utf-8"))
    leak = json.loads((ROOT / "results" / "leakage_comparison_results.json").read_text(encoding="utf-8"))
    b12 = json.loads((ROOT / "results" / "binary_tasks_results.json").read_text(encoding="utf-8"))
    b3 = json.loads((ROOT / "results" / "s3_binary_tasks_results.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "models" / "c5_lightgbm_final_meta.json").read_text(encoding="utf-8"))

    temp = float(meta["calibration"]["serving_default_temperature"])

    rand_acc = leak["random_stratified"]["accuracy"]
    leak_s1_acc = leak["s1_cold_resume"]["accuracy"]
    leak_s2_acc = leak["s2_cold_jd"]["accuracy"]
    gap_s1 = leak["leakage_gaps"]["random_vs_s1_cold_resume"]
    gap_s2 = leak["leakage_gaps"]["random_vs_s2_cold_jd"]

    s1_lgb = j1["S1_cold_resume"]["lightgbm"]
    s1_maj = j1["S1_cold_resume"]["majority"]
    s1_jdp = j1["S1_cold_resume"]["jd_prior"]

    s2_lgb = j1["S2_cold_jd"]["lightgbm"]
    s2_maj = j1["S2_cold_jd"]["majority"]
    s2_rsp = j1["S2_cold_jd"]["resume_prior"]

    s3_lgb = j1["S3_double_cold"]["lightgbm"]
    s3_maj = j1["S3_double_cold"]["majority"]

    b_s1_t2 = b12["S1_cold_resume"]["lightgbm_t2_dense"]["task2_good_vs_nofit"]
    b_s1_t3 = b12["S1_cold_resume"]["lightgbm_t2_dense"]["task3_fit_vs_nofit"]
    b_s1_p2 = b12["S1_cold_resume"]["jd_prior_baseline"]["task2_good_vs_nofit"]
    b_s1_p3 = b12["S1_cold_resume"]["jd_prior_baseline"]["task3_fit_vs_nofit"]

    b_s2_t2 = b12["S2_cold_jd"]["lightgbm_t2_dense"]["task2_good_vs_nofit"]
    b_s2_t3 = b12["S2_cold_jd"]["lightgbm_t2_dense"]["task3_fit_vs_nofit"]
    b_s2_p2 = b12["S2_cold_jd"]["resume_prior_baseline"]["task2_good_vs_nofit"]
    b_s2_p3 = b12["S2_cold_jd"]["resume_prior_baseline"]["task3_fit_vs_nofit"]

    b_s3_t1 = b3["lightgbm_t2_dense"]["task1_3class"]
    b_s3_m1 = b3["majority_baseline"]["task1_3class"]
    b_s3_d1 = b3["paired_diff_vs_majority_jd_id"]["task1_3class"]
    b_s3_t2 = b3["lightgbm_t2_dense"]["task2_good_vs_nofit"]
    b_s3_t3 = b3["lightgbm_t2_dense"]["task3_fit_vs_nofit"]
    b_s3_m2 = b3["majority_baseline"]["task2_good_vs_nofit"]
    b_s3_m3 = b3["majority_baseline"]["task3_fit_vs_nofit"]
    b_s3_d3 = b3["paired_diff_vs_majority_jd_id"]["task3_fit_vs_nofit"]

    abl = json.loads((ROOT / "reports" / "c5_feature_ablation_results.json").read_text(encoding="utf-8"))
    b_s1_t1 = b12["S1_cold_resume"]["lightgbm_t2_dense"]["task1_3class"]
    cfg_s2_diff = leak_s2_acc - s2_lgb["accuracy"]
    cfg_s1_oof_acc = b_s1_t1["accuracy"]["mean"]
    cfg_s1_abl_acc = abl["tiers"]["T2_Dense"]["S1_cold_resume"]["accuracy"]
    cfg_s2_f1_diff = leak["s2_cold_jd"]["macro_f1"] - s2_lgb["macro_f1"]

    return f"""# ATS Score Prediction (Research Prototype & Benchmark Audit)

An empirical audit and calibrated 3-class resume–job-description fit prototype (`No Fit`, `Potential Fit`, `Good Fit`) built on `cnamuangtoun/resume-job-description-fit` (C5: 8,000 pairs, 643 unique resumes, 351 unique job descriptions) using frozen `all-MiniLM-L6-v2` bi-encoder interaction features (`T2 Dense`) and temperature-calibrated LightGBM (`T={temp:.2f}`, calibrated for unseen job descriptions).

## Key Findings

- **Split Leakage Inflation (`results/leakage_comparison_results.json`):** On identical features and model, random pair splitting reaches **{_pct(rand_acc)}** accuracy vs **{_pct(leak_s1_acc)}** under S1 Cold-Resume (paired gap **{_pp(gap_s1['delta_accuracy'])}** {_ci_pp(gap_s1['delta_accuracy_ci95'])}) and **{_pct(leak_s2_acc)}** under S2 Cold-JD (paired gap **{_pp(gap_s2['delta_accuracy'])}** {_ci_pp(gap_s2['delta_accuracy_ci95'])}).
- **JD Base-Rate Effect (`reports/j1_sweep_results.json`):** Under S1 Cold-Resume, a JD marginal-prior baseline alone achieves **{_pct(s1_jdp['accuracy'])}** {_ci_pct(s1_jdp['ci_95_accuracy'])} accuracy (vs {_pct(s1_maj['accuracy'])} majority), showing that repeated job descriptions carry strong label base rates that disappear on unseen JDs (S2/S3).
- **Double-Cold 3-Class Ceiling (`reports/j1_sweep_results.json`, `results/s3_binary_tasks_results.json`):** Under S3 Double-Cold, 3-class accuracy (**{_pct(s3_lgb['accuracy'])}** J1 mean; **{_pct(b_s3_t1['accuracy']['mean'])}** {_ci_pct(b_s3_t1['accuracy']['ci95'])} pooled) is not distinguishable from the **{_pct(b_s3_m1['accuracy']['mean'])}** majority baseline (paired $\\Delta$Acc **{_pp(b_s3_d1['delta_accuracy']['mean'])}** {_ci_pp(b_s3_d1['delta_accuracy']['ci95'])}, 95% CI includes zero).
- **Double-Cold Binary Fit Signal (`results/s3_binary_tasks_results.json`):** Under S3 Double-Cold (20 seeds pooled), collapsing to Fit-vs-No-Fit reaches **{_pct(b_s3_t3['accuracy']['mean'])}** {_ci_pct(b_s3_t3['accuracy']['ci95'])} accuracy vs **{_pct(b_s3_m3['accuracy']['mean'])}** majority (paired $\\Delta$Acc **{_pp(b_s3_d3['delta_accuracy']['mean'])}** {_ci_pp(b_s3_d3['delta_accuracy']['ci95'])}, ROC-AUC **{_f4(b_s3_t3['roc_auc']['mean'])}** {_ci4(b_s3_t3['roc_auc']['ci95'])}).

---

## Three-Scenario 3-Class Results (Canonical J1, `reports/j1_sweep_results.json`)

Config tags ([`docs/MODEL_CONFIGS.md`](docs/MODEL_CONFIGS.md)): **A** = LightGBM `200/5`, **B** = LightGBM `300/6`.

| Scenario | Config | LightGBM Acc (95% CI) | Macro-F1 | Macro ROC-AUC | Majority Baseline | Entity-Prior Baseline |
|---|---|---|---|---|---|---|
| **S1: Cold-Resume** (5-fold `resume_id`) | **A** | **{_pct(s1_lgb['accuracy'])}** {_ci_pct(s1_lgb['ci_95_accuracy'])} | {_pct(s1_lgb['macro_f1'])} | {_f4(s1_lgb['macro_roc_auc'])} | {_pct(s1_maj['accuracy'])} | JD-Prior: {_pct(s1_jdp['accuracy'])} {_ci_pct(s1_jdp['ci_95_accuracy'])} |
| **S2: Cold-JD** (5-fold `jd_id`) | **A** | **{_pct(s2_lgb['accuracy'])}** {_ci_pct(s2_lgb['ci_95_accuracy'])} | {_pct(s2_lgb['macro_f1'])} | {_f4(s2_lgb['macro_roc_auc'])} | {_pct(s2_maj['accuracy'])} | Resume-Prior: {_pct(s2_rsp['accuracy'])} {_ci_pct(s2_rsp['ci_95_accuracy'])} |
| **S3: Double-Cold** (20 disjoint seeds) | **A** | **{_pct(s3_lgb['accuracy'])}** {_ci_pct(s3_lgb['ci_95_accuracy'])} | {_pct(s3_lgb['macro_f1'])} | {_f4(s3_lgb['macro_roc_auc'])} | {_pct(s3_maj['accuracy'])} | Undefined (both unseen) |

---

## Pre-Registered Binary Results (`results/binary_tasks_results.json`, `results/s3_binary_tasks_results.json`)

Primary score: `P(Good Fit)` for Good-vs-No-Fit (`Potential Fit` excluded) and `P(Potential Fit) + P(Good Fit)` for Fit-vs-No-Fit. Conditional-normalized `P(Good)/(P(No)+P(Good))` is shown as secondary (`Cond-Norm`). Post-registration amendments are documented in [`docs/PREREG_AMENDMENTS.md`](docs/PREREG_AMENDMENTS.md).

| Scenario | Config | Good vs No Fit Acc (95% CI) | Good vs No Fit Primary AUC (95% CI) | Cond-Norm AUC (sec) | Fit vs No Fit Acc (95% CI) | Fit vs No Fit AUC (95% CI) | Baseline Reference |
|---|---|---|---|---|---|---|---|
| **S1 (Cold-Resume, n=8k)** | **B** | {_pct(b_s1_t2['accuracy']['mean'])} {_ci_pct(b_s1_t2['accuracy']['ci95'])} | **{_f4(b_s1_t2['roc_auc']['mean'])}** {_ci4(b_s1_t2['roc_auc']['ci95'])} | {_f4(b_s1_t2['roc_auc_conditional_secondary']['mean'])} | {_pct(b_s1_t3['accuracy']['mean'])} {_ci_pct(b_s1_t3['accuracy']['ci95'])} | **{_f4(b_s1_t3['roc_auc']['mean'])}** {_ci4(b_s1_t3['roc_auc']['ci95'])} | JD-Prior AUC: {_f4(b_s1_p2['roc_auc']['mean'])} / {_f4(b_s1_p3['roc_auc']['mean'])} |
| **S2 (Cold-JD, n=8k)** | **B** | {_pct(b_s2_t2['accuracy']['mean'])} {_ci_pct(b_s2_t2['accuracy']['ci95'])} | **{_f4(b_s2_t2['roc_auc']['mean'])}** {_ci4(b_s2_t2['roc_auc']['ci95'])} | {_f4(b_s2_t2['roc_auc_conditional_secondary']['mean'])} | {_pct(b_s2_t3['accuracy']['mean'])} {_ci_pct(b_s2_t3['accuracy']['ci95'])} | **{_f4(b_s2_t3['roc_auc']['mean'])}** {_ci4(b_s2_t3['roc_auc']['ci95'])} | Resume-Prior AUC: {_f4(b_s2_p2['roc_auc']['mean'])} / {_f4(b_s2_p3['roc_auc']['mean'])} |
| **S3 (Double-Cold, 20-seed)** | **A** | {_pct(b_s3_t2['accuracy']['mean'])} {_ci_pct(b_s3_t2['accuracy']['ci95'])} | **{_f4(b_s3_t2['roc_auc']['mean'])}** {_ci4(b_s3_t2['roc_auc']['ci95'])} | {_f4(b_s3_t2['roc_auc_conditional_secondary']['mean'])} | {_pct(b_s3_t3['accuracy']['mean'])} {_ci_pct(b_s3_t3['accuracy']['ci95'])} | **{_f4(b_s3_t3['roc_auc']['mean'])}** {_ci4(b_s3_t3['roc_auc']['ci95'])} | Majority Acc: {_pct(b_s3_m2['accuracy']['mean'])} / {_pct(b_s3_m3['accuracy']['mean'])} |

---

## Limitations

- **Undocumented label provenance:** The C5 dataset has no official annotation guidelines or annotator metadata; this prototype is for research only and **not for hiring decisions**.
- **Sequence truncation:** `all-MiniLM-L6-v2` reads only the beginning of each document (**about the first 250 word-pieces**; 254 usable WordPiece tokens after `[CLS]`/`[SEP]`).
- **Not validated on uploaded CVs:** Uploaded PDF/DOCX layouts differ from the benchmark's plain text; two-column PDFs and extraction differences can change predictions.
- **No demographic fairness audit:** No formal disparate-impact or subgroup fairness audit has been conducted across protected attributes.
- **Close-call predictions:** When the top two class probabilities differ by less than `0.05` or the top probability is below `0.45`, the app displays: *"Close call: the model is not confident; treat this as undecided."*
- **Model configuration difference ([`docs/MODEL_CONFIGS.md`](docs/MODEL_CONFIGS.md)):** The served model uses LightGBM `n_estimators=300, max_depth=6` (Config B) rather than the canonical J1 sweep's `n_estimators=200, max_depth=5` (Config A); across committed result files, the largest observed accuracy difference between configurations is **{_pp(cfg_s2_diff)}** on S2 ({_pct(s2_lgb['accuracy'])} vs {_pct(leak_s2_acc)}; S1 {_pct(s1_lgb['accuracy'])} vs {_pct(cfg_s1_abl_acc)} ablation / {_pct(cfg_s1_oof_acc)} OOF; Macro-F1 largest diff **{_pp(cfg_s2_f1_diff)}** on S2).

---

## Run Locally

```bat
scripts\\run_app_local.bat
```

This builds `build/hf_space/`, creates `.venv_app` from `requirements-space.txt` (CPU PyTorch + pinned `gradio==6.26.0` & `starlette==1.11.2`), verifies the Starlette version, and launches the Gradio UI at `http://127.0.0.1:7860/`.

- **Privacy:** Uploaded files and export JSONs are held in temporary storage (`GRADIO_TEMP_DIR`) and deleted within 10 minutes (`delete_cache=(300, 300)`); CV text is never written to server logs; browser run history (`Runs`) is disabled (`run_history=False`).
- **Primary Host:** Hugging Face Spaces (`docs/HF_SPACES_GUIDE.md`). Render's free 512 MB tier is not expected to fit the runtime dependencies.
- **Reproducibility & Data Setup:** See [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for clean-clone verification commands, `scripts/make_all.py`, and `ATS_DATA_DIR` / Kaggle provenance.

---

## License

MIT License.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate README.md from committed result JSONs.")
    parser.add_argument("--out", type=Path, default=ROOT / "README.md", help="Output path (default: README.md)")
    args = parser.parse_args()
    content = build_readme()
    args.out.write_text(content, encoding="utf-8", newline="\n")
    print(f"[OK] Generated {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
