"""Generate models/benchmark_summary.json from canonical J1 and binary result JSONs."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_benchmark_summary() -> dict:
    j1 = json.loads((PROJECT_ROOT / "reports" / "j1_sweep_results.json").read_text(encoding="utf-8"))
    b12 = json.loads((PROJECT_ROOT / "results" / "binary_tasks_results.json").read_text(encoding="utf-8"))
    b3 = json.loads((PROJECT_ROOT / "results" / "s3_binary_tasks_results.json").read_text(encoding="utf-8"))

    summary = {
        "source_files": [
            "reports/j1_sweep_results.json",
            "results/binary_tasks_results.json",
            "results/s3_binary_tasks_results.json",
        ],
        "scenarios": {
            "S1": {
                "label": "S1 (Cold Resume)",
                "three_class_accuracy": round(float(j1["S1_cold_resume"]["lightgbm"]["accuracy"]), 4),
                "majority_baseline_accuracy": round(float(j1["S1_cold_resume"]["majority"]["accuracy"]), 4),
                "good_vs_nofit_auc": round(float(b12["S1_cold_resume"]["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc"]["mean"]), 4),
                "good_vs_nofit_auc_cond_secondary": round(float(b12["S1_cold_resume"]["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc_conditional_secondary"]["mean"]), 4),
                "fit_vs_nofit_accuracy": round(float(b12["S1_cold_resume"]["lightgbm_t2_dense"]["task3_fit_vs_nofit"]["accuracy"]["mean"]), 4),
                "fit_vs_nofit_auc": round(float(b12["S1_cold_resume"]["lightgbm_t2_dense"]["task3_fit_vs_nofit"]["roc_auc"]["mean"]), 4),
            },
            "S2": {
                "label": "S2 (Cold JD)",
                "three_class_accuracy": round(float(j1["S2_cold_jd"]["lightgbm"]["accuracy"]), 4),
                "majority_baseline_accuracy": round(float(j1["S2_cold_jd"]["majority"]["accuracy"]), 4),
                "good_vs_nofit_auc": round(float(b12["S2_cold_jd"]["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc"]["mean"]), 4),
                "good_vs_nofit_auc_cond_secondary": round(float(b12["S2_cold_jd"]["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc_conditional_secondary"]["mean"]), 4),
                "fit_vs_nofit_accuracy": round(float(b12["S2_cold_jd"]["lightgbm_t2_dense"]["task3_fit_vs_nofit"]["accuracy"]["mean"]), 4),
                "fit_vs_nofit_auc": round(float(b12["S2_cold_jd"]["lightgbm_t2_dense"]["task3_fit_vs_nofit"]["roc_auc"]["mean"]), 4),
            },
            "S3": {
                "label": "S3 (Double Cold, 20-seed)",
                "three_class_accuracy": round(float(j1["S3_double_cold"]["lightgbm"]["accuracy"]), 4),
                "majority_baseline_accuracy": round(float(j1["S3_double_cold"]["majority"]["accuracy"]), 4),
                "good_vs_nofit_auc": round(float(b3["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc"]["mean"]), 4),
                "good_vs_nofit_auc_cond_secondary": round(float(b3["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc_conditional_secondary"]["mean"]), 4),
                "fit_vs_nofit_accuracy": round(float(b3["lightgbm_t2_dense"]["task3_fit_vs_nofit"]["accuracy"]["mean"]), 4),
                "fit_vs_nofit_auc": round(float(b3["lightgbm_t2_dense"]["task3_fit_vs_nofit"]["roc_auc"]["mean"]), 4),
            },
        },
    }
    out_path = PROJECT_ROOT / "models" / "benchmark_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = build_benchmark_summary()
    print(json.dumps(res, indent=2))
