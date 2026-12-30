"""Regenerate Section 7 of reports/PAPER_NUMBERS.md from binary_tasks_results.json and s3_binary_tasks_results.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _f4(v):
    return f"{v:.4f}"


def _ci(c):
    return f"[{c[0]:.4f}, {c[1]:.4f}]"


def build_section7() -> str:
    b = json.loads((ROOT / "results" / "binary_tasks_results.json").read_text(encoding="utf-8"))
    s3 = json.loads((ROOT / "results" / "s3_binary_tasks_results.json").read_text(encoding="utf-8"))

    lines = [
        "## 7. Binary Task Reformulations & 3-Class Comparison (Pre-Registered)",
        "- Pre-registration: `docs/PREREG_BINARY.md`, `docs/PREREG_BINARY_S3.md`, and `docs/PREREG_AMENDMENTS.md`; Config tags (`docs/MODEL_CONFIGS.md`): S1/S2 OOF uses **Config B** (`300/6`, `results/binary_tasks_results.json`, `n=8,000`), S3 uses **Config A** (`200/5`, `results/s3_binary_tasks_results.json`, `results/s3_predictions.parquet`, `n=3,610`; Phase 13 Steps 1–3 NOT RUN by user decision).",
        "- Primary binary score: `P(Good Fit)` for `task2_good_vs_nofit` and `P(Potential Fit) + P(Good Fit)` for `task3_fit_vs_nofit`; conditional-normalized `P(Good)/(P(No)+P(Good))` is reported as secondary (`Cond-Norm AUC`).",
        "",
        "| Scenario | Config | Source Artifact | Scope |",
        "|---|---|---|---|",
        "| **S1 (Cold-Resume)** | **B** (`300/6`) | `results/binary_tasks_results.json` | 5-fold OOF (`n=8,000`) |",
        "| **S2 (Cold-JD)** | **B** (`300/6`) | `results/binary_tasks_results.json` | 5-fold OOF (`n=8,000`) |",
        "| **S3 (Double-Cold)** | **A** (`200/5`) | `results/s3_binary_tasks_results.json` | 20-seed pooled (`n=3,610`) |",
        "",
    ]

    for scen_key, label, prior_key, prior_label, paired_key in [
        ("S1_cold_resume", "S1 (Cold Resume, cluster-bootstrap by `resume_id`)", "jd_prior_baseline", "JD-Prior", "paired_diff_vs_jd_prior"),
        ("S2_cold_jd", "S2 (Cold JD, cluster-bootstrap by `jd_id`)", "resume_prior_baseline", "Resume-Prior", "paired_diff_vs_resume_prior"),
    ]:
        sc = b[scen_key]
        lines.append(f"- **{label}**:")
        for tkey, tdesc in [
            ("task1_3class", "`task1_3class` (`n=8,000`)"),
            ("task2_good_vs_nofit", "`task2_good_vs_nofit` (`n=6,000`, 2,000 `Potential Fit` excluded)"),
            ("task3_fit_vs_nofit", "`task3_fit_vs_nofit` (`n=8,000`, `Potential + Good` merged)"),
        ]:
            m = sc["lightgbm_t2_dense"][tkey]
            p = sc[prior_key][tkey]
            maj = sc["majority_baseline"][tkey]
            pd = sc[paired_key][tkey]
            cond_str = ""
            if "roc_auc_conditional_secondary" in m:
                cond_str = (
                    f", Cond-Norm AUC (sec) = `{_f4(m['roc_auc_conditional_secondary']['mean'])}` "
                    f"{_ci(m['roc_auc_conditional_secondary']['ci95'])}"
                )
            p_cond_str = ""
            if "roc_auc_conditional_secondary" in p:
                p_cond_str = f" (Cond-Norm sec `{_f4(p['roc_auc_conditional_secondary']['mean'])}`)"
            lines.append(
                f"  - {tdesc}: LightGBM Acc = `{_f4(m['accuracy']['mean'])}` {_ci(m['accuracy']['ci95'])}, "
                f"BalAcc = `{_f4(m['balanced_accuracy']['mean'])}` {_ci(m['balanced_accuracy']['ci95'])}, "
                f"Macro-F1 = `{_f4(m['macro_f1']['mean'])}` {_ci(m['macro_f1']['ci95'])}, "
                f"Primary ROC-AUC = `{_f4(m['roc_auc']['mean'])}` {_ci(m['roc_auc']['ci95'])}{cond_str} | "
                f"{prior_label} Acc = `{_f4(p['accuracy']['mean'])}` {_ci(p['accuracy']['ci95'])}, "
                f"BalAcc = `{_f4(p['balanced_accuracy']['mean'])}`, Macro-F1 = `{_f4(p['macro_f1']['mean'])}`, "
                f"Primary ROC-AUC = `{_f4(p['roc_auc']['mean'])}`{p_cond_str} | "
                f"Paired `(Model - {prior_label})`: $\\Delta$Acc = `+{_f4(pd['delta_accuracy']['mean'])}` {_ci(pd['delta_accuracy']['ci95'])}, "
                f"$\\Delta$AUC = `+{_f4(pd['delta_roc_auc']['mean'])}` {_ci(pd['delta_roc_auc']['ci95'])} | "
                f"Majority Acc = `{_f4(maj['accuracy']['mean'])}`"
            )

    lines.append(
        "- **S3 (Double-Cold, 20 seeds pooled, `n=3,610`; wider of `resume_id` / `jd_id` cluster bootstraps — `jd_id` is wider on all tasks; JD-prior & resume-prior undefined)**:"
    )
    for tkey, tdesc in [
        ("task1_3class", "`task1_3class` (`n=3,610`)"),
        ("task2_good_vs_nofit", "`task2_good_vs_nofit` (`n=2,678`, 932 `Potential Fit` excluded)"),
        ("task3_fit_vs_nofit", "`task3_fit_vs_nofit` (`n=3,610`, `Potential + Good` merged)"),
    ]:
        m = s3["lightgbm_t2_dense"][tkey]
        res_ci = s3["by_cluster_scheme"]["resume_id_primary"][tkey]["accuracy"]["ci95"]
        maj = s3["majority_baseline"][tkey]
        pd = s3["paired_diff_vs_majority_jd_id"][tkey]
        cond_str = ""
        if "roc_auc_conditional_secondary" in m:
            cond_str = (
                f", Cond-Norm AUC (sec) = `{_f4(m['roc_auc_conditional_secondary']['mean'])}` "
                f"{_ci(m['roc_auc_conditional_secondary']['ci95'])}"
            )
        lines.append(
            f"  - {tdesc}: LightGBM Acc = `{_f4(m['accuracy']['mean'])}` {_ci(m['accuracy']['ci95'])} (`resume_id` {_ci(res_ci)}), "
            f"BalAcc = `{_f4(m['balanced_accuracy']['mean'])}` {_ci(m['balanced_accuracy']['ci95'])}, "
            f"Macro-F1 = `{_f4(m['macro_f1']['mean'])}` {_ci(m['macro_f1']['ci95'])}, "
            f"Primary ROC-AUC = `{_f4(m['roc_auc']['mean'])}` {_ci(m['roc_auc']['ci95'])}{cond_str} | "
            f"Paired `(Model - Majority)`: $\\Delta$Acc = `+{_f4(pd['delta_accuracy']['mean'])}` {_ci(pd['delta_accuracy']['ci95'])}, "
            f"$\\Delta$AUC = `+{_f4(pd['delta_roc_auc']['mean'])}` {_ci(pd['delta_roc_auc']['ci95'])} | "
            f"Majority Acc = `{_f4(maj['accuracy']['mean'])}`"
        )
    return "\n".join(lines)


def main():
    pn_path = ROOT / "reports" / "PAPER_NUMBERS.md"
    text = pn_path.read_text(encoding="utf-8")
    start = text.index("## 7. Binary Task Reformulations")
    end = text.index("\n## 8. S1 / S2 3-Class Reconciliation")
    updated = text[:start] + build_section7() + "\n" + text[end:]
    pn_path.write_text(updated, encoding="utf-8", newline="\n")
    print(f"Updated {pn_path}")


if __name__ == "__main__":
    main()
