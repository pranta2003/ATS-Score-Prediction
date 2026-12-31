"""Compute binary task reformulations and 3-class comparison from saved OOF predictions.

Pre-registered in docs/PREREG_BINARY.md.
Reads results/c5_lightgbm_oof_predictions.parquet and writes results/binary_tasks_results.json.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _fast_metrics_binary(yt, yp, ys):
    tp = np.sum((yt == 1) & (yp == 1))
    tn = np.sum((yt == 0) & (yp == 0))
    fp = np.sum((yt == 0) & (yp == 1))
    fn = np.sum((yt == 1) & (yp == 0))
    n = len(yt)
    acc = (tp + tn) / n
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bacc = 0.5 * (tpr + tnr)
    f1_1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f1_0 = (2 * tn) / (2 * tn + fn + fp) if (2 * tn + fn + fp) > 0 else 0.0
    mf1 = 0.5 * (f1_1 + f1_0)
    n1 = tp + fn
    n0 = tn + fp
    if n1 > 0 and n0 > 0:
        ranks = rankdata(ys, method="average")
        auc = (ranks[yt == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    else:
        auc = np.nan
    return acc, bacc, mf1, auc


def _fast_metrics_3class(yt, yp, ys):
    n = len(yt)
    cm = np.bincount(yt * 3 + yp, minlength=9).reshape(3, 3)
    acc = np.trace(cm) / n
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    recalls = np.where(row_sums > 0, np.diag(cm) / np.maximum(row_sums, 1), 0.0)
    bacc = recalls.mean()
    denom = row_sums + col_sums
    f1s = np.where(denom > 0, 2 * np.diag(cm) / np.maximum(denom, 1), 0.0)
    mf1 = f1s.mean()
    aucs = []
    for c in range(3):
        yc = (yt == c).astype(int)
        yc_pred = (yp == c).astype(int)
        if yc.sum() > 0 and (n - yc.sum()) > 0:
            aucs.append(_fast_metrics_binary(yc, yc_pred, ys[:, c])[3])
    auc = float(np.mean(aucs)) if len(aucs) == 3 else np.nan
    return acc, bacc, mf1, auc


def cluster_bootstrap_metrics(y_true, y_pred, y_score, clusters, is_multiclass=False, n_boot=1000, seed=42):
    """Compute point estimates and 95% cluster-bootstrap CIs for Acc, BalAcc, Macro-F1, ROC-AUC."""
    rng = np.random.RandomState(seed)
    unique_clusters = np.unique(clusters)
    cluster_to_idx = {c: np.where(clusters == c)[0] for c in unique_clusters}
    n_clusters = len(unique_clusters)

    def _eval(idx):
        yt = y_true[idx]
        yp = y_pred[idx]
        ys = y_score[idx]
        if is_multiclass:
            return _fast_metrics_3class(yt, yp, ys)
        return _fast_metrics_binary(yt, yp, ys)

    pt = _eval(np.arange(len(y_true)))
    boots = np.empty((n_boot, 4), dtype=np.float64)
    for b in range(n_boot):
        sampled_c = rng.choice(unique_clusters, size=n_clusters, replace=True)
        b_idx = np.concatenate([cluster_to_idx[c] for c in sampled_c])
        boots[b] = _eval(b_idx)

    names = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc"]
    out = {}
    for i, name in enumerate(names):
        col = boots[:, i]
        col = col[~np.isnan(col)]
        out[name] = {
            "mean": round(float(pt[i]), 4) if not np.isnan(pt[i]) else None,
            "ci95": [round(float(np.percentile(col, 2.5)), 4), round(float(np.percentile(col, 97.5)), 4)] if len(col) > 0 else None,
        }
    return out


def compute_oof_priors(df: pd.DataFrame, group_col: str, prior_col: str):
    """Compute strictly out-of-fold empirical class priors for prior_col and majority baseline."""
    y = df["y_true"].values
    gkf = GroupKFold(n_splits=5)
    prior_probs = np.zeros((len(df), 3), dtype=np.float64)
    maj_probs = np.zeros((len(df), 3), dtype=np.float64)

    for tr_idx, val_idx in gkf.split(df, y, groups=df[group_col]):
        df_tr = df.iloc[tr_idx]
        counts = np.bincount(y[tr_idx], minlength=3).astype(np.float64)
        glob_p = counts / counts.sum()
        maj_cls = int(np.argmax(counts))
        maj_one_hot = np.zeros(3, dtype=np.float64)
        maj_one_hot[maj_cls] = 1.0
        maj_probs[val_idx] = maj_one_hot

        ct = pd.crosstab(df_tr[prior_col], df_tr["y_true"]).reindex(columns=[0, 1, 2], fill_value=0)
        dist = ct.div(ct.sum(axis=1), axis=0)
        val_keys = df.iloc[val_idx][prior_col]
        prior_probs[val_idx] = np.array([dist.loc[k].values if k in dist.index else glob_p for k in val_keys], dtype=np.float64)

    return maj_probs, prior_probs


def eval_all_tasks(y_true, probs, clusters, is_constant_score=False):
    """Evaluate Task 1 (3-class), Task 2 (Good vs No Fit), Task 3 (Fit vs No Fit)."""
    # Task 1: 3-class
    pred_3 = np.argmax(probs, axis=1)
    score_3 = probs
    t1 = cluster_bootstrap_metrics(y_true, pred_3, score_3, clusters, is_multiclass=True)

    # Task 2: Good Fit (2) vs No Fit (0), Potential Fit (1) excluded
    # Pre-registered primary score: P(Good Fit); conditional-normalized P(Good)/(P(No)+P(Good)) is secondary
    mask2 = y_true != 1
    y2 = (y_true[mask2] == 2).astype(int)
    p2_raw = probs[mask2]
    denom = np.clip(p2_raw[:, 0] + p2_raw[:, 2], 1e-12, None)
    s2_primary = p2_raw[:, 2]
    s2_cond = p2_raw[:, 2] / denom
    pred2 = (p2_raw[:, 2] >= p2_raw[:, 0]).astype(int)
    t2 = cluster_bootstrap_metrics(y2, pred2, s2_primary, clusters[mask2], is_multiclass=False)
    t2_cond = cluster_bootstrap_metrics(y2, pred2, s2_cond, clusters[mask2], is_multiclass=False)
    t2["roc_auc_conditional_secondary"] = t2_cond["roc_auc"]
    t2["n_samples"] = int(mask2.sum())
    t2["n_excluded_potential_fit"] = int((~mask2).sum())

    # Task 3: Fit (1 or 2) vs No Fit (0)
    y3 = (y_true >= 1).astype(int)
    s3 = probs[:, 1] + probs[:, 2]
    pred3 = (s3 >= 0.5).astype(int)
    t3 = cluster_bootstrap_metrics(y3, pred3, s3, clusters, is_multiclass=False)
    t3["n_samples"] = int(len(y_true))

    return {
        "task1_3class": t1,
        "task2_good_vs_nofit": t2,
        "task3_fit_vs_nofit": t3,
    }


def paired_cluster_bootstrap_diff(y_true, probs_a, probs_b, clusters, n_boot=1000, seed=42):
    """Compute paired cluster-bootstrap CIs of (model_a - model_b) for accuracy and ROC-AUC."""
    rng = np.random.RandomState(seed)

    def _run_task(yt, pa, pb, cl, is_multiclass=False, pred_a=None, pred_b=None, score_a=None, score_b=None):
        u_cl = np.unique(cl)
        c2i = {c: np.where(cl == c)[0] for c in u_cl}
        n_c = len(u_cl)

        def _pair(idx):
            if is_multiclass:
                ma = _fast_metrics_3class(yt[idx], pred_a[idx], score_a[idx])
                mb = _fast_metrics_3class(yt[idx], pred_b[idx], score_b[idx])
            else:
                ma = _fast_metrics_binary(yt[idx], pred_a[idx], score_a[idx])
                mb = _fast_metrics_binary(yt[idx], pred_b[idx], score_b[idx])
            return ma[0] - mb[0], ma[3] - mb[3]

        pt_acc, pt_auc = _pair(np.arange(len(yt)))
        boots = np.empty((n_boot, 2), dtype=np.float64)
        for b in range(n_boot):
            sc = rng.choice(u_cl, size=n_c, replace=True)
            b_idx = np.concatenate([c2i[c] for c in sc])
            boots[b] = _pair(b_idx)
        out = {}
        for i, name, pt in [(0, "delta_accuracy", pt_acc), (1, "delta_roc_auc", pt_auc)]:
            col = boots[:, i]
            col = col[~np.isnan(col)]
            out[name] = {
                "mean": round(float(pt), 4) if not np.isnan(pt) else None,
                "ci95": [round(float(np.percentile(col, 2.5)), 4), round(float(np.percentile(col, 97.5)), 4)] if len(col) > 0 else None,
            }
        return out

    # Task 1: 3-class
    t1 = _run_task(
        y_true, probs_a, probs_b, clusters, is_multiclass=True,
        pred_a=np.argmax(probs_a, axis=1), pred_b=np.argmax(probs_b, axis=1),
        score_a=probs_a, score_b=probs_b,
    )
    # Task 2: Good vs No Fit (primary score = P(Good Fit))
    m2 = y_true != 1
    y2 = (y_true[m2] == 2).astype(int)
    sa2 = probs_a[m2, 2]
    sb2 = probs_b[m2, 2]
    t2 = _run_task(
        y2, probs_a[m2], probs_b[m2], clusters[m2], is_multiclass=False,
        pred_a=(probs_a[m2, 2] >= probs_a[m2, 0]).astype(int),
        pred_b=(probs_b[m2, 2] >= probs_b[m2, 0]).astype(int),
        score_a=sa2, score_b=sb2,
    )
    # Task 3: Fit vs No Fit
    y3 = (y_true >= 1).astype(int)
    sa3 = probs_a[:, 1] + probs_a[:, 2]
    sb3 = probs_b[:, 1] + probs_b[:, 2]
    t3 = _run_task(
        y3, probs_a, probs_b, clusters, is_multiclass=False,
        pred_a=(sa3 >= 0.5).astype(int), pred_b=(sb3 >= 0.5).astype(int),
        score_a=sa3, score_b=sb3,
    )
    return {"task1_3class": t1, "task2_good_vs_nofit": t2, "task3_fit_vs_nofit": t3}


def main():
    oof_path = PROJECT_ROOT / "results" / "c5_lightgbm_oof_predictions.parquet"
    df = pd.read_parquet(oof_path)
    y = df["y_true"].values

    s1_probs = df[["s1_prob_0", "s1_prob_1", "s1_prob_2"]].values
    s2_probs = df[["s2_prob_0", "s2_prob_1", "s2_prob_2"]].values

    s1_maj, s1_jd_prior = compute_oof_priors(df, group_col="resume_id", prior_col="jd_id")
    s2_maj, s2_res_prior = compute_oof_priors(df, group_col="jd_id", prior_col="resume_id")

    res_clusters = df["resume_id"].values
    jd_clusters = df["jd_id"].values

    results = {
        "source_oof_file": "results/c5_lightgbm_oof_predictions.parquet",
        "preregistration": "docs/PREREG_BINARY.md",
        "n_total_pairs": int(len(df)),
        "s3_status": "NOT EVALUATED — per-seed saved OOF predictions do not exist for the 20-seed LightGBM sweep.",
        "S1_cold_resume": {
            "cluster_unit": "resume_id",
            "lightgbm_t2_dense": eval_all_tasks(y, s1_probs, res_clusters),
            "jd_prior_baseline": eval_all_tasks(y, s1_jd_prior, res_clusters),
            "majority_baseline": eval_all_tasks(y, s1_maj, res_clusters),
            "paired_diff_vs_jd_prior": paired_cluster_bootstrap_diff(y, s1_probs, s1_jd_prior, res_clusters),
        },
        "S2_cold_jd": {
            "cluster_unit": "jd_id",
            "lightgbm_t2_dense": eval_all_tasks(y, s2_probs, jd_clusters),
            "resume_prior_baseline": eval_all_tasks(y, s2_res_prior, jd_clusters),
            "majority_baseline": eval_all_tasks(y, s2_maj, jd_clusters),
            "paired_diff_vs_resume_prior": paired_cluster_bootstrap_diff(y, s2_probs, s2_res_prior, jd_clusters),
        },
    }

    out_path = PROJECT_ROOT / "results" / "binary_tasks_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[OK] Binary task results saved to {out_path}")

    # Print compact summary
    for scen in ["S1_cold_resume", "S2_cold_jd"]:
        print(f"\n=== {scen} ===")
        for model_key in results[scen]:
            if model_key == "cluster_unit":
                continue
            print(f"  -- {model_key} --")
            if model_key.startswith("paired_diff_"):
                for task_key, m in results[scen][model_key].items():
                    print(f"    {task_key}: dAcc={m['delta_accuracy']['mean']:+.4f} {m['delta_accuracy']['ci95']} | dAUC={m['delta_roc_auc']['mean']:+.4f} {m['delta_roc_auc']['ci95']}")
                continue
            for task_key, m in results[scen][model_key].items():
                print(
                    f"    {task_key}: Acc={m['accuracy']['mean']:.4f} {m['accuracy']['ci95']} | "
                    f"BalAcc={m['balanced_accuracy']['mean']:.4f} {m['balanced_accuracy']['ci95']} | "
                    f"MacroF1={m['macro_f1']['mean']:.4f} {m['macro_f1']['ci95']} | "
                    f"AUC={m['roc_auc']['mean']:.4f} {m['roc_auc']['ci95']}"
                )


if __name__ == "__main__":
    main()
