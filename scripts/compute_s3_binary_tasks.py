"""Compute S3 binary & 3-class metrics with resume_id (primary) and jd_id (secondary) cluster bootstraps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fast_bin(yt: np.ndarray, yp: np.ndarray, ys: np.ndarray) -> tuple[float, float, float, float]:
    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    n = len(yt)
    acc = (tp + tn) / n
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bacc = 0.5 * (tpr + tnr)
    f1_1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f1_0 = (2 * tn) / (2 * tn + fn + fp) if (2 * tn + fn + fp) > 0 else 0.0
    mf1 = 0.5 * (f1_1 + f1_0)
    n1, n0 = tp + fn, tn + fp
    if n1 > 0 and n0 > 0:
        ranks = rankdata(ys, method="average")
        auc = float((ranks[yt == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    else:
        auc = float("nan")
    return acc, bacc, mf1, auc


def _fast_3c(yt: np.ndarray, yp: np.ndarray, ys: np.ndarray) -> tuple[float, float, float, float]:
    n = len(yt)
    cm = np.bincount(yt * 3 + yp, minlength=9).reshape(3, 3)
    acc = float(np.trace(cm) / n)
    rs, cs = cm.sum(axis=1), cm.sum(axis=0)
    bacc = float(np.where(rs > 0, np.diag(cm) / np.maximum(rs, 1), 0.0).mean())
    den = rs + cs
    mf1 = float(np.where(den > 0, 2 * np.diag(cm) / np.maximum(den, 1), 0.0).mean())
    aucs = []
    for c in range(3):
        yc = (yt == c).astype(int)
        if yc.sum() > 0 and (n - yc.sum()) > 0:
            aucs.append(_fast_bin(yc, (yp == c).astype(int), ys[:, c])[3])
    return acc, bacc, mf1, float(np.mean(aucs)) if len(aucs) == 3 else float("nan")


def boot(
    yt: np.ndarray,
    yp: np.ndarray,
    ys: np.ndarray,
    cl: np.ndarray,
    is_mc: bool = False,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    rng = np.random.RandomState(seed)
    ucl = np.unique(cl)
    c2i = {c: np.where(cl == c)[0] for c in ucl}
    fn = _fast_3c if is_mc else _fast_bin
    pt = fn(yt, yp, ys)
    arr = np.empty((n_boot, 4))
    for b in range(n_boot):
        sc = rng.choice(ucl, size=len(ucl), replace=True)
        idx = np.concatenate([c2i[c] for c in sc])
        arr[b] = fn(yt[idx], yp[idx], ys[idx])
    out = {}
    for i, k in enumerate(["accuracy", "balanced_accuracy", "macro_f1", "roc_auc"]):
        col = arr[:, i]
        col = col[~np.isnan(col)]
        lo, hi = float(np.percentile(col, 2.5)), float(np.percentile(col, 97.5))
        out[k] = {
            "mean": round(float(pt[i]), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "width": round(hi - lo, 4),
        }
    return out


def paired_boot(
    yt: np.ndarray,
    yp_m: np.ndarray,
    ys_m: np.ndarray,
    yp_b: np.ndarray,
    ys_b: np.ndarray,
    cl: np.ndarray,
    is_mc: bool = False,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    rng = np.random.RandomState(seed)
    ucl = np.unique(cl)
    c2i = {c: np.where(cl == c)[0] for c in ucl}
    fn = _fast_3c if is_mc else _fast_bin
    pt_m, pt_b = fn(yt, yp_m, ys_m), fn(yt, yp_b, ys_b)
    d_acc_pt = float(pt_m[0] - pt_b[0])
    d_auc_pt = float(pt_m[3] - pt_b[3])
    d_acc = np.empty(n_boot)
    d_auc = np.empty(n_boot)
    for b in range(n_boot):
        sc = rng.choice(ucl, size=len(ucl), replace=True)
        idx = np.concatenate([c2i[c] for c in sc])
        rm, rb = fn(yt[idx], yp_m[idx], ys_m[idx]), fn(yt[idx], yp_b[idx], ys_b[idx])
        d_acc[b] = rm[0] - rb[0]
        d_auc[b] = rm[3] - rb[3]
    d_auc = d_auc[~np.isnan(d_auc)]
    return {
        "delta_accuracy": {
            "mean": round(d_acc_pt, 4),
            "ci95": [round(float(np.percentile(d_acc, 2.5)), 4), round(float(np.percentile(d_acc, 97.5)), 4)],
        },
        "delta_roc_auc": {
            "mean": round(d_auc_pt, 4),
            "ci95": [round(float(np.percentile(d_auc, 2.5)), 4), round(float(np.percentile(d_auc, 97.5)), 4)],
        },
    }


def _pick_wider(r_block: dict, j_block: dict) -> dict:
    merged = {}
    for metric in ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc"]:
        rw = r_block[metric]["width"]
        jw = j_block[metric]["width"]
        chosen = dict(r_block[metric] if rw >= jw else j_block[metric])
        chosen["wider_cluster"] = "resume_id" if rw >= jw else "jd_id"
        merged[metric] = chosen
    return merged


def main() -> None:
    df = pd.read_parquet(REPO_ROOT / "results" / "s3_predictions.parquet")
    y = df["y_true"].values
    probs = df[["prob_0", "prob_1", "prob_2"]].values
    preds = df["pred"].values
    maj_preds = df["maj_pred"].values
    maj_probs = np.zeros_like(probs)
    maj_probs[np.arange(len(y)), maj_preds] = 1.0

    m2 = y != 1
    y2 = (y[m2] == 2).astype(int)
    s2 = probs[m2, 2]
    s2_cond = probs[m2, 2] / np.clip(probs[m2, 0] + probs[m2, 2], 1e-12, None)
    pred2 = (probs[m2, 2] >= probs[m2, 0]).astype(int)
    maj_s2 = maj_probs[m2, 2]
    maj_pred2 = (maj_probs[m2, 2] >= maj_probs[m2, 0]).astype(int)

    y3 = (y >= 1).astype(int)
    s3 = probs[:, 1] + probs[:, 2]
    maj_s3 = maj_probs[:, 1] + maj_probs[:, 2]

    cl_old = (df["seed"].astype(str) + "_" + df["resume_id"].astype(str)).values
    cl_res = df["resume_id"].values
    cl_jd = df["jd_id"].values

    def _run_suite(cl: np.ndarray, m2_cl: np.ndarray) -> dict:
        return {
            "lightgbm_t2_dense": {
                "task1_3class": boot(y, preds, probs, cl, is_mc=True),
                "task2_good_vs_nofit": {
                    **boot(y2, pred2, s2, m2_cl),
                    "roc_auc_conditional_secondary": boot(y2, pred2, s2_cond, m2_cl)["roc_auc"],
                    "n_samples": int(m2.sum()),
                    "n_excluded_potential_fit": int((~m2).sum()),
                },
                "task3_fit_vs_nofit": {
                    **boot(y3, (s3 >= 0.5).astype(int), s3, cl),
                    "n_samples": int(len(y)),
                },
            },
            "majority_baseline": {
                "task1_3class": boot(y, maj_preds, maj_probs, cl, is_mc=True),
                "task2_good_vs_nofit": boot(y2, maj_pred2, maj_s2, m2_cl),
                "task3_fit_vs_nofit": boot(y3, (maj_s3 >= 0.5).astype(int), maj_s3, cl),
            },
            "paired_diff_vs_majority": {
                "task1_3class": paired_boot(y, preds, probs, maj_preds, maj_probs, cl, is_mc=True),
                "task2_good_vs_nofit": paired_boot(y2, pred2, s2, maj_pred2, maj_s2, m2_cl),
                "task3_fit_vs_nofit": paired_boot(y3, (s3 >= 0.5).astype(int), s3, (maj_s3 >= 0.5).astype(int), maj_s3, cl),
            },
        }

    old_suite = _run_suite(cl_old, cl_old[m2])
    res_suite = _run_suite(cl_res, cl_res[m2])
    jd_suite = _run_suite(cl_jd, cl_jd[m2])

    wider_lgb = {
        "task1_3class": _pick_wider(res_suite["lightgbm_t2_dense"]["task1_3class"], jd_suite["lightgbm_t2_dense"]["task1_3class"]),
        "task2_good_vs_nofit": {
            **_pick_wider(res_suite["lightgbm_t2_dense"]["task2_good_vs_nofit"], jd_suite["lightgbm_t2_dense"]["task2_good_vs_nofit"]),
            "roc_auc_conditional_secondary": (
                res_suite["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc_conditional_secondary"]
                if res_suite["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc_conditional_secondary"]["width"]
                >= jd_suite["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc_conditional_secondary"]["width"]
                else jd_suite["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc_conditional_secondary"]
            ),
            "n_samples": int(m2.sum()),
            "n_excluded_potential_fit": int((~m2).sum()),
        },
        "task3_fit_vs_nofit": {
            **_pick_wider(res_suite["lightgbm_t2_dense"]["task3_fit_vs_nofit"], jd_suite["lightgbm_t2_dense"]["task3_fit_vs_nofit"]),
            "n_samples": int(len(y)),
        },
    }

    out = {
        "n_seeds": int(df["seed"].nunique()),
        "n_total_test_rows": int(len(df)),
        "n_unique_resumes": int(df["resume_id"].nunique()),
        "n_unique_jds": int(df["jd_id"].nunique()),
        "priors_note": "JD-prior and resume-prior baselines are undefined for S3 because both resumes and JDs in the test set are strictly unseen in training.",
        "lightgbm_t2_dense": wider_lgb,
        "majority_baseline": res_suite["majority_baseline"],
        "paired_diff_vs_majority_resume_id": res_suite["paired_diff_vs_majority"],
        "paired_diff_vs_majority_jd_id": jd_suite["paired_diff_vs_majority"],
        "by_cluster_scheme": {
            "seed_plus_resume_id_legacy": old_suite["lightgbm_t2_dense"],
            "resume_id_primary": res_suite["lightgbm_t2_dense"],
            "jd_id_secondary": jd_suite["lightgbm_t2_dense"],
        },
    }
    out_path = REPO_ROOT / "results" / "s3_binary_tasks_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    for tk in ("task1_3class", "task2_good_vs_nofit", "task3_fit_vs_nofit"):
        o = old_suite["lightgbm_t2_dense"][tk]
        r = res_suite["lightgbm_t2_dense"][tk]
        j = jd_suite["lightgbm_t2_dense"][tk]
        pr = res_suite["paired_diff_vs_majority"][tk]
        pj = jd_suite["paired_diff_vs_majority"][tk]
        print(f"=== {tk} ===")
        print(f"  Acc: old={o['accuracy']['ci95']} (w={o['accuracy']['width']}) | res={r['accuracy']['ci95']} (w={r['accuracy']['width']}) | jd={j['accuracy']['ci95']} (w={j['accuracy']['width']})")
        print(f"  AUC: old={o['roc_auc']['ci95']} (w={o['roc_auc']['width']}) | res={r['roc_auc']['ci95']} (w={r['roc_auc']['width']}) | jd={j['roc_auc']['ci95']} (w={j['roc_auc']['width']})")
        print(f"  Paired(model-maj) res: dAcc={pr['delta_accuracy']} dAUC={pr['delta_roc_auc']}")
        print(f"  Paired(model-maj) jd : dAcc={pj['delta_accuracy']} dAUC={pj['delta_roc_auc']}")


if __name__ == "__main__":
    main()
