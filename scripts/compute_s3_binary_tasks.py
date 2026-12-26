import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(REPO_ROOT / "results" / "s3_predictions.parquet")
y = df["y_true"].values
probs = df[["prob_0", "prob_1", "prob_2"]].values
preds = df["pred"].values
maj_preds = df["maj_pred"].values
clusters = (df["seed"].astype(str) + "_" + df["resume_id"].astype(str)).values

def _fast_bin(yt, yp, ys):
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
    n1, n0 = tp + fn, tn + fp
    if n1 > 0 and n0 > 0:
        ranks = rankdata(ys, method="average")
        auc = (ranks[yt == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    else:
        auc = np.nan
    return acc, bacc, mf1, auc

def _fast_3c(yt, yp, ys):
    n = len(yt)
    cm = np.bincount(yt * 3 + yp, minlength=9).reshape(3, 3)
    acc = np.trace(cm) / n
    rs, cs = cm.sum(axis=1), cm.sum(axis=0)
    bacc = np.where(rs > 0, np.diag(cm) / np.maximum(rs, 1), 0.0).mean()
    den = rs + cs
    mf1 = np.where(den > 0, 2 * np.diag(cm) / np.maximum(den, 1), 0.0).mean()
    aucs = []
    for c in range(3):
        yc = (yt == c).astype(int)
        if yc.sum() > 0 and (n - yc.sum()) > 0:
            aucs.append(_fast_bin(yc, (yp == c).astype(int), ys[:, c])[3])
    return acc, bacc, mf1, float(np.mean(aucs)) if len(aucs) == 3 else np.nan

def boot(yt, yp, ys, cl, is_mc=False, n_boot=1000, seed=42):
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
        out[k] = {"mean": round(float(pt[i]), 4), "ci95": [round(float(np.percentile(col, 2.5)), 4), round(float(np.percentile(col, 97.5)), 4)]}
    return out

maj_probs = np.zeros_like(probs)
maj_probs[np.arange(len(y)), maj_preds] = 1.0

m2 = y != 1
y2 = (y[m2] == 2).astype(int)
s2 = probs[m2, 2] / np.clip(probs[m2, 0] + probs[m2, 2], 1e-12, None)
maj_s2 = maj_probs[m2, 2] / np.clip(maj_probs[m2, 0] + maj_probs[m2, 2], 1e-12, None)

y3 = (y >= 1).astype(int)
s3 = probs[:, 1] + probs[:, 2]
maj_s3 = maj_probs[:, 1] + maj_probs[:, 2]

res = {
    "n_seeds": int(df["seed"].nunique()),
    "n_total_test_rows": int(len(df)),
    "priors_note": "JD-prior and resume-prior baselines are undefined for S3 because both resumes and JDs in the test set are strictly unseen in training.",
    "lightgbm_t2_dense": {
        "task1_3class": boot(y, preds, probs, clusters, is_mc=True),
        "task2_good_vs_nofit": {**boot(y2, (s2 >= 0.5).astype(int), s2, clusters[m2]), "n_samples": int(m2.sum()), "n_excluded_potential_fit": int((~m2).sum())},
        "task3_fit_vs_nofit": {**boot(y3, (s3 >= 0.5).astype(int), s3, clusters), "n_samples": int(len(y))},
    },
    "majority_baseline": {
        "task1_3class": boot(y, maj_preds, maj_probs, clusters, is_mc=True),
        "task2_good_vs_nofit": boot(y2, (maj_s2 >= 0.5).astype(int), maj_s2, clusters[m2]),
        "task3_fit_vs_nofit": boot(y3, (maj_s3 >= 0.5).astype(int), maj_s3, clusters),
    },
}
with open(REPO_ROOT / "results" / "s3_binary_tasks_results.json", "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
