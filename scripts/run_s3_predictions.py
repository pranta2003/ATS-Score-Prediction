"""Re-run canonical J1 Scenario S3 (20 seeds) solely to save per-seed test predictions.

Pre-registered in docs/PREREG_BINARY_S3.md.
Uses exact canonical J1 split logic (seeds 42..61, 15% disjoint resume/JD holdout),
T2 Dense features, and J1 LightGBM hyperparameters (n_estimators=200, max_depth=5).
"""

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ats.adapters.registry import get_adapter
from src.ats.embeddings import build_pair_features


def main():
    t0 = time.time()
    adapter = get_adapter("c5")
    df = adapter.load().reset_index(drop=True)

    classes = ["No Fit", "Potential Fit", "Good Fit"]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    df["label_idx"] = [class_to_idx[c] for c in df["label_class"]]
    y = df["label_idx"].values

    X = build_pair_features(df, "c5", include_late_interaction=False)
    print(f"Loaded C5: {len(df)} pairs, X shape={X.shape}", flush=True)

    all_resumes = np.array(df["resume_id"].unique())
    all_jds = np.array(df["jd_id"].unique())
    seeds = [42 + i for i in range(20)]

    rows = []
    seed_summaries = []
    for s in seeds:
        rng = np.random.RandomState(s)
        te_res = set(rng.choice(all_resumes, size=int(np.ceil(0.15 * len(all_resumes))), replace=False))
        te_jds = set(rng.choice(all_jds, size=int(np.ceil(0.15 * len(all_jds))), replace=False))

        is_te = df["resume_id"].isin(te_res) & df["jd_id"].isin(te_jds)
        is_tr = (~df["resume_id"].isin(te_res)) & (~df["jd_id"].isin(te_jds))

        tr_idx = np.where(is_tr)[0]
        te_idx = np.where(is_te)[0]
        if len(te_idx) == 0:
            continue

        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            num_leaves=31,
            random_state=s,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(X[tr_idx], y[tr_idx])
        probs = clf.predict_proba(X[te_idx])
        preds = np.argmax(probs, axis=1)

        maj_c = int(pd.Series(y[tr_idx]).mode()[0])
        acc = float(accuracy_score(y[te_idx], preds))
        mf1 = float(f1_score(y[te_idx], preds, average="macro", zero_division=0))
        auc = float(roc_auc_score(y[te_idx], probs, multi_class="ovr", average="macro"))
        seed_summaries.append({"seed": s, "n_test": int(len(te_idx)), "acc": acc, "macro_f1": mf1, "auc": auc})
        print(f"  Seed {s}: n_te={len(te_idx)} | acc={acc:.4f} | f1={mf1:.4f} | auc={auc:.4f}", flush=True)

        for k, idx in enumerate(te_idx):
            rows.append({
                "seed": s,
                "pair_id": int(idx),
                "resume_id": str(df.iloc[idx]["resume_id"]),
                "jd_id": str(df.iloc[idx]["jd_id"]),
                "y_true": int(y[idx]),
                "pred": int(preds[k]),
                "maj_pred": maj_c,
                "prob_0": float(probs[k, 0]),
                "prob_1": float(probs[k, 1]),
                "prob_2": float(probs[k, 2]),
            })

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / "s3_predictions.parquet"
    pd.DataFrame(rows).to_parquet(out_pq, index=False)

    summary = {
        "n_seeds": len(seed_summaries),
        "n_total_test_rows": len(rows),
        "mean_accuracy": float(np.mean([r["acc"] for r in seed_summaries])),
        "mean_macro_f1": float(np.mean([r["macro_f1"] for r in seed_summaries])),
        "mean_macro_roc_auc": float(np.mean([r["auc"] for r in seed_summaries])),
        "elapsed_sec": round(time.time() - t0, 2),
        "per_seed": seed_summaries,
    }
    with open(out_dir / "s3_predictions_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved {len(rows)} S3 predictions to {out_pq} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
