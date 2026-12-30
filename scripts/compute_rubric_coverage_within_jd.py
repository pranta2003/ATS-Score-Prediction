"""Compute post-hoc cleaned-vocabulary within-JD coverage AUCs and paired JD-bootstrap CIs.

Uses the exact 137 eligible S2 JDs matching results/missing_statistics.json
(len >= 5 candidates, >= 1 Good Fit, >= 1 No Fit) and saved OOF predictions only:
  - results/c5_lightgbm_oof_predictions.parquet (full T2 Dense LightGBM S2 OOF)
  - cache/s2_resume_only_oof_probs_cac23ebfee4b.npy (resume-only LightGBM S2 OOF)
  - results/missing_statistics.json (canonical single-model S2 within-JD CIs)

Writes results/rubric_coverage_within_jd.json.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ats.adapters import get_adapter

SKILL_ALIASES: dict[str, str] = {
    "js": "javascript",
    "ts": "typescript",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "sklearn": "scikit-learn",
    "tf": "tensorflow",
    "gcp": "google cloud",
    "pos": "point of sale",
    "cicd": "ci/cd",
    "ci cd": "ci/cd",
    "rest apis": "rest api",
    "restful apis": "rest api",
    "nodejs": "node.js",
    "reactjs": "react",
    "vuejs": "vue.js",
    "nextjs": "next.js",
    "golang": "go",
}


def _load_vocab() -> tuple[str, ...]:
    local_path = PROJECT_ROOT / "data" / "skills_vocab.txt"
    if local_path.exists():
        raw = local_path.read_text(encoding="utf-8")
    else:
        raw = subprocess.check_output(
            ["git", "show", "feat/app-ui:data/skills_vocab.txt"], cwd=str(PROJECT_ROOT)
        ).decode("utf-8")
    terms = [
        line.strip().lower()
        for line in raw.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return tuple(dict.fromkeys(terms))


def _boot_mean_ci(arr: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.RandomState(seed)
    m = len(arr)
    means = [float(np.mean(rng.choice(arr, size=m, replace=True))) for _ in range(n_boot)]
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci95_of_mean": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
    }


def main() -> None:
    vocab = _load_vocab()
    vocab_set = set(vocab)
    terms = vocab_set | set(SKILL_ALIASES.keys())
    ordered = sorted(terms, key=len, reverse=True)
    rx = re.compile(
        r"(?<![A-Za-z0-9_+#])(?:" + "|".join(re.escape(t) for t in ordered if t) + r")(?![A-Za-z0-9_+#])",
        re.IGNORECASE,
    )

    def extract_skills(text: str) -> set[str]:
        if not text:
            return set()
        found: set[str] = set()
        for match in rx.finditer(text):
            raw_tok = match.group(0).lower()
            canonical = SKILL_ALIASES.get(raw_tok, raw_tok)
            if canonical in vocab_set or raw_tok in SKILL_ALIASES:
                found.add(canonical)
        return found

    df = get_adapter("c5").load().reset_index(drop=True)
    oof = pd.read_parquet(PROJECT_ROOT / "results" / "c5_lightgbm_oof_predictions.parquet")
    res_only = np.load(PROJECT_ROOT / "cache" / "s2_resume_only_oof_probs_cac23ebfee4b.npy")
    missing_stats = json.loads((PROJECT_ROOT / "results" / "missing_statistics.json").read_text(encoding="utf-8"))

    assert len(df) == len(oof) == len(res_only) == 8000
    assert (df["resume_id"].values == oof["resume_id"].values).all()
    assert (df["jd_id"].values == oof["jd_id"].values).all()

    y = oof["y_true"].values
    p_full = oof["s2_prob_2"].values
    p_res = res_only[:, 2]

    res_skills = {
        rid: extract_skills(txt)
        for rid, txt in df.drop_duplicates("resume_id")[["resume_id", "resume_text"]].values
    }
    jd_skills = {
        jid: extract_skills(txt)
        for jid, txt in df.drop_duplicates("jd_id")[["jd_id", "jd_text"]].values
    }
    res_wc = {
        rid: len(str(txt).split())
        for rid, txt in df.drop_duplicates("resume_id")[["resume_id", "resume_text"]].values
    }

    cov_scores = np.zeros(len(df), dtype=np.float64)
    cnt_scores = np.zeros(len(df), dtype=np.float64)
    wc_scores = np.zeros(len(df), dtype=np.float64)
    for i, (rid, jid) in enumerate(zip(df["resume_id"], df["jd_id"])):
        rs = res_skills[rid]
        js = jd_skills[jid]
        cnt_scores[i] = len(rs)
        wc_scores[i] = res_wc[rid]
        cov_scores[i] = (len(rs & js) / len(js)) if len(js) > 0 else 0.0

    aucs_cov, aucs_cnt, aucs_wc, aucs_res, aucs_full = [], [], [], [], []
    for jid, grp in df.groupby("jd_id"):
        idx = grp.index.values
        yg = y[idx]
        if len(idx) >= 5 and np.any(yg == 2) and np.any(yg == 0):
            mask = yg != 1
            yb = (yg[mask] == 2).astype(int)
            im = idx[mask]
            aucs_cov.append(roc_auc_score(yb, cov_scores[im]))
            aucs_cnt.append(roc_auc_score(yb, cnt_scores[im]))
            aucs_wc.append(roc_auc_score(yb, wc_scores[im]))
            aucs_res.append(roc_auc_score(yb, p_res[im]))
            aucs_full.append(roc_auc_score(yb, p_full[im]))

    aucs_cov = np.array(aucs_cov)
    aucs_cnt = np.array(aucs_cnt)
    aucs_wc = np.array(aucs_wc)
    aucs_res = np.array(aucs_res)
    aucs_full = np.array(aucs_full)

    s2_ms = missing_stats["within_jd_ranking"]["S2_cold_jd"]
    assert len(aucs_cov) == s2_ms["num_eligible_jds"] == 137

    out = {
        "protocol": "S2_cold_jd within-JD Good-vs-No-Fit AUC (post-hoc cleaned-vocabulary coverage control)",
        "eligibility_rule": "JDs with >= 5 candidates, >= 1 Good Fit, and >= 1 No Fit (matches results/missing_statistics.json; 1 JD with 0 extracted JD skills receives coverage=0.0 -> AUC=0.5)",
        "num_eligible_jds": int(len(aucs_cov)),
        "bootstrap": {
            "method": "JD-level cluster bootstrap of mean per-JD AUC",
            "n_boot": 1000,
            "seed": 42,
            "single_model_ci_source": "results/missing_statistics.json (within_jd_ranking.S2_cold_jd)",
        },
        "source_artifacts": {
            "full_model_oof": "results/c5_lightgbm_oof_predictions.parquet",
            "resume_only_oof": "cache/s2_resume_only_oof_probs_cac23ebfee4b.npy",
            "missing_statistics": "results/missing_statistics.json",
            "skills_vocab": "data/skills_vocab.txt",
        },
        "within_jd_auc": {
            "cleaned_vocab_coverage": _boot_mean_ci(aucs_cov),
            "plain_resume_skill_count": _boot_mean_ci(aucs_cnt),
            "resume_word_count": _boot_mean_ci(aucs_wc),
            "resume_only_lightgbm": {
                "mean": s2_ms["resume_only_model_auc"]["mean"],
                "ci95_of_mean": s2_ms["resume_only_model_auc"]["ci95_of_mean"],
            },
            "full_t2_dense_lightgbm": {
                "mean": s2_ms["model_p_good_auc"]["mean"],
                "ci95_of_mean": s2_ms["model_p_good_auc"]["ci95_of_mean"],
            },
        },
        "paired_delta_auc": {
            "coverage_minus_plain_skill_count": _boot_mean_ci(aucs_cov - aucs_cnt),
            "coverage_minus_resume_only_lightgbm": _boot_mean_ci(aucs_cov - aucs_res),
            "coverage_minus_full_lightgbm": _boot_mean_ci(aucs_cov - aucs_full),
        },
    }

    out_path = PROJECT_ROOT / "results" / "rubric_coverage_within_jd.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[OK] Wrote {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
