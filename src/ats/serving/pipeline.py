"""Reusable ATS inference pipeline (UI-agnostic; usable by Gradio or FastAPI).

Model, T2 Dense features, and serving temperature (T=1.89 from meta JSON) are
unchanged from training. No CV or JD text is stored or logged.
"""

from __future__ import annotations

import inspect
import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax

from src.ats.serving.skills import extract_serving_skills
from src.ats.serving.parse import (
    MAX_TEXT_CHARS,
    extract_display_metadata,
    mask_contact_info,
    normalize_extracted_text,
    split_sections,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
_META_PATH = PROJECT_ROOT / "models" / "c5_lightgbm_final_meta.json"
_MODEL_PATH = PROJECT_ROOT / "models" / "c5_lightgbm_final.joblib"

_lock = threading.Lock()
_models_ready = False
_load_started = False
_load_error: str | None = None
_sbert_model = None
_lgb_model = None
_model_meta: dict[str, Any] = {}

TRUNCATION_LIMITATION_TEXT = (
    "The model reads only the beginning of each document (about the first 250 word-pieces)."
)

SYNTHETIC_SAMPLES: dict[str, dict[str, str]] = {
    "Sample 1: ML-engineer CV + ML-engineer JD": {
        "resume": (
            "SYNTHETIC CANDIDATE — Alex Rivera (Invented Sample)\n"
            "Summary\n"
            "Backend and ML Engineer with 5 years of experience building Python microservices, "
            "REST APIs with FastAPI, PostgreSQL data pipelines, and LightGBM ranking models.\n"
            "Experience\n"
            "Senior Software Engineer, Northstar Systems (2022-2026)\n"
            "- Designed FastAPI and Docker services deployed on AWS ECS.\n"
            "- Built scikit-learn and LightGBM tabular pipelines with pytest CI.\n"
            "Education\n"
            "B.S. in Computer Science\n"
            "Skills\n"
            "Python, FastAPI, Docker, PostgreSQL, AWS, LightGBM, Scikit-learn, Git, SQL"
        ),
        "jd": (
            "SYNTHETIC JOB DESCRIPTION — Senior Backend ML Engineer\n"
            "We are hiring a Senior Backend ML Engineer with 4+ years of experience in Python, "
            "FastAPI, Docker, PostgreSQL, AWS, and LightGBM or scikit-learn. "
            "Bachelor's degree in Computer Science or related field required. "
            "Experience with SQL, Git, and automated pytest CI pipelines is strongly preferred."
        ),
    },
    "Sample 2: retail-supervisor CV + cloud-security JD": {
        "resume": (
            "SYNTHETIC CANDIDATE — Jordan Taylor (Invented Sample)\n"
            "Summary\n"
            "Detail-oriented Retail Store Supervisor with 6 years of experience in inventory "
            "management, point-of-sale operations, staff scheduling, and customer service.\n"
            "Experience\n"
            "Store Supervisor, Harbor Goods (2020-2026)\n"
            "- Managed a team of 12 sales associates and daily cash reconciliation.\n"
            "- Coordinated seasonal merchandising and vendor deliveries.\n"
            "Education\n"
            "Associate Degree in Business Administration\n"
            "Skills\n"
            "Inventory Management, Scheduling, Point of Sale, Customer Service, Merchandising"
        ),
        "jd": (
            "SYNTHETIC JOB DESCRIPTION — Principal Cloud Security Architect\n"
            "Seeking a Principal Cloud Security Architect with 8+ years of experience designing "
            "Kubernetes zero-trust networks, Terraform IaC, AWS IAM, SIEM pipelines, and Go/Python "
            "security automation. Master's degree in Cybersecurity or Computer Science preferred."
        ),
    },
}


def _load_models_worker() -> None:
    global _models_ready, _load_error, _sbert_model, _lgb_model, _model_meta
    try:
        import joblib
        from sentence_transformers import SentenceTransformer

        if _META_PATH.exists():
            with open(_META_PATH, "r", encoding="utf-8") as f:
                _model_meta = json.load(f)

        if not _MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at {_MODEL_PATH}")
        _lgb_model = joblib.load(_MODEL_PATH)
        _sbert_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
        )
        _models_ready = True
    except Exception as exc:
        _load_error = str(exc)


def ensure_models_loaded(background: bool = True) -> None:
    """Start model loading once (in background by default so HTTP port binds immediately)."""
    global _load_started
    with _lock:
        if _models_ready or _load_started:
            return
        _load_started = True
    if background:
        threading.Thread(target=_load_models_worker, daemon=True).start()
    else:
        _load_models_worker()


def get_model_status() -> dict[str, Any]:
    return {
        "ready": _models_ready,
        "error": _load_error,
        "sbert_model": _sbert_model,
        "lgb_model": _lgb_model,
        "model_meta": _model_meta,
    }


def extract_serving_features(resume_text: str, jd_text: str, model=None) -> np.ndarray:
    """Extract Tier 2 Dense semantic features (1,537-d) matching training exactly."""
    m = model if model is not None else _sbert_model
    if m is None:
        raise RuntimeError("Embedding model is not loaded yet.")

    encode_kwargs: dict[str, Any] = {"normalize_embeddings": True}
    try:
        if "device" in inspect.signature(m.encode).parameters:
            encode_kwargs["device"] = "cpu"
    except (TypeError, ValueError):
        pass

    r_emb = m.encode([resume_text], **encode_kwargs).astype(np.float32)
    j_emb = m.encode([jd_text], **encode_kwargs).astype(np.float32)

    diff = np.abs(r_emb - j_emb)
    mult = r_emb * j_emb
    cos = np.sum(r_emb * j_emb, axis=1, keepdims=True)
    return np.hstack([r_emb, j_emb, diff, mult, cos])


def _compute_token_window(text: str, max_wp: int = 254, model=None) -> dict[str, Any]:
    """Compute what fraction of text falls inside the usable content WordPiece budget (254 = 256 - [CLS]/[SEP])."""
    tok = getattr(model if model is not None else _sbert_model, "tokenizer", None)
    if tok is not None and callable(tok):
        try:
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"]
            offsets = enc["offset_mapping"]
            if isinstance(ids, (list, tuple)) and isinstance(offsets, (list, tuple)):
                total_wp = len(ids)
                visible_wp = min(total_wp, max_wp)
                pct = round((visible_wp / max(total_wp, 1)) * 100.0, 1)
                if total_wp == 0:
                    cut_char = 0
                elif total_wp <= max_wp:
                    cut_char = len(text)
                else:
                    cut_char = offsets[max_wp - 1][1]
                return {
                    "total_wordpieces": total_wp,
                    "visible_wordpieces": visible_wp,
                    "pct_read": pct,
                    "truncated": total_wp > max_wp,
                    "read_preview": text[:cut_char],
                    "ignored_preview": text[cut_char:],
                }
        except Exception:
            pass

    words = text.split()
    est_wp = max(len(words), 1)
    pct = round(min(1.0, max_wp / est_wp) * 100.0, 1)
    split_w = min(len(words), int(max_wp * 0.75))
    return {
        "total_wordpieces": est_wp,
        "visible_wordpieces": min(est_wp, max_wp),
        "pct_read": pct,
        "truncated": est_wp > max_wp,
        "read_preview": " ".join(words[:split_w]),
        "ignored_preview": " ".join(words[split_w:]),
    }


def analyze(
    resume_text: str,
    jd_text: str,
    sbert_model=None,
    lgb_model=None,
    model_meta: dict[str, Any] | None = None,
    models_ready: bool | None = None,
    load_error: str | None = None,
) -> dict[str, Any]:
    """Run full ATS analysis on plain resume and JD text without storing or logging inputs."""
    ready = _models_ready if models_ready is None else models_ready
    err = _load_error if load_error is None else load_error
    sbert = _sbert_model if sbert_model is None else sbert_model
    lgb = _lgb_model if lgb_model is None else lgb_model
    meta = _model_meta if model_meta is None else model_meta

    if not ready or sbert is None or lgb is None:
        if err is not None:
            raise RuntimeError(f"Model initialization failed: {err}")
        raise RuntimeError("Model is still loading in the background. Please wait ~15-30 seconds and retry.")

    r_text, r_cap = normalize_extracted_text(resume_text or "", max_chars=MAX_TEXT_CHARS)
    j_text, j_cap = normalize_extracted_text(jd_text or "", max_chars=MAX_TEXT_CHARS)

    if not r_text:
        raise ValueError("Validation Error: Please provide resume text.")
    if not j_text:
        raise ValueError("Validation Error: Please provide job description text.")
    if len(r_text.split()) < 20:
        raise ValueError("Validation Error: Resume text is too short (< 20 words).")
    if len(j_text.split()) < 20:
        raise ValueError("Validation Error: Job description is too short (< 20 words).")

    warnings: list[str] = []
    if r_cap or j_cap:
        warnings.append(f"Input exceeded {MAX_TEXT_CHARS:,} characters and was capped before analysis.")
    if r_text.lower() == j_text.lower():
        warnings.append("Resume and Job Description text appear identical. Please verify input fields.")

    features = extract_serving_features(r_text, j_text, sbert)
    raw_probs = lgb.predict_proba(features)[0]

    temp = float(meta.get("calibration", {}).get("serving_default_temperature", 1.89))
    eps = 1e-7
    logits = np.log(np.clip(raw_probs, eps, 1.0 - eps))
    cal_probs = softmax(logits / temp)

    classes = ["No Fit", "Potential Fit", "Good Fit"]
    pred_idx = int(np.argmax(cal_probs))
    verdict = classes[pred_idx]
    confidence = float(cal_probs[pred_idx])
    fit_index = round(float(cal_probs[1] * 50.0 + cal_probs[2] * 100.0), 1)

    usable_wp = max(int(getattr(sbert, "max_seq_length", 256)) - 2, 1)
    res_window = _compute_token_window(r_text, max_wp=usable_wp, model=sbert)
    jd_window = _compute_token_window(j_text, max_wp=usable_wp, model=sbert)
    if res_window["truncated"] or jd_window["truncated"]:
        warnings.append(TRUNCATION_LIMITATION_TEXT)

    raw_sections = split_sections(r_text)
    masked_sections = [
        {"name": s["name"], "content": mask_contact_info(s["content"])}
        for s in raw_sections
    ]
    metadata = extract_display_metadata(r_text, raw_sections)

    res_kw = extract_serving_skills(r_text)
    jd_kw = extract_serving_skills(j_text)
    matched_skills = sorted(res_kw & jd_kw)
    missing_skills = sorted(jd_kw - res_kw)

    prob_dict = {
        "No Fit": round(float(cal_probs[0]), 4),
        "Potential Fit": round(float(cal_probs[1]), 4),
        "Good Fit": round(float(cal_probs[2]), 4),
    }

    export_json = {
        "verdict": verdict,
        "confidence": round(confidence, 4),
        "expected_fit_index": fit_index,
        "probabilities": prob_dict,
        "calibration_temperature": temp,
        "calibration_note": "Probabilities are temperature-calibrated for NEW job descriptions (S2 Cold-JD).",
        "resume_metadata": metadata,
        "jd_skill_coverage": {
            "matched_count": len(matched_skills),
            "missing_count": len(missing_skills),
            "matched": matched_skills[:40],
            "missing": missing_skills[:40],
        },
        "what_model_read": {
            "limitation": TRUNCATION_LIMITATION_TEXT,
            "resume_pct_read": res_window["pct_read"],
            "resume_wordpieces": res_window["total_wordpieces"],
            "jd_pct_read": jd_window["pct_read"],
            "jd_wordpieces": jd_window["total_wordpieces"],
        },
        "warnings": warnings,
    }

    return {
        "verdict": verdict,
        "confidence": confidence,
        "expected_fit_index": fit_index,
        "probabilities": prob_dict,
        "temperature": temp,
        "sections": masked_sections,
        "metadata": metadata,
        "jd_skill_coverage": {"matched": matched_skills, "missing": missing_skills},
        "what_model_read": {
            "limitation": TRUNCATION_LIMITATION_TEXT,
            "resume": {
                **res_window,
                "read_preview": mask_contact_info(res_window["read_preview"]),
                "ignored_preview": mask_contact_info(res_window["ignored_preview"]),
            },
            "jd": jd_window,
        },
        "warnings": warnings,
        "export_json": export_json,
    }
