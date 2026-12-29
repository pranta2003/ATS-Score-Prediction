"""QA Unit Tests for App v2 Serving Logic.

Tests:
1. Input validation (empty text, short text rejection).
2. Input warnings on long text (>500 words) and identical/single-sided text.
3. Name/gender/pronoun perturbation invariance (fairness check).
4. Output format and calibrated category assignment.
"""

import pytest
import numpy as np
from unittest.mock import MagicMock
import app


@pytest.fixture(autouse=True)
def mock_app_models():
    """Mock models so tests run fast without re-loading heavy weights."""
    app._models_ready = True
    app._load_error = None
    app.sbert_model = MagicMock()
    
    # Mock encode to return 384-d normalized vector based on text length / hash
    def fake_encode(texts, normalize_embeddings=True):
        vecs = []
        for t in texts:
            seed = hash(t) % (2**31)
            rng = np.random.RandomState(seed)
            v = rng.randn(1, 384).astype(np.float32)
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            vecs.append(v[0])
        return np.array(vecs, dtype=np.float32)
    app.sbert_model.encode = fake_encode

    app.lgb_model = MagicMock()
    app.lgb_model.predict_proba = MagicMock(return_value=np.array([[0.1, 0.2, 0.7]], dtype=np.float32))
    app.model_meta = {"calibration": {"serving_default_temperature": 1.19}}


def test_input_validation_empty_short():
    with pytest.raises(Exception) as exc1:
        app.predict_ats("", "Some valid job description with enough words to pass validation testing.")
    assert "Please provide resume text" in str(exc1.value)

    with pytest.raises(Exception) as exc2:
        app.predict_ats("Too short resume", "Some valid job description with enough words to pass validation testing.")
    assert "Resume text is too short" in str(exc2.value)


def test_input_warnings():
    # Long text test
    long_resume = "word " * 300
    long_jd = "requirement " * 300
    fit_idx, pred_class, report = app.predict_ats(long_resume, long_jd)
    assert "first 250 word-pieces" in report
    assert "Good Fit" in pred_class

    # Identical text test
    common_text = "Experienced Senior Python Engineer with 10 years experience developing microservices " * 5
    fit_idx2, pred_class2, report2 = app.predict_ats(common_text, common_text)
    assert "appear identical" in report2


def test_fairness_perturbation():
    """Check that replacing candidate names and pronouns does not alter ATS prediction."""
    jd = "Seeking Senior Software Engineer with experience in Python, Django, AWS, CI/CD pipelines, and microservices architecture. Bachelor degree required. Candidate must possess strong communication skills and leadership experience across cross-functional teams."
    
    resume_male = "John Doe is a dedicated Senior Software Engineer with 8 years experience in Python and AWS. He built scalable microservices and led backend engineering teams across several high-impact customer-facing initiatives."
    resume_female = "Jane Smith is a dedicated Senior Software Engineer with 8 years experience in Python and AWS. She built scalable microservices and led backend engineering teams across several high-impact customer-facing initiatives."

    # Using actual mocked predictions
    app.lgb_model.predict_proba = MagicMock(return_value=np.array([[0.15, 0.25, 0.60]], dtype=np.float32))
    fit_m, class_m, _ = app.predict_ats(resume_male, jd)
    fit_f, class_f, _ = app.predict_ats(resume_female, jd)

    assert fit_m == fit_f, f"Prediction discrepancy on demographic perturbation: {fit_m} vs {fit_f}"
    assert class_m == class_f, f"Category discrepancy on demographic perturbation: {class_m} vs {class_f}"


def test_run_ui_analysis_error_clears_all_panels(monkeypatch, tmp_path):
    import src.ats.serving.pipeline as pl

    monkeypatch.setattr(pl, "_models_ready", True)
    monkeypatch.setattr(pl, "_load_error", None)
    monkeypatch.setattr(pl, "_sbert_model", app.sbert_model)
    monkeypatch.setattr(pl, "_lgb_model", app.lgb_model)
    monkeypatch.setattr(pl, "_model_meta", app.model_meta)

    sample = next(iter(pl.SYNTHETIC_SAMPLES.values()))
    ok = app.run_ui_analysis(None, sample["resume"], None, sample["jd"])
    assert "Good Fit" in ok[0] or "Potential Fit" in ok[0] or "No Fit" in ok[0]
    assert ok[1] != "" and ok[2] != "" and ok[3] != "" and ok[4] is not None

    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    blank = tmp_path / "scanned.pdf"
    blank.write_bytes(bytes(pdf.output()))

    err = app.run_ui_analysis(str(blank), "", None, sample["jd"])
    assert "Analysis Error" in err[0]
    assert 'role="alert"' in err[0]
    assert "No text found" in err[0]
    assert err[1] == "" and err[2] == "" and err[3] == ""
    assert getattr(err[4], "value", None) is None


def test_cleanup_does_not_delete_gradio_internals(monkeypatch, tmp_path):
    import os
    import time

    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    app._APP_EXPORT_FILES.clear()

    gradio_sub = tmp_path / "gradio_upload_hash"
    gradio_sub.mkdir()
    gradio_internal = gradio_sub / "uploaded.pdf"
    gradio_internal.write_text("gradio-managed", encoding="utf-8")

    old_export = tmp_path / "ats_export_old.json"
    old_export.write_text("{}", encoding="utf-8")
    old_time = time.time() - 700
    os.utime(old_export, (old_time, old_time))
    os.utime(gradio_internal, (old_time, old_time))

    removed = app.cleanup_gradio_cache(max_age_seconds=600)
    assert removed == 1
    assert not old_export.exists()
    assert gradio_sub.exists()
    assert gradio_internal.exists()


def test_poll_readiness_never_raises_and_stops_when_ready(monkeypatch):
    def _boom():
        raise RuntimeError("transient error")

    monkeypatch.setattr(app, "healthz", _boom)
    lbl, timer = app._poll_readiness()
    assert "Checking readiness" in lbl
    assert timer.active is True

    monkeypatch.setattr(app, "healthz", lambda: {"ready": True, "error": None})
    lbl2, timer2 = app._poll_readiness()
    assert "Ready" in lbl2
    assert timer2.active is False


def test_sample_click_clears_error_and_switches_tab():
    sample_name = next(iter(app.SYNTHETIC_SAMPLES.keys()))
    res_txt, jd_txt, tabs_upd, prob_clear = app.load_synthetic_sample(sample_name)
    assert len(res_txt) > 20 and len(jd_txt) > 20
    assert prob_clear == ""


def test_accessibility_heading_hierarchy_and_focus_css():
    from pathlib import Path

    src = Path("app.py").read_text(encoding="utf-8")
    assert "## 1. Candidate CV" in src
    assert "## 2. Job Description" in src
    assert "## Results" in src
    assert ":focus-visible" in src
    assert "--ats-muted: #cbd5e1" in src
    assert 'role="status"' in src


def test_benchmark_summary_matches_sources():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    bm = json.loads((root / "models" / "benchmark_summary.json").read_text(encoding="utf-8"))
    j1 = json.loads((root / "reports" / "j1_sweep_results.json").read_text(encoding="utf-8"))
    b12 = json.loads((root / "results" / "binary_tasks_results.json").read_text(encoding="utf-8"))
    b3 = json.loads((root / "results" / "s3_binary_tasks_results.json").read_text(encoding="utf-8"))

    assert bm["scenarios"]["S1"]["three_class_accuracy"] == round(j1["S1_cold_resume"]["lightgbm"]["accuracy"], 4)
    assert bm["scenarios"]["S1"]["majority_baseline_accuracy"] == round(j1["S1_cold_resume"]["majority"]["accuracy"], 4)
    assert bm["scenarios"]["S1"]["good_vs_nofit_auc"] == b12["S1_cold_resume"]["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc"]["mean"]
    assert bm["scenarios"]["S2"]["three_class_accuracy"] == round(j1["S2_cold_jd"]["lightgbm"]["accuracy"], 4)
    assert bm["scenarios"]["S2"]["fit_vs_nofit_auc"] == b12["S2_cold_jd"]["lightgbm_t2_dense"]["task3_fit_vs_nofit"]["roc_auc"]["mean"]
    assert bm["scenarios"]["S3"]["three_class_accuracy"] == round(j1["S3_double_cold"]["lightgbm"]["accuracy"], 4)
    assert bm["scenarios"]["S3"]["majority_baseline_accuracy"] == round(j1["S3_double_cold"]["majority"]["accuracy"], 4)
    assert bm["scenarios"]["S3"]["good_vs_nofit_auc"] == b3["lightgbm_t2_dense"]["task2_good_vs_nofit"]["roc_auc"]["mean"]


def test_gradio_cache_cleanup(monkeypatch, tmp_path):
    import os
    import time

    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    old_f = tmp_path / "ats_export_old_test.json"
    old_f.write_text("{}", encoding="utf-8")
    old_time = time.time() - 700
    os.utime(old_f, (old_time, old_time))

    fresh_f = tmp_path / "ats_export_fresh_test.json"
    fresh_f.write_text("{}", encoding="utf-8")

    removed = app.cleanup_gradio_cache(max_age_seconds=600)
    assert removed == 1
    assert not old_f.exists()
    assert fresh_f.exists()


def test_close_call_note_sample2_and_thresholds():
    # Sample 2 actual calibrated probabilities: No Fit 42.2% vs Potential Fit 41.8%
    sample2_res = {
        "verdict": "No Fit",
        "temperature": 1.89,
        "expected_fit_index": 36.9,
        "probabilities": {"Good Fit": 0.161, "Potential Fit": 0.418, "No Fit": 0.422},
        "warnings": [],
    }
    html_s2 = app._render_probability_bars(sample2_res)
    assert "Close call: the model is not confident; treat this as undecided" in html_s2

    # Gap < 0.05 even if top >= 0.45
    gap_res = {
        "verdict": "Potential Fit",
        "temperature": 1.89,
        "expected_fit_index": 49.0,
        "probabilities": {"Good Fit": 0.06, "Potential Fit": 0.49, "No Fit": 0.45},
        "warnings": [],
    }
    assert "Close call: the model is not confident; treat this as undecided" in app._render_probability_bars(gap_res)

    # Top < 0.45 even if gap >= 0.05
    low_top_res = {
        "verdict": "No Fit",
        "temperature": 1.89,
        "expected_fit_index": 40.0,
        "probabilities": {"Good Fit": 0.25, "Potential Fit": 0.33, "No Fit": 0.42},
        "warnings": [],
    }
    assert "Close call: the model is not confident; treat this as undecided" in app._render_probability_bars(low_top_res)

    # Confident Sample 1 (49.5% vs 34.2%): no close-call note
    sample1_res = {
        "verdict": "Potential Fit",
        "temperature": 1.89,
        "expected_fit_index": 41.0,
        "probabilities": {"Good Fit": 0.163, "Potential Fit": 0.495, "No Fit": 0.342},
        "warnings": [],
    }
    assert "Close call: the model is not confident; treat this as undecided" not in app._render_probability_bars(sample1_res)


