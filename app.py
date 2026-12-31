"""Gradio Blocks UI for ATS Score Prediction (CV Upload & Text Analysis).

UI-only layer delegating parsing to `src/ats/serving/parse.py` and inference
to `src/ats/serving/pipeline.py`. No CV/JD text is stored or logged.
"""

from __future__ import annotations

import html
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return None
except ImportError:  # running locally, no `spaces` package
    pass

_DEFAULT_TEMP_DIR = Path(tempfile.gettempdir()) / "ats_gradio_cache"
os.environ.setdefault("GRADIO_TEMP_DIR", str(_DEFAULT_TEMP_DIR))
Path(os.environ["GRADIO_TEMP_DIR"]).mkdir(parents=True, exist_ok=True)

import gradio as gr

from src.ats.serving.parse import ParseError, validate_and_extract_text
from src.ats.serving.pipeline import (
    SYNTHETIC_SAMPLES,
    analyze,
    ensure_models_loaded,
    extract_serving_features,
    get_model_status,
)

_models_ready: bool | None = None
_load_error: str | None = None
sbert_model = None
lgb_model = None
model_meta: dict[str, Any] | None = None


def _render_probability_bars(result: dict[str, Any]) -> str:
    probs = result["probabilities"]
    verdict = html.escape(result["verdict"])
    temp = result["temperature"]
    colors = {
        "Good Fit": "#15803d",
        "Potential Fit": "#b45309",
        "No Fit": "#b91c1c",
    }
    bars_html = []
    for label in ("Good Fit", "Potential Fit", "No Fit"):
        p = float(probs.get(label, 0.0))
        pct = round(p * 100.0, 1)
        color = colors[label]
        bars_html.append(
            f'<div class="ats-bar-row">'
            f'  <div class="ats-bar-head"><span>{html.escape(label)}</span><span>{pct:.1f}%</span></div>'
            f'  <div class="ats-bar-track"><div class="ats-bar-fill" style="width:{pct}%;background:{color};"></div></div>'
            f"</div>"
        )
    sorted_probs = sorted((float(probs.get(lbl, 0.0)) for lbl in ("Good Fit", "Potential Fit", "No Fit")), reverse=True)
    is_close_call = (sorted_probs[0] - sorted_probs[1]) < 0.05 or sorted_probs[0] < 0.45
    close_call_html = (
        '<div class="ats-warn-box" style="margin:6px 0 8px 0;">'
        "<strong>Close call: the model is not confident; treat this as undecided</strong>"
        "</div>"
        if is_close_call
        else ""
    )

    warnings_html = ""
    if result.get("warnings"):
        items = "".join(f"<li>{html.escape(w)}</li>" for w in result["warnings"])
        warnings_html = f'<div class="ats-warn-box"><strong>Notices:</strong><ul>{items}</ul></div>'

    return (
        f'<div class="ats-card" role="status" aria-live="polite">'
        f'  <div class="ats-verdict-row">'
        f'    <span class="ats-verdict-badge" style="background:{colors.get(result["verdict"], "#334155")};">{verdict}</span>'
        f"  </div>"
        f'  {close_call_html}'
        f'  <p class="ats-muted">Probabilities are temperature-calibrated (T={temp:.2f}) for <strong>NEW job descriptions</strong> (S2 Cold-JD).</p>'
        f'  {"".join(bars_html)}'
        f'  <p class="ats-fit-index ats-muted" style="margin-top:10px;">Expected-fit index (0 = No Fit, 50 = Potential, 100 = Good): '
        f'<strong>{result["expected_fit_index"]:.1f} / 100</strong> — a transformation of the probabilities, not a validated score.</p>'
        f'  {warnings_html}'
        f"</div>"
    )


def _render_error_card(message: str) -> str:
    return (
        f'<div class="ats-card" role="alert" aria-live="assertive" style="border-color:#b91c1c;background:rgba(185,28,28,0.10);">'
        f'  <strong style="color:#ef4444;">Analysis Error</strong>'
        f'  <p style="margin:6px 0 0 0;">{html.escape(message)}</p>'
        f"</div>"
    )


def _render_metadata_and_skills(result: dict[str, Any]) -> str:
    meta = result["metadata"]
    matched = result["jd_skill_coverage"]["matched"]
    missing = result["jd_skill_coverage"]["missing"]
    skills_count = meta.get("skills_count", len(meta.get("skills_found", [])))

    matched_chips = "".join(f'<span class="ats-chip ats-chip-ok">{html.escape(s)}</span>' for s in matched[:40])
    if not matched_chips:
        matched_chips = '<span class="ats-muted">No overlapping JD skills detected.</span>'

    missing_chips = "".join(f'<span class="ats-chip ats-chip-miss">{html.escape(s)}</span>' for s in missing[:40])
    if not missing_chips:
        missing_chips = '<span class="ats-muted">No missing JD skills detected.</span>'

    return (
        f'<div class="ats-card">'
        f'  <h3>Extracted Resume Profile (Display-Only, Contact Masked)</h3>'
        f'  <div class="ats-meta-grid">'
        f'    <div><span class="ats-muted">Word Count</span><br><strong>{meta["word_count"]}</strong></div>'
        f'    <div><span class="ats-muted">Years Experience</span><br><strong>{meta["years_experience"]}</strong></div>'
        f'    <div><span class="ats-muted">Highest Degree</span><br><strong>{html.escape(str(meta["highest_degree"]))}</strong></div>'
        f'    <div><span class="ats-muted">Skills Detected</span><br><strong>{skills_count}</strong></div>'
        f"  </div>"
        f'  <h3>Skill overlap with the job description (coverage only, not a score)</h3>'
        f'  <div class="ats-chips-group"><div class="ats-muted">Matched ({len(matched)})</div>{matched_chips}</div>'
        f'  <div class="ats-chips-group"><div class="ats-muted">Missing ({len(missing)})</div>{missing_chips}</div>'
        f"</div>"
    )


def _render_sections(result: dict[str, Any]) -> str:
    cards = []
    for idx, sec in enumerate(result["sections"]):
        name = html.escape(sec["name"])
        content = html.escape(sec["content"]).replace("\n", "<br>")
        open_attr = " open" if idx == 0 else ""
        cards.append(
            f'<details class="ats-details"{open_attr}>'
            f"  <summary>{name}</summary>"
            f'  <div class="ats-section-body">{content}</div>'
            f"</details>"
        )
    return f'<div class="ats-card"><h3>Parsed CV Sections (Contact Details Masked)</h3>{"".join(cards)}</div>'


def _render_what_model_read(result: dict[str, Any]) -> str:
    wmr = result["what_model_read"]
    res_w = wmr["resume"]
    jd_w = wmr["jd"]
    lim = html.escape(wmr["limitation"])

    def _window_block(title: str, w: dict[str, Any]) -> str:
        read_txt = html.escape(w["read_preview"][:1800])
        ign_txt = html.escape(w["ignored_preview"][:800])
        ign_html = (
            f'<span class="ats-ignored">{ign_txt}{"..." if len(w["ignored_preview"]) > 800 else ""}</span>'
            if ign_txt
            else ""
        )
        return (
            f'<div class="ats-window-box">'
            f'  <div class="ats-window-head"><strong>{html.escape(title)}</strong>: '
            f'  read <strong>{w["pct_read"]:.1f}%</strong> ({w["visible_wordpieces"]} / {w["total_wordpieces"]} word-pieces)</div>'
            f'  <div class="ats-token-preview"><mark class="ats-read">{read_txt}</mark> {ign_html}</div>'
            f"</div>"
        )

    return (
        f'<div class="ats-card">'
        f'  <h3>What the Model Read</h3>'
        f'  <p class="ats-muted">{lim}</p>'
        f'  {_window_block("Resume", res_w)}'
        f'  {_window_block("Job Description", jd_w)}'
        f"</div>"
    )


def predict_ats(resume: str, job_description: str):
    """Backward-compatible text-only prediction entrypoint used by QA tests."""
    try:
        res = analyze(
            resume,
            job_description,
            sbert_model=sbert_model,
            lgb_model=lgb_model,
            model_meta=model_meta,
            models_ready=_models_ready,
            load_error=_load_error,
        )
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc

    probs = res["probabilities"]
    warnings_md = ""
    if res["warnings"]:
        warnings_md = "\n\n**Notices:**\n" + "\n".join(f"- {w}" for w in res["warnings"])
    report = (
        f"### Assessment: **{res['verdict']}**\n\n"
        f"- **Expected-Fit Index:** `{res['expected_fit_index']:.1f} / 100`\n"
        f"- **Model Confidence:** `{res['confidence'] * 100.0:.1f}%`\n\n"
        f"#### Calibrated Class Probabilities (T={res['temperature']:.2f})\n"
        f"- **Good Fit:** `{probs['Good Fit'] * 100.0:.1f}%`\n"
        f"- **Potential Fit:** `{probs['Potential Fit'] * 100.0:.1f}%`\n"
        f"- **No Fit:** `{probs['No Fit'] * 100.0:.1f}%`"
        f"{warnings_md}\n\n"
        f"*Probabilities are calibrated for NEW job descriptions (S2).*"
    )
    return round(res["expected_fit_index"], 1), res["verdict"], report


_APP_EXPORT_FILES: set[Path] = set()


def cleanup_gradio_cache(max_age_seconds: int = 600) -> int:
    """Delete ONLY export JSON files created by this app older than max_age_seconds.

    Never deletes the GRADIO_TEMP_DIR root, subdirectories, or Gradio's own upload cache
    (Gradio manages its own upload cache via gr.Blocks(delete_cache=(300, 300))).
    """
    cache_dir = Path(os.environ.get("GRADIO_TEMP_DIR", str(_DEFAULT_TEMP_DIR)))
    if not cache_dir.exists():
        return 0
    cutoff = time.time() - max_age_seconds
    removed = 0
    candidates = set(_APP_EXPORT_FILES) | set(cache_dir.glob("ats_export_*.json"))
    for p in list(candidates):
        try:
            if not p.exists():
                _APP_EXPORT_FILES.discard(p)
                continue
            if p.is_file() and p.name.startswith("ats_export_") and p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True)
                _APP_EXPORT_FILES.discard(p)
                removed += 1
        except OSError:
            pass
    return removed


def run_ui_analysis(
    cv_file: Any,
    cv_paste: str,
    jd_file: Any,
    jd_paste: str,
):
    cleanup_gradio_cache(600)
    status = get_model_status()
    if not status["ready"]:
        msg = (
            f"Model initialization failed: {status['error']}"
            if status["error"] is not None
            else "Model is still loading in the background. Please wait ~15-30 seconds and retry."
        )
        return _render_error_card(msg), "", "", "", gr.File(value=None, visible=False)

    try:
        if cv_file is not None:
            fpath = cv_file.name if hasattr(cv_file, "name") else str(cv_file)
            resume_text, cv_meta = validate_and_extract_text(fpath)
        else:
            resume_text = cv_paste
            cv_meta = None

        if jd_file is not None:
            jpath = jd_file.name if hasattr(jd_file, "name") else str(jd_file)
            jd_text, _ = validate_and_extract_text(jpath)
        else:
            jd_text = jd_paste

        result = analyze(resume_text, jd_text)
        if cv_meta is not None:
            result["warnings"].insert(
                0,
                "Uploaded CV layouts differ from the benchmark's plain text; "
                "the model was NOT validated on uploaded CVs, and two-column PDFs may extract badly.",
            )
            result["export_json"]["warnings"] = result["warnings"]
    except (ParseError, ValueError, RuntimeError) as exc:
        return _render_error_card(str(exc)), "", "", "", gr.File(value=None, visible=False)

    prob_html = _render_probability_bars(result)
    meta_html = _render_metadata_and_skills(result)
    sec_html = _render_sections(result)
    read_html = _render_what_model_read(result)

    cache_dir = Path(os.environ.get("GRADIO_TEMP_DIR", str(_DEFAULT_TEMP_DIR)))
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", prefix="ats_export_", suffix=".json", dir=cache_dir, delete=False, encoding="utf-8"
    )
    json.dump(result["export_json"], tmp, indent=2)
    tmp.close()
    _APP_EXPORT_FILES.add(Path(tmp.name))

    return prob_html, meta_html, sec_html, read_html, gr.File(value=tmp.name, visible=True)


def load_synthetic_sample(sample_name: str):
    sample = SYNTHETIC_SAMPLES.get(sample_name)
    if not sample:
        return "", "", gr.Tabs(selected="paste"), ""
    return sample["resume"], sample["jd"], gr.Tabs(selected="paste"), ""


CUSTOM_CSS = """
:root {
  --ats-border: rgba(148, 163, 184, 0.35);
  --ats-card-bg: rgba(148, 163, 184, 0.08);
  --ats-muted: #475569;
  --button-primary-background-fill: #c2410c;
  --button-primary-background-fill-hover: #9a3412;
  --button-primary-text-color: #ffffff;
}
.dark, body.dark {
  --ats-muted: #cbd5e1;
  color-scheme: dark;
}
:focus-visible {
  outline: 2px solid #fb923c !important;
  outline-offset: 2px !important;
}
.tab-nav button.selected {
  color: #9a3412 !important;
}
.dark .tab-nav button.selected, body.dark .tab-nav button.selected {
  color: #fdba74 !important;
}
.or, .wrap .or, .upload-container .or, [data-testid="file-upload"] .or {
  color: #334155 !important;
  opacity: 1 !important;
}
.dark .or, body.dark .or, .dark .wrap .or, body.dark .wrap .or {
  color: #cbd5e1 !important;
  opacity: 1 !important;
}
.ats-shell { max-width: 1120px; margin: 0 auto; }
.ats-card {
  border: 1px solid var(--ats-border);
  background: var(--ats-card-bg);
  border-radius: 12px;
  padding: 14px 16px;
  margin-bottom: 12px;
}
.ats-muted { color: var(--ats-muted); font-size: 0.9rem; }
.ats-verdict-row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 6px; }
.ats-verdict-badge {
  color: #fff; font-weight: 700; padding: 4px 12px; border-radius: 999px; font-size: 0.95rem;
}
.ats-bar-row { margin: 8px 0; }
.ats-bar-head { display: flex; justify-content: space-between; font-size: 0.9rem; margin-bottom: 3px; }
.ats-bar-track { height: 10px; border-radius: 999px; background: rgba(148, 163, 184, 0.25); overflow: hidden; }
.ats-bar-fill { height: 100%; border-radius: 999px; }
.ats-meta-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; margin: 8px 0 12px; }
.ats-chips-group { margin-top: 8px; }
.ats-chip { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.82rem; margin: 3px 4px 0 0; }
.ats-chip-ok { background: rgba(21, 128, 61, 0.18); border: 1px solid rgba(21, 128, 61, 0.45); }
.ats-chip-miss { background: rgba(185, 28, 28, 0.14); border: 1px solid rgba(185, 28, 28, 0.4); }
.ats-details { border-top: 1px solid var(--ats-border); padding: 6px 0; }
.ats-details summary { cursor: pointer; font-weight: 600; }
.ats-section-body { margin-top: 6px; font-size: 0.9rem; white-space: pre-wrap; }
.ats-window-box { margin-top: 8px; }
.ats-token-preview { font-size: 0.85rem; line-height: 1.45; margin-top: 4px; max-height: 180px; overflow-y: auto; }
.ats-read { background: rgba(34, 197, 94, 0.22); color: inherit; padding: 1px 2px; border-radius: 3px; }
.ats-ignored { opacity: 0.55; }
.ats-warn-box { margin-top: 10px; padding: 8px 10px; border-radius: 8px; background: rgba(245, 158, 11, 0.15); border: 1px solid rgba(245, 158, 11, 0.4); font-size: 0.88rem; }
"""


def healthz() -> dict[str, Any]:
    """Readiness probe endpoint for Gradio/HTTP clients."""
    st = get_model_status()
    ready = bool(st["ready"]) if _models_ready is None else bool(_models_ready)
    err = st["error"] if _load_error is None else _load_error
    return {"ready": ready, "error": err}


def _healthz_label() -> str:
    h = healthz()
    if h["error"]:
        return f"**Model error:** {h['error']}"
    return "**Model status:** Ready" if h["ready"] else "**Model status:** Loading in background..."


def _poll_readiness():
    try:
        h = healthz()
        active = not bool(h["ready"] or h["error"])
        return _healthz_label(), gr.Timer(active=active)
    except Exception as exc:
        return f"**Model status:** Checking readiness ({exc})", gr.Timer(active=True)


def _render_benchmark_markdown() -> str:
    summary_path = Path(__file__).resolve().parent / "models" / "benchmark_summary.json"
    if not summary_path.exists():
        return "*Benchmark summary file (`models/benchmark_summary.json`) not found.*"
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [
        "| Scenario | 3-Class Acc (Majority) | Good vs No Fit AUC (Primary `P(Good)`) | Good vs No Fit AUC (Cond-Norm sec) | Fit vs No Fit Acc | Fit vs No Fit AUC |",
        "|---|---|---|---|---|---|",
    ]
    for key in ("S1", "S2", "S3"):
        sc = data["scenarios"][key]
        cond_val = sc.get("good_vs_nofit_auc_cond_secondary")
        cond_str = f"{cond_val:.4f}" if cond_val is not None else "—"
        rows.append(
            f"| **{sc['label']}** | {sc['three_class_accuracy'] * 100:.2f}% ({sc['majority_baseline_accuracy'] * 100:.2f}%) "
            f"| {sc['good_vs_nofit_auc']:.4f} | {cond_str} | {sc['fit_vs_nofit_accuracy'] * 100:.2f}% | {sc['fit_vs_nofit_auc']:.4f} |"
        )
    return "\n".join(rows)


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="ATS Score Prediction — Research Prototype", delete_cache=(300, 300)) as demo:
        with gr.Column(elem_classes=["ats-shell"]):
            gr.Markdown(
                "# ATS Score Prediction (Research Prototype)\n"
                "Calibrated 3-class LightGBM (`T2 Dense`, `all-MiniLM-L6-v2`) with CV upload, section parsing, and token-window inspection."
            )
            status_md = gr.Markdown(value=_healthz_label)
            readiness_timer = gr.Timer(value=2.0, active=True)
            readiness_timer.tick(fn=_poll_readiness, outputs=[status_md, readiness_timer])
            health_btn = gr.Button("Check Model Readiness", size="sm", variant="secondary", visible=False)
            health_json = gr.JSON(visible=False)
            health_btn.click(fn=healthz, outputs=[health_json], api_name="healthz")
            gr.Markdown(
                "> **Upload Notice:** Uploaded-CV layouts differ from the benchmark's plain text; "
                "the model was **not validated on uploaded CVs**, and two-column PDFs may extract badly."
            )

            with gr.Row():
                sample_btns = []
                for label in SYNTHETIC_SAMPLES:
                    btn = gr.Button(label, size="sm", variant="secondary")
                    sample_btns.append((btn, label))
            gr.Markdown(
                "*Samples are short invented texts; benchmark resumes average about 700 words, "
                "so results on short texts are unreliable.*"
            )

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("## 1. Candidate CV")
                    with gr.Tabs(selected="upload") as cv_tabs:
                        with gr.Tab("Upload CV", id="upload"):
                            cv_file = gr.File(
                                label="Upload CV (PDF, DOCX, TXT — max 5 MB, max 10 pages)",
                                file_types=[".pdf", ".docx", ".txt"],
                                type="filepath",
                            )
                        with gr.Tab("Paste text", id="paste"):
                            cv_paste = gr.Textbox(
                                label="Paste Resume Text",
                                lines=12,
                                placeholder="Paste plain resume text here...",
                            )

                with gr.Column(scale=1):
                    gr.Markdown("## 2. Job Description")
                    jd_paste = gr.Textbox(
                        label="Paste Job Description",
                        lines=10,
                        placeholder="Paste target job description here...",
                    )
                    jd_file = gr.File(
                        label="Optional: Upload JD (PDF, DOCX, TXT)",
                        file_types=[".pdf", ".docx", ".txt"],
                        type="filepath",
                    )

            run_btn = gr.Button("3. Analyze Fit", variant="primary", size="lg")

            gr.Markdown("## Results")
            gr.Markdown("*The same CV in a different file format (PDF vs text) can change the result; PDF text extraction differs.*")
            prob_out = gr.HTML(label="Calibrated Verdict & Probabilities")
            meta_out = gr.HTML(label="Profile & JD Skill Coverage")
            read_out = gr.HTML(label="What the Model Read")
            sec_out = gr.HTML(label="Parsed CV Sections")
            json_out = gr.File(label="Download result (JSON, without CV text)", visible=False)

            with gr.Accordion("Benchmark Results (C5: 8,000 Pairs, Honest Cold-Entity Splits)", open=False):
                gr.Markdown(_render_benchmark_markdown())

            gr.Markdown(
                "---\n"
                "*Research prototype only. Benchmark labels have undocumented provenance. "
                "Not for hiring decisions. Uploaded files and export JSONs are held in temporary storage "
                "and deleted within 10 minutes; CV text is never written to server logs; browser run history is disabled.*"
            )

            for btn, s_label in sample_btns:
                btn.click(
                    fn=lambda lbl=s_label: load_synthetic_sample(lbl),
                    outputs=[cv_paste, jd_paste, cv_tabs, prob_out],
                )

            run_btn.click(
                fn=run_ui_analysis,
                inputs=[cv_file, cv_paste, jd_file, jd_paste],
                outputs=[prob_out, meta_out, sec_out, read_out, json_out],
                api_name="analyze_fit",
            )

    return demo


interface = build_interface()

if __name__ == "__main__":
    ensure_models_loaded(background=True)
    port = int(os.environ.get("PORT", 7860))
    interface.queue(default_concurrency_limit=2, max_size=20).launch(
        server_name="0.0.0.0",
        server_port=port,
        css=CUSTOM_CSS,
        run_history=False,
    )
