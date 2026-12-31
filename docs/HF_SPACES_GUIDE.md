# Hugging Face Spaces Deployment Guide

**Hugging Face Spaces is the primary deployment host** for this application. Render's free 512 MB tier is **not expected to fit** the runtime dependencies (measured laptop peak RSS in a fresh runtime-only venv after a 3-page PDF analysis is `535.52 MB`, exceeding 512 MB).

- **Supported Python & Hardware Reference (verified 2026-12-26):**
  - `python_version`: Hugging Face Spaces supports any valid Python `3.x` / `3.x.x` string (default `"3.10"`, see [Spaces Configuration Reference](https://huggingface.co/docs/hub/spaces-config-reference)); we pin `python_version: "3.13"` in the Space `README.md` to match `.python-version`.
  - Free tier hardware: `cpu-basic` (sleeps after 48 hours of inactivity, see [Spaces Overview](https://huggingface.co/docs/hub/spaces-overview)).

---

## Step 1: Build the Self-Contained Space Bundle

Run the packager from the repository root:

```bash
python scripts/build_space.py
```

This assembles `build/hf_space/` (gitignored) containing `app.py`, `src/ats/serving/*`, `src/ats/rubric.py`, `data/skills_vocab.txt`, `models/benchmark_summary.json`, `models/c5_lightgbm_final.joblib` + metadata JSON, `requirements-space.txt` / `requirements.txt`, and `README.md` with the Space YAML header (`sdk: gradio`, `sdk_version: 6.26.0`, `app_file: app.py`, `python_version: "3.13"`).

---

## Step 2: Create the Space as PRIVATE in Your Browser

1. Sign in at [huggingface.co](https://huggingface.co) and open [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose a Space name (e.g., `ats-score-prediction`), select **SDK: Gradio**, **Template: Blank**, **Hardware: `cpu-basic` (Free)**, and set visibility to **Private** first.
3. Click **Create Space**.

---

## Step 3: Upload `build/hf_space/*` (Git CLI or Browser Drag-and-Drop)

### Option A: Git CLI
Authenticate using your own browser login prompt or `huggingface-cli login` (never store or share tokens in the repository):

```bash
git clone https://huggingface.co/spaces/<user>/<name>
cd <name>
cp -r /path/to/ATS-Score-Prediction/build/hf_space/* .
git add .
git commit -m "Deploy ATS Score Prediction Gradio app"
git push
```

*(On PowerShell: `Copy-Item -Recurse -Force C:\Users\Hp\ATS-Score-Prediction\build\hf_space\* .`)*

### Option B: Browser Drag-and-Drop
1. Open your newly created Space on Hugging Face and click the **Files** tab.
2. Click **Add file** -> **Upload files**.
3. Drag and drop the contents of `build/hf_space/` (keeping folder structure `src/`, `data/`, `models/` intact) and commit directly in the browser.

---

## Step 4: Verify Before Making Public

1. Wait for the Space status on Hugging Face to move from **Building** to **Running**.
2. Test **both** built-in synthetic samples and **one real CV** while the Space is still Private.
3. Only after verifying behavior and latency, decide whether to switch the Space visibility to **Public** in **Settings**.

---

## Privacy & Data Handling

- Uploaded CV/JD files are held in a dedicated temporary directory (`GRADIO_TEMP_DIR`) and automatically deleted within 10 minutes via Gradio's `delete_cache=(300, 300)` setting; JSON export files are removed by the app's export-only cleanup after 10 minutes.
- Browser run history is disabled (`run_history=False` in `launch()`), so the `"Runs"` footer link is hidden and inputs/outputs are not saved in browser `localStorage`.
- Resume and job description text is never written to server logs.
