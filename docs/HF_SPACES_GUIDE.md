# Hugging Face Spaces Deployment Guide

**Hugging Face Spaces is the primary deployment host** for this application. Render's free 512 MB tier is **not expected to fit** the runtime dependencies (measured laptop peak RSS after a 3-page PDF analysis exceeds 512 MB).

---

## Step 1: Build the Self-Contained Space Bundle

Run the packager from the repository root:

```bash
python scripts/build_space.py
```

This assembles `build/hf_space/` (gitignored) containing `app.py`, `src/ats/serving/*`, `src/ats/rubric.py`, `models/c5_lightgbm_final.joblib` + metadata JSON, `requirements-space.txt` / `requirements.txt`, and `README.md` with the Space YAML header (`sdk: gradio`, `sdk_version: 6.26.0`, `app_file: app.py`, `python_version: "3.13"`).

---

## Step 2: Create the Space in Your Browser

1. Sign in at [huggingface.co](https://huggingface.co) and open [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose a Space name (e.g., `ats-score-prediction`), select **SDK: Gradio**, **Template: Blank**, and **Hardware: CPU basic (16 GB RAM, Free)**.
3. Click **Create Space**.

---

## Step 3: Clone, Copy `build/hf_space/*`, Commit, and Push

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

---

## Step 4: Verify

Wait for the Space status on Hugging Face to move from **Building** to **Running**, then test with one of the built-in synthetic CV/JD samples.
