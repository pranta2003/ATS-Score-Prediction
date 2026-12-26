# Hugging Face Spaces Deployment Guide

**Hugging Face Spaces is the primary deployment host** for this application. Render's free 512 MB tier may not fit the updated serving dependencies (`pypdf`, `python-docx`, `sentence-transformers`, `torch`, `gradio`).

---

## Space Configuration Header (`README.md` YAML Frontmatter)

```yaml
---
title: ATS Score Prediction
emoji: 📄
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
python_version: "3.13"
pinned: false
---
```

---

## Step-by-Step Deployment

1. **Create the Space** (you create the Space in your Hugging Face account; never share tokens in the repo):
   - Go to [huggingface.co/new-space](https://huggingface.co/new-space).
   - Select **SDK: Gradio**, **Template: Blank**, and **Hardware: CPU basic (16 GB RAM, Free)**.
2. **Add the Space remote locally:**
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<your-space-name>
   ```
3. **Ensure required files are present:**
   - `app.py`, `src/ats/serving/parse.py`, `src/ats/serving/pipeline.py`, `src/ats/rubric.py`
   - `models/c5_lightgbm_final.joblib` and `models/c5_lightgbm_final_meta.json`
   - `requirements.txt` (includes `pypdf==7.4.2`, `python-docx==1.2.0`, `gradio`, `sentence-transformers==5.7.0`, `lightgbm==4.6.0`, `torch==2.12.1`)
4. **Push to the Space:**
   ```bash
   git push space feat/app-ui:main
   ```
   *(Authenticate using your local git credential helper when prompted.)*
5. **Verify:** Wait for the Space status to transition from **Building** to **Running**.
