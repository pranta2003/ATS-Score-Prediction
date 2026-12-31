# Release Checklist (PR Merge Order, Render, Hugging Face Space, Verification & Rollback)

> **Status:** Preparation checklist only — execute manually in order after verifying every PR check is green. Always use GitHub **"Create a merge commit"** (no squash merges, no rebases).

---

## 1. Pre-Merge CI Checks & Expected Head SHAs

Verify that every required CI workflow (`build` / `.github/workflows/python-app.yml`) is **green** on the exact head commit SHA below before clicking Merge:

| Order | PR | Source -> Target | Checks URL | Expected Head SHA |
|---:|---|---|---|---|
| **1** | **PR #32** | `feat/app-ui` -> `chore/phase14` | https://github.com/pranta2003/ATS-Score-Prediction/pull/32/checks | `baccef7132eba73030e40adc0499e7d4574e81c8` |
| **2** | **PR #33** | `docs/cleanup-plan` -> `chore/phase14` | https://github.com/pranta2003/ATS-Score-Prediction/pull/33/checks | Final pushed `docs/cleanup-plan` head SHA (verify via `git rev-parse origin/docs/cleanup-plan` and the session Step 5 output) |
| **3** | **PR #31** | `chore/phase14` -> `main` | https://github.com/pranta2003/ATS-Score-Prediction/pull/31/checks | Pre-merge head `9a5adeffb40d1a3bac74af6a3957a832b46d5de9`; **must re-check on the new merge commit head after #32 and #33 merge into `chore/phase14`** |

---

## 2. Step-by-Step Merge Order (Use "Create a merge commit")

1. **Merge PR #32** (`feat/app-ui` into `chore/phase14`) on GitHub using **Create a merge commit**.
2. **Merge PR #33** (`docs/cleanup-plan` into `chore/phase14`) on GitHub using **Create a merge commit**.
3. **Re-check PR #31 CI** at https://github.com/pranta2003/ATS-Score-Prediction/pull/31/checks on the **newest head commit** of `chore/phase14` (created by merging #32 and #33). Do **not** proceed until `build` passes on that newest head.
4. **Disable / Suspend Render BEFORE Merging PR #31 into `main`:**
   - Sign in to the Render dashboard (`https://dashboard.render.com/`).
   - Open the project containing the ATS Score Prediction web service and select the ATS service.
   - Go to **Settings -> Build & Deploy** and set **Auto-Deploy** to **Off** (or click **Suspend Web Service**).
   - Reason: Render's free 512 MB tier cannot fit the runtime dependencies (measured laptop peak RSS `535.52 MB`–`542.70 MB`; see [`docs/HF_SPACES_GUIDE.md`](HF_SPACES_GUIDE.md) and [`docs/RENDER_DIAGNOSIS.md`](RENDER_DIAGNOSIS.md)).
5. **Merge PR #31** (`chore/phase14` into `main`) on GitHub using **Create a merge commit**. Record the resulting `<merge-sha>` on `main` for rollback reference.

*(Older PRs #17–#30 stay open during release and are not merged or closed here.)*

---

## 3. Hugging Face Private Space Upload

Follow [`docs/HF_SPACES_GUIDE.md`](HF_SPACES_GUIDE.md) to deploy the Gradio app to a **Private** Hugging Face Space first:

1. Rebuild `build/hf_space/` locally from the merged `main` (or final `feat/app-ui` commit):
   ```powershell
   python scripts/build_space.py
   ```
2. Verify every file inside `build/hf_space/` (14 files, `3,184,983` bytes) matches the SHA-256 checksums and byte sizes in [`docs/HF_UPLOAD_MANIFEST.txt`](HF_UPLOAD_MANIFEST.txt), confirming zero datasets, credentials, or real CV texts are included.
3. Create a new **Private** Space (`SDK: Gradio`, `Hardware: cpu-basic`) at `https://huggingface.co/new-space`.
4. Upload all files inside `build/hf_space/` (preserving `src/`, `data/`, `models/` folders) via Git CLI or browser upload as described in [`docs/HF_SPACES_GUIDE.md`](HF_SPACES_GUIDE.md).
5. Wait for the Space status to reach **Running**; test both synthetic samples and one real CV while still **Private** before deciding whether to make it Public.

---

## 4. Post-Merge Verification (Fresh Clone of `main`)

Run in a brand-new directory outside the working repo (PowerShell):

```powershell
git clone -c core.autocrlf=true https://github.com/pranta2003/ATS-Score-Prediction ats_main_verify
cd ats_main_verify
python -m venv .venv_verify
.venv_verify\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv_verify\Scripts\python.exe -m pytest -m "not heavy" -q
.venv_verify\Scripts\python.exe scripts/make_all.py
git diff --stat
```

**Pass criterion:** All fast tests pass (`0` failures) and `git diff --stat` is completely **empty**.

---

## 5. Rollback Procedures

### Option A — Revert the Merge Commit on `main` (Non-Destructive, No Force-Push)
```powershell
git checkout main
git pull origin main
git revert -m 1 <merge-sha>
git push origin main
```

### Option B — Restore from Local Git Bundle Backup
A full repository bundle backup exists at `C:\Users\Hp\Backups\ats_all_2026-12-26.bundle`:
```powershell
git clone C:\Users\Hp\Backups\ats_all_2026-12-26.bundle ats_restored
cd ats_restored
git log --oneline -n 5
```
