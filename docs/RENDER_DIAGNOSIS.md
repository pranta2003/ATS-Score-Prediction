# Render Deployment Diagnosis & Production Serving Analysis

**Date:** December 26, 2026  
**Investigator:** Senior ML Engineer  
**Scope:** Root cause diagnosis of Render web service deployment timeout, laptop startup/memory measurements for the 3-class LightGBM (`T2 Dense`) app, and deployment target recommendations.

---

## 1. OBSERVED: Build Success and Port Scan Timeout

### Verbatim Render Deployment Log Excerpt
```text
Successfully installed ... gradio-6.31.0 ... sentence-transformers-6.2.0 ... torch-2.12.1+cpu transformers-5.22.1 ... xgboost-3.4.1
==> Uploading build... ==> Uploaded in 18.0s. Compression took 4.3s
==> Build successful
==> Deploying...
==> Setting WEB_CONCURRENCY=1 by default, based on available CPUs in the instance
==> Port scan timeout reached, no open ports detected. Bind your service to at least one port. If you don't need to receive traffic on any port, create a background worker instead.
==> Timed Out
```

### Deployment Observations
- Deploys **#9** and a later docs deploy **succeeded**.
- Deploys **#8** and **#4** **failed** with port scan timeout after build success.
- **Not tested on Render** after the latest changes; **Docker not tested**.

---

## 2. HYPOTHESIS: Synchronous Model Loading Before Port Binding

- **Hypothesis (unverified on Render):** In the original `app.py`, `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")` and model loading executed synchronously at module import time before `interface.launch()` bound `$PORT`. When cold-start CPU loading exceeded Render's port-scan window, the container timed out with `"Port scan timeout reached, no open ports detected"`.
- **OOM Risk:** No `Exit code 137` was observed in the Render log, but laptop peak RSS of **519.71 MB** exceeds 512 MB, indicating memory pressure risk on small free-tier instances.

---

## 3. REMEDIATION & LAPTOP MEASUREMENTS

`app.py` starts a background daemon thread (`_load_models`) and calls `interface.launch()` immediately so the HTTP port opens before model weights finish loading.

### Laptop Measurements (`scripts/measure_app_startup.py` / `scratch/measure_app_startup.py`)
*Measured on local Windows laptop (Intel i5-7300U, 8 GB RAM), **laptop, not Render**:*
- **Time-to-listen (HTTP 200 on port 7860):** `18.79 s`
- **Peak RSS:** `519.71 MB`
- **Note:** `measure_app_startup.py` `/api/predict` probe returned `Failed` (Gradio 6.x API path differs from `/api/predict`).
- **Render / Docker:** Not tested on Render; Docker not tested.

---

## 4. PRODUCTION SERVING: 3-Class LightGBM (T2 Dense Features)

- **Model:** `models/c5_lightgbm_final.joblib` (1,537-d T2 Dense features: `[u, v, |u-v|, u*v, cos(u,v)]` from `all-MiniLM-L6-v2`, first ~256 word-pieces per document).
- **Calibration:** Temperature scaling with `T = 1.89` (median S2 outer-fold temperature), read from `models/c5_lightgbm_final_meta.json`.
- **Feature Parity:** Verified via `tests/test_feature_parity.py`.

---

## 5. DEPLOYMENT TARGET RECOMMENDATIONS

1. **Hugging Face Spaces (PRIMARY Target):** Recommended primary host (`docs/HF_SPACES_GUIDE.md`), avoiding tight 512 MB memory limits.
2. **Render (OPTIONAL Target):** Not tested on Render with the updated dependencies; 512 MB free-tier instances may not fit the 519.71 MB peak RSS observed on the laptop.
