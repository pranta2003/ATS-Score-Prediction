"""Gradio end-to-end smoke test via gradio_client (marked heavy because it loads SBERT)."""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from src.ats.serving.pipeline import SYNTHETIC_SAMPLES


@pytest.mark.heavy
def test_gradio_client_smoke():
    from gradio_client import Client
    import requests
    proc = subprocess.Popen(
        [sys.executable, "app.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        listening = False
        for _ in range(120):
            time.sleep(0.5)
            try:
                r = requests.get("http://127.0.0.1:7860/", timeout=0.5)
                if r.status_code == 200:
                    listening = True
                    break
            except Exception:
                pass
        assert listening, "Gradio server failed to start on port 7860"

        client = Client("http://127.0.0.1:7860/")
        # Wait for /healthz readiness indicator
        ready = False
        for _ in range(60):
            try:
                h = client.predict(api_name="/healthz")
                if isinstance(h, dict) and h.get("ready"):
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(2.0)
        assert ready, "Model did not become ready via /healthz within 120s"

        sample = next(iter(SYNTHETIC_SAMPLES.values()))
        res = client.predict(
            cv_file=None,
            cv_paste=sample["resume"],
            jd_file=None,
            jd_paste=sample["jd"],
            api_name="/analyze_fit",
        )
        assert res is not None and len(res) == 5
        assert "Calibrated" in res[0] or "Probabilities" in res[0]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
