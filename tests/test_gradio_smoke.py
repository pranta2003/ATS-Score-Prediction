"""Gradio end-to-end smoke test via gradio_client (marked heavy because it loads SBERT)."""

from __future__ import annotations

import subprocess
import sys
import time

from gradio_client import Client
import pytest
import requests

from src.ats.serving.pipeline import SYNTHETIC_SAMPLES


@pytest.mark.heavy
def test_gradio_client_smoke():
    proc = subprocess.Popen(
        [sys.executable, "app.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = False
        for _ in range(120):
            time.sleep(0.5)
            try:
                r = requests.get("http://127.0.0.1:7860/", timeout=0.5)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
        assert ready, "Gradio server failed to start on port 7860"

        client = Client("http://127.0.0.1:7860/")
        sample = next(iter(SYNTHETIC_SAMPLES.values()))
        # Wait up to 90s for background model load
        res = None
        for _ in range(30):
            try:
                res = client.predict(
                    cv_file=None,
                    cv_paste=sample["resume"],
                    jd_file=None,
                    jd_paste=sample["jd"],
                    api_name="/analyze_fit",
                )
                break
            except Exception:
                time.sleep(3.0)
        assert res is not None and len(res) == 5
        assert "Calibrated" in res[0] or "Probabilities" in res[0]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
