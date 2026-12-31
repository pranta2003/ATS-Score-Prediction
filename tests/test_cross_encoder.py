import subprocess
import sys
import time
from pathlib import Path
import pytest


@pytest.mark.heavy
def test_cross_encoder_smoke(tmp_path):
    start_time = time.time()
    test_dir = tmp_path / "test_smoke_ce"
    cmd = [
        sys.executable,
        "scripts/train_cross_encoder.py",
        "--smoke",
        "--output_dir",
        str(test_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    duration = time.time() - start_time

    assert res.returncode == 0, f"Cross-encoder smoke run failed:\n{res.stderr}\n{res.stdout}"
    assert duration < 60.0, f"Smoke run exceeded 60s target (took {duration:.2f}s)"

