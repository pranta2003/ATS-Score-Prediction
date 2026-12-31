import subprocess
import sys
import time
from pathlib import Path
import pytest


@pytest.mark.heavy
def test_c2_ablation_smoke(tmp_path):
    start_time = time.time()
    test_dir = tmp_path / "test_smoke_c2"
    cmd = [
        sys.executable,
        "scripts/run_c2_ablation.py",
        "--smoke",
        "--output_dir",
        str(test_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    duration = time.time() - start_time

    assert res.returncode == 0, f"C2 ablation smoke failed:\n{res.stderr}\n{res.stdout}"
    assert duration < 60.0, f"C2 smoke took {duration:.2f}s, exceeding 60s limit"

