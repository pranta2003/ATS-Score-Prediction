"""Single idempotent entrypoint to regenerate all derived reports and summaries from committed JSONs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STEPS = [
    "scripts/generate_paper_numbers.py",
    "scripts/update_paper_numbers_binary.py",
    "scripts/make_judge_packet.py",
    "scripts/build_benchmark_summary.py",
    "scripts/generate_readme.py",
]


def main() -> None:
    for rel in STEPS:
        script = ROOT / rel
        if not script.exists():
            print(f"[SKIP] {rel} not present on this branch")
            continue
        print(f"[RUN] {rel}")
        subprocess.run([sys.executable, str(script)], cwd=str(ROOT), check=True)
    print("[OK] make_all completed.")


if __name__ == "__main__":
    main()
