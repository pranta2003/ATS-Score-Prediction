"""Assemble self-contained Hugging Face Space bundle under build/hf_space/."""

from __future__ import annotations

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = PROJECT_ROOT / "build" / "hf_space"
TEXT_EXTENSIONS = {".py", ".md", ".txt", ".json"}

FILES_TO_COPY = [
    "app.py",
    "src/ats/__init__.py",
    "src/ats/rubric.py",
    "src/ats/serving/__init__.py",
    "src/ats/serving/parse.py",
    "src/ats/serving/pipeline.py",
    "src/ats/serving/skills.py",
    "data/skills_vocab.txt",
    "models/benchmark_summary.json",
    "models/c5_lightgbm_final.joblib",
    "models/c5_lightgbm_final_meta.json",
]

SPACE_REQUIREMENTS = """numpy==2.5.1
joblib==1.5.3
gradio==6.26.0
starlette==1.11.2
sentence-transformers==6.0.0
transformers==5.16.1
scikit-learn==1.9.0
lightgbm==4.7.0
scipy==1.18.0
pypdf==7.4.2
python-docx==1.2.0
torch==2.15.0
--extra-index-url https://download.pytorch.org/whl/cpu
"""

SPACE_README = """---
title: ATS Score Prediction
emoji: 📄
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.26.0
app_file: app.py
python_version: "3.13"
pinned: false
---

# ATS Score Prediction (Research Prototype)

Calibrated 3-class LightGBM (`T2 Dense`, `all-MiniLM-L6-v2`) with CV upload (`PDF`, `DOCX`, `TXT`), rule-based section splitting, and token-window inspection.
"""


def _copy_space_file(src: Path, dst: Path) -> None:
    """Copy a file into the HF Space bundle, normalizing text files to LF."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in TEXT_EXTENSIONS:
        raw = src.read_bytes()
        dst.write_bytes(raw.replace(b"\r\n", b"\n"))
    else:
        shutil.copy2(src, dst)


def build_space(target_dir: Path = BUILD_DIR, project_root: Path = PROJECT_ROOT) -> Path:
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    for rel in FILES_TO_COPY:
        src = project_root / rel
        if not src.exists():
            raise FileNotFoundError(f"Missing required Space file: {src}")
        dst = target_dir / rel
        _copy_space_file(src, dst)

    (target_dir / "requirements-space.txt").write_text(
        SPACE_REQUIREMENTS, encoding="utf-8", newline="\n"
    )
    # HF Spaces installs requirements.txt by default
    (target_dir / "requirements.txt").write_text(
        SPACE_REQUIREMENTS, encoding="utf-8", newline="\n"
    )
    (target_dir / "README.md").write_text(
        SPACE_README, encoding="utf-8", newline="\n"
    )
    print(f"[OK] Built HF Space bundle at {target_dir}")
    return target_dir


if __name__ == "__main__":
    build_space()
