import hashlib
import json
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "harness" / "ARTIFACT_MANIFEST.json"


def _sha256(path: Path, normalize_crlf: bool = False) -> str:
    data = path.read_bytes()
    if normalize_crlf:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest().lower()


def test_artifact_manifest_exists_and_valid():
    assert MANIFEST_PATH.exists(), "harness/ARTIFACT_MANIFEST.json must exist"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert "artifacts" in manifest and len(manifest["artifacts"]) > 0

    for entry in manifest["artifacts"]:
        rel_path = entry["path"]
        file_path = PROJECT_ROOT / rel_path
        if not entry.get("tracked_in_git", True) and not file_path.exists():
            continue
        assert file_path.exists(), f"Manifest artifact missing: {rel_path}"
        normalize = rel_path.endswith(".md")
        actual = _sha256(file_path, normalize_crlf=normalize)
        assert actual == entry["sha256"].lower(), (
            f"SHA-256 mismatch for {rel_path}: expected {entry['sha256']}, got {actual}"
        )
