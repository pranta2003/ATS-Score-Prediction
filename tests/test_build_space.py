"""Unit tests for scripts/build_space.py line-ending normalization."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_build_space_module():
    spec = importlib.util.spec_from_file_location(
        "build_space_mod", PROJECT_ROOT / "scripts" / "build_space.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _hash_tree(root: Path) -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            data = p.read_bytes()
            out[rel] = (hashlib.sha256(data).hexdigest(), len(data))
    return out


def test_build_space_crlf_and_lf_checkouts_produce_identical_hashes(tmp_path: Path) -> None:
    mod = _load_build_space_module()

    lf_checkout = tmp_path / "checkout_lf"
    crlf_checkout = tmp_path / "checkout_crlf"

    binary_payload = b"\x80\x04\x95binary\r\npayload\r\n\x00\xff"

    for rel in mod.FILES_TO_COPY:
        lf_dst = lf_checkout / rel
        crlf_dst = crlf_checkout / rel
        lf_dst.parent.mkdir(parents=True, exist_ok=True)
        crlf_dst.parent.mkdir(parents=True, exist_ok=True)

        if Path(rel).suffix.lower() in mod.TEXT_EXTENSIONS:
            sample_lf = f"# {rel}\nline1\nline2\n".encode("utf-8")
            sample_crlf = sample_lf.replace(b"\n", b"\r\n")
            lf_dst.write_bytes(sample_lf)
            crlf_dst.write_bytes(sample_crlf)
        else:
            # Binary file (.joblib) must never have \r\n bytes modified
            lf_dst.write_bytes(binary_payload)
            crlf_dst.write_bytes(binary_payload)

    out_lf = tmp_path / "bundle_lf"
    out_crlf = tmp_path / "bundle_crlf"

    mod.build_space(target_dir=out_lf, project_root=lf_checkout)
    mod.build_space(target_dir=out_crlf, project_root=crlf_checkout)

    hashes_lf = _hash_tree(out_lf)
    hashes_crlf = _hash_tree(out_crlf)

    assert hashes_lf == hashes_crlf
    assert len(hashes_lf) == len(mod.FILES_TO_COPY) + 3
    # Confirm binary payload was copied verbatim with \r\n intact
    assert (out_lf / "models/c5_lightgbm_final.joblib").read_bytes() == binary_payload
    assert (out_crlf / "models/c5_lightgbm_final.joblib").read_bytes() == binary_payload
    # Confirm every text file (copied and generated) uses pure LF endings
    for p in out_crlf.rglob("*"):
        if p.is_file() and p.suffix.lower() in mod.TEXT_EXTENSIONS:
            assert b"\r" not in p.read_bytes(), f"CR found in {p}"


def test_build_space_zerogpu_requirements_and_readme(tmp_path: Path) -> None:
    mod = _load_build_space_module()
    out = tmp_path / "bundle_zerogpu"
    mod.build_space(target_dir=out, project_root=PROJECT_ROOT)

    for req_name in ("requirements.txt", "requirements-space.txt"):
        req_text = (out / req_name).read_text(encoding="utf-8")
        lines = [ln.strip() for ln in req_text.splitlines() if ln.strip()]
        assert not any(ln.lower().startswith("torch") for ln in lines), f"Unexpected torch line in {req_name}"
        assert not any(ln.startswith("--extra-index-url") for ln in lines), f"Unexpected --extra-index-url in {req_name}"

    readme_text = (out / "README.md").read_text(encoding="utf-8")
    assert 'python_version: "3.12"' in readme_text


def test_app_import_without_spaces_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "spaces", None)
    spec = importlib.util.spec_from_file_location("app_no_spaces_test", PROJECT_ROOT / "app.py")
    assert spec is not None and spec.loader is not None
    app_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app_mod)
    assert not hasattr(app_mod, "_zerogpu_placeholder")
