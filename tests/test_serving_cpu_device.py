"""Unit tests verifying the serving path forces CPU and never triggers CUDA init."""

from __future__ import annotations

import sys
import types
import numpy as np
import pytest

from src.ats.serving import pipeline


def test_load_models_worker_passes_device_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast test (no torch required): confirms SentenceTransformer and encode receive device='cpu'."""
    recorded: dict[str, object] = {}

    class _FakeSBERT:
        def __init__(self, model_name: str, device: str | None = None):
            recorded["init_model_name"] = model_name
            recorded["init_device"] = device
            self.device = device

        def encode(self, texts, normalize_embeddings: bool = True, device: str | None = None):
            recorded.setdefault("encode_devices", []).append(device)
            return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384.0)

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = _FakeSBERT  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    monkeypatch.setattr(pipeline, "_models_ready", False)
    monkeypatch.setattr(pipeline, "_load_started", False)
    monkeypatch.setattr(pipeline, "_load_error", None)
    monkeypatch.setattr(pipeline, "_sbert_model", None)
    monkeypatch.setattr(pipeline, "_lgb_model", None)
    monkeypatch.setattr(pipeline, "_model_meta", {})

    pipeline._load_models_worker()

    assert pipeline._models_ready is True
    assert pipeline._load_error is None
    assert recorded["init_model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert recorded["init_device"] == "cpu"

    feats = pipeline.extract_serving_features("python engineer", "backend engineer")
    assert feats.shape == (1, 1537)
    assert recorded["encode_devices"] == ["cpu", "cpu"]


def test_serving_cpu_with_cuda_init_trap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real torch + SentenceTransformer test: loading/encoding succeeds on CPU even if CUDA init raises."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")

    def _forbid_cuda(*args, **kwargs):
        raise RuntimeError("Low-level CUDA init (torch._C._cuda_init) reached")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "_lazy_init", _forbid_cuda)
    if hasattr(torch, "_C") and hasattr(torch._C, "_cuda_init"):
        monkeypatch.setattr(torch._C, "_cuda_init", _forbid_cuda)

    monkeypatch.setattr(pipeline, "_models_ready", False)
    monkeypatch.setattr(pipeline, "_load_started", False)
    monkeypatch.setattr(pipeline, "_load_error", None)
    monkeypatch.setattr(pipeline, "_sbert_model", None)
    monkeypatch.setattr(pipeline, "_lgb_model", None)
    monkeypatch.setattr(pipeline, "_model_meta", {})

    pipeline._load_models_worker()

    assert pipeline._models_ready is True, f"Load failed: {pipeline._load_error}"
    assert pipeline._load_error is None
    assert pipeline._sbert_model is not None
    assert str(pipeline._sbert_model.device) == "cpu"

    feats = pipeline.extract_serving_features(
        "Senior Python engineer with FastAPI and LightGBM experience.",
        "Hiring Python backend engineer with FastAPI and machine learning.",
    )
    assert feats.shape == (1, 1537)
    assert np.all(np.isfinite(feats))
