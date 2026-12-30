from __future__ import annotations

import pytest

from vision_pipeline.runtime import (
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_URL,
    resolve_device,
)


def test_resolve_device_explicit_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SNAPFIGMA_DEVICE", raising=False)
    monkeypatch.delenv("SNAPFIGMA_VLM_URL", raising=False)
    monkeypatch.delenv("SNAPFIGMA_VLM_MODEL", raising=False)

    cfg = resolve_device("cpu")
    assert cfg.requested_device == "cpu"
    assert cfg.torch_device == "cpu"
    assert cfg.onnx_providers == ("CPUExecutionProvider",)
    assert cfg.is_gpu is False
    assert cfg.vlm_url == DEFAULT_VLM_URL
    assert cfg.vlm_model == DEFAULT_VLM_MODEL


def test_resolve_device_honors_env_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SNAPFIGMA_DEVICE", "cuda")
    monkeypatch.setenv("SNAPFIGMA_VLM_URL", "http://127.0.0.1:8080/v1/")
    monkeypatch.setenv("SNAPFIGMA_VLM_MODEL", "qwen2.5vl:7b-q4")

    cfg = resolve_device()
    assert cfg.torch_device == "cuda"
    assert cfg.onnx_providers[0] == "CUDAExecutionProvider"
    assert "CPUExecutionProvider" in cfg.onnx_providers
    assert cfg.is_gpu is True
    assert cfg.vlm_url == "http://127.0.0.1:8080/v1"
    assert cfg.vlm_model == "qwen2.5vl:7b-q4"


def test_resolve_device_auto_uses_torch_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SNAPFIGMA_DEVICE", "auto")
    monkeypatch.setattr("vision_pipeline.runtime._detect_torch_accelerator", lambda: "cuda")
    monkeypatch.setattr(
        "vision_pipeline.runtime._detect_onnx_available_providers",
        lambda: {"CUDAExecutionProvider", "CPUExecutionProvider"},
    )

    cfg = resolve_device()
    assert cfg.torch_device == "cuda"
    assert cfg.onnx_providers == ("CUDAExecutionProvider", "CPUExecutionProvider")


def test_resolve_device_auto_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SNAPFIGMA_DEVICE", "auto")
    monkeypatch.setattr("vision_pipeline.runtime._detect_torch_accelerator", lambda: None)
    monkeypatch.setattr(
        "vision_pipeline.runtime._detect_onnx_available_providers",
        lambda: {"CPUExecutionProvider"},
    )

    cfg = resolve_device()
    assert cfg.torch_device == "cpu"
    assert cfg.onnx_providers == ("CPUExecutionProvider",)


def test_resolve_device_rejects_invalid_value() -> None:
    with pytest.raises(ValueError, match="Invalid SNAPFIGMA_DEVICE"):
        resolve_device("tpu-v99")
