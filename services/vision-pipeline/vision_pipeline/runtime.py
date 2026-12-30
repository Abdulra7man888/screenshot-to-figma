from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

_VALID_DEVICES = frozenset({"auto", "cpu", "cuda", "mps"})

DEFAULT_VLM_URL = "http://127.0.0.1:11434/v1"
DEFAULT_VLM_MODEL = "qwen2.5vl:7b"
DEFAULT_VLM_TIMEOUT_SEC = 120.0


@dataclass(frozen=True)
class RuntimeConfig:
    """
    Unified device and local model runtime configuration.
    Honors `SNAPFIGMA_DEVICE=auto|cpu|cuda|mps` (default: `auto`),
    `SNAPFIGMA_VLM_URL` (default: `http://127.0.0.1:11434/v1`), and
    `SNAPFIGMA_VLM_MODEL` (default: `qwen2.5vl:7b`).
    """

    requested_device: str
    torch_device: str
    onnx_providers: tuple[str, ...]
    vlm_url: str
    vlm_model: str
    vlm_timeout_sec: float = DEFAULT_VLM_TIMEOUT_SEC
    vlm_enabled: bool = True

    @property
    def is_gpu(self) -> bool:
        return self.torch_device in ("cuda", "mps")

    def onnx_providers_list(self) -> list[str]:
        return list(self.onnx_providers)


def _detect_torch_accelerator() -> Optional[str]:
    """Safely probe PyTorch for CUDA or MPS without failing when torch is absent."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass

    try:
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
    except Exception:
        pass

    return None


def _detect_onnx_available_providers() -> set[str]:
    """Return the set of ONNXRuntime execution providers available on this host."""
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        return set(ort.get_available_providers() or [])
    except Exception:
        return {"CPUExecutionProvider"}


def _build_onnx_providers(
    resolved_device: str,
    available_providers: set[str],
) -> tuple[str, ...]:
    if resolved_device == "cuda":
        if "CUDAExecutionProvider" in available_providers:
            return ("CUDAExecutionProvider", "CPUExecutionProvider")
        return ("CUDAExecutionProvider", "CPUExecutionProvider")
    if resolved_device == "mps":
        if "CoreMLExecutionProvider" in available_providers:
            return ("CoreMLExecutionProvider", "CPUExecutionProvider")
        return ("CPUExecutionProvider",)
    return ("CPUExecutionProvider",)


def resolve_device(device: Optional[str] = None) -> RuntimeConfig:
    """
    Resolve the execution device and local model endpoints.

    Precedence:
      1. Explicit `device` argument if provided.
      2. `SNAPFIGMA_DEVICE` environment variable (default: `"auto"`).

    In `"auto"` mode:
      - Selects `"cuda"` if PyTorch CUDA or ONNXRuntime `CUDAExecutionProvider` is available.
      - Else selects `"mps"` if PyTorch MPS is available.
      - Else falls back to `"cpu"`.
    """
    raw_device = (
        device if device is not None else os.environ.get("SNAPFIGMA_DEVICE", "auto")
    )
    requested = raw_device.strip().lower()
    if requested not in _VALID_DEVICES:
        raise ValueError(
            f"Invalid SNAPFIGMA_DEVICE={raw_device!r}. "
            f"Expected one of: {', '.join(sorted(_VALID_DEVICES))}."
        )

    available_ort = _detect_onnx_available_providers()

    if requested == "auto":
        torch_accel = _detect_torch_accelerator()
        if torch_accel is not None:
            resolved = torch_accel
        elif "CUDAExecutionProvider" in available_ort:
            resolved = "cuda"
        else:
            resolved = "cpu"
    else:
        resolved = requested

    onnx_providers = _build_onnx_providers(resolved, available_ort)

    vlm_url = (
        os.environ.get("SNAPFIGMA_VLM_URL", DEFAULT_VLM_URL).strip().rstrip("/")
        or DEFAULT_VLM_URL
    )
    vlm_model = (
        os.environ.get("SNAPFIGMA_VLM_MODEL", DEFAULT_VLM_MODEL).strip()
        or DEFAULT_VLM_MODEL
    )
    raw_timeout = os.environ.get("SNAPFIGMA_VLM_TIMEOUT", "").strip()
    try:
        vlm_timeout = float(raw_timeout) if raw_timeout else DEFAULT_VLM_TIMEOUT_SEC
    except ValueError:
        vlm_timeout = DEFAULT_VLM_TIMEOUT_SEC

    vlm_enabled_env = os.environ.get("SNAPFIGMA_ENABLE_VLM", "true").strip().lower()
    vlm_enabled = vlm_enabled_env in ("1", "true", "yes", "on")

    return RuntimeConfig(
        requested_device=requested,
        torch_device=resolved,
        onnx_providers=onnx_providers,
        vlm_url=vlm_url,
        vlm_model=vlm_model,
        vlm_timeout_sec=max(1.0, vlm_timeout),
        vlm_enabled=vlm_enabled,
    )
