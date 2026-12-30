from __future__ import annotations

import httpx

from app.models.ir import DesignDocument
from app.services.cache import InMemoryIRCache, build_cache_key, compute_image_sha256
from app.services.queue import InMemoryJobQueue

SAMPLE_PNG = b"\x89PNG\r\n\x1a\n" + b"\x11" * 64


async def test_post_jobs_supports_deterministic_and_hybrid_modes(
    async_client: httpx.AsyncClient,
    memory_queue: InMemoryJobQueue,
) -> None:
    resp_det = await async_client.post(
        "/v1/jobs",
        files={"file": ("ui.png", SAMPLE_PNG, "image/png")},
        data={"mode": "deterministic"},
    )
    assert resp_det.status_code == 202
    assert resp_det.json()["mode"] == "deterministic"

    resp_hyb = await async_client.post(
        "/v1/jobs",
        files={"file": ("ui.png", SAMPLE_PNG, "image/png")},
        data={"mode": "hybrid"},
    )
    assert resp_hyb.status_code == 202
    assert resp_hyb.json()["mode"] == "hybrid"

    modes_queued = [m["mode"] for m in memory_queue.enqueued_messages]
    assert modes_queued == ["deterministic", "hybrid"]


async def test_post_jobs_rejects_invalid_conversion_mode(
    async_client: httpx.AsyncClient,
) -> None:
    resp = await async_client.post(
        "/v1/jobs",
        files={"file": ("ui.png", SAMPLE_PNG, "image/png")},
        data={"mode": "magic-unsupported"},
    )
    assert resp.status_code == 422
    assert "Unsupported conversion mode" in resp.json()["detail"]


async def test_mode_scoped_cache_isolates_deterministic_and_hybrid_outputs(
    async_client: httpx.AsyncClient,
    memory_cache: InMemoryIRCache,
    sample_ir_document: DesignDocument,
) -> None:
    img_hash = compute_image_sha256(SAMPLE_PNG)
    assert build_cache_key(img_hash, "deterministic") == img_hash
    assert build_cache_key(img_hash, "hybrid") == f"hybrid:{img_hash}"

    # Cache ONLY deterministic mode
    await memory_cache.set(build_cache_key(img_hash, "deterministic"), sample_ir_document)

    # Requesting deterministic hits cache (200)
    hit_det = await async_client.post(
        "/v1/jobs",
        files={"file": ("ui.png", SAMPLE_PNG, "image/png")},
        data={"mode": "deterministic"},
    )
    assert hit_det.status_code == 200
    assert hit_det.json()["cached"] is True
    assert hit_det.json()["mode"] == "deterministic"

    # Requesting hybrid on the exact same screenshot MUST NOT return the deterministic cache (202)
    miss_hyb = await async_client.post(
        "/v1/jobs",
        files={"file": ("ui.png", SAMPLE_PNG, "image/png")},
        data={"mode": "hybrid"},
    )
    assert miss_hyb.status_code == 202
    assert miss_hyb.json()["cached"] is False
    assert miss_hyb.json()["mode"] == "hybrid"
