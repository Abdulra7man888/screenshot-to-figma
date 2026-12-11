from __future__ import annotations

import asyncio
import time

import httpx
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.models.ir import DesignDocument
from app.models.jobs import JobStatus, ProgressEvent
from app.services.cache import InMemoryIRCache, compute_image_sha256
from app.services.queue import InMemoryJobQueue

FAKE_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


async def test_health_endpoint(async_client: httpx.AsyncClient) -> None:
    response = await async_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.1.0"}


async def test_cors_allows_figma_null_origin(async_client: httpx.AsyncClient) -> None:
    preflight = await async_client.options(
        "/v1/jobs",
        headers={
            "Origin": "null",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "*"


async def test_rejects_invalid_file_type(async_client: httpx.AsyncClient) -> None:
    response = await async_client.post(
        "/v1/jobs",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert response.status_code == 415
    assert "Unsupported content type" in response.json()["detail"]


async def test_rejects_empty_and_oversized_uploads(
    async_client: httpx.AsyncClient,
) -> None:
    empty_resp = await async_client.post(
        "/v1/jobs",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_resp.status_code == 400

    oversized_resp = await async_client.post(
        "/v1/jobs",
        files={"file": ("huge.png", b"\x89PNG" + b"x" * 2048, "image/png")},
    )
    assert oversized_resp.status_code == 413


async def test_cache_miss_enqueues_job_and_supports_status_polling(
    async_client: httpx.AsyncClient,
    memory_queue: InMemoryJobQueue,
    sample_ir_document: DesignDocument,
) -> None:
    create_resp = await async_client.post(
        "/v1/jobs",
        files={"file": ("screen.png", FAKE_PNG_BYTES, "image/png")},
    )
    assert create_resp.status_code == 202
    payload = create_resp.json()
    assert payload["status"] == "QUEUED"
    assert payload["cached"] is False
    assert "result" not in payload
    assert payload["image_hash"] == compute_image_sha256(FAKE_PNG_BYTES)
    assert len(memory_queue.enqueued_messages) == 1

    job_id = payload["job_id"]

    # Poll while still queued
    poll_queued = await async_client.get(f"/v1/jobs/{job_id}")
    assert poll_queued.status_code == 200
    assert poll_queued.json()["status"] == "QUEUED"
    assert poll_queued.json()["progress"] == 0

    # Simulate worker progress + completion
    await memory_queue.publish_progress(
        ProgressEvent(
            job_id=job_id,
            status=JobStatus.PROCESSING,
            percent=45,
            stage="Running vision & OCR pipeline",
        )
    )
    await memory_queue.publish_progress(
        ProgressEvent(
            job_id=job_id,
            status=JobStatus.COMPLETED,
            percent=100,
            stage="Completed",
        ),
        result=sample_ir_document,
    )

    poll_done = await async_client.get(f"/v1/jobs/{job_id}")
    assert poll_done.status_code == 200
    done_data = poll_done.json()
    assert done_data["status"] == "COMPLETED"
    assert done_data["progress"] == 100
    assert done_data["result"]["version"] == "1.0"
    assert done_data["result"]["root"]["id"] == "root-frame"


async def test_cache_hit_returns_instant_completed_ir(
    async_client: httpx.AsyncClient,
    memory_cache: InMemoryIRCache,
    memory_queue: InMemoryJobQueue,
    sample_ir_document: DesignDocument,
) -> None:
    image_hash = compute_image_sha256(FAKE_PNG_BYTES)
    await memory_cache.set(image_hash, sample_ir_document)

    started = time.perf_counter()
    resp = await async_client.post(
        "/v1/jobs",
        files={"file": ("duplicate.png", FAKE_PNG_BYTES, "image/png")},
    )
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "COMPLETED"
    assert data["cached"] is True
    assert data["image_hash"] == image_hash
    assert data["result"]["version"] == "1.0"
    assert len(memory_queue.enqueued_messages) == 0
    assert elapsed_ms < 250


async def test_get_unknown_job_returns_404(
    async_client: httpx.AsyncClient,
) -> None:
    resp = await async_client.get("/v1/jobs/does-not-exist")
    assert resp.status_code == 404


def _assert_no_null_values(obj: object, path: str = "root") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert value is not None, f"Unexpected null value at {path}.{key}"
            _assert_no_null_values(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert item is not None, f"Unexpected null item at {path}[{idx}]"
            _assert_no_null_values(item, f"{path}[{idx}]")


async def test_job_result_excludes_null_optional_fields(
    async_client: httpx.AsyncClient,
    memory_queue: InMemoryJobQueue,
    sample_ir_document: DesignDocument,
) -> None:
    create_resp = await async_client.post(
        "/v1/jobs",
        files={"file": ("no-nulls.png", FAKE_PNG_BYTES, "image/png")},
    )
    assert create_resp.status_code == 202
    job_id = create_resp.json()["job_id"]

    await memory_queue.publish_progress(
        ProgressEvent(
            job_id=job_id,
            status=JobStatus.COMPLETED,
            percent=100,
            stage="Completed",
        ),
        result=sample_ir_document,
    )

    resp = await async_client.get(f"/v1/jobs/{job_id}")
    assert resp.status_code == 200
    body = resp.json()
    _assert_no_null_values(body)

    result = body["result"]
    assert "scaleFactor" not in result["canvas"]
    assert "rotation" not in result["root"]
    assert "layoutPositioning" not in result["root"]


def test_websocket_streams_progress_until_completed(
    test_app,
    memory_queue: InMemoryJobQueue,
    sample_ir_document: DesignDocument,
) -> None:
    with TestClient(test_app) as client:
        create_resp = client.post(
            "/v1/jobs",
            files={"file": ("ws-test.webp", FAKE_PNG_BYTES, "image/webp")},
        )
        assert create_resp.status_code == 202
        job_id = create_resp.json()["job_id"]

        # Publish subsequent lifecycle events before/during streaming
        asyncio.run(
            memory_queue.publish_progress(
                ProgressEvent(
                    job_id=job_id,
                    status=JobStatus.PROCESSING,
                    percent=40,
                    stage="Extracting layout",
                )
            )
        )
        asyncio.run(
            memory_queue.publish_progress(
                ProgressEvent(
                    job_id=job_id,
                    status=JobStatus.VERIFYING,
                    percent=85,
                    stage="Running visual verifier",
                )
            )
        )
        asyncio.run(
            memory_queue.publish_progress(
                ProgressEvent(
                    job_id=job_id,
                    status=JobStatus.COMPLETED,
                    percent=100,
                    stage="Done",
                ),
                result=sample_ir_document,
            )
        )

        received: list[dict] = []
        with client.websocket_connect(f"/v1/jobs/{job_id}/ws") as ws:
            while True:
                event = ws.receive_json()
                received.append(event)
                if event["status"] in ("COMPLETED", "FAILED"):
                    break

        assert [e["status"] for e in received] == [
            "QUEUED",
            "PROCESSING",
            "VERIFYING",
            "COMPLETED",
        ]
        assert received[-1]["percent"] == 100


def test_websocket_closes_with_4404_for_unknown_job(test_app) -> None:
    with TestClient(test_app) as client:
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/v1/jobs/missing-id/ws") as ws:
                ws.receive_json()
        assert exc_info.value.code == 4404
