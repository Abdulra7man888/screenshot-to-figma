from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from redis.asyncio import Redis

from app.config import Settings, get_settings
from app.models.jobs import (
    TERMINAL_STATUSES,
    VALID_CONVERSION_MODES,
    ConversionMode,
    JobCreateResponse,
    JobStatus,
    JobStatusResponse,
)
from app.services.cache import (
    InMemoryIRCache,
    IRCache,
    RedisIRCache,
    build_cache_key,
    compute_image_sha256,
)
from app.services.jobs import LocalPipelineRunner
from app.services.queue import (
    InMemoryJobQueue,
    JobQueue,
    RedisStreamsJobQueue,
)

ALLOWED_IMAGE_CONTENT_TYPES: frozenset[str] = frozenset(
    {"image/png", "image/jpeg", "image/webp"}
)


def create_app(
    settings: Optional[Settings] = None,
    cache: Optional[IRCache] = None,
    queue: Optional[JobQueue] = None,
    pipeline: Optional[object] = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if cache is not None:
            app_instance.state.cache = cache
        elif cfg.use_in_memory_backends:
            app_instance.state.cache = InMemoryIRCache()
        else:
            redis_cache_client = Redis.from_url(cfg.redis_url)
            app_instance.state.cache = RedisIRCache(redis_cache_client)

        if queue is not None:
            app_instance.state.queue = queue
        elif cfg.use_in_memory_backends:
            app_instance.state.queue = InMemoryJobQueue()
        else:
            redis_queue_client = Redis.from_url(cfg.redis_url)
            app_instance.state.queue = RedisStreamsJobQueue(
                redis_queue_client,
                state_ttl_seconds=cfg.cache_ttl_seconds,
            )

        try:
            yield
        finally:
            if cache is None:
                await app_instance.state.cache.close()
            if queue is None:
                await app_instance.state.queue.close()

    app = FastAPI(
        title="Screenshot-to-Figma API Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    if cache is not None:
        app.state.cache = cache
    if queue is not None:
        app.state.queue = queue

    allow_origins = cfg.cors_origins or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials="*" not in allow_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_cache() -> IRCache:
        return app.state.cache

    def _get_queue() -> JobQueue:
        return app.state.queue

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": "0.1.0"}

    @app.post(
        "/v1/jobs",
        response_model=JobCreateResponse,
        response_model_exclude_none=True,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def create_job(
        response: Response,
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        mode: str = Form("deterministic"),
    ) -> JobCreateResponse:
        norm_mode = (mode or "deterministic").strip().lower()
        if norm_mode not in VALID_CONVERSION_MODES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Unsupported conversion mode '{mode}'. "
                    "Allowed modes: deterministic, hybrid."
                ),
            )
        resolved_mode: ConversionMode = (
            "hybrid" if norm_mode == "hybrid" else "deterministic"
        )

        content_type = (file.content_type or "").lower()
        if content_type not in ALLOWED_IMAGE_CONTENT_TYPES:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=(
                    f"Unsupported content type '{content_type}'. "
                    "Allowed types: image/png, image/jpeg, image/webp."
                ),
            )

        data = await file.read()
        if len(data) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded image file is empty.",
            )
        if len(data) > cfg.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Uploaded file exceeds maximum allowed size of "
                    f"{cfg.max_upload_bytes} bytes."
                ),
            )

        image_hash = compute_image_sha256(data)
        cache_key = build_cache_key(image_hash, resolved_mode)
        job_id = str(uuid.uuid4())
        ir_cache = _get_cache()
        job_queue = _get_queue()

        cached_doc = await ir_cache.get(cache_key)
        if cached_doc is not None:
            record = await job_queue.enqueue_job(
                job_id=job_id,
                image_hash=image_hash,
                content_type=content_type,
                image_size=len(data),
                cached_result=cached_doc,
                mode=resolved_mode,
            )
            response.status_code = status.HTTP_200_OK
            return JobCreateResponse(
                job_id=record.job_id,
                status=JobStatus.COMPLETED,
                cached=True,
                image_hash=image_hash,
                mode=resolved_mode,
                result=cached_doc,
            )

        record = await job_queue.enqueue_job(
            job_id=job_id,
            image_hash=image_hash,
            content_type=content_type,
            image_size=len(data),
            mode=resolved_mode,
        )
        if cfg.pipeline_mode == "local":
            runner = LocalPipelineRunner(
                queue=job_queue,
                cache=ir_cache,
                cache_ttl_seconds=cfg.cache_ttl_seconds,
                pipeline=pipeline,
            )
            background_tasks.add_task(
                runner.run, job_id, data, image_hash, resolved_mode
            )

        response.status_code = status.HTTP_202_ACCEPTED
        return JobCreateResponse(
            job_id=record.job_id,
            status=record.status,
            cached=False,
            image_hash=image_hash,
            mode=resolved_mode,
            result=None,
        )

    @app.get(
        "/v1/jobs/{job_id}",
        response_model=JobStatusResponse,
        response_model_exclude_none=True,
    )
    async def get_job_status(job_id: str) -> JobStatusResponse:
        job_queue = _get_queue()
        record = await job_queue.get_job(job_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job '{job_id}' not found.",
            )
        return record

    @app.websocket("/v1/jobs/{job_id}/ws")
    async def stream_job_progress(websocket: WebSocket, job_id: str) -> None:
        await websocket.accept()
        job_queue = _get_queue()

        record = await job_queue.get_job(job_id)
        if record is None:
            await websocket.close(code=4404, reason="Job not found")
            return

        try:
            async for event in job_queue.subscribe(job_id):
                await websocket.send_json(
                    event.model_dump(mode="json", exclude_none=True)
                )
                if event.status in TERMINAL_STATUSES:
                    break
        except WebSocketDisconnect:
            return
        finally:
            try:
                await websocket.close()
            except RuntimeError:
                pass

    return app


app = create_app()
