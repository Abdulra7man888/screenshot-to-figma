from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, Optional

from redis.asyncio import Redis

from app.models.ir import DesignDocument
from app.models.jobs import (
    TERMINAL_STATUSES,
    ConversionMode,
    JobStatus,
    JobStatusResponse,
    ProgressEvent,
    utc_now,
)


class JobQueue(ABC):
    @abstractmethod
    async def enqueue_job(
        self,
        job_id: str,
        image_hash: str,
        content_type: str,
        image_size: int,
        cached_result: Optional[DesignDocument] = None,
        mode: ConversionMode = "deterministic",
    ) -> JobStatusResponse:
        """Create and persist a job record; enqueue conversion work on cache miss."""

    @abstractmethod
    async def get_job(self, job_id: str) -> Optional[JobStatusResponse]:
        """Fetch the current status and result (if completed) for a job."""

    @abstractmethod
    async def publish_progress(
        self,
        event: ProgressEvent,
        result: Optional[DesignDocument] = None,
    ) -> None:
        """Update job state and publish a real-time progress event."""

    @abstractmethod
    def subscribe(self, job_id: str) -> AsyncIterator[ProgressEvent]:
        """Stream ProgressEvent updates for job_id until a terminal status."""

    async def close(self) -> None:
        return None


class InMemoryJobQueue(JobQueue):
    def __init__(self) -> None:
        self._jobs: dict[str, JobStatusResponse] = {}
        self._history: dict[str, list[ProgressEvent]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[ProgressEvent]]] = {}
        self.enqueued_messages: list[dict[str, Any]] = []

    async def enqueue_job(
        self,
        job_id: str,
        image_hash: str,
        content_type: str,
        image_size: int,
        cached_result: Optional[DesignDocument] = None,
        mode: ConversionMode = "deterministic",
    ) -> JobStatusResponse:
        now = utc_now()
        if cached_result is not None:
            record = JobStatusResponse(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                progress=100,
                stage="Served from SHA-256 cache",
                cached=True,
                image_hash=image_hash,
                mode=mode,
                result=cached_result,
                created_at=now,
                updated_at=now,
            )
            initial_event = ProgressEvent(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                percent=100,
                stage=record.stage,
                timestamp=now,
            )
        else:
            record = JobStatusResponse(
                job_id=job_id,
                status=JobStatus.QUEUED,
                progress=0,
                stage="Queued for vision pipeline",
                cached=False,
                image_hash=image_hash,
                mode=mode,
                created_at=now,
                updated_at=now,
            )
            initial_event = ProgressEvent(
                job_id=job_id,
                status=JobStatus.QUEUED,
                percent=0,
                stage=record.stage,
                timestamp=now,
            )
            self.enqueued_messages.append(
                {
                    "job_id": job_id,
                    "image_hash": image_hash,
                    "content_type": content_type,
                    "image_size": image_size,
                    "mode": mode,
                }
            )

        self._jobs[job_id] = record
        self._history[job_id] = [initial_event]
        self._subscribers.setdefault(job_id, [])
        return record

    async def get_job(self, job_id: str) -> Optional[JobStatusResponse]:
        return self._jobs.get(job_id)

    async def publish_progress(
        self,
        event: ProgressEvent,
        result: Optional[DesignDocument] = None,
    ) -> None:
        existing = self._jobs.get(event.job_id)
        if existing is not None:
            updated = existing.model_copy(
                update={
                    "status": event.status,
                    "progress": event.percent,
                    "stage": event.stage,
                    "error": event.error,
                    "result": result if result is not None else existing.result,
                    "updated_at": event.timestamp,
                }
            )
            self._jobs[event.job_id] = updated

        self._history.setdefault(event.job_id, []).append(event)
        for subscriber_queue in list(self._subscribers.get(event.job_id, [])):
            await subscriber_queue.put(event)

    async def subscribe(self, job_id: str) -> AsyncIterator[ProgressEvent]:
        subscriber_queue: asyncio.Queue[ProgressEvent] = asyncio.Queue()
        self._subscribers.setdefault(job_id, []).append(subscriber_queue)

        try:
            # Replay history captured prior to subscription
            history = list(self._history.get(job_id, []))
            last_status: Optional[JobStatus] = None
            for event in history:
                yield event
                last_status = event.status
                if event.status in TERMINAL_STATUSES:
                    return

            if last_status in TERMINAL_STATUSES:
                return

            while True:
                event = await subscriber_queue.get()
                yield event
                if event.status in TERMINAL_STATUSES:
                    return
        finally:
            subs = self._subscribers.get(job_id)
            if subs and subscriber_queue in subs:
                subs.remove(subscriber_queue)


class RedisStreamsJobQueue(JobQueue):
    CONVERSION_STREAM = "jobs:conversion"
    STATE_PREFIX = "jobs:state:"
    EVENTS_PREFIX = "jobs:events:"

    def __init__(self, redis_client: Redis, state_ttl_seconds: int = 86400) -> None:
        self._redis = redis_client
        self._state_ttl = state_ttl_seconds

    def _state_key(self, job_id: str) -> str:
        return f"{self.STATE_PREFIX}{job_id}"

    def _events_stream(self, job_id: str) -> str:
        return f"{self.EVENTS_PREFIX}{job_id}"

    async def enqueue_job(
        self,
        job_id: str,
        image_hash: str,
        content_type: str,
        image_size: int,
        cached_result: Optional[DesignDocument] = None,
        mode: ConversionMode = "deterministic",
    ) -> JobStatusResponse:
        now = utc_now()
        if cached_result is not None:
            record = JobStatusResponse(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                progress=100,
                stage="Served from SHA-256 cache",
                cached=True,
                image_hash=image_hash,
                mode=mode,
                result=cached_result,
                created_at=now,
                updated_at=now,
            )
            initial_event = ProgressEvent(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                percent=100,
                stage=record.stage,
                timestamp=now,
            )
        else:
            record = JobStatusResponse(
                job_id=job_id,
                status=JobStatus.QUEUED,
                progress=0,
                stage="Queued for vision pipeline",
                cached=False,
                image_hash=image_hash,
                mode=mode,
                created_at=now,
                updated_at=now,
            )
            initial_event = ProgressEvent(
                job_id=job_id,
                status=JobStatus.QUEUED,
                percent=0,
                stage=record.stage,
                timestamp=now,
            )
            await self._redis.xadd(
                self.CONVERSION_STREAM,
                {
                    "job_id": job_id,
                    "image_hash": image_hash,
                    "content_type": content_type,
                    "image_size": str(image_size),
                    "mode": mode,
                },
            )

        await self._redis.setex(
            self._state_key(job_id),
            self._state_ttl,
            record.model_dump_json(exclude_none=True),
        )
        await self._redis.xadd(
            self._events_stream(job_id),
            {"payload": initial_event.model_dump_json(exclude_none=True)},
        )
        await self._redis.expire(self._events_stream(job_id), self._state_ttl)
        return record

    async def get_job(self, job_id: str) -> Optional[JobStatusResponse]:
        raw = await self._redis.get(self._state_key(job_id))
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return JobStatusResponse.model_validate_json(raw)

    async def publish_progress(
        self,
        event: ProgressEvent,
        result: Optional[DesignDocument] = None,
    ) -> None:
        existing = await self.get_job(event.job_id)
        if existing is not None:
            updated = existing.model_copy(
                update={
                    "status": event.status,
                    "progress": event.percent,
                    "stage": event.stage,
                    "error": event.error,
                    "result": result if result is not None else existing.result,
                    "updated_at": event.timestamp,
                }
            )
            await self._redis.setex(
                self._state_key(event.job_id),
                self._state_ttl,
                updated.model_dump_json(exclude_none=True),
            )

        await self._redis.xadd(
            self._events_stream(event.job_id),
            {"payload": event.model_dump_json(exclude_none=True)},
        )

    async def subscribe(self, job_id: str) -> AsyncIterator[ProgressEvent]:
        stream_key = self._events_stream(job_id)
        last_id = "0-0"

        while True:
            entries = await self._redis.xread(
                {stream_key: last_id},
                block=5000,
                count=20,
            )
            if not entries:
                continue

            for _stream, messages in entries:
                for msg_id, fields in messages:
                    last_id = (
                        msg_id.decode("utf-8")
                        if isinstance(msg_id, bytes)
                        else str(msg_id)
                    )
                    raw_payload = fields.get(b"payload") or fields.get("payload")
                    if raw_payload is None:
                        continue
                    if isinstance(raw_payload, bytes):
                        raw_payload = raw_payload.decode("utf-8")
                    event = ProgressEvent.model_validate_json(raw_payload)
                    yield event
                    if event.status in TERMINAL_STATUSES:
                        return

    async def close(self) -> None:
        await self._redis.aclose()
