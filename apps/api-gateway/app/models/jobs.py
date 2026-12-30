from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.models.ir import DesignDocument

ConversionMode = Literal["deterministic", "hybrid"]
VALID_CONVERSION_MODES: frozenset[str] = frozenset({"deterministic", "hybrid"})


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


TERMINAL_STATUSES: frozenset[JobStatus] = frozenset(
    {JobStatus.COMPLETED, JobStatus.FAILED}
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ProgressEvent(BaseModel):
    job_id: str
    status: JobStatus
    percent: int = Field(ge=0, le=100)
    stage: str
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=utc_now)


class JobCreateResponse(BaseModel):
    job_id: str
    status: JobStatus
    cached: bool
    image_hash: str
    mode: ConversionMode = "deterministic"
    result: Optional[DesignDocument] = None


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    progress: int = Field(ge=0, le=100)
    stage: str
    cached: bool = False
    image_hash: str
    mode: ConversionMode = "deterministic"
    result: Optional[DesignDocument] = None
    error: Optional[str] = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
