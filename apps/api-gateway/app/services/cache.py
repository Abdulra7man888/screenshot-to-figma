from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from typing import Optional

from redis.asyncio import Redis

from app.models.ir import DesignDocument


def compute_image_sha256(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()


def build_cache_key(image_hash: str, mode: str = "deterministic") -> str:
    """
    Build a mode-scoped cache key so toggling between `deterministic` (No AI)
    and `hybrid` (Math + AI) never serves stale cached output from the other
    mode, while preserving raw `image_hash` keys for the default mode.
    """
    norm = str(mode or "deterministic").strip().lower()
    if norm == "deterministic":
        return image_hash
    return f"{norm}:{image_hash}"


class IRCache(ABC):
    @abstractmethod
    async def get(self, image_hash: str) -> Optional[DesignDocument]:
        """Return cached DesignDocument for the given SHA-256 image hash, or None."""

    @abstractmethod
    async def set(
        self,
        image_hash: str,
        document: DesignDocument,
        ttl_seconds: int = 86400,
    ) -> None:
        """Store a DesignDocument keyed by SHA-256 image hash with TTL."""

    async def close(self) -> None:
        return None


class InMemoryIRCache(IRCache):
    def __init__(self) -> None:
        self._store: dict[str, tuple[str, float]] = {}

    async def get(self, image_hash: str) -> Optional[DesignDocument]:
        entry = self._store.get(image_hash)
        if entry is None:
            return None
        payload, expires_at = entry
        if time.monotonic() >= expires_at:
            self._store.pop(image_hash, None)
            return None
        return DesignDocument.model_validate_json(payload)

    async def set(
        self,
        image_hash: str,
        document: DesignDocument,
        ttl_seconds: int = 86400,
    ) -> None:
        expires_at = time.monotonic() + ttl_seconds
        self._store[image_hash] = (
            document.model_dump_json(exclude_none=True),
            expires_at,
        )


class RedisIRCache(IRCache):
    KEY_PREFIX = "ir:v1:"

    def __init__(self, redis_client: Redis) -> None:
        self._redis = redis_client

    def _key(self, image_hash: str) -> str:
        return f"{self.KEY_PREFIX}{image_hash}"

    async def get(self, image_hash: str) -> Optional[DesignDocument]:
        raw = await self._redis.get(self._key(image_hash))
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return DesignDocument.model_validate_json(raw)

    async def set(
        self,
        image_hash: str,
        document: DesignDocument,
        ttl_seconds: int = 86400,
    ) -> None:
        await self._redis.setex(
            self._key(image_hash),
            ttl_seconds,
            document.model_dump_json(exclude_none=True),
        )

    async def close(self) -> None:
        await self._redis.aclose()
