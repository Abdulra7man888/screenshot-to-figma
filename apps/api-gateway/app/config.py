from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SNAPFIGMA_",
        env_file=".env",
        extra="ignore",
    )

    redis_url: str = Field(default="redis://localhost:6379/0")
    s3_endpoint_url: str = Field(default="http://localhost:9000")
    s3_bucket: str = Field(default="screenshots")
    s3_access_key: str = Field(default="admin")
    s3_secret_key: str = Field(default="password123")
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    max_upload_bytes: int = Field(default=15 * 1024 * 1024, gt=0)
    cache_ttl_seconds: int = Field(default=86400, gt=0)
    use_in_memory_backends: bool = Field(default=False)
    pipeline_mode: Literal["local", "distributed"] = Field(
        default="local",
        validation_alias=AliasChoices("PIPELINE_MODE", "SNAPFIGMA_PIPELINE_MODE"),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
