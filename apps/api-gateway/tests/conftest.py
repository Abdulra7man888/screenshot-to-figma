from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.models.ir import DesignDocument
from app.services.cache import InMemoryIRCache
from app.services.queue import InMemoryJobQueue


@pytest.fixture
def sample_ir_dict() -> dict:
    return {
        "version": "1.0",
        "canvas": {
            "width": 1440,
            "height": 900,
            "backgroundColor": "#F8FAFC",
        },
        "assets": {
            "avatar-1": {
                "type": "IMAGE",
                "uri": "https://cdn.example.com/avatar.png",
                "mimeType": "image/png",
                "width": 256,
                "height": 256,
            }
        },
        "root": {
            "id": "root-frame",
            "name": "Page",
            "type": "FRAME",
            "bounds": {"x": 0, "y": 0, "width": 1440, "height": 900},
            "layoutMode": "VERTICAL",
            "primaryAxisAlignItems": "MIN",
            "counterAxisAlignItems": "CENTER",
            "itemSpacing": 24,
            "padding": {"top": 32, "right": 48, "bottom": 32, "left": 48},
            "fills": [{"type": "SOLID", "color": "#F8FAFC"}],
            "children": [
                {
                    "id": "card",
                    "name": "Card",
                    "type": "FRAME",
                    "bounds": {"x": 48, "y": 32, "width": 640, "height": 96},
                    "layoutMode": "HORIZONTAL",
                    "primaryAxisAlignItems": "SPACE_BETWEEN",
                    "counterAxisAlignItems": "CENTER",
                    "itemSpacing": 16,
                    "cornerRadius": 12,
                    "fills": [{"type": "SOLID", "color": "#FFFFFF"}],
                    "strokes": [{"color": "#E2E8F0", "weight": 1}],
                    "effects": [
                        {
                            "type": "DROP_SHADOW",
                            "color": "rgba(15, 23, 42, 0.08)",
                            "offset": {"x": 0, "y": 2},
                            "radius": 8,
                        }
                    ],
                    "children": [
                        {
                            "id": "avatar",
                            "name": "Avatar",
                            "type": "IMAGE",
                            "bounds": {"x": 0, "y": 0, "width": 64, "height": 64},
                            "assetId": "avatar-1",
                            "cropBox": {"x": 0, "y": 0, "width": 256, "height": 256},
                            "scaleMode": "CROP",
                            "cornerRadius": 32,
                        },
                        {
                            "id": "title",
                            "name": "Title",
                            "type": "TEXT",
                            "bounds": {"x": 80, "y": 0, "width": 300, "height": 28},
                            "characters": "Jane Doe",
                            "fontFamily": "Inter",
                            "fontStyle": "SemiBold",
                            "fontWeight": 600,
                            "fontSize": 20,
                            "lineHeight": {"unit": "AUTO"},
                            "color": "#0F172A",
                        },
                        {
                            "id": "icon",
                            "name": "Chevron",
                            "type": "VECTOR",
                            "bounds": {"x": 596, "y": 36, "width": 24, "height": 24},
                            "iconLibrary": "lucide",
                            "iconName": "chevron-right",
                            "svgPath": "M9 18l6-6-6-6",
                            "color": "#94A3B8",
                        },
                    ],
                }
            ],
        },
    }


@pytest.fixture
def sample_ir_document(sample_ir_dict: dict) -> DesignDocument:
    return DesignDocument.model_validate(sample_ir_dict)


@pytest.fixture
def memory_cache() -> InMemoryIRCache:
    return InMemoryIRCache()


@pytest.fixture
def memory_queue() -> InMemoryJobQueue:
    return InMemoryJobQueue()


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        max_upload_bytes=1024,
        use_in_memory_backends=True,
        pipeline_mode="distributed",
    )


@pytest.fixture
def test_app(
    test_settings: Settings,
    memory_cache: InMemoryIRCache,
    memory_queue: InMemoryJobQueue,
):
    return create_app(
        settings=test_settings,
        cache=memory_cache,
        queue=memory_queue,
    )


@pytest.fixture
async def async_client(test_app) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        yield client
