from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from app.models.ir import (
    Color,
    DesignDocument,
    FrameNode,
    IRNode,
    LineHeight,
    TextNode,
    VectorNode,
)

color_adapter = TypeAdapter(Color)
line_height_adapter = TypeAdapter(LineHeight)
ir_node_adapter = TypeAdapter(IRNode)


def test_valid_nested_design_document(sample_ir_dict: dict) -> None:
    doc = DesignDocument.model_validate(sample_ir_dict)
    assert doc.version == "1.0"
    assert isinstance(doc.root, FrameNode)
    assert len(doc.root.children) == 1
    card = doc.root.children[0]
    assert isinstance(card, FrameNode)
    assert len(card.children) == 3


def test_color_parity_with_ts_schema() -> None:
    for valid in [
        "#fff",
        "#1a2b3c",
        "#1a2b3c80",
        "rgb(255, 128, 0)",
        "rgba(0, 128, 255, 0.75)",
        {"r": 0.2, "g": 0.4, "b": 0.6},
    ]:
        color_adapter.validate_python(valid)

    for invalid in [
        "red",
        "#12345",
        "#GGGGGG",
        "rgba(256, 0, 0, 1)",
        "rgba(0, 0, 0, 1.5)",
        "rgb(0, 0, 0, 0.5)",
        {"r": 1.2, "g": 0, "b": 0, "a": 1},
    ]:
        with pytest.raises(ValidationError):
            color_adapter.validate_python(invalid)


def test_line_height_auto_without_value_and_sized_requires_value() -> None:
    assert line_height_adapter.validate_python({"unit": "AUTO"}).unit == "AUTO"
    assert line_height_adapter.validate_python(24) == 24
    assert (
        line_height_adapter.validate_python({"value": 28, "unit": "PIXELS"}).value
        == 28
    )
    assert (
        line_height_adapter.validate_python({"value": 150, "unit": "PERCENT"}).unit
        == "PERCENT"
    )

    for invalid in [
        {"unit": "PIXELS"},
        {"unit": "PERCENT"},
        {"value": 0, "unit": "PIXELS"},
        -12,
    ]:
        with pytest.raises(ValidationError):
            line_height_adapter.validate_python(invalid)

    node = TextNode.model_validate(
        {
            "id": "t-auto",
            "name": "Auto Text",
            "type": "TEXT",
            "bounds": {"x": 0, "y": 0, "width": 100, "height": 20},
            "characters": "Hello",
            "fontFamily": "Inter",
            "fontSize": 16,
            "lineHeight": {"unit": "AUTO"},
        }
    )
    assert node.lineHeight is not None


def test_vector_node_source_validation() -> None:
    base = {
        "id": "v1",
        "name": "Icon",
        "type": "VECTOR",
        "bounds": {"x": 0, "y": 0, "width": 24, "height": 24},
    }

    assert VectorNode.model_validate({**base, "svgPath": "M0 0L24 24"}).svgPath
    assert (
        VectorNode.model_validate(
            {**base, "iconLibrary": "lucide", "iconName": "home"}
        ).iconName
        == "home"
    )

    for invalid in [
        base,
        {**base, "iconLibrary": "lucide"},
        {**base, "iconName": "home"},
        {**base, "svgPath": ""},
    ]:
        with pytest.raises(ValidationError):
            VectorNode.model_validate(invalid)
        with pytest.raises(ValidationError):
            ir_node_adapter.validate_python(invalid)


def test_rejects_invalid_version_and_non_frame_root(sample_ir_dict: dict) -> None:
    bad_version = {**sample_ir_dict, "version": "2.0"}
    with pytest.raises(ValidationError):
        DesignDocument.model_validate(bad_version)

    non_frame_root = {
        **sample_ir_dict,
        "root": {
            "id": "t1",
            "name": "Text Root",
            "type": "TEXT",
            "bounds": {"x": 0, "y": 0, "width": 100, "height": 20},
            "characters": "Oops",
            "fontFamily": "Inter",
            "fontSize": 16,
        },
    }
    with pytest.raises(ValidationError):
        DesignDocument.model_validate(non_frame_root)
