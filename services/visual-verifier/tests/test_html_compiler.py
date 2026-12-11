from __future__ import annotations

from visual_verifier.html_compiler import compile_ir_to_html


def test_html_compiler_emits_flexbox_for_nested_auto_layout_ir() -> None:
    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 800, "height": 400, "backgroundColor": "#F8FAFC"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Page",
            "type": "FRAME",
            "bounds": {"x": 0, "y": 0, "width": 800, "height": 400},
            "layoutMode": "VERTICAL",
            "primaryAxisAlignItems": "MIN",
            "counterAxisAlignItems": "CENTER",
            "itemSpacing": 16,
            "padding": {"top": 24, "right": 24, "bottom": 24, "left": 24},
            "fills": [{"type": "SOLID", "color": "#F8FAFC"}],
            "children": [
                {
                    "id": "navbar",
                    "name": "Navbar",
                    "type": "FRAME",
                    "bounds": {"x": 24, "y": 24, "width": 752, "height": 56},
                    "layoutMode": "HORIZONTAL",
                    "primaryAxisAlignItems": "SPACE_BETWEEN",
                    "counterAxisAlignItems": "CENTER",
                    "fills": [{"type": "SOLID", "color": "#FFFFFF"}],
                    "children": [
                        {
                            "id": "brand",
                            "name": "Brand",
                            "type": "TEXT",
                            "bounds": {"x": 16, "y": 14, "width": 140, "height": 28},
                            "characters": "SnapFigma",
                            "fontFamily": "Inter",
                            "fontWeight": 600,
                            "fontSize": 18,
                            "lineHeight": {"unit": "AUTO"},
                            "color": "#0F172A",
                        },
                        {
                            "id": "icon-1",
                            "name": "Search",
                            "type": "VECTOR",
                            "bounds": {"x": 700, "y": 16, "width": 24, "height": 24},
                            "iconLibrary": "lucide",
                            "iconName": "search",
                            "color": "#64748B",
                        },
                    ],
                }
            ],
        },
    }

    html = compile_ir_to_html(ir_doc)
    assert "<!DOCTYPE html>" in html
    assert "display: flex" in html
    assert "flex-direction: column" in html
    assert "flex-direction: row" in html
    assert "justify-content: space-between" in html
    assert "gap: 16px" in html
    assert "padding: 24px 24px 24px 24px" in html
    assert "line-height: normal" in html
    assert "SnapFigma" in html
    assert 'data-icon="lucide:search"' in html
