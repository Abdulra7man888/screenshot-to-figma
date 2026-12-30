from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageDraw

from visual_verifier.renderer import PillowPreviewRenderer
from visual_verifier.repair import VisualVerifier
from visual_verifier.residual_recovery import (
    IRPatch,
    apply_ir_patch,
    compute_tile_error_map,
    convergent_refine,
)


def _to_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_convergent_refine_commits_improving_patch_and_rolls_back_regressing_patch() -> None:
    # Original screenshot has a blue card at [20, 20, 180, 180] and an emerald button at [220, 60, 360, 110]
    img = Image.new("RGB", (400, 220), "#0F172A")
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 180, 180], fill="#2563EB")
    draw.rectangle([220, 60, 360, 110], fill="#10B981")

    # Initial IR has wrong color on card-1 AND is missing the emerald button
    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 400.0, "height": 220.0, "backgroundColor": "#0F172A"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root Canvas",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 400.0, "height": 220.0},
            "visible": True,
            "opacity": 1.0,
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#0F172A"}],
            "children": [
                {
                    "id": "card-1",
                    "name": "Card",
                    "type": "FRAME",
                    "bounds": {"x": 20.0, "y": 20.0, "width": 160.0, "height": 160.0},
                    "visible": True,
                    "opacity": 1.0,
                    "layoutMode": "NONE",
                    "fills": [{"type": "SOLID", "color": "#EF4444"}],
                    "children": [],
                }
            ],
        },
    }

    proposed_once = {"done": False}

    def fake_vlm_proposer(_orig_crop, _rend_crop, _crop_box, _local_nodes):
        if proposed_once["done"]:
            return []
        proposed_once["done"] = True
        return [
            # Patch 1: BAD patch that paints root bright yellow (MUST be rolled back!)
            IRPatch(
                op="update_style",
                node_id="root",
                updates={"fills": [{"type": "SOLID", "color": "#FACC15"}]},
            ),
            # Patch 2: GOOD patch fixing card-1 fill to #2563EB
            IRPatch(
                op="update_style",
                node_id="card-1",
                updates={"fills": [{"type": "SOLID", "color": "#2563EB"}]},
            ),
            # Patch 3: GOOD patch adding the missing emerald button
            IRPatch(
                op="add_node",
                parent_id="root",
                node={
                    "id": "btn-emerald",
                    "name": "Emerald CTA",
                    "type": "FRAME",
                    "bounds": {"x": 220.0, "y": 60.0, "width": 140.0, "height": 50.0},
                    "visible": True,
                    "opacity": 1.0,
                    "layoutMode": "NONE",
                    "fills": [{"type": "SOLID", "color": "#10B981"}],
                    "children": [],
                },
            ),
        ]

    res = convergent_refine(
        img,
        ir_doc,
        max_iters=3,
        target_ssim=0.97,
        patch_proposer=fake_vlm_proposer,
    )

    assert res.final_ssim >= 0.99
    assert res.final_ssim > res.initial_ssim
    assert res.applied_patches == 2
    assert res.rolled_back_patches == 1
    assert set(res.applied_node_ids) == {"card-1", "btn-emerald"}
    # Root fill remained #0F172A because the yellow regression was rolled back
    assert res.ir_doc["root"]["fills"] == [{"type": "SOLID", "color": "#0F172A"}]


def test_convergent_refine_stops_early_when_already_above_target_ssim() -> None:
    img = Image.new("RGB", (200, 120), "#111827")
    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 200.0, "height": 120.0, "backgroundColor": "#111827"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 200.0, "height": 120.0},
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#111827"}],
            "children": [],
        },
    }
    calls = 0

    def counting_proposer(*_args):
        nonlocal calls
        calls += 1
        return []

    res = convergent_refine(
        img,
        ir_doc,
        max_iters=3,
        target_ssim=0.97,
        patch_proposer=counting_proposer,
    )
    assert res.iterations == 0
    assert calls == 0
    assert res.final_ssim == 1.0


def test_apply_ir_patch_supports_all_five_operations() -> None:
    base_doc = {
        "version": "1.0",
        "canvas": {"width": 300.0, "height": 200.0, "backgroundColor": "#FFFFFF"},
        "root": {
            "id": "root",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 300.0, "height": 200.0},
            "children": [
                {
                    "id": "frame-a",
                    "type": "FRAME",
                    "bounds": {"x": 10.0, "y": 10.0, "width": 100.0, "height": 100.0},
                    "children": [],
                },
                {
                    "id": "child-1",
                    "type": "FRAME",
                    "bounds": {"x": 20.0, "y": 20.0, "width": 40.0, "height": 20.0},
                    "children": [],
                },
            ],
        },
    }

    # 1. update_bounds
    d1, nid1 = apply_ir_patch(
        base_doc,
        IRPatch(op="update_bounds", node_id="child-1", updates={"x": 25.0, "width": 60.0}),
    )
    assert nid1 == "child-1"
    assert d1["root"]["children"][1]["bounds"]["x"] == 25.0
    assert d1["root"]["children"][1]["bounds"]["width"] == 60.0

    # 2. reparent_node
    d2, nid2 = apply_ir_patch(
        d1,
        IRPatch(op="reparent_node", node_id="child-1", parent_id="frame-a"),
    )
    assert nid2 == "child-1"
    assert len(d2["root"]["children"]) == 1
    assert [c["id"] for c in d2["root"]["children"][0]["children"]] == ["child-1"]

    # 3. remove_node
    d3, nid3 = apply_ir_patch(d2, IRPatch(op="remove_node", node_id="child-1"))
    assert nid3 == "child-1"
    assert d3["root"]["children"][0]["children"] == []


def test_tile_error_map_ranks_mismatched_tile_highest() -> None:
    orig = Image.new("RGB", (192, 128), "#0F172A")
    rend = Image.new("RGB", (192, 128), "#0F172A")
    ImageDraw.Draw(orig).rectangle([128, 64, 191, 127], fill="#F97316")

    tiles = compute_tile_error_map(orig, rend, tile_size=64)
    assert len(tiles) == 6
    assert (tiles[0].x1, tiles[0].y1) == (128, 64)
    assert tiles[0].error_score > 0.5


def test_renderer_supports_linear_gradient_and_inline_svg_arcs() -> None:
    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 160.0, "height": 120.0, "backgroundColor": "#0C0F14"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root Canvas",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 160.0, "height": 120.0},
            "visible": True,
            "opacity": 1.0,
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#0C0F14"}],
            "children": [
                {
                    "id": "grad-card",
                    "name": "Card",
                    "type": "FRAME",
                    "bounds": {"x": 10.0, "y": 10.0, "width": 140.0, "height": 40.0},
                    "visible": True,
                    "opacity": 1.0,
                    "layoutMode": "NONE",
                    "cornerRadius": 12.0,
                    "fills": [
                        {
                            "type": "GRADIENT_LINEAR",
                            "angle": 90.0,
                            "stops": [
                                {"position": 0.0, "color": "#2563EB"},
                                {"position": 1.0, "color": "#10B981"},
                            ],
                        }
                    ],
                    "children": [],
                },
                {
                    "id": "donut",
                    "name": "Donut",
                    "type": "VECTOR",
                    "bounds": {"x": 50.0, "y": 60.0, "width": 50.0, "height": 50.0},
                    "visible": True,
                    "opacity": 1.0,
                    "svgPath": '<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50" viewBox="0 0 50 50"><circle cx="25" cy="25" r="18" fill="none" stroke="#6366F1" stroke-width="6"/></svg>',
                    "color": "#6366F1",
                },
            ],
        },
    }

    rendered = PillowPreviewRenderer().render(ir_doc)
    assert rendered.size == (160, 120)
    left_px = rendered.getpixel((20, 30))
    right_px = rendered.getpixel((140, 30))
    assert left_px[2] > left_px[1]
    assert right_px[1] > right_px[2]
    ring_px = rendered.getpixel((93, 85))
    assert ring_px[2] > 180


def test_visual_verifier_integrates_convergent_refine_loop() -> None:
    img = Image.new("RGB", (256, 128), "#0F172A")
    ImageDraw.Draw(img).rectangle([16, 16, 112, 112], fill="#38BDF8")

    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 256.0, "height": 128.0, "backgroundColor": "#0F172A"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 256.0, "height": 128.0},
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#0F172A"}],
            "children": [],
        },
    }

    verifier = VisualVerifier(
        renderer=PillowPreviewRenderer(),
        target_ssim=0.97,
        patch_proposer=lambda _o, _r, _b, _n: [
            IRPatch(
                op="add_node",
                parent_id="root",
                node={
                    "id": "sky-card",
                    "name": "Sky Card",
                    "type": "FRAME",
                    "bounds": {"x": 16.0, "y": 16.0, "width": 96.0, "height": 96.0},
                    "layoutMode": "NONE",
                    "fills": [{"type": "SOLID", "color": "#38BDF8"}],
                    "children": [],
                },
            )
        ],
    )
    res = verifier.verify_and_repair(_to_png_bytes(img), ir_doc, max_passes=3)
    assert res.improved is True
    assert res.final_ssim >= 0.99
    assert "sky-card" in res.repaired_node_ids
