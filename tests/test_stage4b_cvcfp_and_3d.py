"""Stage 4B local CPU unit tests: CVC-FP SVG parser and deterministic 2D->3D OBJ exporter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai_engine.data.cvcfp_parser import find_cvcfp_pairs, parse_cvcfp_svg
from ai_engine.mesh3d import export_plan_graph_to_obj, render_isometric_3d_preview
from ai_engine.schemas import JunctionNode, OpeningElement, PlanGraph, WallEdge
from ai_engine.topology import extract_rooms_from_walls, validate_topology


def test_cvcfp_svg_parser_fixture(tmp_path: Path) -> None:
    svg_text = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" version="1.1">
<width>400</width>
<height>400</height>
<polygon class="Room" points="50,50 350,50 350,350 50,350" />
<polygon class="Wall" points="45,45 355,45 355,55 45,55" />
<polygon class="Wall" points="45,345 355,345 355,355 45,355" />
<polygon class="Wall" points="45,45 55,45 55,355 45,355" />
<polygon class="Wall" points="345,45 355,45 355,355 345,355" />
<polygon class="Door" points="180,345 220,345 220,355 180,355" />
<polygon class="Window" points="140,45 210,45 210,55 140,55" />
</svg>
"""
    svg_path = tmp_path / "10_gt_9.svg"
    svg_path.write_text(svg_text, encoding="utf-8")
    (tmp_path / "10.png").write_bytes(b"fake_png")

    pairs = find_cvcfp_pairs(tmp_path)
    assert len(pairs) == 1
    assert pairs[0][2] == "cvcfp_set_numeric"

    sample = parse_cvcfp_svg(svg_path, target_size=512, extract_graph=True)
    assert sample.semantic_mask.shape == (512, 512)
    assert {0, 1, 2, 3, 4}.issubset(set(np.unique(sample.semantic_mask).tolist()))
    assert sample.plan_graph is not None
    assert len(sample.plan_graph.rooms) == 1
    assert len(sample.plan_graph.openings) == 2
    topo = validate_topology(sample.plan_graph)
    assert topo.topological_validity_rate >= 0.9


def test_real_downloaded_cvcfp_if_present() -> None:
    raw_dir = Path("data/raw/cvc_fp")
    if not raw_dir.is_dir():
        pytest.skip("Optional local CVC-FP archive not present")
    pairs = find_cvcfp_pairs(raw_dir)
    assert len(pairs) >= 100
    # Parse first real CVC-FP sample end-to-end
    _, svg_p, _ = pairs[0]
    sample = parse_cvcfp_svg(svg_p, target_size=512, extract_graph=True)
    assert sample.semantic_mask.shape == (512, 512)
    assert sample.plan_graph is not None
    assert len(sample.plan_graph.walls) >= 4


def test_deterministic_2d_to_3d_obj_and_isometric_preview(tmp_path: Path) -> None:
    nodes = [
        JunctionNode(id="n0", x=80, y=80),
        JunctionNode(id="n1", x=420, y=80),
        JunctionNode(id="n2", x=420, y=380),
        JunctionNode(id="n3", x=80, y=380),
    ]
    walls = [
        WallEdge(id="w0", source="n0", target="n1", thickness=8.0),
        WallEdge(id="w1", source="n1", target="n2", thickness=8.0),
        WallEdge(id="w2", source="n2", target="n3", thickness=8.0),
        WallEdge(id="w3", source="n3", target="n0", thickness=8.0),
    ]
    openings = [
        OpeningElement(id="d0", kind="door", x=250, y=380, width=40, height=8, angle_deg=0.0, host_wall_id="w2"),
        OpeningElement(id="win0", kind="window", x=250, y=80, width=60, height=8, angle_deg=0.0, host_wall_id="w0"),
    ]
    plan = PlanGraph(image_id="room_3d_test", width=512, height=512, nodes=nodes, walls=walls, openings=openings)
    plan = plan.model_copy(update={"rooms": extract_rooms_from_walls(plan)})

    obj_path = tmp_path / "model.obj"
    stats = export_plan_graph_to_obj(plan, obj_path)
    assert obj_path.is_file()
    assert stats["num_vertices"] == (1 + 4 + 2) * 8  # 1 floor + 4 walls + 2 openings
    assert stats["num_faces"] == (1 + 4 + 2) * 12
    obj_text = obj_path.read_text(encoding="utf-8")
    assert "g walls" in obj_text and "g doors" in obj_text and "g windows" in obj_text

    preview_path = render_isometric_3d_preview(plan, tmp_path / "preview_3d.png")
    assert preview_path.is_file()
    assert preview_path.stat().st_size > 5000
