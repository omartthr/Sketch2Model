"""Stage 1 local CPU unit and integration tests for Sketch2Model core engine."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_engine.data.cubicasa_parser import CLASS_NAMES, parse_cubicasa_svg
from ai_engine.metrics import (
    ResourceMonitor,
    compute_correction_efficiency,
    compute_forgetting_rate,
    compute_graph_metrics,
    compute_learning_gain,
    compute_segmentation_metrics,
)
from ai_engine.preprocessing import preprocess_floorplan_array, preprocess_floorplan_image
from ai_engine.schemas import (
    JunctionNode,
    OpeningElement,
    PlanGraph,
    PreprocessConfig,
    WallEdge,
)
from ai_engine.topology import (
    assign_openings_to_walls,
    compute_element_topology_impact,
    extract_rooms_from_walls,
    validate_topology,
)
from ai_engine.vectorizer import VectorizeConfig, merge_collinear_walls, vectorize_masks
from ai_engine.visualize import render_plan_overlay


def _make_clean_two_room_graph() -> PlanGraph:
    """Create a valid 2-room floor plan (shared central wall, 1 door, 1 window)."""
    nodes = [
        JunctionNode(id="n0", x=60, y=60, kind="corner"),
        JunctionNode(id="n1", x=240, y=60, kind="t_junction"),
        JunctionNode(id="n2", x=420, y=60, kind="corner"),
        JunctionNode(id="n3", x=60, y=300, kind="corner"),
        JunctionNode(id="n4", x=240, y=300, kind="t_junction"),
        JunctionNode(id="n5", x=420, y=300, kind="corner"),
    ]
    walls = [
        WallEdge(id="w0", source="n0", target="n1"),
        WallEdge(id="w1", source="n1", target="n2"),
        WallEdge(id="w2", source="n0", target="n3"),
        WallEdge(id="w3", source="n1", target="n4"),
        WallEdge(id="w4", source="n2", target="n5"),
        WallEdge(id="w5", source="n3", target="n4"),
        WallEdge(id="w6", source="n4", target="n5"),
    ]
    openings = [
        OpeningElement(id="door_0", kind="door", x=240, y=180, width=36, height=8, host_wall_id="w3"),
        OpeningElement(id="window_0", kind="window", x=150, y=60, width=48, height=8, host_wall_id="w0"),
    ]
    plan = PlanGraph(image_id="clean_2room", width=512, height=512, nodes=nodes, walls=walls, openings=openings)
    rooms = extract_rooms_from_walls(plan)
    return plan.model_copy(update={"rooms": rooms})


def test_plan_graph_json_roundtrip(tmp_path: Path) -> None:
    plan = _make_clean_two_room_graph()
    out_file = plan.save_json(tmp_path / "plan.json")
    loaded = PlanGraph.load_json(out_file)
    assert loaded.image_id == plan.image_id
    assert len(loaded.nodes) == 6
    assert len(loaded.walls) == 7
    assert len(loaded.rooms) == 2


def test_topology_validator_clean_vs_broken() -> None:
    clean = _make_clean_two_room_graph()
    rep_clean = validate_topology(clean)
    assert rep_clean.num_rooms == 2
    assert rep_clean.dangling_wall_count == 0
    assert rep_clean.unhosted_opening_count == 0
    assert rep_clean.crossing_wall_count == 0
    assert rep_clean.topological_validity_rate == pytest.approx(1.0)

    # Introduce 1 dangling wall + 1 unhosted floating door
    broken_nodes = list(clean.nodes) + [JunctionNode(id="n_dangle", x=480, y=180, kind="endpoint")]
    broken_walls = list(clean.walls) + [WallEdge(id="w_dangle", source="n2", target="n_dangle")]
    broken_openings = list(clean.openings) + [
        OpeningElement(id="door_float", kind="door", x=120, y=180, width=30, height=8, host_wall_id=None)
    ]
    broken = clean.model_copy(
        update={"nodes": broken_nodes, "walls": broken_walls, "openings": broken_openings}
    )
    rep_broken = validate_topology(broken)
    assert rep_broken.dangling_wall_count == 1
    assert rep_broken.unhosted_opening_count == 1
    assert rep_broken.topological_validity_rate < 0.9

    impacts = compute_element_topology_impact(broken, rep_broken)
    assert impacts["w_dangle"] > 0.5
    assert impacts["door_float"] > 0.5
    assert impacts["w0"] == 0.0


def test_topology_detects_crossing_walls() -> None:
    nodes = [
        JunctionNode(id="a", x=50, y=100),
        JunctionNode(id="b", x=250, y=100),
        JunctionNode(id="c", x=150, y=20),
        JunctionNode(id="d", x=150, y=200),
    ]
    walls = [
        WallEdge(id="w_h", source="a", target="b"),
        WallEdge(id="w_v", source="c", target="d"),
    ]
    plan = PlanGraph(image_id="cross", width=300, height=300, nodes=nodes, walls=walls)
    rep = validate_topology(plan)
    assert rep.crossing_wall_count == 2
    assert any(v.kind == "crossing_walls" for v in rep.violations)


def test_preprocessing_shadow_and_deskew(tmp_path: Path) -> None:
    # Create a dark tabletop background with a bright white tilted paper sheet + shadow gradient
    bg = np.full((600, 800, 3), 40, dtype=np.uint8)
    paper_quad = np.array([[140, 80], [670, 110], [640, 520], [110, 490]], dtype=np.int32)
    cv2.fillConvexPoly(bg, paper_quad, (235, 235, 235))
    # Draw a dark room sketch inside the paper
    cv2.rectangle(bg, (250, 180), (520, 400), (30, 30, 30), thickness=6)
    # Apply linear illumination shadow across the image
    grad = np.linspace(0.65, 1.0, 800, dtype=np.float32)[None, :, None]
    shadowed = np.clip(bg.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    img_path = tmp_path / "sketch_photo.png"
    cv2.imwrite(str(img_path), shadowed)

    canonical, meta = preprocess_floorplan_image(img_path, PreprocessConfig(target_size=512))
    assert canonical.shape == (512, 512, 3)
    assert meta.perspective_corrected is True
    assert meta.illumination_normalized is True

    # Flat digital plan should not falsely deskew
    flat = np.full((400, 600, 3), 255, dtype=np.uint8)
    cv2.rectangle(flat, (50, 50), (550, 350), (0, 0, 0), thickness=5)
    flat_out, flat_meta = preprocess_floorplan_array(flat, PreprocessConfig(target_size=512))
    assert flat_out.shape == (512, 512, 3)
    assert flat_meta.perspective_corrected is False
    assert flat_meta.pad_top > 0


def test_vectorize_masks_recovers_two_rooms_and_openings() -> None:
    wall_mask = np.zeros((512, 512), dtype=np.uint8)
    # Outer rectangle + inner divider wall (thickness 8px)
    cv2.rectangle(wall_mask, (80, 80), (430, 360), color=1, thickness=8)
    cv2.line(wall_mask, (255, 80), (255, 360), color=1, thickness=8)

    door_mask = np.zeros((512, 512), dtype=np.uint8)
    cv2.rectangle(door_mask, (249, 200), (261, 240), color=1, thickness=-1)

    window_mask = np.zeros((512, 512), dtype=np.uint8)
    cv2.rectangle(window_mask, (130, 74), (190, 86), color=1, thickness=-1)

    plan = vectorize_masks(
        wall_mask=wall_mask,
        door_mask=door_mask,
        window_mask=window_mask,
        image_id="synth_mask",
        config=VectorizeConfig(junction_merge_radius_px=10.0),
    )
    report = validate_topology(plan)

    assert len(plan.walls) >= 6
    assert len(plan.rooms) == 2
    assert len(plan.openings) == 2
    assert all(op.host_wall_id is not None for op in plan.openings)
    assert report.topological_validity_rate >= 0.9


def test_merge_collinear_walls_collapses_split_straight_wall() -> None:
    nodes = [
        JunctionNode(id="n0", x=10, y=10),
        JunctionNode(id="n1", x=110, y=12),   # nearly collinear midpoint
        JunctionNode(id="n2", x=210, y=10),   # nearly collinear midpoint
        JunctionNode(id="n3", x=310, y=10),   # real 90-deg corner
        JunctionNode(id="n4", x=310, y=200),
    ]
    walls = [
        WallEdge(id="w0", source="n0", target="n1", thickness=6.0),
        WallEdge(id="w1", source="n1", target="n2", thickness=6.0),
        WallEdge(id="w2", source="n2", target="n3", thickness=6.0),
        WallEdge(id="w3", source="n3", target="n4", thickness=6.0),
    ]
    merged_nodes, merged_walls = merge_collinear_walls(nodes, walls, angle_tol_deg=12.0)
    # 3 collinear segments should collapse into 1 straight top wall + 1 right wall = 2 walls, 3 nodes
    assert len(merged_walls) == 2
    assert len(merged_nodes) == 3


def test_cubicasa_svg_parser_end_to_end(tmp_path: Path) -> None:
    # Synthetic CubiCasa5K-compliant model.svg fixture
    svg_content = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400" width="400" height="400">
  <g class="Floorplan">
    <g class="Space LivingRoom">
      <polygon points="50,50 200,50 200,350 50,350" />
    </g>
    <g class="Space Bedroom">
      <polygon points="200,50 350,50 350,350 200,350" />
    </g>
    <g class="Wall">
      <polygon points="45,45 355,45 355,55 45,55" />
      <polygon points="45,345 355,345 355,355 45,355" />
      <polygon points="45,45 55,45 55,355 45,355" />
      <polygon points="345,45 355,45 355,355 345,355" />
      <polygon points="195,45 205,45 205,355 195,355" />
    </g>
    <g class="Door">
      <polygon points="195,180 205,180 205,220 195,220" />
    </g>
    <g class="Window">
      <polygon points="100,45 150,45 150,55 100,55" />
    </g>
  </g>
</svg>
"""
    svg_path = tmp_path / "model.svg"
    svg_path.write_text(svg_content, encoding="utf-8")

    sample = parse_cubicasa_svg(svg_path, target_size=512, image_id="fixture_svg")
    assert sample.semantic_mask.shape == (512, 512)
    assert sample.junction_heatmap.shape == (512, 512)
    assert float(sample.junction_heatmap.max()) == pytest.approx(1.0, abs=1e-3)
    # Check all 5 semantic classes are present
    present_classes = set(np.unique(sample.semantic_mask).tolist())
    assert {0, 1, 2, 3, 4}.issubset(present_classes)
    assert len(sample.plan_graph.rooms) == 2
    assert len(sample.plan_graph.openings) == 2

    topo = validate_topology(sample.plan_graph)
    assert topo.topological_validity_rate >= 0.9

    overlay_path = tmp_path / "overlay.png"
    img = render_plan_overlay(sample.plan_graph, report=topo, output_path=overlay_path)
    assert overlay_path.is_file()
    assert img.shape == (512, 512, 3)


def test_cubicasa_nested_door_threshold_and_fast_cache_mode(tmp_path: Path) -> None:
    # Real CubiCasa5K nests <g class="Door"><g class="Threshold"> inside <g class="Wall">
    svg_content = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="200" height="200">
  <g class="Wall External">
    <polygon points="20,20 180,20 180,30 20,30" />
    <g class="Door Swing">
      <g class="Threshold">
        <polygon points="80,20 110,20 110,30 80,30" />
      </g>
      <g class="Swing">
        <polygon points="80,30 110,30 110,60 80,60" />
      </g>
    </g>
  </g>
</svg>
"""
    svg_path = tmp_path / "model.svg"
    svg_path.write_text(svg_content, encoding="utf-8")

    fast_sample = parse_cubicasa_svg(
        svg_path,
        target_size=256,
        extract_graph=False,
        reference_image_size=(400, 400),
    )
    assert fast_sample.plan_graph is None
    assert fast_sample.semantic_mask.shape == (256, 256)
    assert fast_sample.junction_heatmap.shape == (256, 256)
    assert float(fast_sample.junction_heatmap.max()) == pytest.approx(1.0, abs=1e-3)
    # Threshold box should be labeled as door (2), while swing arc outside wall should stay background (0)
    assert int(fast_sample.semantic_mask[32, 120]) == 2  # inside wall/threshold
    assert int(fast_sample.semantic_mask[65, 120]) == 0  # swing arc excluded


def test_metrics_segmentation_graph_and_cl() -> None:
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[10:20, 10:50] = 1  # wall
    gt[20:50, 10:50] = 4  # room
    gt[10:20, 25:35] = 2  # door
    pred = gt.copy()
    seg = compute_segmentation_metrics(pred, gt, CLASS_NAMES)
    assert seg.macro_f1 == pytest.approx(1.0)
    assert seg.mean_iou == pytest.approx(1.0)

    clean = _make_clean_two_room_graph()
    # Slight jitter within tolerance should still yield F1 = 1.0
    jittered_nodes = [n.model_copy(update={"x": n.x + 2.0, "y": n.y - 2.0}) for n in clean.nodes]
    pred_graph = clean.model_copy(update={"nodes": jittered_nodes})
    gm = compute_graph_metrics(pred_graph, clean, topological_validity_rate=1.0)
    assert gm.node_f1 == pytest.approx(1.0)
    assert gm.edge_f1 == pytest.approx(1.0)
    assert gm.opening_f1 == pytest.approx(1.0)

    assert compute_learning_gain(0.55, 0.72) == pytest.approx(0.17)
    assert compute_forgetting_rate(0.82, 0.79) == pytest.approx(0.03)
    assert compute_forgetting_rate(0.80, 0.85) == pytest.approx(0.0)
    assert compute_correction_efficiency(0.20, 20) == pytest.approx(0.01)

    mon = ResourceMonitor(poll_interval_sec=0.01)
    with mon.track("cpu") as holder:
        _ = np.zeros((256, 256), dtype=np.float32)
    assert holder["metrics"].elapsed_sec >= 0.0
    assert holder["metrics"].peak_ram_mb > 0.0
