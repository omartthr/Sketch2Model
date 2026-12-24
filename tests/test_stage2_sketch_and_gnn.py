"""Stage 2 local CPU unit tests: 4 synthetic hand-drawn styles, real-sketch manifest,
candidate graph gap-bridge generation, GT mask edge supervision, and GNN refinement.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_engine.data.real_sketch_manifest import RealSketchEntry, RealSketchManifest
from ai_engine.data.sketch_styles import ALL_SKETCH_STYLES, render_synthetic_sketch
from ai_engine.graph.candidate_builder import (
    EDGE_GEO_DIM,
    NODE_GEO_DIM,
    apply_gnn_edge_predictions,
    build_candidate_graph,
    label_candidate_edges_from_mask,
)
from ai_engine.schemas import JunctionNode, OpeningElement, PlanGraph, WallEdge
from ai_engine.topology import extract_rooms_from_walls, validate_topology


def _make_clean_two_room_plan() -> PlanGraph:
    nodes = [
        JunctionNode(id="n0", x=60, y=60, kind="corner"),
        JunctionNode(id="n1", x=240, y=60, kind="t_junction"),
        JunctionNode(id="n2", x=420, y=60, kind="corner"),
        JunctionNode(id="n3", x=60, y=300, kind="corner"),
        JunctionNode(id="n4", x=240, y=300, kind="t_junction"),
        JunctionNode(id="n5", x=420, y=300, kind="corner"),
    ]
    walls = [
        WallEdge(id="w0", source="n0", target="n1", thickness=8.0),
        WallEdge(id="w1", source="n1", target="n2", thickness=8.0),
        WallEdge(id="w2", source="n0", target="n3", thickness=8.0),
        WallEdge(id="w3", source="n1", target="n4", thickness=8.0),
        WallEdge(id="w4", source="n2", target="n5", thickness=8.0),
        WallEdge(id="w5", source="n3", target="n4", thickness=8.0),
        WallEdge(id="w6", source="n4", target="n5", thickness=8.0),
    ]
    openings = [
        OpeningElement(id="door_0", kind="door", x=240, y=180, width=36, height=8, angle_deg=90.0, host_wall_id="w3"),
        OpeningElement(id="win_0", kind="window", x=150, y=60, width=48, height=8, angle_deg=0.0, host_wall_id="w0"),
    ]
    plan = PlanGraph(image_id="clean_2room", width=512, height=512, nodes=nodes, walls=walls, openings=openings)
    return plan.model_copy(update={"rooms": extract_rooms_from_walls(plan)})


def test_four_synthetic_sketch_styles_deterministic_and_distinct() -> None:
    plan = _make_clean_two_room_plan()
    rendered = {}
    for style in ALL_SKETCH_STYLES:
        img1 = render_synthetic_sketch(plan, style=style, seed=123)
        img2 = render_synthetic_sketch(plan, style=style, seed=123)
        assert img1.shape == (512, 512, 3)
        assert img1.dtype == np.uint8
        # Exact determinism for identical seed
        assert np.array_equal(img1, img2)
        rendered[style] = img1

    # Verify all 4 styles are genuinely visually distinct from one another
    names = list(ALL_SKETCH_STYLES)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            mad = float(np.abs(rendered[names[i]].astype(np.float32) - rendered[names[j]].astype(np.float32)).mean())
            assert mad > 2.0, f"Styles {names[i]} and {names[j]} look too similar (MAD={mad:.2f})"


def test_real_sketch_manifest_roundtrip_and_author_grouping(tmp_path: Path) -> None:
    manifest = RealSketchManifest(
        entries=[
            RealSketchEntry(sample_id="r01", author_id="user_a", image_path="data/real/r01.jpg", split="adapt"),
            RealSketchEntry(sample_id="r02", author_id="user_a", image_path="data/real/r02.jpg", split="test"),
            RealSketchEntry(sample_id="r03", author_id="user_b", image_path="data/real/r03.jpg", split="holdout_user"),
        ]
    )
    out = manifest.save_json(tmp_path / "real_manifest.json")
    loaded = RealSketchManifest.load_json(out)
    assert len(loaded.entries) == 3
    assert len(loaded.by_split("test")) == 1
    assert set(loaded.by_author().keys()) == {"user_a", "user_b"}


def test_candidate_graph_proposes_gap_bridge_and_refiner_restores_topology() -> None:
    # Build a broken 2-room plan:
    #   - Top-right wall (n1 -> n2) has a 30px break in the middle: n1 -> n_gap_l ... [30px gap] ... n_gap_r -> n2
    #   - Plus 1 spurious dangling stub wall off n5 -> n_stub
    nodes = [
        JunctionNode(id="n0", x=60, y=60),
        JunctionNode(id="n1", x=240, y=60),
        JunctionNode(id="n_gap_l", x=315, y=60),
        JunctionNode(id="n_gap_r", x=345, y=60),
        JunctionNode(id="n2", x=420, y=60),
        JunctionNode(id="n3", x=60, y=300),
        JunctionNode(id="n4", x=240, y=300),
        JunctionNode(id="n5", x=420, y=300),
        JunctionNode(id="n_stub", x=470, y=300),
    ]
    walls = [
        WallEdge(id="w0", source="n0", target="n1"),
        WallEdge(id="w1a", source="n1", target="n_gap_l"),
        WallEdge(id="w1b", source="n_gap_r", target="n2"),
        WallEdge(id="w2", source="n0", target="n3"),
        WallEdge(id="w3", source="n1", target="n4"),
        WallEdge(id="w4", source="n2", target="n5"),
        WallEdge(id="w5", source="n3", target="n4"),
        WallEdge(id="w6", source="n4", target="n5"),
        WallEdge(id="w_stub", source="n5", target="n_stub"),
    ]
    broken = PlanGraph(
        image_id="broken_2room",
        width=512,
        height=512,
        nodes=nodes,
        walls=walls,
        rooms=[],
    )
    broken = broken.model_copy(update={"rooms": extract_rooms_from_walls(broken)})
    rep_before = validate_topology(broken)
    # Right room is leaked due to the 30px gap; 3 dangling walls (w1a, w1b, w_stub)
    assert rep_before.num_rooms == 1
    assert rep_before.dangling_wall_count == 3
    assert rep_before.topological_validity_rate < 0.90

    # Build candidate graph with a dummy FPN visual feature map (16 channels, 128x128)
    dummy_fpn = np.ones((16, 128, 128), dtype=np.float32) * 0.5
    cand = build_candidate_graph(broken, max_gap_px=55.0, fpn_feature_map=dummy_fpn)
    assert cand.node_features.shape == (len(nodes), NODE_GEO_DIM + 16)
    assert cand.undirected_edge_features.shape[1] == EDGE_GEO_DIM + 16

    # Confirm the exact gap bridge (n_gap_l <-> n_gap_r) was proposed
    bridge_matches = [
        idx
        for idx, e in enumerate(cand.undirected_edges)
        if e.is_bridge and {e.src_id, e.dst_id} == {"n_gap_l", "n_gap_r"}
    ]
    assert len(bridge_matches) == 1

    # Render clean ground-truth structural wall mask (without w_stub, WITH closed top wall)
    gt_mask = np.zeros((512, 512), dtype=np.uint8)
    cv2.rectangle(gt_mask, (60, 60), (420, 300), color=1, thickness=8)
    cv2.line(gt_mask, (240, 60), (240, 300), color=1, thickness=8)

    y_edge = label_candidate_edges_from_mask(cand, gt_mask, dilate_px=5, overlap_threshold=0.65)
    # Gap bridge should be labeled positive (1.0), spurious stub should be negative (0.0)
    assert y_edge[bridge_matches[0]] == 1.0
    stub_idx = next(i for i, e in enumerate(cand.undirected_edges) if e.wall_id == "w_stub")
    assert y_edge[stub_idx] == 0.0

    # Applying oracle/GNN edge probabilities should prune w_stub, close the gap, and restore 2 rooms + TVR=1.0
    refined = apply_gnn_edge_predictions(
        broken,
        cand,
        edge_probs=y_edge.tolist(),
        edge_uncertainties=[0.05] * len(y_edge),
    )
    rep_after = validate_topology(refined)
    assert rep_after.num_rooms == 2
    assert rep_after.dangling_wall_count == 0
    assert rep_after.topological_validity_rate == pytest.approx(1.0)
    # Collinear merging should also collapse n_gap_l & n_gap_r back into one clean top wall
    assert len(refined.walls) == 7
