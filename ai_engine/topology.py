"""Geometric and topological consistency analysis for 2D architectural PlanGraphs.

Computes:
  - Closed room extraction via planar face polygonization (Shapely).
  - Structural violation detection: dangling walls, unhosted doors/windows,
    crossing walls without junctions, isolated nodes, zero-length walls.
  - Topological Validity Rate (TVR) in [0, 1].
  - Per-element structural impact score T(i) for downstream TopoFeedback querying.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from ai_engine.schemas import (
    PlanGraph,
    RoomPolygon,
    TopologyReport,
    TopologyViolation,
)


def _wall_linestrings(plan: PlanGraph) -> Dict[str, LineString]:
    nodes = plan.node_map()
    lines: Dict[str, LineString] = {}
    for w in plan.walls:
        if w.source not in nodes or w.target not in nodes:
            continue
        n1, n2 = nodes[w.source], nodes[w.target]
        lines[w.id] = LineString([(n1.x, n1.y), (n2.x, n2.y)])
    return lines


def extract_rooms_from_walls(
    plan: PlanGraph,
    min_area_px: float = 400.0,
    max_area_ratio: float = 0.92,
) -> List[RoomPolygon]:
    """Extract enclosed room polygons from wall LineStrings via planar polygonization."""
    lines = list(_wall_linestrings(plan).values())
    if len(lines) < 3:
        return []

    noded = unary_union(lines)
    faces = list(polygonize(noded))
    canvas_area = float(max(1, plan.width * plan.height))

    rooms: List[RoomPolygon] = []
    idx = 0
    for poly in faces:
        if not isinstance(poly, Polygon) or not poly.is_valid:
            continue
        area = float(poly.area)
        if area < min_area_px or area > max_area_ratio * canvas_area:
            continue
        coords = [(round(float(x), 2), round(float(y), 2)) for x, y in list(poly.exterior.coords)[:-1]]
        if len(coords) < 3:
            continue
        rooms.append(
            RoomPolygon(
                id=f"room_{idx}",
                label="room",
                polygon=coords,
                area_px=round(area, 2),
                is_closed=True,
            )
        )
        idx += 1
    return rooms


def assign_openings_to_walls(
    plan: PlanGraph,
    max_dist_px: float = 18.0,
) -> PlanGraph:
    """Attach each door/window opening to its nearest WallEdge within max_dist_px."""
    lines = _wall_linestrings(plan)
    updated_openings = []
    for op in plan.openings:
        pt = Point(op.x, op.y)
        best_wall_id: Optional[str] = None
        best_dist = float("inf")
        for wid, line in lines.items():
            if line.length < 1e-6:
                continue
            d = float(line.distance(pt))
            if d < best_dist:
                best_dist = d
                best_wall_id = wid
        host = best_wall_id if best_dist <= max_dist_px else None
        updated_openings.append(op.model_copy(update={"host_wall_id": host}))
    return plan.model_copy(update={"openings": updated_openings})


def validate_topology(
    plan: PlanGraph,
    opening_max_dist_px: float = 18.0,
    min_wall_len_px: float = 2.0,
) -> TopologyReport:
    """Audit a PlanGraph for architectural topology violations and compute TVR."""
    nodes = plan.node_map()
    degree: Dict[str, int] = {n.id: 0 for n in plan.nodes}
    incident_walls: Dict[str, List[str]] = defaultdict(list)
    violations: List[TopologyViolation] = []

    wall_lines: Dict[str, LineString] = {}
    wall_endpoints: Dict[str, Tuple[str, str]] = {}

    for w in plan.walls:
        if w.source not in nodes or w.target not in nodes:
            violations.append(
                TopologyViolation(
                    kind="zero_length_wall",
                    element_ids=[w.id],
                    severity=1.0,
                    description=f"Wall {w.id} references missing endpoint node.",
                )
            )
            continue
        n1, n2 = nodes[w.source], nodes[w.target]
        length = math.hypot(n2.x - n1.x, n2.y - n1.y)
        if w.source == w.target or length < min_wall_len_px:
            violations.append(
                TopologyViolation(
                    kind="zero_length_wall",
                    element_ids=[w.id, w.source, w.target],
                    severity=0.8,
                    description=f"Wall {w.id} has degenerate length ({length:.2f} px).",
                    location=(n1.x, n1.y),
                )
            )
            continue
        degree[w.source] += 1
        degree[w.target] += 1
        incident_walls[w.source].append(w.id)
        incident_walls[w.target].append(w.id)
        wall_lines[w.id] = LineString([(n1.x, n1.y), (n2.x, n2.y)])
        wall_endpoints[w.id] = (w.source, w.target)

    # 1. Isolated nodes (degree == 0) & dangling wall endpoints (degree == 1)
    isolated_nodes = [nid for nid, deg in degree.items() if deg == 0]
    for nid in isolated_nodes:
        n = nodes[nid]
        violations.append(
            TopologyViolation(
                kind="isolated_node",
                element_ids=[nid],
                severity=0.6,
                description=f"Junction node {nid} is not connected to any wall.",
                location=(n.x, n.y),
            )
        )

    dangling_wall_ids = set()
    for nid, deg in degree.items():
        if deg == 1:
            n = nodes[nid]
            wids = incident_walls[nid]
            dangling_wall_ids.update(wids)
            violations.append(
                TopologyViolation(
                    kind="dangling_wall",
                    element_ids=[nid, *wids],
                    severity=0.9,
                    description=f"Open wall endpoint at node {nid} (degree=1).",
                    location=(n.x, n.y),
                )
            )

    # 2. Proper interior crossings between wall segments that do not share an endpoint
    crossing_wall_ids = set()
    wall_ids = list(wall_lines.keys())
    for i in range(len(wall_ids)):
        wid_a = wall_ids[i]
        line_a = wall_lines[wid_a]
        ep_a = set(wall_endpoints[wid_a])
        for j in range(i + 1, len(wall_ids)):
            wid_b = wall_ids[j]
            if ep_a.intersection(wall_endpoints[wid_b]):
                continue
            line_b = wall_lines[wid_b]
            if line_a.crosses(line_b):
                inter = line_a.intersection(line_b)
                loc = (float(inter.x), float(inter.y)) if isinstance(inter, Point) else None
                crossing_wall_ids.add(wid_a)
                crossing_wall_ids.add(wid_b)
                violations.append(
                    TopologyViolation(
                        kind="crossing_walls",
                        element_ids=[wid_a, wid_b],
                        severity=0.85,
                        description=f"Walls {wid_a} and {wid_b} cross without a shared junction node.",
                        location=loc,
                    )
                )

    # 3. Openings (doors/windows) must be hosted on a valid wall within tolerance
    unhosted_opening_count = 0
    for op in plan.openings:
        pt = Point(op.x, op.y)
        hosted = False
        if op.host_wall_id and op.host_wall_id in wall_lines:
            if float(wall_lines[op.host_wall_id].distance(pt)) <= opening_max_dist_px:
                hosted = True
        else:
            # Check if any wall is within tolerance even if host_wall_id was unset
            for line in wall_lines.values():
                if float(line.distance(pt)) <= opening_max_dist_px:
                    hosted = True
                    break
        if not hosted:
            unhosted_opening_count += 1
            violations.append(
                TopologyViolation(
                    kind="unhosted_opening",
                    element_ids=[op.id],
                    severity=0.95,
                    description=f"{op.kind.capitalize()} {op.id} is not attached to any wall within {opening_max_dist_px}px.",
                    location=(op.x, op.y),
                )
            )

    num_walls = len(plan.walls)
    num_openings = len(plan.openings)
    closed_wall_ratio = (
        float(max(0, num_walls - len(dangling_wall_ids)) / num_walls) if num_walls > 0 else 0.0
    )
    hosted_opening_ratio = (
        float(max(0, num_openings - unhosted_opening_count) / num_openings) if num_openings > 0 else 1.0
    )
    non_crossing_ratio = (
        float(max(0, num_walls - len(crossing_wall_ids)) / num_walls) if num_walls > 0 else 1.0
    )

    rooms = plan.rooms if plan.rooms else extract_rooms_from_walls(plan)
    room_closure_bonus = 1.0 if len(rooms) > 0 else 0.0

    # Composite Topological Validity Rate in [0, 1]
    if num_walls == 0:
        tvr = 0.0
    else:
        tvr = (
            0.40 * closed_wall_ratio
            + 0.25 * hosted_opening_ratio
            + 0.20 * non_crossing_ratio
            + 0.15 * room_closure_bonus
        )

    return TopologyReport(
        num_nodes=len(plan.nodes),
        num_walls=num_walls,
        num_openings=num_openings,
        num_rooms=len(rooms),
        dangling_wall_count=len(dangling_wall_ids),
        unhosted_opening_count=unhosted_opening_count,
        crossing_wall_count=len(crossing_wall_ids),
        isolated_node_count=len(isolated_nodes),
        closed_wall_ratio=round(closed_wall_ratio, 4),
        hosted_opening_ratio=round(hosted_opening_ratio, 4),
        non_crossing_ratio=round(non_crossing_ratio, 4),
        topological_validity_rate=round(min(max(tvr, 0.0), 1.0), 4),
        violations=violations,
    )


def compute_element_topology_impact(
    plan: PlanGraph,
    report: Optional[TopologyReport] = None,
) -> Dict[str, float]:
    """Return normalized structural impact score T(i) in [0, 1] for each graph element ID.

    Elements involved in higher-severity violations receive higher structural impact,
    directly supporting Stage 4 TopoFeedback query ranking.
    """
    rep = report or validate_topology(plan)
    scores: Dict[str, float] = {}
    for n in plan.nodes:
        scores[n.id] = 0.0
    for w in plan.walls:
        scores[w.id] = 0.0
    for o in plan.openings:
        scores[o.id] = 0.0

    for v in rep.violations:
        for eid in v.element_ids:
            if eid in scores:
                scores[eid] = min(1.0, scores[eid] + float(v.severity))
    return scores
