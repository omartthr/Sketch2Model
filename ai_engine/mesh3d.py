"""Deterministic 2D PlanGraph -> 3D Architectural Mesh (.obj) & Isometric Preview Renderer.

Converts any editable `PlanGraph` into a clean, watertight 3D Wavefront `.obj` model
(with floor slab, extruded walls, door/window architectural cutouts or frames) in
milliseconds on CPU with zero heavy 3D library dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ai_engine.schemas import PlanGraph


@dataclass
class Extrude3DConfig:
    """Physical scaling parameters for 2D pixel -> 3D meter architectural extrusion."""

    pixels_per_meter: float = 40.0
    wall_height_m: float = 2.8
    min_wall_thickness_m: float = 0.14
    max_wall_thickness_m: float = 0.35
    door_height_m: float = 2.1
    window_sill_m: float = 0.9
    window_top_m: float = 2.1
    floor_thickness_m: float = 0.12


def _add_oriented_box(
    verts: List[Tuple[float, float, float]],
    faces: List[Tuple[int, int, int]],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    thickness: float,
    z0: float,
    z1: float,
) -> None:
    """Append an oriented rectangular prism (12 triangles, 8 vertices) between p1 and p2."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-4 or z1 <= z0:
        return

    nx = (-dy / length) * (thickness * 0.5)
    ny = (dx / length) * (thickness * 0.5)

    # Bottom 4 corners (counter-clockwise in XY) + Top 4 corners
    # Use Y-up Three.js convention: (X, Z_height, Y_plan)
    base = len(verts) + 1  # OBJ 1-based indexing
    corners_xy = [
        (x1 - nx, y1 - ny),
        (x2 - nx, y2 - ny),
        (x2 + nx, y2 + ny),
        (x1 + nx, y1 + ny),
    ]
    for cx, cy in corners_xy:
        verts.append((cx, z0, cy))
    for cx, cy in corners_xy:
        verts.append((cx, z1, cy))

    # 6 faces -> 12 triangles
    quads = [
        (0, 3, 2, 1),  # bottom
        (4, 5, 6, 7),  # top
        (0, 1, 5, 4),  # side 1
        (1, 2, 6, 5),  # side 2
        (2, 3, 7, 6),  # side 3
        (3, 0, 4, 7),  # side 4
    ]
    for a, b, c, d in quads:
        faces.append((base + a, base + b, base + c))
        faces.append((base + a, base + c, base + d))


def export_plan_graph_to_obj(
    plan: PlanGraph,
    output_path: str | Path,
    config: Optional[Extrude3DConfig] = None,
) -> dict:
    """Export a 2D `PlanGraph` to a Three.js / Blender-compatible 3D Wavefront `.obj` file."""
    cfg = config or Extrude3DConfig()
    ppm = max(1.0, cfg.pixels_per_meter)
    cx_img = plan.width * 0.5
    cy_img = plan.height * 0.5

    def to_meters(px: float, py: float) -> Tuple[float, float]:
        return (px - cx_img) / ppm, (py - cy_img) / ppm

    verts: List[Tuple[float, float, float]] = []
    wall_faces: List[Tuple[int, int, int]] = []
    door_faces: List[Tuple[int, int, int]] = []
    window_faces: List[Tuple[int, int, int]] = []
    floor_faces: List[Tuple[int, int, int]] = []

    nodes = plan.node_map()
    if nodes:
        xs = [n.x for n in plan.nodes]
        ys = [n.y for n in plan.nodes]
        min_x, max_x = min(xs) - 12.0, max(xs) + 12.0
        min_y, max_y = min(ys) - 12.0, max(ys) + 12.0
        p_a = to_meters(min_x, 0.5 * (min_y + max_y))
        p_b = to_meters(max_x, 0.5 * (min_y + max_y))
        slab_depth = max(0.5, (max_y - min_y) / ppm)
        _add_oriented_box(
            verts, floor_faces, p_a, p_b, thickness=slab_depth, z0=-cfg.floor_thickness_m, z1=0.0
        )

    for wall in plan.walls:
        if wall.source not in nodes or wall.target not in nodes:
            continue
        n1, n2 = nodes[wall.source], nodes[wall.target]
        p1 = to_meters(n1.x, n1.y)
        p2 = to_meters(n2.x, n2.y)
        thick_m = float(
            np.clip(wall.thickness / ppm, cfg.min_wall_thickness_m, cfg.max_wall_thickness_m)
        )
        _add_oriented_box(verts, wall_faces, p1, p2, thickness=thick_m, z0=0.0, z1=cfg.wall_height_m)

    for op in plan.openings:
        rad = math.radians(op.angle_deg)
        half_w = max(8.0, op.width * 0.5)
        p1 = to_meters(op.x - math.cos(rad) * half_w, op.y - math.sin(rad) * half_w)
        p2 = to_meters(op.x + math.cos(rad) * half_w, op.y + math.sin(rad) * half_w)
        if op.kind == "door":
            _add_oriented_box(
                verts, door_faces, p1, p2, thickness=cfg.min_wall_thickness_m + 0.06, z0=0.0, z1=cfg.door_height_m
            )
        else:
            _add_oriented_box(
                verts,
                window_faces,
                p1,
                p2,
                thickness=cfg.min_wall_thickness_m + 0.06,
                z0=cfg.window_sill_m,
                z1=cfg.window_top_m,
            )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        f"# Sketch2Model 3D Architectural Export ({plan.image_id})",
        f"# Walls: {len(plan.walls)} | Openings: {len(plan.openings)} | Rooms: {len(plan.rooms)}",
    ]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.4f} {vy:.4f} {vz:.4f}")

    def _emit_group(name: str, group_faces: List[Tuple[int, int, int]]) -> None:
        if not group_faces:
            return
        lines.append(f"g {name}")
        for f1, f2, f3 in group_faces:
            lines.append(f"f {f1} {f2} {f3}")

    _emit_group("floor_slab", floor_faces)
    _emit_group("walls", wall_faces)
    _emit_group("doors", door_faces)
    _emit_group("windows", window_faces)

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    total_faces = len(floor_faces) + len(wall_faces) + len(door_faces) + len(window_faces)
    return {
        "obj_path": str(out),
        "num_vertices": len(verts),
        "num_faces": total_faces,
        "num_walls": len(plan.walls),
        "num_openings": len(plan.openings),
    }


def render_isometric_3d_preview(
    plan: PlanGraph,
    output_path: str | Path,
    wall_height_px: float = 55.0,
) -> Path:
    """Render a clean architectural 3D isometric preview PNG directly from a PlanGraph."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPoly

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=140, facecolor="#0F172A")
    ax.set_facecolor("#0F172A")
    ax.axis("off")

    cx = plan.width * 0.5
    cy = plan.height * 0.5

    def iso(x: float, y: float, z: float) -> Tuple[float, float]:
        u = x - cx
        v = y - cy
        return (u - v) * 0.78, -(u + v) * 0.42 + z

    nodes = plan.node_map()
    all_pts = []
    if nodes:
        xs = [n.x for n in plan.nodes]
        ys = [n.y for n in plan.nodes]
        pad = 20.0
        slab = [
            iso(min(xs) - pad, min(ys) - pad, 0),
            iso(max(xs) + pad, min(ys) - pad, 0),
            iso(max(xs) + pad, max(ys) + pad, 0),
            iso(min(xs) - pad, max(ys) + pad, 0),
        ]
        ax.add_patch(MplPoly(slab, closed=True, facecolor="#1E293B", edgecolor="#475569", lw=1.2, zorder=1))
        all_pts.extend(slab)

    # Sort walls back-to-front by isometric depth (x + y)
    sorted_walls = sorted(
        [w for w in plan.walls if w.source in nodes and w.target in nodes],
        key=lambda w: (nodes[w.source].x + nodes[w.target].x + nodes[w.source].y + nodes[w.target].y),
    )
    for w in sorted_walls:
        a, b = nodes[w.source], nodes[w.target]
        p00, p10 = iso(a.x, a.y, 0.0), iso(b.x, b.y, 0.0)
        p11, p01 = iso(b.x, b.y, wall_height_px), iso(a.x, a.y, wall_height_px)
        is_horiz = abs(a.y - b.y) < abs(a.x - b.x)
        face_col = "#334155" if is_horiz else "#475569"
        ax.add_patch(
            MplPoly([p00, p10, p11, p01], closed=True, facecolor=face_col, edgecolor="#E2E8F0", lw=1.1, alpha=0.88, zorder=3)
        )
        all_pts.extend([p00, p10, p11, p01])

    for op in plan.openings:
        rad = math.radians(op.angle_deg)
        hw = max(8.0, op.width * 0.5)
        x1, y1 = op.x - math.cos(rad) * hw, op.y - math.sin(rad) * hw
        x2, y2 = op.x + math.cos(rad) * hw, op.y + math.sin(rad) * hw
        z0 = 0.0 if op.kind == "door" else wall_height_px * 0.32
        z1 = wall_height_px * 0.78
        col = "#F59E0B" if op.kind == "door" else "#38BDF8"
        quad = [iso(x1, y1, z0), iso(x2, y2, z0), iso(x2, y2, z1), iso(x1, y1, z1)]
        ax.add_patch(MplPoly(quad, closed=True, facecolor=col, edgecolor="#FFFFFF", lw=0.9, alpha=0.9, zorder=5))

    if all_pts:
        pxs = [p[0] for p in all_pts]
        pys = [p[1] for p in all_pts]
        margin = 40.0
        ax.set_xlim(min(pxs) - margin, max(pxs) + margin)
        ax.set_ylim(min(pys) - margin, max(pys) + margin)
    ax.set_aspect("equal")
    ax.set_title(
        f"3D Architectural Model — {plan.image_id} ({len(plan.walls)} walls, {len(plan.openings)} openings, {len(plan.rooms)} rooms)",
        color="#F8FAFC",
        fontsize=10,
        pad=10,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=140, facecolor="#0F172A")
    plt.close(fig)
    return out
