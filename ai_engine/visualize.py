"""2D visual overlay renderer for PlanGraph outputs and TopologyReport violations."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ai_engine.schemas import PlanGraph, TopologyReport


def render_plan_overlay(
    plan: PlanGraph,
    background_bgr: Optional[np.ndarray] = None,
    report: Optional[TopologyReport] = None,
    output_path: Optional[str | Path] = None,
) -> np.ndarray:
    """Draw rooms, walls, junctions, openings, and topology violations onto a BGR canvas."""
    if background_bgr is not None:
        canvas = cv2.resize(background_bgr, (plan.width, plan.height)).copy()
    else:
        canvas = np.full((plan.height, plan.width, 3), 255, dtype=np.uint8)

    # 1. Translucent room polygons
    overlay = canvas.copy()
    palette = [
        (230, 240, 255),
        (230, 255, 240),
        (255, 240, 230),
        (245, 230, 255),
        (255, 250, 220),
    ]
    for idx, room in enumerate(plan.rooms):
        if len(room.polygon) < 3:
            continue
        pts = np.round(np.asarray(room.polygon, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [pts], color=palette[idx % len(palette)])
    canvas = cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0.0)

    # 2. Walls
    nodes = plan.node_map()
    for w in plan.walls:
        if w.source not in nodes or w.target not in nodes:
            continue
        n1, n2 = nodes[w.source], nodes[w.target]
        thickness = max(2, int(round(min(w.thickness, 8.0))))
        cv2.line(
            canvas,
            (int(round(n1.x)), int(round(n1.y))),
            (int(round(n2.x)), int(round(n2.y))),
            color=(30, 41, 59),
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )

    # 3. Openings (doors=orange, windows=cyan-blue)
    for op in plan.openings:
        color = (0, 140, 255) if op.kind == "door" else (210, 140, 20)
        cx, cy = int(round(op.x)), int(round(op.y))
        cv2.circle(canvas, (cx, cy), 6, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 7, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    # 4. Junction nodes
    for n in plan.nodes:
        color = (34, 160, 70) if n.kind != "endpoint" else (0, 180, 230)
        cv2.circle(
            canvas,
            (int(round(n.x)), int(round(n.y))),
            4,
            color,
            -1,
            lineType=cv2.LINE_AA,
        )

    # 5. Highlight topological violations in red
    if report is not None:
        for v in report.violations:
            if v.location is not None:
                vx, vy = int(round(v.location[0])), int(round(v.location[1]))
                cv2.circle(canvas, (vx, vy), 11, (0, 0, 220), 2, lineType=cv2.LINE_AA)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", canvas)
        if ok:
            buf.tofile(str(out))
    return canvas
