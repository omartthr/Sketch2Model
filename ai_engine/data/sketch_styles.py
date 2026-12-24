"""Deterministic multi-style synthetic hand-drawn floor plan generator (D_syn).

Renders four distinct architectural hand-drawing conventions directly from a
ground-truth `PlanGraph` (preserving exact pixel alignment with GT masks/graphs):

  1. `style_a_single_pen`   : Thin black ballpoint single-line walls, straight 45-deg door
                              leaf (no arc), thin double-line windows, mild hand wobble.
  2. `style_b_double_pencil`: Graphite pencil double-line walls, classic quarter-arc doors,
                              cross-hatched windows, paper grain + soft directional shadow.
  3. `style_c_grid_notebook`: Blue-ink sketch on squared notebook grid paper, slight corner
                              stroke overshoots, dashed door swing arcs.
  4. `style_d_rough_marker` : Thick felt-tip rapid sketch, stronger sinusoidal wobble,
                              slight corner breaks, tick-marked windows, uneven lighting.

Separating styles by both texture and symbol convention creates a realistic
style-incremental domain shift benchmark for Stage 2 (GNN) and Stages 3–4 (ACL).
"""

from __future__ import annotations

import math
from typing import Dict, Literal, Sequence, Tuple

import cv2
import numpy as np

from ai_engine.schemas import OpeningElement, PlanGraph

SketchStyleName = Literal[
    "style_a_single_pen",
    "style_b_double_pencil",
    "style_c_grid_notebook",
    "style_d_rough_marker",
]

ALL_SKETCH_STYLES: Tuple[SketchStyleName, ...] = (
    "style_a_single_pen",
    "style_b_double_pencil",
    "style_c_grid_notebook",
    "style_d_rough_marker",
)


def _wobbly_polyline(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    rng: np.random.Generator,
    amplitude: float = 1.5,
    overshoot: float = 0.0,
    step_px: float = 10.0,
) -> np.ndarray:
    """Subdivide a segment and perturb intermediate vertices perpendicular to the line."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return np.array([[x1, y1], [x2, y2]], dtype=np.int32)

    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

    # Optional pen overshoot at endpoints (common in architectural hand sketches)
    if overshoot != 0.0:
        o1 = float(rng.uniform(-0.3 * overshoot, overshoot))
        o2 = float(rng.uniform(-0.3 * overshoot, overshoot))
        x1, y1 = x1 - ux * o1, y1 - uy * o1
        x2, y2 = x2 + ux * o2, y2 + uy * o2
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)

    num_steps = max(2, int(math.ceil(length / step_px)))
    ts = np.linspace(0.0, 1.0, num_steps + 1)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    freq = float(rng.uniform(1.0, 2.5))

    pts = []
    for i, t in enumerate(ts):
        bx = x1 + dx * t
        by = y1 + dy * t
        if 0 < i < len(ts) - 1 and amplitude > 0:
            envelope = math.sin(math.pi * t)
            offset = (
                amplitude * 0.6 * math.sin(2.0 * math.pi * freq * t + phase) * envelope
                + float(rng.normal(0.0, amplitude * 0.35))
            )
            bx += nx * offset
            by += ny * offset
        pts.append([int(round(bx)), int(round(by))])
    return np.asarray(pts, dtype=np.int32)


def _draw_wobbly_stroke(
    canvas: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: Tuple[int, int, int],
    thickness: int,
    rng: np.random.Generator,
    amplitude: float = 1.5,
    overshoot: float = 0.0,
    double_pass: bool = False,
) -> None:
    pts = _wobbly_polyline(p1, p2, rng, amplitude=amplitude, overshoot=overshoot)
    cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)
    if double_pass:
        pts2 = _wobbly_polyline(p1, p2, rng, amplitude=amplitude * 1.1, overshoot=overshoot * 0.7)
        c_light = tuple(min(255, int(c + 25)) for c in color)
        cv2.polylines(
            canvas,
            [pts2],
            isClosed=False,
            color=c_light,
            thickness=max(1, thickness - 1),
            lineType=cv2.LINE_AA,
        )


def _draw_notebook_grid(
    canvas: np.ndarray,
    grid_step: int = 24,
    color: Tuple[int, int, int] = (232, 222, 205),
) -> None:
    h, w = canvas.shape[:2]
    for x in range(0, w, grid_step):
        cv2.line(canvas, (x, 0), (x, h - 1), color, 1)
    for y in range(0, h, grid_step):
        cv2.line(canvas, (0, y), (w - 1, y), color, 1)


def _apply_paper_texture_and_shadow(
    canvas: np.ndarray,
    rng: np.random.Generator,
    grain_std: float = 5.0,
    shadow_strength: float = 0.12,
) -> np.ndarray:
    h, w = canvas.shape[:2]
    out = canvas.astype(np.float32)

    if grain_std > 0:
        noise = rng.normal(0.0, grain_std, size=(h, w, 1)).astype(np.float32)
        out += noise

    if shadow_strength > 0:
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx = (xx / max(1, w - 1)) - 0.5
        yy = (yy / max(1, h - 1)) - 0.5
        grad = xx * math.cos(angle) + yy * math.sin(angle)
        grad = 1.0 - shadow_strength * (grad + 0.5)
        out *= grad[:, :, None]

    return np.clip(out, 0, 255).astype(np.uint8)


def _draw_opening_symbol(
    canvas: np.ndarray,
    op: OpeningElement,
    style: SketchStyleName,
    ink_color: Tuple[int, int, int],
    paper_color: Tuple[int, int, int],
    rng: np.random.Generator,
) -> None:
    cx, cy = op.x, op.y
    rad = math.radians(op.angle_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    nx, ny = -uy, ux
    half_w = max(8.0, op.width * 0.5)
    p_left = (cx - ux * half_w, cy - uy * half_w)
    p_right = (cx + ux * half_w, cy + uy * half_w)

    # Clear wall line underneath opening to simulate a genuine wall break
    cv2.line(
        canvas,
        (int(round(p_left[0])), int(round(p_left[1]))),
        (int(round(p_right[0])), int(round(p_right[1]))),
        paper_color,
        thickness=max(6, int(round(op.height + 2))),
    )

    if op.kind == "door":
        leaf_len = half_w * 1.8
        if style == "style_a_single_pen":
            # Minimalist 45-deg straight leaf, NO swing arc
            tip = (
                p_left[0] + (ux * 0.707 + nx * 0.707) * leaf_len,
                p_left[1] + (uy * 0.707 + ny * 0.707) * leaf_len,
            )
            _draw_wobbly_stroke(canvas, p_left, tip, ink_color, thickness=2, rng=rng, amplitude=0.8)
        elif style == "style_b_double_pencil":
            # Classic 90-deg leaf + quarter swing arc
            tip = (p_left[0] + nx * leaf_len, p_left[1] + ny * leaf_len)
            _draw_wobbly_stroke(canvas, p_left, tip, ink_color, thickness=2, rng=rng, amplitude=1.0)
            arc_pts = []
            for a in np.linspace(0.0, math.pi / 2.0, 10):
                px = p_left[0] + (ux * math.cos(a) + nx * math.sin(a)) * leaf_len
                py = p_left[1] + (uy * math.cos(a) + ny * math.sin(a)) * leaf_len
                arc_pts.append([int(round(px)), int(round(py))])
            cv2.polylines(canvas, [np.asarray(arc_pts, dtype=np.int32)], False, ink_color, 1, cv2.LINE_AA)
        elif style == "style_c_grid_notebook":
            # Blue-ink dashed swing arc + leaf
            tip = (p_left[0] + nx * leaf_len, p_left[1] + ny * leaf_len)
            _draw_wobbly_stroke(canvas, p_left, tip, ink_color, thickness=2, rng=rng, amplitude=1.2)
            for idx_a, a in enumerate(np.linspace(0.0, math.pi / 2.0, 9)):
                if idx_a % 2 == 0:
                    a2 = min(math.pi / 2.0, a + 0.14)
                    q1 = (
                        int(round(p_left[0] + (ux * math.cos(a) + nx * math.sin(a)) * leaf_len)),
                        int(round(p_left[1] + (uy * math.cos(a) + ny * math.sin(a)) * leaf_len)),
                    )
                    q2 = (
                        int(round(p_left[0] + (ux * math.cos(a2) + nx * math.sin(a2)) * leaf_len)),
                        int(round(p_left[1] + (uy * math.cos(a2) + ny * math.sin(a2)) * leaf_len)),
                    )
                    cv2.line(canvas, q1, q2, ink_color, 1, cv2.LINE_AA)
        else:
            # Rough marker: thick angled leaf + jamb ticks
            tip = (
                p_left[0] + (ux * 0.5 + nx * 0.866) * leaf_len,
                p_left[1] + (uy * 0.5 + ny * 0.866) * leaf_len,
            )
            _draw_wobbly_stroke(canvas, p_left, tip, ink_color, thickness=3, rng=rng, amplitude=1.8)
    else:
        # Window symbol varies across conventions
        offset = 3.0 if style != "style_d_rough_marker" else 4.0
        for sign in (-1.0, 1.0):
            q1 = (p_left[0] + nx * offset * sign, p_left[1] + ny * offset * sign)
            q2 = (p_right[0] + nx * offset * sign, p_right[1] + ny * offset * sign)
            _draw_wobbly_stroke(canvas, q1, q2, ink_color, thickness=1, rng=rng, amplitude=0.6)
        if style == "style_b_double_pencil":
            # Center glazing bar + hatch ticks
            _draw_wobbly_stroke(canvas, p_left, p_right, ink_color, thickness=1, rng=rng, amplitude=0.5)
        elif style == "style_d_rough_marker":
            # Perpendicular mullion ticks
            for frac in (-0.5, 0.0, 0.5):
                mx = cx + ux * half_w * frac
                my = cy + uy * half_w * frac
                cv2.line(
                    canvas,
                    (int(round(mx - nx * 5)), int(round(my - ny * 5))),
                    (int(round(mx + nx * 5)), int(round(my + ny * 5))),
                    ink_color,
                    2,
                    cv2.LINE_AA,
                )


def render_synthetic_sketch(
    plan: PlanGraph,
    style: SketchStyleName,
    seed: int = 42,
) -> np.ndarray:
    """Render a deterministic BGR synthetic hand-drawn floor plan image from a PlanGraph."""
    rng = np.random.default_rng(seed)
    h, w = plan.height, plan.width

    style_cfg: Dict[SketchStyleName, Dict[str, object]] = {
        "style_a_single_pen": {
            "paper": (250, 250, 248),
            "ink": (28, 28, 32),
            "thickness": 2,
            "double_wall": False,
            "amplitude": 1.2,
            "overshoot": 2.0,
            "grid": False,
            "grain": 3.5,
            "shadow": 0.06,
            "corner_break_prob": 0.0,
        },
        "style_b_double_pencil": {
            "paper": (244, 242, 236),
            "ink": (72, 72, 76),
            "thickness": 2,
            "double_wall": True,
            "amplitude": 1.6,
            "overshoot": 3.5,
            "grid": False,
            "grain": 7.0,
            "shadow": 0.14,
            "corner_break_prob": 0.05,
        },
        "style_c_grid_notebook": {
            "paper": (252, 249, 244),
            "ink": (150, 58, 28),  # BGR blue ballpoint ink
            "thickness": 2,
            "double_wall": False,
            "amplitude": 1.8,
            "overshoot": 5.0,
            "grid": True,
            "grain": 4.5,
            "shadow": 0.10,
            "corner_break_prob": 0.08,
        },
        "style_d_rough_marker": {
            "paper": (238, 236, 230),
            "ink": (22, 24, 26),
            "thickness": 4,
            "double_wall": False,
            "amplitude": 2.8,
            "overshoot": 4.0,
            "grid": False,
            "grain": 9.0,
            "shadow": 0.22,
            "corner_break_prob": 0.18,
        },
    }
    cfg = style_cfg[style]
    paper: Tuple[int, int, int] = cfg["paper"]  # type: ignore[assignment]
    ink: Tuple[int, int, int] = cfg["ink"]  # type: ignore[assignment]

    canvas = np.full((h, w, 3), paper, dtype=np.uint8)
    if cfg["grid"]:
        _draw_notebook_grid(canvas, grid_step=24)

    nodes = plan.node_map()
    for wall in plan.walls:
        if wall.source not in nodes or wall.target not in nodes:
            continue
        n1, n2 = nodes[wall.source], nodes[wall.target]
        p1 = (n1.x, n1.y)
        p2 = (n2.x, n2.y)

        # Optionally introduce tiny realistic freehand corner gaps in rougher styles
        break_prob = float(cfg["corner_break_prob"])  # type: ignore[arg-type]
        if break_prob > 0 and rng.random() < break_prob:
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            length = math.hypot(dx, dy)
            if length > 24.0:
                trim = float(rng.uniform(4.0, 9.0)) / length
                p1 = (p1[0] + dx * trim, p1[1] + dy * trim)

        amp = float(cfg["amplitude"])  # type: ignore[arg-type]
        ovr = float(cfg["overshoot"])  # type: ignore[arg-type]
        thick = int(cfg["thickness"])  # type: ignore[arg-type]

        if cfg["double_wall"]:
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            length = math.hypot(dx, dy)
            if length > 1e-3:
                nx, ny = -dy / length, dx / length
                sep = max(2.5, min(wall.thickness * 0.45, 4.5))
                for sign in (-1.0, 1.0):
                    q1 = (p1[0] + nx * sep * sign, p1[1] + ny * sep * sign)
                    q2 = (p2[0] + nx * sep * sign, p2[1] + ny * sep * sign)
                    _draw_wobbly_stroke(canvas, q1, q2, ink, thick, rng, amplitude=amp, overshoot=ovr, double_pass=True)
        else:
            _draw_wobbly_stroke(
                canvas,
                p1,
                p2,
                ink,
                thick,
                rng,
                amplitude=amp,
                overshoot=ovr,
                double_pass=(style == "style_c_grid_notebook"),
            )

    for op in plan.openings:
        _draw_opening_symbol(canvas, op, style, ink_color=ink, paper_color=paper, rng=rng)

    canvas = _apply_paper_texture_and_shadow(
        canvas,
        rng=rng,
        grain_std=float(cfg["grain"]),  # type: ignore[arg-type]
        shadow_strength=float(cfg["shadow"]),  # type: ignore[arg-type]
    )
    return canvas
