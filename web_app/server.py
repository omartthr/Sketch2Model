"""FastAPI backend for Sketch2Model Stage 5 — Interactive 2D/3D Floor Plan Editor & Live HITL ACL."""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import Dict, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai_engine.schemas import JunctionNode, OpeningElement, WallEdge
from web_app.analyzer import (
    AnalysisSession,
    OnlineContinualEdgeModel,
    analyze_uploaded_bytes,
    create_session_from_result,
    list_demo_samples,
    load_demo_sample_plan,
    refresh_session_state,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Sketch2Model — Interactive 2D/3D Active Continual Floor Plan Studio",
    version="0.5.0",
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

EDGE_MODEL = OnlineContinualEdgeModel()
SESSIONS: Dict[str, AnalysisSession] = {}


class SampleAnalyzeRequest(BaseModel):
    sample_id: str
    strategy: Literal["topofeedback_v2", "badge"] = "topofeedback_v2"


class StrategySwitchRequest(BaseModel):
    strategy: Literal["topofeedback_v2", "badge"]


class FeedbackActionRequest(BaseModel):
    action: Literal[
        "accept_candidate",
        "reject_candidate",
        "add_wall",
        "delete_wall",
        "add_opening",
        "delete_opening",
    ]
    candidate_id: Optional[str] = None
    wall_id: Optional[str] = None
    opening_id: Optional[str] = None
    x1: Optional[float] = None
    y1: Optional[float] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    opening_kind: Literal["door", "window"] = "door"
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    wall_height_m: float = Field(default=2.8, ge=1.8, le=5.0)


def _find_or_create_node(session: AnalysisSession, x: float, y: float, snap_px: float = 14.0) -> JunctionNode:
    best = None
    best_d = snap_px
    for n in session.plan.nodes:
        d = math.hypot(n.x - x, n.y - y)
        if d <= best_d:
            best_d = d
            best = n
    if best is not None:
        return best
    new_node = JunctionNode(
        id=f"nu_{uuid.uuid4().hex[:6]}",
        x=round(float(x), 1),
        y=round(float(y), 1),
        kind="endpoint",
    )
    session.plan.nodes.append(new_node)
    return new_node


@app.get("/")
def serve_index() -> FileResponse:
    idx = STATIC_DIR / "index.html"
    if not idx.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(idx))


@app.get("/api/health")
def api_health() -> dict:
    return {
        "status": "ok",
        "stage": "Stage 5 — Interactive 2D/3D Web Studio & Live HITL ACL",
        "runtime": "Local CPU (OpenCV + Vectorizer + Shapely + Online DER++ CL + Three.js 3D)",
        "active_sessions": len(SESSIONS),
        "cl_memory": EDGE_MODEL.stats(),
    }


@app.get("/api/samples")
def api_samples() -> dict:
    clean = [
        {k: v for k, v in s.items() if not k.startswith("_")}
        for s in list_demo_samples()
    ]
    return {"samples": clean}


@app.post("/api/analyze/sample")
def api_analyze_sample(req: SampleAnalyzeRequest) -> dict:
    try:
        title, style, can_bgr, plan = load_demo_sample_plan(req.sample_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    sess, payload = create_session_from_result(title, style, can_bgr, plan, req.strategy, EDGE_MODEL)
    SESSIONS[sess.session_id] = sess
    return payload


@app.post("/api/analyze/upload")
async def api_analyze_upload(
    file: UploadFile = File(...),
    strategy: Literal["topofeedback_v2", "badge"] = Form("topofeedback_v2"),
    sensitivity: float = Form(1.0),
    auto_deskew: bool = Form(True),
) -> dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        title, style, can_bgr, plan = analyze_uploaded_bytes(
            file.filename or "sketch.png",
            raw,
            sensitivity=max(0.4, min(2.2, sensitivity)),
            auto_deskew=auto_deskew,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sess, payload = create_session_from_result(title, style, can_bgr, plan, strategy, EDGE_MODEL)
    SESSIONS[sess.session_id] = sess
    return payload


@app.post("/api/session/{session_id}/strategy")
def api_switch_strategy(session_id: str, req: StrategySwitchRequest) -> dict:
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    sess.strategy = req.strategy
    return refresh_session_state(sess, EDGE_MODEL)


@app.post("/api/session/{session_id}/feedback")
def api_apply_feedback(session_id: str, req: FeedbackActionRequest) -> dict:
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    if req.action in ("accept_candidate", "reject_candidate"):
        cand = next((c for c in sess.candidates if c["id"] == req.candidate_id), None)
        if cand is None:
            raise HTTPException(status_code=404, detail="Candidate edge not found.")
        pair_key = tuple(sorted((cand["source"], cand["target"])))
        if req.action == "accept_candidate":
            sess.plan.walls.append(
                WallEdge(
                    id=f"w_hitl_{uuid.uuid4().hex[:6]}",
                    source=cand["source"],
                    target=cand["target"],
                    thickness=6.0,
                    confidence=1.0,
                    verified=True,
                )
            )
            EDGE_MODEL.record_and_update(
                edge_feat=cand["feature"],
                label=1,
                style_domain=sess.style_domain,
                strategy=sess.strategy,
                elapsed_sec=req.elapsed_sec,
            )
        else:
            sess.rejected_pairs.add(pair_key)
            EDGE_MODEL.record_and_update(
                edge_feat=cand["feature"],
                label=0,
                style_domain=sess.style_domain,
                strategy=sess.strategy,
                elapsed_sec=req.elapsed_sec,
            )
        sess.edit_log.append(
            {
                "action": req.action,
                "candidate_id": req.candidate_id,
                "strategy": sess.strategy,
                "elapsed_sec": req.elapsed_sec,
            }
        )

    elif req.action == "add_wall":
        if None in (req.x1, req.y1, req.x2, req.y2):
            raise HTTPException(status_code=400, detail="x1, y1, x2, y2 required for add_wall.")
        if math.hypot(req.x2 - req.x1, req.y2 - req.y1) < 8.0:
            raise HTTPException(status_code=400, detail="Wall segment too short (<8px).")
        n1 = _find_or_create_node(sess, req.x1, req.y1)
        n2 = _find_or_create_node(sess, req.x2, req.y2)
        if n1.id != n2.id:
            sess.plan.walls.append(
                WallEdge(
                    id=f"w_usr_{uuid.uuid4().hex[:6]}",
                    source=n1.id,
                    target=n2.id,
                    thickness=6.5,
                    confidence=1.0,
                    verified=True,
                )
            )
            # Record positive geometric wall feature into CL memory
            length = math.hypot(n2.x - n1.x, n2.y - n1.y)
            diag = math.hypot(sess.plan.width, sess.plan.height)
            ang = math.atan2(n2.y - n1.y, n2.x - n1.x)
            feat = [
                length / max(1.0, diag),
                math.cos(ang),
                math.sin(ang),
                0.0,
                6.5 / 20.0,
                0.5,
                0.5,
                0.5 * (n1.x + n2.x) / max(1, sess.plan.width),
                0.5 * (n1.y + n2.y) / max(1, sess.plan.height),
                1.0,
            ]
            EDGE_MODEL.record_and_update(feat, 1, sess.style_domain, sess.strategy, req.elapsed_sec)
            sess.edit_log.append({"action": "add_wall", "elapsed_sec": req.elapsed_sec})

    elif req.action == "delete_wall":
        before = len(sess.plan.walls)
        sess.plan.walls = [w for w in sess.plan.walls if w.id != req.wall_id]
        if len(sess.plan.walls) == before:
            raise HTTPException(status_code=404, detail="Wall ID not found.")
        # Prune orphaned nodes with zero incident walls
        used_ids = {w.source for w in sess.plan.walls} | {w.target for w in sess.plan.walls}
        sess.plan.nodes = [n for n in sess.plan.nodes if n.id in used_ids]
        sess.edit_log.append({"action": "delete_wall", "wall_id": req.wall_id, "elapsed_sec": req.elapsed_sec})

    elif req.action == "add_opening":
        if req.x1 is None or req.y1 is None:
            raise HTTPException(status_code=400, detail="x1, y1 required for add_opening.")
        # Snap orientation to nearest wall
        angle_deg = 0.0
        nmap = sess.plan.node_map()
        best_d = 1e9
        for w in sess.plan.walls:
            a, b = nmap.get(w.source), nmap.get(w.target)
            if not a or not b:
                continue
            mx, my = 0.5 * (a.x + b.x), 0.5 * (a.y + b.y)
            d = math.hypot(mx - req.x1, my - req.y1)
            if d < best_d:
                best_d = d
                angle_deg = math.degrees(math.atan2(b.y - a.y, b.x - a.x))
        sess.plan.openings.append(
            OpeningElement(
                id=f"op_{uuid.uuid4().hex[:6]}",
                kind="door" if req.opening_kind == "door" else "window",
                x=round(float(req.x1), 1),
                y=round(float(req.y1), 1),
                width=32.0 if req.opening_kind == "door" else 44.0,
                angle_deg=round(angle_deg, 1),
                verified=True,
            )
        )
        sess.edit_log.append({"action": f"add_{req.opening_kind}", "elapsed_sec": req.elapsed_sec})

    elif req.action == "delete_opening":
        sess.plan.openings = [o for o in sess.plan.openings if o.id != req.opening_id]
        sess.edit_log.append({"action": "delete_opening", "opening_id": req.opening_id, "elapsed_sec": req.elapsed_sec})

    return refresh_session_state(sess, EDGE_MODEL, wall_height_m=req.wall_height_m)


@app.get("/api/session/{session_id}/export/obj")
def api_export_obj(session_id: str) -> PlainTextResponse:
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    headers = {"Content-Disposition": f'attachment; filename="{sess.plan.image_id}_3d.obj"'}
    return PlainTextResponse(sess.obj_text, media_type="text/plain", headers=headers)


@app.get("/api/session/{session_id}/export/json")
def api_export_json(session_id: str) -> JSONResponse:
    import json
    from ai_engine.topology import validate_topology

    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    topo = validate_topology(sess.plan)
    final_elapsed = sess.edit_log[-1]["elapsed_sec"] if sess.edit_log else 0.0
    accepts = sum(1 for e in sess.edit_log if e.get("action") == "accept_candidate")
    rejects = sum(1 for e in sess.edit_log if e.get("action") == "reject_candidate")

    # Auto-log clean pilot user study session to docs/stage5_user_study/pilot_sessions.jsonl
    study_log = Path(__file__).resolve().parent.parent / "docs" / "stage5_user_study" / "pilot_sessions.jsonl"
    study_log.parent.mkdir(parents=True, exist_ok=True)
    summary_row = {
        "session_id": sess.session_id,
        "title": sess.title,
        "style_domain": sess.style_domain,
        "strategy": sess.strategy,
        "initial_tvr": round(sess.initial_tvr, 4),
        "final_tvr": round(topo.topological_validity_rate, 4),
        "tvr_gain": round(topo.topological_validity_rate - sess.initial_tvr, 4),
        "num_rooms": len(sess.plan.rooms),
        "dangling_errors": topo.dangling_wall_count,
        "num_edits": len(sess.edit_log),
        "accepted_bridges": accepts,
        "rejected_bridges": rejects,
        "final_elapsed_sec": final_elapsed,
        "edit_log": sess.edit_log,
        "weight_drift_l2": EDGE_MODEL.stats().get("weight_drift_l2", 0.0),
    }
    with study_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary_row, ensure_ascii=False) + "\n")

    payload = {
        **summary_row,
        "cl_memory": EDGE_MODEL.stats(),
        "plan_graph": sess.plan.model_dump(),
    }
    headers = {"Content-Disposition": f'attachment; filename="study_{sess.strategy}_{sess.plan.image_id}.json"'}
    return JSONResponse(payload, headers=headers)


@app.post("/api/memory/reset")
def api_reset_memory() -> dict:
    EDGE_MODEL.reset()
    return {"status": "reset", "cl_memory": EDGE_MODEL.stats()}
