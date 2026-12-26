"""Stage 5 unit & integration tests for the Sketch2Model interactive 2D/3D web studio."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from web_app.analyzer import OnlineContinualEdgeModel
from web_app.server import app


def test_webapp_health_index_and_samples():
    client = TestClient(app)
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "Sketch2Model Studio" in r_idx.text

    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.json()["status"] == "ok"

    r_s = client.get("/api/samples")
    assert r_s.status_code == 200
    samples = r_s.json()["samples"]
    assert len(samples) >= 2
    assert any(s["id"] == "demo_sketch_pen" for s in samples)


def test_webapp_sample_analysis_hitl_feedback_and_3d_obj_export(tmp_path, monkeypatch):
    # Isolate continual learning memory file inside tmp_path so tests never pollute real memory
    isolated_model = OnlineContinualEdgeModel(memory_path=tmp_path / "cl_mem.json")
    monkeypatch.setattr("web_app.server.EDGE_MODEL", isolated_model)

    client = TestClient(app)
    r = client.post("/api/analyze/sample", json={"sample_id": "demo_sketch_pen", "strategy": "topofeedback_v2"})
    assert r.status_code == 200
    data = r.json()
    sid = data["session_id"]
    assert len(data["plan_graph"]["walls"]) >= 8
    assert data["mesh_stats"]["num_faces"] > 50
    assert len(data["candidates"]) >= 1

    # Switch strategy live to BADGE and back to TopoFeedback v2
    r_sw = client.post(f"/api/session/{sid}/strategy", json={"strategy": "badge"})
    assert r_sw.status_code == 200
    assert r_sw.json()["strategy"] == "badge"
    r_sw2 = client.post(f"/api/session/{sid}/strategy", json={"strategy": "topofeedback_v2"})
    assert r_sw2.status_code == 200

    # Accept the top-ranked candidate bridge -> updates 2D graph, 3D OBJ, and DER++ memory
    top_cand_id = r_sw2.json()["candidates"][0]["id"]
    walls_before = len(r_sw2.json()["plan_graph"]["walls"])
    r_fb = client.post(
        f"/api/session/{sid}/feedback",
        json={"action": "accept_candidate", "candidate_id": top_cand_id, "elapsed_sec": 3.4},
    )
    assert r_fb.status_code == 200
    fb_data = r_fb.json()
    assert len(fb_data["plan_graph"]["walls"]) == walls_before + 1
    assert fb_data["cl_memory"]["total_corrections"] == 1
    assert fb_data["cl_memory"]["accepted_bridges"] == 1
    assert fb_data["cl_memory"]["weight_drift_l2"] > 0.0

    # Manual wall draw + door placement + OBJ download
    r_add = client.post(
        f"/api/session/{sid}/feedback",
        json={"action": "add_wall", "x1": 120, "y1": 120, "x2": 220, "y2": 120, "elapsed_sec": 6.1},
    )
    assert r_add.status_code == 200
    assert len(r_add.json()["plan_graph"]["walls"]) == walls_before + 2

    r_obj = client.get(f"/api/session/{sid}/export/obj")
    assert r_obj.status_code == 200
    assert "v " in r_obj.text and "f " in r_obj.text

    r_json = client.get(f"/api/session/{sid}/export/json")
    assert r_json.status_code == 200
    assert len(r_json.json()["edit_log"]) == 2


def test_webapp_raster_png_upload_end_to_end(tmp_path, monkeypatch):
    isolated_model = OnlineContinualEdgeModel(memory_path=tmp_path / "cl_mem_up.json")
    monkeypatch.setattr("web_app.server.EDGE_MODEL", isolated_model)

    # Create a crisp synthetic two-room black-on-white floor plan PNG
    img = np.full((512, 512, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (80, 90), (430, 420), (20, 20, 20), thickness=7)
    cv2.line(img, (255, 90), (255, 420), (20, 20, 20), thickness=6)
    ok, png_buf = cv2.imencode(".png", img)
    assert ok

    client = TestClient(app)
    r = client.post(
        "/api/analyze/upload",
        files={"file": ("test_sketch.png", png_buf.tobytes(), "image/png")},
        data={"strategy": "topofeedback_v2", "sensitivity": "1.0", "auto_deskew": "false"},
    )
    assert r.status_code == 200
    out = r.json()
    assert len(out["plan_graph"]["walls"]) >= 4
    assert len(out["plan_graph"]["rooms"]) >= 1
    assert out["mesh_stats"]["num_faces"] > 20
