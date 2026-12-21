"""Command-line entry point for Stage 1 local CPU preprocessing and SVG/graph auditing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from ai_engine.data.cubicasa_parser import parse_cubicasa_svg
from ai_engine.metrics import ResourceMonitor
from ai_engine.preprocessing import preprocess_floorplan_image
from ai_engine.schemas import PreprocessConfig
from ai_engine.topology import validate_topology
from ai_engine.visualize import render_plan_overlay


def main() -> None:
    parser = argparse.ArgumentParser(description="Sketch2Model Stage 1 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preprocess", help="Preprocess a floor plan image/photo via OpenCV.")
    p_pre.add_argument("--image", required=True, help="Input image path")
    p_pre.add_argument("--output-dir", required=True, help="Output directory")
    p_pre.add_argument("--size", type=int, default=512, help="Canonical canvas size")
    p_pre.add_argument("--no-deskew", action="store_true", help="Disable paper perspective deskew")

    p_svg = sub.add_parser("parse-svg", help="Parse a CubiCasa5K model.svg into PlanGraph + topology report.")
    p_svg.add_argument("--svg", required=True, help="Input model.svg path")
    p_svg.add_argument("--output-dir", required=True, help="Output directory")
    p_svg.add_argument("--size", type=int, default=512, help="Canonical canvas size")

    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    monitor = ResourceMonitor()

    if args.command == "preprocess":
        cfg = PreprocessConfig(target_size=args.size, auto_deskew=not args.no_deskew)
        with monitor.track("cpu") as sys_holder:
            canonical, meta = preprocess_floorplan_image(args.image, config=cfg)
        ok, buf = cv2.imencode(".png", canonical)
        if ok:
            buf.tofile(str(out_dir / "preprocessed.png"))
        summary = {
            "preprocess": meta.model_dump(),
            "system": sys_holder["metrics"].model_dump(),
        }
        (out_dir / "preprocess_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))

    elif args.command == "parse-svg":
        with monitor.track("cpu") as sys_holder:
            sample = parse_cubicasa_svg(args.svg, target_size=args.size)
            topo = validate_topology(sample.plan_graph)
        sample.plan_graph.save_json(out_dir / "plan_graph.json")
        render_plan_overlay(sample.plan_graph, report=topo, output_path=out_dir / "plan_overlay.png")
        summary = {
            "image_id": sample.image_id,
            "topology": topo.model_dump(),
            "system": sys_holder["metrics"].model_dump(),
        }
        (out_dir / "topology_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
