"""Manifest schema and loader for the Real Hand-Drawn Floor Plan Benchmark (D_real).

Enforces strict separation from synthetic sketches (D_syn) and tracks author/style
groupings so cross-user generalization and forgetting can be reported separately.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


SplitKind = Literal["adapt", "test", "holdout_user"]


class RealSketchEntry(BaseModel):
    """Single real hand-drawn floor plan photo and its ground-truth annotation paths."""

    sample_id: str
    author_id: str
    drawing_medium: str = "pen_on_white"  # e.g. pen_on_white, pencil_on_grid, marker
    image_path: str
    graph_json_path: Optional[str] = None
    mask_png_path: Optional[str] = None
    split: SplitKind = "test"
    notes: str = ""


class RealSketchManifest(BaseModel):
    """Collection of real hand-drawn floor plans organized by author and split."""

    dataset_name: str = "Sketch2Model-RealHandDrawn"
    version: str = "0.1"
    entries: List[RealSketchEntry] = Field(default_factory=list)

    def by_split(self, split: SplitKind) -> List[RealSketchEntry]:
        return [e for e in self.entries if e.split == split]

    def by_author(self) -> Dict[str, List[RealSketchEntry]]:
        grouped: Dict[str, List[RealSketchEntry]] = {}
        for e in self.entries:
            grouped.setdefault(e.author_id, []).append(e)
        return grouped

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> "RealSketchManifest":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
