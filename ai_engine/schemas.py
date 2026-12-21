"""Standardized data contracts for Sketch2Model 2D plans, graphs, topology, and metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field


JunctionKind = Literal["endpoint", "corner", "t_junction", "x_junction", "unknown"]
OpeningKind = Literal["door", "window"]
ViolationKind = Literal[
    "dangling_wall",
    "unhosted_opening",
    "unclosed_room",
    "isolated_node",
    "zero_length_wall",
    "crossing_walls",
]


class JunctionNode(BaseModel):
    """A 2D structural junction or wall endpoint in pixel coordinates."""

    id: str
    x: float
    y: float
    kind: JunctionKind = "unknown"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    uncertainty: float = Field(default=0.0, ge=0.0)
    verified: bool = False


class WallEdge(BaseModel):
    """A wall segment connecting two junction nodes."""

    id: str
    source: str
    target: str
    thickness: float = Field(default=6.0, gt=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    uncertainty: float = Field(default=0.0, ge=0.0)
    verified: bool = False


class OpeningElement(BaseModel):
    """A door or window located along a wall segment."""

    id: str
    kind: OpeningKind
    x: float
    y: float
    width: float = Field(default=30.0, gt=0.0)
    height: float = Field(default=10.0, gt=0.0)
    angle_deg: float = 0.0
    host_wall_id: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    uncertainty: float = Field(default=0.0, ge=0.0)
    verified: bool = False


class RoomPolygon(BaseModel):
    """An enclosed architectural space extracted from the wall graph."""

    id: str
    label: str = "room"
    polygon: List[Tuple[float, float]]
    area_px: float = Field(default=0.0, ge=0.0)
    is_closed: bool = True
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    uncertainty: float = Field(default=0.0, ge=0.0)
    verified: bool = False


class TopologyViolation(BaseModel):
    """A detected geometric or topological inconsistency in a floor plan graph."""

    kind: ViolationKind
    element_ids: List[str] = Field(default_factory=list)
    severity: float = Field(default=1.0, ge=0.0, le=1.0)
    description: str
    location: Optional[Tuple[float, float]] = None


class TopologyReport(BaseModel):
    """Summary of topological validity and structural errors for a PlanGraph."""

    num_nodes: int
    num_walls: int
    num_openings: int
    num_rooms: int
    dangling_wall_count: int
    unhosted_opening_count: int
    crossing_wall_count: int
    isolated_node_count: int
    closed_wall_ratio: float = Field(ge=0.0, le=1.0)
    hosted_opening_ratio: float = Field(ge=0.0, le=1.0)
    non_crossing_ratio: float = Field(ge=0.0, le=1.0)
    topological_validity_rate: float = Field(ge=0.0, le=1.0)
    violations: List[TopologyViolation] = Field(default_factory=list)


class PlanGraph(BaseModel):
    """Editable 2D vector and topological representation of an architectural floor plan."""

    image_id: str
    width: int
    height: int
    nodes: List[JunctionNode] = Field(default_factory=list)
    walls: List[WallEdge] = Field(default_factory=list)
    openings: List[OpeningElement] = Field(default_factory=list)
    rooms: List[RoomPolygon] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def node_map(self) -> Dict[str, JunctionNode]:
        return {n.id: n for n in self.nodes}

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> "PlanGraph":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class PreprocessConfig(BaseModel):
    """Configuration for OpenCV sketch/photo preprocessing."""

    target_size: int = Field(default=512, ge=128)
    auto_deskew: bool = True
    min_paper_area_ratio: float = Field(default=0.25, gt=0.0, lt=1.0)
    normalize_illumination: bool = True
    clahe_clip_limit: float = Field(default=2.0, gt=0.0)
    clahe_grid_size: int = Field(default=8, ge=2)
    pad_value: int = Field(default=255, ge=0, le=255)


class PreprocessResult(BaseModel):
    """Metadata produced by the OpenCV preprocessing pipeline."""

    input_path: Optional[str] = None
    original_width: int
    original_height: int
    target_size: int
    scale: float
    pad_left: int
    pad_top: int
    perspective_corrected: bool
    illumination_normalized: bool
    elapsed_sec: float


class ClassScore(BaseModel):
    """Per-class precision, recall, F1, and IoU."""

    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    iou: float = Field(ge=0.0, le=1.0)


class SegmentationMetrics(BaseModel):
    """Semantic segmentation summary across structural floor plan classes."""

    per_class: Dict[str, ClassScore]
    macro_f1: float = Field(ge=0.0, le=1.0)
    mean_iou: float = Field(ge=0.0, le=1.0)


class GraphMetrics(BaseModel):
    """Graph-level evaluation comparing predicted and ground-truth PlanGraphs."""

    node_precision: float = Field(ge=0.0, le=1.0)
    node_recall: float = Field(ge=0.0, le=1.0)
    node_f1: float = Field(ge=0.0, le=1.0)
    edge_precision: float = Field(ge=0.0, le=1.0)
    edge_recall: float = Field(ge=0.0, le=1.0)
    edge_f1: float = Field(ge=0.0, le=1.0)
    opening_precision: float = Field(ge=0.0, le=1.0)
    opening_recall: float = Field(ge=0.0, le=1.0)
    opening_f1: float = Field(ge=0.0, le=1.0)
    topological_validity_rate: float = Field(ge=0.0, le=1.0)


class SystemMetrics(BaseModel):
    """Runtime and resource telemetry recorded during experiments."""

    elapsed_sec: float = Field(ge=0.0)
    peak_ram_mb: float = Field(ge=0.0)
    peak_vram_mb: float = Field(default=0.0, ge=0.0)
    device: str = "cpu"
