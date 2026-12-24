"""Pydantic request/response schemas for the studio API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class NodeData(BaseModel):
    model_config = ConfigDict(extra="ignore")

    params: dict[str, Any] = Field(default_factory=dict)
    label: str | None = None


class StudioNode(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=128)
    type: str = Field(min_length=1, max_length=32)
    position: dict[str, float] = Field(default_factory=lambda: {"x": 0.0, "y": 0.0})
    data: NodeData = Field(default_factory=NodeData)


class StudioEdge(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=128)
    source: str = Field(min_length=1, max_length=128)
    target: str = Field(min_length=1, max_length=128)
    sourceHandle: str | None = None
    targetHandle: str | None = None


class GraphDocument(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: int = 1
    name: str = Field(default="未命名模型", min_length=1, max_length=100)
    nodes: list[StudioNode] = Field(default_factory=list, max_length=64)
    edges: list[StudioEdge] = Field(default_factory=list, max_length=128)


class InferRequest(GraphDocument):
    pass


class RunRequest(GraphDocument):
    data_id: str | None = Field(default=None, max_length=64)
    compute_device: str = Field(default="auto", pattern=r"^(cpu|auto|cuda(:\d+)?)$")


class VisualizationRequest(GraphDocument):
    data_id: str = Field(min_length=32, max_length=32)
    epochs: int = Field(default=30, ge=1, le=100)
    learning_rate: float = Field(default=0.05, gt=0, le=1)
    compute_device: str = Field(default="auto", pattern=r"^(cpu|auto|cuda(:\d+)?)$")


class ExportRequest(GraphDocument):
    pass


class SaveRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    graph: GraphDocument


class ModelSummary(BaseModel):
    id: str
    name: str
    savedAt: str
    nodeCount: int
    edgeCount: int


class CustomModelSaveRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=300)
    graph: GraphDocument
