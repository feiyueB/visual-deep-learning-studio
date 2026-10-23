"""Real PyTorch model construction and forward execution.

This module is imported only by the isolated worker process.  It receives a
validated graph specification, instantiates actual ``torch.nn`` modules and
runs a real forward pass on a random input tensor.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_engine import build_node_config, infer_graph, parse_input_shape
from .schemas import GraphDocument


class DynamicGraphModel(nn.Module):
    """A real nn.Module assembled from the visual graph's topological order."""

    def __init__(self, graph: GraphDocument, topo: list[str], module_params: dict[str, dict[str, int]]):
        super().__init__()
        self.input_shape = (1,)
        self.output_node_id = ""
        node_by_id = {node.id: node for node in graph.nodes}
        sources: dict[tuple[str, str], str] = {}
        for edge in graph.edges:
            source_handle = edge.sourceHandle or "out"
            target_handle = edge.targetHandle or "in"
            sources[(edge.target, target_handle)] = edge.source

        self.ops = nn.ModuleDict()
        self.specs: list[dict[str, Any]] = []

        for index, node_id in enumerate(topo):
            node = node_by_id.get(node_id)
            if node is None:
                continue
            spec: dict[str, Any] = {"id": node_id, "type": node.type}
            if node.type == "input":
                shape = parse_input_shape(node.data.params.get("shape", "784"))
                self.input_shape = (1, *shape)
            elif node.type == "linear":
                key = f"m{index}"
                self.ops[key] = nn.Linear(**module_params[node_id])
                spec["module"] = key
                spec["source"] = sources[(node_id, "in")]
            elif node.type == "conv2d":
                key = f"m{index}"
                self.ops[key] = nn.Conv2d(**module_params[node_id])
                spec["module"] = key
                spec["source"] = sources[(node_id, "in")]
            elif node.type == "relu":
                spec["source"] = sources[(node_id, "in")]
            elif node.type == "flatten":
                spec["source"] = sources[(node_id, "in")]
            elif node.type == "add":
                spec["source_a"] = sources[(node_id, "a")]
                spec["source_b"] = sources[(node_id, "b")]
            elif node.type == "output":
                self.output_node_id = node_id
                spec["source"] = sources[(node_id, "in")]
            self.specs.append(spec)

        if not self.output_node_id:
            raise ValueError("图中缺少 Output 节点。")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values: dict[str, torch.Tensor] = {}
        for spec in self.specs:
            node_id = spec["id"]
            node_type = spec["type"]
            if node_type == "input":
                values[node_id] = x
            elif node_type == "linear":
                values[node_id] = self.ops[spec["module"]](values[spec["source"]])
            elif node_type == "conv2d":
                values[node_id] = self.ops[spec["module"]](values[spec["source"]])
            elif node_type == "relu":
                values[node_id] = F.relu(values[spec["source"]])
            elif node_type == "flatten":
                values[node_id] = torch.flatten(values[spec["source"]], start_dim=1)
            elif node_type == "add":
                values[node_id] = values[spec["source_a"]] + values[spec["source_b"]]
            elif node_type == "output":
                values[node_id] = values[spec["source"]]
        return values[self.output_node_id]


def _tensor_summary(tensor: torch.Tensor, preview: int = 10) -> dict[str, Any]:
    flat = tensor.detach().cpu().reshape(-1)
    count = flat.numel()
    sample = flat[:preview].tolist()
    sample = [round(float(value), 6) for value in sample]
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "elements": int(count),
        "min": round(float(flat.min().item()), 6) if count else None,
        "max": round(float(flat.max().item()), 6) if count else None,
        "mean": round(float(flat.mean().item()), 6) if count else None,
        "preview": sample,
    }


def execute_graph(graph: GraphDocument) -> dict[str, Any]:
    """Validate, build and execute a real PyTorch forward pass."""
    inference = infer_graph(graph)
    if not inference["valid"]:
        first = inference["errors"][0]["message"] if inference["errors"] else "计算图无效。"
        return {
            "success": False,
            "status": "error",
            "error": first,
            "errors": inference["errors"],
            "warnings": inference["warnings"],
            "parameterCount": inference["parameterCount"],
            "outputShape": None,
            "elapsedMs": 0,
        }

    topo, module_params = build_node_config(graph, inference)
    started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    model = DynamicGraphModel(graph, topo, module_params).to(device)
    model.eval()
    input_tensor = torch.randn(model.input_shape, device=device)
    forward_started = time.perf_counter()
    with torch.inference_mode():
        output = model(input_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = round((time.perf_counter() - forward_started) * 1000, 3)
    total_ms = round((time.perf_counter() - started) * 1000, 3)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    return {
        "success": True,
        "status": "success",
        "error": None,
        "errors": [],
        "warnings": inference["warnings"],
        "device": str(device),
        "outputShape": list(output.shape),
        "outputDtype": str(output.dtype).replace("torch.", ""),
        "parameterCount": int(parameter_count),
        "elapsedMs": elapsed_ms,
        "totalMs": total_ms,
        "inputSummary": _tensor_summary(input_tensor),
        "outputSummary": _tensor_summary(output),
        "message": "PyTorch 前向传播执行成功。",
    }
