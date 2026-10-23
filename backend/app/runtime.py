"""Real PyTorch model construction and forward execution.

This module is imported only by the isolated worker process.  It receives a
validated graph specification, optionally loads an uploaded numeric sample,
instantiates actual ``torch.nn`` modules and runs a real forward pass.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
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
        self.module_labels: dict[str, str] = {}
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
                self.module_labels[key] = f"Linear ({node_id})"
                spec["module"] = key
                spec["source"] = sources[(node_id, "in")]
            elif node.type == "conv2d":
                key = f"m{index}"
                self.ops[key] = nn.Conv2d(**module_params[node_id])
                self.module_labels[key] = f"Conv2D ({node_id})"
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


def _class_names(labels: list[Any] | None, num_classes: int) -> list[str]:
    if labels:
        unique: list[Any] = []
        seen = set()
        for label in labels:
            key = (type(label).__name__, str(label))
            if key not in seen:
                seen.add(key)
                unique.append(label)
        if len(unique) == num_classes:
            return [str(label) for label in unique]
    return [f"类别 {index}" for index in range(num_classes)]


def _task_preview(output: torch.Tensor, labels: list[Any] | None) -> dict[str, Any]:
    if output.dim() == 0:
        output = output.reshape(1, 1)
    batch_size = int(output.shape[0]) if output.dim() > 0 else 1
    last_dim = int(output.shape[-1]) if output.dim() > 1 else 0

    if last_dim > 1:
        probabilities = torch.softmax(output.reshape(batch_size, -1), dim=1)
        confidence, predicted = probabilities.max(dim=1)
        names = _class_names(labels, last_dim)
        preview = []
        for index in range(min(batch_size, 8)):
            item = {
                "sampleIndex": index,
                "predictedClass": names[int(predicted[index])],
                "confidence": round(float(confidence[index].item()), 6),
            }
            if labels and index < len(labels):
                item["actualLabel"] = labels[index]
            preview.append(item)
        return {
            "type": "classification",
            "name": f"{last_dim} 分类",
            "numClasses": last_dim,
            "classNames": names,
            "preview": preview,
        }

    values = output.detach().cpu().reshape(-1)
    preview = []
    for index in range(min(len(values), 8)):
        item: dict[str, Any] = {
            "sampleIndex": index,
            "prediction": round(float(values[index].item()), 6),
        }
        if labels and index < len(labels):
            item["actualLabel"] = labels[index]
        preview.append(item)
    return {
        "type": "regression",
        "name": "回归",
        "outputValues": int(values.numel()),
        "preview": preview,
    }


def _uploaded_tensor(
    model: DynamicGraphModel,
    uploaded_data: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    array = uploaded_data.get("array")
    meta = uploaded_data.get("meta", {})
    if not isinstance(array, np.ndarray):
        raise ValueError("上传数据格式无效。")
    tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device)
    expected_tail = tuple(model.input_shape[1:])
    actual_tail = tuple(tensor.shape[1:])
    if tensor.ndim < 2 or actual_tail != expected_tail:
        raise ValueError(
            f"上传数据形状 {list(tensor.shape)} 与模型输入 [batch, {', '.join(map(str, expected_tail))}] 不兼容。"
        )
    if tensor.shape[0] < 1:
        raise ValueError("上传数据至少需要 1 个样本。")
    source = {
        "inputSource": "imported",
        "inputFilename": meta.get("filename", "uploaded-data"),
        "inputKind": meta.get("kind", "tabular"),
        "batchSize": int(tensor.shape[0]),
        "dataNotice": "当前使用的是导入数据。",
        "labels": meta.get("labels"),
    }
    return tensor, source


def resolve_device(compute_device: str = "cpu") -> torch.device:
    if compute_device == "cpu":
        return torch.device("cpu")
    if compute_device in {"cuda", "auto"} and torch.cuda.is_available():
        return torch.device("cuda")
    if compute_device == "auto":
        return torch.device("cpu")
    raise ValueError("当前环境没有可用的 CUDA 设备，请选择本地 CPU。")


def execute_graph(
    graph: GraphDocument,
    uploaded_data: dict[str, Any] | None = None,
    compute_device: str = "cpu",
) -> dict[str, Any]:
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
    try:
        device = resolve_device(compute_device)
    except ValueError as exc:
        return {
            "success": False,
            "status": "error",
            "error": str(exc),
            "errors": [],
            "warnings": inference["warnings"],
            "parameterCount": inference["parameterCount"],
            "outputShape": None,
            "elapsedMs": 0,
        }
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    model = DynamicGraphModel(graph, topo, module_params).to(device)
    model.eval()

    if uploaded_data is not None:
        try:
            input_tensor, source = _uploaded_tensor(model, uploaded_data, device)
        except ValueError as exc:
            return {
                "success": False,
                "status": "error",
                "error": str(exc),
                "errors": [],
                "warnings": inference["warnings"],
                "parameterCount": inference["parameterCount"],
                "outputShape": None,
                "elapsedMs": 0,
            }
    else:
        input_tensor = torch.randn(model.input_shape, device=device)
        source = {
            "inputSource": "random",
            "inputFilename": None,
            "inputKind": "random",
            "batchSize": int(input_tensor.shape[0]),
            "dataNotice": "当前使用的是随机示例数据。请上传自己的数据以获得真实输入。",
            "labels": None,
        }

    forward_started = time.perf_counter()
    with torch.inference_mode():
        output = model(input_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = round((time.perf_counter() - forward_started) * 1000, 3)
    total_ms = round((time.perf_counter() - started) * 1000, 3)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    task = _task_preview(output, source.get("labels"))

    result = {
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
        "task": task,
        "message": "PyTorch 前向传播执行成功。",
    }
    result.update({key: value for key, value in source.items() if key != "labels"})
    return result
