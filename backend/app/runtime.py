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


class SwiGLUBlock(nn.Module):
    """Parameterized gated feed-forward block used by the SwiGLU node."""

    def __init__(self, in_features: int, hidden_features: int, out_features: int):
        super().__init__()
        self.gate = nn.Linear(in_features, hidden_features, bias=False)
        self.up = nn.Linear(in_features, hidden_features, bias=False)
        self.down = nn.Linear(hidden_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_seq_len: int, embed_dim: int):
        super().__init__()
        self.position = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.position[:, : x.shape[1], :]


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
            elif node.type == "positional_encoding":
                key = f"m{index}"
                self.ops[key] = LearnablePositionalEncoding(**module_params[node_id])
                self.module_labels[key] = f"PosEncoding ({node_id})"
                spec["module"] = key
                spec["source"] = sources[(node_id, "in")]
            elif node.type == "layer_norm":
                key = f"m{index}"
                self.ops[key] = nn.LayerNorm(**module_params[node_id])
                self.module_labels[key] = f"LayerNorm ({node_id})"
                spec["module"] = key
                spec["source"] = sources[(node_id, "in")]
            elif node.type in {"relu", "gelu", "silu", "tanh", "sigmoid", "flatten"}:
                spec["source"] = sources[(node_id, "in")]
            elif node.type == "swiglu":
                key = f"m{index}"
                self.ops[key] = SwiGLUBlock(**module_params[node_id])
                self.module_labels[key] = f"SwiGLU ({node_id})"
                spec["module"] = key
                spec["source"] = sources[(node_id, "in")]
            elif node.type == "attention":
                key = f"m{index}"
                params = module_params[node_id]
                self.ops[key] = nn.MultiheadAttention(
                    embed_dim=params["embed_dim"],
                    num_heads=params["num_heads"],
                    dropout=params["dropout"],
                    batch_first=True,
                )
                self.ops[key].causal_enabled = bool(params.get("causal", False))
                self.module_labels[key] = f"Attention ({node_id})"
                spec["module"] = key
                spec["source"] = sources[(node_id, "in")]
            elif node.type == "encoder":
                key = f"m{index}"
                params = module_params[node_id]
                self.ops[key] = nn.TransformerEncoderLayer(
                    d_model=params["embed_dim"],
                    nhead=params["num_heads"],
                    dim_feedforward=params["ff_dim"],
                    dropout=params["dropout"],
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.module_labels[key] = f"Encoder ({node_id})"
                spec["module"] = key
                spec["source"] = sources[(node_id, "in")]
            elif node.type == "decoder":
                key = f"m{index}"
                params = module_params[node_id]
                self.ops[key] = nn.TransformerDecoderLayer(
                    d_model=params["embed_dim"],
                    nhead=params["num_heads"],
                    dim_feedforward=params["ff_dim"],
                    dropout=params["dropout"],
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.module_labels[key] = f"Decoder ({node_id})"
                spec["module"] = key
                spec["source_tgt"] = sources[(node_id, "tgt")]
                spec["source_memory"] = sources[(node_id, "memory")]
            elif node.type == "add":
                spec["source_a"] = sources[(node_id, "a")]
                spec["source_b"] = sources[(node_id, "b")]
            elif node.type == "output":
                self.output_node_id = node_id
                spec["source"] = sources[(node_id, "in")]
            elif node.type in {"loss", "optimizer"}:
                continue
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
            elif node_type == "gelu":
                values[node_id] = F.gelu(values[spec["source"]])
            elif node_type == "silu":
                values[node_id] = F.silu(values[spec["source"]])
            elif node_type == "tanh":
                values[node_id] = torch.tanh(values[spec["source"]])
            elif node_type == "sigmoid":
                values[node_id] = torch.sigmoid(values[spec["source"]])
            elif node_type == "swiglu":
                values[node_id] = self.ops[spec["module"]](values[spec["source"]])
            elif node_type == "positional_encoding":
                values[node_id] = self.ops[spec["module"]](values[spec["source"]])
            elif node_type == "layer_norm":
                values[node_id] = self.ops[spec["module"]](values[spec["source"]])
            elif node_type == "attention":
                source = values[spec["source"]]
                attention_op = self.ops[spec["module"]]
                if getattr(attention_op, "causal_enabled", False):
                    length = source.shape[1]
                    causal_mask = torch.triu(
                        torch.ones(length, length, dtype=torch.bool, device=source.device),
                        diagonal=1,
                    )
                    attended, _ = attention_op(
                        source, source, source, need_weights=False, attn_mask=causal_mask
                    )
                else:
                    attended, _ = attention_op(
                        source, source, source, need_weights=False
                    )
                values[node_id] = attended
            elif node_type == "encoder":
                values[node_id] = self.ops[spec["module"]](values[spec["source"]])
            elif node_type == "decoder":
                values[node_id] = self.ops[spec["module"]](
                    values[spec["source_tgt"]],
                    values[spec["source_memory"]],
                )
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

    if output.dim() == 3 and last_dim > 1:
        probabilities = torch.softmax(output, dim=-1)
        confidence, predicted = probabilities.max(dim=-1)
        names = [f"token_{index}" for index in range(last_dim)]
        preview = []
        for sample_index in range(min(batch_size, 2)):
            for position in range(min(int(output.shape[1]), 4)):
                item = {
                    "sampleIndex": sample_index,
                    "sequencePosition": position,
                    "predictedClass": names[int(predicted[sample_index, position])],
                    "confidence": round(float(confidence[sample_index, position].item()), 6),
                }
                if labels and sample_index < len(labels):
                    item["actualLabel"] = labels[sample_index]
                preview.append(item)
        return {
            "type": "language_model",
            "name": f"下一 Token 预测（{last_dim} 词表）",
            "numClasses": last_dim,
            "classNames": names,
            "preview": preview,
        }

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
    if compute_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if compute_device == "cuda" or compute_device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ValueError("当前环境没有可用的 CUDA 设备，请选择本地 CPU。")
        if compute_device.startswith("cuda:"):
            try:
                index = int(compute_device.split(":", 1)[1])
                torch.cuda.get_device_properties(index)
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"CUDA 设备 {compute_device} 不可用。") from exc
        return torch.device(compute_device)
    raise ValueError(f"不支持的计算设备：{compute_device}")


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
