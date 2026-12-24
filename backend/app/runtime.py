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

from .compute import cuda_devices
from .graph_engine import build_node_config, infer_graph, parse_input_shape
from .schemas import GraphDocument
from .native import native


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


class SelfAttention(nn.MultiheadAttention):
    """将单输入注意力适配成普通计算图算子。"""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float, causal: bool = False):
        super().__init__(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.causal = causal

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = None
        if self.causal:
            length = x.shape[1]
            mask = torch.ones(length, length, dtype=torch.bool, device=x.device).triu_(1)
        return super().forward(x, x, x, need_weights=False, attn_mask=mask)[0]


_LAYERS = {
    "linear": (nn.Linear, "Linear"),
    "conv2d": (nn.Conv2d, "Conv2D"),
    "positional_encoding": (LearnablePositionalEncoding, "PosEncoding"),
    "layer_norm": (nn.LayerNorm, "LayerNorm"),
    "swiglu": (SwiGLUBlock, "SwiGLU"),
    "attention": (SelfAttention, "Attention"),
}
_FUNCTIONS = {
    "relu": F.relu, "gelu": F.gelu, "silu": F.silu, "tanh": torch.tanh,
    "sigmoid": torch.sigmoid, "flatten": nn.Flatten(start_dim=1), "add": torch.add,
}


class DynamicGraphModel(nn.Module):
    """构建时解析端口和算子，前向时仅传递张量。"""

    def __init__(self, graph: GraphDocument, topo: list[str], module_params: dict[str, dict[str, Any]]):
        super().__init__()
        self.ops = nn.ModuleDict()
        self.module_labels: dict[str, str] = {}
        nodes = {node.id: node for node in graph.nodes}
        sources = {(e.target, e.targetHandle or "in"): e.source for e in graph.edges}
        slots: dict[str, int] = {}
        calls = []
        output = None
        for index, node_id in enumerate(topo):
            node = nodes[node_id]
            kind = node.type
            if kind in {"loss", "optimizer"}:
                continue
            if kind == "input":
                self.input_shape = (1, *parse_input_shape(node.data.params.get("shape", "784")))
                slots[node_id] = 0
                continue
            if kind == "output":
                output = slots[sources[node_id, "in"]]
                continue

            ports = {"add": ("a", "b"), "decoder": ("tgt", "memory")}.get(kind, ("in",))
            inputs = [slots[sources[node_id, port]] for port in ports]
            if kind in _FUNCTIONS:
                op = _FUNCTIONS[kind]
            else:
                params = module_params[node_id]
                if kind in {"encoder", "decoder"}:
                    label = kind.title()
                    layer = nn.TransformerEncoderLayer if kind == "encoder" else nn.TransformerDecoderLayer
                    op = layer(
                        d_model=params["embed_dim"], nhead=params["num_heads"],
                        dim_feedforward=params["ff_dim"], dropout=params["dropout"],
                        activation="gelu", batch_first=True, norm_first=True,
                    )
                else:
                    factory, label = _LAYERS[kind]
                    op = factory(**params)
                key = f"m{index}"
                self.ops[key] = op
                self.module_labels[key] = f"{label} ({node_id})"
            calls.append((op, inputs))
            slots[node_id] = len(calls)

        if output is None:
            raise ValueError("图中缺少 Output 节点。")
        self.plan = native.ExecutionPlan(calls, output) if native else None
        self.calls = [] if native else calls
        self.output = output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.plan is not None:
            return self.plan(x)
        values = [x]
        for op, inputs in self.calls:
            values.append(op(*(values[i] for i in inputs)))
        return values[self.output]


def _tensor_summary(tensor: torch.Tensor, preview: int = 10) -> dict[str, Any]:
    flat = tensor.detach().reshape(-1)
    count = flat.numel()
    # 在计算设备上汇总，只读回三个统计量和少量预览值。
    low = high = mean = None
    if count:
        stats = torch.stack((*torch.aminmax(flat), flat.mean()))
        low, high, mean = (round(value, 6) for value in stats.tolist())
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "elements": int(count),
        "min": low,
        "max": high,
        "mean": mean,
        "preview": [round(value, 6) for value in flat[:preview].tolist()],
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
        probabilities = torch.softmax(output[:2, :4], dim=-1)
        confidence, predicted = probabilities.max(dim=-1)
        confidence, predicted = confidence.tolist(), predicted.tolist()
        names = [f"token_{index}" for index in range(last_dim)]
        preview = []
        for sample_index in range(min(batch_size, 2)):
            for position in range(min(int(output.shape[1]), 4)):
                item = {
                    "sampleIndex": sample_index,
                    "sequencePosition": position,
                    "predictedClass": names[predicted[sample_index][position]],
                    "confidence": round(confidence[sample_index][position], 6),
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
        probabilities = torch.softmax(output.reshape(batch_size, -1)[:8], dim=1)
        confidence, predicted = probabilities.max(dim=1)
        confidence, predicted = confidence.tolist(), predicted.tolist()
        names = _class_names(labels, last_dim)
        preview = []
        for index in range(min(batch_size, 8)):
            item = {
                "sampleIndex": index,
                "predictedClass": names[predicted[index]],
                "confidence": round(confidence[index], 6),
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

    values = output.detach().reshape(-1)[:8].tolist()
    preview = []
    for index, value in enumerate(values):
        item: dict[str, Any] = {
            "sampleIndex": index,
            "prediction": round(value, 6),
        }
        if labels and index < len(labels):
            item["actualLabel"] = labels[index]
        preview.append(item)
    return {
        "type": "regression",
        "name": "回归",
        "outputValues": output.numel(),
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


def resolve_device(compute_device: str = "auto", notices: list[str] | None = None) -> torch.device:
    """只在启动时自动回退，显式选择的 GPU 必须通过自检。"""
    if compute_device == "cpu":
        return torch.device("cpu")
    index = None
    if compute_device.startswith("cuda:") and compute_device[5:].isdecimal():
        index = int(compute_device[5:])
    elif compute_device not in {"auto", "cuda"}:
        raise ValueError(f"不支持的计算设备：{compute_device}")

    failures = []
    for candidate in cuda_devices(torch, index):
        if candidate["available"]:
            return torch.device(candidate["id"])
        failures.append(candidate["detail"])
    reason = " ".join(failures)
    if compute_device != "auto":
        raise ValueError(f"CUDA 设备 {compute_device} 不可用。{reason}")
    if notices is not None:
        notices.append(f"已自动使用 CPU。{reason}")
    return torch.device("cpu")


def execute_graph(
    graph: GraphDocument,
    uploaded_data: dict[str, Any] | None = None,
    compute_device: str = "auto",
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
    notices: list[str] = []
    try:
        device = resolve_device(compute_device, notices)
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
        torch.cuda.synchronize(device)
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
        "deviceNotice": " ".join(notices),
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
