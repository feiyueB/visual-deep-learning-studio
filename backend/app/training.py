"""Real PyTorch training and live visualization events.

Training runs in a dedicated worker process.  Each yielded event is JSON-safe
and includes per-epoch scalar metrics plus real gradient heatmaps rendered from
``parameter.grad`` after backpropagation.
"""

from __future__ import annotations

import base64
import io
import math
import time
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .data_store import DataUploadError, load_uploaded_data
from .graph_engine import build_node_config, infer_graph
from .native import native
from .runtime import DynamicGraphModel, resolve_device
from .schemas import GraphDocument


def _label_key(value: Any) -> str:
    return f"{type(value).__name__}:{value}"


def _render_gradient_image(gradient: torch.Tensor, size: int = 96) -> str:
    # 热力图只显示前 4096 个值，先截取再传回 CPU。
    array = gradient.detach().reshape(-1)[:4096].cpu().numpy()
    flat = np.nan_to_num(np.abs(array).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if flat.size == 0:
        flat = np.zeros(1, dtype=np.float32)
    side = max(1, int(math.ceil(math.sqrt(flat.size))))
    padded = np.zeros(side * side, dtype=np.float32)
    padded[: flat.size] = flat
    grid = padded.reshape(side, side)
    high = float(np.percentile(grid, 99.5))
    if not math.isfinite(high) or high <= 0:
        high = float(grid.max()) if grid.max() > 0 else 1.0
    normalized = np.clip(grid / high, 0.0, 1.0)

    stops = np.array(
        [
            [15, 23, 42],
            [30, 64, 175],
            [34, 211, 238],
            [250, 204, 21],
            [239, 68, 68],
        ],
        dtype=np.float32,
    )
    scaled = normalized * (len(stops) - 1)
    lower = np.floor(scaled).astype(int)
    upper = np.clip(lower + 1, 0, len(stops) - 1)
    weight = (scaled - lower)[..., None]
    rgb = stops[lower] * (1.0 - weight) + stops[upper] * weight
    image = Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize(
        (size, size), Image.Resampling.NEAREST
    )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _gradient_snapshots(model: DynamicGraphModel, epoch: int) -> list[dict[str, Any]]:
    weights = {name: p.grad for name, p in model.named_parameters() if p.grad is not None and name.endswith(".weight")}
    gradients = list(weights.values())
    if native and hasattr(torch, "_foreach_norm") and all(g.dtype == torch.float32 for g in gradients):
        previews = native.snapshots(gradients)
    else:
        previews = [(g.norm().item(), _render_gradient_image(g)) for g in gradients]
    return [
        {
            "epoch": epoch,
            "parameter": name,
            "layer": model.module_labels.get(name.split(".")[1], name),
            "shape": list(gradient.shape),
            "image": image,
            "norm": round(norm, 6),
        }
        for (name, gradient), (norm, image) in zip(weights.items(), previews, strict=True)
    ]


def _classification_targets(labels: list[Any], num_classes: int) -> tuple[torch.Tensor, list[str]]:
    unique: list[Any] = []
    seen: set[str] = set()
    for label in labels:
        key = _label_key(label)
        if key not in seen:
            seen.add(key)
            unique.append(label)
    if len(unique) != num_classes:
        raise ValueError(
            f"数据标签共有 {len(unique)} 种，但模型输出有 {num_classes} 类。"
            "请检查标签列或模型输出维度。"
        )
    index_by_key = {_label_key(label): index for index, label in enumerate(unique)}
    targets = torch.tensor([index_by_key[_label_key(label)] for label in labels], dtype=torch.long)
    return targets, [str(label) for label in unique]


def _regression_targets(labels: list[Any]) -> torch.Tensor:
    try:
        values = [float(label) for label in labels]
    except (TypeError, ValueError) as exc:
        raise ValueError("回归任务的目标标签必须全部是数值。") from exc
    return torch.tensor(values, dtype=torch.float32)


def _r2_score(target: torch.Tensor, prediction: torch.Tensor) -> float:
    residual = torch.sum((target - prediction) ** 2)
    total = torch.sum((target - target.mean()) ** 2)
    if float(total.item()) <= 1e-12:
        return 0.0
    return float((1.0 - residual / total).item())


def _config_nodes(graph: GraphDocument) -> tuple[dict[str, Any], dict[str, Any]]:
    loss_nodes = [node for node in graph.nodes if node.type == "loss"]
    optimizer_nodes = [node for node in graph.nodes if node.type == "optimizer"]
    if len(loss_nodes) > 1:
        raise ValueError("图中最多只能有一个 Loss 配置节点。")
    if len(optimizer_nodes) > 1:
        raise ValueError("图中最多只能有一个 Optimizer 配置节点。")
    loss = loss_nodes[0].data.params if loss_nodes else {"loss_type": "auto"}
    optimizer = optimizer_nodes[0].data.params if optimizer_nodes else {
        "optimizer_type": "adam",
        "learning_rate": 0.05,
        "momentum": 0.9,
        "weight_decay": 0.0,
    }
    return loss, optimizer


def train_events(
    graph_payload: dict[str, Any],
    data_id: str,
    *,
    epochs: int,
    learning_rate: float,
    compute_device: str,
) -> Iterator[dict[str, Any]]:
    started = time.perf_counter()
    graph = GraphDocument.model_validate(graph_payload)
    inference = infer_graph(graph)
    if not inference["valid"]:
        first = inference["errors"][0]["message"] if inference["errors"] else "模型图无效。"
        yield {"type": "error", "error": first}
        return

    try:
        uploaded = load_uploaded_data(data_id)
    except DataUploadError as exc:
        yield {"type": "error", "error": str(exc)}
        return

    meta = uploaded["meta"]
    labels = meta.get("labels")
    if not labels:
        yield {
            "type": "error",
            "error": "实时训练可视化需要带标签的数据。请在 CSV 中选择标签列，或为图片填写真实标签。",
        }
        return
    if len(labels) < 2:
        yield {
            "type": "error",
            "error": "训练可视化至少需要 2 条带标签样本；当前只有 1 条。",
        }
        return

    notices: list[str] = []
    try:
        device = resolve_device(compute_device, notices)
    except ValueError as exc:
        yield {"type": "error", "error": str(exc)}
        return

    try:
        torch.set_num_threads(max(1, min(32, torch.get_num_threads())))
        torch.manual_seed(42)
        topo, module_params = build_node_config(graph, inference)
        model = DynamicGraphModel(graph, topo, module_params).to(device)
        array = np.ascontiguousarray(uploaded["array"], dtype=np.float32)
        input_tensor = torch.from_numpy(array).to(device)
        expected_tail = tuple(model.input_shape[1:])
        if input_tensor.ndim < 2 or tuple(input_tensor.shape[1:]) != expected_tail:
            raise ValueError(
                f"上传数据形状 {list(input_tensor.shape)} 与模型输入 "
                f"[batch, {', '.join(map(str, expected_tail))}] 不匹配。"
            )

        with torch.inference_mode():
            probe = model(input_tensor)
        is_classification = probe.dim() > 1 and int(probe.shape[-1]) > 1
        loss_config, optimizer_config = _config_nodes(graph)
        requested_loss = str(loss_config.get("loss_type", "auto"))
        is_language_model = (
            probe.dim() == 3
            and int(probe.shape[-1]) > 1
            and requested_loss in {"auto", "next_token"}
        )
        if is_language_model:
            vocab_size = int(probe.shape[-1])
            token_ids = input_tensor.argmax(dim=-1).long()
            if token_ids.shape[1] < 2:
                raise ValueError("Nano-GPT 训练至少需要长度为 2 的 token 序列。")
            targets = token_ids[:, 1:].reshape(-1).to(device)
            class_names = [f"token_{index}" for index in range(vocab_size)]
            criterion = nn.CrossEntropyLoss()
            loss_name = "CrossEntropyLoss (next token)"
            task_type = "language_model"
        elif is_classification:
            num_classes = int(probe.shape[-1])
            targets, class_names = _classification_targets(labels, num_classes)
            targets = targets.to(device)
            if requested_loss not in {"auto", "cross_entropy"}:
                raise ValueError(f"分类任务不支持 {requested_loss} 作为损失函数。")
            criterion: nn.Module = nn.CrossEntropyLoss()
            loss_name = "CrossEntropyLoss"
            task_type = "classification"
        else:
            targets = _regression_targets(labels).to(device)
            if requested_loss == "auto":
                requested_loss = "mse"
            if requested_loss == "cross_entropy":
                raise ValueError("回归任务不能使用 CrossEntropyLoss。")
            if requested_loss == "l1":
                criterion = nn.L1Loss()
            elif requested_loss == "huber":
                delta = float(loss_config.get("huber_delta", 1.0))
                criterion = nn.HuberLoss(delta=delta)
            else:
                criterion = nn.MSELoss()
            loss_name = {
                "mse": "MSELoss",
                "l1": "L1Loss",
                "huber": "HuberLoss",
            }.get(requested_loss, "MSELoss")
            class_names = []
            task_type = "regression"

        optimizer_type = str(optimizer_config.get("optimizer_type", "adam"))
        configured_lr = float(optimizer_config.get("learning_rate", learning_rate))
        weight_decay = float(optimizer_config.get("weight_decay", 0.0))
        momentum = float(optimizer_config.get("momentum", 0.9))
        if optimizer_type == "adamw":
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=configured_lr, weight_decay=weight_decay
            )
            optimizer_name = "AdamW"
        elif optimizer_type == "sgd":
            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=configured_lr,
                momentum=momentum,
                weight_decay=weight_decay,
            )
            optimizer_name = "SGD"
        elif optimizer_type == "rmsprop":
            optimizer = torch.optim.RMSprop(
                model.parameters(), lr=configured_lr, weight_decay=weight_decay
            )
            optimizer_name = "RMSprop"
        else:
            optimizer = torch.optim.Adam(
                model.parameters(), lr=configured_lr, weight_decay=weight_decay
            )
            optimizer_name = "Adam"
        learning_rate = configured_lr
        yield {
            "type": "start",
            "taskType": task_type,
            "classNames": class_names,
            "batchSize": int(input_tensor.shape[0]),
            "inputShape": list(input_tensor.shape),
            "parameterCount": int(sum(parameter.numel() for parameter in model.parameters())),
            "epochs": epochs,
            "learningRate": learning_rate,
            "lossName": loss_name,
            "optimizerName": optimizer_name,
            "device": str(device),
            "deviceNotice": " ".join(notices),
            "threads": torch.get_num_threads(),
            "dataFilename": meta.get("filename", "uploaded-data"),
            "dataShape": list(input_tensor.shape),
        }

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            output = model(input_tensor)
            if task_type == "language_model":
                loss = criterion(output[:, :-1, :].reshape(-1, output.shape[-1]), targets)
            elif task_type == "classification":
                loss = criterion(output.reshape(input_tensor.shape[0], -1), targets)
            else:
                loss = criterion(output.reshape(-1), targets)
            loss.backward()
            gradients = _gradient_snapshots(model, epoch)
            optimizer.step()

            with torch.inference_mode():
                evaluated = model(input_tensor)
                if task_type == "language_model":
                    lm_logits = evaluated[:, :-1, :].reshape(-1, evaluated.shape[-1])
                    predicted = lm_logits.argmax(dim=1)
                    accuracy = float((predicted == targets).float().mean().item())
                    metrics: dict[str, Any] = {
                        "loss": round(float(loss.item()), 6),
                        "accuracy": round(accuracy, 6),
                    }
                elif task_type == "classification":
                    predicted = evaluated.reshape(input_tensor.shape[0], -1).argmax(dim=1)
                    accuracy = float((predicted == targets).float().mean().item())
                    metrics = {
                        "loss": round(float(loss.item()), 6),
                        "accuracy": round(accuracy, 6),
                    }
                else:
                    predictions = evaluated.reshape(-1)
                    mse = float(F.mse_loss(predictions, targets).item())
                    mae = float(F.l1_loss(predictions, targets).item())
                    metrics = {
                        "loss": round(mse, 6),
                        "r2": round(_r2_score(targets, predictions), 6),
                        "mae": round(mae, 6),
                    }
            yield {
                "type": "epoch",
                "epoch": epoch,
                "metrics": metrics,
                "gradients": gradients,
                "elapsedMs": round((time.perf_counter() - started) * 1000, 3),
            }

        yield {
            "type": "done",
            "epochs": epochs,
            "elapsedMs": round((time.perf_counter() - started) * 1000, 3),
            "device": str(device),
            "threads": torch.get_num_threads(),
        }
    except Exception as exc:  # pragma: no cover - surfaced to UI
        yield {"type": "error", "error": f"训练可视化失败：{type(exc).__name__}: {exc}"}
