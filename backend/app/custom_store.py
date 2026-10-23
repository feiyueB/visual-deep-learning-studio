"""Reusable encapsulated model snapshots.

An encapsulated model is a validated graph snapshot that can be opened in a new
tab with one click. Data remains separate and is intentionally not embedded.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .graph_engine import infer_graph
from .schemas import GraphDocument

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CUSTOM_DIR = PROJECT_ROOT / "data" / "custom_models"
_SAFE_ID_RE = re.compile(r"^[\w\-\u4e00-\u9fff]+$", re.UNICODE)


class CustomModelError(ValueError):
    pass


def ensure_custom_dir() -> None:
    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)


def _safe_id(name: str) -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", name.strip(), flags=re.UNICODE).strip("_")
    slug = slug[:48] or "model"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{slug}-{stamp}-{uuid.uuid4().hex[:6]}"


def _summary(graph: GraphDocument, payload: dict[str, Any], model_id: str) -> dict[str, Any]:
    inference = infer_graph(graph)
    input_node = next((node for node in graph.nodes if node.type == "input"), None)
    output_node = next((node for node in graph.nodes if node.type == "output"), None)
    input_shape = (
        inference["nodes"].get(input_node.id, {}).get("outputShape") if input_node else None
    )
    output_shape = (
        inference["nodes"].get(output_node.id, {}).get("outputShape") if output_node else None
    )
    return {
        "id": model_id,
        "name": payload["name"],
        "description": payload.get("description", ""),
        "savedAt": payload["savedAt"],
        "nodeCount": len(graph.nodes),
        "edgeCount": len(graph.edges),
        "parameterCount": inference["parameterCount"],
        "inputShape": input_shape,
        "outputShape": output_shape,
    }


def save_custom_model(name: str, description: str, graph: GraphDocument) -> dict[str, Any]:
    inference = infer_graph(graph)
    if not inference["valid"]:
        first = inference["errors"][0]["message"] if inference["errors"] else "模型图无效。"
        raise CustomModelError(f"无法封装无效模型：{first}")
    ensure_custom_dir()
    model_id = _safe_id(name)
    payload = {
        "id": model_id,
        "name": name,
        "description": description,
        "savedAt": datetime.now(timezone.utc).isoformat(),
        "graph": graph.model_dump(mode="json"),
    }
    target = CUSTOM_DIR / f"{model_id}.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)
    return _summary(graph, payload, model_id)


def list_custom_models() -> list[dict[str, Any]]:
    ensure_custom_dir()
    items: list[dict[str, Any]] = []
    for path in CUSTOM_DIR.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            graph = GraphDocument.model_validate(payload["graph"])
            items.append(_summary(graph, payload, path.stem))
        except Exception:
            continue
    items.sort(key=lambda item: item.get("savedAt", ""), reverse=True)
    return items


def load_custom_model(model_id: str) -> dict[str, Any]:
    if not _SAFE_ID_RE.fullmatch(model_id):
        raise CustomModelError("封装模型 ID 不合法。")
    path = (CUSTOM_DIR / f"{model_id}.json").resolve()
    if CUSTOM_DIR.resolve() not in path.parents or not path.is_file():
        raise FileNotFoundError("找不到该封装模型。")
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = GraphDocument.model_validate(payload["graph"])
    return {
        "id": model_id,
        "name": payload.get("name", model_id),
        "description": payload.get("description", ""),
        "savedAt": payload.get("savedAt", ""),
        "summary": _summary(graph, payload, model_id),
        "graph": graph.model_dump(mode="json"),
    }
