"""Safe on-disk model graph persistence."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schemas import GraphDocument

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(__file__).resolve().parents[2] / "data" / "models"
EXPORTS_DIR = PROJECT_ROOT / "data" / "exports"
_SAFE_ID_RE = re.compile(r"^[\w\-\u4e00-\u9fff]+$", re.UNICODE)


def ensure_directories() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _safe_model_id(name: str) -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", name.strip(), flags=re.UNICODE).strip("_")
    slug = slug[:48] or "model"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{slug}-{stamp}-{suffix}"


def save_model(name: str, graph: GraphDocument) -> dict[str, Any]:
    ensure_directories()
    model_id = _safe_model_id(name)
    saved_at = datetime.now(timezone.utc).isoformat()
    graph_payload = graph.model_dump(mode="json")
    graph_payload["name"] = name
    payload = {"id": model_id, "name": name, "savedAt": saved_at, "graph": graph_payload}
    target = MODELS_DIR / f"{model_id}.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)
    return {
        "id": model_id,
        "name": name,
        "savedAt": saved_at,
        "nodeCount": len(graph.nodes),
        "edgeCount": len(graph.edges),
    }


def list_models() -> list[dict[str, Any]]:
    ensure_directories()
    items: list[dict[str, Any]] = []
    for path in MODELS_DIR.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            graph = payload.get("graph", {})
            items.append(
                {
                    "id": path.stem,
                    "name": payload.get("name", path.stem),
                    "savedAt": payload.get("savedAt", ""),
                    "nodeCount": len(graph.get("nodes", [])),
                    "edgeCount": len(graph.get("edges", [])),
                }
            )
        except (OSError, json.JSONDecodeError):
            # Keep a single corrupt user file from breaking the whole list.
            continue
    items.sort(key=lambda item: item.get("savedAt", ""), reverse=True)
    return items


def load_model(model_id: str) -> dict[str, Any]:
    if not _SAFE_ID_RE.fullmatch(model_id):
        raise ValueError("模型 ID 不合法。")
    path = (MODELS_DIR / f"{model_id}.json").resolve()
    if MODELS_DIR.resolve() not in path.parents:
        raise ValueError("模型路径不合法。")
    if not path.is_file():
        raise FileNotFoundError("找不到该模型。")
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = GraphDocument.model_validate(payload["graph"])
    return {
        "id": model_id,
        "name": payload.get("name", graph.name),
        "savedAt": payload.get("savedAt", ""),
        "graph": graph.model_dump(mode="json"),
    }
