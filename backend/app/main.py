"""FastAPI entry point for Visual Deep Learning Studio."""

from __future__ import annotations

import importlib.metadata
import platform
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .executor import execute_graph_isolated
from .exporter import export_pytorch_code
from .graph_engine import infer_graph
from .module_registry import MODULE_DEFINITIONS
from .schemas import ExportRequest, GraphDocument, InferRequest, ModelSummary, RunRequest, SaveRequest
from .storage import EXPORTS_DIR, list_models, load_model, save_model

app = FastAPI(
    title="Visual Deep Learning Studio API",
    description="可视化计算图校验、形状推断与真实 PyTorch 前向传播。",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


@app.get("/api/health")
def health() -> dict:
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = None
    return {
        "status": "ok" if torch_version else "degraded",
        "service": "visual-deep-learning-studio",
        "python": platform.python_version(),
        "torch": torch_version,
        "time": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/modules")
def modules() -> dict:
    return {"modules": MODULE_DEFINITIONS}


@app.post("/api/infer")
def infer(request: InferRequest) -> dict:
    graph = GraphDocument.model_validate(request.model_dump())
    return infer_graph(graph)


@app.post("/api/run")
def run(request: RunRequest) -> dict:
    graph = GraphDocument.model_validate(request.model_dump())
    return execute_graph_isolated(graph)


@app.post("/api/export/code")
def export_code(request: ExportRequest) -> dict:
    graph = GraphDocument.model_validate(request.model_dump())
    try:
        code = export_pytorch_code(graph, model_name=graph.name or "ExportedModel")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    filename = f"exported_model_{stamp}.py"
    output_path = EXPORTS_DIR / filename
    output_path.write_text(code, encoding="utf-8")
    return {
        "filename": filename,
        "relativePath": str(output_path.relative_to(EXPORTS_DIR.parent.parent)),
        "code": code,
    }


@app.post("/api/models", response_model=ModelSummary)
def create_model(request: SaveRequest) -> dict:
    graph = GraphDocument.model_validate(request.graph.model_dump())
    return save_model(request.name, graph)


@app.get("/api/models", response_model=list[ModelSummary])
def get_models() -> list[dict]:
    return list_models()


@app.get("/api/models/{model_id}")
def get_model(model_id: str) -> dict:
    try:
        return load_model(model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=f"模型文件无效：{exc}") from exc


# Serve the production frontend from the same port when `npm run build` has run.
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
