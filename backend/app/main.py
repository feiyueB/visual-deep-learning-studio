"""FastAPI entry point for Visual Deep Learning Studio."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import monotonic

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from .compute import probe_compute
from .custom_store import (
    CustomModelError,
    list_custom_models,
    load_custom_model,
    save_custom_model,
)
from .data_store import (
    MAX_UPLOAD_BYTES,
    DataUploadError,
    delete_uploaded_data,
    parse_expected_shape,
    process_upload,
)
from .executor import execute_graph_isolated
from .exporter import export_pytorch_code
from .graph_engine import infer_graph
from .module_registry import MODULE_DEFINITIONS
from .native import native
from .schemas import (
    ExportRequest,
    GraphDocument,
    InferRequest,
    CustomModelSaveRequest,
    ModelSummary,
    RunRequest,
    SaveRequest,
    VisualizationRequest,
)
from .training_executor import stream_training_events
from . import __version__
from .storage import EXPORTS_DIR, list_models, load_model, save_model

app = FastAPI(
    title="Visual Deep Learning Studio API",
    description="可视化计算图校验、形状推断与真实 PyTorch 前向传播。",
    version=__version__,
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
        "native": native is not None,
        "time": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/modules")
def modules() -> dict:
    return {"modules": MODULE_DEFINITIONS}


_probe_lock = Lock()


@lru_cache(maxsize=1)
def _device_snapshot(window: int) -> dict:
    # 同一时间段内共享一次探测，实际任务仍会独立校验设备。
    return probe_compute()


@app.get("/api/compute")
def compute_devices() -> dict:
    try:
        with _probe_lock:
            return _device_snapshot(int(monotonic() // 30))
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="设备检测失败，请重试。") from exc


@app.post("/api/infer")
def infer(request: InferRequest) -> dict:
    graph = GraphDocument.model_validate(request.model_dump())
    return infer_graph(graph)


@app.post("/api/data/upload")
async def upload_data(
    file: UploadFile = File(...),
    expected_shape: str = Form(""),
    label_column: str = Form("auto"),
    sample_label: str = Form(""),
) -> dict:
    try:
        shape = parse_expected_shape(expected_shape)
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        return await run_in_threadpool(
            process_upload,
            file.filename or "upload",
            content,
            expected_shape=shape,
            label_column=label_column,
            sample_label=sample_label or None,
        )
    except DataUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/data/{data_id}")
def delete_data(data_id: str) -> dict:
    try:
        deleted = delete_uploaded_data(data_id)
    except DataUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"deleted": deleted, "dataId": data_id}


@app.post("/api/run")
def run(request: RunRequest) -> dict:
    graph = GraphDocument.model_validate(
        request.model_dump(exclude={"data_id", "compute_device"})
    )
    return execute_graph_isolated(
        graph,
        data_id=request.data_id,
        compute_device=request.compute_device,
    )


@app.post("/api/visualize/stream")
def visualize_stream(request: VisualizationRequest) -> StreamingResponse:
    graph = GraphDocument.model_validate(
        request.model_dump(exclude={"data_id", "epochs", "learning_rate", "compute_device"})
    )
    events = stream_training_events(
        graph.model_dump(mode="json"),
        request.data_id,
        epochs=request.epochs,
        learning_rate=request.learning_rate,
        compute_device=request.compute_device,
    )
    return StreamingResponse(
        events,
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/custom-models")
def create_custom_model(request: CustomModelSaveRequest) -> dict:
    graph = GraphDocument.model_validate(request.graph.model_dump())
    try:
        return save_custom_model(request.name, request.description, graph)
    except CustomModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/custom-models")
def get_custom_models() -> list[dict]:
    return list_custom_models()


@app.get("/api/custom-models/{model_id}")
def get_custom_model(model_id: str) -> dict:
    try:
        return load_custom_model(model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (CustomModelError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
