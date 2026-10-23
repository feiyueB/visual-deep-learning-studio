"""API and PyTorch integration tests."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

from fastapi.testclient import TestClient

from app import storage
from app.exporter import export_pytorch_code
from app.main import app
from app.schemas import GraphDocument


client = TestClient(app)


def node(node_id: str, node_type: str, params: dict[str, Any] | None = None, x: int = 0) -> dict:
    return {
        "id": node_id,
        "type": node_type,
        "position": {"x": x, "y": 0},
        "data": {"params": params or {}},
    }


def edge(edge_id: str, source: str, target: str, target_handle: str = "in") -> dict:
    return {
        "id": edge_id,
        "source": source,
        "target": target,
        "sourceHandle": "out",
        "targetHandle": target_handle,
    }


def linear_graph() -> dict:
    return {
        "version": 1,
        "name": "linear-classifier",
        "nodes": [
            node("input", "input", {"shape": "784"}, 0),
            node("hidden", "linear", {"in_features": 784, "out_features": 128}, 1),
            node("act", "relu", {}, 2),
            node("logits", "linear", {"in_features": 128, "out_features": 10}, 3),
            node("output", "output", {}, 4),
        ],
        "edges": [
            edge("e1", "input", "hidden"),
            edge("e2", "hidden", "act"),
            edge("e3", "act", "logits"),
            edge("e4", "logits", "output"),
        ],
    }


def conv_graph() -> dict:
    return {
        "version": 1,
        "name": "conv-classifier",
        "nodes": [
            node("input", "input", {"shape": "1,28,28"}, 0),
            node("conv1", "conv2d", {"in_channels": 1, "out_channels": 8, "kernel_size": 3, "stride": 1, "padding": 1}, 1),
            node("relu1", "relu", {}, 2),
            node("conv2", "conv2d", {"in_channels": 8, "out_channels": 16, "kernel_size": 3, "stride": 2, "padding": 1}, 3),
            node("relu2", "relu", {}, 4),
            node("flat", "flatten", {}, 5),
            node("logits", "linear", {"in_features": 3136, "out_features": 10}, 6),
            node("output", "output", {}, 7),
        ],
        "edges": [
            edge("e1", "input", "conv1"),
            edge("e2", "conv1", "relu1"),
            edge("e3", "relu1", "conv2"),
            edge("e4", "conv2", "relu2"),
            edge("e5", "relu2", "flat"),
            edge("e6", "flat", "logits"),
            edge("e7", "logits", "output"),
        ],
    }


def test_health_reports_real_torch_version() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["torch"]


def test_linear_shape_inference_and_real_forward() -> None:
    infer_response = client.post("/api/infer", json=linear_graph())
    assert infer_response.status_code == 200
    inferred = infer_response.json()
    assert inferred["valid"] is True
    assert inferred["nodes"]["input"]["outputShape"] == [1, 784]
    assert inferred["nodes"]["hidden"]["outputShape"] == [1, 128]
    assert inferred["nodes"]["logits"]["outputShape"] == [1, 10]
    assert inferred["parameterCount"] == 101_770

    run_response = client.post("/api/run", json=linear_graph())
    assert run_response.status_code == 200
    result = run_response.json()
    assert result["success"] is True, result
    assert result["status"] == "success"
    assert result["outputShape"] == [1, 10]
    assert result["parameterCount"] == 101_770
    assert result["device"] in {"cpu", "cuda"}
    assert len(result["outputSummary"]["preview"]) == 10
    assert result["elapsedMs"] >= 0


def test_conv2d_shape_inference_and_real_forward() -> None:
    inferred = client.post("/api/infer", json=conv_graph()).json()
    assert inferred["valid"] is True, inferred["errors"]
    assert inferred["nodes"]["conv1"]["outputShape"] == [1, 8, 28, 28]
    assert inferred["nodes"]["conv2"]["outputShape"] == [1, 16, 14, 14]
    assert inferred["nodes"]["flat"]["outputShape"] == [1, 3136]
    assert inferred["nodes"]["logits"]["outputShape"] == [1, 10]

    result = client.post("/api/run", json=conv_graph()).json()
    assert result["success"] is True, result
    assert result["outputShape"] == [1, 10]
    assert result["parameterCount"] == 32_618


def test_invalid_conv_connection_is_explained() -> None:
    graph = {
        "version": 1,
        "name": "invalid-conv",
        "nodes": [
            node("input", "input", {"shape": "784"}),
            node("conv", "conv2d", {"in_channels": 1, "out_channels": 8, "kernel_size": 3, "stride": 1, "padding": 1}),
            node("output", "output", {}),
        ],
        "edges": [
            edge("e1", "input", "conv"),
            edge("e2", "conv", "output"),
        ],
    }
    inferred = client.post("/api/infer", json=graph).json()
    assert inferred["valid"] is False
    assert inferred["nodes"]["conv"]["status"] == "error"
    combined = " ".join(item["message"] for item in inferred["errors"])
    assert "Conv2D 需要 4D 输入" in combined
    assert "Linear" not in combined  # the explanation should name the real mismatch

    result = client.post("/api/run", json=graph).json()
    assert result["success"] is False
    assert "Conv2D 需要 4D 输入" in result["error"]


def test_save_and_reload_graph(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(storage, "MODELS_DIR", tmp_path / "models")
    payload = {"name": "保存测试模型", "graph": linear_graph()}
    save_response = client.post("/api/models", json=payload)
    assert save_response.status_code == 200, save_response.text
    saved = save_response.json()
    assert saved["nodeCount"] == 5
    assert saved["edgeCount"] == 4

    list_response = client.get("/api/models")
    assert list_response.status_code == 200
    listed = list_response.json()
    assert any(item["id"] == saved["id"] for item in listed)

    load_response = client.get(f"/api/models/{saved['id']}")
    assert load_response.status_code == 200
    loaded = load_response.json()
    assert loaded["name"] == "保存测试模型"
    original = linear_graph()
    assert [n["id"] for n in loaded["graph"]["nodes"]] == [n["id"] for n in original["nodes"]]
    assert [n["type"] for n in loaded["graph"]["nodes"]] == [n["type"] for n in original["nodes"]]
    assert loaded["graph"]["nodes"][1]["data"]["params"] == original["nodes"][1]["data"]["params"]
    assert [e["id"] for e in loaded["graph"]["edges"]] == [e["id"] for e in original["edges"]]


def test_export_is_runnable_pytorch_source() -> None:
    response = client.post("/api/export/code", json=linear_graph())
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "class linearclassifier(nn.Module):" in payload["code"]
    assert "nn.Linear(784, 128)" in payload["code"]
    assert "return v4" in payload["code"]
    assert "torch.inference_mode()" in payload["code"]


def add_graph() -> dict:
    return {
        "version": 1,
        "name": "add-branch",
        "nodes": [
            node("input", "input", {"shape": "64"}, 0),
            node("linear", "linear", {"in_features": 64, "out_features": 64}, 1),
            node("relu", "relu", {}, 2),
            node("add", "add", {}, 3),
            node("output", "output", {}, 4),
        ],
        "edges": [
            edge("e1", "input", "linear"),
            edge("e2", "linear", "relu"),
            edge("e3", "input", "add", "a"),
            edge("e4", "relu", "add", "b"),
            edge("e5", "add", "output"),
        ],
    }


def test_add_branch_inference_and_forward() -> None:
    inferred = client.post("/api/infer", json=add_graph()).json()
    assert inferred["valid"] is True, inferred["errors"]
    assert inferred["nodes"]["add"]["inputShapes"] == [[1, 64], [1, 64]]
    assert inferred["nodes"]["add"]["outputShape"] == [1, 64]
    assert inferred["parameterCount"] == 4_160

    result = client.post("/api/run", json=add_graph()).json()
    assert result["success"] is True, result
    assert result["outputShape"] == [1, 64]
    assert len(result["outputSummary"]["preview"]) == 10


def test_exported_python_file_runs_standalone(tmp_path) -> None:
    graph = GraphDocument.model_validate(linear_graph())
    code = export_pytorch_code(graph, model_name="LinearCheck")
    output_file = tmp_path / "linear_check.py"
    output_file.write_text(code, encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(output_file)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "输出形状: (1, 10)" in completed.stdout
    assert "参数量: 101770" in completed.stdout
    assert "输出示例:" in completed.stdout
