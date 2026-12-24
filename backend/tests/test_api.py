"""API and PyTorch integration tests."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from fastapi.testclient import TestClient

from app import custom_store, storage
from app.exporter import export_pytorch_code
from app.main import app
from app.runtime import resolve_device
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
    assert result["device"] == str(resolve_device("auto"))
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


SAMPLES_DIR = Path(__file__).resolve().parents[2] / "frontend" / "public" / "samples"


def iris_graph() -> dict:
    return {
        "version": 1,
        "name": "iris-classifier",
        "nodes": [
            node("input", "input", {"shape": "4"}),
            node("hidden", "linear", {"in_features": 4, "out_features": 16}),
            node("act", "relu", {}),
            node("logits", "linear", {"in_features": 16, "out_features": 3}),
            node("output", "output", {}),
        ],
        "edges": [
            edge("e1", "input", "hidden"),
            edge("e2", "hidden", "act"),
            edge("e3", "act", "logits"),
            edge("e4", "logits", "output"),
        ],
    }


def digits_graph() -> dict:
    return {
        "version": 1,
        "name": "digits-classifier",
        "nodes": [
            node("input", "input", {"shape": "1,8,8"}),
            node("conv1", "conv2d", {"in_channels": 1, "out_channels": 8, "kernel_size": 3, "stride": 1, "padding": 1}),
            node("relu1", "relu", {}),
            node("conv2", "conv2d", {"in_channels": 8, "out_channels": 16, "kernel_size": 3, "stride": 2, "padding": 1}),
            node("relu2", "relu", {}),
            node("flat", "flatten", {}),
            node("logits", "linear", {"in_features": 256, "out_features": 10}),
            node("output", "output", {}),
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


def upload_sample(filename: str, expected_shape: str, label_column: str = "auto") -> dict:
    content = (SAMPLES_DIR / filename).read_bytes()
    media_type = "image/png" if filename.endswith(".png") else "text/csv"
    response = client.post(
        "/api/data/upload",
        files={"file": (filename, content, media_type)},
        data={"expected_shape": expected_shape, "label_column": label_column},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_csv_upload_and_real_batch_classification_run() -> None:
    uploaded = upload_sample("iris.csv", "[4]")
    assert uploaded["kind"] == "tabular"
    assert uploaded["sampleShape"] == [4]
    assert uploaded["dataShape"] == [150, 4]
    assert uploaded["batchSize"] == 150
    assert uploaded["labelName"] == "species"
    assert uploaded["labelCount"] == 150
    assert len(uploaded["previewRows"]) > 0
    assert len(uploaded["imagePreviewDataUrl"] or "") == 0

    try:
        payload = {**iris_graph(), "data_id": uploaded["dataId"]}
        result = client.post("/api/run", json=payload).json()
        assert result["success"] is True, result
        assert result["inputSource"] == "imported"
        assert result["dataNotice"] == "当前使用的是导入数据。"
        assert result["inputFilename"] == "iris.csv"
        assert result["batchSize"] == 150
        assert result["inputSummary"]["shape"] == [150, 4]
        assert result["outputShape"] == [150, 3]
        assert result["task"]["type"] == "classification"
        assert result["task"]["numClasses"] == 3
        assert set(result["task"]["classNames"]) == {"setosa", "versicolor", "virginica"}
        assert len(result["task"]["preview"]) == 8
    finally:
        client.delete(f"/api/data/{uploaded['dataId']}")


def test_npy_upload_and_real_batch_run() -> None:
    array = np.array([[1.0, 2.0, 3.0, 4.0], [0.5, 0.25, 0.125, 0.0]], dtype=np.float32)
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    response = client.post(
        "/api/data/upload",
        files={"file": ("features.npy", buffer.getvalue(), "application/octet-stream")},
        data={"expected_shape": "[4]", "label_column": "none"},
    )
    assert response.status_code == 200, response.text
    uploaded = response.json()
    assert uploaded["sourceType"] == "npy"
    assert uploaded["dataShape"] == [2, 4]
    try:
        result = client.post("/api/run", json={**iris_graph(), "data_id": uploaded["dataId"]}).json()
        assert result["success"] is True, result
        assert result["inputSummary"]["shape"] == [2, 4]
        assert result["outputShape"] == [2, 3]
        assert result["inputSource"] == "imported"
    finally:
        client.delete(f"/api/data/{uploaded['dataId']}")


def test_image_upload_preview_and_real_conv_run() -> None:
    response = client.post(
        "/api/data/upload",
        files={"file": ("digit_7.png", (SAMPLES_DIR / "digit_7.png").read_bytes(), "image/png")},
        data={"expected_shape": "[1,8,8]", "label_column": "auto", "sample_label": "7"},
    )
    assert response.status_code == 200, response.text
    uploaded = response.json()
    assert uploaded["kind"] == "image"
    assert uploaded["sampleShape"] == [1, 8, 8]
    assert uploaded["dataShape"] == [1, 1, 8, 8]
    assert uploaded["imagePreviewDataUrl"].startswith("data:image/png;base64,")
    assert uploaded["labelsPreview"] == ["7"]

    try:
        result = client.post("/api/run", json={**digits_graph(), "data_id": uploaded["dataId"]}).json()
        assert result["success"] is True, result
        assert result["inputSource"] == "imported"
        assert result["dataNotice"] == "当前使用的是导入数据。"
        assert result["inputSummary"]["shape"] == [1, 1, 8, 8]
        assert result["outputShape"] == [1, 10]
        assert result["task"]["type"] == "classification"
    finally:
        client.delete(f"/api/data/{uploaded['dataId']}")


def test_upload_rejects_shape_mismatch() -> None:
    response = client.post(
        "/api/data/upload",
        files={"file": ("iris.csv", (SAMPLES_DIR / "iris.csv").read_bytes(), "text/csv")},
        data={"expected_shape": "[5]", "label_column": "auto"},
    )
    assert response.status_code == 400
    assert "不匹配" in response.json()["detail"] or "每个样本" in response.json()["detail"]


def regression_graph() -> dict:
    return {
        "version": 1,
        "name": "synthetic-regression",
        "nodes": [
            node("input", "input", {"shape": "10"}),
            node("hidden", "linear", {"in_features": 10, "out_features": 32}),
            node("act", "relu", {}),
            node("prediction", "linear", {"in_features": 32, "out_features": 1}),
            node("output", "output", {}),
        ],
        "edges": [
            edge("e1", "input", "hidden"),
            edge("e2", "hidden", "act"),
            edge("e3", "act", "prediction"),
            edge("e4", "prediction", "output"),
        ],
    }


def test_csv_upload_and_real_regression_run() -> None:
    uploaded = upload_sample("regression.csv", "[10]")
    assert uploaded["dataShape"] == [442, 10]
    assert uploaded["labelName"] == "target"
    try:
        result = client.post("/api/run", json={**regression_graph(), "data_id": uploaded["dataId"]}).json()
        assert result["success"] is True, result
        assert result["inputSource"] == "imported"
        assert result["dataNotice"] == "当前使用的是导入数据。"
        assert result["inputSummary"]["shape"] == [442, 10]
        assert result["outputShape"] == [442, 1]
        assert result["task"]["type"] == "regression"
        assert result["task"]["name"] == "回归"
        assert len(result["task"]["preview"]) == 8
        assert result["task"]["preview"][0]["actualLabel"] is not None
    finally:
        client.delete(f"/api/data/{uploaded['dataId']}")


def test_compute_device_reports_local_cpu() -> None:
    response = client.get("/api/compute")
    assert response.status_code == 200
    payload = response.json()
    assert payload["default"] == "auto"
    assert payload["autoDevice"] == str(resolve_device("auto"))
    cpu = next(device for device in payload["devices"] if device["id"] == "cpu")
    assert cpu["available"] is True
    assert "CPU" in cpu["label"]
    assert any(device["id"].startswith("cuda") for device in payload["devices"])


def test_streaming_visualization_returns_real_metrics_and_gradients() -> None:
    uploaded = upload_sample("iris.csv", "[4]")
    config_graph = json.loads(json.dumps(iris_graph()))
    config_graph["nodes"].extend([
        node("loss", "loss", {"loss_type": "cross_entropy", "huber_delta": 1}),
        node("opt", "optimizer", {"optimizer_type": "adamw", "learning_rate": 0.03, "momentum": 0.9, "weight_decay": 0.01}),
    ])
    request_payload = {
        **config_graph,
        "data_id": uploaded["dataId"],
        "epochs": 4,
        "learning_rate": 0.05,
        "compute_device": "cpu",
    }
    events: list[dict] = []
    try:
        with client.stream("POST", "/api/visualize/stream", json=request_payload) as response:
            assert response.status_code == 200
            assert "application/x-ndjson" in response.headers["content-type"]
            for line in response.iter_lines():
                if line.strip():
                    events.append(json.loads(line))
    finally:
        client.delete(f"/api/data/{uploaded['dataId']}")

    assert events[0]["type"] == "start"
    assert events[0]["device"] == "cpu"
    assert events[0]["batchSize"] == 150
    assert events[0]["lossName"] == "CrossEntropyLoss"
    assert events[0]["optimizerName"] == "AdamW"
    assert events[0]["learningRate"] == 0.03
    epoch_events = [event for event in events if event["type"] == "epoch"]
    assert len(epoch_events) == 4
    assert events[-1]["type"] == "done"
    for event in epoch_events:
        assert "loss" in event["metrics"]
        assert "accuracy" in event["metrics"]
        assert event["gradients"]
        assert event["gradients"][0]["image"].startswith("data:image/png;base64,")
        assert event["gradients"][0]["norm"] >= 0


def test_custom_model_encapsulation_list_and_reload(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(custom_store, "CUSTOM_DIR", tmp_path / "custom_models")
    response = client.post(
        "/api/custom-models",
        json={
            "name": "Iris 封装基线",
            "description": "可复用分类模型",
            "graph": iris_graph(),
        },
    )
    assert response.status_code == 200, response.text
    saved = response.json()
    assert saved["nodeCount"] == 5
    assert saved["inputShape"] == [1, 4]
    assert saved["outputShape"] == [1, 3]

    listed = client.get("/api/custom-models")
    assert listed.status_code == 200
    assert any(item["id"] == saved["id"] for item in listed.json())

    loaded = client.get(f"/api/custom-models/{saved['id']}")
    assert loaded.status_code == 200
    payload = loaded.json()
    assert payload["name"] == "Iris 封装基线"
    assert [node["id"] for node in payload["graph"]["nodes"]] == [node["id"] for node in iris_graph()["nodes"]]


def sequence_graphs() -> tuple[dict, dict]:
    encoder = {
        "version": 1,
        "name": "sequence-encoder",
        "nodes": [
            node("input", "input", {"shape": "8,4"}),
            node("proj", "linear", {"in_features": 4, "out_features": 8}),
            node("gelu", "gelu", {}),
            node("enc", "encoder", {"embed_dim": 8, "num_heads": 2, "ff_dim": 16, "dropout": 0}),
            node("att", "attention", {"embed_dim": 8, "num_heads": 2, "dropout": 0}),
            node("flat", "flatten", {}),
            node("head", "linear", {"in_features": 64, "out_features": 2}),
            node("output", "output", {}),
            node("loss", "loss", {"loss_type": "cross_entropy", "huber_delta": 1}),
            node("opt", "optimizer", {"optimizer_type": "adamw", "learning_rate": 0.03, "momentum": 0.9, "weight_decay": 0.01}),
        ],
        "edges": [
            edge("e1", "input", "proj"),
            edge("e2", "proj", "gelu"),
            edge("e3", "gelu", "enc"),
            edge("e4", "enc", "att"),
            edge("e5", "att", "flat"),
            edge("e6", "flat", "head"),
            edge("e7", "head", "output"),
        ],
    }
    decoder_edges = [
        edge("e1", "input", "tgt"),
        edge("e2", "input", "memory"),
        edge("e3", "memory", "gelu"),
        edge("e4", "tgt", "decoder", "tgt"),
        edge("e5", "gelu", "decoder", "memory"),
        edge("e6", "decoder", "flat"),
        edge("e7", "flat", "head"),
        edge("e8", "head", "output"),
    ]
    decoder = {
        "version": 1,
        "name": "sequence-decoder",
        "nodes": [
            node("input", "input", {"shape": "8,4"}),
            node("tgt", "linear", {"in_features": 4, "out_features": 8}),
            node("memory", "linear", {"in_features": 4, "out_features": 8}),
            node("gelu", "gelu", {}),
            node("decoder", "decoder", {"embed_dim": 8, "num_heads": 2, "ff_dim": 16, "dropout": 0}),
            node("flat", "flatten", {}),
            node("head", "linear", {"in_features": 64, "out_features": 2}),
            node("output", "output", {}),
            node("loss", "loss", {"loss_type": "cross_entropy", "huber_delta": 1}),
            node("opt", "optimizer", {"optimizer_type": "adam", "learning_rate": 0.03, "momentum": 0.9, "weight_decay": 0}),
        ],
        "edges": decoder_edges,
    }
    return encoder, decoder


def test_transformer_encoder_and_decoder_real_forward() -> None:
    uploaded = upload_sample("sequence_signals.csv", "[8,4]")
    try:
        encoder, decoder = sequence_graphs()
        for graph, expected in [(encoder, [120, 2]), (decoder, [120, 2])]:
            inferred = client.post("/api/infer", json=graph).json()
            assert inferred["valid"] is True, inferred["errors"]
            result = client.post("/api/run", json={**graph, "data_id": uploaded["dataId"]}).json()
            assert result["success"] is True, result
            assert result["outputShape"] == expected
            assert result["inputSource"] == "imported"
            assert result["task"]["classNames"] == ["sine", "square"]
    finally:
        client.delete(f"/api/data/{uploaded['dataId']}")


def test_swiglu_activation_real_forward() -> None:
    uploaded = upload_sample("iris.csv", "[4]")
    graph = {
        "version": 1,
        "name": "swiglu",
        "nodes": [
            node("input", "input", {"shape": "4"}),
            node("linear1", "linear", {"in_features": 4, "out_features": 16}),
            node("gelu", "gelu", {}),
            node("swiglu", "swiglu", {"in_features": 16, "hidden_features": 32, "out_features": 16}),
            node("head", "linear", {"in_features": 16, "out_features": 3}),
            node("output", "output", {}),
        ],
        "edges": [
            edge("e1", "input", "linear1"),
            edge("e2", "linear1", "gelu"),
            edge("e3", "gelu", "swiglu"),
            edge("e4", "swiglu", "head"),
            edge("e5", "head", "output"),
        ],
    }
    try:
        inferred = client.post("/api/infer", json=graph).json()
        assert inferred["valid"] is True, inferred["errors"]
        result = client.post("/api/run", json={**graph, "data_id": uploaded["dataId"]}).json()
        assert result["success"] is True, result
        assert result["outputShape"] == [150, 3]
    finally:
        client.delete(f"/api/data/{uploaded['dataId']}")


def test_transformer_export_code_runs_standalone(tmp_path) -> None:
    encoder, _ = sequence_graphs()
    # Config nodes are harmless for exported inference code.
    graph = GraphDocument.model_validate(encoder)
    code = export_pytorch_code(graph, model_name="TransformerCheck")
    assert "nn.TransformerEncoderLayer" in code
    assert "nn.MultiheadAttention" in code
    assert "F.gelu" in code
    output_file = tmp_path / "transformer_check.py"
    output_file.write_text(code, encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(output_file)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "输出形状: (1, 2)" in completed.stdout


def test_cuda_selection_path_is_safe_when_unavailable() -> None:
    assert resolve_device("cpu").type == "cpu"
    if torch.cuda.is_available():
        assert resolve_device("cuda:0").type == "cuda"
    else:
        with pytest.raises(ValueError, match="CUDA"):
            resolve_device("cuda")
        with pytest.raises(ValueError, match="CUDA"):
            resolve_device("cuda:0")


def nano_gpt_graph() -> dict:
    return {
        "version": 1,
        "name": "nanogpt-mini",
        "nodes": [
            node("input", "input", {"shape": "8,16"}),
            node("token", "linear", {"in_features": 16, "out_features": 16}),
            node("pos", "positional_encoding", {"max_seq_len": 16, "embed_dim": 16}),
            node("add0", "add", {}),
            node("ln", "layer_norm", {"normalized_shape": 16}),
            node("attn", "attention", {"embed_dim": 16, "num_heads": 4, "dropout": 0, "causal": "true"}),
            node("add1", "add", {}),
            node("swi", "swiglu", {"in_features": 16, "hidden_features": 32, "out_features": 16}),
            node("add2", "add", {}),
            node("head", "linear", {"in_features": 16, "out_features": 16}),
            node("output", "output", {}),
            node("loss", "loss", {"loss_type": "next_token", "huber_delta": 1}),
            node("opt", "optimizer", {"optimizer_type": "adamw", "learning_rate": 0.01, "momentum": 0.9, "weight_decay": 0.01}),
        ],
        "edges": [
            edge("e1", "input", "token"),
            edge("e2", "token", "pos"),
            edge("e3", "token", "add0", "a"),
            edge("e4", "pos", "add0", "b"),
            edge("e5", "add0", "ln"),
            edge("e6", "ln", "attn"),
            edge("e7", "add0", "add1", "a"),
            edge("e8", "attn", "add1", "b"),
            edge("e9", "add1", "swi"),
            edge("e10", "add1", "add2", "a"),
            edge("e11", "swi", "add2", "b"),
            edge("e12", "add2", "head"),
            edge("e13", "head", "output"),
        ],
    }


def test_nanogpt_inference_and_next_token_training_stream() -> None:
    uploaded = upload_sample("nanogpt_tokens.csv", "[8,16]")
    graph = nano_gpt_graph()
    try:
        inferred = client.post("/api/infer", json=graph).json()
        assert inferred["valid"] is True, inferred["errors"]
        assert inferred["nodes"]["attn"]["outputShape"] == [1, 8, 16]
        assert inferred["nodes"]["pos"]["outputShape"] == [1, 8, 16]

        result = client.post("/api/run", json={**graph, "data_id": uploaded["dataId"]}).json()
        assert result["success"] is True, result
        assert result["outputShape"] == [32, 8, 16]
        assert result["task"]["type"] == "language_model"

        events: list[dict] = []
        with client.stream(
            "POST",
            "/api/visualize/stream",
            json={**graph, "data_id": uploaded["dataId"], "epochs": 2, "learning_rate": 0.05},
        ) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if line.strip():
                    events.append(json.loads(line))
        assert events[0]["device"] == events[-1]["device"] == str(resolve_device("auto"))
        assert events[0]["taskType"] == "language_model"
        assert events[0]["lossName"] == "CrossEntropyLoss (next token)"
        assert events[0]["optimizerName"] == "AdamW"
        assert len([event for event in events if event["type"] == "epoch"]) == 2
        assert any(event["gradients"] for event in events if event["type"] == "epoch")
        gradients = events[1]["gradients"]
        assert len({item["parameter"] for item in gradients}) == len(gradients)
        assert events[-1]["type"] == "done"
    finally:
        client.delete(f"/api/data/{uploaded['dataId']}")
