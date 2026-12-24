"""对照 Python 兼容路径验证 Rust 扩展的计算结果。"""

import base64
import io

import numpy as np
import pytest
import torch
from PIL import Image

from app import data_store, training, runtime
from app.graph_engine import build_node_config, infer_graph
from app.native import native
from app.schemas import GraphDocument
from test_api import nano_gpt_graph

pytestmark = pytest.mark.skipif(native is None, reason="需要先构建 Rust 扩展")


@pytest.mark.parametrize(("text", "shape", "mode"), [
    ("a,b,类别\n1,2,猫\n3,4,狗", [2], "auto"),
    ("\ufeffa;;target\r\n1;2;0\r\n3;4;1", [2], "last"),
    ('feature_0,label\n1,"a,b"\n2,c', None, "auto"),
    ("1,2,3,4\n5,6,7,8", [2, 2], "none"),
    ("1\t2\n3\t4", None, "auto"),
    ("1,2\n3,classB", [1], "auto"),
])
def test_table_matches_fallback(monkeypatch, text, shape, mode):
    args = (text.encode(), shape, mode)
    actual = data_store._load_csv(*args)
    monkeypatch.setattr(data_store, "native", None)
    reference = data_store._load_csv(*args)
    np.testing.assert_array_equal(actual.pop("array"), reference.pop("array"))
    assert actual == reference


def test_branch_lifetime_and_invalid_topology():
    plan = native.ExecutionPlan([(torch.relu, [0]), (torch.add, [1, 1]), (torch.add, [1, 2])], 3)
    x = torch.tensor([-1., 3.], requires_grad=True)
    y = plan(x)
    assert y.tolist() == [0., 9.]
    y.sum().backward()
    assert x.grad.tolist() == [0., 3.]
    with pytest.raises(ValueError, match="拓扑"):
        native.ExecutionPlan([(torch.relu, [1])], 1)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_forward_and_backward_match(monkeypatch, device):
    graph = GraphDocument.model_validate(nano_gpt_graph())
    args = graph, *build_node_config(graph, infer_graph(graph))
    model = runtime.DynamicGraphModel(*args).to(device)
    monkeypatch.setattr(runtime, "native", None)
    reference = runtime.DynamicGraphModel(*args).to(device)
    reference.load_state_dict(model.state_dict())
    x = torch.randn(3, 8, 16, device=device)
    a, b = model(x), reference(x)
    torch.testing.assert_close(a, b)
    for output in (a, b):
        output.square().sum().backward()
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)


def pixels(image):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(image.split(",")[1]))), dtype=int)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_snapshot_preserves_full_norm_and_colors(device):
    gradients = [torch.zeros(64, device=device), torch.linspace(-1, 2, 5000, device=device)]
    gradients[1][-1] = 100
    for grad, (norm, image) in zip(gradients, native.snapshots(gradients), strict=True):
        assert norm == pytest.approx(grad.norm().item(), rel=1e-5)
        expected = training._render_gradient_image(grad)
        np.testing.assert_allclose(pixels(image), pixels(expected), atol=1)
