"""设备选择与安装策略的边界测试，不需要真实的多卡环境。"""

from types import SimpleNamespace

import pytest
import torch

import setup_backend as setup
from app.compute import compute_info
from app.runtime import resolve_device


def test_skip_failed_gpu_and_stop_at_first_usable(monkeypatch):
    checked = []
    original_ones = torch.ones

    def fake_ones(size, *, device):
        if device != "cpu":
            checked.append(device)
        if device == "cuda:0":
            raise RuntimeError("设备自检失败")
        return original_ones(size)

    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda n: SimpleNamespace(name=f"GPU {n}", total_memory=8 * 1024**3))
    monkeypatch.setattr(torch, "ones", fake_ones)

    assert str(resolve_device("cpu")) == "cpu"
    assert not checked
    assert str(resolve_device()) == "cuda:1"
    assert checked == ["cuda:0", "cuda:1"]
    checked.clear()
    assert str(resolve_device("cuda:2")) == "cuda:2"
    assert checked == ["cuda:2"]
    with pytest.raises(ValueError, match="自检失败"):
        resolve_device("cuda:0")
    with pytest.raises(ValueError, match="不可用"):
        resolve_device("cuda:3")
    info = compute_info()
    assert info["autoDevice"] == "cuda:1"
    assert [d["available"] for d in info["devices"]] == [True, False, True, True]


@pytest.mark.parametrize("version", [None, "13.0"])
def test_unavailable_cuda(monkeypatch, version):
    monkeypatch.setattr(torch.version, "cuda", version)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    notices = []
    assert str(resolve_device("auto", notices)) == "cpu"
    assert "CPU" in notices[0] and "CUDA" in notices[0]
    assert compute_info()["autoDevice"] == "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("cuda")


@pytest.mark.parametrize(("output", "channel"), [
    ("CUDA UMD Version: 13.3", "cu132"),
    ("CUDA Version: 13.0", "cu130"),
    ("CUDA Version: 12.8", "cu126"),
    ("CUDA Version: 12.5", None),
    ("", None),
])
def test_cuda_channel(output, channel):
    assert setup.cuda_channel(output) == channel


def test_setup_reuses_working_torch(monkeypatch):
    monkeypatch.setattr(setup, "probe_compute", lambda _: {"autoDevice": "cuda:1"})
    monkeypatch.setattr(setup, "detect_channel", lambda: pytest.fail("已有可用的 CUDA"))
    assert setup.configure_torch("auto")["autoDevice"] == "cuda:1"


def test_setup_fallback_only_in_auto_mode(monkeypatch):
    calls = []
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def fake_install(channel):
        calls.append(channel)
        if channel != "cpu":
            raise OSError("下载失败")
        return {"autoDevice": "cpu"}

    monkeypatch.setattr(setup, "probe_compute", lambda _: {"autoDevice": None})
    monkeypatch.setattr(setup, "detect_channel", lambda: "cu130")
    monkeypatch.setattr(setup, "install_torch", fake_install)
    assert setup.configure_torch("auto")["autoDevice"] == "cpu"
    assert calls == ["cu130", "cpu"]
    calls.clear()
    with pytest.raises(SystemExit, match="CUDA"):
        setup.configure_torch("cuda")
    assert calls == ["cu130"]


def test_setup_respects_hidden_gpus(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(setup, "probe_compute", lambda _: {"autoDevice": "cpu", "cudaVersion": "13.0"})
    monkeypatch.setattr(setup, "install_torch", lambda _: pytest.fail("不应重新安装 PyTorch"))
    assert setup.configure_torch("auto")["autoDevice"] == "cpu"
    with pytest.raises(SystemExit, match="CUDA"):
        setup.configure_torch("cuda")
