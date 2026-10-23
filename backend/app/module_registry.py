"""Declarative module registry.

Adding a new visual module starts here.  The frontend reads these definitions
from GET /api/modules, and the graph engine dispatches shape rules by node type.
"""

from __future__ import annotations

from typing import Any


MODULE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "input",
        "label": "Input",
        "displayName": "输入",
        "category": "基础",
        "color": "#22c55e",
        "icon": "IN",
        "description": "模型输入张量。形状不包含 batch 维度，运行时 batch=1。",
        "params": [
            {
                "name": "shape",
                "label": "单样本形状",
                "type": "string",
                "default": "784",
                "placeholder": "例如 784 或 3,32,32",
                "help": "用逗号分隔，不要写 batch 维度。",
            }
        ],
    },
    {
        "type": "linear",
        "label": "Linear",
        "displayName": "全连接层",
        "category": "基础",
        "color": "#6366f1",
        "icon": "L",
        "description": "对最后一维做线性变换；输入最后一维必须等于 in_features。",
        "params": [
            {"name": "in_features", "label": "输入特征数", "type": "number", "default": 784, "min": 1, "max": 1000000},
            {"name": "out_features", "label": "输出特征数", "type": "number", "default": 128, "min": 1, "max": 1000000},
        ],
    },
    {
        "type": "conv2d",
        "label": "Conv2D",
        "displayName": "二维卷积",
        "category": "视觉",
        "color": "#ec4899",
        "icon": "C",
        "description": "二维卷积；输入必须为 [batch, channels, height, width]。",
        "params": [
            {"name": "in_channels", "label": "输入通道", "type": "number", "default": 1, "min": 1, "max": 4096},
            {"name": "out_channels", "label": "输出通道", "type": "number", "default": 8, "min": 1, "max": 4096},
            {"name": "kernel_size", "label": "卷积核", "type": "number", "default": 3, "min": 1, "max": 511},
            {"name": "stride", "label": "步长", "type": "number", "default": 1, "min": 1, "max": 64},
            {"name": "padding", "label": "填充", "type": "number", "default": 1, "min": 0, "max": 255},
        ],
    },
    {
        "type": "relu",
        "label": "ReLU",
        "displayName": "激活函数",
        "category": "基础",
        "color": "#f59e0b",
        "icon": "σ",
        "description": "逐元素 ReLU 激活，不改变形状。",
        "params": [],
    },
    {
        "type": "flatten",
        "label": "Flatten",
        "displayName": "展平",
        "category": "基础",
        "color": "#14b8a6",
        "icon": "F",
        "description": "保留 batch 维，把其余维度展平。",
        "params": [],
    },
    {
        "type": "add",
        "label": "Add",
        "displayName": "相加",
        "category": "组合",
        "color": "#8b5cf6",
        "icon": "+",
        "description": "两个输入 Tensor 逐元素相加；两个输入形状必须相同。",
        "params": [],
    },
    {
        "type": "output",
        "label": "Output",
        "displayName": "输出",
        "category": "基础",
        "color": "#ef4444",
        "icon": "OUT",
        "description": "模型的唯一输出。运行后展示输出形状与数值摘要。",
        "params": [],
    },
]

MODULE_BY_TYPE: dict[str, dict[str, Any]] = {item["type"]: item for item in MODULE_DEFINITIONS}

NODE_TYPES = set(MODULE_BY_TYPE)

TARGET_HANDLES: dict[str, tuple[str, ...]] = {
    "input": (),
    "linear": ("in",),
    "conv2d": ("in",),
    "relu": ("in",),
    "flatten": ("in",),
    "add": ("a", "b"),
    "output": ("in",),
}

SOURCE_HANDLES: dict[str, tuple[str, ...]] = {
    "input": ("out",),
    "linear": ("out",),
    "conv2d": ("out",),
    "relu": ("out",),
    "flatten": ("out",),
    "add": ("out",),
    "output": (),
}

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    node_type: {p["name"]: p["default"] for p in definition["params"]}
    for node_type, definition in MODULE_BY_TYPE.items()
}
