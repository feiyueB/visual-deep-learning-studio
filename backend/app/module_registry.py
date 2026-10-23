"""Declarative module registry.

Adding a new visual module starts here.  The frontend mirrors this catalogue,
while the graph engine/runtime/exporter dispatch by ``type``.
"""

from __future__ import annotations

from typing import Any


def number(name: str, label: str, default: int | float, minimum: float = 1, maximum: float = 1_000_000) -> dict[str, Any]:
    return {"name": name, "label": label, "type": "number", "default": default, "min": minimum, "max": maximum}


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
        "params": [number("in_features", "输入特征数", 784), number("out_features", "输出特征数", 128)],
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
            number("in_channels", "输入通道", 1, 1, 4096),
            number("out_channels", "输出通道", 8, 1, 4096),
            number("kernel_size", "卷积核", 3, 1, 511),
            number("stride", "步长", 1, 1, 64),
            number("padding", "填充", 1, 0, 255),
        ],
    },
    {
        "type": "relu",
        "label": "ReLU",
        "displayName": "激活函数",
        "category": "激活",
        "color": "#f59e0b",
        "icon": "σ",
        "description": "逐元素 ReLU 激活，不改变形状。",
        "params": [],
    },
    {
        "type": "gelu",
        "label": "GELU",
        "displayName": "高斯激活",
        "category": "激活",
        "color": "#fbbf24",
        "icon": "G",
        "description": "Transformer 常用的 GELU 激活，不改变形状。",
        "params": [],
    },
    {
        "type": "silu",
        "label": "SiLU",
        "displayName": "S 型线性单元",
        "category": "激活",
        "color": "#f59e0b",
        "icon": "S",
        "description": "SiLU / Swish 激活，不改变形状。",
        "params": [],
    },
    {
        "type": "tanh",
        "label": "Tanh",
        "displayName": "双曲正切",
        "category": "激活",
        "color": "#eab308",
        "icon": "T",
        "description": "Tanh 激活，不改变形状。",
        "params": [],
    },
    {
        "type": "sigmoid",
        "label": "Sigmoid",
        "displayName": "Sigmoid 激活",
        "category": "激活",
        "color": "#eab308",
        "icon": "SG",
        "description": "Sigmoid 激活，不改变形状。",
        "params": [],
    },
    {
        "type": "swiglu",
        "label": "SwiGLU",
        "displayName": "门控前馈块",
        "category": "激活",
        "color": "#f59e0b",
        "icon": "SW",
        "description": "真实参数化的 SwiGLU：down(SiLU(gate(x)) * up(x))。",
        "params": [
            number("in_features", "输入特征数", 16),
            number("hidden_features", "隐藏特征数", 32),
            number("out_features", "输出特征数", 16),
        ],
    },
    {
        "type": "attention",
        "label": "Attention",
        "displayName": "多头自注意力",
        "category": "Transformer",
        "color": "#06b6d4",
        "icon": "AT",
        "description": "多头自注意力；输入/输出形状为 [batch, seq, embed_dim]。",
        "params": [
            number("embed_dim", "Embedding 维度", 8),
            number("num_heads", "注意力头数", 2),
            number("dropout", "Dropout", 0.0, 0, 0.9),
            {
                "name": "causal",
                "label": "因果掩码",
                "type": "select",
                "default": "false",
                "options": [
                    {"label": "否（双向）", "value": "false"},
                    {"label": "是（GPT 因果）", "value": "true"},
                ],
            },
        ],
    },
    {
        "type": "encoder",
        "label": "Encoder",
        "displayName": "Transformer Encoder",
        "category": "Transformer",
        "color": "#0891b2",
        "icon": "EN",
        "description": "一个 Transformer Encoder Layer，保持 [batch, seq, embed_dim] 形状。",
        "params": [
            number("embed_dim", "Embedding 维度", 8),
            number("num_heads", "注意力头数", 2),
            number("ff_dim", "前馈维度", 16),
            number("dropout", "Dropout", 0.0, 0, 0.9),
        ],
    },
    {
        "type": "decoder",
        "label": "Decoder",
        "displayName": "Transformer Decoder",
        "category": "Transformer",
        "color": "#0e7490",
        "icon": "DE",
        "description": "Transformer Decoder Layer，需要 tgt 和 memory 两个输入。",
        "params": [
            number("embed_dim", "Embedding 维度", 8),
            number("num_heads", "注意力头数", 2),
            number("ff_dim", "前馈维度", 16),
            number("dropout", "Dropout", 0.0, 0, 0.9),
        ],
    },
    {
        "type": "positional_encoding",
        "label": "PosEncoding",
        "displayName": "位置编码",
        "category": "Transformer",
        "color": "#0d9488",
        "icon": "PE",
        "description": "可学习位置编码，为 [batch, seq, embed_dim] 加入位置信息。",
        "params": [number("max_seq_len", "最大序列长度", 32), number("embed_dim", "Embedding 维度", 16)],
    },
    {
        "type": "layer_norm",
        "label": "LayerNorm",
        "displayName": "层归一化",
        "category": "Transformer",
        "color": "#14b8a6",
        "icon": "LN",
        "description": "对最后一维做 LayerNorm，保持形状不变。",
        "params": [number("normalized_shape", "归一化维度", 16)],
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
    {
        "type": "loss",
        "label": "Loss",
        "displayName": "损失函数",
        "category": "训练配置",
        "color": "#fb7185",
        "icon": "LS",
        "description": "训练配置节点；不参与前向图连线，供可视化训练选择损失函数。",
        "params": [
            {
                "name": "loss_type",
                "label": "损失函数",
                "type": "select",
                "default": "auto",
                "options": [
                    {"label": "自动选择", "value": "auto"},
                    {"label": "CrossEntropy (分类)", "value": "cross_entropy"},
                    {"label": "MSE (回归)", "value": "mse"},
                    {"label": "L1 (回归)", "value": "l1"},
                    {"label": "Huber (回归)", "value": "huber"},
                    {"label": "Next Token (语言模型)", "value": "next_token"},
                ],
            },
            number("huber_delta", "Huber delta", 1.0, 0.0001, 1000),
        ],
    },
    {
        "type": "optimizer",
        "label": "Optimizer",
        "displayName": "优化器",
        "category": "训练配置",
        "color": "#a78bfa",
        "icon": "OP",
        "description": "训练配置节点；选择 Adam、AdamW、SGD 或 RMSprop。",
        "params": [
            {
                "name": "optimizer_type",
                "label": "优化器",
                "type": "select",
                "default": "adam",
                "options": [
                    {"label": "Adam", "value": "adam"},
                    {"label": "AdamW", "value": "adamw"},
                    {"label": "SGD", "value": "sgd"},
                    {"label": "RMSprop", "value": "rmsprop"},
                ],
            },
            number("learning_rate", "学习率", 0.05, 0.000001, 1),
            number("momentum", "SGD Momentum", 0.9, 0, 0.999),
            number("weight_decay", "Weight Decay", 0.0, 0, 1),
        ],
    },
]

MODULE_BY_TYPE: dict[str, dict[str, Any]] = {item["type"]: item for item in MODULE_DEFINITIONS}
NODE_TYPES = set(MODULE_BY_TYPE)
CONFIG_NODE_TYPES = {"loss", "optimizer"}

TARGET_HANDLES: dict[str, tuple[str, ...]] = {
    "input": (),
    "linear": ("in",),
    "conv2d": ("in",),
    "relu": ("in",),
    "gelu": ("in",),
    "silu": ("in",),
    "tanh": ("in",),
    "sigmoid": ("in",),
    "swiglu": ("in",),
    "attention": ("in",),
    "encoder": ("in",),
    "decoder": ("tgt", "memory"),
    "positional_encoding": ("in",),
    "layer_norm": ("in",),
    "flatten": ("in",),
    "add": ("a", "b"),
    "output": ("in",),
    "loss": (),
    "optimizer": (),
}

SOURCE_HANDLES: dict[str, tuple[str, ...]] = {
    **{node_type: ("out",) for node_type in NODE_TYPES},
    "input": ("out",),
    "output": (),
    "loss": (),
    "optimizer": (),
}

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    node_type: {p["name"]: p["default"] for p in definition["params"]}
    for node_type, definition in MODULE_BY_TYPE.items()
}
