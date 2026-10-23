"""Generate standalone, runnable PyTorch source from a graph."""

from __future__ import annotations

from .graph_engine import infer_graph, parse_input_shape
from .schemas import GraphDocument


def export_pytorch_code(graph: GraphDocument, model_name: str = "ExportedModel") -> str:
    inference = infer_graph(graph)
    if not inference["valid"]:
        messages = "；".join(item["message"] for item in inference["errors"][:5])
        raise ValueError(f"计算图无效，无法导出代码：{messages}")

    node_by_id = {node.id: node for node in graph.nodes}
    topo = inference["topologicalOrder"]
    variable_names = {node_id: f"v{index}" for index, node_id in enumerate(topo)}
    sources: dict[tuple[str, str], str] = {}
    for edge in graph.edges:
        sources[(edge.target, edge.targetHandle or "in")] = edge.source

    input_node = next(node for node in graph.nodes if node.type == "input")
    input_shape = parse_input_shape(input_node.data.params.get("shape", "784"))

    init_lines: list[str] = [
        "        super().__init__()",
        f"        self.input_shape = {tuple([1, *input_shape])!r}",
        "        self.output_shape = " + repr(tuple(inference["nodes"][next(n.id for n in graph.nodes if n.type == 'output')]["outputShape"] or ())),
    ]
    forward_lines: list[str] = []
    output_variable = ""

    for index, node_id in enumerate(topo):
        node = node_by_id[node_id]
        variable = variable_names[node_id]
        source_var = lambda handle="in": variable_names[sources[(node_id, handle)]]

        if node.type == "input":
            forward_lines.append(f"        # Input: 单样本形状 {tuple(input_shape)}")
            forward_lines.append(f"        {variable} = x")
        elif node.type == "linear":
            params = node.data.params
            init_lines.append(
                f"        self.m{index} = nn.Linear("
                f"{int(params.get('in_features', 784))}, {int(params.get('out_features', 128))})"
            )
            forward_lines.append(f"        # Linear ({index})")
            forward_lines.append(f"        {variable} = self.m{index}({source_var()})")
        elif node.type == "conv2d":
            params = node.data.params
            init_lines.append(
                f"        self.m{index} = nn.Conv2d("
                f"{int(params.get('in_channels', 1))}, {int(params.get('out_channels', 8))}, "
                f"kernel_size={int(params.get('kernel_size', 3))}, "
                f"stride={int(params.get('stride', 1))}, "
                f"padding={int(params.get('padding', 0))})"
            )
            forward_lines.append(f"        # Conv2D ({index})")
            forward_lines.append(f"        {variable} = self.m{index}({source_var()})")
        elif node.type in {"relu", "gelu", "silu", "tanh", "sigmoid"}:
            op = {
                "relu": "F.relu",
                "gelu": "F.gelu",
                "silu": "F.silu",
                "tanh": "torch.tanh",
                "sigmoid": "torch.sigmoid",
            }[node.type]
            forward_lines.append(f"        # {node.type} ({index})")
            forward_lines.append(f"        {variable} = {op}({source_var()})")
        elif node.type == "swiglu":
            params = node.data.params
            init_lines.append(
                f"        self.m{index}_gate = nn.Linear({int(params.get('in_features', 16))}, "
                f"{int(params.get('hidden_features', 32))}, bias=False)"
            )
            init_lines.append(
                f"        self.m{index}_up = nn.Linear({int(params.get('in_features', 16))}, "
                f"{int(params.get('hidden_features', 32))}, bias=False)"
            )
            init_lines.append(
                f"        self.m{index}_down = nn.Linear({int(params.get('hidden_features', 32))}, "
                f"{int(params.get('out_features', 16))}, bias=False)"
            )
            forward_lines.append(f"        # SwiGLU ({index})")
            forward_lines.append(
                f"        {variable} = self.m{index}_down("
                f"F.silu(self.m{index}_gate({source_var()})) * self.m{index}_up({source_var()}))"
            )
        elif node.type == "attention":
            params = node.data.params
            causal = str(params.get("causal", "false")).lower() in {"true", "1", "yes"}
            init_lines.append(
                f"        self.m{index} = nn.MultiheadAttention("
                f"embed_dim={int(params.get('embed_dim', 8))}, "
                f"num_heads={int(params.get('num_heads', 2))}, "
                f"dropout={float(params.get('dropout', 0.0))}, batch_first=True)"
            )
            forward_lines.append(f"        # Attention ({index})")
            if causal:
                forward_lines.append(f"        _seq = {source_var()}.shape[1]")
                forward_lines.append(
                    f"        _mask = torch.triu(torch.ones(_seq, _seq, dtype=torch.bool, device={source_var()}.device), diagonal=1)"
                )
                forward_lines.append(
                    f"        {variable}, _ = self.m{index}({source_var()}, {source_var()}, {source_var()}, need_weights=False, attn_mask=_mask)"
                )
            else:
                forward_lines.append(
                    f"        {variable}, _ = self.m{index}({source_var()}, {source_var()}, {source_var()}, need_weights=False)"
                )
        elif node.type == "positional_encoding":
            params = node.data.params
            init_lines.append(
                f"        self.m{index} = nn.Parameter(torch.zeros(1, {int(params.get('max_seq_len', 32))}, {int(params.get('embed_dim', 16))}))"
            )
            forward_lines.append(f"        # PosEncoding ({index})")
            forward_lines.append(f"        {variable} = {source_var()} + self.m{index}[:, :{source_var()}.shape[1], :]")
        elif node.type == "layer_norm":
            params = node.data.params
            init_lines.append(
                f"        self.m{index} = nn.LayerNorm({int(params.get('normalized_shape', 16))})"
            )
            forward_lines.append(f"        # LayerNorm ({index})")
            forward_lines.append(f"        {variable} = self.m{index}({source_var()})")
        elif node.type in {"encoder", "decoder"}:
            params = node.data.params
            layer = "TransformerEncoderLayer" if node.type == "encoder" else "TransformerDecoderLayer"
            init_lines.append(
                f"        self.m{index} = nn.{layer}("
                f"d_model={int(params.get('embed_dim', 8))}, "
                f"nhead={int(params.get('num_heads', 2))}, "
                f"dim_feedforward={int(params.get('ff_dim', 16))}, "
                f"dropout={float(params.get('dropout', 0.0))}, "
                "activation='gelu', batch_first=True, norm_first=True)"
            )
            forward_lines.append(f"        # {node.type} ({index})")
            if node.type == "encoder":
                forward_lines.append(f"        {variable} = self.m{index}({source_var()})")
            else:
                forward_lines.append(
                    f"        {variable} = self.m{index}({source_var('tgt')}, {source_var('memory')})"
                )
        elif node.type in {"loss", "optimizer"}:
            forward_lines.append(f"        # {node.type} 配置节点不参与前向计算 ({index})")
        elif node.type == "flatten":
            forward_lines.append(f"        # Flatten ({index})")
            forward_lines.append(f"        {variable} = torch.flatten({source_var()}, start_dim=1)")
        elif node.type == "add":
            forward_lines.append(f"        # Add ({index})")
            forward_lines.append(
                f"        {variable} = {source_var('a')} + {source_var('b')}"
            )
        elif node.type == "output":
            forward_lines.append(f"        # Output ({index})")
            forward_lines.append(f"        {variable} = {source_var()}")
            output_variable = variable

    class_name = _safe_class_name(model_name)
    code = f'''"""由 Visual Deep Learning Studio 导出的 PyTorch 模型。

运行方式:
    python {class_name.lower()}.py

依赖:
    pip install torch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class {class_name}(nn.Module):
    """根据可视化计算图自动生成的模型。"""

    def __init__(self):
{chr(10).join(init_lines)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
{chr(10).join(forward_lines)}
        return {output_variable or "x"}


if __name__ == "__main__":
    model = {class_name}()
    model.eval()
    sample = torch.randn(*model.input_shape)
    with torch.inference_mode():
        result = model(sample)
    parameter_count = sum(p.numel() for p in model.parameters())
    print("输入形状:", tuple(sample.shape))
    print("输出形状:", tuple(result.shape))
    print("参数量:", parameter_count)
    print("输出示例:", result.flatten()[:10].tolist())
'''
    return code


def _safe_class_name(model_name: str) -> str:
    cleaned = "".join(char for char in model_name if char.isalnum())
    if not cleaned:
        return "ExportedModel"
    if cleaned[0].isdigit():
        cleaned = "Model" + cleaned
    return cleaned[:80]
