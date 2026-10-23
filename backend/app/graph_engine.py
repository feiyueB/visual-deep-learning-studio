"""Graph validation and Tensor shape inference.

The engine only interprets structured JSON.  It never evaluates user-supplied
Python source.  It returns machine-readable node/edge results plus friendly
Chinese explanations for the UI.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any

from .module_registry import (
    CONFIG_NODE_TYPES,
    MODULE_BY_TYPE,
    NODE_TYPES,
    SOURCE_HANDLES,
    TARGET_HANDLES,
)
from .schemas import GraphDocument, StudioNode

MAX_DIMS = 8
MAX_DIM_SIZE = 1_000_000
MAX_INPUT_ELEMENTS = 5_000_000
MAX_ACTIVATION_ELEMENTS = 20_000_000
MAX_PARAMETERS = 50_000_000


class ParamError(ValueError):
    """A user-correctable node parameter error."""


def parse_input_shape(value: Any) -> list[int]:
    """Parse an Input node shape without batch dimension."""
    if isinstance(value, list):
        raw_parts = value
    elif isinstance(value, str):
        cleaned = value.strip().replace("x", ",").replace("X", ",")
        if not cleaned:
            raise ParamError("输入形状不能为空。")
        raw_parts = [part.strip() for part in cleaned.split(",") if part.strip()]
    else:
        raise ParamError("输入形状必须是逗号分隔的数字，例如 784 或 3,32,32。")

    if len(raw_parts) > MAX_DIMS:
        raise ParamError(f"输入最多支持 {MAX_DIMS} 个维度。")

    dims: list[int] = []
    for part in raw_parts:
        try:
            dim = int(part)
        except (TypeError, ValueError) as exc:
            raise ParamError(f"输入形状里的 “{part}” 不是整数。") from exc
        if dim < 1 or dim > MAX_DIM_SIZE:
            raise ParamError(f"每个维度必须在 1 到 {MAX_DIM_SIZE} 之间。")
        dims.append(dim)

    if math.prod(dims) > MAX_INPUT_ELEMENTS:
        raise ParamError(f"输入元素数量过大，最多 {MAX_INPUT_ELEMENTS:,} 个。")
    return dims


def require_int(
    params: dict[str, Any],
    name: str,
    *,
    default: int,
    minimum: int = 1,
    maximum: int = 1_000_000,
) -> int:
    value = params.get(name, default)
    if isinstance(value, bool):
        raise ParamError(f"参数 {name} 必须是整数。")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ParamError(f"参数 {name} 必须是整数。") from exc
    if parsed < minimum or parsed > maximum:
        raise ParamError(f"参数 {name} 必须在 {minimum} 到 {maximum} 之间。")
    return parsed


def require_float(
    params: dict[str, Any],
    name: str,
    *,
    default: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    value = params.get(name, default)
    if isinstance(value, bool):
        raise ParamError(f"参数 {name} 必须是数字。")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ParamError(f"参数 {name} 必须是数字。") from exc
    if parsed < minimum or parsed > maximum:
        raise ParamError(f"参数 {name} 必须在 {minimum} 到 {maximum} 之间。")
    return parsed


def _node_name(node: StudioNode) -> str:
    definition = MODULE_BY_TYPE.get(node.type, {})
    label = definition.get("displayName") or definition.get("label") or node.type
    custom = node.data.label
    return f"{label} ({custom or node.id})"


def _empty_node_result() -> dict[str, Any]:
    return {
        "inputShapes": [],
        "outputShape": None,
        "valid": None,
        "error": None,
        "status": "unknown",
        "parameterCount": 0,
    }


def infer_graph(graph: GraphDocument) -> dict[str, Any]:
    """Validate a graph and infer all node input/output shapes.

    ``valid`` is False while the graph is incomplete.  The API deliberately
    returns HTTP 200 for graph validation failures so the editor can render
    every node-level error instead of losing the response in an exception.
    """
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    node_results: dict[str, dict[str, Any]] = {
        node.id: _empty_node_result() for node in graph.nodes
    }
    edge_results: dict[str, dict[str, Any]] = {
        edge.id: {"valid": True, "error": None} for edge in graph.edges
    }

    def add_error(message: str, *, node_id: str | None = None, edge_id: str | None = None) -> None:
        item: dict[str, Any] = {"message": message}
        if node_id is not None:
            item["nodeId"] = node_id
            node_results[node_id]["valid"] = False
            node_results[node_id]["status"] = "error"
            if node_results[node_id]["error"] is None:
                node_results[node_id]["error"] = message
        if edge_id is not None:
            item["edgeId"] = edge_id
            edge_results[edge_id]["valid"] = False
            edge_results[edge_id]["error"] = message
        errors.append(item)

    def add_warning(message: str, *, node_id: str | None = None) -> None:
        item: dict[str, Any] = {"message": message}
        if node_id is not None:
            item["nodeId"] = node_id
        warnings.append(item)

    if not graph.nodes:
        add_error("画布是空的。请从左侧模块面板拖入 Input、层和 Output。")
        return _result(graph, node_results, edge_results, errors, warnings, [], 0)

    # ---- Basic node validation -------------------------------------------------
    node_by_id: dict[str, StudioNode] = {}
    for node in graph.nodes:
        if node.id in node_by_id:
            add_error(f"节点 ID “{node.id}” 重复，请删除后重新添加节点。", node_id=node.id)
            continue
        node_by_id[node.id] = node
        if node.type not in NODE_TYPES:
            add_error(f"未知节点类型 “{node.type}”。", node_id=node.id)

    input_nodes = [node for node in graph.nodes if node.type == "input"]
    output_nodes = [node for node in graph.nodes if node.type == "output"]
    if len(input_nodes) != 1:
        add_error(f"计算图必须且只能有一个 Input 节点，当前有 {len(input_nodes)} 个。")
    if len(output_nodes) != 1:
        add_error(f"计算图必须且只能有一个 Output 节点，当前有 {len(output_nodes)} 个。")

    # ---- Edge validation -------------------------------------------------------
    incoming_ports: dict[tuple[str, str], list[str]] = defaultdict(list)
    outgoing: dict[str, list[str]] = defaultdict(list)
    edge_by_id = {}
    for edge in graph.edges:
        if edge.id in edge_by_id:
            add_error(f"连线 ID “{edge.id}” 重复。", edge_id=edge.id)
            continue
        edge_by_id[edge.id] = edge
        source = node_by_id.get(edge.source)
        target = node_by_id.get(edge.target)
        if source is None:
            add_error(f"连线 {edge.id} 的起点节点不存在。", edge_id=edge.id)
            continue
        if target is None:
            add_error(f"连线 {edge.id} 的终点节点不存在。", edge_id=edge.id)
            continue
        if edge.source == edge.target:
            add_error("节点不能连接到自己。", edge_id=edge.id)
            continue

        valid_source_handles = SOURCE_HANDLES.get(source.type, ())
        valid_target_handles = TARGET_HANDLES.get(target.type, ())
        source_handle = edge.sourceHandle or (valid_source_handles[0] if valid_source_handles else None)
        target_handle = edge.targetHandle or (valid_target_handles[0] if valid_target_handles else None)
        if source_handle not in valid_source_handles:
            add_error(
                f"{_node_name(source)} 没有可用的输出端口 “{edge.sourceHandle or '空'}”。",
                edge_id=edge.id,
            )
            continue
        if target_handle not in valid_target_handles:
            add_error(
                f"{_node_name(target)} 没有可用的输入端口 “{edge.targetHandle or '空'}”。",
                edge_id=edge.id,
            )
            continue

        outgoing[edge.source].append(edge.id)
        incoming_ports[(edge.target, target_handle)].append(edge.id)

    # Required input ports and cardinality.
    for node in graph.nodes:
        if node.id not in node_by_id:
            continue
        expected_handles = TARGET_HANDLES.get(node.type, ())
        if not expected_handles:
            if incoming_ports:
                incoming_to_input = [
                    edge_id
                    for (target_id, _), edge_ids in incoming_ports.items()
                    if target_id == node.id
                    for edge_id in edge_ids
                ]
                for edge_id in incoming_to_input:
                    add_error("Input 节点不能有输入连线。", edge_id=edge_id)
            continue
        for handle in expected_handles:
            edge_ids = incoming_ports.get((node.id, handle), [])
            if not edge_ids:
                add_error(
                    f"{_node_name(node)} 的输入端口 “{handle}” 还没有连接。",
                    node_id=node.id,
                )
            elif len(edge_ids) > 1:
                for edge_id in edge_ids:
                    add_error(
                        f"{_node_name(node)} 的输入端口 “{handle}” 只能连接一条线。",
                        node_id=node.id,
                        edge_id=edge_id,
                    )
        if node.type == "output" and outgoing.get(node.id):
            for edge_id in outgoing[node.id]:
                add_error("Output 节点不能再向外连线。", edge_id=edge_id)
        if node.type not in CONFIG_NODE_TYPES and node.type != "output" and not outgoing.get(node.id):
            add_warning(f"{_node_name(node)} 没有输出连线，不会影响最终结果。", node_id=node.id)

    # ---- Topological sort ------------------------------------------------------
    indegree = {node_id: 0 for node_id in node_by_id}
    adjacency: dict[str, list[str]] = defaultdict(list)
    for edge in graph.edges:
        if edge.source in node_by_id and edge.target in node_by_id and edge.source != edge.target:
            adjacency[edge.source].append(edge.target)
            indegree[edge.target] += 1
    queue = deque([node_id for node_id, degree in indegree.items() if degree == 0])
    topo: list[str] = []
    while queue:
        current = queue.popleft()
        topo.append(current)
        for neighbor in adjacency[current]:
            indegree[neighbor] -= 1
            if indegree[neighbor] == 0:
                queue.append(neighbor)
    if len(topo) != len(node_by_id):
        add_error("检测到环形连接。请删除形成回路的连线，计算图必须从 Input 单向流向 Output。")
        topo = []

    node_params: dict[str, dict[str, int]] = {}
    total_parameters = 0

    # ---- Shape propagation -----------------------------------------------------
    for node_id in topo:
        node = node_by_id[node_id]
        if node.type not in NODE_TYPES:
            continue
        result = node_results[node_id]

        input_shapes: list[list[int]] = []
        if node.type != "input":
            missing_upstream = False
            for handle in TARGET_HANDLES.get(node.type, ()):
                edge_ids = incoming_ports.get((node_id, handle), [])
                if not edge_ids:
                    missing_upstream = True
                    continue
                edge = edge_by_id[edge_ids[0]]
                upstream = node_results.get(edge.source, {})
                upstream_shape = upstream.get("outputShape")
                if upstream.get("status") == "error" or upstream_shape is None:
                    missing_upstream = True
                    continue
                input_shapes.append(upstream_shape)
            if missing_upstream:
                add_error(
                    f"{_node_name(node)} 没有收到有效输入，请先修复上游节点或端口连接。",
                    node_id=node_id,
                )
                continue

        result["inputShapes"] = input_shapes

        try:
            if node.type == "input":
                sample_shape = parse_input_shape(node.data.params.get("shape", "784"))
                output_shape = [1, *sample_shape]
            elif node.type == "linear":
                in_features = require_int(
                    node.data.params, "in_features", default=784, minimum=1, maximum=1_000_000
                )
                out_features = require_int(
                    node.data.params, "out_features", default=128, minimum=1, maximum=1_000_000
                )
                if not input_shapes:
                    raise ParamError("Linear 缺少输入。")
                shape = input_shapes[0]
                if len(shape) < 2:
                    raise ParamError(
                        f"Linear 需要至少 2D 输入 [batch, features]，当前输入是 {shape}。"
                    )
                if shape[-1] != in_features:
                    raise ParamError(
                        f"Linear 的 in_features={in_features}，但上游最后一维是 {shape[-1]}。"
                        f"请把 in_features 改成 {shape[-1]}，或调整上游输出。"
                    )
                output_shape = [*shape[:-1], out_features]
                params_count = in_features * out_features + out_features
                node_params[node_id] = {
                    "in_features": in_features,
                    "out_features": out_features,
                }
                result["parameterCount"] = params_count
                total_parameters += params_count
            elif node.type == "conv2d":
                in_channels = require_int(
                    node.data.params, "in_channels", default=1, minimum=1, maximum=4096
                )
                out_channels = require_int(
                    node.data.params, "out_channels", default=8, minimum=1, maximum=4096
                )
                kernel_size = require_int(
                    node.data.params, "kernel_size", default=3, minimum=1, maximum=511
                )
                stride = require_int(
                    node.data.params, "stride", default=1, minimum=1, maximum=64
                )
                padding = require_int(
                    node.data.params, "padding", default=1, minimum=0, maximum=255
                )
                if not input_shapes:
                    raise ParamError("Conv2D 缺少输入。")
                shape = input_shapes[0]
                if len(shape) != 4:
                    raise ParamError(
                        f"Conv2D 需要 4D 输入 [batch, C, H, W]，当前输入是 {shape}。"
                        "请把 Input 的形状设为类似 1,28,28（不含 batch），"
                        "并确认它直接或间接连接到了 Conv2D。"
                    )
                if shape[1] != in_channels:
                    raise ParamError(
                        f"Conv2D 的 in_channels={in_channels}，但输入通道数是 {shape[1]}。"
                        f"请把 in_channels 改成 {shape[1]}，或调整 Input 形状。"
                    )
                if shape[2] + 2 * padding < kernel_size or shape[3] + 2 * padding < kernel_size:
                    raise ParamError(
                        f"卷积核 {kernel_size} 大于带填充后的输入空间尺寸 "
                        f"{shape[2]}x{shape[3]}（padding={padding}）。请减小卷积核、增大填充或放大输入。"
                    )
                out_h = (shape[2] + 2 * padding - kernel_size) // stride + 1
                out_w = (shape[3] + 2 * padding - kernel_size) // stride + 1
                output_shape = [shape[0], out_channels, out_h, out_w]
                if math.prod(output_shape) > MAX_ACTIVATION_ELEMENTS:
                    raise ParamError(
                        f"卷积输出过大（{output_shape}），为保证服务安全已拒绝执行。"
                    )
                params_count = out_channels * (in_channels * kernel_size * kernel_size + 1)
                node_params[node_id] = {
                    "in_channels": in_channels,
                    "out_channels": out_channels,
                    "kernel_size": kernel_size,
                    "stride": stride,
                    "padding": padding,
                }
                result["parameterCount"] = params_count
                total_parameters += params_count
            elif node.type in {"relu", "gelu", "silu", "tanh", "sigmoid"}:
                output_shape = list(input_shapes[0])
            elif node.type == "swiglu":
                in_features = require_int(
                    node.data.params, "in_features", default=16, minimum=1, maximum=1_000_000
                )
                hidden_features = require_int(
                    node.data.params, "hidden_features", default=32, minimum=1, maximum=1_000_000
                )
                out_features = require_int(
                    node.data.params, "out_features", default=16, minimum=1, maximum=1_000_000
                )
                if not input_shapes:
                    raise ParamError("SwiGLU 缺少输入。")
                shape = input_shapes[0]
                if len(shape) < 2 or shape[-1] != in_features:
                    raise ParamError(
                        f"SwiGLU 的 in_features={in_features}，但输入形状是 {shape}，"
                        "最后一维必须等于 in_features。"
                    )
                output_shape = [*shape[:-1], out_features]
                params_count = in_features * hidden_features * 2 + hidden_features * out_features
                node_params[node_id] = {
                    "in_features": in_features,
                    "hidden_features": hidden_features,
                    "out_features": out_features,
                }
                result["parameterCount"] = params_count
                total_parameters += params_count
            elif node.type in {"attention", "encoder", "decoder"}:
                embed_dim = require_int(
                    node.data.params, "embed_dim", default=8, minimum=1, maximum=4096
                )
                num_heads = require_int(
                    node.data.params, "num_heads", default=2, minimum=1, maximum=128
                )
                dropout = require_float(
                    node.data.params, "dropout", default=0.0, minimum=0.0, maximum=0.9
                )
                if embed_dim % num_heads != 0:
                    raise ParamError(
                        f"Transformer 的 embed_dim={embed_dim} 必须能被 num_heads={num_heads} 整除。"
                    )
                if node.type == "decoder":
                    if len(input_shapes) != 2:
                        raise ParamError("Decoder 需要 tgt 和 memory 两个有效输入。")
                    for label, shape in zip(("tgt", "memory"), input_shapes):
                        if len(shape) != 3 or shape[-1] != embed_dim:
                            raise ParamError(
                                f"Decoder 的 {label} 输入必须是 [batch, seq, {embed_dim}]，当前是 {shape}。"
                            )
                    output_shape = list(input_shapes[0])
                    ff_dim = require_int(
                        node.data.params, "ff_dim", default=16, minimum=1, maximum=1_000_000
                    )
                    params_count = 8 * embed_dim * embed_dim + 2 * embed_dim * ff_dim + 24 * embed_dim + ff_dim
                else:
                    if not input_shapes:
                        raise ParamError(f"{node.type} 缺少输入。")
                    shape = input_shapes[0]
                    if len(shape) != 3 or shape[-1] != embed_dim:
                        raise ParamError(
                            f"{node.type} 需要 3D 输入 [batch, seq, {embed_dim}]，当前是 {shape}。"
                        )
                    output_shape = list(shape)
                    if node.type == "attention":
                        params_count = 4 * embed_dim * embed_dim + 4 * embed_dim
                    else:
                        ff_dim = require_int(
                            node.data.params, "ff_dim", default=16, minimum=1, maximum=1_000_000
                        )
                        params_count = 4 * embed_dim * embed_dim + 2 * embed_dim * ff_dim + 8 * embed_dim + ff_dim
                causal = str(node.data.params.get("causal", "false")).lower() in {"true", "1", "yes"}
                node_params[node_id] = {
                    "embed_dim": embed_dim,
                    "num_heads": num_heads,
                    "dropout": dropout,
                    "causal": causal,
                }
                if node.type in {"encoder", "decoder"}:
                    node_params[node_id]["ff_dim"] = require_int(
                        node.data.params, "ff_dim", default=16, minimum=1, maximum=1_000_000
                    )
                result["parameterCount"] = params_count
                total_parameters += params_count
            elif node.type == "positional_encoding":
                max_seq_len = require_int(
                    node.data.params, "max_seq_len", default=32, minimum=1, maximum=100000
                )
                embed_dim = require_int(
                    node.data.params, "embed_dim", default=16, minimum=1, maximum=1000000
                )
                if not input_shapes:
                    raise ParamError("位置编码缺少输入。")
                shape = input_shapes[0]
                if len(shape) != 3 or shape[-1] != embed_dim:
                    raise ParamError(
                        f"位置编码需要 [batch, seq, {embed_dim}] 输入，当前是 {shape}。"
                    )
                if shape[1] > max_seq_len:
                    raise ParamError(
                        f"序列长度 {shape[1]} 超过位置编码最大长度 max_seq_len={max_seq_len}。"
                    )
                output_shape = list(shape)
                params_count = max_seq_len * embed_dim
                node_params[node_id] = {
                    "max_seq_len": max_seq_len,
                    "embed_dim": embed_dim,
                }
                result["parameterCount"] = params_count
                total_parameters += params_count
            elif node.type == "layer_norm":
                normalized_shape = require_int(
                    node.data.params, "normalized_shape", default=16, minimum=1, maximum=1000000
                )
                if not input_shapes:
                    raise ParamError("LayerNorm 缺少输入。")
                shape = input_shapes[0]
                if len(shape) < 2 or shape[-1] != normalized_shape:
                    raise ParamError(
                        f"LayerNorm 的 normalized_shape={normalized_shape}，但输入最后一维是 "
                        f"{shape[-1] if shape else '—'}。"
                    )
                output_shape = list(shape)
                params_count = 2 * normalized_shape
                node_params[node_id] = {"normalized_shape": normalized_shape}
                result["parameterCount"] = params_count
                total_parameters += params_count
            elif node.type == "flatten":
                if not input_shapes:
                    raise ParamError("Flatten 缺少输入。")
                shape = input_shapes[0]
                if len(shape) < 2:
                    raise ParamError(f"Flatten 需要至少 2D 输入，当前输入是 {shape}。")
                flattened = math.prod(shape[1:])
                output_shape = [shape[0], flattened]
            elif node.type == "add":
                if len(input_shapes) != 2:
                    raise ParamError("Add 需要 a、b 两个有效输入。")
                if input_shapes[0] != input_shapes[1]:
                    raise ParamError(
                        f"Add 的两个输入形状必须完全相同，当前是 {input_shapes[0]} 和 "
                        f"{input_shapes[1]}。请让两条分支输出同样的形状。"
                    )
                output_shape = list(input_shapes[0])
            elif node.type == "output":
                output_shape = list(input_shapes[0])
            elif node.type == "loss":
                loss_type = str(node.data.params.get("loss_type", "auto"))
                if loss_type not in {"auto", "cross_entropy", "mse", "l1", "huber", "next_token"}:
                    raise ParamError("不支持的 Loss 类型。")
                require_float(
                    node.data.params, "huber_delta", default=1.0, minimum=0.0001, maximum=1000.0
                )
                output_shape = None
            elif node.type == "optimizer":
                optimizer_type = str(node.data.params.get("optimizer_type", "adam"))
                if optimizer_type not in {"adam", "adamw", "sgd", "rmsprop"}:
                    raise ParamError("不支持的 Optimizer 类型。")
                require_float(
                    node.data.params, "learning_rate", default=0.05, minimum=0.000001, maximum=1.0
                )
                require_float(node.data.params, "momentum", default=0.9, minimum=0.0, maximum=0.999)
                require_float(
                    node.data.params, "weight_decay", default=0.0, minimum=0.0, maximum=1.0
                )
                output_shape = None
            else:
                raise ParamError(f"暂不支持节点类型 {node.type}。")

            result["outputShape"] = output_shape
            result["valid"] = True
            result["status"] = "ok"
        except ParamError as exc:
            add_error(str(exc), node_id=node_id)

    if total_parameters > MAX_PARAMETERS:
        add_error(
            f"模型参数总量约 {total_parameters:,}，超过安全上限 {MAX_PARAMETERS:,}。"
            "请缩小层宽或减少层数。"
        )

    # ---- Reachability warning --------------------------------------------------
    if output_nodes:
        reachable: set[str] = set()
        stack = [output_nodes[0].id]
        incoming_by_target: dict[str, list[str]] = defaultdict(list)
        for edge in graph.edges:
            incoming_by_target[edge.target].append(edge.source)
        while stack:
            current = stack.pop()
            if current in reachable:
                continue
            reachable.add(current)
            stack.extend(incoming_by_target.get(current, []))
        for node in graph.nodes:
            if node.id not in reachable and node.type not in CONFIG_NODE_TYPES:
                add_warning(
                    f"{_node_name(node)} 不在通往 Output 的路径上，不会参与前向传播。",
                    node_id=node.id,
                )

    # Any node not touched by topological propagation is marked unknown.
    for node_id, result in node_results.items():
        if result["status"] == "unknown" and result["valid"] is None:
            result["error"] = "节点无法完成形状推断。"
            result["valid"] = False
            result["status"] = "error"

    return _result(
        graph, node_results, edge_results, errors, warnings, topo, total_parameters
    )


def _result(
    graph: GraphDocument,
    node_results: dict[str, dict[str, Any]],
    edge_results: dict[str, dict[str, Any]],
    errors: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    topo: list[str],
    total_parameters: int,
) -> dict[str, Any]:
    valid = not errors and len(graph.nodes) > 0
    return {
        "valid": valid,
        "nodes": node_results,
        "edges": edge_results,
        "errors": errors,
        "warnings": warnings,
        "topologicalOrder": topo,
        "parameterCount": total_parameters,
    }


def build_node_config(
    graph: GraphDocument, inference: dict[str, Any]
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Return the validated topological order and parsed PyTorch parameters."""
    if not inference["valid"]:
        raise ValueError("计算图无效，无法构建模型。")
    params: dict[str, dict[str, int]] = {}
    for node in graph.nodes:
        if node.type == "linear":
            params[node.id] = {
                "in_features": int(node.data.params.get("in_features", 784)),
                "out_features": int(node.data.params.get("out_features", 128)),
            }
        elif node.type == "conv2d":
            params[node.id] = {
                "in_channels": int(node.data.params.get("in_channels", 1)),
                "out_channels": int(node.data.params.get("out_channels", 8)),
                "kernel_size": int(node.data.params.get("kernel_size", 3)),
                "stride": int(node.data.params.get("stride", 1)),
                "padding": int(node.data.params.get("padding", 0)),
            }
        elif node.type == "swiglu":
            params[node.id] = {
                "in_features": int(node.data.params.get("in_features", 16)),
                "hidden_features": int(node.data.params.get("hidden_features", 32)),
                "out_features": int(node.data.params.get("out_features", 16)),
            }
        elif node.type in {"attention", "encoder", "decoder"}:
            params[node.id] = {
                "embed_dim": int(node.data.params.get("embed_dim", 8)),
                "num_heads": int(node.data.params.get("num_heads", 2)),
                "dropout": float(node.data.params.get("dropout", 0.0)),
                "causal": str(node.data.params.get("causal", "false")).lower() in {"true", "1", "yes"},
            }
            if node.type in {"encoder", "decoder"}:
                params[node.id]["ff_dim"] = int(node.data.params.get("ff_dim", 16))
        elif node.type == "positional_encoding":
            params[node.id] = {
                "max_seq_len": int(node.data.params.get("max_seq_len", 32)),
                "embed_dim": int(node.data.params.get("embed_dim", 16)),
            }
        elif node.type == "layer_norm":
            params[node.id] = {
                "normalized_shape": int(node.data.params.get("normalized_shape", 16)),
            }
    return inference["topologicalOrder"], params
