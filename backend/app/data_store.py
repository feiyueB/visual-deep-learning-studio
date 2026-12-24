"""Uploaded input data parsing and storage.

The data layer is intentionally separate from model graphs.  Uploaded files are
parsed into plain numeric arrays (never executed), saved as ``.npy`` plus JSON
metadata, and later referenced from a run request by an opaque data id.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .native import native

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"

MAX_UPLOAD_BYTES = 10_000_000
MAX_ELEMENTS = 5_000_000
MAX_ROWS = 10_000
MAX_COLUMNS = 2_000
_DATA_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_TABULAR_EXTENSIONS = {".csv", ".npy"}


class DataUploadError(ValueError):
    """A user-correctable upload error."""


def ensure_upload_dir() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def parse_expected_shape(raw: str | None) -> list[int] | None:
    if not raw or not raw.strip():
        return None
    cleaned = raw.strip()
    try:
        if cleaned.startswith("["):
            values = json.loads(cleaned)
        else:
            values = [part.strip() for part in cleaned.replace("x", ",").replace("X", ",").split(",") if part.strip()]
    except json.JSONDecodeError as exc:
        raise DataUploadError("期望输入形状格式不正确。") from exc
    if not isinstance(values, list) or not values:
        raise DataUploadError("期望输入形状不能为空。")
    if len(values) > 8:
        raise DataUploadError("输入最多支持 8 个维度。")
    shape: list[int] = []
    for value in values:
        try:
            dim = int(value)
        except (TypeError, ValueError) as exc:
            raise DataUploadError("期望输入形状里必须都是整数。") from exc
        if dim < 1 or dim > 1_000_000:
            raise DataUploadError("期望输入形状的每个维度必须在 1 到 1,000,000 之间。")
        shape.append(dim)
    return shape


def _safe_float(cell: str) -> float | None:
    try:
        value = float(cell.strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def _parse_label(cell: str) -> str | float:
    value = _safe_float(cell)
    return value if value is not None else cell.strip()


def _load_csv(content: bytes, expected_shape: list[int] | None, label_column: str) -> dict[str, Any]:
    if label_column not in {"auto", "none", "last"}:
        raise DataUploadError("标签列选项必须是 auto、none 或 last。")
    try:
        dialect = csv.Sniffer().sniff(content[:8192].decode("utf-8-sig", errors="ignore"), delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    # 罕见引号规则和解析失败的输入继续使用原有诊断路径。
    if native and dialect.quotechar == '"' and not dialect.skipinitialspace:
        expected = math.prod(expected_shape) if expected_shape else 0
        parsed = native.read_table(
            content, ord(dialect.delimiter), label_column, min(expected, MAX_COLUMNS),
            (MAX_ROWS, MAX_COLUMNS, MAX_ELEMENTS),
        )
        if parsed is not None:
            values, width, header, labels = parsed
            return _csv_result(values.reshape(-1, width), header, labels, expected_shape, label_column)
    return _load_csv_python(content, expected_shape, label_column, dialect)


def _load_csv_python(content: bytes, expected_shape: list[int] | None, label_column: str, dialect: Any) -> dict[str, Any]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataUploadError("CSV 必须使用 UTF-8 编码。") from exc

    rows = [row for row in csv.reader(io.StringIO(text), dialect) if any(cell.strip() for cell in row)]
    if not rows:
        raise DataUploadError("CSV 文件是空的。")
    if len(rows) > MAX_ROWS + 1:
        raise DataUploadError(f"CSV 最多支持 {MAX_ROWS:,} 行样本。")
    width = len(rows[0])
    if width < 1 or width > MAX_COLUMNS:
        raise DataUploadError(f"CSV 列数必须在 1 到 {MAX_COLUMNS} 之间。")
    if any(len(row) != width for row in rows):
        raise DataUploadError("CSV 各行的列数不一致。")

    first_numeric = all(_safe_float(cell) is not None for cell in rows[0])
    if first_numeric:
        header: list[str] | None = None
        data_rows = rows
    else:
        header = [cell.strip() for cell in rows[0]]
        data_rows = rows[1:]
    if not data_rows:
        raise DataUploadError("CSV 只有表头，没有数据行。")

    def column_is_numeric(index: int) -> bool:
        return all(_safe_float(row[index]) is not None for row in data_rows)

    if label_column == "last":
        has_label = True
    elif label_column == "none":
        has_label = False
    else:
        expected_elements = math.prod(expected_shape) if expected_shape else None
        has_label = (not column_is_numeric(width - 1)) or (
            expected_elements is not None and width == expected_elements + 1
        )

    feature_columns = list(range(width))
    labels = None
    if has_label:
        if width < 2:
            raise DataUploadError("标签列不能同时作为唯一的特征列。")
        feature_columns = list(range(width - 1))
        labels = [row[-1] for row in data_rows]

    features: list[list[float]] = []
    for row_index, row in enumerate(data_rows):
        converted: list[float] = []
        for column in feature_columns:
            value = _safe_float(row[column])
            if value is None:
                hint = "如果最后一列是标签，请在数据面板选择“最后一列是标签”。" if column == width - 1 else ""
                raise DataUploadError(f"CSV 第 {row_index + 1} 行第 {column + 1} 列不是有效数字。{hint}")
            converted.append(value)
        features.append(converted)

    array = np.asarray(features, dtype=np.float32)
    if array.size > MAX_ELEMENTS:
        raise DataUploadError(f"数据元素数量过大，最多 {MAX_ELEMENTS:,} 个。")
    return _csv_result(array, header, labels, expected_shape, label_column)


def _csv_result(
    array: np.ndarray, header: list[str] | None, labels: list[str] | None,
    expected_shape: list[int] | None, label_column: str,
) -> dict[str, Any]:
    sample_shape = _resolve_tabular_sample_shape(array, expected_shape)
    width = array.shape[1]
    names = [name or f"column_{i + 1}" for i, name in enumerate(header or [])]
    return {
        "array": array.reshape((len(array), *sample_shape)),
        "sample_shape": sample_shape,
        "columns": names[:width] or [f"feature_{i + 1}" for i in range(width)],
        "labels": [_parse_label(label) for label in labels] if labels else None,
        "label_name": (names[-1] if names else "label") if labels else None,
        "source_type": "csv",
        "kind": "tabular",
        "auto_label": bool(labels) and label_column == "auto",
    }


def _resolve_tabular_sample_shape(array: np.ndarray, expected_shape: list[int] | None) -> list[int]:
    if not expected_shape:
        return [int(array.shape[1])]
    expected_elements = math.prod(expected_shape)
    if array.shape[1] != expected_elements:
        raise DataUploadError(
            f"数据每个样本有 {array.shape[1]} 个特征，但 Input 节点期望形状 {expected_shape}"
            f"（共 {expected_elements} 个值）。请调整 Input 形状或上传匹配的数据。"
        )
    return expected_shape


def _load_npy(content: bytes, expected_shape: list[int] | None) -> dict[str, Any]:
    try:
        array = np.load(io.BytesIO(content), allow_pickle=False)
    except Exception as exc:
        raise DataUploadError(f"无法读取 .npy：{exc}") from exc
    if not isinstance(array, np.ndarray) or not np.issubdtype(array.dtype, np.number):
        raise DataUploadError(".npy 必须是纯数值数组。")
    array = np.asarray(array, dtype=np.float32)
    if array.size > MAX_ELEMENTS:
        raise DataUploadError(f"数据元素数量过大，最多 {MAX_ELEMENTS:,} 个。")
    if array.size == 0:
        raise DataUploadError(".npy 不能为空。")
    if not np.isfinite(array).all():
        raise DataUploadError(".npy 中包含 NaN 或无穷大。")

    if expected_shape:
        if list(array.shape) == expected_shape:
            array = array.reshape((1, *expected_shape))
        elif array.ndim >= 1 and list(array.shape[1:]) == expected_shape:
            pass
        elif expected_shape == [int(array.shape[-1])]:
            if array.ndim == 1:
                array = array.reshape(1, -1)
            elif array.ndim != 2:
                raise DataUploadError(
                    f".npy 形状 {list(array.shape)} 与期望输入 {expected_shape} 不匹配。"
                )
        else:
            raise DataUploadError(
                f".npy 形状 {list(array.shape)} 与期望输入 {expected_shape} 不匹配。"
                "单样本形状应为期望形状，或第一维为 batch。"
            )
    elif array.ndim == 1:
        array = array.reshape(1, -1)
    elif array.ndim < 1:
        raise DataUploadError(".npy 至少需要 1 维。")

    sample_shape = [int(dim) for dim in array.shape[1:]]
    return {
        "array": array,
        "sample_shape": sample_shape,
        "columns": [f"value_{index + 1}" for index in range(math.prod(sample_shape))],
        "labels": None,
        "label_name": None,
        "source_type": "npy",
        "kind": "array",
        "auto_label": False,
    }


def _load_image(
    content: bytes,
    expected_shape: list[int] | None,
    sample_label: str | None,
) -> dict[str, Any]:
    if not expected_shape or len(expected_shape) != 3:
        raise DataUploadError("图片输入要求 Input 节点形状为 3 维，例如 1,28,28 或 3,32,32。")
    channels, height, width = expected_shape
    if channels not in {1, 3, 4}:
        raise DataUploadError("图片输入通道数只支持 1、3 或 4。")
    try:
        image = Image.open(io.BytesIO(content))
        image = ImageOps.exif_transpose(image)
        target_mode = {1: "L", 3: "RGB", 4: "RGBA"}[channels]
        image = image.convert(target_mode).resize((width, height), Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise DataUploadError("无法解析图片，请上传常见的 PNG/JPEG/WebP/BMP 文件。") from exc

    array = np.asarray(image, dtype=np.float32) / 255.0
    if channels == 1:
        array = array[None, :, :]
    else:
        array = np.transpose(array, (2, 0, 1))
    array = array[None, ...].astype(np.float32)
    if array.size > MAX_ELEMENTS:
        raise DataUploadError(f"图片元素数量过大，最多 {MAX_ELEMENTS:,} 个。")

    preview_image = image.copy()
    scale = max(1, min(8, 256 // max(1, max(preview_image.size))))
    preview_image = preview_image.resize(
        (preview_image.width * scale, preview_image.height * scale),
        Image.Resampling.NEAREST if scale > 1 else Image.Resampling.LANCZOS,
    )
    buffer = io.BytesIO()
    preview_image.save(buffer, format="PNG")
    preview_data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    labels = [sample_label.strip()] if sample_label and sample_label.strip() else None
    return {
        "array": array,
        "sample_shape": [channels, height, width],
        "columns": [f"channel_{index + 1}" for index in range(channels)],
        "labels": labels,
        "label_name": "label" if labels else None,
        "source_type": "image",
        "kind": "image",
        "preview_data_url": preview_data_url,
        "auto_label": False,
    }


def _stats(array: np.ndarray) -> dict[str, Any]:
    flat = array.reshape(-1)
    return {
        "min": round(float(flat.min()), 6),
        "max": round(float(flat.max()), 6),
        "mean": round(float(flat.mean()), 6),
    }


def _preview_rows(array: np.ndarray, limit_rows: int = 5, limit_cols: int = 8) -> list[list[float]]:
    flat = array.reshape(array.shape[0], -1)
    return [[round(float(value), 6) for value in row[:limit_cols]] for row in flat[:limit_rows]]


def _public_payload(data_id: str, meta: dict[str, Any]) -> dict[str, Any]:
    labels = meta.get("labels")
    return {
        "dataId": data_id,
        "filename": meta["filename"],
        "sourceType": meta["sourceType"],
        "kind": meta["kind"],
        "sampleShape": meta["sampleShape"],
        "dataShape": meta["dataShape"],
        "batchSize": meta["batchSize"],
        "dtype": meta["dtype"],
        "columns": meta.get("columns", []),
        "labelName": meta.get("labelName"),
        "labelsPreview": labels[:12] if labels else [],
        "labelCount": len(labels) if labels else 0,
        "previewRows": meta.get("previewRows", []),
        "stats": meta.get("stats"),
        "imagePreviewDataUrl": meta.get("imagePreviewDataUrl"),
        "message": "数据上传成功，可以点击 Run 使用该样本。",
    }


def _persist(parsed: dict[str, Any], filename: str, sample_label: str | None) -> dict[str, Any]:
    ensure_upload_dir()
    array = np.ascontiguousarray(parsed["array"], dtype=np.float32)
    data_id = uuid.uuid4().hex
    array_path = UPLOADS_DIR / f"{data_id}.npy"
    meta_path = UPLOADS_DIR / f"{data_id}.json"
    np.save(array_path, array, allow_pickle=False)
    labels = parsed.get("labels")
    meta = {
        "dataId": data_id,
        "filename": filename,
        "sourceType": parsed["source_type"],
        "kind": parsed["kind"],
        "sampleShape": [int(dim) for dim in parsed["sample_shape"]],
        "dataShape": [int(dim) for dim in array.shape],
        "batchSize": int(array.shape[0]),
        "dtype": "float32",
        "columns": parsed.get("columns", []),
        "labelName": parsed.get("label_name"),
        "labels": labels,
        "sampleLabel": sample_label,
        "previewRows": _preview_rows(array),
        "stats": _stats(array),
        "imagePreviewDataUrl": parsed.get("preview_data_url"),
        "createdAt": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    _cleanup_old_uploads()
    return _public_payload(data_id, meta)


def process_upload(
    filename: str,
    content: bytes,
    *,
    expected_shape: list[int] | None,
    label_column: str = "auto",
    sample_label: str | None = None,
) -> dict[str, Any]:
    if not filename:
        raise DataUploadError("上传文件缺少文件名。")
    if len(content) > MAX_UPLOAD_BYTES:
        raise DataUploadError(f"文件过大，最大支持 {MAX_UPLOAD_BYTES // 1_000_000} MB。")
    if not content:
        raise DataUploadError("上传文件是空的。")
    extension = Path(filename).suffix.lower()
    if extension == ".csv":
        parsed = _load_csv(content, expected_shape, label_column)
    elif extension == ".npy":
        parsed = _load_npy(content, expected_shape)
    elif extension in _IMAGE_EXTENSIONS:
        parsed = _load_image(content, expected_shape, sample_label)
    else:
        supported = "、".join(sorted(_TABULAR_EXTENSIONS | _IMAGE_EXTENSIONS))
        raise DataUploadError(f"不支持的文件类型 {extension or '（无扩展名）'}。支持：{supported}")
    return _persist(parsed, Path(filename).name, sample_label)


def load_uploaded_data(data_id: str) -> dict[str, Any]:
    if not _DATA_ID_RE.fullmatch(data_id):
        raise DataUploadError("数据 ID 不合法。")
    array_path = (UPLOADS_DIR / f"{data_id}.npy").resolve()
    meta_path = (UPLOADS_DIR / f"{data_id}.json").resolve()
    if UPLOADS_DIR.resolve() not in array_path.parents or UPLOADS_DIR.resolve() not in meta_path.parents:
        raise DataUploadError("数据路径不合法。")
    if not array_path.is_file() or not meta_path.is_file():
        raise DataUploadError("找不到上传的数据，请重新上传。")
    try:
        array = np.load(array_path, allow_pickle=False)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DataUploadError(f"读取上传数据失败：{exc}") from exc
    if not isinstance(array, np.ndarray) or array.dtype != np.float32:
        raise DataUploadError("上传数据文件已损坏。")
    return {"array": array, "meta": meta}


def delete_uploaded_data(data_id: str) -> bool:
    if not _DATA_ID_RE.fullmatch(data_id):
        raise DataUploadError("数据 ID 不合法。")
    deleted = False
    for suffix in (".npy", ".json"):
        path = (UPLOADS_DIR / f"{data_id}{suffix}").resolve()
        if UPLOADS_DIR.resolve() in path.parents and path.is_file():
            path.unlink()
            deleted = True
    return deleted


def _cleanup_old_uploads(keep: int = 80) -> None:
    if not UPLOADS_DIR.is_dir():
        return
    files = sorted(UPLOADS_DIR.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for stale_meta in files[keep:]:
        data_id = stale_meta.stem
        delete_uploaded_data(data_id)
