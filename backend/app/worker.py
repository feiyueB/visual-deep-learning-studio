"""Isolated PyTorch execution worker.

The API sends only validated structured graph JSON on stdin.  This process
imports PyTorch, executes the forward pass and writes a single JSON object to
stdout.  User-provided Python source is never executed.
"""

from __future__ import annotations

import json
import sys
import traceback

from .data_store import DataUploadError, load_uploaded_data
from .runtime import execute_graph
from .schemas import GraphDocument


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        graph = GraphDocument.model_validate(payload["graph"])
        data_id = payload.get("data_id")
        uploaded_data = None
        if data_id:
            try:
                uploaded_data = load_uploaded_data(data_id)
            except DataUploadError as exc:
                print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
                return
        result = execute_graph(
            graph,
            uploaded_data=uploaded_data,
            compute_device=payload.get("compute_device", "auto"),
        )
        print(json.dumps({"ok": True, "result": result}, ensure_ascii=False))
    except Exception as exc:  # pragma: no cover - exercised through API errors
        traceback.print_exc(file=sys.stderr)
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"PyTorch 执行失败：{type(exc).__name__}: {exc}",
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
