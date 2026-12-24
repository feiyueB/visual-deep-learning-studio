"""Isolated streaming worker for real PyTorch training visualization."""

from __future__ import annotations

import json
import sys
import traceback

from .training import train_events


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        for event in train_events(
            payload["graph"],
            payload["data_id"],
            epochs=int(payload["epochs"]),
            learning_rate=float(payload["learning_rate"]),
            compute_device=payload.get("compute_device", "auto"),
        ):
            print(json.dumps(event, ensure_ascii=False), flush=True)
    except Exception as exc:  # pragma: no cover - surfaced to UI
        traceback.print_exc(file=sys.stderr)
        print(
            json.dumps(
                {"type": "error", "error": f"训练工作进程失败：{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
