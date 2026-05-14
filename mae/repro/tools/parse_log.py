#!/usr/bin/env python3
"""Parse MAE json-lines logs and print final training/eval metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse MAE log.txt (json lines)")
    parser.add_argument("--log", required=True, type=Path, help="Path to log.txt")
    args = parser.parse_args()

    if not args.log.exists():
        raise FileNotFoundError(f"Log file not found: {args.log}")

    rows = []
    with args.log.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if not rows:
        print("No records in log file")
        return

    last = rows[-1]
    print(f"records={len(rows)}")
    print(f"final_epoch={last.get('epoch')}")

    preferred = [
        "train_loss",
        "train_lr",
        "test_loss",
        "test_acc1",
        "test_acc5",
    ]
    for key in preferred:
        if key in last:
            print(f"{key}={last[key]}")

    extra = [k for k in sorted(last.keys()) if k not in {"epoch", *preferred}]
    for key in extra:
        print(f"{key}={last[key]}")


if __name__ == "__main__":
    main()
