#!/usr/bin/env python3
"""Verify only a native pilot's anchored record chain; never replay the model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def verify(folder: Path, start_anchor: str, expected_head: str) -> dict[str, object]:
    start = json.loads((folder / "start.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (folder / "records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if sha(start) != start_anchor:
        raise ValueError("start anchor mismatch")
    previous = start_anchor
    for index, record in enumerate(records):
        payload = {key: value for key, value in record.items() if key != "hash"}
        if record.get("index") != index:
            raise ValueError(f"record index mismatch at {index}")
        if record.get("previous_hash") != previous:
            raise ValueError(f"previous-hash mismatch at {index}")
        if record.get("hash") != sha(payload):
            raise ValueError(f"record hash mismatch at {index}")
        previous = record["hash"]
    if not records or previous != expected_head:
        raise ValueError("exported head mismatch")
    return {"records": len(records), "start_anchor": start_anchor, "head": previous,
            "verified": True, "replayed_model": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory containing start.json and records.jsonl")
    parser.add_argument("--start-anchor", required=True)
    parser.add_argument("--head", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.start_anchor, args.head), indent=2))


if __name__ == "__main__":
    main()
