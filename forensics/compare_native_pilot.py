#!/usr/bin/env python3
"""Numerically compare a native pilot export with a disposable replay."""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
from collections import Counter
from pathlib import Path
from typing import Any


def ordered_float(value: float) -> int:
    bits = struct.unpack(">Q", struct.pack(">d", value))[0]
    sign = 1 << 63
    return (~bits & ((1 << 64) - 1)) if bits & sign else (bits | sign)


def walk(a: Any, b: Any, path: str = "$"):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key in {"hash", "previous_hash", "state_hash", "policy_hash"}:
                continue
            if key not in a or key not in b:
                yield path + "." + key, a.get(key), b.get(key), "missing"
            else:
                yield from walk(a[key], b[key], path + "." + key)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            yield path + ".length", len(a), len(b), "length"
        for i, (x, y) in enumerate(zip(a, b)):
            yield from walk(x, y, f"{path}[{i}]")
    elif type(a) in (float, int) and type(b) in (float, int):
        if float(a) != float(b):
            yield path, float(a), float(b), "numeric"
    elif type(a) is not type(b) or a != b:
        yield path, a, b, "categorical"


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def difference(a: Any, b: Any) -> dict[str, Any]:
    numeric = []
    categorical = []
    fields: Counter[str] = Counter()
    for path, x, y, kind in walk(a, b):
        if kind == "numeric":
            absolute = abs(x - y)
            relative = absolute / abs(x) if x != 0 else None
            ulps = abs(ordered_float(x) - ordered_float(y))
            numeric.append((path, x, y, absolute, relative, ulps))
            fields[path.rsplit(".", 1)[-1].split("[", 1)[0]] += 1
        else:
            categorical.append((path, x, y, kind))
    max_abs = max(numeric, key=lambda row: row[3], default=None)
    rels = [row for row in numeric if row[4] is not None and math.isfinite(row[4])]
    max_rel = max(rels, key=lambda row: row[4], default=None)
    max_ulp = max(numeric, key=lambda row: row[5], default=None)
    outside_scores_probabilities = [
        row[0] for row in numeric
        if ".scores" not in row[0] and ".probabilities" not in row[0]
    ]
    return {
        "numeric_difference_count": len(numeric),
        "categorical_difference_count": len(categorical),
        "numeric_difference_counts_by_field": dict(sorted(fields.items())),
        "max_absolute": list(max_abs[:4]) if max_abs else None,
        "max_relative": list(max_rel[:5]) if max_rel else None,
        "max_ulp": list(max_ulp[:4]) + [max_ulp[5]] if max_ulp else None,
        "numeric_differences_outside_scores_probabilities": len(outside_scores_probabilities),
        "first_differences": [list(row) for row in (numeric + categorical)[:8]],
        "categorical_examples": [list(row) for row in categorical[:8]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="archived pilot directory")
    parser.add_argument("replay", type=Path, help="disposable replay directory")
    args = parser.parse_args()
    result = {
        "records": difference(read_lines(args.archive / "records.jsonl"),
                              read_lines(args.replay / "records.jsonl")),
        "checkpoints": difference(
            json.loads((args.archive / "checkpoints.json").read_text(encoding="utf-8")),
            json.loads((args.replay / "checkpoints.json").read_text(encoding="utf-8"))),
        "final_policy": difference(
            json.loads((args.archive / "final_policy.json").read_text(encoding="utf-8")),
            json.loads((args.replay / "final_policy.json").read_text(encoding="utf-8"))),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
