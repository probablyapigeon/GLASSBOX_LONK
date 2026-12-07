"""Capture per-tick intermediates for the four Ouroboros II output deltas.

The original script and CSV are read-only. This helper uses Python's tracing
hook to observe locals in `run()` without editing its source or return values.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


CASES = [
    (47, "mixed", "audit_adaptive"),
    (47, "mixed", "audit_corrupt"),
    (14, "coordinated", "audit_corrupt"),
    (71, "switch", "audit_adaptive"),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True, help="Disposable/extracted Ouroboros II directory")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location("ouroboros_ii_run", source / "run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    result = {}
    target = str((source / "run.py").resolve())
    for seed, scenario, mode in CASES:
        captured = []

        def tracer(frame, event, arg):
            if frame.f_code.co_filename == target and event == "line":
                loc = frame.f_locals
                line = frame.f_lineno
                if line == 40:
                    captured.append({
                        "type": "observer",
                        "t": loc.get("t"),
                        "observer": loc.get("k"),
                        "pred": loc.get("pred"),
                        "p": loc.get("p"),
                        "prior": loc.get("prior"),
                        "sides": loc.get("sides"),
                        "truth": loc.get("truth"),
                        "choice": loc.get("choice"),
                        "pr": loc.get("pr"),
                        "posterior": loc.get("posterior"),
                        "reports": loc.get("reports"),
                        "evidence": loc.get("evidence"),
                        "audit": loc.get("aud"),
                        "estimates": loc.get("est"),
                    })
                elif line == 54:
                    captured.append({
                        "type": "tick",
                        "t": loc.get("t"),
                        "choices": loc.get("choices"),
                        "pre_correct": loc.get("pre_correct"),
                        "metrics": loc.get("metrics", [])[-1:] or None,
                    })
            return tracer

        sys.settrace(tracer)
        try:
            metrics = module.run(seed, scenario, mode)
        finally:
            sys.settrace(None)
        result[f"{scenario}/{mode}/{seed}"] = {
            "metrics": metrics,
            "trace": captured,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({"cases": list(result), "traced_rows": {k: len(v["trace"]) for k, v in result.items()}, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
