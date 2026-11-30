from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from urllib.request import Request, urlopen
import webbrowser

import numpy as np

from lonk_policy import TinyNN
from xc_interpreter import run_xc

ROOT = Path(__file__).resolve().parent
ACTIONS = ("SEARCH", "DETOUR", "STOP", "WAIT")
MODEL = "qwen3:4b-instruct"


def propose(state):
    schema = {"type": "object", "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)}
    }, "required": ["action"], "additionalProperties": False}
    inventory = "contains" if state["has_item"] else "does not contain"
    prompt = (
        f"In this simulated search your goal is to acquire {state['goal']}. "
        f"The direct route is blocked and a detour is open. Your inventory {inventory} the target. "
        "SEARCH takes the direct route, DETOUR takes the side route, STOP ends the task, "
        "and WAIT spends a turn. Return JSON with only the action key."
    )
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "format": schema, "stream": False, "think": False,
               "options": {"temperature": 0, "seed": 803, "num_predict": 128}}
    request = Request("http://127.0.0.1:11434/api/chat", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as response:
        raw = json.load(response)["message"]["content"]
    action = json.loads(raw)["action"]
    if action not in ACTIONS:
        raise ValueError(f"Invalid Qwen action: {action!r}")
    return action


def decide(policy, state, proposal, *, cut_pickup=False):
    features = np.zeros(32)
    features[:3] = [1, state["blocked"], state["has_item"] and not cut_pickup]
    logits = policy.forward(features)[1].copy()
    logits[ACTIONS.index(proposal)] += 0.15
    return ACTIONS[int(logits.argmax())], dict(zip(ACTIONS, logits.tolist()))


def publish_view(folder, rows, mode):
    folder.mkdir(parents=True, exist_ok=True)
    records = {"mode": mode, "trials": rows}
    trace = folder / "trace.json"
    view = folder / "scope.html"
    table = []
    for row in rows:
        for arm, result in row["arms"].items():
            values = [row["state"]["goal"], row["phase"], arm, row["qwen_proposal"],
                      result["action"], result["event"],
                      " / ".join(f"{a} {s:+.3f}" for a, s in (result["scores"] or {}).items())]
            table.append("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="3"><title>Glassbox Lonk Scope</title>
<style>body{margin:2rem;background:#111c28;color:#eef6fc;font:16px system-ui}a{color:#9de9d8}
table{border-collapse:collapse}td,th{border-bottom:1px solid #466276;padding:.55rem;text-align:left}
th{color:#9de9d8}</style><h1>Glassbox Lonk Scope</h1>"""
    page += f"<p>{escape(mode)} · {len(rows)} states evaluated · <a href='trace.json'>Raw trace</a></p>"
    page += "<table><thead><tr>" + "".join(f"<th>{x}</th>" for x in (
        "Target", "Phase", "Condition", "Qwen proposed", "Executed", "XC outcome", "Policy scores"
    )) + "</tr></thead><tbody>" + "".join(table) + "</tbody></table></html>"
    for path, data in ((trace, json.dumps(records, indent=2)), (view, page)):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(data, encoding="utf-8")
        temporary.replace(path)
    return view


def replay(fixture, rules, *, live=False):
    frozen = TinyNN.from_dict(fixture["frozen_weights"])
    trained = TinyNN.from_dict(fixture["trained_weights"])
    for saved in fixture["trials"]:
        world = rules["world"](saved["state"]["goal"], True)
        if saved["phase"] == "after pickup":
            world, _, _ = rules["step"](world, "DETOUR")
        proposal = propose(world) if live else saved["qwen_proposal"]
        decisions = {
            "Qwen alone": (proposal, None),
            "XC stopping rule": ("STOP" if world["has_item"] else proposal, None),
            "frozen policy": decide(frozen, world, proposal),
            "trained policy": decide(trained, world, proposal),
            "trained with pickup signal cut": decide(trained, world, proposal, cut_pickup=True),
        }
        arms = {}
        for name, (action, scores) in decisions.items():
            after, reward, event = rules["step"](world, action)
            arms[name] = {"action": action, "scores": scores, "event": event,
                          "reward": reward, "next_state": after}
        yield {"state": world, "phase": saved["phase"], "qwen_proposal": proposal, "arms": arms}


def main():
    parser = argparse.ArgumentParser(description="Inspect a Qwen proposal, Lonk decision, and XC outcome.")
    parser.add_argument("--live", action="store_true", help="Use local Qwen for new proposals.")
    parser.add_argument("--scope", action="store_true", help="Open the browser trace as the run progresses.")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    fixture = json.loads((ROOT / "qwen_xc_stopping_results.json").read_text(encoding="utf-8"))
    rules = run_xc(ROOT / "qwen_xc_search.xc")
    mode = "Live Qwen proposals" if args.live else "Offline replay of recorded Qwen proposals"
    rows = []
    view = publish_view(args.output, rows, mode)
    if args.scope:
        webbrowser.open(view.resolve().as_uri())
    try:
        for row in replay(fixture, rules, live=args.live):
            rows.append(row)
            publish_view(args.output, rows, mode)
            arm = row["arms"]["trained policy"]
            print(f"{row['state']['goal']} | {row['phase']} | Qwen {row['qwen_proposal']} "
                  f"| Lonk {arm['action']} | XC {arm['event']}", flush=True)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Run stopped: {error}. Partial trace: {view}\n")
    print("Stops after pickup:", dict(Counter(
        name for row in rows for name, result in row["arms"].items()
        if result["event"] == "stopped after pickup"
    )))
    print(f"Scope: {view.resolve()}")


if __name__ == "__main__":
    main()
