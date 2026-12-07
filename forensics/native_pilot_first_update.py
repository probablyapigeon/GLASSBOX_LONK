"""Capture one instrumented native-pilot update without touching its archive.

Run this under multiple environments with identical inputs. It reads the
archived seed-803 start manifest and first training records, loads the exact
archived policy, independently computes forward/backward diagnostics, then
calls the unchanged policy update and writes the resulting values to a new
output file. It does not call evidence.execute or rewrite any archive file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package = args.package.resolve()
    sys.path.insert(0, str(package))
    from lonk_policy import (  # noqa: PLC0415
        CRITIC_WEIGHT,
        ENTROPY_BONUS,
        LEARNING_RATE,
        TD_GAMMA,
        TinyNN,
    )

    pilot = package / "pilot"
    start = json.loads((pilot / "start.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (pilot / "records.jsonl").read_text(encoding="utf-8").splitlines()[:4]
    ]
    pairs = list(zip(records[::2], records[1::2]))
    model = TinyNN.from_dict(start["policy"])
    updates = []
    for decision, outcome in pairs:
        x = np.asarray(decision["features"], dtype=float)
        action = decision["action"]
        action_index = start["actions"].index(action)
        reward = outcome["reward"]

        # Expose the exact elementary quantities consumed by the unchanged update.
        preactivation = np.dot(x, model.W1) + model.b1
        hidden = np.maximum(0, preactivation)
        output = np.dot(hidden, model.W2) + model.b2
        exp_output = np.exp(output - np.max(output))
        probs = exp_output / np.sum(exp_output)
        value = float(np.dot(hidden, model.Wv) + model.bv)
        td = reward + TD_GAMMA * 0.0 - value
        new_scale = 0.99 * model.td_scale + 0.01 * abs(td)
        advantage = float(np.clip(td / max(new_scale, 0.05), -3.0, 3.0))
        onehot = np.zeros(model.output_size)
        onehot[action_index] = 1.0
        d_logits = advantage * (probs - onehot)
        entropy = -np.sum(probs * np.log(probs + 1e-9))
        d_logits += ENTROPY_BONUS * probs * (np.log(probs + 1e-9) + entropy)
        d_value = -advantage
        d_hidden = np.dot(d_logits, model.W2.T) + CRITIC_WEIGHT * d_value * model.Wv
        d_hidden[hidden <= 0] = 0
        gradients = {
            "W1": np.outer(x, d_hidden),
            "b1": d_hidden.copy(),
            "W2": np.outer(hidden, d_logits),
            "b2": d_logits.copy(),
            "Wv": CRITIC_WEIGHT * d_value * hidden,
            "bv": CRITIC_WEIGHT * d_value,
            "td_scale": new_scale - model.td_scale,
        }
        pre_update = model.to_dict()
        model.backward(x, action_index, reward)
        post_update = model.to_dict()
        updates.append({
            "update": decision["update"],
            "archive_values": {
                "action": action,
                "reward": reward,
                "event": outcome["event"],
                "logged_features": decision["features"],
                "logged_scores": decision["scores"],
            },
            "forward": {
                "preactivation": preactivation.tolist(),
                "hidden": hidden.tolist(),
                "scores": output.tolist(),
                "probabilities": probs.tolist(),
                "value": value,
            },
            "learning": {
                "td_error": td,
                "td_scale_before": pre_update["td_scale"],
                "td_scale_after": post_update["td_scale"],
                "advantage": advantage,
                "entropy": float(entropy),
                "d_logits": d_logits.tolist(),
                "d_hidden": d_hidden.tolist(),
                "gradients": {k: np.asarray(v).tolist() for k, v in gradients.items()},
                "weights_before": pre_update,
                "weights_after": post_update,
            },
            "comparison": {
                "features_exactly_match_archive": x.tolist() == decision["features"],
                "scores_exactly_match_archive": output.tolist() == decision["scores"],
                "action_matches_archive": action == decision["action"],
            },
        })
    decision, outcome = pairs[0]

    out = {
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "platform": sys.platform,
            "machine": __import__("platform").machine(),
            "system": __import__("platform").platform(),
        },
        "start_policy": start["policy"],
        "updates": updates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "python": out["environment"]["python"].split()[0],
        "numpy": np.__version__,
        "updates": [
            {"update": item["update"], **item["comparison"], **item["archive_values"]}
            for item in updates
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
