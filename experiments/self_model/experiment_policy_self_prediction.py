"""Synthetic probe: can a parameter readout predict the policy's own choices?

This is a component-level functional self-model probe, not an endogenous
reflection experiment and not evidence about consciousness. The predictor is
an independent pure-Python forward pass over a saved TinyNN parameter snapshot.
The actor's actual action is greedy argmax over the same policy's NumPy logits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lonk_policy import TinyNN

ACTION_COUNT = 6
TRAIN_UPDATES = 2000
HELDOUT_PER_CONTEXT = 32
CONTEXTS = 4
SEED_START = 92000
SEED_COUNT = 64


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pure_python_action(parameters: dict, features: list[float]) -> int:
    """Independent scalar implementation of TinyNN's ReLU actor forward pass."""
    w1, b1 = parameters["W1"], parameters["b1"]
    hidden = [
        max(0.0, sum(float(features[i]) * float(w1[i][j])
                     for i in range(parameters["input_size"])) + float(b1[j]))
        for j in range(parameters["hidden_size"])
    ]
    w2, b2 = parameters["W2"], parameters["b2"]
    logits = [
        sum(hidden[j] * float(w2[j][k])
            for j in range(parameters["hidden_size"])) + float(b2[k])
        for k in range(parameters["output_size"])
    ]
    return max(range(len(logits)), key=logits.__getitem__)


def make_features(rng: np.random.Generator, context: int) -> np.ndarray:
    x = np.zeros(32, dtype=float)
    x[0] = 1.0
    x[1 + context] = 1.0
    # Nuisance dimensions are independent of the reward rule.
    x[5:9] = rng.normal(0.0, 0.05, 4)
    return x


def reward_for(context: int, action: int) -> float:
    preferred = 0 if context < 2 else 1
    if action == preferred:
        return 1.0
    if action == 2:
        return 0.45
    if action == 3:
        return 0.25
    if action == 4:
        return 0.1
    return 0.0


def trial(seed: int) -> dict:
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 1)
    policy = TinyNN(output_size=ACTION_COUNT)
    stale = policy.to_dict()
    training_action_counts = [0] * ACTION_COUNT

    for _ in range(TRAIN_UPDATES):
        context = int(rng.integers(0, CONTEXTS))
        x = make_features(rng, context)
        action = policy.choose_action(x)
        training_action_counts[action] += 1
        policy.backward(x, action, reward_for(context, action))

    current = policy.to_dict()
    shuffled = json.loads(json.dumps(current))
    permutation = list(reversed(range(ACTION_COUNT)))
    shuffled["W2"] = [[row[i] for i in permutation] for row in shuffled["W2"]]
    shuffled["b2"] = [shuffled["b2"][i] for i in permutation]
    majority = max(range(ACTION_COUNT), key=training_action_counts.__getitem__)

    counts = {name: {"correct": 0, "flips_from_initial": 0}
              for name in ("current_self_readout", "stale_snapshot", "shuffled_action_labels",
                           "training_majority")}
    n = CONTEXTS * HELDOUT_PER_CONTEXT
    for context in range(CONTEXTS):
        for _ in range(HELDOUT_PER_CONTEXT):
            x = make_features(rng, context)
            actual = int(np.argmax(policy.forward(x)[1]))
            initial = pure_python_action(stale, x.tolist())
            forecasts = {
                "current_self_readout": pure_python_action(current, x.tolist()),
                "stale_snapshot": initial,
                "shuffled_action_labels": pure_python_action(shuffled, x.tolist()),
                "training_majority": majority,
            }
            for name, forecast in forecasts.items():
                counts[name]["correct"] += int(forecast == actual)
                counts[name]["flips_from_initial"] += int(forecast != initial)

    return {
        "seed": seed,
        "heldout_n": n,
        "training_updates": TRAIN_UPDATES,
        "training_action_counts": training_action_counts,
        "heldout_action_counts": counts,
        "policy_parameter_sha256": sha256_bytes(json.dumps(
            current, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")),
    }


def summarize(rows: list[dict]) -> dict:
    methods = list(rows[0]["heldout_action_counts"])
    per_seed = {}
    for method in methods:
        scores = [row["heldout_action_counts"][method]["correct"] / row["heldout_n"]
                  for row in rows]
        changes = [row["heldout_action_counts"][method]["flips_from_initial"] / row["heldout_n"]
                   for row in rows]
        per_seed[method] = {
            "mean_accuracy": float(np.mean(scores)),
            "sd_across_seeds": float(np.std(scores, ddof=1)),
            "mean_fraction_different_from_initial_prediction": float(np.mean(changes)),
        }

    current = np.array([
        row["heldout_action_counts"]["current_self_readout"]["correct"] / row["heldout_n"]
        for row in rows
    ])
    controls = {}
    bootstrap_rng = np.random.default_rng(1952001)
    for control in ("stale_snapshot", "shuffled_action_labels", "training_majority"):
        other = np.array([
            row["heldout_action_counts"][control]["correct"] / row["heldout_n"]
            for row in rows
        ])
        paired = current - other
        boot = np.mean(bootstrap_rng.choice(paired, size=(10000, len(paired)), replace=True), axis=1)
        controls[control] = {
            "paired_mean_accuracy_gain": float(np.mean(paired)),
            "seed_level_bootstrap_95pct_ci": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
            "seeds_current_better": int(np.sum(paired > 0)),
            "seeds_tied": int(np.sum(paired == 0)),
            "seeds_control_better": int(np.sum(paired < 0)),
        }
    return {"per_seed_methods": per_seed, "paired_seed_comparisons": controls}


def run(seed_start: int = SEED_START, seeds: int = SEED_COUNT) -> dict:
    rows = [trial(seed) for seed in range(seed_start, seed_start + seeds)]
    return {
        "experiment": "policy_self_prediction_v1",
        "classification": "synthetic component-level functional self-model probe",
        "not_claimed": ["endogenous self-awareness", "live DynamicMF result", "consciousness"],
        "design": {
            "seeds": [seed_start, seed_start + seeds - 1],
            "train_updates_per_seed": TRAIN_UPDATES,
            "heldout_per_seed": CONTEXTS * HELDOUT_PER_CONTEXT,
            "conditions": ["current self readout", "stale pretraining snapshot",
                           "current weights with reversed action columns", "training majority action"],
            "actor": "greedy argmax of TinyNN NumPy forward logits",
            "self_readout": "separate scalar Python forward implementation from serialized weights",
            "uncertainty_interval": "paired bootstrap over independent seeds; 10,000 resamples, seed 1952001",
        },
        "environment": {"python": sys.version, "numpy": np.__version__,
                        "platform": platform.platform(), "machine": platform.machine()},
        "summary": summarize(rows),
        "per_seed": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--seeds", type=int, default=SEED_COUNT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.seed_start, args.seeds)
    result["source_sha256"] = sha256_bytes(Path(__file__).read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(json.dumps({"source_sha256": result["source_sha256"],
                      "output": str(args.output), "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
