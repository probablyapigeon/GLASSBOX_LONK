#!/usr/bin/env python3
"""Compare observation-only links with replay interventions in five SCMs.

Synthetic method validation only. Each condition has known ground-truth
information ancestry. Replays use common exogenous draws and force one source
claim to 0 versus 1, then check whether a target's claim changes in the
following four ticks. The original v1 genealogy experiment is left untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean


NODES = 6
HORIZON = 4
NOISE = 0.08
CORRELATION_THRESHOLD = 0.50
EFFECT_THRESHOLD = 0.50
SCENARIOS = ("independent_corroboration", "shared_hidden_cause", "direct_copy", "delayed_copy", "changing_dependency")


@dataclass(frozen=True)
class Metrics:
    scenario: str
    phase: str
    seed: int
    observations: int
    true_ancestry_pairs: int
    correlation_predicted_pairs: int
    correlation_precision: float
    correlation_recall: float
    intervention_predicted_pairs: int
    intervention_precision: float
    intervention_recall: float
    intervention_false_positive_rate: float


def parent_of(scenario: str, target: int, tick: int, split: int) -> tuple[int | None, int]:
    if scenario in ("direct_copy", "delayed_copy"):
        if target == 1:
            return 0, 2 if scenario == "delayed_copy" else 0
        if target == 2:
            return 1, 2 if scenario == "delayed_copy" else 0
    if scenario == "changing_dependency":
        if target == 2:
            return (0 if tick < split else 1), 0
        if target == 3:
            return 2, 0
    return None, 0


def parent_map(scenario: str, tick: int, split: int) -> dict[int, int | None]:
    return {node: parent_of(scenario, node, tick, split)[0] for node in range(NODES)}


def ancestry(scenario: str, tick: int, split: int) -> set[tuple[int, int]]:
    parents = parent_map(scenario, tick, split)
    result = set()
    for target in range(NODES):
        source = parents[target]
        while source is not None:
            result.add((source, target))
            source = parents[source]
    return result


def episode_inputs(rng: random.Random, length: int) -> tuple[list[int], list[int], list[list[int]]]:
    truth, common = [], []
    for series in (truth, common):
        value = rng.randrange(2)
        for _ in range(length):
            if rng.random() < 0.12:
                value ^= 1
            series.append(value)
    flips = [[int(rng.random() < NOISE) for _ in range(NODES)] for _ in range(length)]
    return truth, common, flips


def simulate(
    scenario: str,
    truth: list[int],
    common: list[int],
    flips: list[list[int]],
    split: int,
    intervention: tuple[int, int, int] | None = None,
) -> list[list[int]]:
    length = len(truth)
    values = [[0] * NODES for _ in range(length)]
    for tick in range(length):
        latent = common[tick] if scenario == "shared_hidden_cause" else truth[tick]
        for node in range(NODES):
            parent, lag = parent_of(scenario, node, tick, split)
            src_tick = tick - lag
            if parent is not None and src_tick >= 0:
                value = values[src_tick][parent] ^ flips[tick][node]
            else:
                value = latent ^ flips[tick][node]
            if intervention is not None and intervention[0] == tick and intervention[1] == node:
                value = intervention[2]
            values[tick][node] = value
    return values


def corr_abs(xs: list[int], ys: list[int]) -> float:
    mx, my = mean(xs), mean(ys)
    vx = mean((x - mx) ** 2 for x in xs)
    vy = mean((y - my) ** 2 for y in ys)
    if not vx or not vy:
        return 0.0
    return abs(mean((x - mx) * (y - my) for x, y in zip(xs, ys)) / (vx * vy) ** 0.5)


def score(pred: set[tuple[int, int]], truth: set[tuple[int, int]]) -> tuple[float, float, float]:
    tp = len(pred & truth)
    precision = tp / len(pred) if pred else (1.0 if not truth else 0.0)
    recall = tp / len(truth) if truth else (1.0 if not pred else 0.0)
    fp_rate = len(pred - truth) / (NODES * (NODES - 1) - len(truth))
    return precision, recall, fp_rate


def run_trial(seed: int, scenario: str, episodes: int = 8, length: int = 80) -> list[Metrics]:
    rng = random.Random(seed)
    split = length // 2
    phases = [("all", 0, length)]
    if scenario == "changing_dependency":
        phases = [("early", 0, split), ("late", split, length)]
    episode_data = [episode_inputs(rng, length) for _ in range(episodes)]
    outputs = [simulate(scenario, *data, split) for data in episode_data]
    results = []
    for phase, lo, hi in phases:
        truth_pairs = ancestry(scenario, lo, split)
        # Observation-only comparator: threshold absolute correlation, then
        # claim both directions because correlation has no direction.
        series = [
            [outputs[e][t][node] for e in range(episodes) for t in range(lo, hi)]
            for node in range(NODES)
        ]
        corr_pred = set()
        for i in range(NODES):
            for j in range(i + 1, NODES):
                if corr_abs(series[i], series[j]) >= CORRELATION_THRESHOLD:
                    corr_pred.update(((i, j), (j, i)))
        cp, cr, _ = score(corr_pred, truth_pairs)

        effect_hits = {pair: 0 for pair in ((i, j) for i in range(NODES) for j in range(NODES) if i != j)}
        effect_n = {pair: 0 for pair in effect_hits}
        for episode, (truth, common, flips) in enumerate(episode_data):
            # One seeded intervention point per source and episode. Avoid the
            # last HORIZON ticks and phase boundary so effects stay in-phase.
            phase_lo = lo
            phase_hi = hi - HORIZON
            if phase_hi <= phase_lo:
                continue
            for source in range(NODES):
                tick = rng.randrange(phase_lo, phase_hi)
                forced0 = simulate(scenario, truth, common, flips, split, (tick, source, 0))
                forced1 = simulate(scenario, truth, common, flips, split, (tick, source, 1))
                for target in range(NODES):
                    if target == source:
                        continue
                    pair = (source, target)
                    effect_n[pair] += 1
                    if any(forced0[t][target] != forced1[t][target]
                           for t in range(tick, min(hi, tick + HORIZON + 1))):
                        effect_hits[pair] += 1
        intervention_pred = {
            pair for pair, n in effect_n.items()
            if n and effect_hits[pair] / n >= EFFECT_THRESHOLD
        }
        ip, ir, ifp = score(intervention_pred, truth_pairs)
        results.append(Metrics(
            scenario=scenario, phase=phase, seed=seed,
            observations=episodes * (hi - lo),
            true_ancestry_pairs=len(truth_pairs),
            correlation_predicted_pairs=len(corr_pred),
            correlation_precision=cp, correlation_recall=cr,
            intervention_predicted_pairs=len(intervention_pred),
            intervention_precision=ip, intervention_recall=ir,
            intervention_false_positive_rate=ifp,
        ))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=40)
    parser.add_argument("--seed-start", type=int, default=1200)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    rows = [
        asdict(metric)
        for seed in range(args.seed_start, args.seed_start + args.seeds)
        for scenario in SCENARIOS
        for metric in run_trial(seed, scenario)
    ]
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {}
    for scenario in SCENARIOS:
        for phase in sorted({r["phase"] for r in rows if r["scenario"] == scenario}):
            subset = [r for r in rows if r["scenario"] == scenario and r["phase"] == phase]
            key = f"{scenario}/{phase}"
            summary[key] = {
                "seeds": args.seeds,
                "observations_per_seed": subset[0]["observations"],
                "true_ancestry_pairs_mean": mean(r["true_ancestry_pairs"] for r in subset),
                "correlation_predicted_pairs_mean": mean(r["correlation_predicted_pairs"] for r in subset),
                "correlation_precision_mean": mean(r["correlation_precision"] for r in subset),
                "correlation_recall_mean": mean(r["correlation_recall"] for r in subset),
                "intervention_predicted_pairs_mean": mean(r["intervention_predicted_pairs"] for r in subset),
                "intervention_precision_mean": mean(r["intervention_precision"] for r in subset),
                "intervention_recall_mean": mean(r["intervention_recall"] for r in subset),
                "intervention_false_positive_rate_mean": mean(r["intervention_false_positive_rate"] for r in subset),
            }
    report = {
        "classification": "synthetic structural-causal-model validation; not live Lonk evidence",
        "seed_range": [args.seed_start, args.seed_start + args.seeds - 1],
        "scenario_settings": {
            "nodes": NODES, "episodes_per_seed": 8, "ticks_per_episode": 80,
            "copy_noise": NOISE, "correlation_threshold": CORRELATION_THRESHOLD,
            "intervention_threshold": EFFECT_THRESHOLD, "intervention_horizon": HORIZON,
        },
        "metrics": summary,
        "limitations": [
            "known synthetic graph family and interventions; no hidden real-world process",
            "binary claims and fixed 8% copy noise",
            "interventions force one stored claim and measure descendants within four ticks",
            "thresholds are preregistered in code but not tuned on an independent validation set",
        ],
    }
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
