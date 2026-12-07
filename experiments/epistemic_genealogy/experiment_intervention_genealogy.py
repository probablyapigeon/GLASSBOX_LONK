#!/usr/bin/env python3
"""Synthetic benchmark: can interventions recover information ancestry?

The generator creates a known directed acyclic graph of claims. Root claims
share a hidden environmental driver, while child claims copy one parent with
occasional transmission noise. We compare an observational correlation
heuristic with randomized do(node := opposite-value) interventions. This is a
method-validation simulation, not a test of live Lonk cognition.

Run from the repository root:
    python experiments/epistemic_genealogy/experiment_intervention_genealogy.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class TrialResult:
    seed: int
    n_nodes: int
    true_ancestry_pairs: int
    observational_precision: float
    observational_recall: float
    intervention_precision: float
    intervention_recall: float
    intervention_false_positive_rate: float
    placebo_false_positive_rate: float


def make_graph(rng: random.Random, n_nodes: int) -> dict[int, int | None]:
    """Return one-parent DAG; nodes 0..2 are independent roots."""
    if n_nodes < 5:
        raise ValueError("n_nodes must be at least 5")
    parents: dict[int, int | None] = {0: None, 1: None, 2: None}
    for node in range(3, n_nodes):
        parents[node] = rng.randrange(node)
    return parents


def descendants(parents: dict[int, int | None]) -> set[tuple[int, int]]:
    """All ordered ancestor -> descendant pairs, excluding self-pairs."""
    pairs: set[tuple[int, int]] = set()
    for node in parents:
        parent = parents[node]
        while parent is not None:
            pairs.add((parent, node))
            parent = parents[parent]
    return pairs


def sample_observations(
    rng: random.Random,
    parents: dict[int, int | None],
    count: int,
    transmission_noise: float,
    common_cause_strength: float,
) -> list[list[int]]:
    """Sample correlated binary observations without revealing the graph."""
    rows: list[list[int]] = []
    for _ in range(count):
        common = rng.choice((0, 1))
        values: list[int] = []
        for node in range(len(parents)):
            parent = parents[node]
            if parent is None:
                value = common if rng.random() < common_cause_strength else rng.randrange(2)
            else:
                value = values[parent] ^ int(rng.random() < transmission_noise)
            values.append(value)
        rows.append(values)
    return rows


def correlations(rows: list[list[int]]) -> dict[tuple[int, int], float]:
    """Absolute Pearson/phi correlation for binary node series."""
    width = len(rows[0])
    result: dict[tuple[int, int], float] = {}
    for i in range(width):
        xi = [row[i] for row in rows]
        mi = mean(xi)
        vi = mean((x - mi) ** 2 for x in xi)
        for j in range(i + 1, width):
            xj = [row[j] for row in rows]
            mj = mean(xj)
            vj = mean((x - mj) ** 2 for x in xj)
            cov = mean((x - mi) * (y - mj) for x, y in zip(xi, xj))
            corr = abs(cov / (vi * vj) ** 0.5) if vi and vj else 0.0
            result[(i, j)] = corr
    return result


def intervention_effects(
    rng: random.Random,
    parents: dict[int, int | None],
    repeats: int,
    transmission_noise: float,
) -> dict[tuple[int, int], float]:
    """Estimate directional effects by intervening on each node's value.

    For every intervention, compare descendants' outcomes under a forced
    source value of 0 versus 1, holding the random transmission flips fixed.
    A real descendant responds to the intervention; a sibling or common-cause
    peer should not. Common random numbers reduce Monte Carlo variance.
    """
    n_nodes = len(parents)
    effects: dict[tuple[int, int], float] = {}
    for source in range(n_nodes):
        changed = [0] * n_nodes
        for _ in range(repeats):
            flips = [int(rng.random() < transmission_noise) for _ in range(n_nodes)]
            states = []
            states_flipped = []
            for node in range(n_nodes):
                parent = parents[node]
                if node == source:
                    a, b = 0, 1
                elif parent is None:
                    # Non-intervened roots are identical across paired worlds.
                    a = b = rng.randrange(2)
                else:
                    a = states[parent] ^ flips[node]
                    b = states_flipped[parent] ^ flips[node]
                states.append(a)
                states_flipped.append(b)
                if node != source and a != b:
                    changed[node] += 1
        for target in range(n_nodes):
            if target != source:
                effects[(source, target)] = changed[target] / repeats
    return effects


def score(predicted: set[tuple[int, int]], truth: set[tuple[int, int]]) -> tuple[float, float]:
    tp = len(predicted & truth)
    precision = tp / len(predicted) if predicted else 1.0
    recall = tp / len(truth) if truth else 1.0
    return precision, recall


def run_trial(
    seed: int,
    n_nodes: int = 12,
    observation_count: int = 512,
    intervention_repeats: int = 128,
    transmission_noise: float = 0.08,
    common_cause_strength: float = 0.8,
    correlation_threshold: float = 0.35,
    effect_threshold: float = 0.65,
) -> TrialResult:
    rng = random.Random(seed)
    parents = make_graph(rng, n_nodes)
    truth = descendants(parents)
    corr = correlations(sample_observations(
        rng, parents, observation_count, transmission_noise, common_cause_strength
    ))
    # Observations are undirected. Treat an above-threshold association in
    # either direction as a candidate ancestry link to expose false ancestry.
    obs_pairs = {pair for pair, value in corr.items() if value >= correlation_threshold}
    obs_directed = obs_pairs | {(b, a) for a, b in obs_pairs}
    obs_p, obs_r = score(obs_directed, truth)

    effects = intervention_effects(rng, parents, intervention_repeats, transmission_noise)
    causal = {pair for pair, effect in effects.items() if effect >= effect_threshold}
    int_p, int_r = score(causal, truth)
    negatives = set(effects) - truth
    fp = len(causal & negatives) / len(negatives) if negatives else 0.0

    # Negative control: shuffle intervention labels after measuring effects.
    # This preserves the response magnitudes while breaking source identity.
    labels = list(range(n_nodes))
    rng.shuffle(labels)
    placebo = {
        (labels[a], labels[b])
        for (a, b), effect in effects.items()
        if effect >= effect_threshold
    }
    placebo_p, placebo_r = score(placebo, truth)
    placebo_fp = len(placebo - truth) / len(negatives) if negatives else 0.0
    # Keep the unused metrics in the calculation visible in source; report the
    # negative-control false-positive rate as the primary placebo statistic.
    _ = placebo_p, placebo_r

    return TrialResult(
        seed=seed,
        n_nodes=n_nodes,
        true_ancestry_pairs=len(truth),
        observational_precision=obs_p,
        observational_recall=obs_r,
        intervention_precision=int_p,
        intervention_recall=int_r,
        intervention_false_positive_rate=fp,
        placebo_false_positive_rate=placebo_fp,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=804)
    parser.add_argument("--nodes", type=int, default=12)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    results = [run_trial(args.seed_start + i, n_nodes=args.nodes) for i in range(args.seeds)]
    fields = list(asdict(results[0]))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(asdict(result) for result in results)
    summary = {
        "classification": "synthetic method-validation experiment; not live Lonk evidence",
        "seeds": [args.seed_start, args.seed_start + args.seeds - 1],
        "trials": len(results),
        "nodes_per_trial": args.nodes,
        "mean_true_ancestry_pairs": mean(r.true_ancestry_pairs for r in results),
        "observational_precision_mean": mean(r.observational_precision for r in results),
        "observational_recall_mean": mean(r.observational_recall for r in results),
        "intervention_precision_mean": mean(r.intervention_precision for r in results),
        "intervention_recall_mean": mean(r.intervention_recall for r in results),
        "intervention_false_positive_rate_mean": mean(r.intervention_false_positive_rate for r in results),
        "placebo_false_positive_rate_mean": mean(r.placebo_false_positive_rate for r in results),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
