"""Track Bayesian beliefs about a route word and score held-out predictions."""

from itertools import product
from math import log
import random

from experiment_route_words import FEATURES, fork
from lonk_exit_policy import ExitPolicy


HYPOTHESES = tuple(product(FEATURES, (-1, 1)))
# The probe generates demonstrations with this much symmetric label noise.
NOISE = 0.10
STAGES = (0, 1, 2, 4, 8, 16)


def sides_by_hypothesis(candidates):
    return {
        (key, direction): int(direction * candidates[1][key] > direction * candidates[0][key])
        for key, direction in HYPOTHESES
    }


def update(belief, predicted, demonstrated):
    weighted = {}
    for hypothesis, probability in belief.items():
        side = predicted[hypothesis]
        likelihood = 0.5 if side is None else (1 - NOISE if side == demonstrated else NOISE)
        weighted[hypothesis] = probability * likelihood
    total = sum(weighted.values())
    return {hypothesis: weight / total for hypothesis, weight in weighted.items()}


def run():
    router = ExitPolicy(lambda *args, **kwargs: None)
    errors = {stage: [] for stage in STAGES}
    chosen = {stage: [] for stage in STAGES}
    losses = {stage: [] for stage in STAGES}
    for seed in range(128):
        rng = random.Random(seed)
        actual = HYPOTHESES[seed % len(HYPOTHESES)]
        belief = dict.fromkeys(HYPOTHESES, 1 / len(HYPOTHESES))
        holdout = [
            sides_by_hypothesis(fork(router, f"test/{seed}/{i}", *sides, 4, 7, "new-lonk"))
            for i, sides in enumerate(product((0, 1), repeat=4))
        ]
        for stage in range(max(STAGES) + 1):
            if stage in STAGES:
                if seed == 0:
                    print(f"Example after {stage:2} demonstrations: P({actual}) = {belief[actual]:.3f}")
                for predicted in holdout:
                    p_right = sum(belief[h] for h, side in predicted.items() if side)
                    truth = predicted[actual]
                    errors[stage].append((p_right - truth) ** 2)
                    p_correct = p_right if truth else 1 - p_right
                    losses[stage].append(-log(max(p_correct, 1e-15)))
                    chosen[stage].append(0.5 if abs(p_right - 0.5) < 1e-12 else int((p_right > 0.5) == truth))
            if stage < max(STAGES):
                sides = [rng.randrange(2) for _ in FEATURES]
                predicted = sides_by_hypothesis(
                    fork(router, f"train/{seed}/{stage}", *sides, 2, 3, "trainer")
                )
                demonstrated = predicted[actual] ^ (rng.random() < NOISE)
                belief = update(belief, predicted, demonstrated)
    for stage in STAGES:
        n = len(errors[stage])
        print(f"{stage:2} examples | accuracy {sum(chosen[stage])/n:.1%}"
              f" | Brier {sum(errors[stage])/n:.3f} | log loss {sum(losses[stage])/n:.3f}"
              f" | {n} held-out choices")


if __name__ == "__main__":
    run()
