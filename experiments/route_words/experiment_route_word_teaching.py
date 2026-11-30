"""Test whether a learner can transfer a route label coined by a teacher."""

from collections import Counter
from itertools import product
import random

from experiment_route_words import FEATURES, choose, fork, learn
from lonk_exit_policy import ExitPolicy


def target(candidates, feature, direction):
    return max(range(2), key=lambda side: direction * candidates[side][feature])


def run():
    router = ExitPolicy(lambda *args, **kwargs: None)
    scores = Counter()
    total = 0
    for seed in range(32):
        rng = random.Random(seed)
        feature = FEATURES[seed % len(FEATURES)]
        labels = rng.sample(range(16**8), 2)
        positive, negative = (f"lonk-{label:08x}" for label in labels)
        convention = {positive: 1, negative: -1}
        demonstrations = []
        for index, sides in enumerate(product((0, 1), repeat=4)):
            candidates = fork(router, f"teach/{seed}/{index}", *sides, 2, 3, "visitor")
            for word, direction in convention.items():
                demonstrations.append((word, candidates, target(candidates, feature, direction)))

        associations = learn(demonstrations)
        shuffled_words = [word for word, _, _ in demonstrations]
        rng.shuffle(shuffled_words)
        shuffled = learn((word, candidates, selected)
                         for word, (_, candidates, selected) in
                         zip(shuffled_words, demonstrations, strict=True))
        swapped = {positive: associations[negative], negative: associations[positive]}
        for index, sides in enumerate(product((0, 1), repeat=4)):
            candidates = fork(router, f"transfer/{seed}/{index}", *sides, 4, 7,
                              f"unfamiliar/{index}")
            for word, direction in convention.items():
                expected = target(candidates, feature, direction)
                fallback = rng.randrange(2)
                for condition, lexicon in (("paired", associations),
                                          ("shuffled", shuffled),
                                          ("swapped", swapped)):
                    scores[condition] += choose(lexicon.get(word), candidates, fallback) == expected
                total += 1
    for condition, correct in scores.items():
        print(f"{condition}: {correct}/{total} ({correct / total:.1%})")


if __name__ == "__main__":
    run()
