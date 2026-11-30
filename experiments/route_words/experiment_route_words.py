"""Test whether a learned word-to-route association transfers to new forks."""

from collections import Counter, defaultdict
from itertools import product
import random
from types import SimpleNamespace

from lonk_exit_policy import ExitPolicy


WORDS = ("dax", "wug")
FEATURES = ("est_steps", "visible_item_val", "stranger", "familiar")


def fork(router, identifier, short_side, rich_side, stranger_side, familiar_side,
         short_steps, long_steps, speaker):
    origin = f"{identifier}/start"
    civ = SimpleNamespace(edges={origin: []}, rooms={}, price=lambda item: item["value"])
    traveler = SimpleNamespace(territory=origin, relationships={"training-friend": 1})
    occupants = [traveler]
    for side in (0, 1):
        steps = short_steps if side == short_side else long_steps
        path = [f"{identifier}/{side}/{step}" for step in range(steps)]
        civ.edges[origin].append(path[0])
        for index, room in enumerate(path):
            civ.edges[room] = path[index + 1:index + 2]
            civ.rooms[room] = {"dropped": []}
        civ.rooms[path[-1]]["dropped"].append(
            {"name": f"{identifier}/item/{side}", "value": 9 if side == rich_side else 2}
        )
        if side == stranger_side:
            occupants.append(SimpleNamespace(name=speaker, territory=path[-1]))
        if side == familiar_side:
            occupants.append(SimpleNamespace(name="training-friend", territory=path[-1]))
    civ.living = lambda: occupants
    return [router._candidate(civ, traveler, room)[0] for room in civ.edges[origin]]


def comparisons(chosen, other):
    return [(chosen[key] > other[key]) - (chosen[key] < other[key]) for key in FEATURES]


def learn(examples):
    evidence = defaultdict(Counter)
    for word, candidates, demonstrated in examples:
        values = comparisons(candidates[demonstrated], candidates[1 - demonstrated])
        evidence[word].update(dict(zip(FEATURES, values)))
    associations = {}
    for word, counts in evidence.items():
        ranking = sorted(counts, key=lambda feature: abs(counts[feature]), reverse=True)
        best, runner_up = ranking[:2]
        if abs(counts[best]) > abs(counts[runner_up]):
            associations[word] = (best, 1 if counts[best] > 0 else -1)
    return associations


def choose(association, candidates, fallback):
    if association is None:
        return fallback
    feature, direction = association
    scores = [direction * candidate[feature] for candidate in candidates]
    return scores.index(max(scores)) if scores[0] != scores[1] else fallback


def run():
    router = ExitPolicy(lambda *args, **kwargs: None)
    correct = Counter()
    total = flips = 0
    for seed in range(32):
        rng = random.Random(seed)
        short_word, long_word = rng.sample(WORDS, len(WORDS))
        examples = []
        for index, sides in enumerate(product((0, 1), repeat=4)):
            candidates = fork(router, f"train/{seed}/{index}", *sides, 2, 3, "trainer")
            examples.extend(((short_word, candidates, sides[0]),
                             (long_word, candidates, 1 - sides[0])))
        trained = learn(examples)
        labels = [word for word, _, _ in examples]
        rng.shuffle(labels)
        shuffled = learn((label, candidates, choice)
                         for label, (_, candidates, choice) in zip(labels, examples, strict=True))
        swapped = {short_word: trained[long_word], long_word: trained[short_word]}
        for index, sides in enumerate(product((0, 1), repeat=4)):
            candidates = fork(router, f"test/{seed}/{index}", *sides, 4, 7, f"new-speaker/{index}")
            for word, target in ((short_word, sides[0]), (long_word, 1 - sides[0])):
                fallback = rng.randrange(2)
                selected = choose(trained.get(word), candidates, fallback)
                swapped_choice = choose(swapped.get(word), candidates, fallback)
                correct["trained"] += selected == target
                correct["shuffled"] += choose(shuffled.get(word), candidates, fallback) == target
                correct["swapped"] += swapped_choice == target
                flips += selected != swapped_choice
                total += 1
    for condition, count in correct.items():
        print(f"{condition}: {count}/{total} ({count / total:.1%})")
    print(f"choices flipped by swapping associations: {flips}/{total}")


if __name__ == "__main__":
    run()
