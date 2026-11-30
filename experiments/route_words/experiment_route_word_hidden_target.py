"""Test route-word steering with a private, independently assigned destination."""

import argparse
import contextlib
from collections import Counter
import io
from itertools import product
from pathlib import Path
import random
import sys

import numpy as np

from experiment_route_words import fork
from experiment_route_word_bayes import sides_by_hypothesis
from lonk_exit_policy import ExitPolicy
from lonk_route_word_shadow import RouteWordShadow


def discard(*args, **kwargs):
    pass


def train(shadow, listener):
    router = ExitPolicy(discard)
    for index, sides in enumerate(product((0, 1), repeat=4)):
        options = fork(router, f"training/{index}", *sides, 2, 3, "trainer")
        for word, chosen in (("dax", sides[0]), ("wug", 1 - sides[0])):
            shadow.observe(listener, word, options, options[chosen]["exit_room"], True)


def run_trial(launcher, save, seed, target_side, short_side, word_condition):
    random.seed(seed)
    np.random.seed(seed)
    world = launcher.JarvisWorld(num_lonks=0)
    world.load(save)
    jarvis = next(lonk for lonk in world.lonks if "Jarvis" in lonk.name)
    plink = next(lonk for lonk in world.lonks if "Plink" in lonk.name)
    civ = world.civilization
    start = "The Screaming Meadow"
    branches = (
        ["The Moss Blanket", "The Shiny Pit"],
        ["The Unreasonable Clearing", "The Loud Bush"],
    )
    routes = [branch + ([] if side == short_side else [f"endpoint-{side}"])
              for side, branch in enumerate(branches)]
    exits = [route[0] for route in routes]
    jarvis.territory, plink.territory = exits[0], start
    civ.edges[start] = exits
    for route in routes:
        for index, room in enumerate(route):
            civ.rooms.setdefault(room, {"dropped": []})
            civ.rooms[room]["dropped"] = []
            civ.edges[room] = route[index + 1:index + 2]
    # The two visible markers have equal value. The target is kept in the grader.
    for route in routes:
        civ.rooms[route[-1]]["dropped"] = [{"name": "Golden Acorn", "value": 5}]
    civ.on_enter = discard
    shadow = RouteWordShadow(world, discard)
    train(shadow, plink)
    original_word = "dax" if target_side == short_side else "wug"
    word = {"correct": original_word, "opposite": "wug" if original_word == "dax" else "dax",
            "silent": None, "unfamiliar": "zog"}[word_condition]
    options = [shadow.router._candidate(civ, plink, room)[0] for room in exits]
    predicted = sides_by_hypothesis(options)
    belief = shadow.beliefs.get((plink.semantic_id, word), {})
    # Keep the saved partner-following decision as the fallback.
    action = plink.choose_action()
    assert action["verb"] == "follow" and action["target_name"] == jarvis.name
    choice = exits.index(civ.next_room(start, jarvis.territory))
    confidence = [sum(p for (feature, direction), p in belief.items()
                      if options[0][feature] != options[1][feature]
                      and predicted[feature, direction] == side)
                  for side in (0, 1)]
    if max(confidence) >= 0.8:
        choice = confidence.index(max(confidence))
    for room in routes[choice]:
        assert civ.move(plink, room, "route-word assay")
    return plink.territory == routes[target_side][-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dynamicmf", type=Path, required=True,
                        help="Path to a DynamicMF checkout with run_jarvis.py.")
    parser.add_argument("--save", type=Path, help="Duo save; defaults to jarvis-duo/duo-save.json in DynamicMF.")
    args = parser.parse_args()
    engine = args.dynamicmf.resolve()
    save = (args.save or engine / "jarvis-duo" / "duo-save.json").resolve()
    if not (engine / "run_jarvis.py").is_file():
        parser.error(f"run_jarvis.py was not found in {engine}")
    if not save.is_file():
        parser.error(f"Duo save was not found: {save}")
    sys.path.append(str(engine))
    import run_jarvis as launcher

    counts = Counter()
    conditions = ("correct", "opposite", "silent", "unfamiliar")
    with contextlib.redirect_stdout(io.StringIO()):
        for seed, target, shorter, condition in product(range(16), (0, 1), (0, 1), conditions):
            correct = run_trial(launcher, save, seed, target, shorter, condition)
            counts[condition, "all"] += correct
            if target != shorter:
                counts[condition, "longer"] += correct
            if target != 0:
                counts[condition, "away"] += correct
    for condition in conditions:
        print(condition, *(f"{key}={counts[condition, key]}/{n}"
                           for key, n in (("all", 64), ("longer", 32), ("away", 32))))


if __name__ == "__main__":
    main()
