"""Session-local Bayesian route-word observations. Never chooses a live move."""

from collections import deque
import re

from experiment_route_word_bayes import HYPOTHESES, sides_by_hypothesis, update
from lonk_exit_policy import ExitPolicy


class RouteWordShadow:
    def __init__(self, world, emit):
        self.world = world
        self.emit = emit
        self.router = ExitPolicy(emit)
        self.cues = {}
        self.beliefs = {}
        self.examples = {}

    def hear(self, listener, speaker, message):
        match = re.fullmatch(r"route-word\s+([a-z][a-z0-9-]{0,31})", str(message).strip(), re.I)
        if not match:
            return
        speaker_name = getattr(speaker, "name", speaker)
        source = next((agent for agent in self.world.civilization.living()
                       if agent is not listener and agent.name == speaker_name
                       and agent.territory == listener.territory), None)
        self.cues[listener.semantic_id] = (source, listener, match[1].lower(),
                                           listener.territory, self.world.tick)

    def attach(self):
        civilization = self.world.civilization
        move = civilization.move

        def observe_move(agent, room, reason="following", target=None):
            origin = agent.territory
            edges = sorted(set(civilization.edges.get(origin, ())))
            observations = []
            for key, (source, listener, word, place, tick) in list(self.cues.items()):
                if self.world.tick - tick > 3 or not listener.alive:
                    del self.cues[key]
                    continue
                if (agent is source or agent is listener) and origin == place and listener.territory == place:
                    if len(edges) == 2 and room in edges:
                        options = tuple(self.router._candidate(civilization, listener, exit_room)[0]
                                        for exit_room in edges)
                        observations.append((key, listener, word, options, agent is source))
            moved = move(agent, room, reason, target)
            if moved:
                for key, listener, word, options, demonstration in observations:
                    self.cues.pop(key, None)
                    self.observe(listener, word, options, room, demonstration)
                own_cue = self.cues.get(agent.semantic_id)
                if own_cue and own_cue[3] == origin:
                    del self.cues[agent.semantic_id]
            return moved

        civilization.move = observe_move

    def observe(self, listener, word, options, room, demonstration):
        key = (listener.semantic_id, word)
        before = self.beliefs.get(key, dict.fromkeys(HYPOTHESES, 1 / len(HYPOTHESES)))
        # A tied feature offers no information about which side the word favors.
        predicted = sides_by_hypothesis(options)
        for feature, direction in HYPOTHESES:
            if options[0][feature] == options[1][feature]:
                predicted[feature, direction] = None
        scores = {option["exit_room"]: 0.0 for option in options}
        exits = list(scores)
        for hypothesis, probability in before.items():
            side = predicted[hypothesis]
            for index, exit_room in enumerate(exits):
                scores[exit_room] += probability * (0.5 if side is None else int(index == side))
        count = self.examples.get(key, 0)
        after = before
        if demonstration:
            after = update(before, predicted, exits.index(room))
            self.beliefs[key] = after
            count += 1
            self.examples[key] = count

        def serialize(belief):
            return [{"feature": feature, "direction": direction, "probability": probability}
                    for (feature, direction), probability in belief.items()]

        best = max(scores, key=scores.get)
        self.emit("route_word_demonstration" if demonstration else "route_word_shadow",
                  listener, word=word, examples=count, actual_exit=room, candidates=options,
                  exit_probabilities=scores, suggested_exit=best if count >= 3 and scores[best] >= 0.8 else None,
                  prior=serialize(before), posterior=serialize(after))
