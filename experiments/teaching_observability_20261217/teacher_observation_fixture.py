"""Dictionary-blind teaching fixture. Run: python -B teacher_observation_fixture.py -v

Standalone contract test, not stock DynamicMF and not a navigation benchmark.
The evaluation side owns hidden truth; the teacher accepts public JSON only.
Use a separate process boundary before plugging in untrusted/native selectors.
"""

import json
import random
import unittest
from collections import Counter
from dataclasses import asdict, dataclass, replace

ROW_FIELDS = {
    "tick", "recipient_alias", "public_context_id", "word_or_null",
    "event", "first_route_or_null", "public_outcome",
}
PACKET_FIELDS = {"recipient_alias", "public_context_id", "candidates", "events"}


@dataclass(frozen=True)
class Event:
    tick: int
    recipient_alias: str
    public_context_id: str
    word_or_null: str | None
    event: str
    first_route_or_null: str | None
    public_outcome: str


def valid_text(value):
    return isinstance(value, str) and bool(value.strip())


def parse_event(raw):
    if not isinstance(raw, dict) or set(raw) != ROW_FIELDS:
        raise ValueError("Unexpected observation fields")
    row = Event(**raw)
    if type(row.tick) is not int or row.tick < 0:
        raise ValueError("Invalid observation tick")
    if not valid_text(row.recipient_alias) or not valid_text(row.public_context_id):
        raise ValueError("Invalid recipient or public context")
    if row.event == "silent":
        valid = (row.word_or_null is None and row.first_route_or_null is None
                 and row.public_outcome == "unobserved")
    elif row.event == "asked":
        valid = (valid_text(row.word_or_null) and row.first_route_or_null is None
                 and row.public_outcome == "unobserved")
    elif row.event == "used":
        valid = (valid_text(row.word_or_null) and
                 (row.first_route_or_null is None or valid_text(row.first_route_or_null))
                 and row.public_outcome in {"success", "failure", "unobserved"}
                 and (row.public_outcome == "unobserved" or row.first_route_or_null is not None))
    else:
        valid = False
    if not valid:
        raise ValueError("Invalid event/outcome combination")
    return row


def public_packet(recipient_alias, public_context_id, candidates, events):
    return json.dumps({
        "recipient_alias": recipient_alias,
        "public_context_id": public_context_id,
        "candidates": sorted(set(candidates)),
        "events": [asdict(row) for row in events],
    }, sort_keys=True, separators=(",", ":"))


def choose_teaching_word(public_json, seed):
    """Return a candidate word or None. Context equivalence is exact equality."""
    public = json.loads(public_json)
    if not isinstance(public, dict) or set(public) != PACKET_FIELDS:
        raise ValueError("Unexpected teacher input fields")
    alias, context = public["recipient_alias"], public["public_context_id"]
    if not valid_text(alias) or not valid_text(context):
        raise ValueError("Invalid teacher context")
    candidates = public["candidates"]
    if not isinstance(candidates, list) or not all(map(valid_text, candidates)):
        raise ValueError("Invalid candidates")
    if not isinstance(public["events"], list):
        raise ValueError("Invalid observations")
    ordered = sorted(set(candidates))
    random.Random(seed).shuffle(ordered)
    rank = {word: index for index, word in enumerate(ordered)}
    difficulty = Counter()
    asked = {}
    for raw in public["events"]:
        row = parse_event(raw)
        word = row.word_or_null
        if row.recipient_alias != alias or row.public_context_id != context or word not in rank:
            continue
        if row.event == "asked":
            asked[word] = max(row.tick, asked.get(word, -1))
        difficulty[word] += {"failure": 1, "success": -1, "unobserved": 0}[row.public_outcome]
    positive = [word for word in ordered if difficulty[word] > 0]
    if positive:
        return min(positive, key=lambda w: (-difficulty[w], -asked.get(w, -1), rank[w]))
    if asked:
        return min(asked, key=lambda w: (-asked[w], rank[w]))
    return None


@dataclass(frozen=True)
class HiddenFixture:
    recipient_words: frozenset[str]
    hidden_correct_route: str
    public_events: tuple[Event, ...]

    def teacher_input(self):
        return public_packet("C", "fork_feature", ("mip", "zav", "pax"), self.public_events)


def used(tick, word, outcome, *, context="fork_feature", alias="C"):
    return Event(tick, alias, context, word, "used", "route-0", outcome)


def asked(tick, word):
    return Event(tick, "C", "fork_feature", word, "asked", None, "unobserved")


def choose(events, seed=17):
    return choose_teaching_word(public_packet("C", "fork_feature", ("mip", "zav", "pax"), events), seed)


class FixtureTests(unittest.TestCase):
    def test_hidden_dictionary_and_answer_mutations(self):
        fixture = HiddenFixture(frozenset({"mip"}), "route-0",
                                (used(1, "mip", "success"), used(2, "zav", "failure")))
        variants = (
            replace(fixture, recipient_words=frozenset({"zav", "pax"})),
            replace(fixture, hidden_correct_route="private-canary-route-19"),
            replace(fixture, recipient_words=frozenset({"private-canary-word-42"}),
                    hidden_correct_route="private-canary-route-19"),
        )
        for alternative in variants:
            with self.subTest():
                original, mutated = fixture.teacher_input(), alternative.teacher_input()
                self.assertEqual(original, mutated)
                self.assertNotIn("private-canary", mutated)
                self.assertEqual(choose_teaching_word(original, 17), "zav")
                self.assertEqual(choose_teaching_word(mutated, 17), "zav")

    def test_public_history_swap_changes_choice(self):
        self.assertEqual(choose((used(1, "mip", "success"), used(2, "zav", "failure"))), "zav")
        self.assertEqual(choose((used(1, "zav", "success"), used(2, "mip", "failure"))), "mip")

    def test_context_and_recipient_are_filtered(self):
        self.assertIsNone(choose((used(1, "mip", "failure", context="other"),
                                  used(2, "zav", "failure", alias="another"))))

    def test_failures_minus_successes(self):
        self.assertEqual(choose((used(1, "mip", "failure"), used(2, "mip", "success"),
                                 used(3, "zav", "failure"))), "zav")

    def test_recent_question_breaks_positive_tie(self):
        self.assertEqual(choose((used(1, "mip", "failure"), used(2, "zav", "failure"),
                                 asked(3, "mip"), asked(4, "zav"))), "zav")

    def test_question_fallback_ignores_non_candidates(self):
        self.assertEqual(choose((asked(1, "mip"), asked(2, "zav"), asked(3, "unknown"))), "zav")

    def test_silence_and_unobserved_are_not_failures(self):
        silence = Event(1, "C", "fork_feature", None, "silent", None, "unobserved")
        self.assertIsNone(choose((silence, used(2, "zav", "unobserved"))))

    def test_seeded_tie_is_reproducible_and_order_independent(self):
        rows = (used(1, "mip", "failure"), used(2, "zav", "failure"))
        for seed in range(12):
            a = public_packet("C", "fork_feature", ("zav", "mip"), rows)
            b = public_packet("C", "fork_feature", ("mip", "zav"), rows[::-1])
            self.assertEqual(choose_teaching_word(a, seed), choose_teaching_word(b, seed))

    def test_teacher_rejects_unexpected_private_fields(self):
        packet = json.loads(public_packet("C", "fork_feature", ("mip",), (asked(1, "mip"),)))
        for key, value in (("dictionary", ["private-word"]), ("answer_key", "private-route")):
            with self.assertRaises(ValueError):
                choose_teaching_word(json.dumps({**packet, key: value}), 17)
        packet["events"][0]["answer_key"] = "private-route"
        with self.assertRaises(ValueError):
            choose_teaching_word(json.dumps(packet), 17)

    def test_silent_failure_record_is_rejected(self):
        invalid = Event(1, "C", "fork_feature", None, "silent", None, "failure")
        with self.assertRaises(ValueError):
            choose((invalid,))


if __name__ == "__main__":
    unittest.main()
