"""Closed-loop public feedback benchmark. See the adjacent README for replay and scope."""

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



# Stage 2 experimental overlay: not part of stock DynamicMF.
import hashlib
import math
import os
import pathlib
import sys
from itertools import product

THRESHOLD = .80
SLIP = .10
MEANINGS = (("est_steps",-1), ("visible_item_val",1))
CASES = ("unknown_conflict","known_conflict","same_route_ambiguous","confident_wrong","confident_right")

def hypothesis_route(mapping, routes):
    f,d=mapping
    x,y=(d*r[f] for r in routes)
    return 0 if x>y else 1 if y>x else None

def beliefs(observed):
    scores=[]
    for h in MEANINGS:
        s=math.log(.5)
        for visible,chosen in observed:
            favored=hypothesis_route(h,visible)
            s+=math.log(.5 if favored is None else 1-SLIP if favored==chosen else SLIP)
        scores.append(s)
    top=max(scores); w=[math.exp(x-top) for x in scores]
    return tuple(x/sum(w) for x in w)

def public_ask(cue, visible, observed, fallback):
    posterior=beliefs(observed)
    favored=[hypothesis_route(h,visible) for h in MEANINGS]
    left=sum(p*(.5 if route is None else float(route==0)) for p,route in zip(posterior,favored))
    same=math.isclose(left,.5,rel_tol=0,abs_tol=1e-12)
    route=fallback if same else int(left<.5)
    confidence=max(left,1-left)
    return (cue if set(favored)=={0,1} and confidence<THRESHOLD else None,route,confidence)

def run_closed_loop():
    root=pathlib.Path(os.environ["USERPROFILE"])/"Downloads/dynamicmf"
    for fn,h in {
        "experiment_route_words.py":"96155a63bdfc0f8ff8565cf11d102d68712dee162bef848215b82f15e803b483",
        "lonk_exit_policy.py":"3a0049f64b325842ab34feab3733e5d41f3609a71e5caea4965876daf7a13015",
    }.items():
        assert hashlib.sha256((root/fn).read_bytes()).hexdigest()==h, fn
    sys.path.insert(0,str(root))
    from experiment_route_words import fork, learn
    from lonk_exit_policy import ExitPolicy
    router=ExitPolicy(lambda *args,**kwargs: None)
    arms=("observed_feedback","hidden_feedback","inverted_feedback","self_feedback")
    result={mode:{kind:dict(correct=[0]*5,lessons=0,requests=0) for kind in ("wrong","right")} for mode in arms}
    for seed in range(64800,64864):
        rng=random.Random(seed)
        truth=rng.randrange(2); cue=rng.choice(("mip","zav"))
        def build(label,index,steps,wide):
            short=rng.randrange(2)
            return fork(router,f"{label}/{seed}/{index}",short,1-short,rng.randrange(2),rng.randrange(2),
                        steps,wide,f"speaker/{label}/{index}")
        practice=[build("practice",j,2,4) for j in range(2)]
        examples=[fork(router,f"lesson/{seed}/{j}",*sides,3,6,"tutor")
                  for j,sides in enumerate(product((0,1),repeat=4))]
        transfers=[build("trial",j,7+seed%3,12+seed%3) for j in range(5)]
        fallbacks=[rng.randrange(2) for _ in transfers]
        lesson=[(v,hypothesis_route(MEANINGS[truth],v)) for v in examples]
        learned=learn([(cue,v,k) for v,k in lesson])
        assert learned.get(cue)==MEANINGS[truth]
        for kind,prior in (("right",truth),("wrong",1-truth)):
            prior_examples=[(v,hypothesis_route(MEANINGS[prior],v)) for v in practice]
            for arm in arms:
                seen=[]; taught=False; observed=prior_examples[:]
                summary=result[arm][kind]
                for j,(v,fb) in enumerate(zip(transfers,fallbacks)):
                    request,initial,_=public_ask(cue,v,observed,fb)
                    if request is not None: summary["requests"]+=1
                    current=seen+([Event(j,"C","route_practice",request,"asked",None,"unobserved")] if request else [])
                    word=None if taught else choose_teaching_word(public_packet("C","route_practice",(cue,"pax"),current),seed)
                    if word==cue:
                        taught=True; summary["lessons"]+=1; observed.extend(lesson)
                    _,pick,_=public_ask(cue,v,observed,fb)
                    expected=hypothesis_route(MEANINGS[truth],v)
                    correct=pick==expected
                    summary["correct"][j]+=correct
                    label=("success" if correct else "failure") if arm=="observed_feedback" else (
                        ("failure" if correct else "success") if arm=="inverted_feedback" else "unobserved")
                    seen.append(Event(j,"C","route_practice",cue,"used",f"route-{pick}",label))
                    if arm=="self_feedback":
                        # The fork has two alternatives and the outcome is binary.
                        # Learner observes the reward of its choice, not the answer key.
                        observed.append((v,pick if correct else 1-pick))
    n=64
    assert result["observed_feedback"]["wrong"]["correct"]==[0]+[n]*4
    assert result["observed_feedback"]["right"]["lessons"]==0
    assert result["hidden_feedback"]["wrong"]["correct"]==[0]*5
    assert result["inverted_feedback"]["wrong"]["lessons"]==0
    assert result["inverted_feedback"]["right"]["lessons"]==n
    assert result["self_feedback"]["wrong"]["correct"]==[0,0]+[n]*3
    print(json.dumps(dict(seeds=[64800,64863],forks_per_episode=5,max_lessons_per_episode=1,
                          distinct_examples_per_lesson=16,results=result),indent=2))
if __name__=="__main__":
    run_closed_loop()
