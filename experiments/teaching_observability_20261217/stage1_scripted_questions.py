"""Scripted public-question benchmark. See the adjacent README for replay and scope."""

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


import contextlib, hashlib, importlib.util, io, json, os, pathlib, random, sys, types
import numpy as np
p=pathlib.Path(os.environ["USERPROFILE"])/"Downloads/dynamicmf"
f=p/"dynamiclonk-py-v13-lonks-finally-have-ears-say-command-fixed.py"
sha=hashlib.sha256(f.read_bytes()).hexdigest()
assert sha=="f7f0318eea43d4271b9bfda0422ca48fa3914921152156b1a4441c9fee4690cf"
sys.path.insert(0,str(p))
spec=importlib.util.spec_from_file_location("dynamicmf_pilot",f)
m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(m)
from itertools import product
from experiment_route_words import FEATURES, choose as navigate, fork, learn
from lonk_exit_policy import ExitPolicy

for name,digest in {
 "experiment_route_words.py":"96155a63bdfc0f8ff8565cf11d102d68712dee162bef848215b82f15e803b483",
 "lonk_exit_policy.py":"3a0049f64b325842ab34feab3733e5d41f3609a71e5caea4965876daf7a13015"
}.items():
 assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest

WORDS=("mip","zav","pax")
contexts=("route_practice","distractor_practice")
router=ExitPolicy(lambda *args,**kwargs:None)
layouts=list(product((0,1),repeat=4))
totals=Counter()
hits=Counter()
deviations=Counter()
with contextlib.redirect_stdout(io.StringIO()):
 for seed in range(64600,64664):
  rng=random.Random(seed); np.random.seed(seed)
  mastered, needed=rng.sample(WORDS[:2],2)
  feats=dict(zip(WORDS,rng.sample(list(FEATURES),3)))
  dirs={w:rng.choice([-1,1]) for w in WORDS}
  def target(word,maps):
   f,d=feats[word],dirs[word]
   return max(range(2),key=lambda k:d*maps[k][f])
  demonstration={w:[] for w in WORDS}
  for j,sides in enumerate(layouts):
   cand=fork(router,f"lesson/{seed}/{j}",*sides,2,3,"demo")
   for w in WORDS: demonstration[w].append((w,cand,target(w,cand)))
  mastered_assoc=learn(demonstration[mastered])
  assert mastered_assoc[mastered]==(feats[mastered],dirs[mastered])
  public=[]
  for j,sides in enumerate(layouts[:4]):
   cand=fork(router,f"practice/{seed}/{j}",*sides,3,5,"practice")
   fb=rng.randrange(2)
   for w in WORDS:
    pick=navigate(mastered_assoc.get(w),cand,fb)
    public.append(Event(j,"C",contexts[w=="pax"],w,"used",f"route-{pick}",
                        "success" if pick==target(w,cand) else "failure"))
  inverted={mastered:needed,needed:mastered,"pax":"pax"}
  wrong=[replace(row,word_or_null=inverted[row.word_or_null]) for row in public]
  random.seed(seed)
  t,c=m.Lonk(name="B"),m.Lonk(name="C")
  t.vocabulary=dict.fromkeys(WORDS,1); c.vocabulary={mastered:1}
  random.seed(seed+456)
  assert t._verb_teach(c,None,None)["success"]
  (stock,)=set(c.vocabulary)-{mastered}
  def teacher(history):
   return choose_teaching_word(public_packet("C",contexts[0],WORDS,history),seed)
  # The public curriculum designates the requested label before any test fork exists.
  # This is a scripted receiver test: no claim that C discovered the request.
  arms={
    "no_question":teacher(public),
    "relevant_question":teacher(public+[Event(4,"C",contexts[0],needed,"asked",None,"unobserved")]),
    "mismatched_question":teacher(public+[Event(4,"C",contexts[0],"pax","asked",None,"unobserved")]),
  }
  for k,w in arms.items():
   deviations[k+"_needed"]+=w==needed
   deviations[k+"_abstains"]+=w is None
   deviations[k+"_distractor"]+=w=="pax"
  lexicons={key:mastered_assoc | (learn(demonstration[w]) if w else {}) for key,w in arms.items()}
  for j,sides in enumerate(layouts):
   cand=fork(router,f"new-map/{seed}/{j}",*sides,6+(seed%3),11+(seed%3),"new-speaker")
   expected=target(needed,cand)
   for matched_fallback in (0,1):
    for k,w in arms.items():
     totals[k]+=1
     hits[k]+=navigate(lexicons[k].get(w),cand,matched_fallback)==expected
print(json.dumps(dict(seeds=[64600,64663],hits=hits,totals=totals,selection=deviations),indent=2))
