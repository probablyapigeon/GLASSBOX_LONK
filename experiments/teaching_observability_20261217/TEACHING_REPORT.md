# What changes when the teacher can't read the learner's dictionary?

## Result

Stock DynamicMF word selection with no usable word supplied matched a random choice from the recipient's directly observable dictionary gap in **192/192** controlled cases. Swapping what the teacher remembered about the recipient and the relationship score changed the choice in **0/192**. Swapping the recipient's actual dictionary changed the selected word in **64/64** restricted cases. This validates a direct-access comparison, not an inference engine. It tests what is taught in an invoked action, not the whole teaching schedule.

A dictionary-blind teacher that used a public practice log sometimes chose a useful lesson, but it did **not** beat random candidate selection in the first route benchmark. It abstained in 48 of 64 seed blocks. In a separate fresh block, a scripted relevant request rescued those situations where the log alone was inconclusive. A mismatched request elicited a distractor lesson and did not improve navigation.

| Benchmark | Condition | Correct first choices | Questions |
| --- | --- | ---: | ---: |
| Navigation | Truthful public log | 1,280/2,048 (62.5%) | — |
| Navigation | Counterfactual log word swap | 1,024/2,048 (50.0%) | — |
| Navigation | Random candidate | 1,360/2,048 (66.4%) | — |
| Navigation | Stock direct-access selector | 1,472/2,048 (71.9%) | — |
| Navigation | No teaching | 1,024/2,048 (50.0%) | — |
| Scripted request | No question | 1,328/2,048 (64.8%) | — |
| Scripted request | Relevant question | 2,048/2,048 (100%) | — |
| Scripted request | Mismatched question | 1,328/2,048 (64.8%) | — |
| Engineered asking | Decision-aware | 512/640 (80.0%) | 256 |
| Engineered asking | Missing mapping | 448/640 (70.0%) | 256 |
| Engineered asking | Random timing, budget matched | 482/640 (75.3%) | 256 |
| Engineered asking | No question | 384/640 (60.0%) | 0 |

These are scores on balanced controlled tasks, not independent samples per route. Each benchmark used 64 fresh seed blocks. The route learner used existing fork and association functions. Selecting a word grants a designed lesson in this harness; sending a word in stock DynamicMF does not transfer route semantics by itself. The implemented asker received one active public cue, used two hypotheses and a uniform prior, modeled a 10% demonstration error rate, and asked when the hypotheses could change the route and no route reached 80% confidence. It did not ask in any of the 128 confidently wrong cases.

## Closed-loop test

We then gave the teacher or learner access to the outcome of each actual route in a five-fork episode. All feedback arms shared maps and initial states. One delivered lesson used 16 balanced examples; at most one lesson could be delivered per episode.

| Feedback to start-confidently-wrong learners | Correct on forks 1–5 (of 64 each) | Lessons | Learner requests |
| --- | --- | ---: | ---: |
| Truthful external feedback | 0, 64, 64, 64, 64 | 64 | 0 |
| Private self-feedback, no teacher outcome access | 0, 0, 64, 64, 64 | 64 | 64 |
| No outcome access | 0, 0, 0, 0, 0 | 0 | 0 |
| Inverted feedback to teacher | 0, 0, 0, 0, 0 | 0 | 0 |

All initially correct agents remained correct in all four arms. Inverted feedback spent all 64 lessons on those already-correct episodes. In this setup, an accurate outside observer saved one wrong turn versus private self-feedback. It is not a universal speed advantage: outcomes were unambiguous in the accurate condition, the hypothesis set was narrow, and the lessons were accurate. Noise, delay, conflicting cues and incorrect lessons remain untested here.

## What this supports

- Public history can change the engineered teacher's choice, but the first passive-log policy did not outperform simple baselines.
- A relevant request can recover an opportunity where passive observations were too thin. Request quality matters, not just question count.
- An outside outcome can correct a blind spot in an internal confidence threshold. The feedback channel's accuracy matters.

No claims of spontaneous theory of mind, subjective affect, or a thermodynamic law follow from these controlled tests.
