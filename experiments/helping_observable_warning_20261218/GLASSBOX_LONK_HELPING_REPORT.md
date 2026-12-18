# Glassbox Lonk: what helping added

All runs below used disposable states in the pinned Windows **DynamicMF** runtime. "Anxiety" is the model's numeric output. The anxiety equations stayed active throughout; the experiments changed help availability, timing, or recipient, not whether an agent could feel.

## New result: a useful warning beat reactive triage

**The cue-aware forecast reduced squared anxiety excess by 23.6% vs. helping whoever was currently most distressed, and by 7.5% vs. just helping whoever was named.** Giving the same forecast randomly reassigned warning names made it worse than reactive triage. This tests whether advance information helps allocate a fixed dose, not whether DynamicMF spontaneously predicts shocks.

| Policy | Squared positive excess ↓ | Mean anxiety ↓ | Worst recipient's mean positive excess ↓ | Above +6 | Above +8 | Above +10 | Above +12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reactive max-distress | 4.062 | 15.017 | 1.706 | 5.078 | 2.047 | 1.008 | 0.355 |
| Help named recipient | 3.357 | 15.047 | 1.606 | 3.215 | 1.965 | 0.801 | 0.344 |
| Cue-aware forecast | 3.104 | 15.031 | 1.454 | 3.105 | 1.719 | 0.738 | 0.313 |
| Forecast with randomized names | 4.451 | 15.029 | 1.819 | 5.438 | 2.527 | 1.402 | 0.570 |
| No help (reference) | 8.086 | 16.074 | 2.891 | 8.246 | 3.301 | 2.805 | 2.094 |

Scores are averages across episodes; the four cutoff columns count post-step recipient-ticks per episode. Squared positive excess averages over all 144 recipient-ticks after subtracting each recipient's warmed baseline, clipping negative excess to zero, and squaring. The mean anxiety trade-off is real: the forecast was about 0.014 points worse than greedy on raw mean anxiety, even as it lowered positive excess and duration above all four cutoffs.

### Design and checks

- 256 paired episodes (seeds 66100–66355), 48 ticks, three warmed recipients, one identical nominal native help action at each of ticks 8, 24, and 40 in every budgeted arm. Native help, shock and emotional updates were used in evaluation. Ties use a seeded recipient order, except forecast-cost ties prefer the greedy choice. None is the unassisted reference.
- Every slot independently carries a 50% shock probability two ticks after help. If present, the recipient is uniform and the integer modeled trauma dose is uniform over 12–18. The warning is modeled as available one tick before the help slot and read only by the allocation policy at the decision; it names the correct person on 75% of shock slots and a uniform decoy on 25% of nonshock slots. Actual counts: 276 true alerts, 115 false alerts, 97 missed shocks, 280 clear slots. No speech was injected.
- The forecast uses native state readouts and a checked model of the update, not access to the future. It weights the seven shock-dose branches together at 0.75 and the no-shock branch at 0.25. It assumes no further help or shocks in that one-action rollout. If there's no flag, all causal policies use greedy triage. The placebo preserves warning timing and frequency; random names are sampled independently and can match by chance. This is an engineered policy, not stock social inference.
- Forecast vs. greedy paired gain: 0.958 squared points (95% episode-bootstrap interval 0.787–1.138; 125 wins, 14 losses, 117 ties). Versus the named recipient rule: 0.253 (0.165–0.350; 39 wins, 3 losses, 214 ties). Forecast and named differed in only 42 episodes. The transition model matched the tracked native state at every checked tick exactly at reported precision. No arm hit the anxiety floor; trauma-floor conditions occurred and are included in the JSON (greedy 461, named 557, forecast 514, placebo 507 out of 768 actions).
- Native 2×2 mechanism check, separate seeds 66360–66375: warmed recipient, help/no help at tick 8, modeled 15-point shock/no shock at tick 10. Help lowered pre-shock anxiety by 3.959 points. Subtracting the no-shock trace in each help condition gave the same incremental shock response to within rounding (mean of the maximum absolute per-run differences 8.8e-15). In this probe, help lowered the starting level; it didn't change how strongly the shock itself registered. That does not rule out a different result in other states or doses.

### What to do with it

Keep max-distress as the no-warning default. Use the cue-aware result as evidence for this alert model, not as a deployment rule. Since the simple named-recipient rule captured most of the gain, the next useful falsification is to vary alert precision and latency on fresh seeds before adding complexity. The first help slot had no prior modeled shock, so don't generalize the result to situations where a current emergency is always competing with the predicted one.

### Replay

This folder contains the report, runner, and per-episode results. Those results are an episode-level export, not a step-by-step trace with independently anchored hashes. Run `python -B dynamicmf_observable_warning.py` on the pinned Windows setup. Python 3.12.10, NumPy 2.5.4. The runner checks the engine SHA-256 (`f7f0318eea43d4271b9bfda0422ca48fa3914921152156b1a4441c9fee4690cf`) before importing it from `Downloads/dynamicmf`. It prints results as JSON and does not write simulator saves. The local engine is not bundled; the JSON can be inspected without it. The benchmark did not modify simulator source or saves.

## What we already tested

| Test | Comparison | Result |
|---|---|---|
| Fixed-event helping | Adaptive recipient selection vs. replay with equal help counts | Adaptive helping moved relief toward high-distress starts (2.86 points lower than replay) and away from low-distress starts (2.83 higher). The pooled edge was 0.012 points, below the 1-point bar. This was targeted allocation, not evidence of conservation or mutual regulation. |
| Single-recipient timing | Three actions in 48 ticks; current distress vs. current distress plus its recent change | On 256 fresh paired blocks (65400–65655), slope awareness lowered mean anxiety by 0.080 points vs. threshold alone. Its largest benefit was 0.565 on the late-spike/decoy regime. The exhaustive 220-schedule hindsight reference could gain only about 0.63 points overall under the same constraints, below the 1-point practical bar. |
| Three-recipient allocation | Fixed help at ticks 8, 24, 40; minimize mean anxiety vs. help the most distressed | On 128 fresh blocks (65700–65827), forecasting gained only 0.0051 points of mean anxiety, near the hindsight limit of 0.0057, but raised time above +10 from 1.06 to 5.53 recipient-ticks. Neither policy hit the floor. The objective, not clipping, missed acute distress. |
| Four-tier tail triage | Shock-free rollout with +10 as the primary cutoff vs. reactive max-distress | Same picks and outcomes in all 128 fresh blocks (65900–66027). The +10 hindsight oracle reduced +10 duration from 1.27 to 0.39, but increased +8 duration from 4.70 to 6.67 recipient-ticks. One cutoff is not the whole burden. |

These results support reactive max-distress as the simple default in the tested no-warning settings. They do not establish that state rank always persists or that advance information can't help.

