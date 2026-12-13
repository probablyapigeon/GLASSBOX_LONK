# Consolidated forensic report — 2026-12-06

This report records the completed reproduction and audit pass requested in the research handoff. It supplements, and for the native-pilot and Ouroboros II sections supersedes, the first-pass account in [RESEARCH_REPRODUCTION_20261206.md](RESEARCH_REPRODUCTION_20261206.md). Earlier results, including failures, remain preserved. No archive was rewritten, no exact verifier was relaxed, seed 804 was not executed, and nothing was pushed to GitHub.

## Evidence classes and overall result

| Work | Class | Result |
|---|---|---|
| Native pilot hash-chain check | Artifact integrity | Pass: 6,544 records, archived start and head match |
| Native pilot exact numerical replay | Numerical reproducibility | Fail: first logged score differs by one ULP; many later score/probability and parameter values differ slightly |
| Native pilot actions/rewards/events/state transitions | Behavioral reproducibility | Pass for both disposable replay environments: zero categorical mismatches |
| Ouroboros II | Synthetic experiment reproduction | Exact archived CSV on WSL Python 3.12.3 and 3.13.5; four numeric cells differ on Windows Python 3.12.10 |
| Information genealogy | Synthetic structural-causal-model experiment | Quantitative 40-seed comparison completed; hidden common cause and independent corroboration remain observationally indistinguishable under the present graph and interventions |
| DynamicMF observer | Native shadow-mode matched runtime | Two-tick matched pairs pass with and without logging, including a forced cue; the cue-to-decision event chain is now recorded. This does not show that the word caused the listener's route choice. |
| Independent verification | External review | Not established by this local pass |

## 1. Native pilot: integrity, exact replay, and behavioral replay

### Exported chain

The preserved archive chain was verified without regenerating model values. `verify_native_chain.py` parses `start.json` and `records.jsonl`, hashes the canonical parsed objects, verifies each link and compares the final head. It processed **6,544** records successfully:

- Start anchor: `c403c554b08403441936105323d9f84074a26ae69087ccd5811bcad13db61fd3`
- Head: `d43d323d57a4ec71a9fafc901fd1b0d60ac2845066ec7ddcdc60d624992b2565`

This establishes internal cryptographic consistency relative to those supplied anchors. It does **not** establish who created the records, when they were created, or whether their contents are true. The original strict verifiers `verify.py` and `data_only.py` were left unchanged.

Recheck command (run from this repository; substitute the extracted archive directory if it differs):

```powershell
python forensics/verify_native_chain.py <archive>\pilot --start-anchor c403c554b08403441936105323d9f84074a26ae69087ccd5811bcad13db61fd3 --head d43d323d57a4ec71a9fafc901fd1b0d60ac2845066ec7ddcdc60d624992b2565
```

The verifier reports `replayed_model: false`; it is intentionally chain-only.

### Replay environments and first divergence

The archive records Linux 6.18.64, x86_64, Python 3.13.5, NumPy 2.3.5, SciPy OpenBLAS 0.3.30 (`USE64BITINT`, dynamic architecture, Haswell, up to 64 threads). The two disposable replays were:

| Replay | Platform | Python / NumPy | BLAS |
|---|---|---|---|
| Windows | Windows 11 build 26200, AMD64 | 3.12.10 / 2.3.5 | OpenBLAS 0.3.30, Haswell, max 24 threads |
| WSL | Linux 6.18.33.1-microsoft-standard-WSL2, x86_64 | 3.13.5 / 2.3.5 | OpenBLAS 0.3.30, Haswell, max 64 threads |

The replay began from the exact serialized policy in archived `start.json`. The first numerical mismatch against the archive occurs at **record 0, `scores[2]`**: archived `-0.0032629566114270783`, replay `-0.003262956611427078`. Difference: absolute `4.336808689942018e-19`, relative `1.3291040017983206e-16`, **1 ULP**. The logged input features and selected action agree. A separate data-only check that regenerates initialization from its seed fails earlier with `ValueError: seed initialization mismatch`: two `W1` entries differ, maximum absolute difference `3.469446951953614e-18`. This is distinct from replaying the exact pinned starting weights.

### Difference magnitudes and behavioral consequences

| Archive compared with | Differing logged score/probability values | Max absolute | Max relative | Max ULP | Differing checkpoint + final-policy values | Categorical mismatches |
|---|---:|---:|---:|---:|---:|---:|
| Windows replay | 20,115 | `9.769962616701378e-15` | `1.0895797005851535e-12` | 7,040 | 2,283 | 0 |
| WSL replay | 16,966 | `7.105427357601002e-15` | `1.3769264556658587e-12` | 10,240 | 2,260 | 0 |

For checkpoint/final-policy values alone, maximum absolute difference was `1.7763568394002505e-15` (Windows) and `1.3322676295501878e-15` (WSL). Maximum relative differences were `7.539310385975708e-13` and `7.325170890130184e-13`. The largest ULP distances occur at small-magnitude values; they should not be read as large behavioral errors. Both replays had zero differences in features, actions, rewards, events, or state transitions. A separate Windows-vs-WSL comparison first differs at update 67 in a probability (`0.22056597148992993` vs `0.2205659714899299`); the action remains unchanged.

The archive does not contain per-update hidden activations, gradients, or updated weight arrays. The forensic helper computes these for the first two updates in both local environments; these local traces agree with each other, but cannot be compared with absent archived intermediates. Thus the earliest **archived observable** divergence is the record-0 score above; there is no evidence here locating the first differing internal multiply/add inside the original archived environment.

Field-by-field comparison boundary:

| Quantity | Archive vs replay | Windows vs WSL instrumented local trace |
|---|---|---|
| Initial weights | Pinned `start.json` weights are loaded exactly; seed-based regeneration is not exact (2 `W1` entries differ, max abs `3.469446951953614e-18`; the data-only verifier rejects it) | First two updates start from identical pinned values |
| Features | Exact across logged records | Exact inputs in paired trace capture |
| Hidden activations | Not present in archived evidence; historical numerical delta unavailable | Exact for the first two captured updates |
| Logits / scores | First difference at record 0, score component 2: 1 ULP; full score/probability maxima listed above | First local logged score/probability difference at update 67 is 1 ULP; action unchanged |
| Rewards | Exact across logged records | Same replay input and reward sequence |
| Gradients | Not present in archived evidence; historical gradient delta unavailable | Exact for first two captured updates |
| Updated weights | Serialized checkpoint differences begin at update 100; full-checkpoint/final difference counts and maxima listed above | Exact for first two captured updates |
| Actions / outcomes | Exact categorical agreement for 6,544-record journal: 0 categorical field mismatches | Same chosen actions in tested trace |

“Exact” here means equality of the compared serialized/derived values in these runs, not a guarantee across arbitrary hardware or seeds.

Serialization used UTF-8 JSON with sorted keys, compact separators, `ensure_ascii=False`, and `allow_nan=False`; JSONL records use LF. NumPy arrays serialize through `.tolist()` and Python's standard float JSON encoder. Initialization calls `np.random.seed(seed)`; a separate PCG64 `default_rng(seed+1)` provides action sampling. The exact initialization-seed failure shows that matching nominal versions alone did not reproduce every initial float on the Windows build.

Interpretation: cryptographic integrity passed; bitwise numerical replay failed; categorical behavioral replay passed in the tested finite journal. These are separate claims. Do not rewrite the archived hash chain or relax exact replay to turn its failure into a pass.

Reproduction/inspection commands:

```powershell
python forensics/compare_native_pilot.py <archive>\pilot <windows-replay>
python forensics/compare_native_pilot.py <archive>\pilot <wsl-replay>
python <archive-root>\data_only.py <archive-root>\pilot --start-anchor c403c554b08403441936105323d9f84074a26ae69087ccd5811bcad13db61fd3 --head d43d323d57a4ec71a9fafc901fd1b0d60ac2845066ec7ddcdc60d624992b2565
python <archive-root>\verify.py <archive-root>\pilot --start-anchor c403c554b08403441936105323d9f84074a26ae69087ccd5811bcad13db61fd3 --head d43d323d57a4ec71a9fafc901fd1b0d60ac2845066ec7ddcdc60d624992b2565
```

The last two commands are expected to retain the strict replay failure where the environment cannot match; the chain-only check above is the passing integrity check. Machine-readable comparisons and local intermediate traces are in [forensics/results_20261206](forensics/results_20261206/).

## 2. Ouroboros II: four Windows-only cells

The archived CSV SHA-256 is `d2c9f7483b8b850d791ff068b9668de54204ac780b1edac61b2a7fdb6a32d5fa`. A rerun under WSL Python 3.12.3 and another under WSL Python 3.13.5 both reproduce that exact hash. The Windows Python 3.12.10 output hash is `f9a142233567af08429d508d3c1a86b52854d5359b0b3a869466d8f35decdbb8`; four cells differ:

| CSV data row (0-based) / physical line | Scenario / mode / seed / period | Field | Archived | Windows | Absolute difference |
|---|---|---|---:|---:|---:|
| 1293 / 1295 | mixed / audit_adaptive / 47 / early | `prior_accuracy` | 0.9475 | 0.9450 | 0.0025 |
| 2061 / 2063 | mixed / audit_corrupt / 47 / early | `prior_accuracy` | 0.6025 | 0.6000 | 0.0025 |
| 4268 / 4270 | coordinated / audit_corrupt / 14 / final | `source_mse` | 0.07045938593220484 | 0.07045938593220485 | `1.3877787807814457e-17` |
| 5974 / 5976 | switch / audit_adaptive / 71 / late | `source_mse` | 0.07131843084858433 | 0.07131843084858434 | `1.3877787807814457e-17` |

Trace capture localized both accuracy differences to a tie at a probability represented as `0.49999999999999994` on one platform and `0.5` on the other. The code uses the special exact-equality branch at `p == .5`; for mixed seed 47 at `t=12`, the resulting forecast bit changes, costing one correct forecast in each aggregate cell. The downstream actual action choice stayed the same. The two `source_mse` changes arise after one-ULP-scale prior/posterior arithmetic differences and do not change forecast or action. WSL Python 3.12.3 and 3.13.5 intermediate traces match exactly. Evidence points to platform-dependent floating-point evaluation interacting with an exact tie branch, but does not isolate a single lower-level math-library instruction as the root cause.

The original synthetic conclusions remain supported for the tested task and conditions: the discrepancies are limited to two one-observation accuracy changes and two negligible `source_mse` deltas, with no action changes. This does not establish broad epistemic reliability outside this designed simulator.

Commands:

```powershell
python -X utf8 run.py
python forensics/ouro_ii_trace_capture.py --source <extracted-ouroboros-II> --output <new-trace.json>
```

The trace-capture command must be run separately in the target Python environments. Archived, Windows, WSL 3.12 and WSL 3.13 outputs and traces are retained under `forensics/results_20261206/`.

## 3. Information genealogy: actual 40-seed comparison

The new synthetic comparison used seeds **1200–1239** (40 seeds), 8 episodes per seed, 80 ticks per episode, 6 nodes, copy noise 0.08, correlation threshold 0.5, and a four-tick intervention horizon/threshold. The CSV and JSON outputs are retained in `forensics/results_20261206/`.

| Mode | Correlation heuristic: predicted pairs / precision / recall | Intervention method: predicted pairs / precision / recall / FPR |
|---|---|---|
| Independent corroboration | 30 / 0 / 0 | 0 / vacuous 1.0 / vacuous 1.0 / 0 |
| Shared hidden cause | 30 / 0 / 0 | 0 / vacuous 1.0 / vacuous 1.0 / 0 |
| Direct copy | 26.85 / 0.112541 / 1.0 | 3 / 1.0 / 1.0 / 0 |
| Delayed copy | 12 / 0 / 0 | 3 / 1.0 / 1.0 / 0 |
| Changing dependency, early | 27.5 / 0.110135 / 1.0 | 3 / 1.0 / 1.0 / 0 |
| Changing dependency, late | 26.55 / 0.113952 / 1.0 | 3 / 1.0 / 1.0 / 0 |

The intervention method's displayed perfect scores for the copy conditions reflect recovery of the simulator's known three ancestry links. In corroboration and hidden-cause conditions it predicts no links; precision and recall are therefore undefined mathematically, and the code reports 1.0 for both empty-set cases. Treat those as **vacuous**, not evidence of successful detection. Correlation predicts 30 links in both conditions and has zero true ancestry precision/recall. Critically, the current intervention changes stored claims but the model has no represented source node for the external corroborating source/hidden driver. It therefore cannot discriminate independent corroboration from a shared unobserved cause. This is a design limitation and negative result.

Reproduce:

```powershell
python experiments/epistemic_genealogy/experiment_genealogy_conditions.py --seeds 40 --seed-start 1200 --csv forensics/results_20261206/genealogy_conditions_seed1200_1239.csv --summary forensics/results_20261206/genealogy_conditions_seed1200_1239.json
python -m unittest discover -s experiments/epistemic_genealogy -p "test_*.py" -v
```

The earlier 100-seed synthetic genealogy result (seeds 804–903) remains recorded in the first-pass reproduction log. Neither genealogy experiment is evidence about information lineage in live Lonk conversation. Corrections needed before stronger claims: represent source identities and shared causes explicitly; independently randomize interventions on source availability/content, direct-copy channels, delayed channels, and changing dependencies; score edge direction and source attribution on held-out graph generators; and report empty-set precision/recall as undefined or with an explicit convention.

## 4. Native DynamicMF observer, matched worlds, and provenance chain

The integration remains opt-in shadow mode. `EpistemicRouteWordShadow` produces observations and suggestions, but does not feed its advice to action selection. The runtime comparison used the same saved world (`duo-save.json` SHA-256 `d4c71f2b1c990b7f70169b83f5c31703a732b40c035e8a42b75070220f689780`), Python and NumPy RNG seeds 271828, a local XEMBRA stub, and two ticks per arm. All writes went to disposable directories, not the user's save.

| Pair | Observer | Full world snapshots | Behavioral telemetry | Python RNG | NumPy RNG |
|---|---|---|---|---|---|
| Ordinary matched replay | off vs on | Exact across 4 ticks | Exact, 17 behavior records each | Exact | Exact |
| Forced cue/provenance replay | off vs on | Exact across 2 ticks | Exact | Exact | Exact |

The first cue-triggered attempt exposed a real bug: candidate scoring called the live `civ.price()`, registering an unseen `Probe Beacon` in the market. This could affect later market/talk behavior. The new regression test initially **failed** on that mutation. The fix scores against a shallow civilization copy with a private market mapping. After the fix, the matched cue replay again had identical world snapshots and RNG states. This is the failure-first evidence; the test was not weakened.

In the latest fresh two-tick cue replay, the harness injected a `route-word dax` cue, beacon, and source movement before the first native tick; it also forced the listener's later movement so the provenance link could be exercised. The emitted chain was:

1. `route_word_demonstration`: Jarvis source action observed; two candidate branches logged.
2. `route_word_epistemic`: Plink's prior confidence 0.50, posterior 0.60, status `investigate`, no suggested exit; `provenance_verified=true`, `semantic_truth_verified=false`.
3. `route_word_decision`: links by `observation_id` to the cue; actual exit was `The Unreasonable Clearing`, suggestion was null, so whether advice was followed is null.

The prior confidence changes reflect an observer-side estimate after one demonstration, not verified word meaning. The exit was harness-forced and the telemetry cannot establish that the message caused the route. The source identity/action and event linkage provide execution provenance; they do not certify semantic truth or causal influence. Repeated same-tick demonstrations in previous cue harnesses are not independent samples.

Regression commands:

```powershell
cd C:\Users\kiers\Downloads\dynamicmf
python -m unittest test_lonk_epistemic_shadow.py -v
python -m py_compile lonk_epistemic_shadow.py lonk_route_word_shadow.py test_lonk_epistemic_shadow.py
```

Current focused unit suite: **5 passed**. The earlier no-cue/on-off and cue/on-off matched runtime harnesses are in temporary execution directories named in the prior run log; the latest linked cue replay and both telemetry arms are preserved in this repository under `forensics/results_20261206/`. DynamicMF had extensive unrelated pre-existing dirty files. Review only the specifically listed integration files before using this in a clean branch; no commit or push was made.

## Preserved source fingerprints

Current DynamicMF files associated with this integration (SHA-256, measured after the decision-link addition):

| File | SHA-256 |
|---|---|
| `run_jarvis.py` | `c291398e47f28bf8db72b16b0e9c2ac212cdd9d51f062b8e382c9b66d91610d5` |
| `epistemic_gate.py` | `fd3147e110969b32a29eb9915263ba570a3d6b6c0ff237f45b10986d53913e67` |
| `lonk_epistemic_shadow.py` | `2840e62de59e81b8ffb54935ce4ba468929f1c446228f42d3e627cc659ec225e` |
| `lonk_route_word_shadow.py` | `d6ccaa98ff0dbdb9ebc0821bf33a8dd38799ba221fd7b231fe69883c41afefe4` |
| `test_lonk_epistemic_shadow.py` | `7d9cc4a829c3663627bec0243a6ecac82e814df2bd653f66c217b3a1dc285900` |

Forensics helper source fingerprints (SHA-256):

| File | SHA-256 |
|---|---|
| `forensics/verify_native_chain.py` | `16d55f6052f28173b12b55090135a6c5cf95249c4559c3c79e48c3ec64450ee9` |
| `forensics/compare_native_pilot.py` | `4d7518e3949d666dbd934b31c8c64b2998c00d0db18fc9b887d43daefdb9f64` |
| `forensics/native_pilot_first_update.py` | `188d31c3e752d88f80e35001ed45aff052b2f5942ec8c45433a7643c58bf42a5` |
| `forensics/ouro_ii_trace_capture.py` | `fac0ff8d311d7c0460cc7cebafb5f110a85a65c70a913274e0c57c0439c40243` |
| `experiments/epistemic_genealogy/experiment_genealogy_conditions.py` | `61a86afa30101a34f34c660a4d768c8fb11ad218ea9ddb75cd46898af2686dfe` |
| `experiments/epistemic_genealogy/experiment_intervention_genealogy.py` | `1d07fc61bb2eb0da2048d915e65c7b58699e0e2f67fdd174d82e934a9f147145` |

Output files under `forensics/results_20261206/` have a SHA-256 manifest. DynamicMF file changes are local and uncommitted.

## Corrections, limitations, next steps

1. Keep the original exact hash-chain and numerical verifiers unchanged. If bitwise replay is required, pin the full OS, Python, NumPy build, BLAS, thread settings and CPU/SIMD environment. Otherwise report numerical replay and behavioral replay separately; never silently substitute tolerance for exact checks.
2. Preserve the seed-initialization failure and native numerical divergence as failures. Archive hidden activations/gradients if future forensic comparison of internal update steps is required; the current native export cannot support that historical comparison.
3. Fix the Ouroboros II exact `p == 0.5` platform-sensitive tie handling in a **new** version only, with an explicitly defined deterministic tie policy and fresh fixtures. Do not change old results.
4. For genealogy, include explicit source and common-cause nodes plus interventions that independently manipulate them. Validate on held-out generators; distinguish undefined precision/recall from perfect scores.
5. For DynamicMF, add naturally occurring, non-forced cue trials and randomize message content while holding source action/world fixed, then hold message fixed while varying source action. Measure whether the subsequent listener action changes. Retain shadow-only mode until that causal test is complete.
6. Keep seed 804 unexecuted until its starting fingerprint has been independently retained. Current fingerprint: `1ac4dce0bfcb7a63706e741c63cb8c671a5e8f84ded07054bd6577813942f64b`.
7. Independent verification, external chronology, and live multi-agent causal provenance remain open.
