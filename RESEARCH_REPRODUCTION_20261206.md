# Research reproduction and runtime integration log — 2026-12-06

> **Forensic addendum:** See [FORENSIC_REPORT_20261206.md](FORENSIC_REPORT_20261206.md) for the later native-pilot replay comparison, four Ouroboros II cell-level differences, 40-seed genealogy comparison, and completed matched DynamicMF shadow-mode tests. That report supersedes the initial native and Ouroboros II interpretation below where details differ. This original run log is preserved as a record of the first pass; it has not been rewritten to hide earlier failures or conclusions.

This is a new run log. It does not replace or edit any archived result. The
archive ZIPs and their original checksums remain in `Codex_Lonk_Research_Handoff.zip`.

## Scope and labels

| Label | Meaning |
| --- | --- |
| Synthetic | Controlled generator or benchmark, not the live Lonk runtime |
| Native component | Repository component or test invoked locally |
| Historical replay | Archived trace replayed against its pinned source revision |
| Runtime smoke | Short startup/tick check in the DynamicMF launcher |
| Independent verification | Recomputed by a person or system outside the author-controlled package; not achieved by this run |

Environment: Windows 11, Python 3.12.10. Global NumPy was 2.5.4; the isolated
native evidence environment used NumPy 2.3.5. The native evidence archive was
produced under Linux x86_64, Python 3.13.5, NumPy 2.3.5, OpenBLAS 0.3.30.
Durations below are wall-clock timings from this machine and are not portable
performance claims.

## Archived package verification

The fetched handoff ZIP SHA-256 was
`080d1ea788a68ac523df35addadefa4d23903aa746605334af8c14b8fbac43db`.
All nine archive hashes matched `bundle/ARCHIVE_SHA256SUMS.txt`; the native
evidence package's 29 internal checksums also passed. The handoff's seed-804
fresh-start fingerprint was recomputed as
`1ac4dce0bfcb7a63706e741c63cb8c671a5e8f84ded07054bd6577813942f64b`.
It has **not** been independently retained by the owner, so that fresh
externally anchored run was deliberately not executed.

The archive source fingerprints from the included manifest are:

| Source archive | SHA-256 |
| --- | --- |
| `Glassbox_Lonk_Mas_Review.zip` | `0e0bc9e592973a587c008eb213037676b74666138a42626149071d28669ff00c` |
| `XEMBRA_Epistemic_Trust_Pilot.zip` | `e9f2eefe50094e05cb75970f781fb84d6178de9ab114df980b31fa130161b80c` |
| `XEMBRA_Autonomous_Trust.zip` | `8d8f022a6093b7378c47cb9ac50098a8bc35838679163cf5b2864b5d50cf9851` |
| `XEMBRA_Learned_Trust.zip` | `962c5e609e7d07798d165a325b23ba7111e984a4f1cf27e6d44eb71dc8519348` |
| `Glassbox_Lonk_Epistemic_Integration.zip` | `b000e49d506a5686f44efc5f4f1a1894d103a69366afab3243861a91c3e43342` |
| `Epistemic_Ouroboros_Test.zip` | `377cab5c4e8ff4df2143b621d989d2d1c3a0e4428c044ed407b3e1b9cf6f607f` |
| `Epistemic_Ouroboros_II.zip` | `6d2ca252fa280c65d084f3b3d2a5703cc433402b420f1449689a72b6904bc146` |
| `Epistemic_Ouroboros_III.zip` | `f739364183c88fc760dba247cfa69bd4f79af2a0e982cef0ca2d83a47e840bf5` |
| `Glassbox_Lonk_Native_Evidence_v1.zip` | `f60e7a0e75de099637ee9c328e8cc351402a4e444f65cc404de47b586bca60bc` |

## Reproduction results

All archive commands below were run on disposable extracted copies. Original
ZIPs and historical files were left unchanged.

| Experiment | Seeds | Result | Runtime | Reproduction status / caveat |
| --- | --- | --- | ---: | --- |
| Epistemic Trust Pilot | NumPy seed 20261206 | Exit 0; result CSV hash `29eaa6c0ae7e98d8bc1a18e1a60908999026863f17e12836f074211f6b666182` | 0.526 s | CSV byte-identical to archive |
| Trust invalidation | NumPy seed 20261207 | Exit 0; CSV hash `89c7418b4887bc32071af402661ca3523973cea9f12f6a47f8efc2b13dcca1ee` | 0.561 s | CSV byte-identical. Version-aware synthetic notice had 0 errors among 81,502 accepted cases; this is a supplied perfect notice, not an external verifier |
| Autonomous trust | `726000`–`726127` | Exit 0; results hash `d449bf80f87cf994d2fcf159ce8db5f0c577e8b2f83bdca1732d43cd5bf47db2` | 16.036 s | Result CSV byte-identical; timing CSV differs as expected for wall-clock data. Synthetic detector and retrospectively matched budget |
| Learned trust | `810000`–`810127` per scenario | Exit 0; results hash `4306684252bb21d4e670a3940567f7644407c3312c00684ee8ca9d4794a06159` | 3.161 s | CSV byte-identical; mixed performance and no held-out equal-budget tuning |
| Ouroboros I | `20261206` + seeds 0–63 | Exit 0; results hash `6152c3ea567df48bfe1353b813b7d294321d876a867fcaffdd625d1a1eb4c072` | 5.846 s | CSV byte-identical. Includes peer agreement on a wrong answer; causal structure remains prescribed by the synthetic task |
| Ouroboros II | `20261206` + seeds 0–127 | Windows/Python 3.12.10 rerun: 4 differing cells; WSL/Python 3.13.5 rerun: exact archived CSV SHA `d2c9f7483b8b850d791ff068b9668de54204ac780b1edac61b2a7fdb6a32d5fa` | 68.702 s Windows; WSL exact replay completed | Four Windows differences localized to two one-observation tie-break changes and two machine-epsilon `source_mse` changes. WSL/Python 3.12.3 and 3.13.5 traces match; Windows-vs-Linux floating evaluation remains the likely boundary, not yet isolated to a single runtime library |
| Ouroboros III | NumPy seed 20261206; 256 agents × 600 steps | Exit 0; results hash `4202ce2f89f5baeb02c2b598a16568d39476b78844306516953cd12624652580` | 3.744 s | Same 7,681 CSV rows; 168 numeric text cells differ, max absolute difference `1.11e-16`; summary agrees. Treat as numerically equivalent at displayed precision, not byte-identical |
| Route-word integration words | Python seeds 0–31 | Exit 0; results hash `074918e0dc967809c1dcc3a878718901750aebbaaf2dcd8cb785bff84834c7a1` | 0.125 s | Paired 1,024/1,024; shuffled 533/1,024; swapped associations 0/1,024, with all 1,024 choices flipped. Synthetic controlled benchmark |
| Route-word Bayesian probe | Python seeds 0–127 | Exit 0 | 0.232 s | Printed expected staged learning curve; no new independent evidence beyond supplied hypothesis space/noise model |
| Epistemic integration unit tests | Python seeds 0–63 in main suite | 8 passed | 0.044 s | Native component tests in the archive checkout |
| Epistemic integration main | Python seeds 0–63 | Exit 0; summary hash `8200b01d09ad4f23884d47291e05655155d1cfd145d28d0ce4374c22cb40f980` | 12.008 s | Summary agrees; CSV has four numeric cells differing by at most `1.78e-15` |

### Mas Boy / native evidence verification

The historical worktree is pinned at `99154d2401133ade155f1c076c595cd0d10547bc`.
`python -m unittest -v test_glassbox` passed (1 test). The supplied replay helper
verified 16 states / 80 conditions and deterministic repeated replay. This is
local replay of supplied artifacts, not independent attestation by Mas Boy.

The native evidence pilot was checked in three environments. Windows/Python
3.12.10 + NumPy 2.3.5 failed both data-only and full verification. The
initialized weights differed from the archived start by only `1.73e-18` (W1)
and `6.94e-18` (W2), but the verifier uses exact canonical hashes. WSL
Python 3.12.3 + NumPy 2.3.5 failed at training update 3 and the full verifier
failed. To match the archive's documented versions more closely, WSL Python
3.13.5 + NumPy 2.3.5 + OpenBLAS 0.3.30 was also tried; data-only verification
still failed at update 3 and full verification failed. The available NumPy
build reports a Haswell OpenBLAS configuration; the archive does not provide
enough build/runtime detail to attribute the mismatch more narrowly. No
tolerance was added to force a pass. This is a verified local reproduction
failure and leaves the provenance claim incomplete; it is not independent
attestation. The package's own negative pilot remains preserved.

## New synthetic genealogy probe

`experiments/epistemic_genealogy/experiment_intervention_genealogy.py` builds a
known one-parent DAG of claims. Independent roots share a hidden environmental
driver; descendants copy a parent with transmission noise. The experiment
compares an undirected observation-correlation heuristic with directional
randomized interventions and a shuffled-intervention-label negative control.

Run: `python -X utf8 experiments/epistemic_genealogy/experiment_intervention_genealogy.py --seeds 100 --seed-start 804`

Observed across seeds 804–903 (12 nodes/trial): mean observational precision
0.132 and recall 1.000; intervention precision 1.000, recall 1.000, and false
positive rate 0; shuffled-label placebo false positive rate 0.116. Three tests
passed, including a known-chain direction check and same-seed determinism.
Runtime for the 100-seed experiment was approximately 7.9 s.

Script SHA-256: `1d07fc61bb2eb0da2048d915e65c7b58699e0e2f67fdd174d82e934a9f147145`.
Saved per-seed CSV SHA-256:
`99f9de3c2167f022d6a62b3ba5649b8be81b0ebf31b0c929441b525cea90cc6d`.

This perfect intervention score is conditional on the simulator's assumptions:
known one-parent graph family, correct intervention mechanism, 8% transmission
noise, and threshold chosen in advance. The same generator creates data and
defines the causal mechanism. It validates that the analysis can recover
ancestry in this toy setting; it does not establish information genealogy in
ordinary Lonk play. Next: preregister thresholds, vary graph families and
noise, include hidden common causes and mistaken provenance metadata, and test
on held-out graph generators before attaching this method to runtime logs.

## Native DynamicMF shadow-mode adapter

In the already-dirty DynamicMF checkout, an opt-in epistemic observer was
added to `run_jarvis.py` and new `epistemic_gate.py`,
`lonk_epistemic_shadow.py`, and `test_lonk_epistemic_shadow.py` files. It logs
confidence/freshness/conflict and a narrow provenance record; it does not
change policy choices or movement. Three unit tests and `py_compile` passed.
A one-tick launcher smoke completed with a stub XEMBRA provider; no route-word
cue occurred in that tick, so it did not validate end-to-end provenance
capture. Matched long replay parity and live route-cue trials remain undone.

Source SHA-256 fingerprints at this run:

| File | SHA-256 |
| --- | --- |
| `run_jarvis.py` | `c291398e47f28bf8db72b16b0e9c2ac212cdd9d51f062b8e382c9b66d91610d5` |
| `epistemic_gate.py` | `fd3147e110969b32a29eb9915263ba570a3d6b6c0ff237f45b10986d53913e67` |
| `lonk_epistemic_shadow.py` | `4f9965f64b852e1fa72aa448b4b1729993dc638faa37818dcabccf689f5a46d2` |
| `test_lonk_epistemic_shadow.py` | `2a50f0315721d5e31d55da5ed918e082db7f83239fa6a129112f628159d9a4f5` |

DynamicMF already had unrelated dirty files and untracked work before this
integration. These additions are uncommitted and must be reviewed in that
checkout before any packaging. No GitHub push was made.

## Status

- Reproduced several archived synthetic/component experiments locally.
- Found and recorded one meaningful unresolved reproducibility discrepancy
  (Ouroboros II), plus machine-precision text drift elsewhere.
- Completed historical replay locally; external independent verification is
  still outstanding.
- Added an opt-in, non-actioning epistemic observer to DynamicMF; end-to-end
  live provenance validation is still outstanding.
- Added a new synthetic intervention genealogy probe; no live-agent genealogy
  finding is claimed.
- Fresh externally anchored seed 804 remains **not run** pending independent
  retention of its starting digest by the owner.
