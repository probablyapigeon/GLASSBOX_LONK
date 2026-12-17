# Teaching under partial observability

This checkpoint contrasts direct access to a recipient's dictionary with a teacher that sees only public events. It follows the original Lonk dynamics audit into a functional route-choice benchmark. The experimental asker and teacher are overlays around existing DynamicMF route components, not features of stock DynamicMF.

- [Teaching and closed-loop report](TEACHING_REPORT.md)
- [Thermodynamics and observability audit](THERMODYNAMICS_SCOPE.md)
- [Recorded results](results/)

## Replay

Use the archived Windows DynamicMF source in `Downloads/dynamicmf` below the Windows user profile. These files were run with Windows Python 3.12.10 and, when the DynamicMF engine was loaded, NumPy 2.5.4. The runners verify source hashes before scoring and don't load or modify saves. The standalone fixture works with Python 3.10+ and no dependencies.

```powershell
python -B teacher_observation_fixture.py -v
python -B teacher_navigation_benchmark.py
python -B stage1_scripted_questions.py
python -B stage2_bayesian_asker.py
python -B closed_loop_feedback.py
```

The public repository does not bundle the pinned DynamicMF source files needed for the last four commands. A reader without that checkout can run the standalone fixture and inspect the recorded JSON, but cannot claim to have independently reproduced the DynamicMF-component runs. For this checkpoint the relevant SHA-256 values are asserted in the runners.

These files are read-only experiments using fresh in-memory agents or fixtures; they are not instructions to change the installed simulator. Seed-block counts and repeated route scores are intentionally reported separately.
