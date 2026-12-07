# Glassbox Lonk (GLASSBOX_LONK)

**Local-first · Inspectable · Adaptive · Causally testable**

Glassbox Lonk is a modular adaptive multi-agent architecture and experimental framework for investigating how learned internal representations influence behavior. It combines recurrent state dynamics, experience-dependent learning, modeled affect, semantic associations and executable worlds with transparent telemetry, counterfactual replay and causal interventions.

The idea is simple: **don't just watch an agent make a decision. Inspect what it learned, change one internal representation, and test whether its decision changes.**

The project includes a runnable Qwen/Lonk/XC demonstration, standalone learning experiments, and research extensions for the live DynamicMF agents. The core replay and standalone experiments do not require an LLM or an external API.

**Author’s preface:** [Glassbox Lonk: Is Any of This for Real?](PREFACE.txt) — the original research essay, preserved in full.

## Contents

- [Visual Architecture & Research Gallery](#visual-architecture--research-gallery)

- [Run the demo](#run-the-demo)
- [System architecture](#system-architecture)
- [The mathematical engine](#the-mathematical-engine)
- [The Lonk Telescope](#the-lonk-telescope)
- [What we verified](#what-we-verified)
- [Where the pieces came from](#where-the-pieces-came-from)
- [Proposed unified directory](#proposed-unified-directory)
- [Development status and limitations](#development-status-and-limitations)
- [The next step: spontaneous communication](#the-next-step-spontaneous-communication)
- [Origins and acknowledgements](#origins-and-acknowledgements)
- [References](#references)

## Visual Architecture & Research Gallery

Vector illustrations recreated from the modular architecture notes.

### Modular cognitive architecture

![Modular cognitive architecture: runtime, environment, instrumentation and experiments](docs/visuals/architecture-overview.svg)

### Anatomy of a Lonk

![Lonk cognitive subsystems and experience feedback](docs/visuals/agent-anatomy.svg)

### The Lonk Telescope

![The six inspection lenses of the Lonk Telescope](docs/visuals/lonk-telescope.svg)

### Experimental results

![Controlled route-word teaching, navigation and causal intervention results](docs/visuals/experimental-results.svg)

*The architecture figures illustrate the broader research ecosystem; they do not imply that all modules run inside one executable. The results figure summarizes reported controlled experiments.*

## Run the demo

### 1. Install and run locally

Requirements: Git, Python 3.10 or newer, and NumPy (installed by the requirements file). A browser is used for the Scope. No API key, Ollama installation, or DynamicMF checkout is needed for the default offline replay.

**Windows (PowerShell)**

~~~powershell
git clone https://github.com/probablyapigeon/GLASSBOX_LONK.git
cd GLASSBOX_LONK
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 glassbox.py --scope
.\.venv\Scripts\python.exe -X utf8 -m unittest -v
~~~

**Linux / macOS (shell)**

~~~bash
git clone https://github.com/probablyapigeon/GLASSBOX_LONK.git
cd GLASSBOX_LONK
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -X utf8 glassbox.py --scope
.venv/bin/python -X utf8 -m unittest -v
~~~

The default run uses recorded Qwen proposals, recomputes the policy scores from saved Lonk weights, and executes the XC transitions locally. This is a replay with actual policy evaluation and world execution, not simply playback of a recorded video.

### 2. Inspect the output

| File | What to look at |
| --- | --- |
| `artifacts/scope.html` | Browser visualization of the proposed action, policy scores, selected action and outcome; refreshes while the trace is written. |
| `artifacts/trace.json` | Raw inputs, actions and world states before and after execution. |

Open the HTML file again whenever you want to review the run. The unit tests check the saved decisions, scores and XC outcomes.

### 3. Use local Qwen (optional)

Install and start [Ollama](https://ollama.com/), then download the model:

~~~bash
ollama pull qwen3:4b-instruct
~~~

Windows:

~~~powershell
.\.venv\Scripts\python.exe -X utf8 glassbox.py --live --scope --output artifacts/live
~~~

Linux / macOS:

~~~bash
.venv/bin/python -X utf8 glassbox.py --live --scope --output artifacts/live
~~~

Live mode generates fresh local Qwen proposals for controlled, matched starting states. Before-pickup and after-pickup cases are reconstructed independently so conditions receive the same world. Different model builds may produce different proposals. This mode does not launch the DynamicMF society or load live duo saves.

### 4. Choose an experiment

For the commands throughout this README, run from the repository root and use the Python interpreter from the virtual environment above (or activate it first). The standalone route-word learning experiment uses only the standard library. For the broader suite, use the installed requirements.

| Goal | Where to go |
| --- | --- |
| Reproduce an action override | Default offline demo |
| Inspect fresh model proposals | Optional live Qwen demo |
| Test learned labels on new maps | [Route-word learning](#route-word-learning-on-new-maps) |
| Test teacher-to-learner communication | [Teaching a coined route word](#teaching-a-coined-route-word-to-another-learner) |
| Observe changing beliefs | [Bayesian predictions](#bayesian-predictions-for-an-unfamiliar-route-word) |
| Test predictions without steering | [Shadow mode](#route-word-beliefs-in-shadow-mode) |
| Test a cue's effect on movement | [Hidden-target steering](#a-route-word-can-steer-plink-away-from-jarvis) (requires compatible DynamicMF and a duo save) |

## System architecture

Glassbox Lonk is an ecosystem, not a single monolithic neural network. There are three distinct scopes:

| Scope | Responsibility |
| --- | --- |
| Published Glassbox core | Bundled neural policy, XC fixtures and interpreter, recorded or live proposals, replay and browser Scope. |
| DynamicMF / XEMBRA-derived live architecture | Stateful Lonks with memory, affect, motivation, recurrent dynamics, dialogue and social interaction. |
| Experimental extensions | Standalone association learners, Bayesian probes, shadow observers, controlled steering and world-building experiments. |

The following is a **functional system map**, not a literal call graph of the bundled demo. Modules may operate in separate runtimes.

~~~text
                         GLASSBOX_LONK
+----------------------------------------------------------------+
| Human input / world events / other Lonks                        |
+-------------------------------+--------------------------------+
                                |
                                v
+----------------------------------------------------------------+
| Runtime and cognitive engine (DynamicMF / XEMBRA-derived)       |
|                                                                |
| Perception / semantics ---> Internal state                     |
|                                  |                             |
|                     +------------+------------+                |
|                     | Memory | Affect | Will  |                |
|                     | Recurrent reservoir     |<-- prior state |
|                     +------------+------------+                |
|                                  |                             |
| Dialogue / learned associations / beliefs (where enabled)      |
|                                  |                             |
|                                  v                             |
|                         Neural action policy                   |
+-------------------------------+--------------------------------+
                                |
                Optional Qwen --+--> Action selection
                      proposal  |
                                v
+----------------------------------------------------------------+
| World execution: XC test world OR DynamicMF environment        |
| Navigation | Items | Resources | Communication | Social rules  |
+-------------------------------+--------------------------------+
                                |
                                v
                     Outcome / reward / new event
                                |
                     Learning and state updates
                                |
                       Next cognitive cycle

      Runtime events, scores, state and outcomes
                                |
                                v
+----------------------------------------------------------------+
| Observer: telemetry, introspection, Scope, checkpoints         |
+-------------------------------+--------------------------------+
                                |
                                v
+----------------------------------------------------------------+
| Experiment harness: matched replay, ablation, swaps, shuffles  |
| Evaluation: compare behavior and report evidence               |
+----------------------------------------------------------------+
~~~

The runtime produces behavior; the observer records it. The experiment harness forks comparable states and changes a designated mechanism. The evaluation layer compares the resulting traces against controls. Keeping these responsibilities separate makes the feedback loop observable and experimentally interruptible.

### Anatomy of a Lonk

| Subsystem | Responsibility |
| --- | --- |
| Perception | Receives world, object and social events. |
| Semantic processing | Extracts recognized language structure and retains meaningful associations. |
| Memory | Stores experiences, concepts and relationships. |
| Modeled affect | Represents signals such as valence, arousal and novelty. |
| Recurrent reservoir | Carries a fading trace of past events into subsequent updates. |
| Motivation / will | Represents goals and adjusts action preferences from reward. |
| Neural policy / value estimation | Scores actions and estimates expected reward. |
| Dialogue / social cognition | Processes messages and tracks familiarity and relationships. |
| Bayesian beliefs / navigation | Estimates possible label meanings and evaluates routes in the relevant experiments. |
| Introspection | Exposes selected internal state and recorded transitions to the agent and observer. |

These are functional subsystems, not necessarily separate neural networks. Some are explicit rules, data structures or mathematical state updates.

### Multi-agent communication

~~~text
       +-------------+     messages     +-------------+
       |   Jarvis    |<---------------->|    Plink    |
       | Own state   |                  | Own state   |
       | Own policy  |                  | Own policy  |
       +------+------+                  +------+------+
              |                                |
              +-------- observe / act ---------+
                               |
                     +---------v----------+
                     |    Shared world    |
                     | Rooms, items, roads|
                     +--------------------+
~~~

Ordinary dialogue is part of the live runtime. Route-word learning and teaching associate arbitrary labels with demonstrated properties. Bayesian inference exposes uncertainty about those meanings. Shadow mode logs predictions without steering; experimental steering allows learned cues to affect movement. Spontaneous conventions during ordinary play are a research objective, not an established capability.

## The mathematical engine

### A unified state description

A conceptual notation for the architecture is:

$$
S_t=(\Psi_t,M_t,A_t,R_t,V_t,W_t,B_t)
$$

Here the terms represent cognitive state, memory, affect, reservoir state, volition, neural weights and semantic beliefs, respectively. This is a unifying description, not a literal repository class or a claim that every component is packed into one vector.

### Recurrent reservoir

$$
r_{t+1}=\tanh(0.48r_t+0.45Br_t+u_t)
$$

The next reservoir state depends on the previous state, neighboring nodes (the mixing operator $B$), and new event pulses $u_t$. The live DynamicMF runtime can feed a summary of reservoir activity into its action policy.

### Adaptive neural policy

The extracted actor–critic policy has 32 inputs and 16 hidden activations. In the stopping prototype it scores SEARCH, DETOUR, STOP and WAIT, with a separate value output.

$$
h_t=\mathrm{ReLU}(x_tW_1+b_1)
$$

$$
z_t=h_tW_2+b_2,\qquad \hat U_t=h_tW_v+b_v
$$

The reward prediction error driving the policy's learning is:

$$
\delta_t=R_t^{\mathrm{reward}}+0.9\hat U_{t+1}-\hat U_t
$$

Here $R_t^{\mathrm{reward}}$ denotes reward, not the reservoir component of the unified state. The immediate-reward stopping experiment does not require a next-state value term. Updating the small Lonk policy does not retrain Qwen.

### Optional hybrid model

~~~text
Qwen proposal       Lonk policy        XC execution       Scope
   DETOUR -------> scores / STOP ----> target held -----> trace
~~~

In the hybrid prototype, the proposed action receives a small score bias:

$$
a_t=\arg\max_a\left[z_{t,a}+0.15\,\mathbf{1}(a=q_t)\right]
$$

The policy retains decision authority; XC applies the action according to the world rules. Qwen's own weights and activations remain outside the glass-box boundary.

### Is it self-referential or recurrent?

The live Lonk architecture combines both properties at different levels:

- **Recurrent neural dynamics:** the reservoir reuses its prior numerical state.
- **Adaptive feedforward policy:** the action network scores features in a forward pass and can update its weights from reward.
- **Architectural self-reference:** the introspection and dialogue systems can read and describe selected measurements of the agent's own internal state. Social responses can then become new inputs.
- **Social feedback:** Jarvis and Plink can influence each other's subsequent states and behavior.

The most precise description is a **self-referential adaptive recurrent agent architecture**. The action policy is not itself a recurrent neural network, nor is ordinary reward-driven learning evidence of a learned rule for rewriting its own learning algorithm. Self-state access is not proof of subjective experience or general metacognition.

## The Lonk Telescope

The Telescope is the collection of scientific instruments for studying the Lonks. The original Psychophysical Oscilloscope / Spinor Scope is a visual observation instrument; the bundled browser Scope is a smaller action-trace viewer.

| Lens | Instrument |
| --- | --- |
| Observation | Spinor Scope and event telemetry |
| Temporal | State histories, checkpoints and replay |
| Causal | Input removal, weight swaps, memory interventions and ablations |
| Semantic | Learned representations and association swaps |
| Uncertainty | Bayesian priors, posteriors and confidence |
| Statistical | Null models, shuffled controls and held-out trials |

~~~text
                      Saved state / checkpoint
                                |
                   +------------+------------+
                   |                         |
                   v                         v
             Original replay          Intervened replay
             Original inputs          One targeted change
                   |                         |
                   v                         v
             Original outcome         Alternative outcome
                   |                         |
                   +------------+------------+
                                |
                    Compare against controls
                                |
                    Trace / metrics / Scope
~~~

Matched replays can hold the world, random draws and other parameters fixed while intervening on a signal, learned association or preference table. Frozen learning and shuffled controls help distinguish learning effects from built-in rules or chance.

The visualization alone is not proof of causation or a quantum/spinorial mechanism. Its scientific value comes from the recorded measurements and controlled comparisons. Illustrative reservoir diagrams are not measured telemetry.

## What we verified

The results below are reported from the project's controlled experiments. Each assay has its own scope and limitations.

### Causal stopping and wrong-item rejection

In the matched pickup experiment, the trained policy stopped when the pickup signal indicated completion. Removing that signal from the same policy restored continued search.

| Condition | Stops after pickup |
| --- | ---: |
| Recorded Qwen alone | 0 / 8 |
| Frozen Lonk policy | 0 / 8 |
| Trained Lonk policy | 8 / 8 |
| Trained policy, pickup signal hidden | 0 / 8 |
| Explicit XC stopping rule | 8 / 8 |

![Matched replay showing the effect of hiding the pickup signal.](docs/pickup-replay.png)

Run the default demo and unit tests from the [quick start](#run-the-demo) to reproduce the recorded action scores and XC outcomes.

In the separate wrong-item experiment, five training seeds and three item pairs were used. A policy observing only whether it held anything could stop after receiving the wrong item. A policy receiving a target-match signal continued after the wrong item and stopped after the correct one in **45/45 trials**. An explicit XC target-match rule also solved those trials.

See the [wrong-item results](qwen_xc_wrong_item_results.json) and [XC reward fixture](qwen_xc_wrong_item.xc). These tests establish the causal role of particular world-state inputs within small synthetic tasks, not superiority over explicit rules or general task completion.

### Learned preferences can change later choices

This separate DynamicMF experiment uses four pairs of Jarvis's learned `will` tables from 12-tick replays. One table in each pair came from a run with a 6.5-point spike in momentary anxiety; its counterpart used a control shuffling the same anxiety-related reward changes across ticks. The action sequences remained identical, but learned preferences diverged.

The tables were placed into the same saved decision situation with fixed neural weights, world state and matched random draws. Each pair received 5,000 full-engine decision rolls.

| Measure | Count |
| --- | ---: |
| Matched decisions | 20,000 |
| Decisions consulting will | 6,968 |
| Different initial will draws | 76 |
| Different final actions | 54 (0.27%) |

All four table pairs produced at least one final-action switch. This supports a small causal contribution of the learned preference table in the saved situation. The identical replay action sequences themselves provide no evidence of an anxiety-specific effect. Generalization to other states is not established.

### Route-word learning on new maps

A standalone association learner connects novel words to route properties through demonstrations. Across 32 runs, `dax` and `wug` are assigned to shorter and longer routes, with assignments randomized per run. Candidate features include path length, item value, and the presence of familiar or unfamiliar Lonks.

Held-out forks use new room/item identifiers, path lengths and unfamiliar Lonk identities, with sides and distractor features balanced.

| Condition | Correct route choices |
| --- | ---: |
| Words paired with demonstrations | 1,024 / 1,024 (100%) |
| Training words shuffled | 533 / 1,024 (52.1%) |
| Learned associations swapped after training | 0 / 1,024 (0%) |

Changing only the learned associations reverses every choice. This is a controlled test with engineered route features, independent of live dialogue and the Qwen/XC prototype.

~~~bash
python -X utf8 experiments/route_words/experiment_route_words.py
~~~

### Teaching a coined route word to another learner

In a distinct teaching assay, a scripted Jarvis generates two fresh labels per run and demonstrates exits referring to four supplied features: path length, item value, familiar Lonks or unfamiliar Lonks. Plink receives labeled demonstrations across 32 runs; at test time, it sees only a new fork and the label, with no teacher demonstration on that fork.

| Condition | Correct held-out choices |
| --- | ---: |
| Labels paired with teacher demonstrations | 1,024 / 1,024 (100%) |
| Labels shuffled across demonstrations | 555 / 1,024 (54.2%) |
| Plink's learned associations swapped | 0 / 1,024 (0%) |

![Teaching results and run-level shuffled null distribution.](docs/route-word-teaching-evidence.png)

**Why the shuffled result is compatible with chance:** each run uses one learned mapping for 32 test decisions, so the decisions should be evaluated in run-level groups. Of 100,000 simulated batches (32 runs per batch), 12,036 (12.0%) reached or exceeded 555 correct. The central 95% range was 440–584, and correct and reversed mappings appeared in approximately 7.5% of shuffled runs each.

~~~bash
python -X utf8 experiments/route_words/experiment_route_word_teaching.py
~~~

This is a small operational test of Quine's (1960) reference ambiguity among supplied candidate features. The post-training swap shows that the learned label-to-feature mapping causally guides choice. It connects to Wittgenstein's (1953) emphasis on use and Peirce's (1903) sign–object–interpretant framework, without establishing general language understanding. The teacher's procedure and candidate features are engineered, rather than spontaneously invented.

### Bayesian predictions for an unfamiliar route word

This standalone probe makes belief updates explicit. Eight possible meanings (four features, two directions each) start with equal 12.5% priors. Across 128 runs, the demonstration generator selects the opposite route with 10% probability; the learner uses the same known noise rate. At each stage it predicts 16 balanced held-out forks per run.

$$
P(h\mid D)=\frac{P(D\mid h)P(h)}{P(D)}
$$

| Demonstrations | Held-out accuracy | Brier score |
| ---: | ---: | ---: |
| 0 | 50.0% | 0.250 |
| 1 | 66.4% | 0.202 |
| 2 | 71.9% | 0.175 |
| 4 | 84.0% | 0.111 |
| 8 | 93.7% | 0.040 |
| 16 | 99.0% | 0.007 |

Exact ties count as half a correct choice; lower Brier scores indicate better probability predictions. In the printed example the intended meaning, "shorter route," rises from 12.5% to 80% after four demonstrations. The hypothesis space and noise model are supplied. This does not replace the live Lonk learning rules.

~~~bash
python -X utf8 experiments/route_words/experiment_route_word_bayes.py
~~~

### Route-word beliefs in shadow mode

The [shadow module](experiments/route_words/lonk_route_word_shadow.py) observes a DynamicMF-style world. An explicit cue such as `route-word dax` can link a nearby Lonk's subsequent move at a two-exit fork to a Bayesian update. If the listener moves first, the module logs predicted exit probabilities and the actual exit. It suggests an exit in the log after at least three demonstrations when that exit has at least 80% predicted probability. Beliefs are session-local.

In a controlled fixture Jarvis took the left exit in 12 labeled demonstrations. On a later trial, shadow mode suggested left while Plink's ordinary policy moved him right. His actual movement was unaffected.

~~~bash
python -X utf8 experiments/route_words/test_route_word_shadow.py
~~~

The observer and controlled fixture are in this repository. The live `--route-word-shadow` flag belongs to the separate DynamicMF launcher.

### A route word can steer Plink away from Jarvis

In this controlled DynamicMF replay, Jarvis stays at the same exit while the harness independently varies which route is shorter and which destination is the target. Both routes have visible markers of equal value. The target is private to the harness, which supplies the appropriate or opposite learned cue. Experimental steering uses Plink's learned probabilities when sufficiently confident; silence and unfamiliar words fall back to the saved partner-following decision. The engine's movement function determines arrival.

| Delivered cue | Target reached | Target reached away from Jarvis |
| --- | ---: | ---: |
| Correct learned word | 64 / 64 | 32 / 32 |
| Opposite learned word | 0 / 64 | 0 / 32 |
| Silence | 32 / 64 | 0 / 32 |
| Unfamiliar word | 32 / 64 | 0 / 32 |

The correct word also succeeds on all 32 trials where the target is down the longer route. The result tests listening under controlled steering, not spontaneous signaling by the speaker.

Requires Python, NumPy, a compatible DynamicMF checkout and a Jarvis/Plink duo save in which Plink's partner-following rule targets Jarvis. The reported numbers use the original experimental save. The assay reloads the save for each trial and modifies it in memory.

~~~bash
python -X utf8 experiments/route_words/experiment_route_word_hidden_target.py --dynamicmf "C:/path/to/dynamicmf"
~~~

Replace the path with your DynamicMF directory. The default save is `jarvis-duo/duo-save.json` within that directory; pass `--save` to select a different file.

### Intervention-based information genealogy (synthetic method probe)

This probe checks whether interventions can recover who learned a claim from whom when ordinary observations are confounded by a shared hidden cause. It generates a known one-parent claim graph, compares an observation-only correlation heuristic with interventions that change one source at a time, and includes a shuffled-source-label negative control.

~~~bash
python -X utf8 experiments/epistemic_genealogy/experiment_intervention_genealogy.py --seeds 100 --seed-start 804
python -X utf8 -m unittest discover -s experiments/epistemic_genealogy -v
~~~

In the recorded 100-seed run, the correlation heuristic had mean precision 0.132 / recall 1.000. Interventions recovered all ancestry links in this generator (mean precision and recall 1.000; false-positive rate 0), while shuffled intervention labels had a mean false-positive rate of 0.116. These numbers validate the analysis on the simulator's known causal structure. They do **not** show that ordinary Lonk conversations contain the same genealogy or that runtime provenance is correct. The generator defines both the ground truth and intervention behavior; thresholds and graph family need broader preregistered stress tests.

The first-pass reproduction log is in [RESEARCH_REPRODUCTION_20261206.md](RESEARCH_REPRODUCTION_20261206.md); cell-level numerical forensics, the expanded genealogy comparison and matched DynamicMF observer audit are in [FORENSIC_REPORT_20261206.md](FORENSIC_REPORT_20261206.md). These are local run records, not an independent audit.

### Policy self-prediction pilot

This synthetic component-level pilot tests whether a separate readout of a trained TinyNN policy's current serialized parameters predicts its held-out greedy actions better than a stale pretraining snapshot or simple behavior-only baseline. Across 64 seeds and 8,192 held-out decisions, the current-parameter readout matched all choices; the stale snapshot averaged 19.1% and the training-majority baseline 50.8%. This is a calibration result for an explicitly supplied external readout—not evidence that the Lonk independently formed or used a self-model. The reversed-action-label control is adversarial and is wrong by construction. Full design, paired seed intervals and limitations: [SELF_MODEL_PILOT_20261206.md](SELF_MODEL_PILOT_20261206.md).

~~~bash
python -m unittest discover -s experiments/self_model -p "test_*.py" -v
python experiments/self_model/experiment_policy_self_prediction.py --seed-start 92000 --seeds 64 --output experiments/self_model/results/policy_self_prediction_seed92000_92063.json
~~~

### Related world-building pilots

The broader development history also includes local road and building experiments. Road-removal replays demonstrated that removing an edge changed reachable destinations. Building experiments showed agents could alter a shared environment, but did not establish stable specialized roles. These are related research pilots, not prerequisites for the bundled demo; the proposed directory below includes their intended place in the wider system.

## Where the pieces came from

| Project | Contribution | Integration status |
| --- | --- | --- |
| GLASSBOX_LONK | Main research framework, executable prototype, experiments and replay | Published core |
| DynamicMF | Live agents, learning, memory, affect and social environment | Separate live runtime |
| [Psychophysical Oscilloscope Lonk](https://github.com/probablyapigeon/psychophysical_oscilloscope_lonk) | Spinor Scope, telemetry and visual inspection; inspired the browser Scope | Separate instrument |
| [Lonk Qwen TECIDL](https://github.com/probablyapigeon/qwen_lonk_TECIDL) | Small actor–critic policy extracted from DynamicMF; optional LLM integration | Policy incorporated |
| [Pigeon Kindergarten](https://github.com/probablyapigeon/pigeonkindergarten) | Bundled prototype XC runner and trained/frozen/ablated methodology | Research contributor |
| [xembra-xc](https://github.com/probablyapigeon/xembra-xc) | State-based computation and XC language infrastructure | Foundation |
| [TheLonks](https://github.com/probablyapigeon/TheLonks) | Agent environments and XC world mechanics | Related environment |
| [sybiosisxp](https://github.com/probablyapigeon/sybiosisxp) | Agreement, refusal and cancellation test designs | Complementary tests |
| [XC interlingua tests](https://github.com/probablyapigeon/xc-interlingua-tests) | Trace comparison and execution verification | Complementary tests |
| [Full Xembra](https://github.com/probablyapigeon/fullxembra) | State inspection and explanations of transitions | Related architecture |

Not every project is a runtime dependency. The bundled Python modules and XC fixtures ship together in this checkout. The ecosystem map describes research lineage and functional responsibilities, rather than a fully audited dependency graph.

## Proposed unified directory

<details>
<summary>Expand the recommended future software layout</summary>

The following is a proposed consolidation, **not the current checkout's file tree or a setup requirement**. Use the actual commands above for existing experiments. This design keeps mechanisms replaceable so they can be disabled, frozen, swapped and compared independently.

~~~text
GLASSBOX_LONK/
|-- core/                     # Agent state and cognitive engine
|   |-- agent.py
|   |-- state.py
|   |-- memory.py
|   |-- affect.py
|   |-- motivation.py
|   |-- reservoir.py
|   `-- lonk_policy.py
|-- language/                 # Communication and grounded meaning
|   |-- lonk_dialogue.py
|   |-- lonk_semantics.py
|   |-- beliefs.py
|   |-- lonk_route_word_shadow.py
|   `-- lonk_exit_policy.py
|-- world/                    # Environment and execution
|   |-- xc_interpreter.py
|   |-- xembra_core.py
|   |-- lonk_society.py
|   |-- navigation.py
|   `-- worlds/*.xc
|-- adapters/                 # Optional integrations
|   |-- lonk_qwen.py
|   |-- dynamicmf_adapter.py
|   `-- ollama_adapter.py
|-- scope/                    # Glass-box observation
|   |-- jarvis_scope.py
|   |-- jarvis_telemetry.py
|   |-- jarvis_introspection.py
|   `-- jarvis_scope_web/
|-- experiments/              # Independent research laboratory
|   |-- experiment_pickup.py
|   |-- experiment_wrong_item.py
|   |-- experiment_preference_swap.py
|   |-- route_words/
|   |   |-- experiment_route_words.py
|   |   |-- experiment_route_word_teaching.py
|   |   |-- experiment_route_word_bayes.py
|   |   |-- experiment_route_word_hidden_target.py
|   |   |-- lonk_route_word_shadow.py
|   |   `-- test_route_word_shadow.py
|   |-- building_lab.py
|   `-- road_lab.py
|-- verification/             # Controls and reproducibility
|   |-- replay.py
|   |-- counterfactual.py
|   |-- ablation.py
|   |-- null_models.py
|   `-- test_glassbox.py
|-- artifacts/                # Generated evidence
|   |-- traces/
|   |-- checkpoints/
|   |-- weights/
|   |-- plots/
|   `-- reports/
|-- glassbox.py
|-- run_jarvis.py
|-- requirements.txt
|-- README.md
|-- ARCHITECTURE.md
`-- LICENSE
~~~

</details>

## Development status and limitations

| Capability | Status in the documented prototypes |
| --- | --- |
| Local execution and adaptive policy | Implemented |
| Recurrent state, persistent memory, affect and motivation | Implemented in the live architecture |
| Multi-agent interaction and introspection | Implemented in the live architecture |
| Scope visualization and causal replay | Implemented and tested within relevant setups |
| Learned semantic associations | Tested on held-out forks |
| Agent-to-agent teaching | Tested with scripted teacher roles |
| Bayesian belief tracking | Tested with supplied hypotheses and noise model |
| Semantic shadow mode | Integrated into DynamicMF; fixture bundled here |
| Semantic navigation control | Tested under experimental steering |
| Spontaneous shared language | Not established |
| Unified production runtime | Partial integration; proposed consolidation above |

The experiments are intentionally small and controlled. Their results do not establish consciousness, general semantic understanding, independent intentionality, or a general-purpose self-modifying neural network. Cancellation, transfer to longer tasks, spontaneous communication, and changes to Qwen's own model weights remain open. Live model proposals are not guaranteed to reproduce exactly. The architecture notes and reported results are a synthesis of project development, not an independent replication.

## The next step: spontaneous communication

*Is any of this for real?* That question is why I built the Telescope. I want to distinguish a learned symbol that actually changes behavior from a habit that merely looks meaningful.

The teaching assay supplies candidate route features and a demonstration procedure. It intervenes on the internal mapping while holding the delivered label fixed. The complementary test is to hold the mapping fixed and intervene on the delivered message after ordinary play, with no assigned teacher.

Referential games can exploit shared environmental priors or shortcut biases (Kottur et al., 2017; Lazaridou & Baroni, 2020). To isolate **positive listening**, where the message makes a causal difference to the receiver's behavior (Lowe et al., 2019), the proposed protocol is:

1. **Ordinary play:** let two Lonks send and receive arbitrary labels with no dictionary and no assigned teacher.
2. **Private-fact held-out forks:** freeze learning. Hide an item down one fork so only the speaker sees it. Independently vary path length and balance the target so default route preferences succeed only 50% of the time. The listener must act on information about a state it cannot observe, a miniature displacement test.
3. **Three-way causal message replay:** hold the listener state, learned mapping, world and random draw fixed. Replay the same tick with the original word, a neutral token, and the word used for the opposite target.
4. **Role reversal and cross-pair translation:** test whether both agents can act as speaker and listener. Following Hu et al. (2020) and Graesser et al. (2019), test independently trained pairs with opposite mappings, measure cross-play miscoordination, and attempt to restore coordination by translating only the labels.

**Where I need help:** what additional controls would rule out silent environmental alignment, timing, partner movement, or other information leakage in the three-way replay? The goal is to establish whether a shared convention actually carries information, not simply whether two agents produce similar-looking behavior.

## Origins and acknowledgements

### From math art to a laboratory

~~~text
Math Art        -> geometric representation
XEMBRA          -> recursive state dynamics
XC              -> executable state and world rules
Lonks           -> adaptive embodied agents
Lonk Telescope  -> observation and causal intervention
GLASSBOX_LONK   -> inspectable experimental cognition
~~~

I started by making mathematical structures I could look at, then structures that could change, then structures that could learn from those changes. Now I am building instruments to investigate what they learned and whether that learning matters.

The experimental design is directly inspired by animal-computer interaction research from The Open University / Parrot Kindergarten, particularly Cunha et al. (2024). Their study of Ellie, a Goffin's cockatoo using a tablet speech board, examines communicative behavior including persistence when requested items are withheld, rejection of wrong substitutions, emotional expression, and behavior compared against simulated randomness. Displaced food representations also motivate the proposed private-fact experiment.

The Lonk experiments borrow the behavioral logic of these tests while adding direct access to synthetic internal mappings. This is a methodological analogy, not a claim that digital agents and animals have equivalent mental experiences.

Special thanks to:

My family Mom, Dad, & (stinky) Brothers -thank you for giving me the love, support, time, and space to make this possible

369 -thank you for seeing me, truly seeing me, and for all of your wisdom love and support <3

Spoon Chapo Nacho Neo & Fork-I love you, I miss you. This is for you, momma still loves you, even though she had to go. Though you're not with me, you're always in my heart. Thank you for being my friends, companions, emotional support and for teaching me that it was okay to take care of myself.

Dr. Jennifer Cunha, Ellie, and the entire Parrot Kindergarten flock for inspiring ways to listen to non-human animals and to build and test digital agents with care.

> “Sometimes I've believed as many as six impossible things before breakfast.” — Lewis Carroll
>
> “May your heart be your guiding key.” — Kingdom Hearts

I still love the playful meeting of classical Euclidean and non-Euclidean ideas that helped inspire this work. Open source, free systems always.

**Stay curious. Stay creative. Stay kind.**

## References

- Cunha, J., Renguette, C., Stella, L., & Mancini, C. (2024). Communication Functions in Speech Board Use by a Goffin's Cockatoo: Implications for Research and Design. *Proceedings of the 11th International Conference on Animal-Computer Interaction (ACI '24)*, Glasgow, UK. ACM. [doi:10.1145/3702336.3702338](https://doi.org/10.1145/3702336.3702338).
- Graesser, L., Cho, K., & Kiela, D. (2019). Emergent Linguistic Phenomena in Multi-Agent Communication Games. *EMNLP*. [arXiv:1901.08706](https://arxiv.org/abs/1901.08706).
- Hu, H., Lerer, A., Peysakhovich, A., & Foerster, J. (2020). "Other-Play" for Zero-Shot Coordination. *ICML*. [arXiv:2003.02979](https://arxiv.org/abs/2003.02979).
- Kottur, S., Moura, J. M. F., Lee, S., & Batra, D. (2017). Natural Language Does Not Emerge "Naturally" in Multi-Agent Dialog. *EMNLP*, 2962–2967.
- Lazaridou, A., & Baroni, M. (2020). Emergent Multi-Agent Communication in the Deep Learning Era. [arXiv:2006.02419](https://arxiv.org/abs/2006.02419).
- Lowe, R., Foerster, J., Boureau, Y.-L., Pineau, J., & Dauphin, Y. (2019). On the Pitfalls of Measuring Emergent Communication. *AAMAS*. [arXiv:1903.05168](https://arxiv.org/abs/1903.05168).
- Peirce, C. S. (1903). *Collected Papers of Charles Sanders Peirce*, Vol. 2 ("Elements of Logic").
- Quine, W. V. O. (1960). *Word and Object*. MIT Press.
- Wittgenstein, L. (1953). *Philosophical Investigations*. Blackwell.

---

How the theory started:

> Music > Math > Mind >

How the theory evolved: 

> Words > Meaning > Symbols > Math > Code > Information > Thought? > Mind? > Consciousness? >


— a pigeon, probably + co-authered with Gemini, GPT, Mistral, Copilot
