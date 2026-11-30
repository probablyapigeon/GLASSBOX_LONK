# Glassbox Lonk

TL;DR ABSTRACT

Key Findings

• Causal Stopping & Wrong-Item Rejection (8/8 & 45/45): Decoupling LLM proposals (Qwen) from a lightweight policy network (Lonk) and deterministic world state (XC) eliminates post-pickup looping (8/8 stops vs. 0/8 for Qwen alone). Hiding the pickup signal restores looping, and adding a target-match signal solves wrong-item rejection across 45/45 trials.

• Internal Preference State Alters Choices (54 Switches): Across 20,000 matched DynamicMF decision rolls with identical neural weights, world states, and random draws, swapping only diverging internal preference ("will") tables caused 54 final-action switches (0.27%)—proving hidden preference state causally shifts behavior.

• Teacher-to-Learner Symbol Grounding (1,024/1,024 → 0/1,024 on Swap): A learner (Plink) resolved reference ambiguity across four competing route features from a teacher's (Jarvis) coined labels (1,024/1,024 on held-out forks vs. 555/1,024 shuffled). Swapping Plink’s two learned associations post-training flipped every single choice (0/1,024).

• Calibrated Bayesian Steering (64/64 Target Arrivals): Noisy demonstrations reliably shift belief probabilities (reaching 99.0% accuracy and a 0.007 Brier score after 16 examples) and allow a learned cue to override default partner-following behavior to steer an agent to a hidden target (64/64 vs. 0/64 with the opposite word).

Inspiration & Acknowledgements

The experimental design of Glassbox Lonk—testing intentional communication, wrong-item rejection, and whether an agent truly understands a symbol versus repeating a habit—is directly inspired by research in animal-computer interaction showing that parrots can use digital speech boards to communicate needs, express emotional states, and reject wrong items with clear agency (The Open University / Parrot Kindergarten study).
Special thanks to Dr. Jennifer Cunha, Ellie, and the entire Parrot Kindergarten flock for proving that non-human minds have a voice when given the right interface—and for inspiring how we build and test digital ones.
“Sometimes I've believed as many as six impossible things before breakfast.” — Lewis Carroll (and yes I know he was making fun of people like me but hey hek turns out we need classical euclidian and non-euclidian to work together. What a dialectic substrate we cohabitate.)

“May your heart be your guiding key.” — Kingdom Hearts

Stay curious. Stay creative. Stay kind.

I’ve having these thoughts lately, is any of this for real.... or not? I've been building Glassbox Lonk, a local-first agent architecture where I can inspect what an agent learned, swap that internal representation, and see which decisions flip—all without an LLM or external API calls. My Lonks run on their own small learning network, memory, and modeled affect. In my latest experiment, a scripted teacher (Jarvis) generates two made-up labels and demonstrates which route property each label refers to across four supplied features (path length, item value, or the presence of familiar/unfamiliar Lonks). To test whether a learner (Plink) can resolve a small-scale version of Quine’s (1960) reference ambiguity among those four features, Plink is evaluated on held-out forks where both sides and distractor features are balanced, receiving only the label: • 1,024 / 1,024 correct on held-out forks with original demonstrations • 555 / 1,024 (~54.2%) when labels were shuffled during training (for context, ~12% of fresh shuffled batches score ≥555/1,024 by chance) • 0 / 1,024 when I swapped Plink's two learned associations after training (every choice flipped) Following Wittgenstein’s (1953) view that meaning is grounded in behavioral coordination rather than static token matching, and Peirce’s (1903) triadic semiotics—where a sign’s reality is proven by its causal interpretant on a listener—that 0 / 1,024 post-training swap confirms the learned label-to-feature mapping causally guides Plink’s choice rather than acting as a passive byproduct. The Next Step (Where I need help): In that assay, I supplied the route features and the teaching procedure, and my swap test intervened on the internal mapping while holding the delivered label fixed. Next, I want to test whether two Lonks can spontaneously settle on a shared label during ordinary play when neither is assigned to teach—doing the complementary intervention by holding the mapping fixed and swapping the delivered message. As Kottur et al. (2017) and Lazaridou & Baroni (2020) highlight, agents in referential games frequently exploit shortcut biases or shared environmental priors (e.g., both agents simply favoring the shortest path and attaching arbitrary noise to it) rather than forming a genuine protocol. To isolate positive listening (Lowe et al., 2019)—proving the message actually carries information that changes the receiver's behavior—here is the control protocol I’m planning:

Ordinary play: Let two Lonks send and hear arbitrary labels with no dictionary and no assigned teacher.

Private-fact held-out forks: Freeze learning, hide a useful item down one fork so only the speaker sees it, and independently vary path length so default route preferences succeed only 50% of the time.

3-way causal message replay: Keep the listener’s internal state and random draw fixed, and replay the exact same tick delivering: (a) the original word, (b) a neutral token, or (c) the word the pair used for the opposite target.

Cross-pair translation & role reversal: Following Hu et al. (2020) and Graesser et al. (2019), test whether both Lonks can swap speaker/listener roles, and take two independently trained pairs with opposite mappings—showing they miscoordinate in cross-play, then restoring coordination by translating only the labels. What additional control or edge case would you test here? Specifically, is there any subtle way silent environmental alignment or timing/movement cues could still leak across that 3-way message replay? Everything is local, deterministic, and inspectable—you can replay a tick, swap one learned weight/table, and watch the behavior invert. • Code, results, and rerun command: GLASSBOX_LONK on GitHub (open source, free systems always)

References

• Graesser, L., Cho, K., & Kiela, D. (2019). Emergent Linguistic Phenomena in Multi-Agent Communication Games. EMNLP. (arXiv:1901.08706) • Hu, H., Lerer, A., Peysakhovich, A., & Foerster, J. (2020). "Other-Play" for Zero-Shot Coordination. ICML. (arXiv:2003.02979) • Kottur, S., Moura, J. M. F., Lee, S., & Batra, D. (2017). Natural Language Does Not Emerge "Naturally" in Multi-Agent Dialog. EMNLP, pp. 2962–2967. • Lazaridou, A., & Baroni, M. (2020). Emergent Multi-Agent Communication in the Deep Learning Era. (arXiv:2006.02419) • Lowe, R., Foerster, J., Boureau, Y.-L., Pineau, J., & Dauphin, Y. (2019). On the Pitfalls of Measuring Emergent Communication. AAMAS. (arXiv:1903.05168) • Peirce, C. S. (1903). Collected Papers of Charles Sanders Peirce, Vol. 2 ("Elements of Logic"). • Quine, W. V. O. (1960). Word and Object. MIT Press. • Wittgenstein, L. (1953). Philosophical Investigations. Blackwell.

— a pigeon, probablyGlassbox Lonk: Is Any of This for Real?

I've been having these thoughts lately, is any of this for real.... or not? I've been building Glassbox Lonk, a local-first agent architecture where I can inspect what an agent learned, swap that internal representation, and see which decisions flip, all without an LLM or external API calls. My Lonks run on their own small learning network, memory, and modeled affect.

In my latest experiment, a scripted teacher (Jarvis) generates two made-up labels and demonstrates which route property each label refers to across four supplied features (path length, item value, or the presence of familiar/unfamiliar Lonks). To test whether a learner (Plink) can resolve a small-scale version of Quine's (1960) reference ambiguity among those four features, Plink is evaluated on held-out forks where both sides and distractor features are balanced, receiving only the label:

1,024 / 1,024 correct on held-out forks with original demonstrations

555 / 1,024 (~54.2%) when labels were shuffled during training (for context, ~12% of fresh shuffled batches score ≥555/1,024 by chance)

0 / 1,024 when I swapped Plink's two learned associations after training (every choice flipped)

Following Wittgenstein's (1953) view that meaning is grounded in behavioral coordination rather than static token matching, and Peirce's (1903) triadic semiotics, where a sign's reality is proven by its causal interpretant on a listener, that 0/1,024 post-training swap confirms the learned label-to-feature mapping causally guides Plink's choice rather than acting as a passive byproduct.

This criterion is not unique to synthetic agents. When researchers credited a Goffin's cockatoo named Ellie with intentional communication through a tablet-based speech board, the evidence was behavioral: she persisted in requesting items that were withheld and rejected wrong substitutions, and her interaction patterns were statistically distinguished from simulated randomness (Cunha et al., 2024). The 0/1,024 post-training swap runs the same assay on a system where the sign-referent mapping is fully inspectable rather than inferred.

The Next Step (Where I need help)

In that assay, I supplied the route features and the teaching procedure, and my swap test intervened on the internal mapping while holding the delivered label fixed. Next, I want to test whether two Lonks can spontaneously settle on a shared label during ordinary play when neither is assigned to teach, doing the complementary intervention by holding the mapping fixed and swapping the delivered message.

As Kottur et al. (2017) and Lazaridou & Baroni (2020) highlight, agents in referential games frequently exploit shortcut biases or shared environmental priors (e.g., both agents simply favoring the shortest path and attaching arbitrary noise to it) rather than forming a genuine protocol. To isolate positive listening (Lowe et al., 2019), proving the message actually carries information that changes the receiver's behavior, here is the control protocol I'm planning:

Ordinary play: Let two Lonks send and hear arbitrary labels with no dictionary and no assigned teacher.

Private-fact held-out forks: Freeze learning, hide a useful item down one fork so only the speaker sees it, and independently vary path length so default route preferences succeed only 50% of the time. This is displacement in miniature: the message must carry information about a state the listener cannot observe, the same capacity probed when a symbol-using parrot located displaced representations of preferred foods (Cunha et al., 2024).

3-way causal message replay: Keep the listener's internal state and random draw fixed, and replay the exact same tick delivering: (a) the original word, (b) a neutral token, or (c) the word the pair used for the opposite target.

Cross-pair translation & role reversal: Following Hu et al. (2020) and Graesser et al. (2019), test whether both Lonks can swap speaker/listener roles, and take two independently trained pairs with opposite mappings, showing they miscoordinate in cross-play, then restoring coordination by translating only the labels.

What additional control or edge case would you test here? Specifically, is there any subtle way silent environmental alignment or timing/movement cues could still leak across that 3-way message replay? Everything is local, deterministic, and inspectable: you can replay a tick, swap one learned weight/table, and watch the behavior invert.

Code, results, and rerun command: GLASSBOX_LONK on GitHub (open source of course, free systems always)

References

Cunha, J., Renguette, C., Stella, L., & Mancini, C. (2024). Communication Functions in Speech Board Use by a Goffin's Cockatoo: Implications for Research and Design. Proceedings of the 11th International Conference on Animal-Computer Interaction (ACI '24), Glasgow, UK. ACM. https://doi.org/10.1145/3702336.3702338

Graesser, L., Cho, K., & Kiela, D. (2019). Emergent Linguistic Phenomena in Multi-Agent Communication Games. EMNLP. (arXiv:1901.08706)

Hu, H., Lerer, A., Peysakhovich, A., & Foerster, J. (2020). "Other-Play" for Zero-Shot Coordination. ICML. (arXiv:2003.02979)

Kottur, S., Moura, J. M. F., Lee, S., & Batra, D. (2017). Natural Language Does Not Emerge "Naturally" in Multi-Agent Dialog. EMNLP, pp. 2962–2967.

Lazaridou, A., & Baroni, M. (2020). Emergent Multi-Agent Communication in the Deep Learning Era. (arXiv:2006.02419)

Lowe, R., Foerster, J., Boureau, Y.-L., Pineau, J., & Dauphin, Y. (2019). On the Pitfalls of Measuring Emergent Communication. AAMAS. (arXiv:1903.05168)

Peirce, C. S. (1903). Collected Papers of Charles Sanders Peirce, Vol. 2 ("Elements of Logic").

Quine, W. V. O. (1960). Word and Object. MIT Press.

Wittgenstein, L. (1953). Philosophical Investigations. Blackwell.

— a pigeon, probably

A working prototype of an inspectable agent loop. Qwen proposes an action, a small trained Lonk network scores the moves, and an executable XC world applies the selected move. The Scope shows the proposal, policy scores, executed action, and outcome. The JSON trace also records the world state before and after the action.

![Matched replay: the trained policy stops with the pickup signal visible and takes the detour when the signal is hidden.](docs/pickup-replay.png)

## Run the demo

Clone the repo and run these commands from PowerShell with Python 3.10 or newer.

```powershell
git clone https://github.com/probablyapigeon/GLASSBOX_LONK.git
cd GLASSBOX_LONK
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 glassbox.py --scope
.\.venv\Scripts\python.exe -X utf8 -m unittest -v
```

The default run uses recorded Qwen proposals. It recomputes the Lonk scores from the saved weights and executes the XC transitions locally. Open `artifacts/scope.html` to view the run again, or `artifacts/trace.json` to inspect individual inputs and outcomes. The browser view refreshes while the trace is being written.

### Use local Qwen

Install and start Ollama, then run:

```powershell
ollama pull qwen3:4b-instruct
.\.venv\Scripts\python.exe -X utf8 glassbox.py --live --scope --output artifacts/live
```

This makes fresh local Qwen calls for the matched starting states. A particular model build can produce different proposals. The live option runs a controlled set of cases, with each before-pickup and after-pickup state reconstructed independently so every condition sees the same world. It does not run the DynamicMF society or use live duo saves.

## What we verified

With recorded proposals, Qwen alone and the frozen policy continued searching after pickup in all eight cases. The trained policy stopped in all eight. Hiding the pickup signal from that same network brought the continuing behavior back. An explicit XC stopping rule also stopped in all eight cases. The included test reproduces the saved action scores, actions, and XC outcomes.

The separate [wrong-item results](qwen_xc_wrong_item_results.json) record five training seeds and three item pairs. A policy that saw whether it held anything stopped even after receiving the wrong item. A policy that received a target-match signal continued after the wrong item and stopped after the right one in all 45 trials. An explicit target-match rule also solved those cases. The associated [XC fixture](qwen_xc_wrong_item.xc) records the reward conditions.

The Scope exposes the attached Lonk policy, the XC state, and the action handoff. Qwen's own activations and weights are outside this view. These experiments use small synthetic worlds. Cancellation, transfer to longer tasks, and changes to Qwen's model weights remain open.

### Learned preferences can change later choices

In a separate DynamicMF duo experiment, we took four pairs of Jarvis's learned `will` tables from 12-tick replays. One table in each pair came from a run with a 6.5-point spike in momentary anxiety. Its counterpart came from a control that shuffled the same anxiety-related reward changes across ticks. Jarvis chose the same action on every tick in these four replay pairs, while his learned preference tables diverged.

We then put each table into the same saved decision situation with the neural weights and world state held fixed. We gave both versions identical random draws and reran the engine's full action selection. Each table pair got 5,000 matched decision rolls.

| Measure | Count |
| --- | ---: |
| Matched decisions | 20,000 |
| Decisions where the engine consulted `will` | 6,968 |
| Different initial `will` draws | 76 |
| Different final actions | 54 (0.27%) |

All four table pairs produced at least one final-action switch. In this saved situation, swapping the learned preference table alone was enough to change some decisions. The effect was small and was measured with fresh random draws in one saved situation. The shuffled control reproduced the original action sequences, so those sequences provide no evidence of an anxiety-specific effect. This experiment used the DynamicMF engine. The bundled Qwen/XC demo above is a separate experiment.

### Route-word learning on new maps

A standalone DynamicMF experiment tests whether a learner can use examples to connect a novel word to a route property, then act on that association at an unfamiliar fork. In each of 32 runs, the training examples pair `dax` and `wug` with the shorter and longer routes. Their assignments are randomized across runs. Path length, item value, and the presence of familiar and unfamiliar Lonks are available as candidate features. The demonstrations determine which feature and direction are associated with each word.

On held-out forks, the room and item identifiers, path lengths, and unfamiliar Lonk identities differ from training. Both sides of the fork and the distractor features are balanced.

| Condition | Correct route choices |
| --- | ---: |
| Words paired with the demonstrations | 1,024 / 1,024 (100%) |
| Training words shuffled | 533 / 1,024 (52.1%) |
| Learned associations swapped after training | 0 / 1,024 (0%) |

Swapping only the two learned associations flipped all 1,024 choices. This shows that the learned associations guide route selection on these controlled maps. The experiment uses engineered route features and a standalone association learner. It runs separately from live Jarvis dialogue and the Qwen/XC demo.

Run from the repository root with Python 3.10 or newer. The experiment uses only the standard library.

```powershell
python -X utf8 experiments/route_words/experiment_route_words.py
```

### Teaching a coined route word to another learner

In this standalone teaching assay, a scripted Jarvis teacher generates two fresh labels per run and demonstrates which exit each label refers to. Across 32 runs, the teacher uses four route features: path length, item value, and the presence of familiar or unfamiliar Lonks. The Plink learner receives the labeled demonstrations. At test time it sees a new fork and a label, with no teacher demonstration on that fork.

| Condition | Correct route choices on held-out forks |
| --- | ---: |
| Labels paired with the teacher's demonstrations | 1,024 / 1,024 (100%) |
| Labels shuffled across demonstrations | 555 / 1,024 (54.2%) |
| Plink's learned associations swapped | 0 / 1,024 (0%) |

Swapping the two associations flipped every choice. The experiment shows that a learner can acquire a teacher's label convention through demonstration and use it on new maps. The teacher's demonstration procedure and the set of route features are supplied by the experiment. It uses standalone teacher and learner roles. Spontaneous label invention and teaching during ordinary live play remain open.

![Teaching results and the run-level shuffle distribution. The observed shuffled score of 555 is within the middle 95% range of 440 to 584.](docs/route-word-teaching-evidence.png)

**Why 54.2% is compatible with chance.** Each shuffled run learns one mapping and uses it on 32 test choices, so the 1,024 choices should be evaluated in groups of 32. In 100,000 simulated batches of the balanced label shuffle, with 32 runs per batch, **12,036 batches (12.0%)** reached or exceeded 555/1,024. Correct and reversed mappings each appeared in about **7.5%** of shuffled runs. The paired demonstrations still scored 1,024/1,024, and swapping the learned associations flipped every choice.

Run the [teaching experiment](experiments/route_words/experiment_route_word_teaching.py) from the repository root.

```powershell
python -X utf8 experiments/route_words/experiment_route_word_teaching.py
```

### Bayesian predictions for an unfamiliar route word

This standalone probe exposes the learner's probability for each candidate meaning before and after demonstrations. It starts with a uniform prior of 12.5% over eight meanings, corresponding to four route features and two directions per feature. In 128 runs, the generator showed the opposite route with 10% probability per demonstration. The learner uses that same known noise rate in its likelihood. At each stage, it predicts choices on 16 balanced held-out forks per run.

| Demonstrations seen | Held-out choice accuracy | Brier score |
| ---: | ---: | ---: |
| 0 | 50.0% | 0.250 |
| 1 | 66.4% | 0.202 |
| 2 | 71.9% | 0.175 |
| 4 | 84.0% | 0.111 |
| 8 | 93.7% | 0.040 |
| 16 | 99.0% | 0.007 |

Exact ties count as half a correct choice. Lower Brier scores indicate better probability predictions. In the printed example, the probability of the intended meaning, ?shorter route,? rose from 12.5% to 80% after four demonstrations. This gives us a way to track how evidence changes a belief and check whether that belief predicts choices on new maps. The hypothesis space and noise model are supplied by the experiment. The live Lonk policy uses its existing learning rules.

Run the [Bayesian experiment](experiments/route_words/experiment_route_word_bayes.py) from the repository root.

```powershell
python -X utf8 experiments/route_words/experiment_route_word_bayes.py
```

### Route-word beliefs in shadow mode

The [shadow module](experiments/route_words/lonk_route_word_shadow.py) observes a DynamicMF-style world. An explicit cue such as `route-word dax` can link a nearby Lonk's subsequent move at a two-exit fork to a Bayesian belief update. If the listener moves first, the module logs its predicted exit probabilities and the actual exit. It suggests an exit in the log after at least three demonstrations when that exit has at least 80% predicted probability. Beliefs are session-local.

In a controlled fixture, Jarvis took the left exit in 12 labeled demonstrations. When Plink later heard the cue and took the right exit, shadow mode suggested left in the log and Plink's move to the right completed. The check demonstrates that a learned prediction can disagree with the live move while leaving the move under the existing policy's control. Whether ordinary live play produces useful word associations remains open.

Run the controlled check from the repository root.

```powershell
python -X utf8 experiments/route_words/test_route_word_shadow.py
```

The live `--route-word-shadow` flag belongs to the DynamicMF launcher. This checkout includes the observer and its controlled fixture.

### A route word can steer Plink away from Jarvis

In this controlled DynamicMF replay, Jarvis stays at the same exit while the experiment independently varies the shorter route and the target destination. Both routes have visible markers of equal value. The target is private to the harness, which uses it to choose the correct or opposite learned cue. The experimental steering rule uses Plink's learned route-word probabilities when sufficiently confident. With silence or an unfamiliar word, it uses the saved partner-following decision. The assay scores arrival at the target room using the engine's movement function.

| Delivered cue | Target reached | Target reached when away from Jarvis |
| --- | ---: | ---: |
| Correct learned word | 64 / 64 | 32 / 32 |
| Opposite learned word | 0 / 64 | 0 / 32 |
| Silence | 32 / 64 | 0 / 32 |
| Unfamiliar word | 32 / 64 | 0 / 32 |

The correct word also succeeded on all 32 trials where the target was down the longer route. This tests the listener's use of a learned cue under controlled conditions. The harness supplies demonstrations and selects the cue, so spontaneous signaling during ordinary play remains open.

Run from the repository root with Python, NumPy, and a compatible DynamicMF checkout. The assay requires a local Jarvis/Plink duo save where Plink's partner-following rule targets Jarvis. The listed numbers were verified with the original experimental save. The save is loaded for each trial and changes are made in memory.

```powershell
python -X utf8 experiments/route_words/experiment_route_word_hidden_target.py --dynamicmf "C:/path/to/dynamicmf"
```

Pass `--save` to use a different duo save.

## Where the pieces came from

- [Lonk Qwen TECIDL](https://github.com/probablyapigeon/qwen_lonk_TECIDL) supplies the small actor–critic network extracted from DynamicMF.
- [Pigeon Kindergarten](https://github.com/probablyapigeon/pigeonkindergarten) supplies the bundled prototype XC runner and the experimental pattern of trained, frozen, and ablated conditions.
- [Psychophysical Oscilloscope Lonk](https://github.com/probablyapigeon/psychophysical_oscilloscope_lonk) inspired the browser Scope in this repo. This viewer displays the action trace and policy scores.
- [sybiosisxp](https://github.com/probablyapigeon/sybiosisxp), [XC interlingua tests](https://github.com/probablyapigeon/xc-interlingua-tests), and [Full Xembra](https://github.com/probablyapigeon/fullxembra) inform potential cancellation tests, replay comparisons, and trace presentation.

The Python modules and XC fixtures ship together in this checkout. The offline mode needs Python and NumPy. Live mode adds Ollama and the separately installed Qwen model.
