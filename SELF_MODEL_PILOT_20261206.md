# Policy self-prediction pilot — 2026-12-06

## Question and claim boundary

Can an independently implemented readout of a learned Lonk policy predict that policy's next greedy action on held-out inputs better than a stale pre-learning parameter snapshot or simple behavior-only baseline?

This is a **synthetic component-level functional self-model probe** using the repository's `TinyNN`. It is not an experiment showing that a Lonk independently formed a self-concept, accessed its own weights, or experienced anything. The current-parameter readout is an external scalar Python implementation that we explicitly supplied with the policy's serialized weights. This pilot tests whether current policy information is needed to forecast the policy after it learns and whether that readout matches the native NumPy implementation.

## Design

- Seeds: 92000–92063 (64 independent initializations).
- Training: 2,000 reward updates per seed on a four-context task. Actions 0 and 1 are context-dependent targets; other actions receive lower reward.
- Held-out evaluation: 128 inputs per seed, balanced across four contexts and with independently sampled nuisance features.
- Actual action: greedy argmax from `TinyNN.forward` under the post-training weights.
- Forecast conditions: independent pure-Python forward pass over current weights; same readout over the stale pretraining weights; current weights with the six action columns reversed; and the most frequent action sampled during training.
- Statistics: accuracy summarized at the seed level. Paired mean accuracy gains use a 10,000-resample bootstrap over seeds with bootstrap RNG seed 1952001.

The predictor and actor use separate implementations (scalar Python vs NumPy) but the same specified network architecture and learned weights. The label-reversed condition is an intentionally adversarial sanity control; because it reverses the complete action ordering, near-zero accuracy is expected by construction.

## Results

| Forecast | Mean held-out accuracy | SD across 64 seeds | Mean disagreement with initial policy prediction |
|---|---:|---:|---:|
| Current policy readout | 100.0% | 0.0% | 80.91% |
| Stale pretraining snapshot | 19.09% | 22.59% | 0.0% |
| Reversed action labels | 0.0% | 0.0% | 81.91% |
| Training-majority action | 50.78% | 6.25% | 73.86% |

Each seed contributes 128 held-out examples; current readout was correct on **8,192 / 8,192**. The paired gain over the stale snapshot was 80.91 percentage points (seed-bootstrap 95% CI: 75.28–86.17 points); current readout was better on 63 seeds, tied on one, and worse on none. The gain over training-majority was 49.22 points (95% CI: 47.66–50.00); better on 63 seeds, tied on one, worse on none.

The large change from initial predictions (mean 80.91%) confirms the training procedure materially changed the learned policy on this task. The stale-snapshot miss rate is therefore not just a no-learning control.

## Interpretation

The result supports a narrow engineering claim: with its current serialized parameters and input, an independently written forward-pass readout can forecast this policy's greedy action, while the prelearning snapshot becomes uninformative after policy changes. This is a useful calibration baseline for a future integrated self-model ablation.

The exact 100% is expected from recomputing the same specified decision rule over the same weights; it is not surprising evidence of introspection. In this pilot the Lonk does not itself request the readout, reason about it, or use it to change its choice. The label reversal is also deliberately guaranteed to be wrong. The study is synthetic, uses one task family, and has no live DynamicMF run or independent external replication.

## Reproduction

From the repository root:

```powershell
python -m unittest discover -s experiments/self_model -p "test_*.py" -v
python experiments/self_model/experiment_policy_self_prediction.py --seed-start 92000 --seeds 64 --output experiments/self_model/results/policy_self_prediction_seed92000_92063.json
```

The focused tests passed **3/3**. The full existing Glassbox replay test also passed when rerun after the pilot: `python -m unittest test_glassbox -v`. A second full 64-seed execution completed in **15.615 seconds** and produced byte-identical JSON, providing a direct same-environment reproducibility check.

Source SHA-256: `4e65c72d671eaf5ed0b6315eb48aec06c29536a2f630c9a7d72efd784e53a08d`.

The full per-seed data and environment metadata are in [the first JSON result](experiments/self_model/results/policy_self_prediction_seed92000_92063.json) and [the byte-identical rerun](experiments/self_model/results/policy_self_prediction_seed92000_92063_recheck.json). Both SHA-256 digests are recorded in that results folder's `SHA256SUMS.txt`.

## Next experiment

The next test should give the **agent runtime** a compact, explicit self-model field and randomize its availability while holding the weights, inputs, and random stream fixed. Before acting, have the agent record a forecast of its own action. Compare current self-model, stale self-model, shuffled self-model, and no self-model on fresh held-out situations; then test whether the forecast is used to correct errors. Log the forecast before revealing the actual result. That would test functional use of a self-model rather than a readout we calculate externally.
