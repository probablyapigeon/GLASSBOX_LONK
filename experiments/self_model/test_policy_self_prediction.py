import unittest

import numpy as np

from experiment_policy_self_prediction import pure_python_action, trial
from lonk_policy import TinyNN


class PolicySelfPredictionTests(unittest.TestCase):
    def test_independent_forward_matches_numpy_argmax(self):
        np.random.seed(41)
        policy = TinyNN(output_size=6)
        saved = policy.to_dict()
        rng = np.random.default_rng(42)
        for _ in range(200):
            x = rng.normal(size=32)
            expected = int(np.argmax(policy.forward(x)[1]))
            self.assertEqual(pure_python_action(saved, x.tolist()), expected)

    def test_seeded_trial_repeats(self):
        self.assertEqual(trial(92000), trial(92000))

    def test_current_policy_readout_predicts_its_greedy_action(self):
        row = trial(92001)
        result = row["heldout_action_counts"]["current_self_readout"]
        self.assertEqual(result["correct"], row["heldout_n"])


if __name__ == "__main__":
    unittest.main()
