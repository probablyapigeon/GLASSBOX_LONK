import unittest
import random

from experiment_intervention_genealogy import (
    descendants,
    intervention_effects,
    run_trial,
)


class GenealogyTests(unittest.TestCase):
    def test_known_chain_has_directional_intervention_effects(self):
        parents = {0: None, 1: None, 2: None, 3: 0, 4: 3, 5: 1}
        effects = intervention_effects(random.Random(7), parents, 4096, 0.0)
        self.assertEqual(effects[(0, 4)], 1.0)
        self.assertEqual(effects[(3, 4)], 1.0)
        self.assertEqual(effects[(1, 4)], 0.0)
        self.assertEqual(effects[(0, 5)], 0.0)
        self.assertEqual(descendants(parents), {(0, 3), (0, 4), (3, 4), (1, 5)})

    def test_seeded_trial_is_reproducible(self):
        self.assertEqual(run_trial(804), run_trial(804))

    def test_intervention_beats_shuffled_provenance_control(self):
        trial = run_trial(804)
        self.assertGreater(trial.intervention_precision, trial.observational_precision)
        self.assertGreater(trial.intervention_precision, trial.placebo_false_positive_rate)


if __name__ == "__main__":
    unittest.main()
