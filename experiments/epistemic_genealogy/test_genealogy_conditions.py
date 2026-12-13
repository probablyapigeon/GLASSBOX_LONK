import unittest

from experiment_genealogy_conditions import run_trial


class GenealogyConditionTests(unittest.TestCase):
    def test_direct_and_delayed_copy_are_recovered_by_intervention(self):
        for scenario in ("direct_copy", "delayed_copy"):
            with self.subTest(scenario=scenario):
                result = run_trial(1200, scenario)[0]
                self.assertEqual(result.intervention_precision, 1.0)
                self.assertEqual(result.intervention_recall, 1.0)
                self.assertEqual(result.intervention_false_positive_rate, 0.0)

    def test_unlinked_correlated_claims_do_not_produce_agent_edges(self):
        for scenario in ("independent_corroboration", "shared_hidden_cause"):
            with self.subTest(scenario=scenario):
                result = run_trial(1200, scenario)[0]
                self.assertGreater(result.correlation_predicted_pairs, 0)
                self.assertEqual(result.correlation_precision, 0.0)
                self.assertEqual(result.intervention_predicted_pairs, 0)

    def test_changing_dependency_is_recovered_in_each_phase(self):
        result = run_trial(1200, "changing_dependency")
        self.assertEqual([row.phase for row in result], ["early", "late"])
        for row in result:
            self.assertEqual(row.intervention_precision, 1.0)
            self.assertEqual(row.intervention_recall, 1.0)
            self.assertEqual(row.intervention_false_positive_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
