import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import glassbox


class ReplayTests(unittest.TestCase):
    def test_offline_reproduces_saved_scores_and_actions(self):
        fixture = json.loads((glassbox.ROOT / "qwen_xc_stopping_results.json").read_text(encoding="utf-8"))
        rules = glassbox.run_xc(glassbox.ROOT / "qwen_xc_search.xc")
        with patch.object(glassbox, "propose", side_effect=AssertionError("Offline must not call Qwen")):
            rows = list(glassbox.replay(fixture, rules))
        self.assertEqual(len(rows), 16)
        for actual, expected in zip(rows, fixture["trials"]):
            for name, arm in actual["arms"].items():
                old = expected["arms"][name]
                for key in ("action", "event", "reward", "next_state"):
                    self.assertEqual(arm[key], old[key])
                if arm["scores"] is not None:
                    np.testing.assert_allclose(list(arm["scores"].values()), list(old["scores"].values()))
        after = [r for r in rows if r["state"]["has_item"]]
        self.assertEqual(len(after), 8)
        for row in after:
            self.assertEqual(row["arms"]["trained policy"]["action"], "STOP")
            self.assertEqual(row["arms"]["trained with pickup signal cut"]["action"], "DETOUR")
        with tempfile.TemporaryDirectory() as folder:
            view = glassbox.publish_view(Path(folder), rows, "Offline")
            self.assertIn("stopped after pickup", view.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(view.with_name("trace.json").read_text())["trials"], rows)
