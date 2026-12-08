import importlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install the neural extra")
class TestMLP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.experiment = importlib.import_module("25_classical_mlp")
        cls.torch = cls.experiment.torch
        cls.torch.set_num_threads(1)

    def test_one_score_per_claim(self):
        model = self.experiment.network(3)
        for size in (1, 7):
            with self.subTest(size=size):
                scores = self.experiment.probability(model, self.torch.zeros(size, 3))
                self.assertEqual(scores.shape, (size,))
                self.assertTrue(np.all((scores >= 0) & (scores <= 1)))

    def test_fixed_seed_repeats_training(self):
        x = self.torch.arange(48, dtype=self.torch.float32).reshape(16, 3) / 48
        y = np.tile([0, 0, 0, 1], 4)
        args = (x, y, x, y, 42, "baseline")
        first, first_history = self.experiment.train_network(*args)
        second, second_history = self.experiment.train_network(*args)
        np.testing.assert_array_equal(self.experiment.probability(first, x),
                                      self.experiment.probability(second, x))
        self.assertEqual(first_history, second_history)
        self.assertEqual(sum(row["checkpoint"] for row in first_history), 1)

    def test_fresh_process_reloads_research_artifacts(self):
        experiment = self.experiment
        required = [experiment.ROOT / path for path in (
            "data/raw/carclaims.csv", "models/25_classical_research.joblib",
            "models/25_mlp_research.pt", "models/25_mlp_preprocessor.joblib",
        )]
        if not all(path.is_file() for path in required):
            self.skipTest("Run scripts/25_classical_mlp.py with the authorized claims CSV")
        expected = experiment.reload_scores()
        self.assertEqual(expected.shape, (2, 8))
        experiment.assert_fresh_reload(expected)
