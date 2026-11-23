import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
audit = importlib.import_module("24_label_audit")
forward = importlib.import_module("08_forward_validation")


class TestFollowupPipeline(unittest.TestCase):
    def test_preprocessor_handles_unseen_category_and_preserves_rows(self):
        train = pd.DataFrame({"Make": ["Toyota", "Ford", "Ford"], "Deductible": [300, 400, 700]})
        unseen = pd.DataFrame({"Make": ["Other"], "Deductible": [400]})
        preprocessor = forward.preprocess(train).fit(train)
        transformed = preprocessor.transform(unseen)
        self.assertEqual(transformed.shape, (1, 3))
        np.testing.assert_array_equal(transformed[0, 1:], [0, 0])
        self.assertNotIn("FraudFound", preprocessor.feature_names_in_)

    def test_audit_counts_reviewed_claims_by_accident_month(self):
        claims = pd.DataFrame({
            "Year": [1995, 1996, 1996], "Month": ["Feb", "Jan", "Jan"],
            "recorded_fraud": [1, 0, 1],
        }, index=[2, 5, 8])
        report = audit.monthly_audit(claims, [5])
        self.assertTrue(pd.isna(report.iloc[0]["locked_reviewed"]))
        self.assertEqual(report.iloc[1]["locked_reviewed"], 1)
        self.assertEqual(report.iloc[1]["recorded_fraud_rate"], 0.5)
