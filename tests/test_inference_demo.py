import importlib
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
api = importlib.import_module("21_inference_demo")


class TestInferenceDemo(unittest.TestCase):
    def test_scoring_and_validation_requests_are_logged_with_unique_ids(self):
        logs = io.StringIO()
        version = "a" * 64
        with TestClient(api.app) as client, patch.object(api, "load_pipeline") as load:
            model = Mock(classes_=[0, 1])
            model.predict_proba.return_value = np.array([[0.75, 0.25]])
            load.return_value = (model, list(api.SYNTHETIC_CLAIM), version)
            with redirect_stdout(logs):
                scored = client.post("/demo/score", json=api.SYNTHETIC_CLAIM)
                rejected = client.post("/demo/score", json={})

        self.assertEqual(scored.status_code, 200)
        self.assertEqual(scored.json()["model_score"], 0.25)
        self.assertEqual(scored.json()["model_version"], version)
        self.assertEqual(scored.json()["training_year"], 1994)
        self.assertEqual(rejected.status_code, 422)
        model.predict_proba.assert_called_once()

        records = [json.loads(line) for line in logs.getvalue().splitlines()]
        self.assertEqual(len(records), 2)
        for record, response in zip(records, (scored, rejected)):
            self.assertEqual(record["route"], "/demo/score")
            self.assertEqual(record["status"], response.status_code)
            self.assertEqual(record["request_id"], response.headers["X-Request-ID"])
        self.assertNotEqual(records[0]["request_id"], records[1]["request_id"])
        self.assertEqual(records[0]["model_version"], version)
        self.assertIsNone(records[1]["model_version"])
