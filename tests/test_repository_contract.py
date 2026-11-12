from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TestRepositoryContract(unittest.TestCase):

    def test_required_files_exist(self):
        required = [
            "README.md",
            "pyproject.toml",
            "uv.lock",
            "scripts/17_integrated_dashboard.py",
            "scripts/18_quality_gate.py",
            "docs/10_final_test_report.md",
        ]
        for filename in required:
            self.assertTrue(
                (ROOT / filename).is_file(),
                f"Missing required file: {filename}",
            )

    def test_readme_discloses_model_failure(self):
        readme = (ROOT / "README.md").read_text(
            encoding="utf-8"
        ).upper()
        self.assertIn("NOT DEPLOYABLE", readme)
        self.assertIn("1996", readme)
        self.assertIn("HYPOTHETICAL", readme)

    def test_private_artifacts_not_tracked(self):
        tracked = subprocess.check_output(
            ["git", "ls-files"],
            cwd=ROOT,
            text=True,
        ).splitlines()

        forbidden = [
            p for p in tracked
            if p.startswith(("data/raw/", "models/", ".venv/"))
            or p.endswith((".joblib", ".pkl"))
            or p == "mlflow.db"
            or p == "reports/10_locked_1996_predictions.csv"
        ]

        self.assertEqual(forbidden, [])


if __name__ == "__main__":
    unittest.main()
