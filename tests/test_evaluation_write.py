"""Evaluation records are atomically published."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.evaluate_nsgym_checkpoints import write_json


class EvaluationWriteTests(unittest.TestCase):
    def test_atomic_success_and_invalid_value_preserves_prior_record(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "raw" / "job.json"
            write_json(path, dict(job_id="first"))
            self.assertEqual(json.loads(path.read_text())["job_id"], "first")
            with self.assertRaises(ValueError):
                write_json(path, dict(job_id="second", invalid=float("nan")))
            self.assertEqual(json.loads(path.read_text())["job_id"], "first")


if __name__ == "__main__":
    unittest.main()
