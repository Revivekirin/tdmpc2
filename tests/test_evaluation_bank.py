"""Historical bank index verification without simulator dependencies."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.evaluation_bank import bank_index, bank_provenance, load_trajectory


class BankTests(unittest.TestCase):
    def test_hash_and_shape(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "trajectory.npz"
            np.savez(file, observations=np.zeros((3, 2)), actions=np.zeros((2, 1)))
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            record = dict(file=file.name, sha256=digest, seed=1, condition=dict(mode="nominal"))
            (root / "dataset_index.json").write_text(json.dumps([record]))
            (root / "manifest.json").write_text(json.dumps(
                dict(expected_checkpoint_sha256="nominal-fixture")))
            (root / "completion.json").write_text('{"status":"PASS"}')
            self.assertEqual(bank_index(root), [record])
            self.assertEqual(bank_provenance(root)["completion_status"], "PASS")
            self.assertEqual(load_trajectory(root, record)["observations"].shape, (3, 2))
            file.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                bank_index(root)


if __name__ == "__main__":
    unittest.main()
