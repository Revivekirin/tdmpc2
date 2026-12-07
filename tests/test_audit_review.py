"""Audit review preserves source bytes and does not promote missing metadata."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.audit_review import REQUIRED_AUDIT_FILES, review


class AuditReviewTests(unittest.TestCase):
    def test_copy_and_conservative_status(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "audit"
            source.mkdir()
            row = dict(checkpoint_id="fixture", run_id="run", method="dynamics_q",
                       checkpoint_format="adaptation_snapshot", static_status="UNVERIFIED",
                       load_status="NOT_RUN", issues=["NO_RECORDED_CHECKPOINT_HASH"],
                       logical_aliases=["run/snapshot.pt", "alias.pt"])
            for name in REQUIRED_AUDIT_FILES:
                (source / name).write_text("fixture\n")
            (source / "manifest.json").write_text('{"schema_version":1,"results_root":"/fixture"}')
            (source / "checkpoint_inventory.json").write_text(json.dumps([row]))
            (source / "issues.json").write_text("[]")
            output = root / "review"
            result = review(source, output)
            self.assertEqual(result["static_unverified"], 1)
            self.assertEqual(result["alias_paths"], 1)
            self.assertEqual(result["unverified_reasons"]["NO_RECORDED_CHECKPOINT_HASH"], 1)
            self.assertEqual((output / "inventory/checkpoint_inventory.json").read_bytes(),
                             (source / "checkpoint_inventory.json").read_bytes())
            updated = json.loads((output / "audit_review/updated_inventory.json").read_text())[0]
            self.assertEqual(updated["control_status"], "PENDING_LOAD")
            self.assertEqual(updated["provenance_status"], "UNVERIFIED")


if __name__ == "__main__":
    unittest.main()
