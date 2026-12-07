"""Synthetic strict checkpoint schema tests."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.checkpoint_load import (
    compare_model_states, model_state, resolved_model_state,
)


class CheckpointLoadTests(unittest.TestCase):
    def test_schema_and_frozen_module(self):
        reference = {"_encoder.weight": torch.ones(2), "_dynamics.weight": torch.zeros(2)}
        adapted = {"_encoder.weight": torch.ones(2), "_dynamics.weight": torch.ones(2)}
        result = compare_model_states(reference, adapted, ("_dynamics.",))
        self.assertTrue(result["compatible"])
        self.assertTrue(result["frozen_unchanged"])
        adapted["_encoder.weight"] = torch.zeros(2)
        self.assertFalse(compare_model_states(reference, adapted, ("_dynamics.",))["frozen_unchanged"])
        adapted["_encoder.weight"] = torch.zeros(3)
        self.assertFalse(compare_model_states(reference, adapted)["compatible"])

    def test_model_payload_required(self):
        with self.assertRaises(ValueError):
            model_state({"model": {"x": 1}})

    def test_adapter_only_predictor_overlay_is_strict(self):
        reference = {"_encoder.weight": torch.ones(2),
                     "_dynamics.0.weight": torch.zeros(2)}
        payload = {"adapter": {"predictor": {"0.weight": torch.ones(2)}}}
        resolved = resolved_model_state(payload, reference)
        torch.testing.assert_close(resolved["_dynamics.0.weight"], torch.ones(2))
        torch.testing.assert_close(resolved["_encoder.weight"], reference["_encoder.weight"])
        with self.assertRaises(ValueError):
            resolved_model_state(payload)
        with self.assertRaises(ValueError):
            resolved_model_state({"adapter": {"predictor": {"wrong": torch.ones(2)}}}, reference)


if __name__ == "__main__":
    unittest.main()
