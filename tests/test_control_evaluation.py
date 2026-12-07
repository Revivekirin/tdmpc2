"""Fake-environment control measurement without MuJoCo or PyTorch."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.control_evaluation import evaluate_episode


class Agent:
    def __init__(self):
        self.calls = []

    def act(self, observation, t0=False, eval_mode=False):
        self.calls.append((observation, t0, eval_mode))
        return 0


class Environment:
    def reset(self, seed):
        self.step_count = 0
        return seed, {}

    def step(self, action):
        self.step_count += 1
        return self.step_count, 2, False, self.step_count == 3, {"reward_run": 3, "reward_ctrl": -1}


class ControlEvaluationTests(unittest.TestCase):
    def test_episode_boundary_discount_and_components(self):
        agent = Agent()
        result = evaluate_episode(agent, Environment(), seed=7, horizon=10, discount=0.5)
        self.assertEqual(result["episode_return"], 6)
        self.assertEqual(result["discounted_return"], 3.5)
        self.assertEqual(result["episode_length"], 3)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["reward_components"], {"reward_run": 9, "reward_ctrl": -3})
        self.assertEqual(agent.calls[0], (7, True, True))
        self.assertEqual(agent.calls[1], (1, False, True))


if __name__ == "__main__":
    unittest.main()
