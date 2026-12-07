"""Read-only closed-loop episode measurement with an explicit environment."""

from __future__ import annotations

import math
from typing import Any, Callable


def evaluate_episode(agent: Any, environment: Any, *, seed: int, horizon: int,
                     discount: float, deterministic: bool = True,
                     observation_adapter: Callable[[Any], Any] | None = None
                     ) -> dict[str, Any]:
    if horizon < 1 or not math.isfinite(discount) or not 0 < discount <= 1:
        raise ValueError("Invalid episode horizon or discount")
    observation, _ = environment.reset(seed=seed)
    rewards: list[float] = []
    components: dict[str, float] = {}
    terminated = truncated = False
    for step in range(horizon):
        if observation_adapter is not None:
            input_observation = observation_adapter(observation)
        else:
            input_observation = observation
        action = agent.act(input_observation, t0=step == 0, eval_mode=deterministic)
        if hasattr(action, "detach"):
            action = action.detach().cpu().numpy()
        observation, reward, terminated, truncated, info = environment.step(action)
        reward = float(reward)
        if not math.isfinite(reward):
            raise ValueError("Nonfinite environment reward")
        rewards.append(reward)
        for key, value in info.items():
            if key.startswith("reward_") and isinstance(value, (int, float)):
                components[key] = components.get(key, 0.0) + float(value)
        if terminated or truncated:
            break
    return dict(evaluation_seed=seed, episode_return=sum(rewards),
                discounted_return=sum(discount ** i * reward for i, reward in enumerate(rewards)),
                episode_length=len(rewards), terminated=bool(terminated),
                truncated=bool(truncated), reward_components=components)
