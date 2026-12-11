"""Call the repository's exact Q decoder and TD-target implementation."""
from __future__ import annotations


def inspect_critic(agent, z, action, next_z, reward, terminated, task=None):
    import torch
    import torch.nn.functional as F
    from common import math as tdmath
    with torch.no_grad():
        # One RNG state for each stochastic pair selection; the exact sampled
        # member IDs are not exposed by WorldModel.Q and are not invented here.
        logits = agent.model.Q(z, action, task, return_type="all")
        decoded = tdmath.two_hot_inv(logits, agent.cfg)
        probabilities = F.softmax(logits, dim=-1) if agent.cfg.num_bins > 1 else None
        planner_q = agent.model.Q(z, action, task, return_type="avg")
        target = agent._td_target(next_z, reward, terminated, task)
        return {"raw_logits": logits, "probabilities": probabilities,
                "ensemble_decoded": decoded, "ensemble_mean": decoded.mean(0),
                "ensemble_min": decoded.min(0).values,
                "planner_sampled_pair_mean": planner_q, "actual_td_target": target}


def target_decomposition(agent, next_z, reward, terminated, task=None):
    """Capture the sampled next action and target pair without changing RNG output."""
    import torch
    with torch.no_grad():
        state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if next_z.is_cuda else None
        action, _ = agent.model.pi(next_z, task)
        q = agent.model.Q(next_z, action, task, return_type="min", target=True)
        discount = agent.discount[task].unsqueeze(-1) if agent.cfg.multitask else agent.discount
        manual = reward + discount*(1-terminated)*q
        torch.set_rng_state(state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        actual = agent._td_target(next_z, reward, terminated, task)
        if not torch.allclose(manual, actual):
            raise AssertionError("TD target wrapper disagrees with repository")
        return {"sampled_next_action": action, "sampled_target_pair_min": q,
                "bootstrap_term": manual-reward, "actual_td_target": actual}
