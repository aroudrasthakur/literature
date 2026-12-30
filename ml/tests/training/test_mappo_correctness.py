from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch
from literature_ai.contracts.seats import SEAT_IDS, team_of
from literature_ai.training.advantages import compute_rollout_advantages
from literature_ai.training.config import build_optimizer
from literature_ai.training.mappo import recompute_record_outputs
from literature_ai.training.runner import _optimize_buffer, _verify_behavior_probabilities
from tests.training.rl_helpers import DEVICES, play

FORBIDDEN = {
    "hands",
    "trueOwners",
    "seed",
    "masterSeed",
    "nowMs",
    "critic",
    "randomWords",
    "gameId",
}


@pytest.fixture(scope="module", params=DEVICES)
def finished(request):
    """A whole game, played by the policy with itself."""
    return play(device=request.param, seed=3, decisions=2000)


def keys_of(value) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(*(keys_of(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(keys_of(item) for item in value))
    return set()


def optimize(policy, buffer, config):
    actor = build_optimizer(policy.actor.parameters(), config)
    critic = build_optimizer(policy.critic.parameters(), config)
    return _optimize_buffer(policy, buffer, config, actor, critic, torch.device(config.device))


def test_a_finished_game_pays_the_terminal_reward_once(finished) -> None:
    _policy, buffer, _config = finished
    assert buffer.terminated and not buffer.truncated and not buffer.bootstrap_values
    assert buffer.boundary_reason == "terminated"
    assert buffer.transition_count == buffer.records[-1].transition_index + 1
    sets = buffer.final_scores
    for seat in SEAT_IDS:
        rewards = [row[seat] for row in buffer.transition_rewards]
        team = team_of(seat)
        other = "B" if team == "A" else "A"
        terminal = 100.0 if team == buffer.winning_team_id else -100.0
        assert sum(rewards) == pytest.approx(5 * (sets[team] - sets[other]) + terminal)
        assert sum(abs(value) > 50 for value in rewards) == 1


def test_advantages_match_a_direct_calculation(finished) -> None:
    _policy, buffer, _config = finished
    gamma, lam = 0.99, 0.95
    records, advantages, returns = compute_rollout_advantages(buffer, gamma, lam)
    assert np.isfinite(advantages).all() and np.isfinite(returns).all()
    found = {id(record): value for record, value in zip(records, advantages, strict=True)}
    for seat in SEAT_IDS:
        own = [record for record in buffer.records if record.seat_id == seat]
        ends = [record.transition_index for record in own[1:]] + [buffer.transition_count]
        expected = 0.0
        # Backwards over the decisions of the seat. A gap of n transitions discounts by gamma^n.
        for index in reversed(range(len(own))):
            start, end = own[index].transition_index, ends[index]
            reward = sum(
                gamma ** (step - start) * buffer.transition_rewards[step][seat]
                for step in range(start, end)
            )
            last = index == len(own) - 1
            following = 0.0 if last else own[index + 1].old_value
            discount = gamma ** (end - start)
            delta = reward + discount * following - own[index].old_value
            expected = delta + (0.0 if last else discount * lam * expected)
            assert found[id(own[index])] == pytest.approx(expected, abs=1e-6)


def test_the_first_ratio_is_one_and_an_update_changes_only_actor_and_critic(finished) -> None:
    policy, buffer, config = finished
    policy = copy.deepcopy(policy)
    records = buffer.current_policy_records()
    device = torch.device(config.device)
    _verify_behavior_probabilities(policy, records, device)
    before = copy.deepcopy(policy.state_dict())
    stats = optimize(policy, buffer, config)
    assert all(np.isfinite(value) for value in stats.values())
    changed = {
        name.split(".")[0]
        for name, value in policy.state_dict().items()
        if not torch.equal(value, before[name])
    }
    assert changed == {"actor", "critic"}
    assert all(parameter.grad is None for parameter in policy.transformer.parameters())
    log_probs, entropy, values = recompute_record_outputs(policy, records, device)
    assert torch.isfinite(torch.stack([log_probs, entropy, values])).all()
    stored = torch.tensor([record.old_log_prob for record in records], device=device)
    assert (torch.exp(log_probs - stored) - 1).abs().max() > 1e-4


def test_actor_inputs_hold_nothing_privileged(finished) -> None:
    policy, buffer, config = finished
    for record in buffer.records:
        assert not keys_of(record.observation) & FORBIDDEN
    record = max(buffer.records, key=lambda item: len(item.candidates))
    changed = copy.copy(record)
    changed.critic_input = json.loads(json.dumps(record.critic_input))
    changed.critic_input["hands"].reverse()
    changed.critic_input["cardCounts"].reverse()
    owners = changed.critic_input["trueOwners"]
    changed.critic_input["trueOwners"] = [owner if owner < 0 else 5 - owner for owner in owners]
    with torch.no_grad():
        left = recompute_record_outputs(policy, [record], torch.device(config.device))
        right = recompute_record_outputs(policy, [changed], torch.device(config.device))
    assert torch.equal(left[0], right[0]) and torch.equal(left[1], right[1])
    assert not torch.equal(left[2], right[2])


def test_a_truncated_game_bootstraps_every_seat() -> None:
    _policy, buffer, _config = play(decisions=50, transitions=9)
    assert buffer.truncated and not buffer.terminated
    assert buffer.boundary_reason == "transition_cap" and buffer.transition_count == 9
    assert set(buffer.bootstrap_values) == set(SEAT_IDS)
    assert max(abs(v) for row in buffer.transition_rewards for v in row.values()) <= 5
    _policy, buffer, _config = play(decisions=5)
    assert buffer.boundary_reason == "decision_cap" and set(buffer.bootstrap_values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cpu_and_cuda_agree() -> None:
    results = {}
    for device in ("cpu", "cuda"):
        policy, buffer, config = play(device=device, decisions=40)
        stats = optimize(policy, buffer, config)
        results[device] = (
            [record.selected_index for record in buffer.records],
            [record.old_log_prob for record in buffer.records],
            [record.old_value for record in buffer.records],
            policy.actor.scorer[0].weight.detach().cpu(),
            stats["loss"],
        )
    cpu, cuda = results["cpu"], results["cuda"]
    assert cpu[0] == cuda[0]
    assert np.allclose(cpu[1], cuda[1], atol=1e-5) and np.allclose(cpu[2], cuda[2], atol=1e-5)
    assert torch.allclose(cpu[3], cuda[3], atol=1e-4)
    assert cpu[4] == pytest.approx(cuda[4], rel=1e-3)
