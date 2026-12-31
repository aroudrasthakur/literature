"""The fast paths must give what the plain ones give: one record at a time, nothing kept."""

from __future__ import annotations

import copy
import random
from dataclasses import replace

import numpy as np
import pytest
import torch
from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.training import policy_batch
from literature_ai.training.config import TrainingConfig
from literature_ai.training.mappo import (
    ppo_policy_loss,
    recompute_record_outputs,
    rollout_batch,
)
from literature_ai.training.policy_batch import FrozenEncodings, score_views
from literature_ai.training.population import OpponentSpec
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import build_match_runtime
from tests.training.rl_helpers import DEVICES, play, small_policy

RATINGS = dict(zip(SEAT_IDS, (100, 20, 60, 100, 0, 80), strict=True))


@pytest.fixture(scope="module", params=DEVICES)
def rollout(request):
    """Most of a game: several phases, one to many legal actions and six memories."""
    policy, buffer, _config = play(device=request.param, seed=3, decisions=150, ratings=RATINGS)
    records = buffer.current_policy_records()
    assert len({record.view.demonstration.phase for record in records}) >= 3
    assert len({len(record.candidates) for record in records}) > 10
    return policy, records, torch.device(request.param)


def fresh(policy, freeze: bool = True):
    policy = copy.deepcopy(policy)
    policy.set_train_mode(freeze)
    return policy


def gradients(policy, records, outputs) -> dict[str, torch.Tensor]:
    log_probs, entropy, values = outputs
    generator = torch.Generator().manual_seed(1)
    advantages = torch.randn(len(records), generator=generator).to(values.device)
    stored = torch.tensor([record.old_log_prob for record in records], device=values.device)
    loss, _stats = ppo_policy_loss(log_probs, stored, advantages, 0.2)
    loss = loss + 0.5 * ((values - 3 * advantages) ** 2).mean() - 0.01 * entropy.mean()
    policy.zero_grad()
    loss.backward()
    found = {
        name: parameter.grad.clone()
        for name, parameter in policy.named_parameters()
        if parameter.grad is not None
    }
    return {"loss": loss.detach(), **found}


@pytest.mark.parametrize("freeze", [True, False])
def test_batched_ppo_matches_single_records(rollout, freeze) -> None:
    policy, records, device = rollout
    policy = fresh(policy, freeze)
    records = records[::3]
    batch = rollout_batch(policy, records, device)
    if not freeze:
        # The plain path takes the ownership as a stored number, without a gradient.
        for name, parameter in policy.named_parameters():
            parameter.requires_grad = not name.startswith("transformer.ownership_head")
    single = recompute_record_outputs(policy, records, device)
    batched = batch.evaluate(list(range(len(records))))
    for left, right in zip(single, batched, strict=True):
        assert torch.allclose(left, right, atol=2e-5, rtol=1e-5)
    if not freeze:
        return
    left, right = (gradients(policy, records, outputs) for outputs in (single, batched))
    assert left.keys() == right.keys()
    assert not any(name.startswith("transformer") for name in left)
    for name, expected in left.items():
        # The last actor bias moves all scores alike, so its gradient is only rounding.
        assert torch.allclose(expected, right[name], atol=1e-6, rtol=1e-4), name


def test_minibatches_do_not_depend_on_their_order_or_padding(rollout) -> None:
    policy, records, device = rollout
    batch = rollout_batch(fresh(policy), records, device)
    whole = batch.evaluate(list(range(len(records))))
    rows = random.Random(0).sample(range(len(records)), len(records))
    for start in range(0, len(rows), 7):
        part = rows[start : start + 7]
        for left, right in zip(whole, batch.evaluate(part), strict=True):
            assert torch.allclose(left[part], right, atol=1e-5)


def test_one_transformer_pass_and_three_requests_for_each_decision() -> None:
    env = LiteratureAECEnv(1500)
    requests = []
    original = env.bridge.request
    env.bridge.request = lambda payload: requests.append(payload["op"]) or original(payload)
    passes = []
    forward = policy_batch.encode_imitation_batch

    def counted(policy, batch):
        passes.append(len(batch["lengths"]))
        return forward(policy, batch)

    policy_batch.encode_imitation_batch = counted
    try:
        play(env=env, decisions=20)
    finally:
        policy_batch.encode_imitation_batch = forward
        env.close()
    assert passes == [1] * 20
    assert requests.count("actor_input") == requests.count("step") == 20
    # The six extra ones are the values where the game was cut off.
    assert requests.count("critic") == 26 and requests.count("observe") == 0


def test_random_seats_cost_no_inference() -> None:
    config = TrainingConfig(stage="self_play", seed=3, max_decisions=30)
    policy, agents = small_policy()
    assignment = {
        seat: OpponentSpec("current", "current")
        if seat in {"A1", "A2"}
        else OpponentSpec("random-legal", "random")
        for seat in SEAT_IDS
    }
    device = torch.device("cpu")
    match, controllers, controlled = build_match_runtime(
        assignment, policy, agents, config, device, {}, {}
    )
    env = LiteratureAECEnv(1500)
    try:
        buffer = collect_policy_rollout(
            env,
            match,
            policy,
            RewardTracker(RewardConfig.load("r1")),
            config,
            "mixed",
            random.Random(3),
            device,
            current_policy_seats=controlled,
            controllers=controllers,
        )
    finally:
        env.close()
    kinds = {record.controller_type for record in buffer.records}
    assert kinds == {"current", "random"}
    for record in buffer.records:
        current = record.seat_id in controlled
        assert record.current_policy == current
        assert (record.ownership is not None) == current == bool(record.critic_input)


def test_batched_inference_keeps_decisions_apart(rollout) -> None:
    policy, records, device = rollout
    policy = fresh(policy)
    policy.set_eval_mode()
    # Another game with other memories, and one decision without any history.
    _policy, other, _config = play(seed=8, decisions=12)
    empty = records[0].view
    empty = replace(empty, events=empty.events[:0], extras=empty.extras[:0])
    views = [record.view for record in records[::9] + other.records] + [empty]
    alone = [score_views(policy, [view], device)[0] for view in views]
    order = random.Random(2).sample(range(len(views)), len(views))
    together = score_views(policy, [views[row] for row in order], device)
    for row, scores in zip(order, together, strict=True):
        assert len(scores.log_probs) == len(views[row].demonstration.kinds)
        assert torch.allclose(scores.log_probs, alone[row].log_probs, atol=1e-5)
        assert np.allclose(scores.ownership, alone[row].ownership, atol=1e-5)
        assert (scores.ownership[~views[row].eligible] == 0).all()
        assert float(scores.log_probs.exp().sum()) == pytest.approx(1, abs=1e-5)


def test_cached_encodings_equal_new_ones_and_hold_no_graph(rollout, monkeypatch) -> None:
    policy, records, device = rollout
    policy = fresh(policy)
    views = [record.view for record in records]
    monkeypatch.setattr(policy_batch, "ENCODING_TOKENS", 1500)
    widths = []
    encode = FrozenEncodings._encode

    def measured(self, chunk):
        longest = max(view.history_length for view in chunk) + policy_batch.FIXED_TOKENS
        widths.append(len(chunk) * longest)
        return encode(self, chunk)

    monkeypatch.setattr(FrozenEncodings, "_encode", measured)
    cache = FrozenEncodings(policy, device)
    first = cache.get(views)
    assert max(widths) <= 1500 and len(widths) > 1
    assert cache.encoded == len(views)
    again = cache.get(views[::-1])
    assert cache.encoded == len(views)
    plain = FrozenEncodings(policy, device)._encode(views)
    for name, values in first.items():
        assert not values.requires_grad and values.grad_fn is None
        assert torch.equal(values, again[name].flip(0))
        assert torch.allclose(values, plain[name], atol=2e-5)
    stored = sum(value.nelement() * value.element_size() for value in cache._stored.values())
    model = policy.config.model_dim
    assert stored == 4 * len(cache) * (model + 54 * model + 54 * 6)


def test_a_changed_decision_is_another_entry(rollout) -> None:
    policy, records, device = rollout
    cache = FrozenEncodings(fresh(policy), device)
    view = records[-1].view
    cache.get([view])
    difficulty = view.observation.copy()
    difficulty[-4] = 0.25
    changed = {
        "observation": replace(view, observation=np.roll(view.observation, 1)),
        "difficulty": replace(view, observation=difficulty),
        "memory": replace(view, events=view.events[1:], extras=view.extras[1:]),
        "eligibility": replace(view, eligible=np.roll(view.eligible, 1, axis=0)),
    }
    for count, item in enumerate(changed.values(), start=2):
        found = cache.get([item])
        assert cache.encoded == count
        expected = cache._encode([item])
        cache.encoded -= 1
        assert all(torch.allclose(found[name], expected[name], atol=1e-6) for name in found)
    cache.get([view, *changed.values()])
    assert cache.encoded == 5


def test_the_cache_is_dropped_when_the_encoder_changes(rollout) -> None:
    policy, records, device = rollout
    policy = fresh(policy)
    encoder = policy.transformer
    cache = FrozenEncodings(policy, device)
    view = records[-1].view
    state = copy.deepcopy(encoder.state_dict())

    def optimizer_step():
        encoder.requires_grad_(True)
        optimizer = torch.optim.AdamW(encoder.parameters(), lr=1e-2)
        for parameter in encoder.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        optimizer.zero_grad()
        encoder.requires_grad_(False)

    for change in (
        optimizer_step,
        lambda: encoder.load_state_dict(state),
    ):
        before = cache.get([view])
        cache.get([view])
        encoded = cache.encoded
        change()
        after = cache.get([view])
        assert cache.encoded == encoded + 1 and len(cache) == 1
        if change is optimizer_step:
            assert not torch.allclose(before["ownership"], after["ownership"], atol=1e-4)
    moves = [lambda: encoder.to(torch.float64)]
    if device.type == "cuda":
        moves.insert(0, lambda: encoder.to("cpu"))
    for move in moves:
        kept = cache._encoder_state()
        move()
        assert cache._encoder_state() != kept


def test_nothing_is_kept_while_the_encoder_trains(rollout) -> None:
    policy, records, device = rollout
    policy = fresh(policy, freeze=False)
    batch = rollout_batch(policy, records[:4], device)
    for _ in range(2):
        batch.evaluate([0, 1, 2, 3])
    assert batch.encodings.encoded == 8 and len(batch.encodings) == 0
    log_probs, _entropy, _values = batch.evaluate([0, 1, 2, 3])
    log_probs.sum().backward()
    # The ownership head is trained too, because the actor reads the current ownership.
    for name in ("empty_history", "ownership_head.weight", "observation_encoder.0.weight"):
        gradient = policy.transformer.get_parameter(name).grad
        assert name == "empty_history" or gradient.abs().sum() > 0
    policy.transformer.eval()
    assert not batch.encodings.active()
    policy.transformer.requires_grad_(False)
    assert batch.encodings.active()
    policy.transformer.train()
    assert not batch.encodings.active()


def test_the_benchmark_reports_every_part(tmp_path) -> None:
    from literature_ai.training.mappo_benchmark import run_benchmark

    result = run_benchmark(
        games=1, epochs=1, batch_size=8, decisions=6, model="configs/model/small.json"
    )
    assert result["throughput"]["decisions_per_second"] > 0
    parts = result["profile"]["parts"]
    assert parts["rollout/transformer"]["calls"] == 6
    assert {"rollout/bridge", "rollout/json", "ppo/actor", "ppo/critic"} <= set(parts)


def exact_rollout(policy, records, device):
    """Score in actual inference groups, then preserve each selected log probability."""
    policy.set_eval_mode()
    scores = []
    for start in range(0, len(records), 4):
        scores.extend(score_views(
            policy, [r.view for r in records[start:start + 4]], device,
            retain_encoding=True,
        ))
    return [
        replace(
            record,
            rollout_encoding=score.rollout_encoding,
            old_log_prob=float(score.log_probs[record.selected_index]),
            behavior_log_prob=float(score.log_probs[record.selected_index]),
        )
        for record, score in zip(records, scores, strict=True)
    ]


def test_exact_rollout_encodings_reused_without_recomputing(rollout, monkeypatch):
    from literature_ai.training.runner import _verify_behavior_probabilities

    original, records, device = rollout
    policy = fresh(original)
    records = exact_rollout(policy, records[::7], device)
    batch = rollout_batch(policy, records, device)
    assert all(record.rollout_encoding is not None for record in records)
    rows = list(range(len(records)))[::-1]
    for row, record in enumerate(records):
        capture = record.rollout_encoding
        for name, tensor in batch._rollout_tensors.items():
            assert not tensor.requires_grad and tensor.grad_fn is None
            assert torch.equal(tensor[row].cpu(), capture.group.tensors[name][capture.row])
    stored = torch.tensor([records[row].old_log_prob for row in rows])
    assert torch.allclose(batch.replay_behavior(rows), stored, atol=1e-5, rtol=0)

    def unexpected(*args, **kwargs):
        pytest.fail("frozen rollout encoder was recomputed")

    monkeypatch.setattr(policy_batch, "encode_imitation_batch", unexpected)
    _verify_behavior_probabilities(policy, records, device, batch)
    policy.set_train_mode(True)
    for _ in range(2):
        outputs = batch.evaluate(rows)
        assert torch.allclose(outputs[0].detach().cpu(), stored, atol=1e-4, rtol=0)
        found = gradients(policy, [records[row] for row in rows], outputs)
        assert any(name.startswith("actor.") for name in found)
        assert any(name.startswith("critic.") for name in found)
        assert not any(name.startswith("transformer.") for name in found)
    assert batch.encodings.encoded == 0

    # Cached features remain valid after an actor step, but logits must change.
    before = batch.evaluate(rows)[0].detach()
    with torch.no_grad():
        weight = next(policy.actor.parameters())
        weight.add_(torch.randn_like(weight) * 0.01)
    after = batch.evaluate(rows)[0].detach()
    assert not torch.equal(before, after)


def test_exact_rollout_rejects_foreign_stale_and_mismatched_encodings(rollout):
    from literature_ai.contracts.errors import ContractError

    original, records, device = rollout
    policy = fresh(original)
    records = exact_rollout(policy, records[:5], device)
    with pytest.raises(ContractError, match="stale or foreign"):
        rollout_batch(fresh(policy), records, device)
    mismatched = [
        replace(records[0], rollout_encoding=records[1].rollout_encoding),
        *records[1:],
    ]
    with pytest.raises(ContractError, match="does not match its decision"):
        rollout_batch(policy, mismatched, device)
    partial = [replace(records[0], rollout_encoding=None), *records[1:]]
    with pytest.raises(ContractError, match="missing an exact"):
        rollout_batch(policy, partial, device)
    batch = rollout_batch(policy, records, device)
    policy.transformer.load_state_dict(policy.transformer.state_dict())
    with pytest.raises(ContractError, match="changed during rollout"):
        batch.evaluate([0])
    with pytest.raises(ContractError, match="stale or foreign"):
        rollout_batch(policy, records, device)


def test_exact_rollout_trainable_encoder_falls_back_to_gradients(rollout):
    original, records, device = rollout
    policy = fresh(original)
    records = exact_rollout(policy, records[:4], device)
    policy.set_train_mode(False)
    batch = rollout_batch(policy, records, device)
    assert not batch._rollout_rows
    log_probs, _entropy, _values = batch.evaluate([0, 1, 2, 3])
    log_probs.sum().backward()
    assert batch.encodings.encoded == 4
    assert any(p.grad is not None for p in policy.transformer.parameters())


def test_parallel_collection_retains_exact_frozen_rows(rollout):
    from literature_ai.training.parallel import GameSpec, ParallelCollector
    from literature_ai.training.runner import _verify_behavior_probabilities

    original, _unused, device = rollout
    policy = fresh(original)
    config = TrainingConfig(
        stage="mappo", device=device.type, freeze_belief_encoder=True,
        max_decisions=24, max_transitions_per_game=1500, games_per_update=2,
    )
    collector = ParallelCollector(2, 1, config.max_transitions_per_game)
    try:
        buffers = collector.collect(
            [GameSpec(seed, f"exact-{seed}", RATINGS) for seed in (5, 6)],
            policy, config, "exact-test", device,
        )
    finally:
        collector.close()
    records = [record for buffer in buffers for record in buffer.current_policy_records()]
    assert records and all(record.rollout_encoding is not None for record in records)
    batch = rollout_batch(policy, records, device)
    _verify_behavior_probabilities(policy, records, device, batch)
    assert batch.encodings.encoded == 0
