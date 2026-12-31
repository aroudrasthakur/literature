"""Games that are played side by side must be the games that are played one by one."""

from __future__ import annotations

import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS, team_of
from literature_ai.environments.bridge import EngineBridge
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.training import parallel, runner
from literature_ai.training.advantages import compute_rollout_advantages
from literature_ai.training.config import TrainingConfig
from literature_ai.training.controllers import NeuralPolicyController, RandomLegalController
from literature_ai.training.parallel import GameSpec, ParallelCollector
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollouts import collect_policy_rollout
from tests.training.rl_helpers import DEVICES, play, small_policy

CPU = torch.device("cpu")
FULL = dict.fromkeys(SEAT_IDS, 100)
MIXED = {seat: rating for seat, rating in zip(SEAT_IDS, (100, 100, 40, 40, 0, 70), strict=True)}


def _config(**changes) -> TrainingConfig:
    settings = dict(stage="mappo", max_decisions=30, max_transitions_per_game=1500, batch_size=32)
    return TrainingConfig(**{**settings, "ppo_epochs": 2, **changes})


def _collect(specs, environments=1, workers=1, policy=None, config=None, **options):
    policy = policy or small_policy()[0]
    config = config or _config()
    collector = ParallelCollector(environments, workers, config.max_transitions_per_game)
    try:
        device = next(policy.parameters()).device
        return collector.collect(specs, policy, config, "v", device, **options), collector.stats
    finally:
        collector.close()


def _moves(buffer):
    return [(record.seat_id, record.selected_index) for record in buffer.records]


def _assert_same_game(left, right, exact: bool = False) -> None:
    assert _moves(left) == _moves(right)
    assert left.transition_rewards == right.transition_rewards
    assert left.retained_memory_sizes == right.retained_memory_sizes
    assert (left.terminated, left.truncated) == (right.terminated, right.truncated)
    tolerance = 0.0 if exact else 1e-5
    for one, two in zip(left.records, right.records, strict=True):
        assert one.old_log_prob == pytest.approx(two.old_log_prob, abs=tolerance)
        assert one.old_value == pytest.approx(two.old_value, abs=tolerance)
        assert one.critic_input == two.critic_input
        for name in ("observation", "events", "extras", "eligible"):
            assert np.array_equal(getattr(one.view, name), getattr(two.view, name))


@pytest.mark.parametrize("device", DEVICES)
def test_parallel_games_equal_the_single_path(device) -> None:
    policy, agents = small_policy()
    policy.to(device)
    config = _config(max_decisions=400, device=device)
    games = [(5, FULL), (6, MIXED), (7, FULL)]
    env = LiteratureAECEnv(config.max_transitions_per_game)
    single = []
    try:
        for seed, ratings in games:
            for seat, agent in agents.items():
                runner._apply_difficulty(agent, ratings[seat])
            tracker = RewardTracker(RewardConfig.load("r1"))
            rng = random.Random(seed)
            single.append(
                collect_policy_rollout(
                    env, agents, policy, tracker, config, "v", rng, torch.device(device), seed=seed
                )
            )
    finally:
        env.close()
    specs = [GameSpec(seed, f"g{seed}", ratings) for seed, ratings in games]
    together, stats = _collect(specs, 3, 2, policy, config)
    assert stats.mean_batch > 1.5
    assert any(buffer.terminated for buffer in together)
    for left, right in zip(single, together, strict=True):
        _assert_same_game(left, right)


def test_a_game_does_not_depend_on_its_neighbours() -> None:
    specs = [GameSpec(seed, f"g{seed}", MIXED if seed % 2 else FULL) for seed in range(7)]
    # Seven games in three environments, so environments are used again for new games.
    crowd, _stats = _collect(specs, 3, 2)
    again, _stats = _collect(specs, 3, 2)
    alone, _stats = _collect([specs[4]])
    moved, _stats = _collect(list(reversed(specs)), 7, 1)
    for left, right in zip(crowd, again, strict=True):
        _assert_same_game(left, right, exact=True)
    _assert_same_game(crowd[4], alone[0])
    for left, right in zip(crowd, reversed(moved), strict=True):
        _assert_same_game(left, right)
    assert len({tuple(_moves(buffer)) for buffer in crowd}) == 7
    # Nothing of one game is shared with another.
    assert len({id(record.view) for buffer in crowd for record in buffer.records}) == sum(
        len(buffer.records) for buffer in crowd
    )


def test_actors_never_see_the_critic_input(monkeypatch) -> None:
    specs = [GameSpec(seed, f"g{seed}", FULL) for seed in range(3)]
    expected, _stats = _collect(specs, 3)
    received = EngineBridge.receive_batch

    def with_other_hands(self, environments):
        answers = received(self, environments)
        for answer in answers:
            if answer.get("next"):
                answer["next"]["critic"]["hands"] = [[] for _ in SEAT_IDS]
        return answers

    monkeypatch.setattr(EngineBridge, "receive_batch", with_other_hands)
    changed, _stats = _collect(specs, 3)
    assert [_moves(buffer) for buffer in changed] == [_moves(buffer) for buffer in expected]
    # Raw observations are dropped once they are encoded, and the view holds no hidden hands.
    assert all(record.observation == {} for buffer in expected for record in buffer.records)


def test_each_seat_is_played_by_its_own_policy() -> None:
    policy, _agents = small_policy(3)
    other, _agents = small_policy(9)
    seats = dict(
        zip(SEAT_IDS, ("current", "random", "other", "script", "current", "other"), strict=True)
    )
    controllers = {
        seat: RandomLegalController(seat, 100)
        if kind == "random"
        else NeuralPolicyController(seat, other, 100, "old", "9", "checkpoint", False)
        for seat, kind in seats.items()
        if kind in ("random", "other")
    }
    learners = frozenset(seat for seat, kind in seats.items() if kind == "current")
    specs = [
        GameSpec(
            seed,
            f"g{seed}",
            FULL,
            controllers=controllers,
            scripts={"B2": "heuristic-balanced"},
            learners=learners,
        )
        for seed in range(4)
    ]
    buffers, stats = _collect(specs, 4, 2, policy, _config(max_decisions=60))
    from literature_ai.training.policy_batch import score_views

    seen = set()
    for buffer in buffers:
        for record in buffer.records:
            kind = seats[record.seat_id]
            seen.add(kind)
            assert kind != "script"
            assert record.current_policy == (kind == "current")
            if kind == "random":
                assert record.view is None
                continue
            scorer = policy if kind == "current" else other
            alone = score_views(scorer, [record.view], CPU)[0].log_probs[record.selected_index]
            assert record.old_log_prob == pytest.approx(float(alone), abs=1e-5)
    assert seen == {"current", "random", "other"}
    # A batch holds one policy only.
    assert stats.batches > max(len(buffer.records) for buffer in buffers) / 4


def test_several_games_become_one_update() -> None:
    policy, _agents = small_policy()
    config = _config(max_decisions=400)
    specs = [GameSpec(seed, f"g{seed}", FULL) for seed in range(4)]
    specs[1].scripts = {seat: "heuristic-balanced" for seat in SEAT_IDS if team_of(seat) == "B"}
    specs[1].learners = frozenset(seat for seat in SEAT_IDS if team_of(seat) == "A")
    buffers, _stats = _collect(specs, 4, 1, policy, config)
    cut, _stats = _collect([GameSpec(9, "g9", FULL)], 1, 1, policy, _config(max_decisions=12))
    buffers += cut
    assert len({buffer.transition_count for buffer in buffers}) > 2
    assert {buffer.terminated for buffer in buffers} == {True, False}
    for buffer in buffers:
        rewards = [sum(row[seat] for row in buffer.transition_rewards) for seat in ("A1", "B1")]
        assert rewards[0] == -rewards[1]
        # Only a finished game pays the reward of winning.
        assert (abs(rewards[0]) >= 100) == buffer.terminated
        assert bool(buffer.bootstrap_values) != buffer.terminated
    seen = {}
    original = runner.mappo_optimize

    def spy(policy, records, advantages, returns, *args, **options):
        seen.update(records=records, advantages=advantages, returns=returns)
        return original(policy, records, advantages, returns, *args, **options)

    before = {name: value.clone() for name, value in policy.state_dict().items()}
    runner.mappo_optimize = spy
    try:
        stats = runner._optimize_buffer(
            policy, buffers, config, *runner._rl_optimizers(policy, config), CPU
        )
    finally:
        runner.mappo_optimize = original
    expected = [compute_rollout_advantages(buffer, 0.99, 0.95) for buffer in buffers]
    learned = [
        (record, advantage, ret)
        for parts in expected
        for record, advantage, ret in zip(*parts, strict=True)
        if record.current_policy
    ]
    assert [id(item[0]) for item in learned] == [id(record) for record in seen["records"]]
    assert seen["returns"].tolist() == pytest.approx([item[2] for item in learned], rel=1e-5)
    raw = np.array([item[1] for item in learned])
    normal = (raw - raw.mean()) / raw.std()
    assert seen["advantages"].tolist() == pytest.approx(normal.tolist(), abs=1e-4)
    assert all(np.isfinite(value) for value in stats.values())
    for name, value in policy.state_dict().items():
        if name.startswith("transformer"):
            assert torch.equal(value, before[name])
    for part in ("actor.", "critic."):
        changed = [
            not torch.equal(value, before[name])
            for name, value in policy.state_dict().items()
            if name.startswith(part)
        ]
        assert any(changed)


def test_games_of_different_policies_are_not_mixed() -> None:
    policy, first, config = play(decisions=4)
    _policy, second, _config_ = play(decisions=4)
    second.policy_version = "older"
    with pytest.raises(ContractError, match="different policy versions"):
        runner._optimize_buffer(
            policy, [first, second], config, *runner._rl_optimizers(policy, config), CPU
        )


def test_a_passed_deadline_drops_every_game_and_the_collector_goes_on() -> None:
    policy, _agents = small_policy()
    specs = [GameSpec(seed, f"g{seed}", FULL) for seed in range(2)]
    collector = ParallelCollector(2, 1, 1500)
    try:
        assert collector.collect(specs, policy, _config(), "v", CPU, deadline=0.0) is None
        after = collector.collect(specs, policy, _config(), "v", CPU)
    finally:
        collector.close()
    fresh, _stats = _collect(specs, 2, 1, policy)
    for left, right in zip(after, fresh, strict=True):
        _assert_same_game(left, right, exact=True)


def _fail_at(monkeypatch, number: int, action) -> None:
    original, calls = parallel.ParallelCollector._exchange, []

    def exchange(self, requests):
        calls.append(1)
        if len(calls) == number:
            action(self, requests)
        return original(self, requests)

    monkeypatch.setattr(parallel.ParallelCollector, "_exchange", exchange)


def _kill(collector, _requests) -> None:
    collector.pool.bridges[1]._process.kill()


def _wrong_seat(_collector, requests) -> None:
    other = SEAT_IDS[(SEAT_IDS.index(requests[-1]["seat"]) + 1) % 6]
    requests[-1]["seat"] = other


def _illegal(_collector, requests) -> None:
    requests[-1]["action"] = {"type": "SELECT_SET", "setId": 99}


@pytest.mark.parametrize(
    ("action", "message"),
    [(_kill, "exited"), (_wrong_seat, "environment 3.*NOT_NEXT"), (_illegal, "environment 3")],
)
def test_a_failure_names_its_cause_and_ends_the_collection(monkeypatch, action, message) -> None:
    policy, _agents = small_policy()
    specs = [GameSpec(seed, f"g{seed}", FULL) for seed in range(4)]
    collector = ParallelCollector(4, 2, 1500)
    try:
        with monkeypatch.context() as patch:
            _fail_at(patch, 4, action)
            with pytest.raises(ContractError, match=message):
                collector.collect(specs, policy, _config(), "v", CPU)
        # Games of a broken collection must not leak into the next one.
        with pytest.raises(ContractError, match="cannot be used again"):
            collector.collect(specs, policy, _config(), "v", CPU)
    finally:
        collector.close()


def test_one_bad_request_does_not_touch_the_other_environments() -> None:
    bridge = EngineBridge()
    try:
        ratings = [100] * 6
        opening = [
            {"op": "open", "env": env, "seed": env, "ratings": ratings, "limit": 50}
            for env in range(3)
        ]
        bridge.send_batch(opening)
        states = bridge.receive_batch([0, 1, 2])
        bridge.send_batch([{"op": "boundary", "env": 0}, {"op": "boundary", "env": 7}])
        with pytest.raises(ContractError, match="environment 7"):
            bridge.receive_batch([0, 7])
        for env in range(3):
            answer = bridge.request({"op": "actor_input", "env": env, "seat": "A1"})
            assert answer["actorInput"]["ownHand"]
            assert bridge.request({"op": "status", "env": env})["status"]["transitions"] == 0
        hands = {tuple(state["next"]["critic"]["hands"][0]) for state in states}
        assert len(hands) == 3
        bridge.send_batch([{"op": "status", "env": 1}])
        with pytest.raises(ContractError, match="other environments"):
            bridge.receive_batch([2])
    finally:
        bridge.close()


def test_scripted_seats_play_as_the_generator_does() -> None:
    root = Path(__file__).resolve().parents[3]
    script = "ml/bridge/scripted.test.ts"
    result = subprocess.run(
        ["node", "--experimental-strip-types", "--test", script],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert result.returncode == 0, result.stdout[-3000:]


def test_the_fast_history_encoding_equals_the_reference(monkeypatch) -> None:
    from literature_ai.data.encoding import encode_actor_history
    from literature_ai.data.training_view import merged_actor_history
    from literature_ai.models.embeddings import encode_events
    from literature_ai.training import rollouts

    seen, original = [], rollouts.encode_decision

    def compare(actor_input, candidates):
        expected = encode_events(merged_actor_history(actor_input))
        for left, right in zip(encode_actor_history(actor_input), expected, strict=True):
            assert left.dtype == right.dtype and np.array_equal(left, right)
        seen.extend(entry["event"]["kind"] for entry in actor_input["history"])
        seen.extend(entry["event"]["kind"] for entry in actor_input["privateHistory"])
        return original(actor_input, candidates)

    monkeypatch.setattr(rollouts, "encode_decision", compare)
    specs = [GameSpec(seed, f"g{seed}", MIXED if seed % 2 else FULL) for seed in range(6)]
    _collect(specs, 6, 1, config=_config(max_decisions=1500))
    assert len(set(seen)) >= 12


def test_critic_vectors_keep_their_exact_values() -> None:
    """Division in 32 and in 64 bits gives the same number for every count and score."""
    counts, scores = torch.arange(55), torch.arange(10)
    assert torch.equal(
        torch.tensor([value / 54.0 for value in range(55)]), counts.to(torch.float32) / 54.0
    )
    assert torch.equal(
        torch.tensor([value / 5.0 for value in range(10)]), scores.to(torch.float32) / 5.0
    )
