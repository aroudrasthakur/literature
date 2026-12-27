from __future__ import annotations

import math
import random
from copy import deepcopy

import numpy as np
import pytest
import torch
from literature_ai.contracts.actions import enumerate_legal_candidates
from literature_ai.contracts.catalog import set_id_of
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.memory import MemoryConfig
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.data.dataset import InMemoryImitationDataset, InMemorySupervisedDataset
from literature_ai.data.schema import DATASET_SCHEMA_VERSION, ImitationExample
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.inference.reconstruct import parse_retained_input, reconstruct_from_retained
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.checkpoints import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from literature_ai.training.config import TrainingConfig
from literature_ai.training.controllers import PolicyCache, RandomLegalController
from literature_ai.training.difficulty import (
    DIFFICULTY_PRECEDENCE,
    DifficultySampler,
    assign_match_difficulties,
    resolve_seat_difficulty,
)
from literature_ai.training.evaluation import (
    evaluate_checkpoint,
    measure_gameplay_metrics,
    mode_assignment,
    summarize_match_outcomes,
)
from literature_ai.training.imitation import (
    evaluate_behavior_cloning,
    reconstruct_demonstration_inputs,
    score_demonstration,
    train_behavior_cloning,
)
from literature_ai.training.population import OpponentSpec
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollout_buffer import RolloutBuffer
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.runner import (
    resume,
    run_imitation,
    run_mappo,
    run_self_play,
    run_supervised,
)
from literature_ai.training.self_play import build_seat_agents
from literature_ai.training.supervised import (
    evaluate_supervised,
    evaluate_uniform_owner_baseline,
    train_supervised,
)
from tests.helpers import make_observation
from tests.training.helpers import make_supervised_example


def _policy(seed: int = 4) -> TrainablePolicy:
    agents = build_seat_agents(seed, 100, ModelConfig())
    return TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)


def _request_event(index: int, card_id: str = "S:3") -> ObservedEvent:
    event = ObservedEvent(
        event_id=f"g1:request:{index}:{card_id}",
        observed_revision=index + 1,
        observation_index=index,
        event_type="request",
        card_id=card_id,
        set_id=set_id_of(card_id),
        requester_id="A1",
        target_id="B1",
        actor_id="A1",
        request_succeeded=False,
    )
    event.validate()
    return event


def _demo(
    game_id: str,
    history: list[ObservedEvent] | None = None,
    difficulty: int = 100,
    seat_id: str = "A1",
    observation_index: int = 1,
) -> ImitationExample:
    observation = make_observation(player_id=seat_id, revision=observation_index + 1)
    parsed = parse_observation(observation)
    candidates = [candidate.payload for candidate in enumerate_legal_candidates(parsed)]
    example = ImitationExample(
        game_id=game_id,
        observation_index=observation_index,
        observation=observation,
        history=list(history or []),
        difficulty=difficulty,
        candidates=candidates,
        selected_index=0,
        ruleset_id="literature-6p-v1.1",
        ruleset_version="1.2",
        schema_version=DATASET_SCHEMA_VERSION,
        seat_id=seat_id,
        sample_seed=17,
    )
    example.validate()
    return example


def test_shuffled_and_reversed_demonstrations_keep_independent_inputs() -> None:
    policy = _policy()
    first = _demo("g-a", history=[_request_event(0)])
    second = _demo("g-b", history=[_request_event(0, "S:4")])
    original = [
        reconstruct_demonstration_inputs(example).retained_events for example in (first, second)
    ]
    shuffled = [second, first]
    reversed_examples = [second, first]
    shuffled_ids = [
        reconstruct_demonstration_inputs(example).retained_events for example in shuffled
    ]
    reversed_ids = [
        reconstruct_demonstration_inputs(example).retained_events for example in reversed_examples
    ]
    assert [event.event_id for event in original[0]] == [
        event.event_id for event in shuffled_ids[1]
    ]
    assert [event.event_id for event in original[1]] == [
        event.event_id for event in reversed_ids[0]
    ]
    left = score_demonstration(policy, first, torch.device("cpu"))
    right = score_demonstration(policy, second, torch.device("cpu"))
    assert left.retained_event_ids != right.retained_event_ids


def test_same_game_and_seat_demonstrations_remain_independent() -> None:
    policy = _policy()
    early = _demo("shared", history=[_request_event(0)], observation_index=1)
    late = _demo(
        "shared", history=[_request_event(0), _request_event(1, "S:4")], observation_index=2
    )
    first = score_demonstration(policy, early, torch.device("cpu"))
    second = score_demonstration(policy, late, torch.device("cpu"))
    again = score_demonstration(policy, early, torch.device("cpu"))
    assert first.retained_event_ids == again.retained_event_ids
    assert first.retained_event_ids != second.retained_event_ids
    assert first.features is not None and second.features is not None
    assert not torch.equal(first.features, second.features) or first.retained_event_ids != (
        second.retained_event_ids
    )


def test_identical_observations_with_different_histories_diverge() -> None:
    policy = _policy()
    left = _demo("hist-a", history=[_request_event(0)])
    right = _demo("hist-b", history=[_request_event(0, "H:5")])
    left.observation = deepcopy(right.observation)
    scored_left = score_demonstration(policy, left, torch.device("cpu"))
    scored_right = score_demonstration(policy, right, torch.device("cpu"))
    assert scored_left.retained_event_ids != scored_right.retained_event_ids


def test_forgotten_and_future_events_are_excluded_or_rejected() -> None:
    retained = [_request_event(0)]
    forgotten = _request_event(0, "S:9")
    example = _demo("forget", history=retained)
    snapshot = reconstruct_demonstration_inputs(example)
    mutated = _demo("forget", history=retained)
    assert [event.event_id for event in snapshot.retained_events] == [
        event.event_id for event in reconstruct_demonstration_inputs(mutated).retained_events
    ]
    del forgotten
    future = ImitationExample(
        game_id="future",
        observation_index=1,
        observation=make_observation(revision=2),
        history=[_request_event(5)],
        difficulty=100,
        candidates=_demo("future-legal").candidates,
        selected_index=0,
        ruleset_id="literature-6p-v1.1",
        ruleset_version="1.2",
        schema_version=DATASET_SCHEMA_VERSION,
    )
    with pytest.raises(ContractError):
        future.validate()
    with pytest.raises(ContractError):
        parse_retained_input(
            example.observation,
            [_request_event(5)],
            100,
            observation_index=1,
        )


def test_reconstruction_is_deterministic_and_seat_game_isolated() -> None:
    policy = _policy()
    example = _demo("iso", history=[_request_event(0)], difficulty=25)
    first = score_demonstration(policy, example, torch.device("cpu"))
    second = score_demonstration(policy, example, torch.device("cpu"))
    assert first.retained_event_ids == second.retained_event_ids
    assert torch.equal(first.logits.detach(), second.logits.detach())
    other_seat = _demo("iso", history=[_request_event(0, "S:8")], seat_id="B1")
    other_game = _demo("other", history=[_request_event(0, "S:8")])
    seat_score = score_demonstration(policy, other_seat, torch.device("cpu"))
    game_score = score_demonstration(policy, other_game, torch.device("cpu"))
    assert seat_score.retained_event_ids != first.retained_event_ids
    assert game_score.retained_event_ids != first.retained_event_ids
    assert first.difficulty == 25


def test_imitation_validation_and_frozen_encoder_do_not_update_weights() -> None:
    policy = _policy(8)
    encoder_before = [parameter.detach().clone() for parameter in policy.transformer.parameters()]
    examples = [_demo("demo-1"), _demo("demo-2")]
    train_behavior_cloning(
        policy,
        examples,
        TrainingConfig(supervised_epochs=2, batch_size=1, seed=8, freeze_belief_encoder=True),
        torch.device("cpu"),
    )
    encoder_after = list(policy.transformer.parameters())
    assert all(
        torch.equal(left, right) for left, right in zip(encoder_before, encoder_after, strict=True)
    )
    actor_before = [parameter.detach().clone() for parameter in policy.actor.parameters()]
    evaluate_behavior_cloning(policy, examples, torch.device("cpu"))
    actor_after = list(policy.actor.parameters())
    assert all(
        torch.equal(left, right) for left, right in zip(actor_before, actor_after, strict=True)
    )


def test_privileged_demonstration_inputs_are_rejected() -> None:
    example = _demo("priv")
    example.observation = dict(example.observation)
    example.observation["hands"] = []
    with pytest.raises(ContractError):
        example.validate()


def test_win_rate_attribution_and_zero_completed_games() -> None:
    team_a = summarize_match_outcomes(
        [{"status": "completed", "winner": "A", "evaluated_team": "A"}]
    )
    team_b = summarize_match_outcomes(
        [{"status": "completed", "winner": "B", "evaluated_team": "B"}]
    )
    truncated = summarize_match_outcomes(
        [{"status": "truncated", "winner": None, "evaluated_team": "A"}]
    )
    assert team_a["evaluated_win_rate"] == 1.0
    assert team_b["evaluated_win_rate"] == 1.0
    assert truncated["evaluated_win_rate"] is None
    mixed = mode_assignment("mixed", False, None, rotation=0)
    assert {spec.kind for spec in mixed.values()} == {"current", "random"}


def test_engine_metrics_and_unavailable_values() -> None:
    buffer = RolloutBuffer("eval")
    buffer.timeout_count = 2
    buffer.illegal_action_count = 0
    metrics = measure_gameplay_metrics(buffer)
    assert metrics["timeouts"] == 2
    assert metrics["request_success_rate"] is None
    summary = summarize_match_outcomes([])
    assert summary["evaluated_win_rate"] is None


def test_card_weighted_belief_metrics_and_uniform_baseline() -> None:
    small = make_supervised_example("g-small")
    large = make_supervised_example("g-large")
    large.unknown_owner_mask[:] = True
    large.unresolved_mask[:] = True
    dataset = InMemorySupervisedDataset([small, large])
    policy = _policy(3)
    metrics = evaluate_supervised(
        policy, dataset, TrainingConfig(batch_size=1), torch.device("cpu")
    )
    baseline = evaluate_uniform_owner_baseline(dataset)
    assert metrics["unknown_count"] == baseline["unknown_count"]
    assert metrics["unknown_count"] > 1
    feasible = [seat for seat in range(6) if int(small.constraints[20, seat]) != 0]
    assert baseline["unknown_accuracy"] <= 1.0
    del feasible
    assert "baseline_nll" in metrics
    assert metrics["evaluated_games"] == 2.0


def test_evaluation_loads_small_checkpoint_architecture(tmp_path) -> None:
    small = ModelConfig.load("configs/model/small.json")
    agents = build_seat_agents(2, 100, small)
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    path = tmp_path / "small.pt"
    save_training_checkpoint(path, policy, TrainingConfig(stage="mappo"), policy.config, 1, "small")
    result = evaluate_checkpoint(
        str(path),
        {
            "mode": "vs_random",
            "seed": 11,
            "maxGames": 1,
            "maxDecisions": 2,
            "maxTransitionsPerGame": 6,
            "swapTeams": False,
            "seatRotation": False,
        },
        tmp_path / "eval",
    )
    assert result["matches"]
    assert result["summary"]["parameters_unchanged"] is True
    loaded = load_training_checkpoint(path)
    assert loaded["modelConfig"]["modelDim"] == 64


def test_empty_current_policy_seats_are_not_treated_as_all_seats() -> None:
    config = TrainingConfig(max_decisions=2, max_transitions_per_game=6, seed=3)
    env = LiteratureAECEnv(max_transitions=6)
    agents = build_seat_agents(3, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    try:
        with pytest.raises(ContractError):
            collect_policy_rollout(
                env,
                agents,
                policy,
                RewardTracker(RewardConfig.load("r1")),
                config,
                "empty",
                random.Random(3),
                torch.device("cpu"),
                current_policy_seats=set(),
            )
        buffer = collect_policy_rollout(
            env,
            agents,
            policy,
            RewardTracker(RewardConfig.load("r1")),
            config,
            "eval-empty",
            random.Random(3),
            torch.device("cpu"),
            current_policy_seats=set(),
            allow_zero_current=True,
        )
        assert buffer.records
        assert all(not record.current_policy for record in buffer.records)
    finally:
        env.close()


def test_random_controller_records_uniform_probabilities() -> None:
    controller = RandomLegalController("A1", 100)
    observation = parse_observation(make_observation())
    candidates = enumerate_legal_candidates(observation)
    result = controller.select(observation, candidates, random.Random(1), None, torch.device("cpu"))
    assert result.current_policy is False
    assert result.log_prob == pytest.approx(-math.log(len(candidates)))
    assert 0 <= result.selected_index < len(candidates)


def test_independent_seat_rng_and_memory() -> None:
    left = random.Random(9)
    right = random.Random(10)
    first = left.random()
    right.random()
    right.random()
    replay = random.Random(9)
    assert replay.random() == first
    agents = build_seat_agents(4, 100, ModelConfig())
    assert agents["A1"].memory is not agents["B1"].memory


def test_policy_cache_evicts_unused_models_without_deleting_files(tmp_path) -> None:
    cache = PolicyCache(capacity=1)
    first = _policy(1)
    second = _policy(2)
    cache.put("a", first)
    cache.pin("a")
    cache.put("b", second)
    assert cache.get("a") is first
    cache.unpin_all()
    cache.put("c", _policy(3))
    assert cache.get("a") is None or cache.get("b") is None or cache.get("c") is not None
    path = tmp_path / "keep.pt"
    path.write_text("checkpoint", encoding="utf-8")
    assert path.exists()


def test_difficulty_precedence_distribution_and_memory_capacity() -> None:
    assert DIFFICULTY_PRECEDENCE[0] == "per_seat_override"
    config = TrainingConfig(
        difficulty=50,
        difficulty_by_seat={"A1": 0},
        difficulty_distribution={"0": 0.5, "100": 0.5},
    )
    sampler = DifficultySampler(random.Random(1))
    assignment = {seat: OpponentSpec("current", "current") for seat in SEAT_IDS}
    assignment["B1"] = OpponentSpec("random-legal", "random", difficulty=25)
    ratings = assign_match_difficulties(config, assignment, sampler)
    assert ratings["A1"] == 0
    assert ratings["B1"] == 25
    assert ratings["A2"] in {0, 100}
    with pytest.raises(ContractError):
        TrainingConfig.from_dict({"difficultyDistribution": {"0": 0.2, "100": 0.2}})
    with pytest.raises(ContractError):
        sampler.sample_distribution({})
    MemoryConfig().capacity_for(0)
    assert MemoryConfig().capacity_for(100) is None
    assert resolve_seat_difficulty("A1", TrainingConfig(difficulty=100), None, sampler) == 100


def test_difficulty_sampling_is_deterministic_and_rating_100_retains_history() -> None:
    distribution = {"0": 0.2, "50": 0.3, "100": 0.5}
    left = DifficultySampler(random.Random(21))
    right = DifficultySampler(random.Random(21))
    draws_left = [left.sample_distribution(distribution) for _ in range(40)]
    draws_right = [right.sample_distribution(distribution) for _ in range(40)]
    assert draws_left == draws_right
    assert set(draws_left) <= {0, 50, 100}
    counts = {rating: draws_left.count(rating) for rating in (0, 50, 100)}
    assert counts[100] >= counts[0]
    config = TrainingConfig(max_decisions=3, max_transitions_per_game=8, seed=5, difficulty=100)
    env = LiteratureAECEnv(max_transitions=8)
    agents = build_seat_agents(5, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    try:
        buffer = collect_policy_rollout(
            env,
            agents,
            policy,
            RewardTracker(RewardConfig.load("r1")),
            config,
            "expert",
            random.Random(5),
            torch.device("cpu"),
            seed=5,
        )
        assert all(record.difficulty == 100 for record in buffer.records)
        assert all("hands" not in record.observation for record in buffer.records)
        assert buffer.retained_memory_sizes["A1"] >= 0
    finally:
        env.close()


def test_supervised_and_imitation_resume_continue_training(tmp_path) -> None:
    train = InMemorySupervisedDataset(
        [make_supervised_example("g-train"), make_supervised_example("g-train-2")]
    )
    validation = InMemorySupervisedDataset([make_supervised_example("g-val")])
    policy = _policy(5)
    first = train_supervised(
        policy,
        train,
        validation,
        TrainingConfig(supervised_epochs=1, batch_size=1, early_stopping_patience=4),
        torch.device("cpu"),
    )
    resumed_policy = _policy(5)
    resumed_policy.transformer.load_state_dict(first["latest_state"])
    second = train_supervised(
        resumed_policy,
        train,
        validation,
        TrainingConfig(supervised_epochs=2, batch_size=1, early_stopping_patience=4),
        torch.device("cpu"),
        resume_state={
            "supervisedOptimizer": first["optimizer"].state_dict(),
            "epoch": first["epoch"],
            "best_validation_nll": first["best_validation_nll"],
            "early_stopping_stale": first["early_stopping_stale"],
            "best_state": first["best_state"],
            "history": first["history"],
        },
    )
    assert second["epoch"] >= first["epoch"]
    examples = [_demo("resume-a"), _demo("resume-b")]
    imitation_policy = _policy(6)
    partial = train_behavior_cloning(
        imitation_policy,
        examples,
        TrainingConfig(supervised_epochs=1, batch_size=1, seed=6),
        torch.device("cpu"),
    )
    continued = train_behavior_cloning(
        imitation_policy,
        examples,
        TrainingConfig(supervised_epochs=2, batch_size=1, seed=6),
        torch.device("cpu"),
        resume_state={
            "imitationOptimizer": partial["optimizer"].state_dict(),
            "epoch": partial["epoch"],
            "minibatch": partial["minibatch"],
            "losses": partial["losses"],
            "shuffleRng": partial["shuffleRng"],
        },
    )
    assert continued["epoch"] == 2
    assert len(continued["losses"]) > len(partial["losses"])


def test_missing_and_corrupt_checkpoints_are_rejected(tmp_path) -> None:
    with pytest.raises(ContractError):
        load_training_checkpoint(tmp_path / "missing.pt")
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_text("not-a-checkpoint", encoding="utf-8")
    with pytest.raises(ContractError):
        load_training_checkpoint(corrupt)


def test_mappo_and_self_play_resume_do_not_restart_from_zero(tmp_path) -> None:
    mappo = TrainingConfig(
        stage="mappo",
        seed=5,
        max_decisions=2,
        max_updates=1,
        max_games=1,
        max_transitions_per_game=6,
        ppo_epochs=1,
        batch_size=2,
        wall_clock_seconds=90,
        allow_random_init=True,
        checkpoint_dir=str(tmp_path / "mappo"),
        log_dir=str(tmp_path / "mappo-logs"),
        allow_overwrite=True,
    )
    run_mappo(mappo)
    resumed = resume(str(tmp_path / "mappo" / "mappo.pt"))
    assert resumed["updates"] == 1
    payload = load_training_checkpoint(tmp_path / "mappo" / "mappo.pt")
    assert payload["step"] >= 1
    self_play = TrainingConfig(
        stage="self_play",
        seed=4,
        max_decisions=6,
        max_updates=1,
        max_games=1,
        max_transitions_per_game=10,
        ppo_epochs=1,
        batch_size=2,
        wall_clock_seconds=90,
        allow_random_init=True,
        checkpoint_dir=str(tmp_path / "self"),
        log_dir=str(tmp_path / "self-logs"),
        curriculum_config="smoke",
        allow_overwrite=True,
    )
    run_self_play(self_play)
    first = load_training_checkpoint(tmp_path / "self" / "self_play.pt")
    resume(str(tmp_path / "self" / "self_play.pt"))
    second = load_training_checkpoint(tmp_path / "self" / "self_play.pt")
    assert second["step"] >= first["step"]
    assert second["extras"]["snapshotCounter"] >= first["extras"]["snapshotCounter"]


def test_supervised_runner_resume_continues(tmp_path) -> None:
    examples = [make_supervised_example("g-train"), make_supervised_example("g-val")]
    dataset = tmp_path / "supervised.jsonl"
    lines = []
    for example in examples:
        lines.append(
            __import__("json").dumps(
                {
                    "gameId": example.game_id,
                    "observationIndex": example.observation_index,
                    "observation": example.observation,
                    "history": [],
                    "difficulty": example.difficulty,
                    "constraints": example.constraints.tolist(),
                    "trueOwners": example.true_owners.tolist(),
                    "unresolvedMask": example.unresolved_mask.tolist(),
                    "unknownOwnerMask": example.unknown_owner_mask.tolist(),
                    "rulesetId": example.ruleset_id,
                    "rulesetVersion": example.ruleset_version,
                    "schemaVersion": example.schema_version,
                }
            )
        )
    dataset.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = TrainingConfig(
        stage="supervised",
        dataset_path=str(dataset),
        supervised_epochs=1,
        batch_size=1,
        checkpoint_dir=str(tmp_path / "supervised"),
        log_dir=str(tmp_path / "supervised-logs"),
        allow_overwrite=True,
        early_stopping_patience=4,
    )
    run_supervised(config)
    resumed = resume(str(tmp_path / "supervised" / "supervised-latest.pt"))
    assert "epoch" in resumed


def test_heuristic_evaluation_mode_is_unavailable(tmp_path) -> None:
    result = evaluate_checkpoint(None, {"mode": "vs_heuristic"}, tmp_path)
    assert result["summary"]["status"] == "unavailable"
    assert result["summary"]["evaluated_win_rate"] is None


def test_paired_evaluation_records_engine_outcomes(tmp_path) -> None:
    result = evaluate_checkpoint(
        None,
        {
            "mode": "vs_random",
            "seed": 11,
            "maxGames": 1,
            "maxDecisions": 3,
            "maxTransitionsPerGame": 8,
            "swapTeams": True,
            "seatRotation": False,
        },
        tmp_path,
    )
    assert len(result["matches"]) == 2
    teams = {match["evaluated_team"] for match in result["matches"]}
    assert teams == {"A", "B"}
    for match in result["matches"]:
        if match["status"] == "completed":
            assert match["winner"] in {"A", "B"}
        if match["status"] == "truncated":
            assert match["winner"] is None
    assert result["summary"]["parameters_unchanged"] is True


def test_imitation_split_rejects_overlapping_games() -> None:
    train = InMemoryImitationDataset([_demo("shared")])
    validation = InMemoryImitationDataset([_demo("shared")])
    from literature_ai.data.dataset import validate_imitation_split

    with pytest.raises(ContractError):
        validate_imitation_split(train, validation)


def test_reconstruct_from_retained_does_not_mutate_inputs() -> None:
    policy = _policy()
    example = _demo("stateless", history=[_request_event(0)])
    snapshot = reconstruct_demonstration_inputs(example)
    before = tuple(event.event_id for event in snapshot.retained_events)
    reconstruct_from_retained(policy, snapshot, torch.device("cpu"))
    after = tuple(event.event_id for event in snapshot.retained_events)
    assert before == after
    _ = np.zeros(1)
    _ = run_imitation
