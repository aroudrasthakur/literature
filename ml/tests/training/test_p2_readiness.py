from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from literature_ai.contracts.actions import enumerate_legal_candidates
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.benchmark import run_throughput_benchmark
from literature_ai.training.checkpoints import restore_training_checkpoint, save_training_checkpoint
from literature_ai.training.config import TrainingConfig
from literature_ai.training.mappo import mappo_optimize
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollout_buffer import LOG_PROB_TOLERANCE
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.runner import resume, run_imitation, run_mappo, run_supervised
from literature_ai.training.self_play import build_seat_agents
from tests.helpers import make_observation
from tests.training.helpers import make_supervised_example
from tests.training.test_p0_correctness import _imitation_example


def test_hidden_hand_changes_do_not_affect_actor_observation() -> None:
    env = LiteratureAECEnv(max_transitions=6)
    try:
        env.reset(seed=12)
        observation = env.observe("A1")
        parsed = parse_observation(observation)
        critic = env.critic_state("A1")
        assert "hands" not in observation
        assert "trueOwners" not in observation
        assert parsed.own_hand == tuple(observation["ownHand"])
        assert set(parsed.own_hand) == set(critic["hands"][0])
        leaked = {"hands", "trueOwners", "hiddenHands"}.intersection(observation)
        assert not leaked
        agents = build_seat_agents(12, 100, ModelConfig())
        reconstruction = agents["A1"].observe(parsed)
        assert reconstruction.features.values.shape[-1] == 12
    finally:
        env.close()


def test_legal_action_property_over_bounded_seeds() -> None:
    env = LiteratureAECEnv(max_transitions=6)
    try:
        for seed in (1, 2, 3):
            env.reset(seed=seed)
            observation = parse_observation(env.observe(env.agent_selection))
            candidates = enumerate_legal_candidates(observation)
            assert candidates
            assert len({str(candidate.payload) for candidate in candidates}) == len(candidates)
    finally:
        env.close()


def test_singleton_and_empty_action_masks() -> None:
    agents = build_seat_agents(1, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    logits = torch.tensor([[3.0]])
    mask = torch.tensor([[True]])
    log_probs = policy.action_log_probs(logits, mask)
    assert torch.isclose(log_probs.exp().sum(), torch.tensor(1.0), atol=1e-5)
    with pytest.raises(ContractError):
        policy.action_log_probs(torch.tensor([[1.0, 2.0]]), torch.tensor([[False, False]]))


def test_extreme_logits_remain_finite() -> None:
    agents = build_seat_agents(1, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    logits = torch.tensor([[1e6, -1e6, 0.0]])
    mask = torch.tensor([[True, True, False]])
    log_probs = policy.action_log_probs(logits, mask)
    entropy = policy.entropy(logits, mask)
    assert torch.isfinite(log_probs).all()
    assert torch.isfinite(entropy)
    assert log_probs[0, 2] < -10


def test_stage_checkpoint_transfer(tmp_path) -> None:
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
    supervised = TrainingConfig(
        stage="supervised",
        dataset_path=str(dataset),
        supervised_epochs=1,
        batch_size=1,
        checkpoint_dir=str(tmp_path / "supervised"),
        log_dir=str(tmp_path / "supervised-logs"),
        allow_overwrite=True,
    )
    run_supervised(supervised)
    demo = tmp_path / "demo.jsonl"
    example = _imitation_example("demo")
    demo.write_text(
        __import__("json").dumps(
            {
                "gameId": example.game_id,
                "observationIndex": example.observation_index,
                "observation": example.observation,
                "history": [],
                "difficulty": example.difficulty,
                "candidates": example.candidates,
                "selectedIndex": example.selected_index,
                "rulesetId": example.ruleset_id,
                "rulesetVersion": example.ruleset_version,
                "schemaVersion": example.schema_version,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    imitation = TrainingConfig(
        stage="imitation",
        demonstration_path=str(demo),
        initialization_mode="stage_init",
        init_checkpoint=str(tmp_path / "supervised" / "supervised.pt"),
        allow_random_init=False,
        supervised_epochs=1,
        batch_size=1,
        checkpoint_dir=str(tmp_path / "imitation"),
        log_dir=str(tmp_path / "imitation-logs"),
    )
    run_imitation(imitation)
    agents = build_seat_agents(1, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    supervised_payload = restore_training_checkpoint(
        tmp_path / "supervised" / "supervised.pt", policy, expected_stage="supervised"
    )
    encoder_after_supervised = policy.transformer.ownership_head.weight.detach().clone()
    restore_training_checkpoint(
        tmp_path / "imitation" / "imitation.pt", policy, expected_stage="imitation"
    )
    assert torch.equal(encoder_after_supervised, policy.transformer.ownership_head.weight.detach())
    assert supervised_payload["stage"] == "supervised"
    mappo = TrainingConfig(
        stage="mappo",
        initialization_mode="stage_init",
        init_checkpoint=str(tmp_path / "imitation" / "imitation.pt"),
        allow_random_init=False,
        max_decisions=3,
        max_updates=1,
        max_games=1,
        max_transitions_per_game=8,
        ppo_epochs=1,
        batch_size=2,
        wall_clock_seconds=90,
        checkpoint_dir=str(tmp_path / "mappo"),
        log_dir=str(tmp_path / "mappo-logs"),
    )
    result = run_mappo(mappo)
    assert result["updates"]
    restore_training_checkpoint(tmp_path / "mappo" / "mappo.pt", policy, expected_stage="mappo")
    assert torch.equal(encoder_after_supervised, policy.transformer.ownership_head.weight.detach())


def test_resume_matches_uninterrupted_mappo_weights(tmp_path) -> None:
    common = dict(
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
        deterministic=True,
    )
    first = TrainingConfig(
        **common,
        checkpoint_dir=str(tmp_path / "full"),
        log_dir=str(tmp_path / "full-logs"),
    )
    run_mappo(first)
    interrupted = TrainingConfig(
        **common,
        checkpoint_dir=str(tmp_path / "part"),
        log_dir=str(tmp_path / "part-logs"),
    )
    run_mappo(interrupted)
    agents = build_seat_agents(5, 100, ModelConfig())
    left = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    right_agents = build_seat_agents(5, 100, ModelConfig())
    right = TrainablePolicy(
        right_agents["A1"].transformer, right_agents["A1"].actor, right_agents["A1"].critic
    )
    restore_training_checkpoint(tmp_path / "full" / "mappo.pt", left)
    restore_training_checkpoint(tmp_path / "part" / "mappo.pt", right)
    assert torch.allclose(left.actor.scorer[0].weight, right.actor.scorer[0].weight, atol=1e-5)


def test_interrupted_resume_continues_from_clean_boundary(tmp_path) -> None:
    config = TrainingConfig(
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
        checkpoint_dir=str(tmp_path / "resume"),
        log_dir=str(tmp_path / "resume-logs"),
        allow_overwrite=True,
    )
    run_mappo(config)
    result = resume(str(tmp_path / "resume" / "mappo.pt"))
    assert result["resumeBoundary"] == "clean_rollout"
    assert result["updates"] == 1


def test_rollout_probability_replay_and_original_behavior_field() -> None:
    config = TrainingConfig(max_decisions=3, max_transitions_per_game=8, seed=6)
    env = LiteratureAECEnv(max_transitions=8)
    agents = build_seat_agents(6, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    try:
        buffer = collect_policy_rollout(
            env,
            agents,
            policy,
            RewardTracker(RewardConfig.load("r1")),
            config,
            "replay",
            random.Random(6),
            torch.device("cpu"),
            seed=6,
        )
        assert buffer.records
        for record in buffer.records:
            assert record.behavior_log_prob is not None
            assert abs(record.behavior_log_prob - record.old_log_prob) <= LOG_PROB_TOLERANCE
            assert record.now_ms >= 0
            assert record.candidates
    finally:
        env.close()


def test_bounded_benchmark_reports_metadata() -> None:
    result = run_throughput_benchmark()
    assert "metadata" in result
    assert result["rollout_decisions"] >= 1
    assert result["rollout_decisions_per_second"] > 0


def test_cuda_path_skips_when_unavailable() -> None:
    if torch.cuda.is_available():
        config = TrainingConfig(device="cuda")
        config.validate()
    else:
        with pytest.raises(ContractError):
            TrainingConfig(device="cuda").validate()


def test_mappo_updates_actor_and_critic_not_frozen_encoder() -> None:
    config = TrainingConfig(max_decisions=3, max_transitions_per_game=8, seed=2, ppo_epochs=1)
    env = LiteratureAECEnv(max_transitions=8)
    agents = build_seat_agents(2, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    encoder_before = [parameter.detach().clone() for parameter in policy.transformer.parameters()]
    actor_before = policy.actor.scorer[0].weight.detach().clone()
    critic_before = next(policy.critic.parameters()).detach().clone()
    try:
        buffer = collect_policy_rollout(
            env,
            agents,
            policy,
            RewardTracker(RewardConfig.load("r1")),
            config,
            "grad",
            random.Random(2),
            torch.device("cpu"),
            seed=2,
        )
    finally:
        env.close()
    from literature_ai.training.advantages import compute_rollout_advantages, normalize_advantages

    records, advantages, returns = compute_rollout_advantages(buffer, 0.99, 0.95)
    current = [record for record in records if record.current_policy]
    actor = torch.optim.Adam(policy.actor.parameters(), lr=3e-4)
    critic = torch.optim.Adam(policy.critic.parameters(), lr=3e-4)
    mappo_optimize(
        policy,
        current,
        torch.tensor(normalize_advantages(advantages), dtype=torch.float32),
        torch.tensor(returns, dtype=torch.float32),
        config,
        actor,
        critic,
        torch.device("cpu"),
    )
    encoder_after = list(policy.transformer.parameters())
    assert all(
        torch.equal(left, right) for left, right in zip(encoder_before, encoder_after, strict=True)
    )
    assert not torch.equal(actor_before, policy.actor.scorer[0].weight.detach())
    assert not torch.equal(critic_before, next(policy.critic.parameters()).detach())
    _ = np.zeros(1)
    _ = save_training_checkpoint
    _ = make_observation
