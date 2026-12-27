from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.environments.bridge import EngineBridge
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training.checkpoints import (
    load_training_checkpoint,
    restore_training_checkpoint,
    save_training_checkpoint,
)
from literature_ai.training.config import TrainingConfig
from literature_ai.training.curriculum import (
    CurriculumConfig,
    CurriculumScheduler,
    load_scenario_fixtures,
)
from literature_ai.training.imitation import Demonstration, behavior_cloning_loss
from literature_ai.training.mappo import recompute_record_outputs
from literature_ai.training.population import OpponentPopulation, OpponentSpec
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollout_buffer import LOG_PROB_TOLERANCE, DecisionRecord, RolloutBuffer
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import (
    RandomLegalAgent,
    assign_match_controllers,
    build_seat_agents,
    current_policy_seats,
    rotate_seats,
)


def test_engine_bridge_reset_observe_and_legal_action() -> None:
    bridge = EngineBridge()
    try:
        status = bridge.reset(11, "bridge-test")
        assert status["rulesetVersion"] == "1.2"
        observation = bridge.observe("A1")
        parsed = parse_observation(observation)
        assert parsed.player_id == "A1"
        assert "hands" not in observation
        critic = bridge.critic("A1")
        assert len(critic["trueOwners"]) == 54
        eligible = status["eligibleSeats"]
        assert eligible
        legal = bridge.legal(eligible[0])
        assert legal["kind"] != "none"
        first = bridge.legal(eligible[0])
        second = bridge.legal(eligible[0])
        assert first == second
    finally:
        bridge.close()


def test_timer_transition_uses_logical_clock() -> None:
    bridge = EngineBridge()
    try:
        status = bridge.reset(3, "timer-test")
        assert status["deadline"]
        bridge.advance_clock()
        after = bridge.timer()
        assert after["transitions"] == 1
        assert after["nowMs"] >= status["deadline"]["expiresAtMs"]
    finally:
        bridge.close()


def test_player_observation_does_not_include_critic_state() -> None:
    env = LiteratureAECEnv(max_transitions=8)
    try:
        env.reset(seed=4)
        observation = env.observe(env.agent_selection)
        assert "hands" not in observation
        assert "trueOwners" not in observation["public"]
        critic = env.critic_state(env.agent_selection)
        assert "hands" in critic
        public_state = env.state()
        assert "hands" not in public_state
        last = env.last()
        assert last[0]["playerId"] == env.agent_selection
    finally:
        env.close()


def test_seeded_reset_is_reproducible() -> None:
    env = LiteratureAECEnv(max_transitions=8)
    try:
        env.reset(seed=21)
        first = env.observe("A1")["ownHand"]
        env.reset(seed=21)
        second = env.observe("A1")["ownHand"]
        assert first == second
    finally:
        env.close()


def test_rollout_records_current_policy_decisions_and_replays_log_probs() -> None:
    config = TrainingConfig(max_decisions=4, max_transitions_per_game=12, seed=5)
    env = LiteratureAECEnv(max_transitions=12)
    agents = build_seat_agents(5, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    try:
        buffer = collect_policy_rollout(
            env,
            agents,
            policy,
            RewardTracker(RewardConfig.load("r1")),
            config,
            "smoke-policy",
            random.Random(5),
            torch.device("cpu"),
        )
        assert buffer.records
        assert all(record.current_policy for record in buffer.records)
        first = buffer.records[0]
        assert first.candidates
        assert first.selected_index < len(first.candidates)
        policy.set_eval_mode()
        recomputed, _entropy, _values = recompute_record_outputs(
            policy, buffer.current_policy_records(), torch.device("cpu")
        )
        stored = torch.tensor([record.old_log_prob for record in buffer.current_policy_records()])
        assert torch.max(torch.abs(recomputed - stored)) <= LOG_PROB_TOLERANCE
    finally:
        env.close()


def test_historical_opponents_are_excluded_from_current_policy() -> None:
    population = OpponentPopulation()
    population.add(OpponentSpec("current", "current"))
    population.add(OpponentSpec("random-1", "random"))
    assignment = assign_match_controllers(population, 0)
    controlled = current_policy_seats(assignment)
    assert "A1" in assignment
    assert controlled != set(assignment)


def test_rollout_rejects_policy_version_and_memory_mismatches() -> None:
    buffer = RolloutBuffer("v1")
    record = DecisionRecord(
        game_id="g",
        seat_id="A1",
        team_id="A",
        policy_version="v2",
        decision_index=0,
        transition_index=0,
        observation={},
        memory_event_ids=("e1",),
        retained_events=(),
        forgotten_request=False,
        constraints=np.zeros((54, 6)),
        ownership=np.zeros((54, 6)),
        set_beliefs=np.zeros((9, 3)),
        set_available=np.zeros(9, dtype=bool),
        features=np.zeros((6, 9, 12)),
        candidates=[{"type": "START_DECLARATION"}],
        action_mask=np.array([True]),
        selected_index=0,
        old_log_prob=-0.1,
        old_value=0.0,
        critic_input={},
    )
    with pytest.raises(ContractError):
        buffer.add(record)
    record.policy_version = "v1"
    with pytest.raises(ContractError):
        buffer.add(record)


def test_behavior_cloning_rejects_privileged_and_illegal_actions() -> None:
    demo = Demonstration(
        logits=torch.tensor([0.1, 0.2]),
        mask=torch.tensor([True, False]),
        selected_index=1,
        candidate_order=("a", "b"),
    )
    with pytest.raises(ContractError):
        behavior_cloning_loss(demo)
    privileged = Demonstration(
        logits=torch.tensor([0.1, 0.2]),
        mask=torch.tensor([True, True]),
        selected_index=0,
        candidate_order=("a", "b"),
        privileged=True,
    )
    with pytest.raises(ContractError):
        privileged.validate()


def test_curriculum_population_and_random_agent_interfaces() -> None:
    curriculum = CurriculumScheduler(CurriculumConfig.load("smoke"))
    assert curriculum.next_mode(0.99) == "self_play"
    fixtures = load_scenario_fixtures("configs/curriculum/fixtures.json")
    assert fixtures
    population = OpponentPopulation()
    population.add(OpponentSpec("random-1", "random"))
    population.add(OpponentSpec("current", "current"))
    assert population.sample(0).kind == "random"
    assert rotate_seats(1)[0] == "B1"
    env = LiteratureAECEnv(max_transitions=4)
    try:
        env.reset(seed=8)
        agent = RandomLegalAgent(env.agent_selection, random.Random(8))
        action = agent.select_action(env.observe(env.agent_selection))
        assert action is not None
        env.step(action)
    finally:
        env.close()


def test_training_checkpoint_round_trip(tmp_path) -> None:
    agents = build_seat_agents(2, 100, ModelConfig())
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    path = tmp_path / "train.pt"
    save_training_checkpoint(
        path,
        policy,
        TrainingConfig(),
        policy.config,
        step=3,
        policy_version="ckpt",
    )
    payload = load_training_checkpoint(path)
    assert payload["step"] == 3
    assert payload["resumeBoundary"] == "completed_epoch"
    assert payload["rulesetVersion"] == "1.2"
    before = policy.actor.scorer[0].weight.detach().clone()
    with torch.no_grad():
        policy.actor.scorer[0].weight.add_(1.0)
    restore_training_checkpoint(path, policy)
    assert torch.equal(before, policy.actor.scorer[0].weight.detach())
