"""Split isolation, eligible owners, constraint checks, seeds and privileged inputs."""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from literature_ai.contracts.catalog import CARD_IDS, cards_in_set
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.data.collate import collate_supervised
from literature_ai.data.dataset import (
    InMemorySupervisedDataset,
    load_imitation_jsonl,
    load_supervised_jsonl,
)
from literature_ai.data.training_view import (
    TrainingViewExample,
    eligible_owners,
    parse_actor_input,
    parse_training_view,
)
from literature_ai.environments.pettingzoo_env import LiteratureAECEnv
from literature_ai.models.config import ModelConfig
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.training import runner
from literature_ai.training.checkpoints import load_training_checkpoint
from literature_ai.training.config import TrainingConfig
from literature_ai.training.imitation import score_demonstration, train_behavior_cloning
from literature_ai.training.mappo import auxiliary_ownership_loss
from literature_ai.training.observability import ObservabilityConfig, uploaded_metadata
from literature_ai.training.rewards import RewardConfig, RewardTracker
from literature_ai.training.rollouts import collect_policy_rollout
from literature_ai.training.self_play import build_seat_agents
from literature_ai.training.supervised import (
    evaluate_supervised,
    evaluate_uniform_owner_baseline,
    expected_calibration_error,
    masked_ownership_loss,
    train_supervised,
)
from tests.training.helpers import make_supervised_example
from tests.training.view_helpers import make_training_view

CPU = torch.device("cpu")
SEED = "5eed" * 16
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    ),
]


def small_policy(seed: int = 3) -> TrainablePolicy:
    agent = build_seat_agents(seed, 100, ModelConfig.load("configs/model/small.json"))["A1"]
    return TrainablePolicy(agent.transformer, agent.actor, agent.critic)


def random_view(rng: random.Random, game: str = "g", split: str = "train") -> dict[str, Any]:
    """A consistent random table: resolved sets, empty seats and all owners."""
    payload = make_training_view(game, split=split, include_private=False)
    awarded = rng.sample(range(1, 10), rng.randint(0, 7))
    resolved = {card for set_id in awarded for card in cards_in_set(set_id)}
    holders = [0, *rng.sample(range(1, 6), rng.randint(1, 5))]
    owners = [None if card in resolved else rng.choice(holders) for card in CARD_IDS]
    table = payload["input"]["table"]
    table["cardCounts"] = [owners.count(seat) for seat in range(6)]
    table["awardedSets"] = [{"setId": set_id, "winner": "own"} for set_id in awarded]
    payload["input"]["ownHand"] = [
        card for card, owner in zip(CARD_IDS, owners, strict=True) if owner == 0
    ]
    payload["targets"]["owners"] = owners
    payload["targets"]["unknownMask"] = [owner not in (None, 0) for owner in owners]
    return payload


def random_dataset(seed: int, count: int = 40) -> InMemorySupervisedDataset:
    rng = random.Random(seed)
    views = [parse_training_view(random_view(rng, f"g{index}")) for index in range(count)]
    return InMemorySupervisedDataset([view for view in views if view.unknown_mask.any()])


def write(path: Path, rows: list[dict[str, Any]]) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def mixed_rows(train: int = 4) -> list[dict[str, Any]]:
    """Records of all three splits, interleaved."""
    rows = [make_training_view(f"train-{index}") for index in range(train)]
    rows[1:1] = [make_training_view("val-0", split="validation")]
    rows[2:2] = [make_training_view(f"test-{index}", split="test") for index in range(3)]
    return rows


def stage_config(tmp_path: Path, stage: str, path: str, **changes: Any) -> TrainingConfig:
    options: dict[str, Any] = {
        "stage": stage,
        "supervised_epochs": 2,
        "batch_size": 2,
        "early_stopping_patience": 5,
        "model_config_path": "configs/model/small.json",
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "log_dir": str(tmp_path / "logs"),
        "allow_overwrite": True,
    }
    if stage == "supervised":
        options["dataset_path"] = path
    else:
        options |= {"demonstration_path": path, "allow_random_init": True}
    return TrainingConfig(**{**options, **changes})


RUN = {"supervised": runner.run_supervised, "imitation": runner.run_imitation}


# Splits


@pytest.mark.parametrize("stage", ["supervised", "imitation"])
@pytest.mark.parametrize("separate_validation", [False, True])
def test_stages_train_and_select_only_on_their_splits(
    tmp_path, monkeypatch, stage, separate_validation
) -> None:
    """The same full export is given for every path, as with the pilot directory."""
    path = write(tmp_path / "all.jsonl", mixed_rows())
    seen: dict[str, set[str]] = {"train": set(), "validation": set()}
    if stage == "supervised":
        original = runner.train_supervised

        def spy(policy, train, validation, *args, **options):
            seen["train"] |= train.game_ids()
            seen["validation"] |= validation.game_ids()
            return original(policy, train, validation, *args, **options)

        monkeypatch.setattr(runner, "train_supervised", spy)
        paths = {"validation_dataset_path": path} if separate_validation else {}
    else:
        train_original = runner.train_behavior_cloning
        evaluate_original = runner.evaluate_behavior_cloning

        def spy_train(policy, examples, *args, **options):
            seen["train"] |= {example.game_id for example in examples}
            return train_original(policy, examples, *args, **options)

        def spy_evaluate(policy, examples, *args):
            seen["validation"] |= {example.game_id for example in examples}
            return evaluate_original(policy, examples, *args)

        monkeypatch.setattr(runner, "train_behavior_cloning", spy_train)
        monkeypatch.setattr(runner, "evaluate_behavior_cloning", spy_evaluate)
        paths = {"validation_demonstration_path": path} if separate_validation else {}
    RUN[stage](stage_config(tmp_path, stage, path, **paths))
    assert seen["train"] == {f"train-{index}" for index in range(4)}
    expected = {"val-0"} if stage == "supervised" or separate_validation else set()
    assert seen["validation"] == expected


@pytest.mark.parametrize("stage", ["supervised", "imitation"])
def test_held_out_records_do_not_change_the_result(tmp_path, stage) -> None:
    weights = []
    for name, rows in (
        ("with", mixed_rows()),
        ("without", [row for row in mixed_rows() if row["split"] != "test"]),
    ):
        folder = tmp_path / name
        folder.mkdir()
        path = write(folder / "views.jsonl", rows)
        RUN[stage](stage_config(folder, stage, path))
        saved = load_training_checkpoint(folder / "checkpoints" / f"{stage}.pt")
        assert not [
            game
            for game in json.dumps(saved["extras"], default=str).split('"')
            if game.startswith("test-")
        ]
        weights.append({**saved["transformer"], **saved["actor"]})
    assert weights[0].keys() == weights[1].keys()
    assert all(torch.equal(weights[0][key], weights[1][key]) for key in weights[0])


@pytest.mark.parametrize("wrong", ["validation", "test"])
def test_trainers_refuse_records_from_another_split(wrong) -> None:
    good = parse_training_view(make_training_view("good"))
    bad = parse_training_view(make_training_view("bad", split=wrong))
    selection = InMemorySupervisedDataset(
        [parse_training_view(make_training_view("v", split="validation"))]
    )
    policy, config = small_policy(), TrainingConfig()
    with pytest.raises(ContractError, match=f"{wrong} split"):
        train_supervised(policy, InMemorySupervisedDataset([good, bad]), selection, config, CPU)
    with pytest.raises(ContractError, match=f"{wrong} split"):
        train_behavior_cloning(policy, [good, bad], config, CPU)


@pytest.mark.parametrize("wrong", ["train", "test"])
def test_model_selection_refuses_other_splits(wrong) -> None:
    train = InMemorySupervisedDataset([parse_training_view(make_training_view("a"))])
    selection = InMemorySupervisedDataset(
        [parse_training_view(make_training_view("b", split=wrong))]
    )
    with pytest.raises(ContractError, match=f"{wrong} split"):
        train_supervised(small_policy(), train, selection, TrainingConfig(), CPU)


@pytest.mark.parametrize("other", ["validation", "test"])
def test_a_deal_group_in_two_splits_is_refused(tmp_path, other) -> None:
    rows = [make_training_view("a", "deal"), make_training_view("b", "deal", split=other)]
    path = write(tmp_path / "views.jsonl", rows)
    for load in (load_supervised_jsonl, load_imitation_jsonl):
        with pytest.raises(ContractError, match="crosses splits"):
            load(path, "train")


def test_a_missing_split_is_reported(tmp_path) -> None:
    path = write(tmp_path / "views.jsonl", [make_training_view("a", split="test")])
    for load in (load_supervised_jsonl, load_imitation_jsonl):
        with pytest.raises(ContractError, match="empty for split train"):
            load(path, "train")
        assert len(load(path, "test")) == 1


def test_imitation_overlap_is_found_before_training(tmp_path, monkeypatch) -> None:
    train = write(tmp_path / "a.jsonl", [make_training_view("a", "deal")])
    validation = write(tmp_path / "b.jsonl", [make_training_view("b", "deal", split="validation")])
    monkeypatch.setattr(
        runner, "train_behavior_cloning", lambda *_a, **_k: pytest.fail("training started")
    )
    with pytest.raises(ContractError, match="deal-group split leakage"):
        runner.run_imitation(
            stage_config(tmp_path, "imitation", train, validation_demonstration_path=validation)
        )


def test_validation_cannot_reuse_games_from_the_previous_stage(tmp_path) -> None:
    """A second export with other splits must not validate on pretraining games."""
    first = write(tmp_path / "first.jsonl", mixed_rows())
    runner.run_supervised(stage_config(tmp_path, "supervised", first))
    second = write(
        tmp_path / "second.jsonl",
        [make_training_view("new"), make_training_view("train-0", split="validation")],
    )
    config = stage_config(
        tmp_path,
        "imitation",
        second,
        validation_demonstration_path=second,
        init_checkpoint=str(tmp_path / "checkpoints" / "supervised.pt"),
        initialization_mode="stage_init",
    )
    with pytest.raises(ContractError, match="1 validation games were already used"):
        runner.run_imitation(config)


# Eligibility and masks


def without_unknown_cards(game: str) -> dict[str, Any]:
    payload = make_training_view(game, include_private=False)
    payload["input"]["ownHand"] = [card for card in CARD_IDS if card not in cards_in_set(1)]
    payload["input"]["table"]["awardedSets"] = [{"setId": 1, "winner": "own"}]
    payload["input"]["table"]["cardCounts"] = [48, 0, 0, 0, 0, 0]
    payload["targets"]["owners"] = [None if card in cards_in_set(1) else 0 for card in CARD_IDS]
    payload["targets"]["unknownMask"] = [False] * 54
    return payload


def test_ineligible_and_empty_records_are_left_out(tmp_path) -> None:
    ineligible = make_training_view("ineligible")
    ineligible["provenance"] = "scripted"
    ineligible["metadata"]["eligibility"] = dict.fromkeys(
        ("ownership", "imitation", "value"), False
    )
    rows = [without_unknown_cards("finished"), ineligible, make_training_view("good")]
    rows.append(make_training_view("v", split="validation"))
    path = write(tmp_path / "views.jsonl", rows)
    owners = load_supervised_jsonl(path, "train")
    assert (owners.game_ids(), owners.records_seen) == ({"good"}, 3)
    actions = load_imitation_jsonl(path, "train")
    assert (actions.game_ids(), actions.records_seen) == ({"finished", "good"}, 3)
    # Before the filter, a batch holding only the first record stopped the run.
    result = runner.run_supervised(stage_config(tmp_path, "supervised", path, batch_size=1))
    assert result["global_step"] == 2
    bad = InMemorySupervisedDataset([parse_training_view(rows[0])])
    refused = [parse_training_view(ineligible)]
    good = InMemorySupervisedDataset([parse_training_view(rows[-1])])
    with pytest.raises(ContractError, match="ineligible record"):
        train_supervised(small_policy(), bad, good, TrainingConfig(), CPU)
    with pytest.raises(ContractError, match="ineligible record"):
        train_behavior_cloning(small_policy(), refused, TrainingConfig(), CPU)


@pytest.mark.parametrize("provenance", ["natural", "authored_deal", "branch", "scripted"])
def test_a_parsed_record_stays_valid(tmp_path, provenance) -> None:
    natural = provenance == "natural"
    payload = make_training_view("record")
    payload["provenance"] = provenance
    payload["metadata"]["eligibility"] = dict.fromkeys(("ownership", "imitation", "value"), natural)
    view = parse_training_view(payload)
    assert view.provenance == provenance
    view.validate()
    InMemorySupervisedDataset([view])
    # It must not pass as natural play either.
    payload["metadata"]["eligibility"] = dict.fromkeys(
        ("ownership", "imitation", "value"), not natural
    )
    with pytest.raises(ContractError, match="eligibility"):
        parse_training_view(payload)
    path = write(tmp_path / "views.jsonl", [make_training_view("good")])
    assert load_supervised_jsonl(path)[0].provenance == "natural"


def mark_known(row: dict[str, Any]) -> None:
    row["targets"]["unknownMask"][20] = False


def mark_own_card_unknown(row: dict[str, Any]) -> None:
    row["targets"]["unknownMask"][0] = True


def drop_label(row: dict[str, Any]) -> None:
    row["targets"]["owners"][20] = None


def label_self(row: dict[str, Any]) -> None:
    row["targets"]["owners"][20] = 0


def empty_the_owner(row: dict[str, Any]) -> None:
    row["input"]["table"]["cardCounts"][1] = 0


def resolve_a_set(row: dict[str, Any]) -> None:
    row["input"]["table"]["awardedSets"] = [{"setId": 5, "winner": "own"}]


@pytest.mark.parametrize(
    "damage",
    [mark_known, mark_own_card_unknown, drop_label, label_self, empty_the_owner, resolve_a_set],
)
def test_labels_that_contradict_the_table_are_refused(damage) -> None:
    payload = make_training_view()
    damage(payload)
    with pytest.raises(ContractError):
        parse_training_view(payload)


def test_eligible_owners_match_a_direct_reading_of_the_table() -> None:
    rng = random.Random(1)
    for _ in range(60):
        payload = random_view(rng)
        eligible = eligible_owners(payload["input"])
        counts = payload["input"]["table"]["cardCounts"]
        for index, card in enumerate(CARD_IDS):
            owner = payload["targets"]["owners"][index]
            if owner is None:
                expected = []
            elif card in payload["input"]["ownHand"]:
                expected = [0]
            else:
                expected = [seat for seat in range(1, 6) if counts[seat]]
            assert np.flatnonzero(eligible[index]).tolist() == expected


def test_eligible_owners_are_sound_in_real_games() -> None:
    """The engine's true owner is always eligible, from every seat."""
    env = LiteratureAECEnv(max_transitions=60)
    rng = random.Random(4)
    checked = 0
    try:
        for seed in (3, 8):
            env.reset(seed=seed)
            while env.agents:
                owners = np.asarray(env.critic_state("A1")["trueOwners"])
                for index, seat in enumerate(SEAT_IDS):
                    actor_input = parse_actor_input(env.actor_input(seat))
                    eligible = eligible_owners(actor_input)
                    cards = np.flatnonzero(owners >= 0)
                    assert eligible[cards, (owners[cards] - index) % 6].all()
                    assert not eligible[owners < 0].any()
                    checked += 1
                actions = env.legal_candidates(env.agent_selection)
                env.step(rng.choice(actions).payload if actions else None)
    finally:
        env.close()
    assert checked > 300


# Uniform baseline


def test_opening_baseline_has_five_owners() -> None:
    dataset = InMemorySupervisedDataset([parse_training_view(make_training_view())])
    baseline = evaluate_uniform_owner_baseline(dataset)
    assert baseline["unknown_count"] == 45
    assert baseline["nll"] == pytest.approx(math.log(5))
    assert baseline["unknown_accuracy"] == pytest.approx(0.2)
    assert baseline["brier"] == pytest.approx(0.8)
    assert baseline["ece"] == pytest.approx(0.0, abs=1e-12)


def test_baseline_matches_a_card_by_card_calculation() -> None:
    dataset = random_dataset(2)
    hits, losses, briers, sizes = [], [], [], set()
    for view in dataset.examples:
        counts = view.input["table"]["cardCounts"]
        seats = [seat for seat in range(1, 6) if counts[seat]]
        for card in np.flatnonzero(view.unknown_mask):
            probabilities = [1 / len(seats) if seat in seats else 0.0 for seat in range(6)]
            truth = [float(seat == view.owners[card]) for seat in range(6)]
            sizes.add(len(seats))
            # The guess is one of the eligible seats, drawn at random.
            hits.append(sum(truth[seat] for seat in seats) / len(seats))
            losses.append(-math.log(probabilities[view.owners[card]]))
            briers.append(sum((p - t) ** 2 for p, t in zip(probabilities, truth, strict=True)))
    baseline = evaluate_uniform_owner_baseline(dataset)
    assert len(sizes) >= 4
    assert baseline["unknown_count"] == len(hits)
    assert baseline["unknown_accuracy"] == pytest.approx(np.mean(hits))
    assert baseline["nll"] == pytest.approx(np.mean(losses))
    assert baseline["brier"] == pytest.approx(np.mean(briers))


def test_baseline_equals_a_model_that_is_uniform_over_eligible_owners() -> None:
    """Model and baseline are scored by the same definitions."""
    dataset = random_dataset(5, count=12)
    batch = collate_supervised(dataset.examples, CPU)
    logits = torch.zeros(len(dataset), 54, 6).masked_fill(~batch["eligible_owners"], -1e9)
    _loss, metrics = masked_ownership_loss(
        logits,
        batch["true_owners"],
        batch["unresolved_mask"],
        batch["unknown_owner_mask"],
        batch["constraints"],
        batch["eligible_owners"],
    )
    baseline = evaluate_uniform_owner_baseline(dataset)
    assert metrics["unknown_count"] == baseline["unknown_count"]
    assert metrics["nll"] == pytest.approx(baseline["nll"], abs=1e-5)
    assert metrics["brier"] == pytest.approx(baseline["brier"], abs=1e-5)
    assert metrics["constraint_violations"] == 0
    assert metrics["ineligible_probability_sum"] == 0


def test_baseline_respects_stored_constraints() -> None:
    example = make_supervised_example()
    example.unknown_owner_mask[:] = False
    example.unknown_owner_mask[[20, 21, 22]] = True
    example.constraints[20] = [0, 1, 0, 1, 0, 0]
    example.constraints[21] = [0, 2, 0, 0, 0, 0]
    example.constraints[22] = [1, 2, 1, 1, 1, 1]  # A confirmed owner outranks the rest.
    baseline = evaluate_uniform_owner_baseline(InMemorySupervisedDataset([example]))
    assert baseline["unknown_accuracy"] == pytest.approx((0.5 + 1 + 1) / 3)
    assert baseline["nll"] == pytest.approx(math.log(2) / 3)
    assert baseline["brier"] == pytest.approx(0.5 / 3)
    example.constraints[20] = [0, 0, 0, 1, 1, 0]
    with pytest.raises(ContractError, match="not eligible"):
        evaluate_uniform_owner_baseline(InMemorySupervisedDataset([example]))


def test_calibration_error() -> None:
    assert expected_calibration_error([0.2, 0.2], [1, 1]) == pytest.approx(0.8)
    assert expected_calibration_error([0.9, 0.9, 0.1], [1, 0, 0]) == pytest.approx(0.9 / 3)
    # A rounded probability above 1 used to fall outside every bin.
    assert expected_calibration_error([1.0000001], [0]) == pytest.approx(1.0)


# Constraint violations and loss


def score(dataset: InMemorySupervisedDataset, logits: torch.Tensor, device: str = "cpu"):
    batch = collate_supervised(dataset.examples, torch.device(device))
    return masked_ownership_loss(
        logits.to(device),
        batch["true_owners"],
        batch["unresolved_mask"],
        batch["unknown_owner_mask"],
        batch["constraints"],
        batch["eligible_owners"],
    )


@pytest.mark.parametrize("device", DEVICES)
def test_constraint_violations_are_counted_exactly(device) -> None:
    payload = make_training_view(include_private=False)
    payload["input"]["table"]["cardCounts"] = [9, 45, 0, 0, 0, 0]
    dataset = InMemorySupervisedDataset([parse_training_view(payload)])
    logits = torch.zeros(1, 54, 6)
    logits[0, :, 1] = 9.0
    logits[0, 9:12, 0] = 20.0  # Three unknown cards given to the player itself.
    logits[0, 12:14, 4] = 20.0  # Two given to a seat without cards.
    logits[0, 0:9, 3] = 20.0  # Known cards are not scored.
    _loss, metrics = score(dataset, logits, device)
    assert metrics["constraint_violations"] == 5
    expected = torch.softmax(logits[0, 9:], dim=-1)[:, [0, 2, 3, 4, 5]].sum()
    assert metrics["ineligible_probability_sum"] == pytest.approx(float(expected), rel=1e-4)


def test_violations_are_measured_before_constraints_mask_the_prediction() -> None:
    example = make_supervised_example()
    example.constraints[20] = [0, 1, 1, 1, 1, 1]
    logits = torch.zeros(1, 54, 6)
    logits[0, :, 1] = 1.0
    logits[0, 20, 0] = 30.0
    _loss, metrics = score(InMemorySupervisedDataset([example]), logits)
    assert metrics["constraint_violations"] == 1


@pytest.mark.parametrize("device", DEVICES)
def test_evaluation_reports_measured_violations(device) -> None:
    dataset = random_dataset(8, count=10)
    policy = small_policy().to(device)
    with torch.no_grad():
        policy.transformer.ownership_head.weight.zero_()
        policy.transformer.ownership_head.bias.zero_()
    metrics = evaluate_supervised(
        policy, dataset, TrainingConfig(batch_size=3), torch.device(device)
    )
    # Equal logits put 1/6 on each seat, so the eligible share is k/6.
    shares = [
        1 - eligible_owners(view.input)[card].sum() / 6
        for view in dataset.examples
        for card in np.flatnonzero(view.unknown_mask)
    ]
    assert metrics["ineligible_probability"] == pytest.approx(np.mean(shares), abs=1e-5)
    assert 0 <= metrics["constraint_violation_rate"] <= 1
    assert metrics["nll"] == pytest.approx(math.log(6), abs=1e-5)
    assert metrics["baseline_nll"] < math.log(5) + 1e-9


@pytest.mark.parametrize("device", DEVICES)
def test_loss_is_the_mean_over_unknown_cards(device) -> None:
    dataset = random_dataset(6, count=9)
    logits = torch.randn(len(dataset), 54, 6, generator=torch.Generator().manual_seed(1))
    loss, metrics = score(dataset, logits, device)
    unknown = torch.tensor(np.stack([view.unknown_mask for view in dataset.examples]))
    owners = torch.tensor(np.stack([view.owners for view in dataset.examples])).long()
    expected = torch.nn.functional.cross_entropy(logits[unknown], owners[unknown])
    assert float(loss) == pytest.approx(float(expected), abs=1e-5)
    assert metrics["unknown_count"] == int(unknown.sum())


def test_epoch_loss_is_weighted_by_cards() -> None:
    """Three batches with very different numbers of cards."""
    dataset = random_dataset(11, count=5)
    validation = InMemorySupervisedDataset(
        [parse_training_view(make_training_view("v", split="validation"))]
    )
    config = TrainingConfig(supervised_epochs=1, batch_size=2, learning_rate=1e-30)
    policy = small_policy()
    for module in policy.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    expected = evaluate_supervised(policy, dataset, config, CPU)["nll"]
    result = train_supervised(policy, dataset, validation, config, CPU)
    assert result["history"][0]["train_loss"] == pytest.approx(expected, abs=1e-4)


def test_supervised_training_stops_on_a_nonfinite_loss() -> None:
    policy = small_policy()
    with torch.no_grad():
        policy.transformer.ownership_head.bias.fill_(float("nan"))
    train = InMemorySupervisedDataset([parse_training_view(make_training_view("a"))])
    validation = InMemorySupervisedDataset(
        [parse_training_view(make_training_view("b", split="validation"))]
    )
    with pytest.raises(ContractError, match="nonfinite supervised loss"):
        train_supervised(policy, train, validation, TrainingConfig(), CPU)


# Privileged information


@pytest.mark.parametrize("key", ["seed", "masterSeed", "splitSalt", "owners", "hands", "gameId"])
@pytest.mark.parametrize(
    "place",
    [
        lambda row: row,
        lambda row: row["table"],
        lambda row: row["table"]["phase"],
        lambda row: row["legalActions"],
        lambda row: row["legalActions"]["requests"][0],
        lambda row: row["history"][0]["event"],
        lambda row: row["privateHistory"][0]["event"],
        lambda row: row["pacing"],
    ],
)
def test_privileged_fields_are_refused_at_any_depth(place, key) -> None:
    payload = make_training_view()
    place(payload["input"])[key] = SEED
    with pytest.raises(ContractError, match="privileged"):
        parse_training_view(payload)


def test_model_inputs_do_not_depend_on_targets_or_metadata() -> None:
    rng = random.Random(9)
    policy = small_policy()
    policy.set_eval_mode()
    compared = 0
    for index in range(12):
        payload = random_view(rng, f"g{index}")
        view = parse_training_view(payload)
        if not view.unknown_mask.any():
            continue
        changed = copy.deepcopy(payload)
        counts = payload["input"]["table"]["cardCounts"]
        seats = [seat for seat in range(1, 6) if counts[seat]]
        changed["targets"]["owners"] = [
            rng.choice(seats) if unknown else owner
            for owner, unknown in zip(
                payload["targets"]["owners"], payload["targets"]["unknownMask"], strict=True
            )
        ]
        changed["targets"] |= {"gameId": "other", "outcome": "loss", "actionProbability": 0.1}
        changed |= {"gameId": "other", "dealGroupId": "x", "decisionId": "y", "split": "test"}
        changed["metadata"]["policyId"] = "heuristic-bold/1/339f62ef"
        other = parse_training_view(changed)
        left, right = (collate_supervised([item], CPU) for item in (view, other))
        assert torch.equal(left["observation_vectors"], right["observation_vectors"])
        for key, value in left["event_batch"].items():
            assert torch.equal(value, right["event_batch"][key])
        with torch.no_grad():
            logits = [score_demonstration(policy, item, CPU).logits for item in (view, other)]
        assert torch.equal(*logits)
        compared += 1
    assert compared >= 10


# Generation seeds


def test_a_generation_seed_is_never_a_name() -> None:
    with pytest.raises(ContractError, match="generation seed") as error:
        TrainingConfig(experiment_id=f"pilot-{SEED}").validate()
    assert SEED not in str(error.value)
    for name in ("project", "entity", "run_name"):
        with pytest.raises(ContractError, match="generation seed"):
            ObservabilityConfig(**{name: f"x{SEED.upper()}"}).validate()


def test_a_generation_seed_is_not_uploaded() -> None:
    metadata = {
        key: SEED
        for key in ("experimentId", "gitCommit", "trainingViewSchema", "masterSeed", "splitSalt")
    }
    assert uploaded_metadata(metadata) == {}
    # The dataset fingerprint has the same form but is a hash of the manifest.
    assert uploaded_metadata({"datasetFingerprint": "ab" * 32}) == {"datasetFingerprint": "ab" * 32}


def test_extra_manifest_fields_are_not_copied(tmp_path) -> None:
    rows = mixed_rows()
    train = write(tmp_path / "train.jsonl", rows)
    supplied = {
        "trainGameIds": [f"train-{index}" for index in range(4)],
        "validationGameIds": ["val-0"],
        "masterSeed": SEED,
    }
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps(supplied), encoding="utf-8")
    result = runner.run_supervised(
        stage_config(
            tmp_path,
            "supervised",
            train,
            validation_dataset_path=train,
            split_manifest_path=str(manifest),
        )
    )
    assert set(result["split_manifest"]) == {"trainGameIds", "validationGameIds"}
    outputs = [*(tmp_path / "logs").rglob("*"), *(tmp_path / "checkpoints").rglob("*")]
    files = [path for path in outputs if path.is_file()]
    assert files
    assert all(SEED.encode() not in path.read_bytes() for path in files)


def test_live_observations_do_not_reveal_the_deal_seed() -> None:
    seed = 918_273_645
    env = LiteratureAECEnv(max_transitions=4)
    try:
        hands = []
        names = []
        for _ in range(2):
            env.reset(seed=seed)
            hands.append(env.critic_state("A1")["hands"])
            names.append(env.observe("A1")["public"]["gameId"])
            for seat in SEAT_IDS:
                visible = [env.observe(seat), env.actor_input(seat), env.state()]
                assert str(seed) not in json.dumps(visible)
        assert hands[0] == hands[1]
        assert names[0] != names[1]
    finally:
        env.close()


# Auxiliary ownership loss in reinforcement learning


@pytest.mark.parametrize("device", DEVICES)
def test_auxiliary_loss_uses_the_seat_order_of_the_actor(device) -> None:
    config = TrainingConfig(stage="mappo", max_decisions=8, max_transitions_per_game=12)
    agents = build_seat_agents(3, 100, ModelConfig.load("configs/model/small.json"))
    policy = TrainablePolicy(agents["A1"].transformer, agents["A1"].actor, agents["A1"].critic)
    env = LiteratureAECEnv(max_transitions=12)
    try:
        buffer = collect_policy_rollout(
            env,
            agents,
            policy,
            RewardTracker(RewardConfig.load("r1")),
            config,
            policy_version="aux",
            rng=random.Random(5),
            device=CPU,
            seed=21,
        )
    finally:
        env.close()
    records = buffer.records
    assert len({record.seat_id for record in records}) > 1
    policy.to(device)
    policy.set_eval_mode()
    losses = []
    for record in records:
        # The same table as a training view, whose labels are already relative.
        owners = record.critic_input["trueOwners"]
        me = SEAT_IDS.index(record.seat_id)
        relative = [None if owner < 0 else (owner - me) % 6 for owner in owners]
        row = make_training_view(include_private=False)
        row["input"] = record.observation
        row["targets"]["owners"] = relative
        row["targets"]["unknownMask"] = [owner not in (None, 0) for owner in relative]
        view = parse_training_view(row)
        assert isinstance(view, TrainingViewExample)
        batch = collate_supervised([view], torch.device(device))
        encoded = policy.transformer(batch["observation_vectors"], batch["event_batch"])
        loss, _metrics = masked_ownership_loss(
            encoded["ownership_logits"],
            batch["true_owners"],
            batch["unresolved_mask"],
            batch["unknown_owner_mask"],
            batch["constraints"],
        )
        losses.append(float(loss.detach()))
    auxiliary = auxiliary_ownership_loss(policy, records, torch.device(device))
    assert float(auxiliary.detach()) == pytest.approx(np.mean(losses), abs=1e-5)
    auxiliary.backward()
    assert policy.transformer.ownership_head.weight.grad.abs().sum() > 0


def test_mappo_runs_with_the_auxiliary_loss(tmp_path) -> None:
    result = runner.run_mappo(
        TrainingConfig(
            stage="joint_finetuning",
            aux_belief_coef=0.1,
            freeze_belief_encoder=False,
            joint_encoder_training=True,
            allow_random_init=True,
            max_decisions=4,
            max_transitions_per_game=8,
            ppo_epochs=1,
            model_config_path="configs/model/small.json",
            checkpoint_dir=str(tmp_path / "checkpoints"),
            log_dir=str(tmp_path / "logs"),
        )
    )
    assert math.isfinite(result["updates"][0]["loss"])
