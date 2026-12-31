from __future__ import annotations

import pytest
import torch
from literature_ai.training.checkpoint_check import check_checkpoint, main
from literature_ai.training.checkpoints import save_training_checkpoint
from literature_ai.training.config import TrainingConfig
from tests.training.rl_helpers import DEVICES, small_policy


@pytest.fixture
def imitation(tmp_path):
    """A checkpoint with the layout of a real one. Its weights were never trained."""
    policy, _agents = small_policy(5)
    with torch.no_grad():
        for part in (policy.transformer, policy.actor):
            for value in part.parameters():
                value.add_(0.01)
    path = tmp_path / "imitation.pt"
    config = TrainingConfig(stage="imitation", seed=5)
    save_training_checkpoint(path, policy, config, policy.config, 12, "imitation")
    return path


def _change(path, change) -> None:
    payload = torch.load(path, weights_only=False)
    change(payload)
    torch.save(payload, path)


@pytest.mark.parametrize("device", DEVICES)
def test_a_sound_checkpoint_passes_and_stays_as_it_is(imitation, device) -> None:
    before = imitation.read_bytes()
    report = check_checkpoint(imitation, device)
    assert report["problems"] == []
    assert report["criticIsUntrained"] is True
    assert report["update"]["completedGames"] == 2
    assert imitation.read_bytes() == before
    # This is no replacement for the real file, and the report says so.
    assert "looks like a test" in report["warnings"][0]


def test_every_difference_is_listed(imitation, tmp_path) -> None:
    def damage(payload) -> None:
        del payload["actor"]["scorer.0.weight"]
        payload["actor"]["scorer.0.bias"] = torch.zeros(3)
        payload["critic"]["extra"] = torch.zeros(1)
        next(iter(payload["transformer"].values())).fill_(float("nan"))

    _change(imitation, damage)
    text = "\n".join(check_checkpoint(imitation)["problems"])
    assert "actor: missing scorer.0.weight" in text
    assert "actor: wrongShape scorer.0.bias" in text
    assert "critic: unexpected extra" in text
    assert "transformer: nonfinite" in text
    assert main(["--checkpoint", str(imitation), "--output", str(tmp_path / "r.json")]) == 1
    assert (tmp_path / "r.json").exists()


def test_a_checkpoint_of_another_stage_is_refused(imitation) -> None:
    _change(imitation, lambda payload: payload.update(stage="supervised"))
    assert "imitation checkpoint" in check_checkpoint(imitation)["problems"][0]


def test_random_weights_are_not_taken_for_a_trained_policy(tmp_path) -> None:
    policy, _agents = small_policy(5)
    path = tmp_path / "imitation.pt"
    config = TrainingConfig(stage="imitation", seed=5)
    save_training_checkpoint(path, policy, config, policy.config, 1, "imitation")
    problems = check_checkpoint(path)["problems"]
    assert [problem.split(":")[0] for problem in problems] == ["transformer", "actor"]
