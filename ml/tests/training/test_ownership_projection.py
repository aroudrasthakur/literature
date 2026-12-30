from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from literature_ai.contracts.errors import ContractError
from literature_ai.data.encoding import collate_demonstrations, encode_view
from literature_ai.data.training_view import parse_training_view
from literature_ai.inference.agent import LiteratureAgent
from literature_ai.models.actor import ACTOR_SCORING_VERSION
from literature_ai.models.trainable import TrainablePolicy
from literature_ai.reasoning.ownership_projection import (
    ACTOR_OWNERSHIP_PROJECTION,
    project_ownership,
)
from literature_ai.training.checkpoints import check_actor_ownership_semantics
from literature_ai.training.imitation import (
    imitation_losses,
    score_encoded_demonstration,
    score_imitation_batch,
)
from tests.training.view_helpers import make_training_view


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_projection(dtype: torch.dtype, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    eligible = torch.ones(2, 54, 6, dtype=torch.bool, device=device)
    eligible[:, 0, 1:] = False
    eligible[:, 1, 0] = False
    eligible[:, 2, :] = False
    logits = torch.linspace(-1000, 1000, eligible.numel(), device=device)
    logits = logits.reshape(eligible.shape).to(dtype).requires_grad_()
    probabilities = project_ownership(logits, eligible)
    assert torch.isfinite(probabilities).all()
    assert (probabilities[~eligible] == 0).all()
    assert (probabilities[:, 0, 0] == 1).all()
    torch.testing.assert_close(
        probabilities.sum(-1), eligible.any(-1).to(probabilities.dtype)
    )
    probabilities[..., 1].sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[~eligible] == 0).all()


def test_reject_invalid_shape() -> None:
    with pytest.raises(ContractError):
        project_ownership(torch.zeros(54, 6), torch.ones(54, 6, dtype=torch.bool))


def test_imitation_and_live_inference_share_observation_only_projection() -> None:
    payload = make_training_view()
    changed = copy.deepcopy(payload)
    changed["targets"]["owners"] = [0] * 9 + [2] * 45
    first, second = [
        encode_view(parse_training_view(record), demonstration=True)
        for record in (payload, changed)
    ]
    assert np.array_equal(first.eligible, second.eligible)
    device = torch.device("cpu")
    batch = collate_demonstrations([first, second], device)
    assert "true_owners" not in batch
    assert "unknown_owner_mask" not in batch
    agent = LiteratureAgent.create("A1", 100, 7)
    policy = TrainablePolicy(agent.transformer, agent.actor, agent.critic)
    policy.set_eval_mode()
    with torch.no_grad():
        single = score_encoded_demonstration(policy, first, device)
        batched = score_imitation_batch(policy, batch)
        torch.testing.assert_close(single.logits, batched[0], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(batched[0], batched[1])
        reconstruction = agent.observe_actor_input(payload["input"])
        expected = project_ownership(
            reconstruction.logits, batch["eligible_owners"][:1]
        )[0].numpy()
        np.testing.assert_allclose(reconstruction.beliefs.ownership, expected)
        assert (expected[:9, 0] == 1).all()
        selected = agent.select_actor_input(payload["input"])
        assert selected is not None
        np.testing.assert_allclose(
            selected["probabilities"],
            torch.softmax(single.logits, dim=-1).numpy(),
            atol=1e-5,
            rtol=1e-4,
        )

    policy.set_train_mode(freeze_belief_encoder=True)
    before = [parameter.detach().clone() for parameter in policy.transformer.parameters()]
    actors = [parameter.detach().clone() for parameter in policy.actor.parameters()]
    optimizer = torch.optim.AdamW(policy.actor.parameters(), lr=1e-3)
    losses, _ = imitation_losses(
        score_imitation_batch(policy, batch), batch["candidate_mask"], batch["selected"]
    )
    losses.mean().backward()
    optimizer.step()
    assert all(
        torch.equal(old, new)
        for old, new in zip(before, policy.transformer.parameters(), strict=True)
    )
    assert any(
        not torch.equal(old, new)
        for old, new in zip(actors, policy.actor.parameters(), strict=True)
    )


def test_checkpoint_projection_compatibility() -> None:
    check_actor_ownership_semantics({"stage": "supervised"})
    for stage in ("imitation", "mappo", "self_play", "joint_finetuning"):
        with pytest.raises(ContractError, match="initialize imitation"):
            check_actor_ownership_semantics({"stage": stage})
        payload = {"stage": stage, "actorOwnershipProjection": ACTOR_OWNERSHIP_PROJECTION}
        with pytest.raises(ContractError, match="actor scoring version"):
            check_actor_ownership_semantics(payload)
        check_actor_ownership_semantics({**payload, "actorScoringVersion": ACTOR_SCORING_VERSION})
