from __future__ import annotations

import numpy as np
from literature_ai.contracts.catalog import CARD_COUNT, CARD_IDS
from literature_ai.data.schema import DATASET_SCHEMA_VERSION, SupervisedExample
from literature_ai.reasoning.constraints import POSSIBLE
from tests.helpers import make_observation


def make_supervised_example(game_id: str = "g-train", owner: int = 1) -> SupervisedExample:
    observation = make_observation(own_hand=list(CARD_IDS[:9]))
    constraints = np.full((CARD_COUNT, 6), POSSIBLE, dtype=np.int8)
    true_owners = np.full(CARD_COUNT, owner, dtype=np.int16)
    unresolved = np.ones(CARD_COUNT, dtype=bool)
    unknown = np.ones(CARD_COUNT, dtype=bool)
    for index, _card_id in enumerate(CARD_IDS[:9]):
        true_owners[index] = 0
        unknown[index] = False
        constraints[index, :] = 0
        constraints[index, 0] = 2
    return SupervisedExample(
        game_id=game_id,
        observation_index=0,
        observation=observation,
        history=[],
        difficulty=100,
        constraints=constraints,
        true_owners=true_owners,
        unresolved_mask=unresolved,
        unknown_owner_mask=unknown,
        ruleset_id="literature-6p-v1.1",
        ruleset_version="1.2",
        schema_version=DATASET_SCHEMA_VERSION,
        deal_group_id=game_id,
    )
