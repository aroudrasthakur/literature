"""The MAPPO guide and its configurations must name only things that exist."""

import importlib.util
import json
import re
from pathlib import Path

import pytest
from literature_ai.training.config import TrainingConfig

GUIDE = Path("KAGGLE_MAPPO.md").read_text(encoding="utf-8")
CONFIGS = sorted(Path("configs/training").glob("kaggle_mappo*.json"))


def _load(path):
    settings = json.loads(path.read_text(encoding="utf-8"))
    assert settings["device"] == "cuda"
    # A computer without a GPU refuses CUDA configurations.
    return TrainingConfig.from_dict({**settings, "device": "cpu"})


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_kaggle_configurations_play_complete_games_from_the_imitation_checkpoint(path):
    config = _load(path)
    assert config.stage == "mappo"
    assert config.initialization_mode == "stage_init" and not config.allow_random_init
    assert config.max_transitions_per_game >= 2000 and config.max_decisions >= 2000
    # Runs must not overwrite each other, and credentials stay out of the files.
    assert not config.allow_overwrite
    assert config.observability.wandb_mode == "disabled"


def test_kaggle_runs_write_to_different_folders():
    folders = [_load(path).checkpoint_dir for path in CONFIGS]
    assert len(CONFIGS) == 4 and len(set(folders)) == len(folders)


def test_the_guide_names_existing_modules_and_configurations():
    modules = set(re.findall(r"-m (literature_ai[\w.]+)", GUIDE))
    configs = set(re.findall(r"configs/[\w/]+\.json", GUIDE))
    assert modules and configs
    assert [name for name in modules if importlib.util.find_spec(name) is None] == []
    assert [name for name in configs if not Path(name).is_file()] == []
    assert re.findall(r"@[A-Z]+@", GUIDE) == []
