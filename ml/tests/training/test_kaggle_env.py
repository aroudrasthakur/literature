from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.training.kaggle_env import check_environment, find_dataset, load_secrets
from tests.training.test_record_streaming import make_rows, write_blocks


def test_environment_report() -> None:
    report = check_environment(require_cuda=False)
    assert report["problems"] == []
    assert report["python"] and report["torch"]
    assert check_environment(require_cuda=False, commit="not-a-commit")["problems"]


def test_find_dataset(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="found none"):
        find_dataset(tmp_path)
    root = tmp_path / "attached" / "views"
    root.mkdir(parents=True)
    bundle = write_blocks(root, [make_rows("a", 1, per_game=1)])
    assert find_dataset(tmp_path) == bundle


def test_secrets_report_only_presence(monkeypatch) -> None:
    monkeypatch.setenv("LITERATURE_TEST_SECRET", "value")
    monkeypatch.delenv("LITERATURE_MISSING_SECRET", raising=False)
    found = load_secrets(["LITERATURE_TEST_SECRET", "LITERATURE_MISSING_SECRET"])
    assert found == {"LITERATURE_TEST_SECRET": True, "LITERATURE_MISSING_SECRET": False}
    assert "LITERATURE_MISSING_SECRET" not in os.environ


def test_notebook_cells_compile() -> None:
    notebook = json.loads(Path("notebooks/kaggle_training.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "notebook", "exec")
