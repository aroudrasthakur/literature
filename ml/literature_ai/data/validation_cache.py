"""Keeps the result of validating a dataset, so that later runs can reuse it.

A stored index is reused only when the actual bytes of every manifest, provenance
file and shard, the validator code and the eligibility contract all still match.
The cache lives outside the dataset and holds no record contents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from literature_ai.contracts.errors import ContractError
from literature_ai.data import training_view
from literature_ai.data.dataset import (
    Shard,
    _bundle_root_for,
    _child_path,
    _installed_generator_hash,
    _normalize_manifest_path,
    _read_manifest,
    plan_shards,
)
from literature_ai.data.reader import OBJECTIVES, SPLIT_CODES, ShardReader, _stamp

if TYPE_CHECKING:
    from literature_ai.data.records import ViewIndex

CACHE_VERSION = "literature-validation-cache/1"
SPLIT_VERSION = "literature-stored-split/1"
_PACKAGE = Path(__file__).resolve().parents[1]
_COLUMNS = {
    "game_of": np.int32,
    "deal_of": np.int32,
    "splits": np.uint8,
    "objectives": np.uint8,
}


def file_sha256(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError as error:
        raise ContractError(f"dataset file is unreadable: {path.name}") from error


def _manifests(root: Path) -> tuple[list[tuple[str, Path]], Path]:
    """The manifests and provenance files of a bundle whose shards are already planned."""
    if not root.is_dir():
        return [], root
    top = _read_manifest(root / "manifest.json")
    bundle_root = _bundle_root_for(root, top.get("blocks") or top.get("sources"))
    found: list[tuple[str, Path]] = []

    def visit(directory: Path, prefix: str) -> None:
        manifest_path = directory / "manifest.json"
        found.append((f"manifest {prefix}", manifest_path))
        sidecar = directory / "restricted-provenance.json"
        if sidecar.exists():
            found.append((f"provenance {prefix}", sidecar))
        manifest = _read_manifest(manifest_path)
        nested = manifest.get("blocks") or manifest.get("sources")
        if nested is not None and "files" not in manifest:
            for block in nested:
                name = block.get("name") or block.get("path")
                normalized = _normalize_manifest_path(name, "block")
                visit(_child_path(directory, name, "block", bundle_root), f"{prefix}{normalized}/")

    visit(root, "")
    return found, bundle_root


def content_fingerprint(path: str | Path, shards: list[Shard] | None = None) -> str:
    """Hash the actual bytes of the manifests, provenance files and shards."""
    root = Path(path)
    planned = plan_shards(root).shards if shards is None else shards
    manifests, _bundle = _manifests(root)
    digest = hashlib.sha256(b"literature-view-content/2\n")
    for name, file in manifests:
        digest.update(f"{name} {file_sha256(file)}\n".encode())
    for number, shard in enumerate(planned):
        digest.update(f"shard {number} {shard.identity} {file_sha256(Path(shard.path))}\n".encode())
    return digest.hexdigest()


def validator_identity() -> str:
    """Hash the source of the code that decides whether a record is accepted."""
    digest = hashlib.sha256(CACHE_VERSION.encode())
    sources = [
        *sorted((_PACKAGE / "data").glob("*.py")),
        *sorted((_PACKAGE / "contracts").glob("*.py")),
    ]
    for source in sources:
        text = source.read_bytes().replace(b"\r\n", b"\n")
        digest.update(source.relative_to(_PACKAGE).as_posix().encode() + b"\0" + text + b"\0")
    digest.update(str(_installed_generator_hash()).encode())
    return digest.hexdigest()


def validation_binding(fingerprint: str) -> str:
    parts = {
        "content": fingerprint,
        "datasetSchema": training_view.DATASET_SCHEMA,
        "trainingViewSchema": training_view.TRAINING_VIEW_SCHEMA,
        "eligibilityContract": training_view.ELIGIBILITY_CONTRACT,
        "approvedPolicies": sorted(training_view.APPROVED_IMITATION_POLICIES),
        "splitVersion": SPLIT_VERSION,
        "validator": validator_identity(),
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def default_cache_dir() -> Path:
    configured = os.environ.get("LITERATURE_VALIDATION_CACHE")
    if configured:
        return Path(configured)
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "literature-ai" / "validation"


class ValidationCache:
    def __init__(self, path: str | Path, shards: list[Shard], directory: str | Path) -> None:
        self.root = Path(path)
        self.shards = shards
        self.directory = Path(directory)
        _found, bundle = _manifests(self.root)
        protected = bundle.resolve()
        resolved = self.directory.resolve()
        if resolved == protected or protected in resolved.parents:
            raise ContractError("the validation cache must be outside the dataset bundle")
        # Taken before hashing, so that a change during hashing is noticed on reading.
        self.stamps = [_stamp(shard.path) for shard in shards]
        self.fingerprint = content_fingerprint(self.root, shards)
        self.binding = validation_binding(self.fingerprint)
        self.header_path = self.directory / f"{self.binding}.json"
        self.array_path = self.directory / f"{self.binding}.npz"

    def load(self, index: ViewIndex) -> bool:
        if not self.header_path.is_file() or not self.array_path.is_file():
            return False
        try:
            sealed = json.loads(self.header_path.read_text(encoding="utf-8"))
            header = sealed["header"]
            text = json.dumps(header, sort_keys=True)
            if hashlib.sha256(text.encode()).hexdigest() != sealed["sha256"]:
                return False
            if (
                header["version"] != CACHE_VERSION
                or header["binding"] != self.binding
                or header["fingerprint"] != self.fingerprint
                or header["arraysSha256"] != file_sha256(self.array_path)
                or len(header["shards"]) != len(self.shards)
            ):
                return False
            with np.load(self.array_path, allow_pickle=False) as stored:
                arrays = {name: stored[name] for name in _COLUMNS}
            shards = [
                replace(shard, rows=int(saved["rows"]), sha256=str(saved["sha256"]))
                for shard, saved in zip(self.shards, header["shards"], strict=True)
            ]
            for shard, planned in zip(shards, self.shards, strict=True):
                if planned.sha256 is not None and shard.sha256 != planned.sha256:
                    return False
                if planned.rows is not None and shard.rows != planned.rows:
                    return False
            written = [int(shard.rows or 0) for shard in shards]
            records = sum(written)
            games, deals = list(header["games"]), list(header["deals"])
            for name, kind in _COLUMNS.items():
                if arrays[name].dtype != kind or arrays[name].shape != (records,):
                    return False
            if records and (
                arrays["game_of"].min() < 0
                or arrays["game_of"].max() >= len(games)
                or arrays["deal_of"].min() < 0
                or arrays["deal_of"].max() >= len(deals)
                or arrays["splits"].max() >= len(SPLIT_CODES)
                or arrays["objectives"].max() >= 1 << len(OBJECTIVES)
            ):
                return False
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
            return False
        except ContractError:
            return False
        index.path = str(self.root)
        index.shards = shards
        index.stamps = list(self.stamps)
        index.game_names = games
        index.deal_names = deals
        index.records = records
        index.shard_of = np.repeat(np.arange(len(written), dtype=np.int32), written)
        rows = [np.arange(count, dtype=np.int32) for count in written]
        index.row_of = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int32)
        for name, values in arrays.items():
            setattr(index, name, values)
        return True

    def store(self, index: ViewIndex) -> None:
        if list(index.stamps) != self.stamps or (
            content_fingerprint(self.root, self.shards) != self.fingerprint
        ):
            raise ContractError("training views changed during validation")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            temporary = self.directory / f"{self.binding}.{os.getpid()}.tmp.npz"
            np.savez_compressed(temporary, **{name: getattr(index, name) for name in _COLUMNS})
            temporary.replace(self.array_path)
            header = {
                "version": CACHE_VERSION,
                "binding": self.binding,
                "fingerprint": self.fingerprint,
                "arraysSha256": file_sha256(self.array_path),
                "shards": [{"rows": shard.rows, "sha256": shard.sha256} for shard in index.shards],
                "games": index.game_names,
                "deals": index.deal_names,
            }
            text = json.dumps(header, sort_keys=True)
            sealed = {"header": header, "sha256": hashlib.sha256(text.encode()).hexdigest()}
            temporary_header = self.directory / f"{self.binding}.{os.getpid()}.tmp.json"
            temporary_header.write_text(json.dumps(sealed), encoding="utf-8")
            temporary_header.replace(self.header_path)
        except OSError as error:
            print(f"validation cache was not written: {error.strerror}", file=sys.stderr)

    def discard(self) -> None:
        self.header_path.unlink(missing_ok=True)
        self.array_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    from literature_ai.data.records import ViewIndex

    parser = argparse.ArgumentParser(description="Validate a training-view dataset and cache it")
    parser.add_argument("path")
    parser.add_argument("--cache-dir")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="ignore a stored result")
    args = parser.parse_args(argv)
    directory = Path(args.cache_dir) if args.cache_dir else default_cache_dir()
    started = time.perf_counter()
    if args.force:
        ValidationCache(args.path, plan_shards(args.path).shards, directory).discard()
    with ShardReader(args.workers) as reader:
        index = ViewIndex(args.path, reader, cache_dir=directory)
    report = {
        "fingerprint": index.fingerprint,
        "reused": index.cached,
        "seconds": round(time.perf_counter() - started, 2),
        "shards": len(index.shards),
        "games": len(index.game_names),
        "splits": {
            split: {
                "records": index.count(split),
                **{name: len(index.eligible(split, name)) for name in OBJECTIVES},
            }
            for split in SPLIT_CODES
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
