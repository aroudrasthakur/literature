from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import zlib
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from literature_ai.contracts.errors import ContractError
from literature_ai.data.ordering import EpochOrder, batches_of
from literature_ai.data.schema import ImitationExample, SupervisedExample
from literature_ai.data.training_view import TrainingViewExample, parse_training_view

SupervisedRecord = SupervisedExample | TrainingViewExample
ImitationRecord = ImitationExample | TrainingViewExample


class ListRecords:
    """Records in memory, with the interface of `StreamedRecords`."""

    def __init__(self, examples: list[Any]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Any:
        return self.examples[index]

    def require(self, split: str, objective: str) -> None:
        require_records(self.examples, split, objective)

    def batches(
        self, batch_size: int, order: EpochOrder | None = None, skip: int = 0
    ) -> Iterator[list[Any]]:
        return batches_of(self.examples, batch_size, order, skip)

    def game_ids(self) -> set[str]:
        return {example.game_id for example in self.examples}

    def deal_group_ids(self) -> set[str]:
        groups = [getattr(example, "deal_group_id", None) for example in self.examples]
        if any(group is None or group == "" for group in groups):
            raise ContractError(f"{self.missing_group} requires dealGroupId on every example")
        return {str(group) for group in groups}

    missing_group = "split isolation"


class InMemorySupervisedDataset(ListRecords):
    def __init__(self, examples: list[SupervisedRecord], records_seen: int | None = None) -> None:
        super().__init__(examples)
        # Counts the records before the eligibility filter, when known.
        self.records_seen = records_seen
        for example in examples:
            example.validate()


class InMemoryImitationDataset(ListRecords):
    missing_group = "imitation split isolation"

    def __init__(self, examples: list[ImitationRecord], records_seen: int | None = None) -> None:
        super().__init__(examples)
        # Counts the records before the eligibility filter, when known.
        self.records_seen = records_seen
        for example in examples:
            example.validate()


SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class _ViewValidationState:
    """What must hold across records, whichever file or process read them."""

    def __init__(self) -> None:
        self.decisions: set[str] = set()
        self.games: dict[str, tuple[str, str]] = {}
        self.game_deals: dict[str, str] = {}
        self.deals: dict[str, str] = {}
        self.records = 0
        # Set by callers that read the parts of one bundle separately.
        self.bundle_root: Path | None = None

    def add(self, view: TrainingViewExample, origin: str) -> None:
        if view.decision_id in self.decisions:
            raise ContractError(f"duplicate decision {view.decision_id}")
        self.decisions.add(view.decision_id)
        self.add_game(view.game_id, view.split, view.deal_group_id, origin)
        self.add_deal(view.deal_group_id, view.split)
        self.records += 1

    def add_game(self, game_id: str, split: str, deal_group_id: str, origin: str) -> None:
        previous = self.games.get(game_id)
        if previous is not None:
            if previous[0] != split:
                raise ContractError(f"game {game_id} crosses splits: {previous[0]} and {split}")
            if previous[1] != origin:
                raise ContractError(f"duplicate game {game_id} across blocks")
        if self.game_deals.setdefault(game_id, deal_group_id) != deal_group_id:
            raise ContractError(f"game {game_id} has conflicting deal groups")
        self.games[game_id] = (split, origin)

    def add_deal(self, deal_group_id: str, split: str) -> None:
        if self.deals.setdefault(deal_group_id, split) != split:
            raise ContractError(f"deal group {deal_group_id} crosses splits")


def _read_manifest(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContractError(f"view manifest is unreadable: {path}") from error
    if not isinstance(payload, dict):
        raise ContractError("view manifest must be an object")
    return payload


def _require_view_schema(manifest: dict) -> None:
    if manifest.get("schemaVersion") != "literature-training-view/3":
        raise ContractError("view manifest is not literature-training-view/3")
    dataset_schema = manifest.get("datasetSchema")
    if dataset_schema not in (None, "literature-dataset/2"):
        raise ContractError("view manifest is not literature-dataset/2")


def _normalize_manifest_path(reference: object, kind: str) -> str:
    if not isinstance(reference, str) or not reference or reference.strip() != reference:
        raise ContractError(f"invalid {kind} reference")
    if (
        Path(reference).is_absolute()
        or re.match(r"^[A-Za-z]:[\\/]", reference)
        or reference.startswith("\\\\")
        or reference.startswith("//")
    ):
        raise ContractError(f"absolute {kind} paths are not portable")
    parts: list[str] = []
    for part in reference.replace("\\", "/").split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts and parts[-1] != "..":
                parts.pop()
            else:
                parts.append("..")
            continue
        parts.append(part)
    if not parts:
        raise ContractError(f"invalid {kind} reference")
    return "/".join(parts)


def _inside_bundle(child: Path, bundle_root: Path) -> bool:
    try:
        child.resolve().relative_to(bundle_root.resolve())
        return True
    except ValueError:
        return False


def _bundle_root_for(root: Path, nested: object) -> Path:
    if isinstance(nested, list):
        for block in nested:
            if not isinstance(block, dict):
                continue
            name = block.get("name") or block.get("path")
            if isinstance(name, str) and ".." in name.replace("\\", "/").split("/"):
                return root.parent
    return root


def _child_path(
    root: Path,
    reference: object,
    kind: str,
    bundle_root: Path | None = None,
) -> Path:
    normalized = _normalize_manifest_path(reference, kind)
    child = (root / Path(*normalized.split("/"))).resolve()
    allowed = bundle_root or root
    if not _inside_bundle(child, allowed):
        raise ContractError(f"{kind} escapes the dataset bundle: {reference}")
    if not child.exists():
        raise ContractError(f"{kind} is missing: {reference}")
    return child


@dataclass(frozen=True)
class Shard:
    """One file of records, with what its manifest declares about it."""

    path: str
    identity: str
    origin: str
    split: str | None = None
    rows: int | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class CountCheck:
    """The shards from `first` up to `last` must hold `declared` records together."""

    first: int
    last: int
    declared: int
    message: str


@dataclass
class ShardPlan:
    shards: list[Shard]
    checks: list[CountCheck]

    def check_counts(self, written: list[int]) -> None:
        """Run the checks that end with the last shard read so far."""
        for check in self.checks:
            if check.last == len(written) and sum(written[check.first :]) != check.declared:
                raise ContractError(check.message)


def plan_shards(path: str | Path, source: str | None = None) -> ShardPlan:
    """List the files of a dataset in order. Reads and checks every manifest first."""
    plan = ShardPlan([], [])
    _plan_shards(Path(path), source, None, plan, set())
    return plan


def _plan_shards(
    root: Path,
    source: str | None,
    bundle_root: Path | None,
    plan: ShardPlan,
    visiting: set[str],
) -> None:
    if not root.exists():
        raise ContractError(f"training views are missing: {root}")
    resolved = str(root.resolve())
    origin = source or resolved
    if not root.is_dir():
        plan.shards.append(Shard(str(root), root.name, origin))
        return
    if resolved in visiting:
        raise ContractError(f"cyclic manifest reference: {root}")
    visiting.add(resolved)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise ContractError("view directory has no manifest")
    manifest = _read_manifest(manifest_path)
    _require_view_schema(manifest)
    declared = manifest.get("views")
    if declared is not None and (not isinstance(declared, int) or declared < 0):
        raise ContractError("view manifest views must be a nonnegative integer")
    split = manifest.get("split")
    if split is not None and split not in ("train", "validation", "test", "all"):
        raise ContractError(f"invalid split {split}")
    nested = manifest.get("blocks") or manifest.get("sources")
    if bundle_root is None:
        bundle_root = _bundle_root_for(root, nested)
    first = len(plan.shards)
    if nested is not None and "files" not in manifest:
        _plan_blocks(root, nested, bundle_root, plan, visiting)
        message = "aggregate record count differs"
    else:
        _plan_files(root, manifest, origin, split, bundle_root, plan)
        if not manifest.get("files") and declared != 0:
            raise ContractError("empty block")
        message = "record count differs"
    if declared is not None:
        plan.checks.append(CountCheck(first, len(plan.shards), declared, message))
    visiting.discard(resolved)


def _plan_blocks(
    root: Path, nested: object, bundle_root: Path, plan: ShardPlan, visiting: set[str]
) -> None:
    if not isinstance(nested, list) or not nested:
        raise ContractError("view manifest lists no blocks")
    seen: set[str] = set()
    for block in nested:
        if not isinstance(block, dict):
            raise ContractError("invalid block reference")
        name = block.get("name") or block.get("path")
        normalized = _normalize_manifest_path(name, "block")
        if normalized in seen:
            raise ContractError(f"duplicate block {normalized}")
        seen.add(normalized)
        child = _child_path(root, name, "block", bundle_root)
        first = len(plan.shards)
        _plan_shards(child, str(child), bundle_root, plan, visiting)
        declared = block.get("views")
        if declared is not None:
            message = f"{normalized}: record count differs"
            plan.checks.append(CountCheck(first, len(plan.shards), declared, message))


def _plan_files(
    root: Path,
    manifest: dict,
    origin: str,
    split: str | None,
    bundle_root: Path,
    plan: ShardPlan,
) -> None:
    seen: set[str] = set()
    for entry in manifest.get("files", []):
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ContractError("invalid file reference")
        normalized = _normalize_manifest_path(entry["path"], "file")
        if normalized in seen:
            raise ContractError(f"duplicate file {normalized}")
        seen.add(normalized)
        if "rows" not in entry or "contentSha256" not in entry:
            raise ContractError(f"{normalized}: missing checksum or row count")
        if not isinstance(entry["rows"], int) or entry["rows"] < 0:
            raise ContractError(f"{normalized}: invalid row count")
        sha256 = entry["contentSha256"]
        if not isinstance(sha256, str) or not SHA256_HEX.fullmatch(sha256):
            raise ContractError(f"{normalized}: invalid checksum format")
        path = _child_path(root, entry["path"], "file", bundle_root)
        plan.shards.append(
            Shard(
                str(path),
                normalized,
                origin,
                None if split == "all" else split,
                entry["rows"],
                sha256,
            )
        )


class ShardLines:
    """Yields the records of a shard as text, and checks its row count and checksum.

    The checks run when the last line has been read, so a reader that stops early
    must call `finish`.
    """

    def __init__(self, shard: Shard) -> None:
        self.shard = shard
        self.rows = 0
        self.sha256 = ""
        self._digest = hashlib.sha256()
        self._lines = self._read()

    def __iter__(self) -> Iterator[bytes]:
        return self._lines

    def finish(self) -> None:
        for _line in self._lines:
            pass

    def close(self) -> None:
        self._lines.close()

    def _read(self) -> Generator[bytes]:
        shard = self.shard
        path = Path(shard.path)
        if not path.exists():
            raise ContractError(f"view part is missing: {path}")
        try:
            opened: Any = gzip.open(path) if path.suffix == ".gz" else path.open("rb")
            with opened as handle:
                for line in handle:
                    if line.isspace():
                        continue
                    # Checksums cover the text, whose lines end in "\n" on every system.
                    if line.endswith(b"\r\n"):
                        line = line[:-2] + b"\n"
                    self._digest.update(line)
                    self.rows += 1
                    yield line
        except (OSError, EOFError, zlib.error) as error:
            raise ContractError(f"{shard.identity}: compressed shard is unreadable") from error
        self.sha256 = self._digest.hexdigest()
        if shard.rows is not None and self.rows != shard.rows:
            raise ContractError(f"{shard.identity}: row count differs")
        if shard.sha256 is not None and self.sha256 != shard.sha256:
            raise ContractError(f"{shard.identity}: checksum differs")


def parse_line(line: bytes, shard: Shard) -> dict:
    try:
        return json.loads(line.decode("utf-8"))
    except UnicodeDecodeError as error:
        raise ContractError(f"{shard.identity}: compressed shard is unreadable") from error
    except json.JSONDecodeError as error:
        raise ContractError(f"{shard.identity}: invalid JSONL record") from error


def read_views(lines: ShardLines) -> Iterator[TrainingViewExample]:
    """Parse and fully validate every record of one shard."""
    shard = lines.shard
    for line in lines:
        view = parse_training_view(parse_line(line, shard))
        if shard.split is not None and view.split != shard.split:
            raise ContractError(
                f"{shard.identity}: record split {view.split} differs from {shard.split}"
            )
        yield view


def iter_training_views(
    path: str | Path, state: _ViewValidationState | None = None, source: str | None = None
) -> Iterator[TrainingViewExample]:
    """Yield parsed views from one JSONL file, a gzip file, or a view directory.

    Provenance is checked after the last record. Callers that pass a `state` may be
    reading one part of a bundle, so they check it themselves.
    """
    complete = state is None
    state = state or _ViewValidationState()
    plan = plan_shards(path, source)
    written: list[int] = []
    plan.check_counts(written)
    for shard in plan.shards:
        before = state.records
        for view in read_views(ShardLines(shard)):
            state.add(view, shard.origin)
            yield view
        written.append(state.records - before)
        plan.check_counts(written)
    if complete:
        validate_provenance(path, state)


VIEW_PROVENANCE_SCHEMA = "literature-view-provenance/1"
VERSION_FIELDS = (
    "engineSourceHash",
    "rulesetId",
    "rulesetVersion",
    "generatorVersion",
    "generatorSourceHash",
    "streamVersion",
    "memoryVersion",
    "beliefProvider",
)


def _canonical_json(value: object) -> str:
    if value is None or isinstance(value, bool):
        return "true" if value is True else "false" if value is False else "null"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int) and not isinstance(value, bool):
        return json.dumps(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ContractError("provenance contains a non-finite number")
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ",".join(_canonical_json(item) for item in value) + "]"
    if isinstance(value, dict):
        fields = []
        for key in sorted(value):
            fields.append(
                f"{json.dumps(str(key), ensure_ascii=False)}:{_canonical_json(value[key])}"
            )
        return "{" + ",".join(fields) + "}"
    raise ContractError(f"provenance value cannot be serialized: {type(value).__name__}")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _collect_shard_identities(directory: Path, prefix: str = "") -> list[dict[str, object]]:
    manifest = _read_manifest(directory / "manifest.json")
    nested = manifest.get("blocks") or manifest.get("sources")
    bundle_root = _bundle_root_for(directory, nested)
    if nested is not None and "files" not in manifest:
        shards: list[dict[str, object]] = []
        for block in nested:
            name = block.get("name") or block.get("path")
            normalized = _normalize_manifest_path(name, "block")
            child = _child_path(directory, name, "block", bundle_root)
            child_prefix = f"{prefix}/{normalized}" if prefix else normalized
            shards.extend(_collect_shard_identities(child, child_prefix))
        return shards
    shards = []
    for entry in manifest.get("files", []):
        normalized = _normalize_manifest_path(entry["path"], "file")
        shards.append(
            {
                "path": f"{prefix}/{normalized}" if prefix else normalized,
                "rows": entry.get("rows"),
                "contentSha256": entry.get("contentSha256"),
            }
        )
    return sorted(shards, key=lambda item: str(item["path"]))


# Mirrors COMPATIBLE_GENERATOR_SOURCE_HASHES in packages/simulator/src/version.ts.
COMPATIBLE_GENERATOR_SOURCE_HASHES = frozenset(
    {
        "1ce49104933d4c7889f7bf1781d1ba003dda826f588efffe481a04d23372ee9c",
        "6b1f46a831dd3b717e619b39910b807e6c3659cdb2b7e7c9e81761652c1dd9d3",
    }
)


@lru_cache(maxsize=1)
def _installed_generator_hash() -> str | None:
    source = Path(__file__).resolve().parents[3] / "packages" / "simulator" / "src"
    if not (source / "version.ts").is_file():
        return None
    files = sorted(
        (path for path in source.rglob("*.ts") if path.is_file()),
        key=lambda path: str(path),
    )
    lines = []
    for path in files:
        name = path.relative_to(source).as_posix()
        text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
        lines.append(f"{name}\n{_sha256_text(text)}\n")
    return _sha256_text("".join(lines))


def compatible_generator_hashes(left: str, right: str) -> bool:
    if left == right:
        return True
    approved = set(COMPATIBLE_GENERATOR_SOURCE_HASHES)
    installed = _installed_generator_hash()
    if installed:
        approved.add(installed)
    return left in approved and right in approved


def validate_provenance(path: str | Path, state: _ViewValidationState) -> None:
    """Compare the provenance files of a view directory with the records that were read.

    Their contents are used for this check only, and never returned.
    """
    root = Path(path)
    if root.is_dir():
        _validate_nested_provenance(root, state)


def _validate_nested_provenance(directory: Path, state: _ViewValidationState) -> None:
    parent = _validate_view_provenance(directory, state)
    manifest = _read_manifest(directory / "manifest.json")
    nested = manifest.get("blocks") or manifest.get("sources")
    if not isinstance(nested, list) or "files" in manifest:
        return
    bundle_root = state.bundle_root or _bundle_root_for(directory, nested)
    parent_deals = (
        {entry["gameId"]: entry for entry in parent["deals"]} if parent is not None else {}
    )
    for block in nested:
        child = _child_path(directory, block.get("name") or block.get("path"), "block", bundle_root)
        if not (child / "restricted-provenance.json").exists():
            continue
        games = {
            game_id: value
            for game_id, value in state.games.items()
            if Path(value[1]) == child or child in Path(value[1]).parents
        }
        subset = _ViewValidationState()
        subset.games = games
        subset.game_deals = {game_id: state.game_deals[game_id] for game_id in games}
        child_manifest = _read_manifest(child / "manifest.json")
        subset.records = int(child_manifest.get("views", -1))
        provenance = _validate_view_provenance(child, subset)
        if parent is None or provenance is None:
            continue
        for field in VERSION_FIELDS:
            left = parent["versions"][field]
            right = provenance["versions"][field]
            compatible = (
                compatible_generator_hashes(left, right)
                if field == "generatorSourceHash"
                else left == right
            )
            if not compatible:
                raise ContractError(f"conflicting nested provenance {field}")
        for entry in provenance["deals"]:
            if parent_deals.get(entry["gameId"]) != entry:
                raise ContractError(f"conflicting nested provenance for {entry['gameId']}")


def _validate_view_provenance(directory: Path, state: _ViewValidationState) -> dict | None:
    sidecar = directory / "restricted-provenance.json"
    if not sidecar.exists():
        return None
    try:
        provenance = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError("view provenance is unreadable") from error
    if not isinstance(provenance, dict):
        raise ContractError("view provenance must be an object")
    if provenance.get("schemaVersion") != VIEW_PROVENANCE_SCHEMA:
        raise ContractError("unsupported provenance version")
    if provenance.get("datasetSchema") != "literature-dataset/2":
        raise ContractError("provenance dataset schema differs")
    if provenance.get("trainingViewSchema") != "literature-training-view/3":
        raise ContractError("provenance training-view schema differs")
    if provenance.get("eligibilityContract") != "literature-imitation-eligibility/1":
        raise ContractError("incorrect eligibility-contract version")
    if provenance.get("views") != state.records:
        raise ContractError("incorrect record count")
    versions = provenance.get("versions")
    if not isinstance(versions, dict):
        raise ContractError("missing required provenance fields")
    for field in VERSION_FIELDS:
        value = versions.get(field)
        if not isinstance(value, str) or not value:
            raise ContractError("missing required provenance fields")
    deals = provenance.get("deals")
    if not isinstance(deals, list):
        raise ContractError("missing required provenance fields")
    seen: set[str] = set()
    represented = {
        game_id: (split, state.game_deals.get(game_id, ""))
        for game_id, (split, _source) in state.games.items()
    }
    for entry in deals:
        if not isinstance(entry, dict):
            raise ContractError("provenance deal entry is malformed")
        game_id = entry.get("gameId")
        if not isinstance(game_id, str) or not game_id:
            raise ContractError("missing required provenance fields")
        if game_id in seen:
            raise ContractError(f"duplicate provenance game {game_id}")
        seen.add(game_id)
        fingerprint = entry.get("fingerprint")
        related = entry.get("relatedDealKey")
        if not isinstance(fingerprint, str) or not SHA256_HEX.fullmatch(fingerprint):
            raise ContractError(f"malformed fingerprint for {game_id}")
        if not isinstance(related, str) or not SHA256_HEX.fullmatch(related):
            raise ContractError(f"malformed related-deal key for {game_id}")
        actual = represented.get(game_id)
        if actual is None:
            raise ContractError(f"unexpected provenance game {game_id}")
        if entry.get("dealGroupId") != actual[1]:
            raise ContractError(f"incorrect deal-group assignment for {game_id}")
        if entry.get("split") != actual[0]:
            raise ContractError(f"incorrect split assignment for {game_id}")
    for game_id in represented:
        if game_id not in seen:
            raise ContractError(f"actual game missing from provenance: {game_id}")
    integrity = provenance.get("integritySha256")
    if not isinstance(integrity, str) or not SHA256_HEX.fullmatch(integrity):
        raise ContractError("provenance integrity binding is missing")
    unsigned = {key: value for key, value in provenance.items() if key != "integritySha256"}
    payload = {
        "datasetSchema": unsigned.get("datasetSchema"),
        "deals": sorted(unsigned.get("deals") or [], key=lambda item: str(item.get("gameId"))),
        "eligibilityContract": unsigned.get("eligibilityContract"),
        "exportManifestSha256": _sha256_text(
            (directory / "manifest.json").read_text(encoding="utf-8")
        ),
        "schemaVersion": unsigned.get("schemaVersion"),
        "shards": _collect_shard_identities(directory),
        "sourceManifestSha256": unsigned.get("sourceManifestSha256"),
        "split": unsigned.get("split"),
        "trainingViewSchema": unsigned.get("trainingViewSchema"),
        "versions": {field: versions.get(field) for field in VERSION_FIELDS},
        "views": unsigned.get("views"),
    }
    if _sha256_text(_canonical_json(payload)) != integrity:
        raise ContractError("provenance integrity binding differs")
    return provenance


def validate_training_views(path: str | Path) -> dict[str, int]:
    """Validate one dataset, including nested manifests, without keeping records."""
    state = _ViewValidationState()
    for _view in iter_training_views(path, state):
        pass
    validate_provenance(path, state)
    return {
        "records": state.records,
        "games": len(state.games),
        "dealGroups": len(state.deals),
        "decisions": len(state.decisions),
    }


def dataset_stamp(path: str | Path) -> str:
    """Hash manifests and listed shard identities so later changes are visible."""
    root = Path(path)
    digest = hashlib.sha256()

    def visit(current: Path) -> None:
        if current.is_file():
            digest.update(current.name.encode("utf-8"))
            digest.update(str(current.stat().st_size).encode("utf-8"))
            digest.update(str(int(current.stat().st_mtime_ns)).encode("utf-8"))
            return
        manifest_path = current / "manifest.json"
        if not manifest_path.exists():
            raise ContractError("view directory has no manifest")
        text = manifest_path.read_text(encoding="utf-8")
        digest.update(text.encode("utf-8"))
        manifest = _read_manifest(manifest_path)
        nested = manifest.get("blocks") or manifest.get("sources")
        bundle_root = _bundle_root_for(current, nested)
        if nested is not None and "files" not in manifest:
            for block in nested:
                name = block.get("name") or block.get("path")
                visit(_child_path(current, name, "block", bundle_root))
            return
        for entry in manifest.get("files", []):
            file_path = _child_path(current, entry["path"], "file", bundle_root)
            digest.update(_normalize_manifest_path(entry["path"], "file").encode("utf-8"))
            digest.update(str(entry.get("contentSha256", "")).encode("utf-8"))
            digest.update(str(file_path.stat().st_size).encode("utf-8"))
            digest.update(str(int(file_path.stat().st_mtime_ns)).encode("utf-8"))

    visit(root)
    return digest.hexdigest()


Splits = str | tuple[str, ...] | None


def _iter_split(path: str | Path, split: Splits):
    """Yield the views of the wanted splits. Every record is still read and checked."""
    wanted = (split,) if isinstance(split, str) else split
    for view in iter_training_views(path):
        if wanted is None or view.split in wanted:
            yield view


def _ownership_eligible(view: TrainingViewExample) -> bool:
    """A record in which every remaining card is the actor's own has nothing to predict."""
    return view.metadata["eligibility"]["ownership"] and bool(view.unknown_mask.any())


def _imitation_eligible(view: TrainingViewExample) -> bool:
    return view.metadata["eligibility"]["imitation"] and view.targets.get("action") is not None


def load_supervised_jsonl(path: str | Path, split: Splits = None) -> InMemorySupervisedDataset:
    """Load ownership records. Without `split` this includes held-out test records."""
    examples = []
    records_seen = 0
    for view in _iter_split(path, split):
        records_seen += 1
        if _ownership_eligible(view):
            examples.append(view)
    if not examples:
        raise ContractError(f"supervised dataset is empty{_split_label(split)}")
    return InMemorySupervisedDataset(examples, records_seen)


def load_imitation_jsonl(path: str | Path, split: Splits = None) -> InMemoryImitationDataset:
    """Load demonstrations. Without `split` this includes held-out test records."""
    examples = []
    records_seen = 0
    for view in _iter_split(path, split):
        records_seen += 1
        if _imitation_eligible(view):
            examples.append(view)
    if not examples:
        raise ContractError(f"demonstration dataset is empty{_split_label(split)}")
    return InMemoryImitationDataset(examples, records_seen)


def _split_label(split: Splits) -> str:
    wanted = (split,) if isinstance(split, str) else split
    return f" for split {' or '.join(wanted)}" if wanted else ""


def require_records(
    examples: list[SupervisedRecord] | list[ImitationRecord], split: str, objective: str
) -> None:
    """The last check before optimization or model selection.

    Schema version 1 fixtures carry neither a split nor eligibility flags.
    """
    eligible = {"ownership": _ownership_eligible, "imitation": _imitation_eligible}[objective]
    for example in examples:
        if not isinstance(example, TrainingViewExample):
            continue
        if example.split != split:
            raise ContractError(
                f"{objective} {split} data contains a record from the {example.split} split"
            )
        if not eligible(example):
            raise ContractError(f"{objective} {split} data contains an ineligible record")


def validate_view_isolation(path: str | Path) -> None:
    """Reject duplicate decisions and stored splits that cross games or deal groups."""
    validate_training_views(path)


def validate_game_split(
    train: InMemorySupervisedDataset,
    validation: InMemorySupervisedDataset,
) -> None:
    if len(train) == 0 or len(validation) == 0:
        raise ContractError("training and validation splits must both be nonempty")
    overlap = train.game_ids() & validation.game_ids()
    if overlap:
        raise ContractError(f"game-level split leakage: {sorted(overlap)}")
    group_overlap = train.deal_group_ids() & validation.deal_group_ids()
    if group_overlap:
        raise ContractError(f"deal-group split leakage: {sorted(group_overlap)}")


def split_supervised_by_game(
    dataset: InMemorySupervisedDataset,
    validation_fraction: float,
    seed: int,
) -> tuple[InMemorySupervisedDataset, InMemorySupervisedDataset]:
    recorded = [getattr(example, "split", None) for example in dataset.examples]
    if all(split in ("train", "validation", "test") for split in recorded):
        train_examples = [example for example in dataset.examples if example.split == "train"]
        validation_examples = [
            example for example in dataset.examples if example.split == "validation"
        ]
        if not train_examples or not validation_examples:
            raise ContractError("stored train and validation splits must both be nonempty")
        train = InMemorySupervisedDataset(train_examples)
        validation = InMemorySupervisedDataset(validation_examples)
        validate_game_split(train, validation)
        return train, validation
    if any(split is not None for split in recorded):
        raise ContractError("training views must carry the stored deal-group split")
    # Schema version 1 fixtures have no stored split. View data never takes this path.
    if validation_fraction <= 0.0 or validation_fraction >= 1.0:
        raise ContractError("validation fraction must be between 0 and 1")
    group_ids = sorted(dataset.deal_group_ids())
    if len(group_ids) < 2:
        raise ContractError("deal-group split requires at least two distinct deal groups")
    rng = random.Random(seed)
    shuffled = list(group_ids)
    rng.shuffle(shuffled)
    validation_count = max(1, int(round(len(shuffled) * validation_fraction)))
    validation_count = min(validation_count, len(shuffled) - 1)
    validation_ids = set(shuffled[:validation_count])
    train_examples = [
        example for example in dataset.examples if example.deal_group_id not in validation_ids
    ]
    validation_examples = [
        example for example in dataset.examples if example.deal_group_id in validation_ids
    ]
    train = InMemorySupervisedDataset(train_examples)
    validation = InMemorySupervisedDataset(validation_examples)
    validate_game_split(train, validation)
    return train, validation


def validate_imitation_split(
    train: InMemoryImitationDataset,
    validation: InMemoryImitationDataset,
) -> dict[str, object]:
    if len(train) == 0 or len(validation) == 0:
        raise ContractError("imitation training and validation splits must both be nonempty")
    overlap = train.game_ids() & validation.game_ids()
    if overlap:
        raise ContractError(f"imitation game-level split leakage: {sorted(overlap)}")
    group_overlap = train.deal_group_ids() & validation.deal_group_ids()
    if group_overlap:
        raise ContractError(f"imitation deal-group split leakage: {sorted(group_overlap)}")
    return {
        "trainGameIds": sorted(train.game_ids()),
        "validationGameIds": sorted(validation.game_ids()),
        "trainDealGroupIds": sorted(train.deal_group_ids()),
        "validationDealGroupIds": sorted(validation.deal_group_ids()),
        "dealGroupMetadata": "present",
    }


def validate_split_manifest(
    manifest: dict[str, object],
    train: InMemorySupervisedDataset,
    validation: InMemorySupervisedDataset,
) -> None:
    train_ids = set(manifest.get("trainGameIds", []))
    validation_ids = set(manifest.get("validationGameIds", []))
    if not train_ids or not validation_ids:
        raise ContractError("split manifest must list train and validation game IDs")
    if train_ids & validation_ids:
        raise ContractError("split manifest leaks games across train and validation")
    if train.game_ids() != train_ids or validation.game_ids() != validation_ids:
        raise ContractError("split manifest does not match the loaded datasets")
    validate_game_split(train, validation)
