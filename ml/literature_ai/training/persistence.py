"""Optional private backups of recovery checkpoints outside the training machine.

A backup bundle is a directory holding one or more checkpoints and a
`bundle.json` that lists the SHA-256 of each file. Nothing is uploaded unless
`production.remoteBackupBackend` is set.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Protocol

from literature_ai.contracts.errors import ContractError
from literature_ai.training.checkpoints import (
    checkpoint_sha256,
    load_training_checkpoint,
    write_json_atomic,
)

BUNDLE_VERSION = "literature-checkpoint-bundle/1"
BUNDLE_MANIFEST = "bundle.json"


def create_bundle(files: list[Path], destination: Path, metadata: dict[str, Any]) -> Path:
    """Copy finished checkpoints into a new bundle directory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".bundle-", dir=destination.parent))
    try:
        entries = []
        for source in files:
            load_training_checkpoint(source)
            target = staging / source.name
            shutil.copyfile(source, target)
            entries.append(
                {
                    "name": source.name,
                    "sha256": checkpoint_sha256(target),
                    "bytes": target.stat().st_size,
                }
            )
        write_json_atomic(
            staging / BUNDLE_MANIFEST,
            {"version": BUNDLE_VERSION, "created": time.time(), "files": entries, **metadata},
        )
        staging.replace(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def verify_bundle(directory: str | Path) -> dict[str, Any]:
    root = Path(directory)
    manifest_path = root / BUNDLE_MANIFEST
    if not manifest_path.is_file():
        raise ContractError(f"checkpoint bundle has no {BUNDLE_MANIFEST}: {root}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ContractError("checkpoint bundle manifest is unreadable") from error
    if manifest.get("version") != BUNDLE_VERSION or not manifest.get("files"):
        raise ContractError("unsupported or empty checkpoint bundle")
    for entry in manifest["files"]:
        name = str(entry.get("name", ""))
        if not name or Path(name).name != name:
            raise ContractError("checkpoint bundle lists an invalid file name")
        path = root / name
        if not path.is_file():
            raise ContractError(f"checkpoint bundle is missing {name}")
        if checkpoint_sha256(path) != entry.get("sha256"):
            raise ContractError(f"checkpoint bundle SHA-256 differs for {name}")
    return manifest


def discover_bundles(root: str | Path, depth: int = 4) -> list[Path]:
    """Bundles under a directory, newest first."""
    base = Path(root)
    found: list[tuple[float, Path]] = []
    for current, directories, files in os.walk(base):
        here = Path(current)
        if len(here.relative_to(base).parts) >= depth:
            directories.clear()
        directories[:] = [name for name in directories if not name.startswith(".")]
        if BUNDLE_MANIFEST in files:
            try:
                created = float(json.loads((here / BUNDLE_MANIFEST).read_text())["created"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            found.append((created, here))
            directories.clear()
    return [path for _created, path in sorted(found, reverse=True)]


def restore_bundle(bundle: str | Path, destination: str | Path) -> Path:
    """Verify a bundle, copy it into a writable directory and return the recovery checkpoint."""
    manifest = verify_bundle(bundle)
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        path = target / entry["name"]
        if path.exists():
            if checkpoint_sha256(path) != entry["sha256"]:
                raise ContractError(f"refusing to replace a different checkpoint: {path}")
            continue
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        shutil.copyfile(Path(bundle) / entry["name"], temporary)
        if checkpoint_sha256(temporary) != entry["sha256"]:
            temporary.unlink(missing_ok=True)
            raise ContractError(f"restored checkpoint SHA-256 differs for {entry['name']}")
        temporary.replace(path)
    name = manifest.get("recovery", manifest["files"][0]["name"])
    if name not in {entry["name"] for entry in manifest["files"]}:
        raise ContractError("checkpoint bundle names a recovery file it does not hold")
    recovery = target / name
    load_training_checkpoint(recovery)
    return recovery


class BackupStore(Protocol):
    def publish(self, bundle: Path, name: str) -> None: ...


class FilesystemStore:
    """Keeps every published bundle as its own directory."""

    def __init__(self, destination: str | Path) -> None:
        self.root = Path(destination)

    def publish(self, bundle: Path, name: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        final = self.root / name
        if final.exists():
            raise ContractError(f"backup {name} already exists")
        staging = self.root / f".{name}.partial"
        shutil.rmtree(staging, ignore_errors=True)
        try:
            shutil.copytree(bundle, staging)
            verify_bundle(staging)
            staging.replace(final)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise


class KaggleCommandError(ContractError):
    """Sanitized error from the Kaggle CLI (never includes raw subprocess output)."""


class KaggleVerificationError(ContractError):
    """Upload completed, but verification did not; do not upload again on retry."""


class KaggleDatasetStore:
    """Adds a new version to an existing private Kaggle dataset.

    Credentials come from KAGGLE_API_TOKEN or KAGGLE_USERNAME and KAGGLE_KEY.
    Earlier versions stay in the dataset's version history.
    """

    def __init__(
        self,
        destination: str,
        timeout: float = 600.0,
        runner=subprocess.run,
        *,
        verification_retries: int = 3,
        retry_seconds: float = 5.0,
    ) -> None:
        if destination.count("/") != 1:
            raise ContractError("kaggle destination must be owner/dataset")
        self.destination = destination
        self.timeout = timeout
        self.runner = runner
        self.verification_retries = max(0, verification_retries)
        self.retry_seconds = max(0.0, retry_seconds)

    @staticmethod
    def available() -> bool:
        return bool(
            os.environ.get("KAGGLE_API_TOKEN")
            or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        )

    def _run(self, arguments: list[str]) -> str:
        operation = arguments[1]
        try:
            result = self.runner(
                ["kaggle", *arguments],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise KaggleCommandError(f"kaggle {operation} timed out") from None
        except OSError:
            raise KaggleCommandError(f"kaggle {operation} could not start") from None
        if result.returncode != 0:
            # The CLI can print signed URLs and credentials. Report only a recognized
            # HTTP status and the exit code, never its unfiltered stdout or stderr.
            output = (result.stdout or "") + "\n" + (result.stderr or "")
            status = re.search(r"\b([45][0-9]{2})\s+(?:Client Error|Server Error)", output)
            detail = f", HTTP {status.group(1)}" if status else ""
            raise KaggleCommandError(
                f"kaggle {operation} failed (exit code {result.returncode}{detail})"
            )
        return result.stdout or ""

    def publish(self, bundle: Path, name: str) -> None:
        if not self.available():
            raise ContractError("Kaggle credentials are not set in the environment")
        expected = verify_bundle(bundle)
        with tempfile.TemporaryDirectory() as scratch:
            upload = Path(scratch) / "upload"
            shutil.copytree(bundle, upload)
            (upload / "dataset-metadata.json").write_text(
                json.dumps({"id": self.destination}), encoding="utf-8"
            )
            self._run(["datasets", "version", "-p", str(upload), "-m", name, "-q"])

            # Kaggle can list and serve individual files even when its dataset archive
            # endpoint returns 404. Read only the names in the verified local manifest.
            # Retrying this phase must not create additional dataset versions.
            for attempt in range(self.verification_retries + 1):
                try:
                    with tempfile.TemporaryDirectory(dir=scratch) as folder:
                        check = Path(folder)
                        names = [BUNDLE_MANIFEST, *(entry["name"] for entry in expected["files"])]
                        for filename in names:
                            self._run(
                                [
                                    "datasets",
                                    "download",
                                    self.destination,
                                    "-f",
                                    filename,
                                    "-p",
                                    str(check),
                                    "--unzip",
                                    "-q",
                                ]
                            )
                        received = verify_bundle(check)
                        if received != expected:
                            raise ContractError("downloaded manifest differs from uploaded manifest")
                    return
                except Exception as error:  # verification failures must never re-upload
                    if attempt == self.verification_retries:
                        detail = (
                            str(error) if isinstance(error, KaggleCommandError)
                            else type(error).__name__
                        )
                        raise KaggleVerificationError(
                            f"Kaggle upload completed but verification failed: {detail}"
                        ) from None
                    time.sleep(self.retry_seconds * (attempt + 1))


def build_store(settings: dict[str, Any]) -> BackupStore:
    if settings["kind"] == "filesystem":
        return FilesystemStore(settings["destination"])
    return KaggleDatasetStore(
        settings["destination"],
        float(settings.get("timeoutSeconds", 600)),
        verification_retries=int(settings.get("retries", 3)),
        retry_seconds=float(settings.get("retrySeconds", 5)),
    )


class RemoteBackup:
    """Publishes checkpoints on a background thread, so training never waits for it."""

    def __init__(
        self, settings: dict[str, Any], store: BackupStore | None = None, companions=None
    ) -> None:
        self.settings = settings
        self.every = float(settings.get("everySeconds", 1200))
        self.retries = max(0, int(settings.get("retries", 3)))
        self.retry_seconds = float(settings.get("retrySeconds", 5))
        self.timeout = float(settings.get("timeoutSeconds", 600))
        self.companions = companions or (lambda: [])
        self.store = store or build_store(settings)
        self.unavailable: str | None = None
        if isinstance(self.store, KaggleDatasetStore) and not self.store.available():
            self.unavailable = "Kaggle credentials are not set"
        self.last_success: float | None = None
        self.last_step: int | None = None
        self.last_attempt = -float("inf")
        self.failures = 0
        self.error: str | None = None
        self._thread: threading.Thread | None = None
        self._staging = Path(tempfile.mkdtemp(prefix="literature-backup-"))
        self._count = 0

    def offer(self, path: Path, step: int, force: bool = False) -> bool:
        if self.unavailable is not None:
            return False
        now = time.monotonic()
        if not force and now - self.last_attempt < self.every:
            return False
        if self._thread is not None and self._thread.is_alive():
            if not force:
                return False
            self._thread.join(self.timeout)
            if self._thread.is_alive():
                return False
        self.last_attempt = now
        self._count += 1
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-step{step:09d}-{self._count:03d}"
        files = [path, *[item for item in self.companions() if item.exists() and item != path]]
        bundle = create_bundle(files, self._staging / name, {"recovery": path.name, "step": step})
        self._thread = threading.Thread(
            target=self._publish, args=(bundle, name, step), daemon=True
        )
        self._thread.start()
        return True

    def _publish(self, bundle: Path, name: str, step: int) -> None:
        try:
            for attempt in range(self.retries + 1):
                try:
                    self.store.publish(bundle, name)
                except Exception as error:  # noqa: BLE001 - a failed backup must not stop training
                    self.error = (
                        str(error)
                        if isinstance(error, (KaggleCommandError, KaggleVerificationError))
                        else type(error).__name__
                    )
                    if isinstance(error, KaggleVerificationError):
                        break  # the upload already succeeded; verification retried internally
                    if attempt < self.retries:
                        time.sleep(self.retry_seconds * (attempt + 1))
                    continue
                self.last_success, self.last_step, self.error = time.monotonic(), step, None
                return
            self.failures += 1
            print(f"remote backup failed: {self.error}", file=sys.stderr, flush=True)
        finally:
            shutil.rmtree(bundle, ignore_errors=True)

    def status(self) -> dict[str, float]:
        values: dict[str, float] = {
            "checkpoints/remote_backup_enabled": 1.0,
            "checkpoints/remote_backup_available": 0.0 if self.unavailable else 1.0,
            "checkpoints/remote_backup_failures": float(self.failures),
        }
        if self.last_success is not None and self.last_step is not None:
            values["checkpoints/remote_backup_age_seconds"] = time.monotonic() - self.last_success
            values["checkpoints/remote_backup_step"] = float(self.last_step)
        return values

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "available": self.unavailable is None,
            "unavailableReason": self.unavailable,
            "lastStep": self.last_step,
            "ageSeconds": None
            if self.last_success is None
            else time.monotonic() - self.last_success,
            "failures": self.failures,
            "error": self.error,
        }

    def close(self) -> None:
        if self._thread is not None:
            self._thread.join(self.timeout)
        if self._thread is None or not self._thread.is_alive():
            shutil.rmtree(self._staging, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Find, verify and restore checkpoint bundles")
    commands = parser.add_subparsers(dest="command", required=True)
    find = commands.add_parser("discover")
    find.add_argument("root")
    check = commands.add_parser("verify")
    check.add_argument("bundle")
    restore = commands.add_parser("restore")
    restore.add_argument("bundle")
    restore.add_argument("destination")
    pack = commands.add_parser("pack")
    pack.add_argument("destination")
    pack.add_argument("checkpoints", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "discover":
        print(json.dumps([str(path) for path in discover_bundles(args.root)], indent=2))
    elif args.command == "verify":
        print(json.dumps(verify_bundle(args.bundle), indent=2))
    elif args.command == "restore":
        print(restore_bundle(args.bundle, args.destination))
    else:
        files = [Path(item) for item in args.checkpoints]
        print(create_bundle(files, Path(args.destination), {"recovery": files[0].name}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
