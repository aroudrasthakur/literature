"""Exercise Kaggle verification without contacting the service."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from literature_ai.contracts.errors import ContractError
from literature_ai.training.persistence import (
    BUNDLE_VERSION,
    KaggleCommandError,
    KaggleDatasetStore,
    KaggleVerificationError,
    RemoteBackup,
)


class FakeKaggle:
    def __init__(self, *, fail_downloads=0, corrupt=False, stale=False):
        self.fail_downloads = fail_downloads
        self.corrupt = corrupt
        self.stale = stale
        self.uploads = 0
        self.files = {}
        self.downloads = []

    def __call__(self, args, **kwargs):
        assert args[:2] == ["kaggle", "datasets"]
        folder = Path(args[args.index("-p") + 1])
        if args[2] == "version":
            self.uploads += 1
            self.files = {
                p.name: p.read_bytes()
                for p in folder.iterdir()
                if p.name != "dataset-metadata.json"
            }
            if self.stale:
                manifest = json.loads(self.files["bundle.json"])
                manifest["step"] -= 1
                self.files["bundle.json"] = json.dumps(manifest).encode()
            return subprocess.CompletedProcess(args, 0, "", "")
        assert args[2] == "download"
        assert "-f" in args, "Whole-dataset download is not supported"
        filename = args[args.index("-f") + 1]
        self.downloads.append(filename)
        if self.fail_downloads:
            self.fail_downloads -= 1
            return subprocess.CompletedProcess(
                args, 1, "", "404 Client Error: Not Found; secret=do-not-log"
            )
        content = self.files[filename]
        if self.corrupt and filename.endswith(".pt"):
            content += b"corrupt"
        (folder / filename).write_bytes(content)
        return subprocess.CompletedProcess(args, 0, "", "")


class TestKaggleBackup(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        credentials = patch.dict(os.environ, {"KAGGLE_API_TOKEN": "test-only"})
        credentials.start()
        self.addCleanup(credentials.stop)
        self.bundle = Path(self.scratch.name) / "bundle"
        self.bundle.mkdir()
        entries = []
        for name, data in (
            ("supervised-latest.pt", b"latest"),
            ("supervised.pt", b"best"),
        ):
            (self.bundle / name).write_bytes(data)
            entries.append(
                {"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            )
        (self.bundle / "bundle.json").write_text(
            json.dumps(
                {
                    "version": BUNDLE_VERSION,
                    "created": 1234.0,
                    "files": entries,
                    "step": 25,
                    "recovery": entries[0]["name"],
                }
            ),
            encoding="utf-8",
        )

    @staticmethod
    def store(fake, retries=2):
        return KaggleDatasetStore(
            "owner/checkpoints",
            runner=fake,
            verification_retries=retries,
            retry_seconds=0,
        )

    def test_download_manifest_and_all_files(self):
        fake = FakeKaggle()
        self.store(fake).publish(self.bundle, "step25")
        self.assertEqual(fake.uploads, 1)
        self.assertEqual(
            fake.downloads, ["bundle.json", "supervised-latest.pt", "supervised.pt"]
        )

    def test_retry_download_without_reupload(self):
        fake = FakeKaggle(fail_downloads=1)
        self.store(fake).publish(self.bundle, "step25")
        self.assertEqual(fake.uploads, 1)
        self.assertEqual(fake.downloads[:2], ["bundle.json", "bundle.json"])

    def test_remote_worker_does_not_reupload_after_verification_exhausted(self):
        fake = FakeKaggle(fail_downloads=99)
        backup = RemoteBackup(
            {"retries": 3, "retrySeconds": 0}, store=self.store(fake)
        )
        self.addCleanup(backup.close)
        staging = backup._staging / "test"
        shutil.copytree(self.bundle, staging)
        backup._publish(staging, "step25", 25)
        self.assertEqual(fake.uploads, 1)
        self.assertEqual(len(fake.downloads), 3)
        self.assertEqual(backup.failures, 1)
        self.assertIsNone(backup.last_step)
        self.assertIn("HTTP 404", backup.error)
        self.assertNotIn("do-not-log", backup.error)

    def test_corrupted_and_stale_backups_are_rejected(self):
        for fake in (FakeKaggle(corrupt=True), FakeKaggle(stale=True)):
            with self.subTest(fake=fake):
                with self.assertRaises(KaggleVerificationError):
                    self.store(fake, retries=0).publish(self.bundle, "step25")
                self.assertEqual(fake.uploads, 1)

    def test_invalid_local_bundle_is_rejected_before_upload(self):
        (self.bundle / "supervised.pt").write_bytes(b"changed")
        fake = FakeKaggle()
        with self.assertRaises(ContractError):
            self.store(fake).publish(self.bundle, "step25")
        self.assertEqual(fake.uploads, 0)

    def test_cli_timeout_is_sanitized(self):
        def timeout(args, **kwargs):
            raise subprocess.TimeoutExpired(args, 1, stderr="secret=do-not-log")

        with self.assertRaisesRegex(KaggleCommandError, "^kaggle version timed out$"):
            self.store(timeout).publish(self.bundle, "step25")
