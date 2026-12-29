"""Optional Weights & Biases output. No failure here may stop a training run."""

from __future__ import annotations

import importlib
import logging
import netrc
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from literature_ai.training.observability import ObservabilityConfig, uploaded_metadata

LOGGER = logging.getLogger("literature_ai.observability")
# Each of these turns off something W&B would otherwise collect by itself.
PRIVACY_SETTINGS: dict[str, Any] = {
    "disable_code": True,
    "save_code": False,
    "disable_git": True,
    "disable_job_creation": True,
    "console": "off",
    "host": "",
    "x_disable_meta": True,
    "x_disable_stats": True,
    "x_disable_machine_info": True,
    "x_save_requirements": False,
}


def describe_error(error: BaseException) -> str:
    text = str(error).splitlines()[0][:200] if str(error) else ""
    secret = os.environ.get("WANDB_API_KEY")
    if secret:
        text = text.replace(secret, "[key]")
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def has_credentials() -> bool:
    """Whether a key is configured. W&B would otherwise stop and prompt for one."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    host = urlparse(os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")).hostname or ""
    candidates = [os.environ.get("NETRC"), Path.home() / ".netrc", Path.home() / "_netrc"]
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        try:
            if netrc.netrc(str(candidate)).authenticators(host):
                return True
        except (OSError, netrc.NetrcParseError):
            continue
    return False


class WandbSink:
    """One W&B run. The first error closes it, and training carries on."""

    def __init__(self, run: Any, mode: str) -> None:
        self._run = run
        self.mode = mode
        self.error: str | None = None

    @classmethod
    def start(
        cls,
        config: ObservabilityConfig,
        run_id: str,
        run_name: str,
        metadata: dict[str, Any],
        directory: Path,
        resume: bool,
    ) -> WandbSink | None:
        if config.wandb_mode == "disabled":
            return None
        try:
            wandb = importlib.import_module("wandb")
        except Exception as error:
            LOGGER.warning(
                "W&B is off: %s. Install it with `uv sync --extra tracking`. "
                "Local logging continues.",
                describe_error(error),
            )
            return None
        modes = [config.wandb_mode]
        if config.wandb_mode == "online":
            modes.append("offline")
            if not has_credentials():
                LOGGER.warning("No W&B credentials found, so this run is recorded offline.")
                modes = ["offline"]
        for mode in modes:
            try:
                run = cls._init(wandb, config, mode, run_id, run_name, metadata, directory, resume)
                return cls(run, mode)
            except Exception as error:
                LOGGER.warning("W&B %s start failed: %s.", mode, describe_error(error))
        LOGGER.warning("W&B is off for this run. Local logging continues.")
        return None

    @staticmethod
    def _init(
        wandb: Any,
        config: ObservabilityConfig,
        mode: str,
        run_id: str,
        run_name: str,
        metadata: dict[str, Any],
        directory: Path,
        resume: bool,
    ) -> Any:
        settings = {
            **PRIVACY_SETTINGS,
            "silent": True,
            "init_timeout": config.init_timeout_seconds,
        }
        supported = getattr(wandb.Settings, "model_fields", None)
        if supported is not None:
            missing = sorted(set(PRIVACY_SETTINGS) - set(supported))
            if missing:
                raise RuntimeError(f"upgrade wandb: this version cannot turn off {missing}")
            if "finish_timeout" in supported:
                settings["finish_timeout"] = 60.0
        run = wandb.init(
            project=config.project,
            entity=config.entity,
            id=run_id,
            name=run_name,
            dir=str(directory),
            mode=mode,
            resume="allow" if resume else None,
            config=uploaded_metadata(metadata),
            settings=wandb.Settings(**settings),
        )
        # W&B's own step only counts log calls, so every chart uses ours instead.
        run.define_metric("global_step", hidden=True)
        run.define_metric("*", step_metric="global_step")
        return run

    def log(self, metrics: dict[str, float]) -> None:
        self._attempt("logging", lambda run: run.log(metrics))

    def summarize(self, values: dict[str, Any]) -> None:
        self._attempt("summary", lambda run: run.summary.update(values))

    def finish(self, exit_code: int) -> None:
        self._attempt("finish", lambda run: run.finish(exit_code=exit_code))
        self._run = None

    def _attempt(self, action: str, call: Any) -> None:
        if self._run is None:
            return
        try:
            call(self._run)
        except Exception as error:
            self.error = f"{action}: {describe_error(error)}"
            LOGGER.warning(
                "W&B %s failed: %s. W&B is off for the rest of this run; local logging continues.",
                action,
                describe_error(error),
            )
            run, self._run = self._run, None
            if action != "finish":
                try:
                    run.finish(exit_code=1)
                except Exception:
                    LOGGER.debug("W&B did not close cleanly after an error")
