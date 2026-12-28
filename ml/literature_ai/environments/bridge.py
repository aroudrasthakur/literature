from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from literature_ai.contracts.errors import ContractError

REPO_ROOT = Path(__file__).resolve().parents[3]
BRIDGE_SCRIPT = Path(__file__).resolve().parents[2] / "bridge" / "engine_server.ts"


class EngineBridge:
    """Persistent Node process that owns authoritative engine state."""

    def __init__(self) -> None:
        self._process = subprocess.Popen(
            [
                "node",
                "--experimental-strip-types",
                str(BRIDGE_SCRIPT),
            ],
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._process.stdin is None or self._process.stdout is None:
            raise ContractError("engine bridge is closed")
        self._process.stdin.write(json.dumps(payload) + "\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            stderr = self._process.stderr.read() if self._process.stderr else ""
            raise ContractError(f"engine bridge exited: {stderr}")
        response = json.loads(line)
        if not response.get("ok"):
            raise ContractError(f"engine bridge error: {response.get('error')}")
        return response

    def reset(self, seed: int, game_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": "reset", "seed": seed}
        if game_id is not None:
            payload["gameId"] = game_id
        return self.request(payload)["status"]

    def status(self) -> dict[str, Any]:
        return self.request({"op": "status"})["status"]

    def observe(self, seat: str) -> dict[str, Any]:
        return self.request({"op": "observe", "seat": seat})["observation"]

    def actor_input(self, seat: str) -> dict[str, Any]:
        return self.request({"op": "actor_input", "seat": seat})["actorInput"]

    def legal(self, seat: str) -> dict[str, Any]:
        return self.request({"op": "legal", "seat": seat})["legalActions"]

    def critic(self, seat: str) -> dict[str, Any]:
        return self.request({"op": "critic", "seat": seat})["critic"]

    def step(self, seat: str, action: dict[str, Any]) -> dict[str, Any]:
        return self.request({"op": "step", "seat": seat, "action": action})["status"]

    def advance_clock(self) -> dict[str, Any]:
        return self.request({"op": "advance_clock"})["status"]

    def timer(self) -> dict[str, Any]:
        return self.request({"op": "timer"})["status"]

    def close(self) -> None:
        if self._process.poll() is None:
            try:
                self.request({"op": "close"})
            except ContractError:
                pass
            self._process.terminate()
            self._process.wait(timeout=5)
