from __future__ import annotations

import json
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from literature_ai.contracts.errors import ContractError

REPO_ROOT = Path(__file__).resolve().parents[3]
BRIDGE_SCRIPT = Path(__file__).resolve().parents[2] / "bridge" / "engine_server.ts"

# Far longer than any request takes, so only a hanging process runs into it.
RESPONSE_SECONDS = 120.0


class EngineBridge:
    """Persistent Node process that owns authoritative engine state.

    One process can hold many games. Each has an environment number, and the
    methods that take none play environment 0.
    """

    def __init__(self, timeout: float = RESPONSE_SECONDS) -> None:
        self.timeout = timeout
        self._lines: queue.SimpleQueue[str] = queue.SimpleQueue()
        # A file cannot fill up and block the process, as an unread pipe would.
        self._errors = tempfile.TemporaryFile()  # noqa: SIM115
        self._process = subprocess.Popen(
            [
                "node",
                "--experimental-strip-types",
                str(BRIDGE_SCRIPT),
            ],
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._errors,
            text=True,
            # Ctrl+C reaches every process of the group. The trainer finishes its
            # update first and still needs the engine for that.
            **(
                {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                if sys.platform == "win32"
                else {"start_new_session": True}
            ),
        )
        # Reading on a thread makes a timeout possible, also on Windows.
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        try:
            for line in self._process.stdout or ():
                self._lines.put(line)
        except (OSError, ValueError):
            pass
        self._lines.put("")

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.send(payload)
        return self.receive()

    def send(self, payload: dict[str, Any]) -> None:
        """Start a request. `receive` returns its answer, and only one may be open."""
        if self._process.stdin is None or self._errors.closed:
            raise ContractError("engine bridge is closed")
        try:
            self._process.stdin.write(json.dumps(payload) + "\n")
            self._process.stdin.flush()
        except (OSError, ValueError):
            self._lines.put("")

    def receive(self) -> dict[str, Any]:
        try:
            line = self._lines.get(timeout=self.timeout)
        except queue.Empty:
            # A late answer would be taken for the next one, so the process must go.
            self._process.kill()
            raise ContractError(
                f"engine bridge gave no answer within {self.timeout:g} seconds"
            ) from None
        if not line:
            if self._errors.closed:
                raise ContractError("engine bridge is closed")
            self._errors.seek(0)
            errors = self._errors.read().decode("utf-8", "replace")
            raise ContractError(f"engine bridge exited: {errors}")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as error:
            self._process.kill()
            raise ContractError("engine bridge sent a malformed answer") from error
        if not isinstance(response, dict) or not response.get("ok"):
            error = response.get("error") if isinstance(response, dict) else response
            raise ContractError(f"engine bridge error: {error}")
        return response

    def send_batch(self, requests: list[dict[str, Any]]) -> None:
        self.send({"op": "batch", "requests": requests})

    def receive_batch(self, environments: list[int]) -> list[dict[str, Any]]:
        """The answers for these environments, in order. One failure fails the batch."""
        responses = self.receive().get("responses")
        if (
            not isinstance(responses, list)
            or [item.get("env") for item in responses] != environments
        ):
            raise ContractError("engine bridge answered for other environments than were asked")
        for item in responses:
            if not item.get("ok"):
                raise ContractError(
                    f"engine bridge error in environment {item['env']}: {item.get('error')}"
                )
        return responses

    def reset(
        self, seed: int, game_id: str | None = None, ratings: list[int] | None = None
    ) -> dict[str, Any]:
        """`ratings` are the memory ratings of the six seats, in seat order."""
        payload: dict[str, Any] = {"op": "reset", "seed": seed}
        if ratings is not None:
            payload["ratings"] = ratings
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

    def boundary(self) -> dict[str, Any]:
        """Memory sizes, and the critic inputs of an unfinished game, by seat number."""
        return self.request({"op": "boundary"})

    def close(self) -> None:
        if self._process.poll() is None:
            try:
                self.request({"op": "close"})
            except ContractError:
                pass
            self._process.terminate()
        self._process.wait(timeout=5)
        self._reader.join(timeout=5)
        for stream in (self._process.stdin, self._process.stdout, self._errors):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


class BridgePool:
    """Games spread over several engine processes, which work at the same time.

    A process answers one batch at a time, so what each game sees never depends
    on how fast another one is.
    """

    def __init__(self, workers: int, timeout: float = RESPONSE_SECONDS) -> None:
        if workers < 1:
            raise ContractError("a bridge pool needs at least one process")
        self.bridges: list[EngineBridge] = []
        try:
            for _ in range(workers):
                self.bridges.append(EngineBridge(timeout))
        except BaseException:
            self.close()
            raise

    def __len__(self) -> int:
        return len(self.bridges)

    def close(self) -> None:
        for bridge in self.bridges:
            bridge.close()
