"""Mixed precision and learning-rate schedules."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any

import torch

from literature_ai.contracts.errors import ContractError


def _bf16_supported() -> bool:
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def resolve_precision(requested: str, device: torch.device) -> str:
    if device.type != "cuda":
        if requested in ("fp32", "auto"):
            return "fp32"
        raise ContractError(f"precision {requested} needs a CUDA device; use fp32 or auto on CPU")
    if requested == "auto":
        return "bf16" if _bf16_supported() else "fp16"
    if requested == "bf16" and not _bf16_supported():
        raise ContractError("this GPU does not support bf16; use fp16 or auto")
    return requested


class Precision:
    def __init__(self, requested: str, device: torch.device) -> None:
        self.device = device
        self.mode = resolve_precision(requested, device)
        self.dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(self.mode)
        self.scaler = (
            torch.amp.GradScaler("cuda") if self.mode == "fp16" and device.type == "cuda" else None
        )

    def autocast(self):
        if self.dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.dtype)

    def backward(self, loss: torch.Tensor) -> None:
        if self.scaler is None:
            loss.backward()
        else:
            self.scaler.scale(loss).backward()

    def unscale(self, optimizer: torch.optim.Optimizer) -> None:
        if self.scaler is not None:
            self.scaler.unscale_(optimizer)

    def step(self, optimizer: torch.optim.Optimizer) -> bool:
        """Apply the update. Returns False when the scaler skipped it."""
        if self.scaler is None:
            optimizer.step()
            return True
        before = self.scaler.get_scale()
        self.scaler.step(optimizer)
        self.scaler.update()
        return self.scaler.get_scale() >= before

    def state(self) -> dict[str, Any] | None:
        return None if self.scaler is None else self.scaler.state_dict()

    def restore(self, state: dict[str, Any] | None) -> None:
        if self.scaler is not None and state:
            self.scaler.load_state_dict(state)


def learning_rate_factor(kind: str, step: int, warmup: int, total: int, floor: float) -> float:
    """The share of the base learning rate used by update `step`, counted from 0."""
    if warmup and step < warmup:
        return (step + 1) / warmup
    if kind == "constant":
        return 1.0
    total = max(total, warmup + 1)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    shape = 0.5 * (1.0 + math.cos(math.pi * progress)) if kind == "cosine" else 1.0 - progress
    return floor + (1.0 - floor) * shape


def full_precision(values: torch.Tensor) -> torch.Tensor:
    """Losses and masks are computed in at least float32."""
    return values.float() if values.dtype in (torch.float16, torch.bfloat16) else values
