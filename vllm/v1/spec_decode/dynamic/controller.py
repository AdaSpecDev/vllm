# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class BatchMetadata:
    """Known context lengths for the scheduled requests and the draft limit."""

    context_lengths: tuple[int, ...]
    max_k: int
    drafted_by_position: tuple[int, ...] = ()
    accepted_by_position: tuple[int, ...] = ()
    scheduled_prefill_tokens: int = 0

    @property
    def batch_size(self) -> int:
        return len(self.context_lengths)


class Controller(Protocol):
    """CPU-side policy for choosing a single draft length for a batch."""

    def forward(self, batch: BatchMetadata) -> int:
        """Return an integer between zero and batch.max_k, inclusive."""
        ...


class AcceptanceHistory:
    """Position counts from the last completed scheduler steps."""

    def __init__(self, max_k: int, window: int = 16) -> None:
        self.max_k = max_k
        self.steps: deque[tuple[list[int], list[int]]] = deque(maxlen=window)
        self.clear()

    def clear(self) -> None:
        self.steps.clear()
        self.drafted = [0] * self.max_k
        self.accepted = [0] * self.max_k

    def record_step(self, outcomes: list[tuple[int, int]]) -> None:
        drafted = [0] * self.max_k
        accepted = [0] * self.max_k
        for proposed_count, accepted_count in outcomes:
            for index in range(proposed_count):
                drafted[index] += 1
            for index in range(accepted_count):
                accepted[index] += 1

        if len(self.steps) == self.steps.maxlen:
            previous_drafted, previous_accepted = self.steps.popleft()
            for index in range(self.max_k):
                self.drafted[index] -= previous_drafted[index]
                self.accepted[index] -= previous_accepted[index]

        for index in range(self.max_k):
            self.drafted[index] += drafted[index]
            self.accepted[index] += accepted[index]
        self.steps.append((drafted, accepted))

    def snapshot(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return tuple(self.drafted), tuple(self.accepted)
