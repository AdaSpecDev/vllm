# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class BatchMetadata:
    """Known context lengths for the scheduled requests and the draft limit."""

    context_lengths: tuple[int, ...]
    max_k: int

    @property
    def batch_size(self) -> int:
        return len(self.context_lengths)


class Controller(Protocol):
    """CPU-side policy for choosing a single draft length for a batch."""

    def forward(self, batch: BatchMetadata) -> int:
        """Return an integer between zero and batch.max_k, inclusive."""
        ...
