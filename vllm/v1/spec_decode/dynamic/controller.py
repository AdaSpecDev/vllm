# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Protocol

from vllm.v1.spec_decode.dynamic.state_machine import ControllerSignals


class Controller(Protocol):
    """CPU-side policy for choosing a single draft length for a batch."""

    def forward(self, batch: ControllerSignals) -> int:
        """Return an integer between zero and batch.max_k, inclusive."""
        ...
