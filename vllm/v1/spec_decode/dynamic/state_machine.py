# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from bisect import insort
from collections import deque
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ControllerSignals:
    now: float
    qps: float
    max_k: int
    drafted_by_position: tuple[int, ...] = ()
    accepted_by_position: tuple[int, ...] = ()

    arrival_cv: float | None = None

    @property
    def acceptance(self) -> float | None:
        drafted = sum(self.drafted_by_position)
        return sum(self.accepted_by_position) / drafted if drafted else None


class ArrivalHistory:
    """Arrival QPS over a fixed wall-time window, including idle time."""

    def __init__(self, window_seconds: float = 1.0):
        if not isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("window_seconds must be positive and finite")
        self.window_seconds = window_seconds
        self.arrivals: deque[float] = deque()

    def record(self, now: float, *, arrived_at: float | None = None) -> None:
        """Record ingress time in the same monotonic clock as ``now``."""
        arrived_at = now if arrived_at is None else arrived_at
        if not isfinite(now) or not isfinite(arrived_at) or arrived_at > now:
            raise ValueError("Arrival must be finite and no later than now")
        self.qps(now)
        if arrived_at <= now - self.window_seconds:
            return
        if not self.arrivals or arrived_at >= self.arrivals[-1]:
            self.arrivals.append(arrived_at)
        else:
            insort(self.arrivals, arrived_at)

    def qps(self, now: float) -> float:
        while self.arrivals and self.arrivals[0] <= now - self.window_seconds:
            self.arrivals.popleft()
        return len(self.arrivals) / self.window_seconds

    def interarrival_cv(self, now: float) -> float | None:
        """Coefficient of variation; unavailable until three arrivals exist."""
        self.qps(now)
        times = list(self.arrivals)
        gaps = [b - a for a, b in zip(times, times[1:])]
        if len(gaps) < 2:
            return None
        mean = sum(gaps) / len(gaps)
        if mean <= 0:
            return None
        return (sum((gap - mean) ** 2 for gap in gaps) / len(gaps)) ** 0.5 / mean


@dataclass(frozen=True)
class Transition:
    """Explicit edge; distinct reverse-edge bounds provide hysteresis."""

    source: int
    target: int
    min_qps: float = 0.0
    max_qps: float = float("inf")
    min_acceptance: float = 0.0
    max_acceptance: float = 1.0

    def __post_init__(self):
        if any(type(k) is not int or k < 0 for k in (self.source, self.target)):
            raise ValueError("States must be nonnegative integer draft lengths")
        if not 0 <= self.min_qps < self.max_qps:
            raise ValueError("Invalid QPS interval")
        if not 0 <= self.min_acceptance <= self.max_acceptance <= 1:
            raise ValueError("Invalid acceptance interval")

    def matches(self, signals: ControllerSignals) -> bool:
        a = signals.acceptance
        return (
            a is not None
            and self.min_qps <= signals.qps < self.max_qps
            and self.min_acceptance <= a <= self.max_acceptance
        )


class StateMachineController:
    """First matching edge wins; thresholds must be calibrated externally.

    Subclass with a zero-argument constructor to use the scheduler hook.
    Startup and periodic exits from k=0 use k=1 to obtain fresh evidence.
    """

    def __init__(
        self,
        transitions: tuple[Transition, ...],
        *,
        min_drafts: int = 32,
        consecutive: int = 3,
        dwell_seconds: float = 1.0,
        probe_seconds: float = 5.0,
    ):
        if any(type(n) is not int or n < 1 for n in (min_drafts, consecutive)):
            raise ValueError("Sample and persistence counts must be positive integers")
        if not isfinite(dwell_seconds) or dwell_seconds < 0:
            raise ValueError("dwell_seconds must be nonnegative and finite")
        if not isfinite(probe_seconds) or probe_seconds <= 0:
            raise ValueError("probe_seconds must be positive and finite")
        self.transitions = transitions
        self.min_drafts = min_drafts
        self.consecutive = consecutive
        self.dwell_seconds = dwell_seconds
        self.probe_seconds = probe_seconds
        self.k = 1
        self.entered_at: float | None = None
        self.pending: int | None = None
        self.matches = 0

    def forward(self, signals: ControllerSignals) -> int:
        if signals.max_k < 1 or any(
            max(t.source, t.target) > signals.max_k for t in self.transitions
        ):
            raise ValueError("Controller states exceed configured max_k")
        if self.entered_at is None:
            self.entered_at = signals.now
        age = signals.now - self.entered_at
        if self.k == 0 and age >= self.probe_seconds:
            self._enter(1, signals.now)
            return self.k
        candidate = None
        if sum(signals.drafted_by_position) >= self.min_drafts:
            candidate = next(
                (
                    t.target
                    for t in self.transitions
                    if t.source == self.k and t.matches(signals)
                ),
                None,
            )
        if candidate is None or candidate == self.k:
            self.pending, self.matches = None, 0
        else:
            self.matches = self.matches + 1 if candidate == self.pending else 1
            self.pending = candidate
            if self.matches >= self.consecutive and age >= self.dwell_seconds:
                self._enter(candidate, signals.now)
        return self.k

    def _enter(self, k: int, now: float) -> None:
        self.k, self.entered_at = k, now
        self.pending, self.matches = None, 0
