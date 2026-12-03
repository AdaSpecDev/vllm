# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the Dynamic SD batch-size schedule helpers."""

import logging

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.spec_decode.dynamic.state_machine import ControllerSignals
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.structured_output import StructuredOutputManager


def _make_lookup(
    num_speculative_tokens_per_batch_size: list[tuple[int, int, int]],
    *,
    max_batch_size: int = 256,
    runtime_num_speculative_tokens: int = 3,
) -> list[int]:
    return build_dynamic_sd_schedule_lookup(
        num_speculative_tokens_per_batch_size=num_speculative_tokens_per_batch_size,
        vllm_max_batch_size=max_batch_size,
        vllm_num_speculative_tokens=runtime_num_speculative_tokens,
    )


def _make_scheduler_with_dynamic_sd(
    schedule: list[tuple[int, int, int]],
    *,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 8192,
    runtime_num_speculative_tokens: int = 3,
) -> Scheduler:
    base_scheduler = create_scheduler(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        num_speculative_tokens=runtime_num_speculative_tokens,
    )

    speculative_config = base_scheduler.vllm_config.speculative_config
    assert speculative_config is not None
    speculative_config.num_speculative_tokens_per_batch_size = schedule

    return Scheduler(
        vllm_config=base_scheduler.vllm_config,
        kv_cache_config=base_scheduler.kv_cache_config,
        block_size=base_scheduler.block_size,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(base_scheduler.vllm_config),
    )


def _add_requests_and_schedule(
    scheduler: Scheduler, num_requests: int, *, num_tokens: int = 10
):
    requests = create_requests(num_requests=num_requests, num_tokens=num_tokens)
    for request in requests:
        scheduler.add_request(request)
    return scheduler.schedule()


def test_dynamic_sd_uses_batch_size_schedule():
    dynamic_sd_lookup = _make_lookup(
        [
            (1, 16, 3),
            (32, 128, 2),
            (256, 2048, 0),
        ]
    )

    assert dynamic_sd_lookup[1] == 3
    assert dynamic_sd_lookup[16] == 3
    assert dynamic_sd_lookup[17] == 3
    assert dynamic_sd_lookup[31] == 3
    assert dynamic_sd_lookup[32] == 2
    assert dynamic_sd_lookup[128] == 2
    assert dynamic_sd_lookup[129] == 2
    assert dynamic_sd_lookup[255] == 2
    assert dynamic_sd_lookup[256] == 0


def test_dynamic_sd_requires_schedule_starting_at_batch_size_one():
    with pytest.raises(ValueError, match="must start at 1"):
        _make_lookup([(2, 16, 3)])


def test_dynamic_sd_clamps_k_to_runtime_max():
    dynamic_sd_lookup = _make_lookup(
        [(1, 256, 4)],
        runtime_num_speculative_tokens=3,
    )

    assert dynamic_sd_lookup[1] == 3
    assert dynamic_sd_lookup[256] == 3


def test_dynamic_sd_rejects_invalid_schedule_entry():
    with pytest.raises(ValueError, match="3-item sequence"):
        _make_lookup([(1, 16, 3), (32, 64)])  # type: ignore[list-item]


def test_dynamic_sd_rejects_overlapping_ranges():
    with pytest.raises(ValueError, match="non-overlapping and sorted"):
        _make_lookup([(1, 16, 3), (16, 32, 2)])


def test_dynamic_sd_rejects_negative_k():
    with pytest.raises(ValueError, match="values must be >= 0"):
        _make_lookup([(1, 16, -1)])


def test_dynamic_sd_rejects_empty_schedule():
    with pytest.raises(ValueError, match="must not be empty"):
        _make_lookup([])


def test_dynamic_sd_requires_schedule_config():
    with pytest.raises(
        ValueError, match="num_speculative_tokens_per_batch_size is required"
    ):
        build_dynamic_sd_schedule_lookup(
            None,
            vllm_max_batch_size=256,
            vllm_num_speculative_tokens=3,
        )


def test_dynamic_sd_lookup_rejects_invalid_batch_size_queries():
    dynamic_sd_lookup = _make_lookup([(1, 256, 3)])

    assert dynamic_sd_lookup[0] == 0
    with pytest.raises(IndexError):
        _ = dynamic_sd_lookup[257]


def test_scheduler_initializes_dynamic_sd_lookup_from_speculative_config():
    scheduler = _make_scheduler_with_dynamic_sd(
        [(1, 16, 3), (64, 128, 2), (256, 4096, 0)],
        runtime_num_speculative_tokens=3,
    )

    assert scheduler.dynamic_sd_lookup is not None
    assert scheduler.num_spec_tokens == 3


def test_scheduler_uses_dsd_k_based_on_number_of_scheduled_requests():
    test_cases = [
        (4, 3),
        (64, 2),
        (256, 0),
    ]

    for num_requests, expected_k in test_cases:
        scheduler = _make_scheduler_with_dynamic_sd(
            [(1, 16, 3), (64, 128, 2), (256, 4096, 0)],
            max_num_seqs=num_requests,
            max_num_batched_tokens=num_requests * 10,
            runtime_num_speculative_tokens=3,
        )
        output = _add_requests_and_schedule(scheduler, num_requests)

        assert len(output.num_scheduled_tokens) == num_requests
        assert output.num_spec_tokens_to_schedule == expected_k


def test_scheduler_clamps_dsd_k_to_runtime_num_speculative_tokens():
    scheduler = _make_scheduler_with_dynamic_sd(
        [(1, 256, 5)],
        max_num_seqs=16,
        max_num_batched_tokens=160,
        runtime_num_speculative_tokens=3,
    )
    output = _add_requests_and_schedule(scheduler, 16)

    assert len(output.num_scheduled_tokens) == 16
    assert output.num_spec_tokens_to_schedule == 3


def test_scheduler_falls_back_to_static_k_when_dsd_not_configured():
    scheduler = create_scheduler(
        max_num_seqs=4,
        max_num_batched_tokens=40,
        num_speculative_tokens=3,
    )
    output = _add_requests_and_schedule(scheduler, 4)

    assert scheduler.dynamic_sd_lookup is None
    assert output.num_spec_tokens_to_schedule == 3


def test_scheduler_passes_controller_k_after_each_batch():
    choices = (0, 1, 2, 3, 0, 3)

    class ChangingController:
        def __init__(self):
            self.step = 0

        def forward(self, batch: ControllerSignals) -> int:
            assert batch.max_k == 3
            assert batch.qps >= 0
            k = choices[self.step]
            self.step += 1
            return k

    class ControllerScheduler(Scheduler):
        draft_length_controller_cls = ChangingController

    scheduler = create_scheduler(
        num_speculative_tokens=3,
        num_speculative_tokens_per_batch_size=[(1, 16, 2)],
        scheduler_cls=ControllerScheduler,
    )
    assert scheduler.schedule().num_spec_tokens_to_schedule == 3

    (request,) = create_requests(num_requests=1, num_tokens=10)
    scheduler.add_request(request)
    for k in choices:
        output = scheduler.schedule()
        assert output.num_spec_tokens_to_schedule == k
        assert scheduler.num_spec_tokens == 3
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=[request.request_id],
                req_id_to_index={request.request_id: 0},
                sampled_token_ids=[[1000]],
            ),
        )


def test_controller_observes_only_completed_draft_verification():
    observations: list[ControllerSignals] = []

    class InspectingController:
        def forward(self, batch: ControllerSignals) -> int:
            observations.append(batch)
            return 3

    class ControllerScheduler(Scheduler):
        draft_length_controller_cls = InspectingController

    scheduler = create_scheduler(
        num_speculative_tokens=3, scheduler_cls=ControllerScheduler
    )
    (request,) = create_requests(num_requests=1, num_tokens=10)
    req_id = request.request_id
    scheduler.add_request(request)
    scheduler.update_from_output(
        scheduler.schedule(), ModelRunnerOutput([req_id], {req_id: 0}, [[1000]])
    )
    scheduler.update_draft_token_ids(DraftTokenIds([req_id], [[1010, 1020, 1030]]))

    verify = scheduler.schedule()
    assert verify.scheduled_spec_decode_tokens[req_id] == [1010, 1020, 1030]
    assert observations[-1].drafted_by_position == (0, 0, 0)
    scheduler.update_from_output(
        verify, ModelRunnerOutput([req_id], {req_id: 0}, [[1010, 1020, 1040]])
    )

    scheduler.schedule()
    assert observations[-1].drafted_by_position == (1, 1, 1)
    assert observations[-1].accepted_by_position == (1, 1, 0)


def test_dynamic_sd_is_disabled_with_data_parallel(caplog_vllm):
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        scheduler = create_scheduler(
            max_num_seqs=256,
            max_num_batched_tokens=2560,
            num_speculative_tokens=3,
            num_speculative_tokens_per_batch_size=[
                (1, 16, 3),
                (64, 128, 2),
                (256, 4096, 0),
            ],
            data_parallel_size=2,
        )

    speculative_config = scheduler.vllm_config.speculative_config
    assert speculative_config is not None
    assert speculative_config.num_speculative_tokens_per_batch_size is None
    assert scheduler.dynamic_sd_lookup is None
    assert "Dynamic speculative decoding is not supported with data parallelism" in (
        caplog_vllm.text
    )

    output = _add_requests_and_schedule(scheduler, 256)
    assert len(output.num_scheduled_tokens) == 256
    assert output.num_spec_tokens_to_schedule == 3


def test_scheduler_uses_static_k_when_no_requests_are_scheduled():
    scheduler = _make_scheduler_with_dynamic_sd(
        [(1, 16, 3), (64, 128, 2), (256, 4096, 0)],
        runtime_num_speculative_tokens=3,
    )
    output = scheduler.schedule()

    assert len(output.num_scheduled_tokens) == 0
    assert output.num_spec_tokens_to_schedule == 3


def test_scheduler_rejects_bad_dsd_config_at_construction():
    with pytest.raises(ValueError, match="must start at 1"):
        _make_scheduler_with_dynamic_sd([(2, 16, 3)])


def test_scheduler_passes_max_num_seqs_as_dsd_runtime_batch_limit():
    scheduler = _make_scheduler_with_dynamic_sd(
        [(1, 16, 3), (64, 128, 2), (256, 4096, 0)],
        max_num_seqs=16,
        max_num_batched_tokens=160,
        runtime_num_speculative_tokens=3,
    )
    output = _add_requests_and_schedule(scheduler, 16)

    assert scheduler.dynamic_sd_lookup is not None
    assert len(scheduler.dynamic_sd_lookup) == 17
    assert len(output.num_scheduled_tokens) == 16
    assert output.num_spec_tokens_to_schedule == 3


def test_arrival_qps_expires_during_idle():
    from vllm.v1.spec_decode.dynamic.state_machine import ArrivalHistory

    history = ArrivalHistory(window_seconds=2)
    history.record(0)
    history.record(1)
    assert history.qps(1) == 1
    assert history.qps(2) == 0.5
    assert history.qps(3) == 0


def test_empty_verifications_preserve_acceptance():
    from vllm.v1.spec_decode.dynamic.state_machine import AcceptanceHistory

    history = AcceptanceHistory(3)
    history.record_step([(3, 2)])
    for _ in range(32):
        history.record_step([])
    assert history.snapshot() == ((1, 1, 1), (1, 1, 0))


def test_state_machine_requires_persistence_and_dwell():
    from vllm.v1.spec_decode.dynamic.state_machine import (
        StateMachineController,
        Transition,
    )

    policy = StateMachineController(
        (Transition(1, 2, max_qps=10, min_acceptance=0.8),),
        min_drafts=10,
        consecutive=2,
        dwell_seconds=1,
    )

    def signals(now, qps=5):
        return ControllerSignals(now, qps, 2, (10,), (9,))

    assert policy.forward(signals(0)) == 1
    assert policy.forward(signals(0.5)) == 1
    assert policy.forward(signals(1, qps=20)) == 1
    assert policy.forward(signals(2)) == 1
    assert policy.forward(signals(3)) == 2


def test_calibrated_controller_follows_mixed_trace():
    """Select the best measured K after evidence, persistence, and dwell gates."""
    from vllm.v1.spec_decode.dynamic.state_machine import (
        CalibrationRegime,
        StateMachineController,
    )

    # QPS boundaries are test fixtures; the results file supplies only rates.
    policy = StateMachineController(
        calibration=(
            CalibrationRegime(((1, 900), (2, 1020), (3, 1140)), max_qps=10),
            CalibrationRegime(((1, 1040), (2, 1130), (3, 1070)), 10, 20),
            CalibrationRegime(((1, 1150), (2, 1080), (3, 980)), min_qps=20),
        )
    )
    assert policy.forward(ControllerSignals(0, 5, 3)) == 1
    for now, qps, expected in (
        (1.10, 5, 1),
        (1.22, 5, 1),
        (1.34, 5, 3),
        (60, 5, 3),
        (60.90, 15, 3),
        (61, 15, 3),
        (61.12, 15, 2),
        (120, 15, 2),
        (121, 25, 2),
        (121.14, 25, 2),
        (121.28, 25, 1),
    ):
        assert policy.forward(ControllerSignals(now, qps, 3, (32,), (16,))) == expected


@pytest.mark.parametrize("rate, expected", [(100.4, 1), (100.5, 3)])
def test_calibrated_controller_requires_minimum_gain(rate, expected):
    from vllm.v1.spec_decode.dynamic.state_machine import (
        CalibrationRegime,
        StateMachineController,
    )

    policy = StateMachineController(
        calibration=(CalibrationRegime(((1, 100), (3, rate))),),
        consecutive=1,
        dwell_seconds=0,
    )
    assert policy.forward(ControllerSignals(0, 5, 3, (32,), (0,))) == expected


def test_calibrated_controller_resets_on_missing_evidence_or_regime():
    from vllm.v1.spec_decode.dynamic.state_machine import (
        CalibrationRegime,
        StateMachineController,
    )

    policy = StateMachineController(
        calibration=(
            CalibrationRegime(
                ((1, 100), (3, 120)),
                max_qps=10,
                max_arrival_cv=1,
            ),
        ),
        consecutive=2,
        dwell_seconds=1,
    )
    for now, drafts, cv, expected in (
        (0, 32, 0.5, 1),
        (0.5, 32, 0.5, 1),
        (1, 31, 0.5, 1),
        (2, 32, 0.5, 1),
        (3, 32, None, 1),
        (4, 32, 1.5, 1),
        (5, 32, 0.5, 1),
        (6, 32, 0.5, 3),
    ):
        signals = ControllerSignals(now, 5, 3, (drafts,), (0,), arrival_cv=cv)
        assert policy.forward(signals) == expected


def test_zero_state_periodically_probes_without_acceptance():
    from vllm.v1.spec_decode.dynamic.state_machine import (
        StateMachineController,
        Transition,
    )

    policy = StateMachineController(
        (Transition(1, 0, max_acceptance=0.2),),
        min_drafts=10,
        consecutive=1,
        dwell_seconds=0,
        probe_seconds=5,
    )
    assert policy.forward(ControllerSignals(0, 5, 2, (10,), (0,))) == 0
    assert policy.forward(ControllerSignals(4, 5, 2)) == 0
    assert policy.forward(ControllerSignals(5, 5, 2)) == 1


def test_arrival_variation_distinguishes_steady_and_bursty():
    from vllm.v1.spec_decode.dynamic.state_machine import ArrivalHistory

    steady, bursty = ArrivalHistory(), ArrivalHistory()
    for i in range(64):
        steady.record(i / 64)
        bursty.record((i // 16) / 4)
    steady_cv = steady.interarrival_cv(0.99)
    bursty_cv = bursty.interarrival_cv(0.99)
    assert steady_cv is not None and steady_cv < 0.01
    assert bursty_cv is not None and bursty_cv > 1.5
    assert bursty.interarrival_cv(2) is None


def test_ingress_timing_preserves_traffic_under_delayed_admission():
    """Decode-step admission must not turn steady ingress into bursts."""
    from math import ceil

    from vllm.v1.spec_decode.dynamic.state_machine import ArrivalHistory

    for rate in (64, 128, 192):
        for burst in (1, 16):
            history = ArrivalHistory()
            for i in range(rate * 2):
                ingress = (i // burst * burst) / rate
                admission = ceil(ingress / 0.05) * 0.05
                history.record(admission, arrived_at=ingress)
            assert history.qps(2) == rate - burst
            cv = history.interarrival_cv(2)
            assert cv is not None
            if burst == 1:
                assert cv < 0.01
            else:
                assert cv > 1.5


def test_delayed_ingress_expires_and_reordered_ingress_stays_sorted():
    from vllm.v1.spec_decode.dynamic.state_machine import ArrivalHistory

    history = ArrivalHistory()
    history.record(2, arrived_at=1.8)
    history.record(2, arrived_at=1.2)
    history.record(2, arrived_at=0.5)
    assert history.qps(2) == 2
    assert history.qps(2.3) == 1
    assert history.qps(3) == 0


def test_scheduler_records_ingress_before_delayed_admission(monkeypatch):
    class Policy:
        def forward(self, signals):
            return 1

    class IngressScheduler(Scheduler):
        draft_length_controller_cls = Policy

    scheduler = create_scheduler(
        num_speculative_tokens=3, scheduler_cls=IngressScheduler
    )
    (request,) = create_requests(num_requests=1, num_tokens=10)
    request.arrival_time = 1000.25
    monkeypatch.setattr("vllm.v1.core.sched.scheduler.time.time", lambda: 1001.0)
    monkeypatch.setattr("vllm.v1.core.sched.scheduler.time.monotonic", lambda: 11.0)
    scheduler.add_request(request)
    assert list(scheduler.draft_arrival_history.arrivals) == [10.25]
    assert scheduler.draft_arrival_history.qps(11.25) == 0
