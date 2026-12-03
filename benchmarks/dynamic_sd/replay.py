# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Measure controlled two-step draft/verify cycles with one shared engine."""

import argparse
import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-k", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_k < 1 or args.repeats < 1:
        parser.error("max-k and repeats must be positive")
    states = [json.loads(line) for line in args.states.read_text().splitlines()]
    if not states:
        parser.error("No states supplied")
    seen = set()
    groups = {}
    for state in states:
        if state["state_id"] in seen:
            parser.error("Duplicate state_id")
        seen.add(state["state_id"])
        split = state["split"]
        for group in state.get("task_ids", [state["source_group"]]):
            if group in groups and groups[group] != split:
                parser.error("A source task occurs in multiple splits")
            groups[group] = split
        if (
            type(state.get("checkpoint_steps", 0)) is not int
            or state.get("checkpoint_steps", 0) < 0
        ):
            parser.error("checkpoint_steps must be a nonnegative integer")
        prefixes = state["replay"]["prompt_token_ids"]
        if not prefixes or any(
            not p or any(type(t) is not int or t < 0 for t in p) for p in prefixes
        ):
            parser.error("Supply nonempty lists of nonnegative token IDs")
    if args.output.exists():
        parser.error("Output already exists")

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch

    import vllm
    from vllm import EngineArgs, SamplingParams
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

    class Policy:
        def __init__(self):
            self.k = 0
            self.observations = []

        def forward(self, batch):
            self.observations.append(asdict(batch))
            return self.k

    class ReplayScheduler(Scheduler):
        draft_length_controller_cls = Policy

        def schedule(self, *a, **kw):
            result = super().schedule(*a, **kw)
            self.last_output = result
            return result

    all_prefixes = [s["replay"]["prompt_token_ids"] for s in states]
    batch_limit = max(map(len, all_prefixes))
    horizon = (max(s.get("checkpoint_steps", 0) for s in states) + 2) * (
        args.max_k + 1
    ) + 8
    revisions = {(s.get("target_revision"), s.get("draft_revision")) for s in states}
    if len(revisions) != 1:
        parser.error("All states must use identical model revisions")
    target_revision, draft_revision = revisions.pop()
    settings = dict(
        model="Qwen/Qwen3-8B",
        revision=target_revision,
        tokenizer_revision=target_revision,
        dtype="bfloat16",
        seed=args.seed,
        tensor_parallel_size=1,
        async_scheduling=False,
        scheduler_cls=ReplayScheduler,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_seqs=batch_limit,
        max_model_len=max(len(p) for ps in all_prefixes for p in ps) + horizon,
        max_num_batched_tokens=max(sum(map(len, ps)) for ps in all_prefixes)
        + batch_limit * horizon,
        speculative_config={
            "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
            "method": "eagle3",
            "num_speculative_tokens": args.max_k,
            "revision": draft_revision,
        },
    )
    # Engine configuration must stay identical across every candidate.
    engine = LLMEngine.from_engine_args(EngineArgs(**settings))
    resolved_speculation = engine.vllm_config.speculative_config
    assert resolved_speculation is not None
    resolved_schedule = resolved_speculation.num_speculative_tokens_per_batch_size
    core = engine.engine_core.engine_core
    scheduler = core.scheduler
    policy = scheduler.draft_length_controller
    sampling = SamplingParams(temperature=0, ignore_eos=True, max_tokens=horizon)

    def trial(prefixes, k, history=(), capture_steps=None):
        if engine.has_unfinished_requests():
            raise RuntimeError("Previous trial still has requests")
        policy.k = 0
        scheduler.draft_acceptance_history.clear()
        ids = [
            engine.add_request(str(i), {"prompt_token_ids": p}, sampling)
            for i, p in enumerate(prefixes)
        ]
        try:
            engine.step()
            requests = [scheduler.requests[r] for r in ids]
            if any(len(r.output_token_ids) != 1 for r in requests):
                raise RuntimeError("Reconstruction must finish prefill in one step")
            scheduler.draft_acceptance_history.clear()
            if capture_steps is not None:
                policy.k = args.max_k
                for _ in range(capture_steps):
                    engine.step()
                return {
                    "prompt_token_ids": [list(r.all_token_ids)[:-1] for r in requests],
                    "acceptance_steps": [
                        [list(d), list(a)]
                        for d, a in scheduler.draft_acceptance_history.steps
                    ],
                }
            initial_tokens = [list(r.output_token_ids) for r in requests]
            scheduler.draft_acceptance_history.clear()
            for drafted, accepted in history:
                tracker = scheduler.draft_acceptance_history
                tracker.steps.append((list(drafted), list(accepted)))
                for index in range(args.max_k):
                    tracker.drafted[index] += drafted[index]
                    tracker.accepted[index] += accepted[index]
            policy.observations.clear()
            policy.k = k
            torch.cuda.synchronize()
            start = time.perf_counter()
            engine.step()
            policy.k = 0
            engine.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            final_tokens = [list(r.output_token_ids) for r in requests]
            if len(policy.observations) != 2 or set(
                scheduler.last_output.num_scheduled_tokens
            ) != set(ids):
                raise RuntimeError("Batch membership changed during measurement")
            verified = scheduler.last_output.scheduled_spec_decode_tokens
            proposed = [len(verified.get(r, [])) for r in ids]
            if any(n != k for n in proposed):
                raise RuntimeError(
                    f"Expected {k} verified drafts each, got {proposed}; "
                    f"initial_tokens={initial_tokens}"
                )
            return {
                "features": policy.observations[0],
                "initial_tokens": initial_tokens,
                "output_tokens": final_tokens,
                "elapsed_seconds": elapsed,
                "useful_tokens": sum(map(len, final_tokens)) - len(prefixes),
                "verified_drafts": proposed,
            }
        finally:
            engine.abort_request(ids, internal=True)
            policy.k = 0

    metadata = {
        "measurement": "two_step_draft_then_verify",
        "history": "captured_reference_rollout_restored_at_decision",
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "settings": {k: v for k, v in settings.items() if k != "scheduler_cls"},
    }
    # The default controller schedule captures only its maximum-k draft graph.
    # Keep the deployment behavior, but make the unequal execution paths visible.
    graph_schedule = (
        [0] + [args.max_k] * batch_limit
        if resolved_schedule is None
        else build_dynamic_sd_schedule_lookup(
            resolved_schedule, batch_limit, args.max_k
        )
    )
    metadata["fused_draft_cuda_graph_k_by_batch_size"] = [
        None if k in (0, 1) else k for k in graph_schedule
    ]
    rng = random.Random(args.seed)
    resolved_path = args.output.with_suffix(".states.jsonl")
    with args.output.open("x") as stream, resolved_path.open("x") as resolved:
        for state in states:
            snapshot = trial(
                state["replay"]["prompt_token_ids"],
                0,
                capture_steps=state.get("checkpoint_steps", 0),
            )
            resolved.write(json.dumps(dict(state, replay=snapshot)) + "\n")
            resolved.flush()
            prefixes = snapshot["prompt_token_ids"]
            history = snapshot["acceptance_steps"]
            # Warm each action and shape outside the measured repetitions.
            reference = trial(prefixes, args.max_k, history)
            for k in range(args.max_k):
                trial(prefixes, k, history)
            for repeat in range(args.repeats):
                candidates = list(range(args.max_k + 1))
                rng.shuffle(candidates)
                for k in candidates:
                    result = trial(prefixes, k, history)
                    for field in (
                        "max_k",
                        "drafted_by_position",
                        "accepted_by_position",
                    ):
                        if result["features"][field] != reference["features"][field]:
                            raise RuntimeError("Candidate decision metadata disagrees")
                    if result["initial_tokens"] != reference["initial_tokens"]:
                        raise RuntimeError("Reconstructed token states disagree")
                    output_differences = []
                    for request_index, (actual, expected) in enumerate(
                        zip(result["output_tokens"], reference["output_tokens"])
                    ):
                        n = min(len(actual), len(expected))
                        if actual[:n] != expected[:n]:
                            difference = next(
                                (
                                    index
                                    for index in range(n)
                                    if actual[index] != expected[index]
                                ),
                                n,
                            )
                            output_differences.append(
                                {
                                    "request_index": request_index,
                                    "difference_index": difference,
                                    "actual": actual[:n],
                                    "expected": expected[:n],
                                }
                            )
                    row = dict(
                        metadata,
                        state_id=state["state_id"],
                        source_group=state["source_group"],
                        split=state["split"],
                        task_ids=state.get("task_ids", [state["source_group"]]),
                        checkpoint_steps=state.get("checkpoint_steps", 0),
                        k=k,
                        repeat=repeat,
                        output_differences=output_differences,
                        **result,
                    )
                    row["tokens_per_second"] = (
                        result["useful_tokens"] / result["elapsed_seconds"]
                    )
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()


if __name__ == "__main__":
    main()
