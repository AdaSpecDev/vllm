# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Cold-prefix rollout baseline, not scheduler-state replay."""

import hashlib
import json
import os
import sys
import time
from contextlib import redirect_stdout


def main():
    trial = json.load(sys.stdin)
    replay = trial["state"]["replay"]
    prefixes = replay["prompt_token_ids"]
    horizon = replay.get("output_tokens", 128)
    if not prefixes or any(not prefix for prefix in prefixes) or horizon < 1:
        raise ValueError("Nonempty token prefixes and positive horizon required")
    k = trial["k"]
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer")
    settings = {
        "model": "Qwen/Qwen3-8B",
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "enable_prefix_caching": False,
        "seed": trial["seed"],
        "max_model_len": max(map(len, prefixes)) + horizon + k + 1,
        "max_num_seqs": len(prefixes),
    }
    if k:
        settings["speculative_config"] = {
            "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
            "method": "eagle3",
            "num_speculative_tokens": k,
        }
    # Redirect the OS descriptor as worker processes may also write to stdout.
    result_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with redirect_stdout(sys.stderr):
        import torch

        import vllm
        from vllm import LLM, SamplingParams

        model = LLM(**settings)
        prompts = [{"prompt_token_ids": prefix} for prefix in prefixes]
        sampling = SamplingParams(
            temperature=0,
            max_tokens=horizon,
            ignore_eos=True,
        )
        model.generate(prompts, sampling, use_tqdm=False)
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = model.generate(prompts, sampling, use_tqdm=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        token_ids = [list(output.outputs[0].token_ids) for output in outputs]
        if any(len(tokens) != horizon for tokens in token_ids):
            raise RuntimeError("Rollout did not reach the requested token horizon")
        measurement = {
            "elapsed_seconds": elapsed,
            "useful_tokens": sum(map(len, token_ids)),
            "timing_boundary": "prefill_and_fixed_token_rollout",
            "label_scope": "static_k_rollout_baseline_not_step_oracle",
            "settings": settings,
            "vllm_version": vllm.__version__,
            "torch_version": torch.__version__,
            "gpu": torch.cuda.get_device_name(),
            "output_sha256": hashlib.sha256(json.dumps(token_ids).encode()).hexdigest(),
        }
    with os.fdopen(result_fd, "w") as result_stream:
        result_stream.write(json.dumps(measurement) + "\n")


if __name__ == "__main__":
    main()
