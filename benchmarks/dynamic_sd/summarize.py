# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Summarize complete candidate sweeps without fitting on held-out tasks."""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-k", type=int, default=4)
    args = parser.parse_args()
    states = defaultdict(lambda: defaultdict(list))
    for line in args.input.read_text().splitlines():
        row = json.loads(line)
        states[row["state_id"]][row["k"]].append(row)
    results = []
    incomplete = []
    for state, candidates in states.items():
        if set(candidates) != set(range(args.max_k + 1)) or any(
            len(rows) != args.repeats
            or {r["repeat"] for r in rows} != set(range(args.repeats))
            for rows in candidates.values()
        ):
            incomplete.append(state)
            continue
        scores = {
            k: statistics.median(r["tokens_per_second"] for r in rows)
            for k, rows in candidates.items()
        }
        best = max(scores, key=scores.get)
        near = [k for k in sorted(scores) if scores[k] >= scores[best] * 0.98]
        example = candidates[0][0]
        results.append(
            {
                "state_id": state,
                "split": example["split"],
                "batch_size": len(example["features"]["context_lengths"]),
                "checkpoint_steps": example.get("checkpoint_steps", 0),
                "best_k_by_median": best,
                "within_two_percent": near,
                "median_tokens_per_second": scores,
                "min_max_tokens_per_second": {
                    k: [
                        min(r["tokens_per_second"] for r in rows),
                        max(r["tokens_per_second"] for r in rows),
                    ]
                    for k, rows in candidates.items()
                },
            }
        )
    summary = {
        "complete_states": len(results),
        "incomplete_states": incomplete,
        "best_k_counts": dict(Counter(r["best_k_by_median"] for r in results)),
        "states_with_near_ties": sum(len(r["within_two_percent"]) > 1 for r in results),
        "caveat": (
            "Descriptive medians and ranges; near-tie threshold is not "
            "a confidence interval."
        ),
        "states": results,
    }
    with args.output.open("x") as out:
        json.dump(summary, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
