# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Collect repeated candidate measurements from an external replay runner."""

import argparse
import json
import math
import random
import subprocess
import uuid
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ks", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("runner", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    runner = args.runner
    if runner and runner[0] == "--":
        runner = runner[1:]
    if not runner or args.repeats < 1 or not args.ks or min(args.ks) < 0:
        parser.error("Provide a runner, positive repeats, and nonnegative ks.")
    if len(set(args.ks)) != len(args.ks):
        parser.error("Candidate ks must be unique.")
    states = [json.loads(line) for line in args.states.read_text().splitlines()]
    ids = set()
    for state in states:
        state_id = state["state_id"]
        if state_id in ids:
            parser.error(f"Duplicate state_id: {state_id}")
        ids.add(state_id)
        for key in ("source_group", "split", "features", "replay"):
            if key not in state:
                parser.error(f"State {state_id} is missing {key}")
    rng = random.Random(args.seed)
    run_id = str(uuid.uuid4())
    with args.output.open("x") as output:
        for state in states:
            for repeat in range(args.repeats):
                candidates = args.ks.copy()
                rng.shuffle(candidates)
                for k in candidates:
                    request = {"state": state, "k": k, "seed": args.seed}
                    result = subprocess.run(
                        runner,
                        input=json.dumps(request),
                        text=True,
                        stdout=subprocess.PIPE,
                        check=True,
                        timeout=args.timeout,
                    )
                    measurement = json.loads(result.stdout)
                    elapsed = measurement["elapsed_seconds"]
                    tokens = measurement["useful_tokens"]
                    if (
                        isinstance(elapsed, bool)
                        or not isinstance(elapsed, (int, float))
                        or not math.isfinite(elapsed)
                        or elapsed <= 0
                        or type(tokens) is not int
                        or tokens < 0
                    ):
                        raise ValueError("Invalid runner timing or token count")
                    row = {
                        "schema_version": 1,
                        "run_id": run_id,
                        "state": state,
                        "k": k,
                        "repeat": repeat,
                        "seed": args.seed,
                        "runner": runner,
                        "measurement": measurement,
                        "tokens_per_second": tokens / elapsed,
                    }
                    output.write(json.dumps(row, allow_nan=False) + "\n")
                    output.flush()


if __name__ == "__main__":
    main()
