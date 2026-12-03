# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Prepare task-disjoint issue-only SWE-bench Lite pilot batches on CPU."""

import argparse
import json
import random
import urllib.request
from pathlib import Path

DATASET = "princeton-nlp/SWE-bench_Lite"
REVISION = "6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-tasks", type=int, default=12)
    parser.add_argument("--validation-tasks", type=int, default=4)
    parser.add_argument("--test-tasks", type=int, default=4)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--checkpoint-steps", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--max-batches-per-size", type=int)
    args = parser.parse_args()
    task_counts = (args.train_tasks, args.validation_tasks, args.test_tasks)
    if min(task_counts) < 1:
        parser.error("Each split must contain at least one task")
    if min(args.batch_sizes) < 1 or min(args.checkpoint_steps) < 0:
        parser.error("Batch sizes must be positive and checkpoints nonnegative")
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error("Batch sizes must be unique")
    if len(set(args.checkpoint_steps)) != len(args.checkpoint_steps):
        parser.error("Checkpoint steps must be unique")
    if args.max_batches_per_size is not None and args.max_batches_per_size < 1:
        parser.error("max-batches-per-size must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    import pyarrow.parquet as pq
    from huggingface_hub import model_info
    from transformers import AutoTokenizer

    target = "Qwen/Qwen3-8B"
    draft = "RedHatAI/Qwen3-8B-speculator.eagle3"
    target_revision = model_info(target).sha
    draft_revision = model_info(draft).sha
    tokenizer = AutoTokenizer.from_pretrained(target, revision=target_revision)
    parquet = args.output_dir / "source.parquet"
    urllib.request.urlretrieve(
        f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"
        "data/test-00000-of-00001.parquet",
        parquet,
    )
    tasks = sorted(pq.read_table(parquet).to_pylist(), key=lambda x: x["instance_id"])
    random.Random(args.seed).shuffle(tasks)
    selected = []
    skipped = []
    for task in tasks:
        text = (
            f"Repository: {task['repo']}\nIssue:\n{task['problem_statement']}\n\n"
            "Explain the likely cause and propose a Python code change. "
            "Repository files are not provided; state any assumptions."
        )
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if len(tokens) > 2048:
            skipped.append(task["instance_id"])
            continue
        selected.append(
            {"task_id": task["instance_id"], "repo": task["repo"], "tokens": tokens}
        )
        if len(selected) == sum(task_counts):
            break
    if len(selected) != sum(task_counts):
        raise RuntimeError("Not enough eligible tasks")
    train_end = args.train_tasks
    validation_end = train_end + args.validation_tasks
    manifest = {
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "dataset_split": "test",
        "experimental_split": (
            f"task-disjoint {args.train_tasks}/{args.validation_tasks}/"
            f"{args.test_tasks}; not official benchmark splits"
        ),
        "target_revision": target_revision,
        "draft_revision": draft_revision,
        "seed": args.seed,
        "prompt_mode": "issue_only_non_thinking",
        "max_prompt_tokens": 2048,
        "batch_sizes": args.batch_sizes,
        "checkpoint_steps": args.checkpoint_steps,
        "max_batches_per_size": args.max_batches_per_size,
        "skipped_overlength_tasks": skipped,
        "tasks": [],
    }
    groups = {
        "train": selected[:train_end],
        "validation": selected[train_end:validation_end],
        "test": selected[validation_end:],
    }
    with (args.output_dir / "states.jsonl").open("w") as stream:
        for split, members in groups.items():
            manifest["tasks"].extend(
                {
                    "task_id": t["task_id"],
                    "repo": t["repo"],
                    "split": split,
                    "prompt_tokens": len(t["tokens"]),
                }
                for t in members
            )
            for size in args.batch_sizes:
                offsets = range(0, len(members), size)
                if args.max_batches_per_size is not None:
                    offsets = offsets[: args.max_batches_per_size]
                for offset in offsets:
                    batch = members[offset : offset + size]
                    for checkpoint in args.checkpoint_steps:
                        state = {
                            "state_id": f"{split}-b{size}-{offset}-s{checkpoint}",
                            "source_group": "+".join(t["task_id"] for t in batch),
                            "task_ids": [t["task_id"] for t in batch],
                            "split": split,
                            "target_revision": target_revision,
                            "draft_revision": draft_revision,
                            "checkpoint_steps": checkpoint,
                            "replay": {
                                "prompt_token_ids": [t["tokens"] for t in batch]
                            },
                        }
                        stream.write(json.dumps(state) + "\n")
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
