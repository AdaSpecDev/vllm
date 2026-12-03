#!/usr/bin/env bash
set -euo pipefail

# Run on a temporary CUDA pod after uploading the source archive to /tmp.
curl -LsSf https://astral.sh/uv/install.sh -o /tmp/install-uv.sh
sh /tmp/install-uv.sh
mkdir -p /tmp/vllm-src
tar -xzf /tmp/vllm-controller-source.tar.gz -C /tmp/vllm-src
cd /tmp/vllm-src
/root/.local/bin/uv venv --python 3.12 .venv
export VLLM_USE_PRECOMPILED=1
export VLLM_PRECOMPILED_WHEEL_COMMIT=d80ddaac73217770af1548f43e0cd7e68d4ec33d
export SETUPTOOLS_SCM_PRETEND_VERSION=0.33.1
/root/.local/bin/uv pip install --python .venv/bin/python -e . --torch-backend=auto
/root/.local/bin/uv pip install --python .venv/bin/python ninja
export PATH="/tmp/vllm-src/.venv/bin:$PATH"
.venv/bin/python /tmp/replay.py --states "${STATES:-/tmp/states.jsonl}" \
  --output "${OUTPUT:-/tmp/pilot-cycles.jsonl}" \
  --max-k "${MAX_K:-4}" --repeats "${REPEATS:-5}"
