#!/usr/bin/env bash
# Prepare task metadata and text embedding cache before walker training.
set -euo pipefail

NPROC="${1:-1}"

cd /workspace/FastWAM

# LeRobot v3.0 stores tasks as Parquet; text precomputation expects JSONL.
if [[ -d data/walker_teleop_wam/meta && ! -f data/walker_teleop_wam/meta/tasks.jsonl ]]; then
  echo "[entrypoint] converting meta/tasks.parquet -> meta/tasks.jsonl"
  python - <<'PY'
import pandas as pd
import json
from pathlib import Path

meta = Path("data/walker_teleop_wam/meta")
df = pd.read_parquet(meta / "tasks.parquet")
with (meta / "tasks.jsonl").open("w", encoding="utf-8") as f:
    for task, row in df.iterrows():
        f.write(json.dumps({"task_index": int(row["task_index"]), "task": str(task)}) + "\n")
print(f"wrote {len(df)} tasks to {meta / 'tasks.jsonl'}")
PY
fi

# Precompute the T5 text embedding cache only when it is missing or empty.
if [[ ! -d data/text_embeds_cache/walker ]] || [[ -z "$(ls -A data/text_embeds_cache/walker 2>/dev/null)" ]]; then
  echo "[entrypoint] precomputing text embeds..."
  if [[ "${NPROC}" -gt 1 ]]; then
    torchrun --standalone --nproc_per_node="${NPROC}" \
      scripts/precompute_text_embeds.py \
      task=walker_uncond_1cam224_1e-4 \
      hydra/job_logging=disabled
  else
    python scripts/precompute_text_embeds.py \
      task=walker_uncond_1cam224_1e-4 \
      hydra/job_logging=disabled
  fi
else
  echo "[entrypoint] text embed cache exists, skipping"
fi
