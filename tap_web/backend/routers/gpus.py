"""GPU status query: scan memory utilization / usage and processes via nvidia-smi.

The frontend dropdown renders the red/green status of each card from this.
"""
from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from typing import List

from fastapi import APIRouter

router = APIRouter()


@dataclass
class GpuInfo:
    index: int
    name: str
    memory_total_mb: int
    memory_used_mb: int
    utilization_pct: int
    free: bool          # memory usage < 20% and utilization < 10% counts as "idle"


def _nvidia_smi() -> List[GpuInfo]:
    # Scan basic device information first
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5,
    )
    if r.returncode != 0:
        return []

    out: List[GpuInfo] = []
    for line in r.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        idx, name, mem_total, mem_used, util = parts[:5]
        mem_total_i = int(mem_total)
        mem_used_i = int(mem_used)
        util_i = int(util)
        # Idle check: memory usage < 20% and GPU utilization < 10%
        # The 20% headroom is there to exclude cards that "loaded a model but are not
        # computing right now" (such cards would OOM during training)
        free = (mem_used_i / max(mem_total_i, 1) < 0.20) and (util_i < 10)
        out.append(GpuInfo(
            index=int(idx), name=name,
            memory_total_mb=mem_total_i, memory_used_mb=mem_used_i,
            utilization_pct=util_i, free=free,
        ))
    return out


@router.get("/status")
def gpu_status():
    gpus = _nvidia_smi()
    return {
        "available": bool(gpus),
        "n_gpus": len(gpus),
        "gpus": [asdict(g) for g in gpus],
    }
