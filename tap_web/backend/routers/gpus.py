"""GPU 状态查询：nvidia-smi 扫显存/利用率/占用进程。

前端下拉框据此渲染每卡红绿状态。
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
    free: bool          # 显存占用 < 20% 且 utilization < 10% 视为"空闲"


def _nvidia_smi() -> List[GpuInfo]:
    # 先扫设备基本信息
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
        # 空闲判定：显存占用 < 20% 且 GPU 利用率 < 10%
        # 留 20% 余量是为了排除"加载了模型但暂时不计算"的卡（那类卡跑训练会 OOM）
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
