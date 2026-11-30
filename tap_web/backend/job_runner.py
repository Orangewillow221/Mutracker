"""任务子进程包装器：把退出码落盘，供 Web 服务重启后判定任务结果。

Web 服务重启后，旧任务进程已经不是新进程的子进程，拿不到 exit code；
任务进程自己把退出码写进 sidecar（路径由 TAP_JOB_RC_FILE 指定）后，
恢复认领的监视协程就能据此区分 done / failed，而不是「PID 消失即成功」。

用法：job_runner.py <解释器> <run_pipeline.py> [参数...]
"""
from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    rc_file = os.environ.get("TAP_JOB_RC_FILE")
    try:
        rc = subprocess.call(sys.argv[1:])
    except KeyboardInterrupt:
        rc = 130
    if rc_file:
        try:
            with open(rc_file, "w", encoding="utf-8") as f:
                f.write(str(rc))
        except OSError:
            pass
    return rc


if __name__ == "__main__":
    sys.exit(main())
