"""Job subprocess wrapper: persists the exit code so the web service can
determine job results after a restart.

After the web service restarts, an old job process is no longer a child of the
new process, so its exit code is unavailable. The job process writes its own
exit code into a sidecar file (path given by TAP_JOB_RC_FILE), which lets the
monitor coroutine that re-adopts it distinguish done / failed instead of
treating "PID disappeared" as success.

Usage: job_runner.py <interpreter> <run_pipeline.py> [args...]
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
