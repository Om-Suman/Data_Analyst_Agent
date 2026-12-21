"""One job per process. Only bounded JSON crosses the worker boundary."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

import pandas as pd

_slots = threading.BoundedSemaphore(2)
MAX_RESULT = 128 * 1024 * 1024


def pack_frame(frame):
    return {
        "values": json.loads(frame.to_json(orient="split", date_format="iso", double_precision=15)),
        "dates": list(frame.select_dtypes(include=["datetime", "datetimetz"]).columns),
    }


def unpack_frame(payload):
    values = payload["values"]
    frame = pd.DataFrame(values["data"], columns=values["columns"], index=values["index"])
    for name in payload["dates"]:
        frame[name] = pd.to_datetime(frame[name])
    return frame


def run_job(payload, timeout=30):
    with _slots, tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as out:
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
        env.update(PATH=os.defpath, HOME=directory, TMPDIR=directory, TEMP=directory,
                   TMP=directory, MPLCONFIGDIR=directory, OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        script = Path(__file__).with_name("worker.py").resolve()
        command = [sys.executable, "-I", str(script)]
        if sys.platform != "linux":
            # Local development only. Never mount the Docker socket in the web image.
            command = ["docker", "run", "--rm", "-i", "--network=none", "--read-only",
                       "--cap-drop=ALL", "--security-opt=no-new-privileges", "--memory=2g",
                       "--cpus=1", "--pids-limit=32", "--tmpfs=/tmp:size=128m",
                       "--env=HOME=/tmp", "--env=OPENBLAS_NUM_THREADS=1",
                       "--env=OMP_NUM_THREADS=1", "--env=MKL_NUM_THREADS=1",
                       "--user=10001", "--pull=never", "data-agent-worker:local",
                       "python", "-I", "/app/modules/worker.py"]
            env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "USERPROFILE", "HOME") if k in os.environ}
        if sys.platform == "linux":
            env["PATH"] = "/usr/local/bin:/usr/bin:/bin"
        subprocess.run(command, input=json.dumps(payload, ensure_ascii=False).encode(),
                       stdout=out, stderr=subprocess.DEVNULL, env=env, cwd=directory,
                       timeout=min(timeout, 60) + 10, check=True)
        if os.fstat(out.fileno()).st_size > MAX_RESULT:
            raise ValueError("Worker result too large")
        out.seek(0)
        return json.load(out)
