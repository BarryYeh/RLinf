# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""One watchdog check of the Robometer fine-tune's jobs.

Our jobs are the process groups named in ``<run>/pids/<job>.pid``; each is started
with ``setsid`` so its pid is its process group. The watchdog signals only those
groups, never another process. Each check appends a line to ``<run>/watch.log``
and ``WATCH``/``ALERT robometer-ft`` lines to the shared ``LEDGER.md``:

- pod memory: non-reclaimable cgroup memory (rss + shmem; page cache is reclaimed
  first) against the pod limit; alert at ``ALERT_GB``, stop our jobs at ``STOP_GB``;
- GPU: a process of ours on a GPU while ``gpu.lock/owner`` names another job is
  stopped;
- training: the step must advance between checks and the recent loss stay finite;
  a NaN/inf loss, or no new step over two checks, stops the run, and ``gpu_run.sh``
  then logs FAIL and releases the lock;
- disk: alert below ``MIN_FREE_GB`` free on ``/data``.
"""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import time
from pathlib import Path

WM = Path("/home/feng-en.yeh/datastorage/runs/imagination/wm_finetune")
LEDGER = WM / "LEDGER.md"
OWNER = WM / "gpu.lock" / "owner"
CGROUP = Path("/sys/fs/cgroup/memory")
ALERT_GB, STOP_GB, MIN_FREE_GB = 170.0, 195.0, 500.0
AGENT = "robometer-ft"
TRAIN_JOBS = ("smoke", "train")


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def memory_gb() -> tuple[float, float]:
    stat = dict(
        line.split() for line in (CGROUP / "memory.stat").read_text().splitlines()
    )
    used = (int(stat["total_rss"]) + int(stat["total_shmem"])) / 1e9
    limit = int((CGROUP / "memory.limit_in_bytes").read_text()) / 1e9
    return used, limit


def free_gb(path: str = "/data") -> float:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 1e9


def pgid_of(pid: int) -> int | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return int(raw[raw.rfind(")") + 2 :].split()[2])


def our_groups(run: Path) -> dict[str, int]:
    """Live job name -> process group, from the pid files."""
    groups = {}
    for path in sorted((run / "pids").glob("*.pid")):
        try:
            pgid = int(path.read_text().split()[0])
        except (OSError, ValueError, IndexError):
            continue
        if pgid_of(pgid) == pgid:
            groups[path.stem] = pgid
    return groups


def stop(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        return
    time.sleep(20)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass


def gpu_pids() -> list[int]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(x) for x in out.split() if x.strip().isdigit()]


def train_progress(log: Path) -> tuple[int, list[float]]:
    """Last trainer step and the last 50 logged losses."""
    try:
        text = log.read_text(errors="ignore")[-2_000_000:]
    except OSError:
        return -1, []
    steps = [int(m) for m in re.findall(r"\b(\d+)/\d+ \[", text)]
    losses = [float(m) for m in re.findall(r"'loss': '?([-+0-9.eEnaif]+)", text)]
    return (steps[-1] if steps else -1), losses[-50:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    run = Path(parser.parse_args().run)
    state_path = run / "watch_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    alerts, notes = [], []
    groups = our_groups(run)

    used, limit = memory_gb()
    notes.append(f"mem {used:.0f}/{limit:.0f} GB")
    if used >= STOP_GB and groups:
        for job, pgid in groups.items():
            stop(pgid)
        alerts.append(
            f"pod memory {used:.0f} GB >= {STOP_GB:.0f}; stopped {sorted(groups)}"
        )
        groups = {}
    elif used >= ALERT_GB:
        alerts.append(f"pod memory {used:.0f} GB >= {ALERT_GB:.0f}")

    owner = OWNER.read_text().split() if OWNER.exists() else []
    owner_job = owner[1] if len(owner) > 1 else None
    notes.append(f"lock {owner_job or 'free'}")
    ours = {pgid: job for job, pgid in groups.items()}
    on_gpu = {ours[g] for g in map(pgid_of, gpu_pids()) if g in ours}
    for job in sorted(on_gpu):
        if not (owner_job or "").startswith(AGENT):
            stop(groups[job])
            alerts.append(
                f"{job} on a GPU while the lock owner is {owner_job}; stopped"
            )
            groups.pop(job)

    for job in TRAIN_JOBS:
        if job not in groups:
            state.pop(job, None)
            continue
        step, losses = train_progress(run / "logs" / f"{job}.log")
        prev = state.get(job, {"step": -2, "stalls": 0})
        stalls = prev["stalls"] + 1 if step <= prev["step"] else 0
        bad = [x for x in losses if not math.isfinite(x)]
        now = time.time()
        rate = ""
        if prev.get("time") and step > prev["step"] >= 0:
            rate = f", {(now - prev['time']) / (step - prev['step']):.1f} s/step"
        notes.append(f"{job} step {step}{rate}, loss {losses[-1] if losses else 'n/a'}")
        if bad:
            stop(groups[job])
            alerts.append(f"{job} non-finite loss {bad[-1]}; stopped")
        elif stalls >= 2:
            stop(groups[job])
            alerts.append(f"{job} no new step over 2 checks (step {step}); stopped")
        state[job] = {"step": step, "stalls": stalls, "time": now}

    gb = free_gb()
    if gb < MIN_FREE_GB:
        alerts.append(f"/data free {gb:.0f} GB < {MIN_FREE_GB:.0f}")
    notes.append(f"jobs {sorted(groups) or 'none'}")

    line = f"{utc()} " + "; ".join(notes)
    with open(run / "watch.log", "a") as f:
        f.write(line + ("; ALERT " + " | ".join(alerts) if alerts else "") + "\n")
    with open(LEDGER, "a") as f:
        for a in alerts:
            f.write(f"{utc()} {AGENT} ALERT {a}\n")
        if groups and not alerts:
            f.write(f"{utc()} {AGENT} WATCH ok; " + "; ".join(notes) + "\n")
    state_path.write_text(json.dumps(state))


if __name__ == "__main__":
    main()
