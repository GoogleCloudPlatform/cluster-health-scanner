# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runs MaxText's trainer for one model."""

import json
import os
import signal
import subprocess
import sys
import threading
import time

COMPLETED = "completed"
CRASHED = "crashed"
TIMEOUT = "timeout"
NOT_STARTED = "not-started"
STOP_GRACE_SECS = 10.0
STEP_TIME_KEY = "perf/step_time_seconds"
CHS_OWNED_ARGS = (
    "run_name",
    "base_output_directory",
    "metrics_file",
    "enable_goodput_recording",
    "monitor_goodput",
)
# No SliceBuilder-skip flags: MaxText's collectives need the ICI routes
# between the host's chips.
SINGLE_HOST_ENV = {
    "TPU_HOST_BOUNDS": "1,1,1",
    "TPU_SKIP_MDS_QUERY": "true",
    "TPU_WORKER_ID": "0",
    "TPU_WORKER_HOSTNAMES": "localhost",
}
MULTI_HOST_ONLY_ENV = ("TPU_PROCESS_ADDRESSES", "TPU_PROCESS_ADDRESSES_PATH")


def trainer_env(environ, libtpu_args):
    env = dict(environ)
    env.update(SINGLE_HOST_ENV)
    for var in MULTI_HOST_ONLY_ENV:
        env.pop(var, None)
    env["LIBTPU_INIT_ARGS"] = " ".join(
        p for p in (env.get("LIBTPU_INIT_ARGS", ""), libtpu_args) if p
    ).strip()
    env["PYTHONUNBUFFERED"] = "1"
    return env


def maxtext_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def maxtext_argv(
    train_module,
    base_config,
    run_name,
    work_dir,
    metrics_file,
    args,
    trainer_python=None,
):
    python = trainer_python or sys.executable
    argv = [python, "-u", "-m", train_module, base_config]
    argv += [
        f"run_name={run_name}",
        f"base_output_directory={os.path.join(work_dir, 'output')}",
        f"metrics_file={metrics_file}",
        # Goodput recording is off: tests must not call GCP APIs.
        "enable_goodput_recording=false",
        "monitor_goodput=false",
    ]
    argv += [
        f"{key}={maxtext_value(value)}"
        for key, value in args.items()
        if key not in CHS_OWNED_ARGS
    ]
    return argv


def count_metric_steps(path):
    """Distinct steps with a step time, read as the evaluator reads them."""
    if not os.path.isfile(path):
        return 0
    steps = set()
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            step, value = record.get("step"), record.get(STEP_TIME_KEY)
            if isinstance(step, (int, float)) and isinstance(
                value, (int, float)
            ):
                steps.add(int(step))
    return len(steps)


def _kill_group(child, sig=signal.SIGKILL):
    try:
        os.killpg(child.pid, sig)
    except OSError:
        pass


def run_trainer(argv, env, cwd, limit):
    """Runs the trainer, with its output in ours.

    Returns:
      (run, exit code, wall seconds, reason).
    """
    started = time.monotonic()
    try:
        child = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            cwd=cwd,
            start_new_session=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except OSError as e:
        return CRASHED, -1, 0.0, f"could not start MaxText: {e}"

    def pump():
        ended_line = True
        try:
            for line in child.stdout:
                sys.stdout.write(line)
                ended_line = line.endswith("\n")
        finally:
            # Keeps the runner's next line from joining a cut-off one.
            if not ended_line:
                sys.stdout.write("\n")
            sys.stdout.flush()
            child.stdout.close()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    timed_out = False
    try:
        child.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(child, signal.SIGTERM)
        try:
            child.wait(timeout=STOP_GRACE_SECS)
        except subprocess.TimeoutExpired:
            pass
    # Nothing the trainer started may keep holding the TPU.
    _kill_group(child)
    child.wait()
    reader.join(timeout=30)
    wall = time.monotonic() - started
    if timed_out:
        return TIMEOUT, child.returncode, wall, "model timeout"
    run = COMPLETED if child.returncode == 0 else CRASHED
    return run, child.returncode, wall, None
