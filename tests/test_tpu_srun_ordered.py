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

"""Tests chs_tpu_srun.sh, which keeps each host's output of a step together."""

import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "src/chs/repos/modifiers/tpu-slurm-device-check/tpu_srun_ordered.sh"
)

_FAKE_SRUN = textwrap.dedent(
    """\
    #!/bin/bash
    pattern=${1#--output=}
    shift
    printf '%s\\n' "$@" > "$ARGS_FILE"
    if [[ $1 == signal || $1 == hang ]]; then
      if [[ $1 == hang ]]; then
        echo "partial log" > "${pattern/\\%4t/0000}"
        trap '' TERM
      else
        trap 'echo "srun: job step aborted" >&2; exit 1' TERM
      fi
      mkfifo "$pattern.pipe"
      kill -s "$2" "$PPID"
      read -rt 10 <> "$pattern.pipe"
      exit 2
    fi
    [[ -n ${FAKE_ERR:-} ]] && echo "$FAKE_ERR" >&2
    if [[ -n $TASK_LOG ]]; then
      echo "$TASK_LOG" > "${pattern/\\%4t/0000}"
    elif [[ -z ${NO_TASKS:-} ]]; then
      for t in 1 0 2; do
        f=${pattern/\\%4t/$(printf '%04d' $t)}
        echo "HOST node-$t: Running [1/2] all_reduce (dim_4096)" >> "$f"
      done
      for t in 2 0 1; do
        f=${pattern/\\%4t/$(printf '%04d' $t)}
        echo "HOST node-$t: Success [1/2] all_reduce. bandwidth $t" >> "$f"
      done
    fi
    exit "${FAKE_RC:-0}"
    """
)


class TpuSrunOrderedTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        srun = self.dir / "srun"
        srun.write_text(_FAKE_SRUN)
        srun.chmod(0o755)
        self.args_file = self.dir / "args"
        self.step_err = self.dir / ".chs_step_err"

    def run_script(
        self,
        *args,
        rc=0,
        err="",
        no_tasks=False,
        task_log="",
        iommu_dev=None,
        kill_wait=None,
    ):
        env = {
            "PATH": f"{self.dir}:{os.environ['PATH']}",
            "ARGS_FILE": self.args_file,
            "TASK_LOG": task_log,
            "FAKE_RC": str(rc),
            "FAKE_ERR": err,
            "NO_TASKS": "1" if no_tasks else "",
        }
        if iommu_dev is not None:
            env["CHS_IOMMU_DEV"] = str(iommu_dev)
        if kill_wait is not None:
            env["CHS_SRUN_KILL_WAIT"] = str(kill_wait)
        return subprocess.run(
            ["bash", _SCRIPT, *args],
            cwd=self.dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def step_exit(self):
        return (self.dir / ".chs_step_exit").read_text().strip()

    def test_prints_each_host_in_one_piece_in_task_order(self):
        result = self.run_script("-n", "3", "bash", "-c", "x y", "task")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.step_exit(), "0")
        self.assertEqual(
            result.stdout.splitlines(),
            [
                "HOST node-0: Running [1/2] all_reduce (dim_4096)",
                "HOST node-0: Success [1/2] all_reduce. bandwidth 0",
                "HOST node-1: Running [1/2] all_reduce (dim_4096)",
                "HOST node-1: Success [1/2] all_reduce. bandwidth 1",
                "HOST node-2: Running [1/2] all_reduce (dim_4096)",
                "HOST node-2: Success [1/2] all_reduce. bandwidth 2",
            ],
        )
        self.assertEqual(
            self.args_file.read_text().splitlines(),
            ["-n", "3", "bash", "-c", "x y", "task"],
        )
        self.assertFalse(list(self.dir.glob("chs-srun*")))

    def test_keeps_the_exit_code_of_srun(self):
        result = self.run_script("true", rc=3, err="srun: job step aborted")

        self.assertEqual(result.returncode, 3)
        self.assertIn("bandwidth 2", result.stdout)
        self.assertEqual(self.step_exit(), "3")
        self.assertFalse(self.step_err.exists())
        self.run_script("true", rc=0)
        self.assertEqual(self.step_exit(), "3")
        self.run_script("true", rc=137, err="srun: job step aborted")
        self.assertEqual(self.step_exit(), "137")
        self.assertFalse(self.step_err.exists())

    def test_forwards_termination_and_records_the_signal(self):
        for signal, code in (("INT", 130), ("TERM", 143)):
            with self.subTest(signal=signal):
                result = self.run_script("signal", signal)
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertIn("job step aborted", result.stderr)
                self.assertEqual(self.step_exit(), str(code))
                self.assertEqual(self.step_err.read_text().strip(), "aborted")
                self.assertFalse(list(self.dir.glob("chs-srun*")))

    def test_records_node_failure_from_srun_stderr(self):
        err = "srun: error: Node failure on chstpu7x-tpudynnodeset-1"
        result = self.run_script("true", rc=1, err=err, no_tasks=True)

        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr.strip(), err)
        self.assertEqual(self.step_exit(), "1")
        self.assertEqual(self.step_err.read_text().strip(), "node_fail")

    def test_preserves_strongest_diagnostic_across_steps(self):
        for diagnostic, expected in (
            ("JAX app log: communication connection failure", None),
            ("srun: job step aborted", None),
            ("srun: step 1 cancelled", "aborted"),
            ("slurmstepd: Force Terminated DUE TO TIME LIMIT", "timeout"),
            ("srun: step 1 cancelled", "timeout"),
            ("slurmstepd: communication connection failure", "node_fail"),
            ("srun: DUE TO TIME LIMIT", "node_fail"),
        ):
            with self.subTest(diagnostic=diagnostic):
                result = self.run_script("true", rc=143, task_log=diagnostic)
                self.assertEqual(result.returncode, 143, result.stderr)
                if expected:
                    self.assertEqual(
                        self.step_err.read_text().strip(), expected
                    )
                else:
                    self.assertFalse(self.step_err.exists())

    def test_injects_iommu_mount_once_when_present(self):
        iommu = self.dir / "iommu"
        base = "--container-mounts=/dev/vfio:/dev/vfio"
        both = f"{base},/dev/iommu:/dev/iommu"
        self.run_script(base, "true", no_tasks=True, iommu_dev=iommu)
        self.assertEqual(
            self.args_file.read_text().splitlines(), [base, "true"]
        )
        iommu.write_text("")
        for arg in (base, both):
            with self.subTest(arg=arg):
                self.run_script(arg, "true", no_tasks=True, iommu_dev=iommu)
                self.assertEqual(
                    self.args_file.read_text().splitlines(), [both, "true"]
                )

    def test_rewrites_killed_only_after_termination_banner(self):
        err = "\n".join(
            [
                "srun: error: n0: task 0: Killed",
                "srun: Job step aborted: Waiting up to 62 seconds",
                "srun: error: n1: task 1: Killed",
            ]
        )
        result = self.run_script("true", rc=137, err=err, no_tasks=True)
        self.assertEqual(
            result.stderr.splitlines(),
            [
                "srun: error: n0: task 0: Killed",
                "srun: Job step aborted: Waiting up to 62 seconds",
                "srun: error: n1: task 1: stopped with the step",
            ],
        )

    def test_sigkills_hung_srun_and_still_flushes(self):
        result = self.run_script("hang", "TERM", kill_wait=1)
        self.assertEqual(result.returncode, 143, result.stderr)
        self.assertIn("partial log", result.stdout)
        self.assertEqual(self.step_exit(), "143")
        self.assertFalse(list(self.dir.glob("chs-srun*")))


if __name__ == "__main__":
    unittest.main()
