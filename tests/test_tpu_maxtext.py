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

"""Tests for tpu-maxtext and its core folder."""

import contextlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from unittest.mock import MagicMock

import yaml

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_REPO, "src")
_TEST_DIR = os.path.join(_SRC, "chs/tests/tpu-maxtext")
_CORE = os.path.join(_TEST_DIR, "core")

sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, _CORE)

import evaluator  # noqa: E402
import maxtext_runner  # noqa: E402
import maxtext_trainer  # noqa: E402
import maxtext_versions  # noqa: E402
import tracker  # noqa: E402

from chs.protos import bill_of_health_pb2 as pb  # noqa: E402
from chs.tests.tpu_maxtext import TpuMaxtextPlugin  # noqa: E402


def _load_application():
    """Executes application.py with stubbed Ramble directives."""
    foms, contexts, executables, variables = {}, {}, {}, {}

    def figure_of_merit(name, **kwargs):
        foms[name] = kwargs

    def figure_of_merit_context(name, **kwargs):
        contexts[name] = kwargs

    def executable(name, **kwargs):
        executables[name] = kwargs

    def variable(name, **kwargs):
        variables[name] = kwargs

    namespace = {
        "ExecutableApplication": object,
        "FomType": MagicMock(),
        "figure_of_merit": figure_of_merit,
        "figure_of_merit_context": figure_of_merit_context,
        "executable": executable,
        "variable": variable,
        "_variables": variables,
    }
    for directive in ("maintainers", "tags", "workload"):
        namespace[directive] = MagicMock()
    with open(os.path.join(_TEST_DIR, "application.py")) as f:
        source = f.read().replace("from ramble.appkit import *", "")
    exec(compile(source, "application.py", "exec"), namespace)
    return namespace, foms, contexts, executables


def _load_json(name):
    with open(os.path.join(_CORE, name)) as f:
        return json.load(f)


def _times(steady, steps=20):
    return [6.0, 2.0, 1.2] + [steady] * (steps - 3)


class CoreEvaluatorTest(unittest.TestCase):
    """The slow-TPU rule: per-model thresholds, two-model gate."""

    def setUp(self):
        self.config = dict(
            _load_json("models_config.json"),
            models=[{"name": f"model-{i}", "args": {}} for i in range(4)],
        )
        self.names = [m["name"] for m in self.config["models"]]
        self.baselines = {
            "platform": self.config["platform"],
            "baselines": {
                n: {"mean_step_time_secs": 1.0, "stdev_step_time_secs": 0.01}
                for n in self.names
            },
        }

    def _evaluate(self, times, baselines=None):
        return evaluator.evaluate(
            self.config, baselines or self.baselines, times, target="node-a"
        )

    def test_healthy_host_passes(self):
        verdict = self._evaluate({n: _times(1.02) for n in self.names})
        self.assertEqual(verdict["verdict"], evaluator.PASS)
        self.assertEqual(verdict["symptom"], "")

    def test_one_slow_model_is_held_back(self):
        times = {n: _times(1.02) for n in self.names}
        times[self.names[0]] = _times(1.6)
        verdict = self._evaluate(times)
        self.assertEqual(verdict["verdict"], evaluator.PASS)
        self.assertEqual(verdict["models"][0]["status"], evaluator.SLOW)

    def test_two_slow_models_fail_the_tray(self):
        times = {n: _times(1.02) for n in self.names}
        times[self.names[0]] = times[self.names[2]] = _times(1.7)
        verdict = self._evaluate(times)
        self.assertEqual(verdict["verdict"], evaluator.FAIL)
        self.assertEqual(verdict["symptom"], tracker.SLOW_TPU)
        self.assertIn("Target=node-a,slow_zscore=70.00", verdict["msg"])

    def test_slow_needs_both_thresholds(self):
        # 60% slower but a wide baseline: z = 6 < 10, so not slow.
        baselines = json.loads(json.dumps(self.baselines))
        for b in baselines["baselines"].values():
            b["stdev_step_time_secs"] = 0.1
        times = {n: _times(1.6) for n in self.names}
        self.assertEqual(self._evaluate(times, baselines)["verdict"], "PASS")

    def test_missing_baseline_is_an_error(self):
        baselines = json.loads(json.dumps(self.baselines))
        del baselines["baselines"][self.names[-1]]
        verdict = self._evaluate(
            {n: _times(1.0) for n in self.names}, baselines
        )
        self.assertEqual(verdict["verdict"], evaluator.ERROR)
        self.assertEqual(verdict["models"][-1]["status"], evaluator.NO_BASELINE)

    def test_other_platform_baselines_are_an_error(self):
        baselines = dict(self.baselines, platform="some-other-machine")
        verdict = self._evaluate(
            {n: _times(1.0) for n in self.names}, baselines
        )
        self.assertEqual(verdict["verdict"], evaluator.ERROR)

    def test_missing_or_short_runs_are_errors(self):
        times = {n: _times(1.0) for n in self.names}
        times[self.names[1]] = None
        times[self.names[2]] = _times(1.0, steps=8)
        verdict = self._evaluate(times)
        self.assertEqual(verdict["verdict"], evaluator.ERROR)
        statuses = [m["status"] for m in verdict["models"]]
        self.assertEqual(statuses[1], evaluator.NO_METRICS)
        self.assertEqual(statuses[2], evaluator.TOO_FEW_STEPS)

    def test_reads_maxtext_metrics_file_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in self.names:
                with open(os.path.join(tmp, f"{name}.jsonl"), "w") as f:
                    for step, t in enumerate(_times(1.0)):
                        record = {"step": step, "perf/step_time_seconds": t}
                        f.write(json.dumps(record) + "\n")
            config = os.path.join(tmp, "config.json")
            baselines = os.path.join(tmp, "baselines.json")
            output = os.path.join(tmp, "verdict.json")
            with open(config, "w") as f:
                json.dump(self.config, f)
            with open(baselines, "w") as f:
                json.dump(self.baselines, f)
            code = evaluator.main(
                [
                    f"--models_config={config}",
                    f"--baselines={baselines}",
                    f"--metrics_dir={tmp}",
                    f"--output_json={output}",
                ]
            )
            with open(output) as f:
                verdict = json.load(f)
        self.assertEqual(code, 0)
        self.assertEqual(verdict["verdict"], "PASS")
        self.assertEqual(verdict["models"][0]["steps_used"], 17)


class CoreFilesTest(unittest.TestCase):
    """Assumptions about the core folder's files."""

    def test_test_runs_in_the_chs_image(self):
        with open(os.path.join(_TEST_DIR, "config.yaml")) as f:
            config = yaml.safe_load(f)
        image = config["defaults"]["kubernetes"]["variables"]["container_image"]
        self.assertEqual(image, "{chs_image}")

    def test_maxtext_venv_lockfile_matches_pin(self):
        pin = _load_json("pin.json")
        for name in ("requirements-maxtext.in", "requirements-maxtext.txt"):
            with open(os.path.join(_REPO, name)) as f:
                entry = r"^([a-z0-9-]+)(?:\[\w+\])?==(\S+)"
                pinned = dict(re.findall(entry, f.read(), re.M))
            for key in maxtext_versions.PINNED_KEYS:
                self.assertEqual(pinned.get(key), pin[key], f"{name}: {key}")

    def test_test_runs_on_the_models_platform(self):
        with open(os.path.join(_TEST_DIR, "config.yaml")) as f:
            config = yaml.safe_load(f)
        platforms = [
            next(iter(p)) if isinstance(p, dict) else p
            for p in config["platforms"]
        ]
        self.assertIn(_load_json("models_config.json")["platform"], platforms)

    def test_models_use_only_args_chs_does_not_own(self):
        for spec in _load_json("models_config.json")["models"]:
            argv = maxtext_trainer.maxtext_argv(
                "m", "/base.yml", "run", "/w", "/w/m.jsonl", spec["args"]
            )
            keys = [a.split("=", 1)[0] for a in argv[5:]]
            self.assertEqual(len(keys), len(set(keys)), spec["name"])


class TrainerTest(unittest.TestCase):
    def test_chs_owns_metrics_and_goodput_arguments(self):
        argv = maxtext_trainer.maxtext_argv(
            "maxtext.trainers.pre_train.train",
            "/base.yml",
            "run-1",
            "/w",
            "/w/metrics/m.jsonl",
            {
                "model_name": "gemma-2b",
                "steps": 20,
                "enable_checkpointing": False,
                "metrics_file": "/elsewhere",
                "monitor_goodput": True,
            },
        )
        self.assertIn("metrics_file=/w/metrics/m.jsonl", argv)
        self.assertIn("monitor_goodput=false", argv)
        self.assertIn("enable_goodput_recording=false", argv)
        self.assertIn("enable_checkpointing=false", argv)
        self.assertNotIn("metrics_file=/elsewhere", argv)
        self.assertNotIn("monitor_goodput=True", argv)

    def test_single_host_env_is_set_even_without_tpu_env(self):
        """No TPU env in the pod must not let libtpu query the metadata."""
        environ = {"LIBTPU_INIT_ARGS": "--from_image=1"}
        env = maxtext_trainer.trainer_env(environ, "--xla_tpu_dvfs_p_state=3")
        for key, value in maxtext_trainer.SINGLE_HOST_ENV.items():
            self.assertEqual(env[key], value, key)
        self.assertEqual(
            env["LIBTPU_INIT_ARGS"], "--from_image=1 --xla_tpu_dvfs_p_state=3"
        )

    def test_multi_host_slice_host_runs_on_its_own(self):
        environ = {
            "TPU_WORKER_HOSTNAMES": "h0,h1",
            "TPU_WORKER_ID": "1",
            "TPU_HOST_BOUNDS": "1,2,1",
            "TPU_PROCESS_ADDRESSES": "h0:8476,h1:8476",
        }
        env = maxtext_trainer.trainer_env(environ, "")
        self.assertEqual(env["TPU_HOST_BOUNDS"], "1,1,1")
        self.assertEqual(env["TPU_WORKER_ID"], "0")
        self.assertEqual(env["TPU_WORKER_HOSTNAMES"], "localhost")
        self.assertEqual(env["TPU_SKIP_MDS_QUERY"], "true")
        self.assertNotIn("TPU_PROCESS_ADDRESSES", env)
        # No SliceBuilder-skip flags: MaxText needs the host's ICI routes.
        self.assertNotIn("skip_slicebuilder", env["LIBTPU_INIT_ARGS"])

    def _run_trainer(self, argv, limit=60.0):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = maxtext_trainer.run_trainer(
                argv, dict(os.environ), None, limit
            )
        return result, out.getvalue()

    def test_run_trainer_passes_output_through(self):
        code = "print('step 1'); print('step 2')"
        (run, exit_code, _, reason), out = self._run_trainer(
            [sys.executable, "-c", code]
        )
        self.assertEqual((run, exit_code, reason), ("completed", 0, None))
        self.assertEqual(out, "step 1\nstep 2\n")

    def test_run_trainer_reports_a_crash(self):
        (run, exit_code, _, _), _ = self._run_trainer(
            [sys.executable, "-c", "raise SystemExit(3)"]
        )
        self.assertEqual((run, exit_code), ("crashed", 3))
        (run, exit_code, _, reason), _ = self._run_trainer(
            [os.path.join(tempfile.gettempdir(), "no-such-python")]
        )
        self.assertEqual((run, exit_code), ("crashed", -1))
        self.assertIn("could not start MaxText", reason)

    def test_run_trainer_stops_a_model_past_its_limit(self):
        with mock.patch.object(maxtext_trainer, "STOP_GRACE_SECS", 1.0):
            (run, _, wall, reason), _ = self._run_trainer(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                limit=0.5,
            )
        self.assertEqual((run, reason), ("timeout", "model timeout"))
        self.assertLess(wall, 30)

    def test_run_trainer_ends_a_cut_off_last_line(self):
        code = "import sys; sys.stdout.write('partial')"
        (run, _, _, _), out = self._run_trainer([sys.executable, "-c", code])
        self.assertEqual((run, out), ("completed", "partial\n"))

    def test_steps_are_counted_as_the_evaluator_reads_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.jsonl")
            with open(path, "w") as f:
                f.write('{"step": 0, "perf/step_time_seconds": 6.0}\n')
                f.write('{"step": 0, "perf/step_time_seconds": 6.1}\n')
                f.write('{"step": 1, "loss": 2.0}\n')
                f.write('{"step": 2, "perf/step_time_seconds": 1.0}\n')
                f.write('{"step": 3, "perf/st')
            self.assertEqual(maxtext_trainer.count_metric_steps(path), 2)
            self.assertEqual(len(evaluator.read_step_times(path)), 2)


class VersionsTest(unittest.TestCase):
    def test_pin_mismatch(self):
        pin = {"jax": "0.12.0.1", "libtpu": "0.0.51"}
        self.assertEqual(
            maxtext_versions.pin_mismatches(
                pin, {"jax": "0.12.0.1", "libtpu": "0.0.51"}
            ),
            [],
        )
        self.assertEqual(
            maxtext_versions.pin_mismatches(pin, {"jax": "0.12.1"}),
            [
                "jax 0.12.1 (pinned 0.12.0.1)",
                "libtpu missing (pinned 0.0.51)",
            ],
        )

    def test_trainer_in_another_venv_is_probed_with_its_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Like the MaxText venv's python: another path to the same binary.
            python = os.path.join(tmp, "python")
            os.symlink(sys.executable, python)
            versions, _ = maxtext_versions.probe_trainer(python)
            self.assertEqual(versions["python"], platform.python_version())
            self.assertEqual(
                maxtext_versions.probe_trainer(os.path.join(tmp, "missing")),
                ({"python": "missing"}, None),
            )

    def test_a_failed_probe_is_logged(self):
        with tempfile.TemporaryDirectory() as tmp:
            python = os.path.join(tmp, "python")
            with open(python, "w") as f:
                f.write(
                    "#!/bin/sh\necho 'No module named encodings' >&2\nexit 1\n"
                )
            os.chmod(python, 0o755)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                found = maxtext_versions.probe_trainer(python)
        self.assertEqual(found, ({"python": "missing"}, None))
        self.assertIn("MaxText venv probe failed", err.getvalue())
        self.assertIn("No module named encodings", err.getvalue())


class RunnerRunTest(unittest.TestCase):
    """Runner.run() with a fake trainer: what reaches the pod log, in order."""

    def _run(
        self,
        crash=(),
        slow=(),
        models=("m1", "m2"),
        baselines_platform="tpu7x-standard-4t",
        base_config="/b.yml",
        load_error=None,
        run_result=maxtext_trainer.COMPLETED,
    ):
        runner = maxtext_runner
        self.trained = []
        with tempfile.TemporaryDirectory() as tmp:
            platform_name = "tpu7x-standard-4t"
            pin = {"maxtext": "0.2.7", "jax": "0.12.0.1", "libtpu": "0.0.51"}
            docs = {
                "models_config.json": {
                    "platform": platform_name,
                    "models": [{"name": n, "args": {}} for n in models],
                },
                "vm_baselines.json": {
                    "platform": baselines_platform,
                    "baselines": {
                        n: {
                            "mean_step_time_secs": 1.0,
                            "stdev_step_time_secs": 0.01,
                        }
                        for n in models
                    },
                },
                "pin.json": pin,
            }

            def run_model(model_runner, spec, base, metrics_dir, libtpu_args):
                del model_runner, base, libtpu_args
                self.trained.append(spec["name"])
                if spec["name"] not in crash:
                    path = os.path.join(metrics_dir, f"{spec['name']}.jsonl")
                    with open(path, "w") as f:
                        steady = 2.0 if spec["name"] in slow else 1.0
                        for step, t in enumerate(_times(steady)):
                            record = {"step": step, "perf/step_time_seconds": t}
                            f.write(json.dumps(record) + "\n")
                runner.emit_kv("MODEL_DONE", model=spec["name"])
                return run_result

            if load_error:
                load = {"side_effect": load_error}
            else:
                load = {
                    "return_value": tuple(docs[n] for n in runner.CORE_FILES)
                }
            args = runner.parse_args(
                [f"--machine-type={platform_name}", f"--work-dir={tmp}"]
            )
            out = io.StringIO()
            patch = mock.patch.object
            with (
                patch(
                    maxtext_versions,
                    "probe_trainer",
                    return_value=(pin, base_config),
                ),
                patch(runner, "load_core_files", **load),
                patch(runner.time, "sleep") as sleep,
                patch(runner.Runner, "run_model", run_model),
                contextlib.redirect_stdout(out),
            ):
                runner.Runner(args).run()
            self.sleeps = sleep.call_count
        lines = []
        for line in out.getvalue().splitlines():
            kind, _, rest = line.partition(" ")
            fields = dict(re.findall(r"(\w+)=(\S+)", rest))
            if kind in ("CHS_MAXTEXT_MODEL_DONE", "CHS_MAXTEXT_RESULT"):
                status = fields.get("status", "")
                lines.append(f"{kind[12:]} {fields['model']} {status}")
            elif kind == "CHS_MAXTEXT_VERDICT":
                lines.append(f"VERDICT {fields['verdict']}")
            elif kind == "CHS_MAXTEXT_DIAGNOSIS":
                lines.append(f"DIAGNOSIS {rest}")
        return lines

    def test_each_model_result_is_printed_as_soon_as_it_finished(self):
        self.assertEqual(
            self._run(),
            [
                "MODEL_DONE m1 ",
                "RESULT m1 ok",
                "MODEL_DONE m2 ",
                "RESULT m2 ok",
                "VERDICT PASS",
            ],
        )

    def test_a_crashed_model_is_an_error_result_right_away(self):
        self.assertEqual(
            self._run(crash=("m1",)),
            [
                "MODEL_DONE m1 ",
                f"RESULT m1 {evaluator.NO_METRICS}",
                "MODEL_DONE m2 ",
                "RESULT m2 ok",
                "VERDICT ERROR",
                "DIAGNOSIS m1: no step metrics were written",
            ],
        )

    def test_slow_host_diagnosis_names_models_and_step_times(self):
        lines = self._run(slow=("m1", "m2"))
        self.assertEqual(lines[-2], "VERDICT FAIL")
        self.assertEqual(
            lines[-1],
            "DIAGNOSIS Slow models: m1 2.000 s (baseline 1.000 s); "
            "m2 2.000 s (baseline 1.000 s)",
        )

    def test_unreadable_core_files_are_an_error(self):
        lines = self._run(load_error=OSError("no such file"))
        self.assertEqual(lines[0], "VERDICT ERROR")
        self.assertIn("files could not be read", lines[1])

    def test_missing_base_config_is_an_error(self):
        lines = self._run(base_config=None)
        self.assertEqual(
            lines,
            [
                "VERDICT ERROR",
                "DIAGNOSIS MaxText's configs/base.yml was not found",
            ],
        )
        self.assertEqual(self.trained, [])

    def test_baselines_for_another_platform_fail_before_training(self):
        lines = self._run(baselines_platform="tpu-other")
        self.assertEqual(self.trained, [])
        self.assertEqual(lines[0], "VERDICT ERROR")
        self.assertIn("baselines are for tpu-other", lines[1])

    def test_no_models_is_an_error(self):
        self.assertEqual(
            self._run(models=()),
            ["VERDICT ERROR", "DIAGNOSIS The test has no models"],
        )

    def test_pause_only_after_a_model_that_ran(self):
        self._run(models=("m1", "m2", "m3"))
        self.assertEqual(self.sleeps, 2)
        self._run(
            models=("m1", "m2", "m3"), run_result=maxtext_trainer.NOT_STARTED
        )
        self.assertEqual(self.sleeps, 0)

    def test_runner_script_finds_core_and_rejects_an_unpinned_venv(self):
        """Run as in the pod: a script, with core/ next to it."""
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [
                    sys.executable,
                    os.path.join(_TEST_DIR, "maxtext_runner.py"),
                    "--machine-type=tpu7x-standard-4t",
                    f"--work-dir={tmp}",
                ],
                env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        self.assertIn("CHS_MAXTEXT_PLAN platform=tpu7x-standard-4t", out)
        self.assertIn("CHS_MAXTEXT_VERDICT verdict=ERROR", out)
        self.assertIn("MaxText venv lacks the pinned versions", out)
        self.assertNotIn("CHS_MAXTEXT_RESULT", out)


class RunModelTest(unittest.TestCase):
    def _runner(self, tmp, deadline_secs=0.0):
        args = maxtext_runner.parse_args(
            [
                "--machine-type=tpu7x-standard-4t",
                f"--work-dir={tmp}",
                f"--deadline-secs={deadline_secs}",
            ]
        )
        return maxtext_runner.Runner(args)

    def test_a_model_without_time_left_is_not_started(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self._runner(tmp, deadline_secs=100)
            # 10 s left: less than the time kept for printing the verdict.
            runner._started -= 90
            out = io.StringIO()
            with (
                mock.patch.object(maxtext_trainer, "run_trainer") as train,
                contextlib.redirect_stdout(out),
            ):
                run = runner.run_model({"name": "m1"}, "/b.yml", tmp, "")
        self.assertEqual(run, maxtext_trainer.NOT_STARTED)
        train.assert_not_called()
        self.assertIn("run=not-started", out.getvalue())

    def test_an_unfinished_run_is_set_aside(self):
        with tempfile.TemporaryDirectory() as tmp:
            metrics = os.path.join(tmp, "m1.jsonl")

            def crash(argv, env, cwd, limit):
                del argv, env, cwd, limit
                with open(metrics, "w") as f:
                    f.write('{"step": 0, "perf/step_time_seconds": 1.0}\n')
                    f.write('{"step": 1, "perf/st')
                return maxtext_trainer.CRASHED, 1, 2.0, None

            out = io.StringIO()
            with (
                mock.patch.object(maxtext_trainer, "run_trainer", crash),
                contextlib.redirect_stdout(out),
            ):
                run = self._runner(tmp).run_model(
                    {"name": "m1"}, "/b.yml", tmp, ""
                )
            self.assertEqual(run, maxtext_trainer.CRASHED)
            self.assertFalse(os.path.exists(metrics))
            self.assertTrue(os.path.exists(metrics + ".incomplete"))
        self.assertIn("run=crashed", out.getvalue())
        self.assertIn("steps=1", out.getvalue())

    def test_values_and_diagnosis_stay_on_one_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            maxtext_runner.emit_kv("MODEL_DONE", model="m1", reason="a\nb\tc d")
            runner = self._runner(tempfile.gettempdir())
            runner.report_verdict(runner.verdict_error("Traceback:\n  boom\n"))
        lines = out.getvalue().splitlines()
        self.assertIn("CHS_MAXTEXT_MODEL_DONE model=m1 reason=a_b_c_d", lines)
        self.assertIn("CHS_MAXTEXT_DIAGNOSIS Traceback: boom", lines)
        self.assertEqual(len(lines), 4)


class ApplicationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns, cls.foms, cls.contexts, cls.executables = _load_application()

    def _match(self, regex, line):
        return re.match(regex, line)

    def test_command_runs_the_runner_from_the_installed_chs_package(self):
        (command,) = [
            line
            for line in self.executables["execute"]["template"]
            if "maxtext_runner.py" in line
        ]
        self.assertIn("CHS_PKG=" + self.ns["CHS_PKG"], command)
        self.assertNotIn("PYTHONPATH", command)
        self.assertIn(
            "{maxtext_python} -u $CHS_PKG/tests/tpu-maxtext/maxtext_runner.py",
            command,
        )
        self.assertIn("--trainer-python='{maxtext_trainer_python}'", command)
        variables = self.ns["_variables"]
        self.assertEqual(variables["maxtext_python"]["default"], "python3")
        self.assertEqual(
            variables["maxtext_trainer_python"]["default"],
            "/opt/maxtext-venv/bin/python",
        )

    def test_runner_reads_core_files_from_the_installed_package(self):
        """As in the pod: the runner finds core/ next to it."""
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; sys.path.insert(0, sys.argv[1]); "
                    "import maxtext_runner as r; "
                    "config, baselines, pin = r.load_core_files(); "
                    "print(config['platform'], baselines['platform'], "
                    "sorted(pin), r.core_evaluator().SLOW_TPU)",
                    _TEST_DIR,
                ],
                env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
        config = _load_json("models_config.json")
        self.assertIn(f"{config['platform']} {config['platform']}", out.stdout)
        self.assertIn("'jax', 'libtpu', 'maxtext'", out.stdout)
        self.assertIn(tracker.SLOW_TPU, out.stdout)

    def test_result_lines_parse(self):
        host = "HOST gke-tpu-1: "
        model = (
            host + "CHS_MAXTEXT_RESULT model=gemma-2b status=ok "
            "step_time_secs=0.3635 baseline_step_time_secs=0.36 "
            "slow_percent=0.97 slow_zscore=0.97 steps_used=17"
        )
        ctx = self._match(self.contexts["maxtext_model"]["regex"], model)
        self.assertEqual(ctx["node"], "gke-tpu-1")
        self.assertEqual(ctx["model"], "gemma-2b")
        for name, group, value in (
            ("Step Time", "step_time", "0.3635"),
            ("Baseline Step Time", "baseline", "0.36"),
            ("Slower Than Baseline", "slower", "0.97"),
            ("Model Status", "status", "ok"),
        ):
            m = self._match(self.foms[name]["fom_regex"], model)
            self.assertIsNotNone(m, name)
            self.assertEqual(m[group], value, name)

    def test_report_leaves_out_the_z_score(self):
        """It stays in the pod log's verdict line."""
        self.assertFalse([name for name in self.foms if "Z-Score" in name])

    def test_verdict_only_for_judged_hosts(self):
        regex = self.foms["Verdict"]["fom_regex"]
        tail = " symptom=none slow_models=0"
        for verdict in ("PASS", "FAIL"):
            line = f"HOST n: CHS_MAXTEXT_VERDICT verdict={verdict}{tail}"
            self.assertEqual(self._match(regex, line)["verdict"], verdict)
        line = f"HOST n: CHS_MAXTEXT_VERDICT verdict=ERROR{tail}"
        self.assertIsNone(self._match(regex, line))
        self.assertIsNotNone(
            self._match(self.contexts["maxtext_node"]["regex"], line)
        )

    def test_unknown_values_do_not_parse_as_numbers(self):
        line = (
            "HOST n: CHS_MAXTEXT_RESULT model=m status=no-baseline "
            "step_time_secs=0.5 baseline_step_time_secs=- slow_percent=- "
            "slow_zscore=- steps_used=17"
        )
        self.assertIsNone(
            self._match(self.foms["Baseline Step Time"]["fom_regex"], line)
        )

    def test_runtime_line_belongs_to_the_node(self):
        line = (
            "HOST gke-tpu-1: CHS_MAXTEXT_RUNTIME python=3.12.16 jax=0.12.0.1 "
            "jaxlib=0.12.0.1 libtpu=0.0.51"
        )
        ctx = self._match(self.contexts["maxtext_node"]["regex"], line)
        self.assertEqual(ctx["node"], "gke-tpu-1")
        m = self._match(self.foms["Runtime"]["fom_regex"], line)
        self.assertEqual(
            m["runtime"],
            "python=3.12.16 jax=0.12.0.1 jaxlib=0.12.0.1 libtpu=0.0.51",
        )

    def test_diagnosis_line_belongs_to_its_node(self):
        line = (
            "HOST gke-tpu-2: CHS_MAXTEXT_DIAGNOSIS Slow models: "
            "m1 2.000 s (baseline 1.000 s)"
        )
        ctx = self._match(self.contexts["maxtext_node"]["regex"], line)
        self.assertEqual(ctx["node"], "gke-tpu-2")
        m = self._match(self.foms["Diagnosis"]["fom_regex"], line)
        self.assertEqual(
            m["diagnosis"], "Slow models: m1 2.000 s (baseline 1.000 s)"
        )

    def test_numbers_must_be_well_formed(self):
        regex = self.foms["Step Time"]["fom_regex"]
        line = (
            "HOST n: CHS_MAXTEXT_RESULT model=m step_time_secs={} steps_used=17"
        )
        for value in ("4.122412", "4.1e-05", "-1"):
            m = self._match(regex, line.format(value))
            self.assertEqual(m["step_time"], value)
        for value in (".", "1.2.3", "inf", "-"):
            self.assertIsNone(self._match(regex, line.format(value)), value)


class ReportPluginTest(unittest.TestCase):
    def test_contexts_and_tables(self):
        plugin = TpuMaxtextPlugin()
        self.assertEqual(
            plugin.parse_context_metadata("gke-tpu-1,gemma-2b"),
            {
                "node": "gke-tpu-1",
                "model": "gemma-2b",
                "context": "gke-tpu-1,gemma-2b",
            },
        )
        self.assertEqual(
            plugin.parse_context_metadata("gke-tpu-1"),
            {"node": "gke-tpu-1", "context": "gke-tpu-1"},
        )
        result = pb.TestResult(test_name="tpu-maxtext", test_level="train")
        result.target_resources.add(node_name="gke-tpu-1")
        for key, value, context in (
            ("Step Time", 0.3635, "gke-tpu-1,gemma-2b"),
            ("Model Status", "ok", "gke-tpu-1,gemma-2b"),
            ("Verdict", "PASS", "gke-tpu-1"),
        ):
            metric = result.metrics.add(key=key)
            if isinstance(value, str):
                metric.value.string_value = value
            else:
                metric.value.number_value = value
            for k, v in plugin.parse_context_metadata(context).items():
                metric.metadata.fields[k].string_value = v
        report = plugin.get_detail_data([result])
        verdicts, models = report.tables
        self.assertEqual(verdicts.title, "Verdict per Host")
        self.assertEqual(models.title, "MaxText Models")
        self.assertEqual(
            [c.label for c in models.headers],
            [
                "Node",
                "Model",
                "Training Run",
                "Steps",
                "Step Time (s)",
                "Baseline (s)",
                "Slower (%)",
                "Status",
            ],
        )
        self.assertEqual(verdicts.rows[0]["verdict"], "PASS")
        self.assertEqual(models.rows[0]["model"], "gemma-2b")
        self.assertEqual(models.rows[0]["status"], "ok")

    def test_pdf_shows_the_html_tables(self):
        plugin = TpuMaxtextPlugin()
        result = pb.TestResult(test_name="tpu-maxtext", test_level="train")
        result.target_resources.add(node_name="gke-tpu-1")
        metric = result.metrics.add(key="Verdict")
        metric.value.string_value = "PASS"
        metric.metadata.fields["context"].string_value = "gke-tpu-1"
        self.assertEqual(
            plugin.get_pdf_tables([result]),
            plugin.get_detail_data([result]).tables,
        )

    def test_host_without_verdict_is_shown_as_not_judged(self):
        plugin = TpuMaxtextPlugin()
        result = pb.TestResult(test_name="tpu-maxtext", test_level="train")
        result.target_resources.add(node_name="gke-tpu-1")
        report = plugin.get_detail_data([result])
        self.assertEqual(
            report.tables[0].rows[0]["verdict"], "ERROR (not judged)"
        )

    def test_targets_without_a_node_name_add_no_row(self):
        plugin = TpuMaxtextPlugin()
        result = pb.TestResult(test_name="tpu-maxtext", test_level="train")
        result.target_resources.add(node_name="")
        result.target_resources.add(node_name="gke-tpu-1")
        report = plugin.get_detail_data([result])
        self.assertEqual(
            [row["node"] for row in report.tables[0].rows], ["gke-tpu-1"]
        )


if __name__ == "__main__":
    unittest.main()
