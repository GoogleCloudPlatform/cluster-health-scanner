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

"""Trains MaxText models on this TPU host and prints the host's verdict."""

import argparse
import json
import os
import platform as platform_lib
import re
import shutil
import sys
import time

import maxtext_trainer as trainer
import maxtext_versions as versions

PREFIX = "CHS_MAXTEXT"
DEFAULT_TRAIN_MODULE = "maxtext.trainers.pre_train.train"
DEFAULT_WORK_DIR = "/tmp/chs_maxtext"
DEFAULT_MODEL_TIMEOUT_SECS = 1800.0
PAUSE_BETWEEN_MODELS_SECS = 5.0
VERDICT_RESERVE_SECS = 30.0
CORE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "core")
CORE_FILES = ("models_config.json", "vm_baselines.json", "pin.json")


def emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def emit_kv(kind, **fields):
    parts = [f"{PREFIX}_{kind}"]
    for key, value in fields.items():
        if value is None or value == "":
            value = "-"
        text = re.sub(r"\s+", "_", str(value))
        parts.append(f"{key}={text}")
    emit(" ".join(parts))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_core_files():
    return tuple(load_json(os.path.join(CORE_DIR, name)) for name in CORE_FILES)


def core_evaluator():
    # core/'s modules import each other by bare name.
    if CORE_DIR not in sys.path:
        sys.path.insert(0, CORE_DIR)
    import evaluator

    return evaluator


def diagnosis_of(verdict):
    """The slow models for FAIL, the evaluator's reason for ERROR."""
    if verdict.get("verdict") != "FAIL":
        return verdict.get("msg") or ""
    slow = [m for m in verdict.get("models") or () if m.get("status") == "slow"]
    return "Slow models: " + "; ".join(
        f"{m['name']} {m['step_time_secs']:.3f} s "
        f"(baseline {m['baseline_step_time_secs']:.3f} s)"
        for m in slow
    )


class Runner:
    def __init__(self, args):
        self.args = args
        self.node = args.node
        self._started = time.monotonic()

    def _time_left(self):
        if not self.args.deadline_secs:
            return None
        return self.args.deadline_secs - (time.monotonic() - self._started)

    def run_model(self, spec, base_config, metrics_dir, libtpu_args):
        name = spec["name"]
        metrics_file = os.path.join(metrics_dir, f"{name}.jsonl")
        limit = self.args.model_timeout_secs
        left = self._time_left()
        if left is not None:
            # Leaves time to print the verdict before the test's timeout.
            limit = min(limit, left - VERDICT_RESERVE_SECS)
        if limit <= 0:
            emit_kv(
                "MODEL_DONE",
                model=name,
                run=trainer.NOT_STARTED,
                exit_code=-1,
                steps=0,
                wall_secs=0,
                reason="test time budget used up",
            )
            return trainer.NOT_STARTED
        run_name = re.sub(
            r"[^A-Za-z0-9_.-]", "-", f"chs-{name}-{int(time.time())}"
        )
        work_dir = os.path.join(self.args.work_dir, run_name)
        os.makedirs(work_dir, exist_ok=True)
        argv = trainer.maxtext_argv(
            self.args.train_module,
            base_config,
            run_name,
            work_dir,
            metrics_file,
            spec.get("args", {}),
            trainer_python=self.args.trainer_python,
        )
        env = trainer.trainer_env(os.environ, libtpu_args)
        emit_kv("MODEL_START", model=name, timeout_secs=int(limit))
        emit(f"{PREFIX}_MODEL_START LIBTPU_INIT_ARGS={env['LIBTPU_INIT_ARGS']}")
        emit(f"{PREFIX}_MODEL_START argv={' '.join(argv[3:])}")
        run, exit_code, wall, reason = trainer.run_trainer(
            argv, env, work_dir, limit
        )
        steps = trainer.count_metric_steps(metrics_file)
        if run != trainer.COMPLETED and os.path.exists(metrics_file):
            # Only completed runs are judged.
            os.replace(metrics_file, metrics_file + ".incomplete")
        emit_kv(
            "MODEL_DONE",
            model=name,
            run=run,
            exit_code=exit_code,
            steps=steps,
            wall_secs=f"{wall:.1f}",
            reason=reason,
        )
        shutil.rmtree(os.path.join(work_dir, "output"), ignore_errors=True)
        return run

    def verdict_error(self, reason):
        return {
            "platform": self.args.machine_type,
            "target": self.node,
            "verdict": "ERROR",
            "symptom": "",
            "msg": reason,
            "slow_models": [],
            "models": [],
        }

    def evaluate(self, models_config, baselines, metrics_dir):
        try:
            evaluator = core_evaluator()
            return evaluator.evaluate(
                models_config,
                baselines,
                evaluator.step_times_from_dir(metrics_dir, models_config),
                target=self.node,
            )
        except Exception as e:
            return self.verdict_error(f"The evaluator failed: {e!r}")

    def evaluate_model(self, models_config, baselines, metrics_dir, spec):
        one_model = dict(models_config, models=[spec])
        models = self.evaluate(one_model, baselines, metrics_dir)["models"]
        if models:
            return models[0]
        return {"name": spec["name"], "status": "error"}

    @staticmethod
    def report_model(model):
        emit_kv(
            "RESULT",
            model=model.get("name"),
            status=model.get("status"),
            step_time_secs=model.get("step_time_secs"),
            baseline_step_time_secs=model.get("baseline_step_time_secs"),
            slow_percent=model.get("slow_percent"),
            slow_zscore=model.get("slow_zscore"),
            steps_used=model.get("steps_used"),
        )

    def report_verdict(self, verdict):
        emit_kv(
            "VERDICT",
            verdict=verdict.get("verdict", "ERROR"),
            symptom=verdict.get("symptom") or "none",
            slow_models=len(verdict.get("slow_models") or ()),
        )
        diagnosis = " ".join(diagnosis_of(verdict).split())
        if diagnosis:
            emit(f"{PREFIX}_DIAGNOSIS {diagnosis}")
        emit(f"{PREFIX}_VERDICT_JSON {json.dumps(verdict, sort_keys=True)}")

    def run(self):
        found, base_config = versions.probe_trainer(self.args.trainer_python)
        emit_kv("RUNTIME", **found)
        try:
            models_config, baselines, pin = load_core_files()
        except (OSError, ValueError) as e:
            self.report_verdict(
                self.verdict_error(f"The test's files could not be read: {e!r}")
            )
            emit_kv("DONE", models=0)
            return 0
        specs = list(models_config.get("models") or ())
        emit_kv(
            "PLAN",
            platform=models_config.get("platform"),
            models=",".join(s["name"] for s in specs),
        )
        problem = None
        if not specs:
            problem = "The test has no models"
        elif models_config.get("platform") != self.args.machine_type:
            problem = (
                f"The test's models are for {models_config.get('platform')}, "
                f"this host is {self.args.machine_type}"
            )
        elif baselines.get("platform") != models_config.get("platform"):
            problem = (
                f"The test's baselines are for {baselines.get('platform')}, "
                f"its models for {models_config.get('platform')}"
            )
        elif versions.pin_mismatches(pin, found):
            problem = "MaxText venv lacks the pinned versions: " + ", ".join(
                versions.pin_mismatches(pin, found)
            )
        if problem is None and base_config is None:
            problem = "MaxText's configs/base.yml was not found"
        if problem:
            verdict = self.verdict_error(problem)
        else:
            metrics_dir = os.path.join(self.args.work_dir, "metrics")
            shutil.rmtree(metrics_dir, ignore_errors=True)
            os.makedirs(metrics_dir)
            libtpu_args = " ".join(
                p
                for p in (
                    models_config.get("libtpu_init_args", ""),
                    self.args.extra_libtpu_flags,
                )
                if p
            )
            previous = trainer.NOT_STARTED
            for spec in specs:
                left = self._time_left()
                if previous != trainer.NOT_STARTED and (
                    left is None or left > VERDICT_RESERVE_SECS
                ):
                    time.sleep(PAUSE_BETWEEN_MODELS_SECS)
                previous = self.run_model(
                    spec, base_config, metrics_dir, libtpu_args
                )
                self.report_model(
                    self.evaluate_model(
                        models_config, baselines, metrics_dir, spec
                    )
                )
            verdict = self.evaluate(models_config, baselines, metrics_dir)
        self.report_verdict(verdict)
        emit_kv("DONE", models=len(specs))
        return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine-type", required=True)
    parser.add_argument(
        "--node",
        default=os.environ.get("MY_NODE_NAME") or platform_lib.node(),
    )
    parser.add_argument(
        "--model-timeout-secs", type=float, default=DEFAULT_MODEL_TIMEOUT_SECS
    )
    parser.add_argument(
        "--deadline-secs",
        type=float,
        default=0.0,
        help="Time budget for all models; 0 means no limit.",
    )
    parser.add_argument(
        "--extra-libtpu-flags",
        default="",
        help="Debug only: appended to LIBTPU_INIT_ARGS.",
    )
    parser.add_argument("--train-module", default=DEFAULT_TRAIN_MODULE)
    parser.add_argument(
        "--trainer-python",
        default=sys.executable,
        help="Python of the MaxText venv, which runs MaxText's trainer.",
    )
    parser.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    return parser.parse_args(argv)


def main(argv=None):
    return Runner(parse_args(argv)).run()


if __name__ == "__main__":
    sys.exit(main())
