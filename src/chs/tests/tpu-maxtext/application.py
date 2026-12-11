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

"""Ramble application for tpu-maxtext."""

from ramble.appkit import *

CHS_PKG = "$({maxtext_python} -c 'import chs, os; print(os.path.dirname(chs.__file__))')"

_HOST = r"HOST (?P<node>\S+): "
_NUM = r"(?P<{}>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![\w.])"


class TpuMaxtext(ExecutableApplication):
    """Trains MaxText models on each TPU host and judges each host."""

    name = "tpu-maxtext"
    maintainers("shivambansl")
    tags("diagnostics", "tpu", "maxtext")

    variable(
        "maxtext_model_timeout",
        default="1800",
        description="Wall-clock limit in seconds for training one model",
    )
    variable(
        "extra_libtpu_flags",
        default="",
        description="Debug only: flags appended to LIBTPU_INIT_ARGS",
    )
    variable(
        "maxtext_python",
        default="python3",
        description="CHS's Python in the CHS image, which runs the runner",
    )
    variable(
        "maxtext_trainer_python",
        default="/opt/maxtext-venv/bin/python",
        description="The MaxText venv's Python, which runs MaxText's trainer",
    )
    variable(
        "driver_escape_overrides",
        default="",
        description="Optional environment overrides injected before execution",
    )
    variable(
        "tpu_run_wrapper",
        default="",
        description="Wrapper command for running on TPU hosts (e.g. srun)",
    )

    executable(
        "execute",
        template=[
            "set -o pipefail; CHS_PKG=" + CHS_PKG + "; "
            "{driver_escape_overrides} {tpu_run_wrapper} "
            "env PYTHONUNBUFFERED=1 "
            "{maxtext_python} -u $CHS_PKG/tests/tpu-maxtext/maxtext_runner.py"
            " --machine-type='{machine_type}'"
            " --trainer-python='{maxtext_trainer_python}'"
            " --model-timeout-secs='{maxtext_model_timeout}'"
            " --deadline-secs='{timeout}'"
            " --extra-libtpu-flags='{extra_libtpu_flags}'"
            ' 2>&1 | sed "s/^/HOST $\\{MY_NODE_NAME:-$(hostname)\\}: /"',
        ],
        use_mpi=False,
    )

    workload("train", executables=["execute"])

    figure_of_merit_context(
        "maxtext_model",
        regex=_HOST + r"CHS_MAXTEXT_(?:RESULT|MODEL_DONE) model=(?P<model>\S+)",
        output_format="{node},{model}",
    )
    figure_of_merit_context(
        "maxtext_node",
        regex=_HOST + r"CHS_MAXTEXT_(?:RUNTIME|VERDICT|DIAGNOSIS) ",
        output_format="{node}",
    )

    figure_of_merit(
        "Step Time",
        fom_regex=_HOST
        + r"CHS_MAXTEXT_RESULT .*\bstep_time_secs="
        + _NUM.format("step_time"),
        group_name="step_time",
        units="s",
        fom_type=FomType.INFO,
        contexts=["maxtext_model"],
    )
    figure_of_merit(
        "Baseline Step Time",
        fom_regex=_HOST
        + r"CHS_MAXTEXT_RESULT .*\bbaseline_step_time_secs="
        + _NUM.format("baseline"),
        group_name="baseline",
        units="s",
        fom_type=FomType.INFO,
        contexts=["maxtext_model"],
    )
    figure_of_merit(
        "Slower Than Baseline",
        fom_regex=_HOST
        + r"CHS_MAXTEXT_RESULT .*\bslow_percent="
        + _NUM.format("slower"),
        group_name="slower",
        units="%",
        fom_type=FomType.INFO,
        contexts=["maxtext_model"],
    )
    figure_of_merit(
        "Model Status",
        fom_regex=_HOST + r"CHS_MAXTEXT_RESULT .*\bstatus=(?P<status>\S+)",
        group_name="status",
        units="",
        fom_type=FomType.INFO,
        contexts=["maxtext_model"],
    )
    figure_of_merit(
        "Training Run",
        fom_regex=_HOST + r"CHS_MAXTEXT_MODEL_DONE .*\brun=(?P<run>\S+)",
        group_name="run",
        units="",
        fom_type=FomType.INFO,
        contexts=["maxtext_model"],
    )
    figure_of_merit(
        "Steps",
        fom_regex=_HOST + r"CHS_MAXTEXT_MODEL_DONE .*\bsteps=(?P<steps>\d+)",
        group_name="steps",
        units="",
        fom_type=FomType.INFO,
        contexts=["maxtext_model"],
    )
    # ERROR is left out: the node is then INCOMPLETE, not degraded.
    figure_of_merit(
        "Verdict",
        fom_regex=_HOST
        + r"CHS_MAXTEXT_VERDICT verdict=(?P<verdict>PASS|FAIL) ",
        group_name="verdict",
        units="",
        contexts=["maxtext_node"],
    )
    figure_of_merit(
        "Diagnosis",
        fom_regex=_HOST + r"CHS_MAXTEXT_DIAGNOSIS (?P<diagnosis>.+)$",
        group_name="diagnosis",
        units="",
        fom_type=FomType.INFO,
        contexts=["maxtext_node"],
    )
    figure_of_merit(
        "Symptom",
        fom_regex=_HOST + r"CHS_MAXTEXT_VERDICT .*\bsymptom=(?P<symptom>\S+)",
        group_name="symptom",
        units="",
        fom_type=FomType.INFO,
        contexts=["maxtext_node"],
    )
    figure_of_merit(
        "Slow Models",
        fom_regex=_HOST + r"CHS_MAXTEXT_VERDICT .*\bslow_models=(?P<slow>\d+)",
        group_name="slow",
        units="",
        fom_type=FomType.INFO,
        contexts=["maxtext_node"],
    )
    figure_of_merit(
        "Runtime",
        fom_regex=_HOST + r"CHS_MAXTEXT_RUNTIME (?P<runtime>.+)$",
        group_name="runtime",
        units="",
        fom_type=FomType.INFO,
        contexts=["maxtext_node"],
    )
