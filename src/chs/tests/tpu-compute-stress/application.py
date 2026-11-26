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

import os
import inspect
import base64
from ramble.appkit import *

_APP_DIR = os.path.dirname(
    os.path.abspath(inspect.getfile(inspect.currentframe()))
)

with open(os.path.join(_APP_DIR, "tpu_compute_stress.py"), "r") as f:
    _COMPUTE_STRESS_SCRIPT = f.read().strip()

_B64_SCRIPT = base64.b64encode(_COMPUTE_STRESS_SCRIPT.encode("utf-8")).decode(
    "utf-8"
)


class TpuComputeStress(ExecutableApplication):
    """An application to run the check tpu compute using matrix multiplication."""

    name = "tpu-compute-stress"
    tags("stress", "tpu", "compute")

    variable(
        "max_p_state",
        default="7",
        description="Highest libtpu DVFS P-state the chip supports",
    )
    variable(
        "tpu_run_wrapper",
        default="",
        description="Wrapper command for running TPU benchmarks (e.g. srun on Slurm)",
    )

    executable(
        "execute",
        template=[
            f"sh -c \"echo '{_B64_SCRIPT}' | base64 -d > tpu_compute_stress.py\"",
            'LIBTPU_INIT_ARGS="$\\{LIBTPU_INIT_ARGS:-\\} --xla_tpu_dvfs_p_state={max_p_state}" CHS_EXPERIMENTAL={chs_experimental} {tpu_run_wrapper} $\\{CHS_PYTHON:-python3\\} tpu_compute_stress.py',
        ],
        use_mpi=False,
    )

    workload("stress", executables=["execute"])

    figure_of_merit_context(
        "node",
        regex=r"(?i).*NODE:(?P<node>[\w.-]+) EVENT:MEASURE_END.*",
        output_format="{node}",
    )

    figure_of_merit(
        "Performance",
        fom_regex=r"(?i).*NODE:.* EVENT:MEASURE_END DURATION:.*s TFLOPs: (?P<performance>[0-9.]+)",
        group_name="performance",
        units="TFLOPS",
        contexts=["node"],
    )
