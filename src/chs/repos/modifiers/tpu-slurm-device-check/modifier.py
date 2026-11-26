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

import base64
import inspect
import os

from ramble.modkit import *

_MODIFIER_DIR = os.path.dirname(
    os.path.abspath(inspect.getfile(inspect.currentframe()))
)


def _b64_script(name: str) -> str:
    with open(os.path.join(_MODIFIER_DIR, name), "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


_B64_SCRIPT = _b64_script("tpu_device_check.sh")
_B64_SRUN_SCRIPT = _b64_script("tpu_srun_ordered.sh")


class TpuSlurmDeviceCheck(BasicModifier):
    """Writes the TPU device check that tpu_run_wrapper runs on Slurm.

    Each task of the test's srun step runs the check before the test, so a
    host with missing or unusable VFIO devices fails the step with a
    CHS-PREFLIGHT FAILED line in the experiment log.
    """

    name = "tpu-slurm-device-check"

    tags("tpu", "slurm")

    maintainers("sarthakag")

    mode("standard", description="Check TPU devices before the test")
    default_mode("standard")

    modifier_variable(
        "tpu_vfio_devices_per_node",
        default="{tpu_chips_per_node}*{cores_per_chip}",
        description="VFIO devices a TPU host exposes",
        modes=["standard"],
    )

    register_builtin("tpu_device_check", injection_method="prepend")

    def tpu_device_check(self):
        return [
            "unset CHS_PYTHON PYTHONHOME PYTHONPATH",
            f"echo '{_B64_SCRIPT}' | base64 -d > chs_tpu_device_check.sh",
            f"echo '{_B64_SRUN_SCRIPT}' | base64 -d > chs_tpu_srun.sh",
        ]
