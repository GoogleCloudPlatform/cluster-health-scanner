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

"""Sustained compute load on the TPU."""

from chs.testkit import SlicePlugin


class Plugin(SlicePlugin):
    name = "tpu-compute-stress"
    category = "Compute"
    description = (
        "Maximum matrix multiplication stress test for TPU compute cores"
    )
    long_description = (
        "Maximizes the TPU's core math engines with intense, sustained matrix "
        "multiplications, then drives the low-precision (FP8/INT8) and vector "
        "units, comparing every chip's results to verify system-level "
        "computational stability and expose any silent data corruption."
    )
    application = "tpu-compute-stress"
    default_workloads = ("stress",)
    workload_in_experiment_name = False
