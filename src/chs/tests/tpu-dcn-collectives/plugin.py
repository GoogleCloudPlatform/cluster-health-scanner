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

"""TPU collective bandwidth check across slices over the data center network."""

from chs.testkit import MultiSlicePlugin


class Plugin(MultiSlicePlugin):
    name = "tpu-dcn-collectives"
    category = "Network & Collectives"
    description = "Cross-slice DCN collectives testing"
    long_description = (
        "Times collectives that run between TPU slices over the data center "
        "network (DCN) to measure the per-host bandwidth of each slice's "
        "network path."
    )
    application = "tpu-dcn-collectives"
    default_workloads = ("dcn_all_reduce",)
    benchmark_config = "dcn_all_reduce.yaml"
