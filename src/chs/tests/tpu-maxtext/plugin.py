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


"""MaxText training slow-TPU check."""

from chs.testkit import SlicePlugin


class Plugin(SlicePlugin):
    """Trains small MaxText models on each TPU host, one after another.

    A host fails when at least two models train much slower than on a healthy
    host. Each host runs on its own, so the test never needs the whole slice.
    """

    name = "tpu-maxtext"
    category = "Compute"
    description = "MaxText training slow-TPU check"
    long_description = (
        "Trains a few small open-source MaxText language models on every "
        "TPU host and compares each model's training step time with that of "
        "a healthy host. A host fails when at least two models train much "
        "slower."
    )
    application = "tpu-maxtext"
    default_workloads = ("train",)
    workload_in_experiment_name = False
