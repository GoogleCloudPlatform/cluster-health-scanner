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

from chs.core.plugin_base import TestPlugin
from .extractor import TpuCollectivesExtractor
from .renderer import TpuCollectivesRenderer


class TpuCollectivesPlugin(
    TpuCollectivesRenderer, TpuCollectivesExtractor, TestPlugin
):
    def get_fom_aliases(self) -> dict[str, str]:
        return {"peak_bandwidth": "Peak Bandwidth (median)"}

    def get_report_metric(self) -> str | None:
        return "Peak Bandwidth (median)"


__chs_plugin__ = {
    "test_name": "tpu-collectives",
    "plugin": TpuCollectivesPlugin,
}
