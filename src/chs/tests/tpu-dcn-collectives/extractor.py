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

from typing import Any

from chs.core.default_plugin.extractor import DefaultExtractor
from chs.protos import bill_of_health_pb2 as pb

BANDWIDTH_KEY = "Bandwidth per host (median)"
PEAK_BANDWIDTH_KEY = "Peak Bandwidth per host (median)"
SHARD_SIZE_KEY = "Shard Size per Device"


class TpuDcnCollectivesExtractor(DefaultExtractor):
    """Reads the node pool and DCN bandwidth of every host."""

    def parse_context_metadata(self, ctx_name: str) -> dict[str, Any]:
        parts = ctx_name.split(",")
        if len(parts) != 3:
            return {"context": ctx_name}
        node, node_pool, matrix_dim = parts
        return {
            "context": ctx_name,
            "node": node,
            "node_pool": node_pool,
            "matrix_dim": matrix_dim,
        }

    def post_process_test_result(self, test_result: pb.TestResult) -> None:
        """Adds each host's highest bandwidth across the transfer sizes."""
        peak_by_node: dict[str, pb.Metric] = {}
        for metric in test_result.metrics:
            fields = metric.metadata.fields
            if metric.key != BANDWIDTH_KEY or "node" not in fields:
                continue
            node = fields["node"].string_value
            peak = peak_by_node.get(node)
            if (
                peak is None
                or metric.value.number_value > peak.value.number_value
            ):
                peak_by_node[node] = metric

        peaks = []
        for node in sorted(peak_by_node):
            peak = pb.Metric()
            peak.CopyFrom(peak_by_node[node])
            peak.key = PEAK_BANDWIDTH_KEY
            peaks.append(peak)
        test_result.metrics.extend(peaks)
