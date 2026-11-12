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

import dataclasses

from rich.console import Group
from rich.text import Text

from chs.core.default_plugin.renderer import DefaultRenderer
from chs.core.plugin_base import ColumnDef, PluginDetailReport, TableDataModel
from chs.core.utils.rendering import format_val
from chs.core.utils.validation_analyzer import parse_status
from chs.protos import bill_of_health_pb2 as pb
from chs.utils import create_styled_table

from .extractor import BANDWIDTH_KEY, PEAK_BANDWIDTH_KEY, SHARD_SIZE_KEY


@dataclasses.dataclass
class HostBandwidth:
    """The DCN bandwidth of one host for each matrix dimension."""

    node: str
    node_pool: str = ""
    bandwidth_by_matrix_dim: dict[int, float] = dataclasses.field(
        default_factory=dict
    )
    peak_verdict: str = ""


def _size_label(size_mib: float) -> str:
    if size_mib >= 1024 and size_mib % 1024 == 0:
        return f"{size_mib / 1024:g} GiB"
    return f"{size_mib:g} MiB"


class TpuDcnCollectivesRenderer(DefaultRenderer):
    """Renders the DCN bandwidth of every host, slowest hosts first."""

    def get_detail_data(
        self, test_results: list[pb.TestResult]
    ) -> PluginDetailReport | None:
        hosts, size_labels = self._collect_host_bandwidths(test_results)
        if not hosts:
            return None

        matrix_dims = sorted(
            {dim for host in hosts for dim in host.bandwidth_by_matrix_dim}
        )
        sizes = " / ".join(
            size_labels.get(dim, f"dim {dim}") for dim in matrix_dims
        )
        headers = [
            ColumnDef("node", "Node"),
            ColumnDef("node_pool", "Node pool"),
            ColumnDef(
                "bandwidth",
                f"Bandwidth, {sizes} per device (Gbps)",
                align="right",
            ),
        ]
        has_verdicts = any(host.peak_verdict for host in hosts)
        if has_verdicts:
            headers.append(ColumnDef("peak_verdict", "Peak vs. Threshold"))

        rows = []
        for host in sorted(
            hosts,
            key=lambda h: (max(h.bandwidth_by_matrix_dim.values()), h.node),
        ):
            row = {
                "node": host.node,
                "node_pool": host.node_pool,
                "bandwidth": " / ".join(
                    format_val(host.bandwidth_by_matrix_dim.get(dim))
                    for dim in matrix_dims
                ),
            }
            if has_verdicts:
                row["peak_verdict"] = host.peak_verdict or "N/A"
            rows.append(row)

        test_level = test_results[0].test_level
        return PluginDetailReport(
            test_name=test_results[0].test_name,
            test_level=test_level,
            tables=[
                TableDataModel(
                    title=(
                        f"TPU DCN Collectives ({test_level}) Bandwidth per Host"
                    ),
                    headers=headers,
                    rows=rows,
                )
            ],
        )

    def render_detail(self, test_results: list[pb.TestResult]) -> Group | Text:
        report = self.get_detail_data(test_results)
        if not report:
            return Text("No detailed metrics available.", style="yellow")

        table_data = report.tables[0]
        table = create_styled_table(expand=False)
        for column in table_data.headers:
            table.add_column(column.label, justify=column.align)
        for row in table_data.rows:
            table.add_row(*(row[column.key] for column in table_data.headers))

        elements = [Text(f"\n{table_data.title}", style="bold cyan"), table]
        validation = self.render_validation_results(test_results)
        if validation:
            elements.append(validation)
        return Group(*elements)

    @staticmethod
    def _collect_host_bandwidths(
        test_results: list[pb.TestResult],
    ) -> tuple[list[HostBandwidth], dict[int, str]]:
        """Returns the hosts with a bandwidth and the label of each size."""
        hosts: dict[str, HostBandwidth] = {}
        size_labels: dict[int, str] = {}
        for result in test_results:
            for metric in result.metrics:
                fields = metric.metadata.fields
                if "node" not in fields or "matrix_dim" not in fields:
                    continue
                node = fields["node"].string_value
                host = hosts.setdefault(node, HostBandwidth(node))
                if "node_pool" in fields:
                    host.node_pool = fields["node_pool"].string_value
                matrix_dim = int(fields["matrix_dim"].string_value)
                value = metric.value.number_value
                if metric.key == BANDWIDTH_KEY:
                    host.bandwidth_by_matrix_dim[matrix_dim] = value
                elif metric.key == SHARD_SIZE_KEY:
                    size_labels[matrix_dim] = _size_label(value)
                elif (
                    metric.key == PEAK_BANDWIDTH_KEY
                    and metric.validation_criteria.name
                ):
                    host.peak_verdict = parse_status(
                        metric.validation_criteria
                    )[0]
        hosts_with_bandwidth = [
            host for host in hosts.values() if host.bandwidth_by_matrix_dim
        ]
        return hosts_with_bandwidth, size_labels
