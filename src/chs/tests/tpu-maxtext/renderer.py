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

"""Report tables for tpu-maxtext: one row per model, one per host verdict."""

from rich.console import Group
from rich.text import Text

from chs.core.default_plugin.renderer import DefaultRenderer
from chs.core.plugin_base import ColumnDef, PluginDetailReport, TableDataModel
from chs.core.utils.rendering import format_val, is_event_metric
from chs.protos import bill_of_health_pb2 as pb
from chs.tests.tpu_maxtext.extractor import TpuMaxtextExtractor
from chs.utils import create_styled_table

MODEL_COLUMNS = {
    "Training Run": "run",
    "Steps": "steps",
    "Step Time": "step_time",
    "Baseline Step Time": "baseline",
    "Slower Than Baseline": "slower",
    "Model Status": "status",
}
NODE_COLUMNS = {
    "Verdict": "verdict",
    "Symptom": "symptom",
    "Slow Models": "slow_models",
    "Diagnosis": "diagnosis",
    "Runtime": "runtime",
}
NOT_JUDGED = "ERROR (not judged)"
NUMBER_FORMATS = {
    "Steps": "{:.0f}",
    "Slow Models": "{:.0f}",
    "Step Time": "{:.4f}",
    "Baseline Step Time": "{:.4f}",
    "Slower Than Baseline": "{:.1f}",
}


def _value(metric: pb.Metric) -> str:
    if metric.value.HasField("number_value"):
        number_format = NUMBER_FORMATS.get(metric.key)
        if number_format:
            return number_format.format(metric.value.number_value)
        return format_val(metric.value.number_value)
    if metric.value.HasField("bool_value"):
        return str(metric.value.bool_value)
    return metric.value.string_value


def _meta(metric: pb.Metric, key: str) -> str:
    fields = metric.metadata.fields
    if key in fields:
        return fields[key].string_value
    context = fields["context"].string_value if "context" in fields else ""
    return TpuMaxtextExtractor.parse_context_metadata(context).get(key, "")


class TpuMaxtextRenderer(DefaultRenderer):
    """Renders each model's results and each host's verdict."""

    def get_column_schema(self) -> list[ColumnDef]:
        return [
            ColumnDef("node", "Node"),
            ColumnDef("model", "Model"),
            ColumnDef("run", "Training Run"),
            ColumnDef("steps", "Steps", align="right"),
            ColumnDef("step_time", "Step Time (s)", align="right"),
            ColumnDef("baseline", "Baseline (s)", align="right"),
            ColumnDef("slower", "Slower (%)", align="right"),
            ColumnDef("status", "Status"),
        ]

    def get_node_column_schema(self) -> list[ColumnDef]:
        return [
            ColumnDef("node", "Node"),
            ColumnDef("verdict", "Verdict"),
            ColumnDef("symptom", "Symptom"),
            ColumnDef("slow_models", "Slow Models", align="right"),
            ColumnDef("diagnosis", "Diagnosis"),
            ColumnDef("runtime", "MaxText Runtime"),
        ]

    def get_detail_data(
        self, test_results: list[pb.TestResult]
    ) -> PluginDetailReport | None:
        if not test_results:
            return None
        models: dict[tuple[str, str], dict[str, str]] = {}
        nodes: dict[str, dict[str, str]] = {}
        for res in test_results:
            for target in res.target_resources:
                if target.node_name:
                    nodes.setdefault(
                        target.node_name, {"node": target.node_name}
                    )
            for m in res.metrics:
                if is_event_metric(m):
                    continue
                node = _meta(m, "node") or "N/A"
                if m.key in MODEL_COLUMNS:
                    model = _meta(m, "model") or "N/A"
                    row = models.setdefault(
                        (node, model), {"node": node, "model": model}
                    )
                    row[MODEL_COLUMNS[m.key]] = _value(m)
                elif m.key in NODE_COLUMNS:
                    row = nodes.setdefault(node, {"node": node})
                    row[NODE_COLUMNS[m.key]] = _value(m)
        for row in nodes.values():
            row.setdefault("verdict", NOT_JUDGED)
        model_headers = self.get_column_schema()
        node_headers = self.get_node_column_schema()
        model_rows = [
            {c.key: row.get(c.key, "-") for c in model_headers}
            for _, row in sorted(models.items())
        ]
        node_rows = [
            {c.key: row.get(c.key, "-") for c in node_headers}
            for _, row in sorted(nodes.items())
        ]
        return PluginDetailReport(
            test_name=test_results[0].test_name,
            test_level=test_results[0].test_level,
            tables=[
                TableDataModel(
                    title="Verdict per Host",
                    headers=node_headers,
                    rows=node_rows,
                ),
                TableDataModel(
                    title="MaxText Models",
                    headers=model_headers,
                    rows=model_rows,
                ),
            ],
        )

    def get_pdf_tables(
        self, test_results: list[pb.TestResult]
    ) -> list[TableDataModel]:
        report = self.get_detail_data(test_results)
        return list(report.tables) if report else []

    def render_detail(self, test_results: list[pb.TestResult]) -> Group | Text:
        report = self.get_detail_data(test_results)
        if not report or not report.tables:
            return Text("No detailed metrics available.", style="yellow")
        elements = []
        for table_data in report.tables:
            table = create_styled_table(expand=False)
            for column in table_data.headers:
                justify = "right" if column.align == "right" else "left"
                table.add_column(column.label, justify=justify)
            for row in table_data.rows:
                table.add_row(*(str(row[c.key]) for c in table_data.headers))
            elements += [
                Text(f"\n{table_data.title}", style="bold underline cyan"),
                table,
            ]
        val_table = self.render_validation_results(test_results)
        if val_table:
            elements.append(val_table)
        return Group(*elements)
