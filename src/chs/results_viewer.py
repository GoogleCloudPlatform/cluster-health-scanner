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

"""Module for displaying Bill of Health results in the terminal."""

import logging
import os
from google.protobuf import text_format, json_format
from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel

from chs.protos import bill_of_health_pb2 as pb
from chs.core import report_data
from chs.core.plugin_manager import PluginManager
from chs import exceptions as ex
from chs.core.utils import rendering
from chs.utils import lifecycle
from chs.utils.topology import load_topology
from chs.core.summary_aggregator import (
    RunSummaryData,
    aggregate_boh_summary,
    filter_test_results,
)

logger = logging.getLogger(__name__)


class ResultsViewer:
    """Renders Bill of Health results using Rich formatting via Plugins."""

    def __init__(
        self,
        boh_path: str | os.PathLike[str],
        boh_html_uri: str | None = None,
        boh_json_uri: str | None = None,
        boh_pdf_uri: str | None = None,
    ):
        """Initializes the viewer with the path to the Bill of Health JSON.

        Args:
          boh_path: Local path of the Bill of Health JSON to render.
          boh_html_uri: Display location of the interactive HTML report.
          boh_json_uri: Display location of the Bill of Health JSON.
          boh_pdf_uri: Display location of the PDF Bill of Health.
        """
        self.boh_path = boh_path
        self.boh_html_uri = boh_html_uri
        self.boh_json_uri = boh_json_uri
        self.boh_pdf_uri = boh_pdf_uri
        self.console = Console()
        self.boh = pb.BillOfHealth()
        self.plugin_manager = PluginManager()

        workspace_dir = os.path.dirname(self.boh_path)
        self.topology = load_topology(workspace_dir, warn_on_error=True)

        try:
            with open(self.boh_path, "r") as f:
                content = f.read()
            try:
                json_format.Parse(content, self.boh, ignore_unknown_fields=True)
            except json_format.ParseError:
                # Fallback to TextProto (in case it was written as such)
                text_format.Parse(content, self.boh)

        except FileNotFoundError as e:
            logger.error(
                "The Bill of Health results file could not "
                "be found at '%s'. Ensure "
                "the diagnostics run completed successfully. Error: %s",
                self.boh_path,
                e,
            )
            raise ex.BillOfHealthNotFoundException(
                f"Bill of Health file not found at {self.boh_path}: {e}"
            ) from e
        except Exception as e:
            logger.error(
                "Failed to parse the Bill of Health results "
                "file at '%s'. Error: %s",
                self.boh_path,
                e,
            )
            raise ex.BillOfHealthLoadException(
                f"Error parsing Bill of Health from {self.boh_path}: {e}"
            ) from e

    def _filter_results(
        self, tests: list[str] | None = None, resources: list[str] | None = None
    ) -> list[pb.TestResult]:
        return filter_test_results(self.boh, tests, resources)

    def _aggregate_summary_data(
        self,
    ) -> RunSummaryData | None:
        """Extracts and normalizes data into a structured format."""
        return aggregate_boh_summary(
            boh=self.boh,
            boh_path=self.boh_path,
            plugin_manager=self.plugin_manager,
        )

    def show_summary_and_details(
        self,
    ) -> None:
        summary_data = self._aggregate_summary_data()
        if not summary_data:
            return

        if summary_data.run_id == "" and not summary_data.test_summaries:
            self.console.print(
                Panel(
                    "[yellow]No matching results found.[/yellow]",
                    title="Info",
                    border_style="yellow",
                )
            )
            return

        self.console.print(f"Run ID: {summary_data.run_id}")
        self.console.print(f"Submission Time: {summary_data.submission_time}")
        nodes_line = f"Nodes under test: {summary_data.total_nodes} nodes"
        skipped = summary_data.skipped_nodes
        if isinstance(skipped, int) and skipped > 0:
            tested = summary_data.total_nodes - skipped
            nodes_line += f" ({tested} tested, {skipped} skipped)"
        self.console.print(nodes_line)

        locations = (
            ("Check the interactive health report in", self.boh_html_uri),
            ("Bill of Health (JSON):", self.boh_json_uri),
            ("Bill of Health (PDF):", self.boh_pdf_uri),
        )
        for label, location in locations:
            if location:
                # soft_wrap keeps long paths on one logical line so they stay
                # copyable and clickable instead of being split by a newline.
                self.console.print(
                    f"{label}\n[cyan]{rendering.format_location(location)}"
                    "[/cyan]",
                    soft_wrap=True,
                )

    def _matching_skipped_lines(
        self,
        tests: list[str] | None = None,
        resources: list[str] | None = None,
    ) -> list[str]:
        """Returns formatted SKIPPED lines matching the given filters."""
        seen: dict[str, str] = {}
        for tr in self.boh.test_results:
            if tr.result_status != pb.RESULT_STATUS_SKIPPED:
                continue
            if tests and tr.test_name not in tests:
                continue
            pool = (
                tr.metadata.fields["nodepool"].string_value
                if "nodepool" in tr.metadata.fields
                else ""
            )
            for entity, detail in report_data.skipped_entities_of(tr):
                if resources and not any(
                    r in entity or (pool and r in pool) for r in resources
                ):
                    continue
                seen.setdefault(entity, detail)
        return [
            f"[yellow]SKIPPED[/yellow] • {escape_markup(entity)}"
            + (f" ({escape_markup(detail)})" if detail else "")
            for entity, detail in seen.items()
        ]

    def show_details(
        self, tests: list[str] | None = None, resources: list[str] | None = None
    ) -> None:
        """Displays detailed views for specific tests or resources.

        Uses dedicated plugins for rendering details.
        """
        if not self.boh.report_id:
            return

        filtered_results = self._filter_results(tests, resources)
        skipped_lines = self._matching_skipped_lines(tests, resources)

        if not filtered_results and not skipped_lines:
            self.console.print(
                Panel(
                    "[yellow]No matching results found.[/yellow]",
                    title="Info",
                    border_style="yellow",
                )
            )
            return

        for line in skipped_lines:
            self.console.print(line, soft_wrap=True)

        grouped_results = {}
        for result in filtered_results:
            canonical_name = self.plugin_manager.resolve_test_name(
                result.test_name
            )
            key = (canonical_name, result.test_level)
            if key not in grouped_results:
                grouped_results[key] = []
            grouped_results[key].append(result)

        for (canonical_name, test_level), results in grouped_results.items():
            plugin = self.plugin_manager.get_plugin(canonical_name)
            if hasattr(plugin, "set_topology"):
                plugin.set_topology(self.topology)
            valid_results = []
            for res in results:
                if (
                    res.result_status
                    in lifecycle.TIME_EXCEEDED_PB_STATUSES.values()
                ):
                    nodes_str = rendering.format_nodes(res.target_resources)
                    status_name = pb.ResultStatus.Name(res.result_status)
                    status_clean = status_name.replace("RESULT_STATUS_", "")
                    self.console.print(
                        f"[bold red]{status_clean}[/bold red] • "
                        f"{res.test_name} ({res.test_level}) on {nodes_str}"
                    )
                else:
                    valid_results.append(res)

            if not valid_results:
                self.console.print()
                continue

            detail = plugin.render_detail(valid_results)

            if detail is not None:
                self.console.print(detail)
                self.console.print()
