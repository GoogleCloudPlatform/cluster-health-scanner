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

"""Checks the tpu-dcn-collectives results in the Bill of Health."""

import json
import logging
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from rich.console import Console

from chs.boh_generator import BOHGenerator
from chs.core.plugin_manager import PluginManager
from chs.pdf_generator import PdfReportGenerator, builder, metrics
from chs.protos import bill_of_health_pb2 as pb

_BANDWIDTHS_BY_HOST = {
    "node-a1": ("pool-a", 153.5, 163.3),
    "node-a2": ("pool-a", 143.5, 146.7),
    "node-b1": ("pool-b", 153.4, 163.5),
    "node-b2": ("pool-b", 144.1, 146.6),
}
# A run whose input sweeps two sizes. The shipped inputs run one per platform.
_SHARD_SIZES_MIB = {524288: 1024.0, 1048576: 2048.0}


def _dcn_experiment(
    shard_sizes_mib: dict = _SHARD_SIZES_MIB, num_slices: int = 2
) -> dict:
    contexts = []
    for node, (pool, *bandwidths) in _BANDWIDTHS_BY_HOST.items():
        for (matrix_dim, shard_mib), bandwidth in zip(
            shard_sizes_mib.items(), bandwidths
        ):
            # TPUMS counts 2 * S * (R - 1) / R all-reduce bytes per device.
            transfer_mib = 2 * shard_mib * (num_slices - 1) / num_slices
            contexts.append(
                {
                    "name": f"{node},{pool},{matrix_dim}",
                    "foms": [
                        {
                            "name": "Bandwidth per host (median)",
                            "value": bandwidth,
                            "units": "Gbps",
                        },
                        {
                            "name": "Shard Size per Device",
                            "value": shard_mib,
                            "units": "MiB",
                        },
                        {
                            "name": "Transfer Size per Device",
                            "value": transfer_mib,
                            "units": "MiB",
                        },
                        {
                            "name": "Time Taken (median)",
                            "value": 500.0,
                            "units": "ms",
                        },
                    ],
                }
            )
    return {
        "experiment_name": "chs-run-tpu-dcn-collectives-dcn_all_reduce",
        "application_name": "tpu-dcn-collectives",
        "workload_name": "dcn_all_reduce",
        "RAMBLE_VARIABLES": {
            "chs_test_name": "tpu-dcn-collectives",
            "machine_type": "tpu7x-standard-4t",
        },
        "RAMBLE_RAW_VARIABLES": {"nodes": list(_BANDWIDTHS_BY_HOST)},
        "CONTEXTS": contexts,
    }


class _DcnBillOfHealthTestCase(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.dir = tempfile.mkdtemp(prefix="chs-dcn-report-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        patcher = mock.patch("chs.boh_generator.ChsAppData")
        patcher.start().return_value.get_run.return_value = {}
        self.addCleanup(patcher.stop)
        self.plugin = PluginManager().get_plugin("tpu-dcn-collectives")

    def generate(
        self,
        thresholds: dict | None = None,
        shard_sizes_mib: dict = _SHARD_SIZES_MIB,
        num_slices: int = 2,
    ) -> pb.BillOfHealth:
        results_path = os.path.join(self.dir, "results.json")
        experiment = _dcn_experiment(shard_sizes_mib, num_slices)
        with open(results_path, "w") as f:
            json.dump({"experiments": [experiment]}, f)
        thresholds_path = os.path.join(self.dir, "thresholds.yaml")
        with open(thresholds_path, "w") as f:
            json.dump(thresholds or {}, f)
        return BOHGenerator(
            results_path, thresholds_path=thresholds_path
        ).generate()


class TpuDcnCollectivesReportTest(_DcnBillOfHealthTestCase):
    def test_each_host_gets_a_result_with_its_peak_bandwidth(self):
        report = self.generate()

        peaks = {
            result.target_resources[0].node_name: [
                m.value.number_value
                for m in result.metrics
                if m.key == "Peak Bandwidth per host (median)"
            ]
            for result in report.test_results
        }
        self.assertEqual(
            peaks,
            {
                "node-a1": [163.3],
                "node-a2": [146.7],
                "node-b1": [163.5],
                "node-b2": [146.6],
            },
        )
        self.assertEqual(
            {result.result_status for result in report.test_results},
            {pb.RESULT_STATUS_UNKNOWN},
        )

    def test_the_detail_table_lists_hosts_slowest_first(self):
        report = self.generate()

        detail = self.plugin.get_detail_data(list(report.test_results))

        table = detail.tables[0]
        self.assertEqual(
            table.title,
            "TPU DCN Collectives (dcn_all_reduce) Bandwidth per Host",
        )
        self.assertEqual(
            [column.label for column in table.headers],
            ["Node", "Node pool", "Bandwidth, 1 GiB / 2 GiB per device (Gbps)"],
        )
        self.assertEqual(
            table.rows,
            [
                {
                    "node": "node-b2",
                    "node_pool": "pool-b",
                    "bandwidth": "144.10 / 146.60",
                },
                {
                    "node": "node-a2",
                    "node_pool": "pool-a",
                    "bandwidth": "143.50 / 146.70",
                },
                {
                    "node": "node-a1",
                    "node_pool": "pool-a",
                    "bandwidth": "153.50 / 163.30",
                },
                {
                    "node": "node-b1",
                    "node_pool": "pool-b",
                    "bandwidth": "153.40 / 163.50",
                },
            ],
        )

    def test_one_size_is_labelled_with_its_shard_not_its_transfer_size(self):
        # 10 slices: each device sends 1.8x its 1 GiB shard (1843.2 MiB).
        report = self.generate(shard_sizes_mib={524288: 1024.0}, num_slices=10)

        detail = self.plugin.get_detail_data(list(report.test_results))

        table = detail.tables[0]
        self.assertEqual(
            [column.label for column in table.headers],
            ["Node", "Node pool", "Bandwidth, 1 GiB per device (Gbps)"],
        )
        self.assertEqual(
            [(row["node"], row["bandwidth"]) for row in table.rows],
            [
                ("node-a2", "143.50"),
                ("node-b2", "144.10"),
                ("node-b1", "153.40"),
                ("node-a1", "153.50"),
            ],
        )

    def test_the_peak_bandwidth_is_checked_against_its_threshold(self):
        report = self.generate(
            {
                "default": {
                    "tpu-dcn-collectives": {
                        "type": "min",
                        "thresholds": {"peak_bandwidth": 159},
                    }
                }
            }
        )

        detail = self.plugin.get_detail_data(list(report.test_results))

        table = detail.tables[0]
        self.assertEqual(table.headers[-1].label, "Peak vs. Threshold")
        self.assertEqual(
            {row["node"]: row["peak_verdict"] for row in table.rows},
            {
                "node-a1": "MET",
                "node-a2": "NOT MET",
                "node-b1": "MET",
                "node-b2": "NOT MET",
            },
        )

    def test_the_terminal_report_shows_the_detail_table(self):
        report = self.generate()

        console = Console(width=200)
        with console.capture() as capture:
            console.print(self.plugin.render_detail(list(report.test_results)))

        output = capture.get()
        self.assertIn("Bandwidth, 1 GiB / 2 GiB per device (Gbps)", output)
        self.assertIn("pool-b", output)
        self.assertIn("144.10 / 146.60", output)

    def test_results_without_a_bandwidth_have_no_detail_table(self):
        result = pb.TestResult(
            test_name="tpu-dcn-collectives", test_level="dcn_all_reduce"
        )

        self.assertIsNone(self.plugin.get_detail_data([result]))

    def test_the_bandwidths_are_in_gbps(self):
        self.assertEqual(
            self.plugin.get_metric_units(),
            {
                "Bandwidth per host (median)": "Gbps",
                "Peak Bandwidth per host (median)": "Gbps",
            },
        )


class TpuDcnCollectivesPdfTest(_DcnBillOfHealthTestCase):
    """The tpu-dcn-collectives results in the PDF Bill of Health."""

    _THRESHOLDS = {
        "default": {
            "tpu-dcn-collectives": {
                "type": "min",
                "thresholds": {"peak_bandwidth": 159},
            }
        }
    }

    def pdf_section(self, report: pb.BillOfHealth):
        pdf = builder.build_report(report, {}, [])
        (test,) = pdf.tests
        (section,) = pdf.sections
        return test, section

    def test_each_host_shows_its_peak_bandwidth_without_thresholds(self):
        test, section = self.pdf_section(self.generate())

        self.assertEqual((test.scope, test.thresholds), ("Multi-Slice", []))
        self.assertEqual(
            section.columns, ["tpu-dcn-collectives (dcn_all_reduce) (Gbps)"]
        )
        self.assertEqual(
            {row.name: [p.text for p in row.cells[0]] for row in section.hosts},
            {
                "node-a1": ["163.30"],
                "node-a2": ["146.70"],
                "node-b1": ["163.50"],
                "node-b2": ["146.60"],
            },
        )
        # Healthy, as "EXECUTED (No thresholds set)" is in the HTML report.
        self.assertEqual(
            {row.status for row in section.hosts}, {metrics.HEALTHY}
        )
        self.assertEqual(section.charts, [])

    def test_a_threshold_gives_each_host_a_verdict_and_a_chart(self):
        _, section = self.pdf_section(self.generate(self._THRESHOLDS))

        self.assertEqual(
            {
                row.name: [(p.text, p.degraded) for p in row.cells[0]]
                for row in section.hosts
            },
            {
                "node-a1": [("163.30", False)],
                "node-a2": [("146.70", True)],
                "node-b1": [("163.50", False)],
                "node-b2": [("146.60", True)],
            },
        )
        # CHS lowers numeric thresholds by 5% at runtime: 159 -> 151.
        self.assertEqual([chart.threshold for chart in section.charts], [151])

    def test_the_pdf_file_lists_the_bandwidths(self):
        path = os.path.join(self.dir, "bill_of_health.pdf")

        PdfReportGenerator().save_pdf(self.generate(), path)

        with open(path, "rb") as f:
            self.assertTrue(f.read().startswith(b"%PDF-1.4"))
        if shutil.which("pdftotext"):
            text = subprocess.run(
                ["pdftotext", path, "-"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            for expected in ("Multi-Slice", "(Gbps)", "146.60", "163.50"):
                self.assertIn(expected, text)


if __name__ == "__main__":
    unittest.main()
