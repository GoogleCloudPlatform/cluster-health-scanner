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

"""Unit tests for the Bill of Health Generator."""

import datetime
import json
import logging
import os
import tempfile
import unittest
from unittest import mock

import chs.boh_generator
from chs.boh_generator import BOHGenerator
from chs.core.default_plugin import DefaultPlugin
from chs.core.plugin_base import (
    ColumnDef,
    PluginDetailReport,
    TableDataModel,
)
from chs.protos import bill_of_health_pb2 as pb
from google.protobuf.timestamp_pb2 import Timestamp


class TestBOHGenerator(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.maxDiff = None
        self.test_dir = tempfile.TemporaryDirectory()
        self.test_json_path = os.path.join(self.test_dir.name, "results.json")

    def tearDown(self):
        self.test_dir.cleanup()
        logging.disable(logging.NOTSET)

    def _write_json(self, data):
        with open(self.test_json_path, "w") as f:
            json.dump(data, f)

    def test_init(self):
        """Test initialization."""
        generator = BOHGenerator(self.test_json_path)
        self.assertEqual(generator.file_path, self.test_json_path)
        self.assertIsInstance(generator.report, pb.BillOfHealth)

    def test_get_timestamp(self):
        """Test timestamp generation."""
        generator = BOHGenerator(self.test_json_path)
        ts = generator._get_timestamp()
        self.assertIsInstance(ts, Timestamp)
        now = datetime.datetime.now(datetime.timezone.utc)
        proto_time = ts.ToDatetime().replace(tzinfo=datetime.timezone.utc)
        self.assertLess(abs((now - proto_time).total_seconds()), 60)

    def test_plugin_base_data_contracts(self):
        """Test default plugin base data contracts."""
        col = ColumnDef("key1", "Label 1", align="center")
        self.assertEqual(col.key, "key1")
        self.assertEqual(col.align, "center")

        table = TableDataModel(
            title="Test", headers=[col], rows=[{"key1": "val"}]
        )
        self.assertEqual(table.title, "Test")

        report = PluginDetailReport(
            test_name="t1", test_level="l1", tables=[table]
        )
        self.assertEqual(report.test_name, "t1")

        plugin = DefaultPlugin(test_name="t1")
        self.assertEqual(
            plugin.parse_context_metadata("foo"), {"context": "foo"}
        )
        self.assertEqual(len(plugin.get_column_schema()), 3)
        self.assertIsNone(plugin.get_detail_data([]))

    def test_parse_foms_various_inputs(self):
        """Test parsing of various FOM inputs."""
        generator = BOHGenerator(self.test_json_path)

        foms = [
            {"name": "is_true", "value": "true"},
            {"name": "is_false", "value": "false"},
            {"name": "is_TRUE", "value": "TRUE"},
            {"name": "is_success", "value": "Success"},
            {"name": "is_fail", "value": "Failed"},
            {"name": "is_failure", "value": "Failure"},
            {"name": "is_number", "value": "123.45"},
            {"name": "is_string", "value": "some_string"},
            {"name": "with_unit", "value": "100", "units": "GB/s"},
        ]

        metrics = generator._parse_foms(foms)

        self.assertEqual(len(metrics), 9)

        self.assertTrue(metrics[0].value.bool_value)
        self.assertFalse(metrics[1].value.bool_value)
        self.assertTrue(metrics[2].value.bool_value)
        self.assertEqual(metrics[3].value.string_value, "Success")
        self.assertEqual(metrics[4].value.string_value, "Failed")
        self.assertEqual(metrics[5].value.string_value, "Failure")
        self.assertEqual(metrics[6].value.number_value, 123.45)
        self.assertEqual(metrics[7].value.string_value, "some_string")
        self.assertEqual(metrics[8].value.number_value, 100.0)
        self.assertEqual(metrics[8].unit, "GB/s")

    def test_generate_basic(self):
        """Test basic report generation with minimal data."""
        data = {"workspace_name": "test_hash", "experiments": []}
        self._write_json(data)

        generator = BOHGenerator(self.test_json_path)
        report = generator.generate()

        self.assertEqual(report.report_id, "test_hash")
        self.assertTrue(report.chs_version)
        self.assertEqual(report.system_info.type, "SLURM_CLUSTER")
        self.assertEqual(len(report.test_results), 0)

    def test_generate_cluster_type(self):
        """Test generating report with different cluster types."""
        data = {"workspace_hash": "test_hash", "experiments": []}
        self._write_json(data)

        # Test default (slurm)
        generator = BOHGenerator(self.test_json_path)
        report = generator.generate()
        self.assertEqual(report.system_info.type, "SLURM_CLUSTER")

        # Test Kubernetes
        generator = BOHGenerator(self.test_json_path, cluster_type="kubernetes")
        report = generator.generate()
        self.assertEqual(report.system_info.type, "KUBERNETES_CLUSTER")

        # Test custom
        generator = BOHGenerator(self.test_json_path, cluster_type="custom")
        report = generator.generate()
        self.assertEqual(report.system_info.type, "CUSTOM_CLUSTER")

    def test_generate_with_thresholds_min(self):
        """Test threshold evaluation with 'min' type."""
        thresholds_data = {
            "default": {
                "my-test": {"type": "min", "thresholds": {"bandwidth": 80}}
            }
        }
        thresh_file = os.path.join(self.test_dir.name, "thresh.yaml")
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        # Test case 1: Passing metric
        data_pass = {
            "experiments": [
                {
                    "experiment_name": "my-test",
                    "RAMBLE_VARIABLES": {"machine_type": "a3-ultragpu-8g"},
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [{"name": "bandwidth", "value": 85}],
                        }
                    ],
                }
            ]
        }
        self._write_json(data_pass)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_SUCCESS
        )
        self.assertEqual(
            report.test_results[0].metrics[0].validation_criteria.result_status,
            pb.RESULT_STATUS_SUCCESS,
        )

        # Test case 2: Failing metric
        data_fail = {
            "experiments": [
                {
                    "experiment_name": "my-test",
                    "RAMBLE_VARIABLES": {"machine_type": "a3-ultragpu-8g"},
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [{"name": "bandwidth", "value": 75}],
                        }
                    ],
                }
            ]
        }
        self._write_json(data_fail)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_FAILED
        )
        self.assertEqual(
            report.test_results[0].metrics[0].validation_criteria.result_status,
            pb.RESULT_STATUS_FAILED,
        )

    def test_generate_contexts(self):
        """Test handling of default vs explicit contexts."""

        data = {
            "experiments": [
                {
                    "name": "default_only",
                    "CONTEXTS": [
                        {"name": "null", "foms": [{"name": "m1", "value": "1"}]}
                    ],
                },
                {
                    "name": "default_and_last_same",
                    "CONTEXTS": [
                        {"name": "null", "foms": [{"name": "m1", "value": "1"}]}
                    ],
                },
                {
                    "name": "default_and_last_diff",
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [{"name": "m1", "value": "1"}],
                        },
                        {
                            "name": "other",
                            "foms": [{"name": "m2", "value": "2"}],
                        },
                    ],
                },
            ]
        }
        self._write_json(data)

        generator = BOHGenerator(self.test_json_path)
        report = generator.generate()

        self.assertEqual(len(report.test_results[0].metrics), 1)

        self.assertEqual(len(report.test_results[1].metrics), 1)

        self.assertEqual(len(report.test_results[2].metrics), 2)
        self.assertEqual(report.test_results[2].metrics[0].key, "m1")
        self.assertEqual(report.test_results[2].metrics[1].key, "m2")

    @mock.patch("chs.core.plugin_manager.PluginManager.get_plugin")
    def test_generate_context_metadata_normalization(self, mock_get_plugin):
        """Test normalization of context metadata (null, unknown, None)."""
        mock_plugin = mock.Mock()
        mock_plugin.get_required_contexts.side_effect = lambda x: x
        mock_plugin.get_fom_aliases.return_value = {}
        mock_plugin.get_relative_fom_keys.return_value = []
        mock_plugin.creates_per_node_results.return_value = False
        mock_plugin.extract_test_info.side_effect = lambda exp: (
            exp.get("experiment_name", "test_name"),
            exp.get("workload_name", "test_level"),
            "desc",
        )

        def mock_parse_context_metadata(ctx_name):
            if ctx_name == "ctx_normal":
                return {"context": "normalized_normal", "other_meta": "val"}
            elif ctx_name == "ctx_null":
                return {"context": "null"}
            elif ctx_name == "ctx_unknown":
                return {"context": "unknown"}
            elif ctx_name == "ctx_none":
                return {"context": None}
            elif ctx_name == "ctx_missing":
                return {"other_meta": "val"}
            return {"context": ctx_name}

        mock_plugin.parse_context_metadata.side_effect = (
            mock_parse_context_metadata
        )
        mock_get_plugin.return_value = mock_plugin

        data = {
            "experiments": [
                {
                    "name": "test_exp",
                    "CONTEXTS": [
                        {
                            "name": "ctx_normal",
                            "foms": [{"name": "m_normal", "value": "1"}],
                        },
                        {
                            "name": "ctx_null",
                            "foms": [{"name": "m_null", "value": "1"}],
                        },
                        {
                            "name": "ctx_unknown",
                            "foms": [{"name": "m_unknown", "value": "1"}],
                        },
                        {
                            "name": "ctx_none",
                            "foms": [{"name": "m_none", "value": "1"}],
                        },
                        {
                            "name": "ctx_missing",
                            "foms": [{"name": "m_missing", "value": "1"}],
                        },
                    ],
                }
            ]
        }
        self._write_json(data)

        generator = BOHGenerator(self.test_json_path)
        report = generator.generate()

        self.assertEqual(len(report.test_results), 1)
        metrics = report.test_results[0].metrics
        self.assertEqual(len(metrics), 5)

        def find_metric(key):
            for m in metrics:
                if m.key == key:
                    return m
            self.fail(f"Metric {key} not found")

        m_normal = find_metric("m_normal")
        self.assertEqual(
            m_normal.metadata.fields["context"].string_value,
            "normalized_normal",
        )
        self.assertEqual(
            m_normal.metadata.fields["other_meta"].string_value, "val"
        )

        m_null = find_metric("m_null")
        self.assertEqual(m_null.metadata.fields["context"].string_value, "")

        m_unknown = find_metric("m_unknown")
        self.assertEqual(m_unknown.metadata.fields["context"].string_value, "")

        m_none = find_metric("m_none")
        self.assertEqual(m_none.metadata.fields["context"].string_value, "")

        m_missing = find_metric("m_missing")
        self.assertEqual(
            m_missing.metadata.fields["context"].string_value, "ctx_missing"
        )
        self.assertEqual(
            m_missing.metadata.fields["other_meta"].string_value, "val"
        )

    def test_generate_metadata(self):
        """Test extraction of tags and log files."""
        data = {
            "experiments": [
                {
                    "name": "exp1",
                    "TAGS": ["tag1", "tag2"],
                    "RAMBLE_VARIABLES": {"log_file": "/path/to/log"},
                }
            ]
        }
        self._write_json(data)

        generator = BOHGenerator(self.test_json_path)
        report = generator.generate()

        metadata = report.test_results[0].metadata

        tags = metadata.fields["tags"].list_value.values
        self.assertEqual(len(tags), 2)
        self.assertEqual(tags[0].string_value, "tag1")
        self.assertEqual(tags[1].string_value, "tag2")

        self.assertEqual(
            metadata.fields["log_file"].string_value, "/path/to/log"
        )

    @mock.patch("chs.boh_generator.ChsAppData")
    def test_generate_targets(self, mock_app_data_cls):
        mock_app_data_cls.return_value.get_run.return_value = {
            "node_to_instance_id": {"node1": "111"},
            "node_to_physical_host": {"node1": "/c/r/h1"},
        }
        self._write_json(
            {
                "experiments": [
                    {"RAMBLE_VARIABLES": {"node": "node1"}},
                    {"RAMBLE_RAW_VARIABLES": {"nodes": ["node1", "node2"]}},
                    {"RAMBLE_VARIABLES": {"node": "node2"}},
                ]
            }
        )
        report = BOHGenerator(self.test_json_path).generate()
        single, multi, missing = report.test_results
        self.assertEqual(single.target_resources[0], multi.target_resources[0])
        self.assertEqual(
            [(t.node_name, t.instance_id) for t in multi.target_resources],
            [("node1", "111"), ("node2", "")],
        )
        for result in (single, multi):
            self.assertEqual(
                dict(result.metadata["physical_hosts"]), {"node1": "/c/r/h1"}
            )
        self.assertNotIn("physical_hosts", missing.metadata.fields)

    @mock.patch("chs.boh_generator.ChsAppData")
    def test_generate_includes_unscheduled_reason_code(self, mock_app_data_cls):
        run = {
            "job_entries": {
                "302:info-3": {
                    "experiment_dir": "/ws/exp/tpu-info-3",
                    "status": "DEADLINE",
                    "reason_code": "NOT_SCHEDULED",
                },
            },
        }
        mock_app_data_cls.return_value.get_run.return_value = run
        self._write_json({"experiments": [{"experiment_name": "tpu-info-3"}]})
        report = BOHGenerator(self.test_json_path).generate()
        unscheduled = report.test_results[0]
        self.assertEqual(unscheduled.result_status, pb.RESULT_STATUS_DEADLINE)
        self.assertEqual(unscheduled.metadata["reason_code"], "NOT_SCHEDULED")

    def test_split_test_result_per_node_narrows_physical_hosts(self):
        gen = BOHGenerator(self.test_json_path)
        tr = pb.TestResult(test_name="tpu-info")
        tr.target_resources.add(node_name="node1", instance_id="111")
        tr.target_resources.add(node_name="node2", instance_id="222")
        tr.target_resources.add(node_name="node3", instance_id="333")
        tr.metadata.fields["physical_hosts"].struct_value.update(
            {"node1": "/b/sb/h1", "node2": "/b/sb/h2"}
        )

        split = gen._split_test_result_per_node(tr)

        self.assertEqual(len(split), 3)
        self.assertEqual(
            dict(split[0].metadata.fields["physical_hosts"].struct_value),
            {"node1": "/b/sb/h1"},
        )
        self.assertEqual(
            dict(split[1].metadata.fields["physical_hosts"].struct_value),
            {"node2": "/b/sb/h2"},
        )
        self.assertNotIn("physical_hosts", split[2].metadata.fields)

    def test_split_test_result_per_node_preserves_null_context(self):
        """Test per-node splitting retains metrics with 'null' context."""
        test_result = pb.TestResult(test_name="tpu-info")
        test_result.target_resources.add(node_name="node1")
        test_result.target_resources.add(node_name="node2")

        m_null = pb.Metric(key="TPU Hardware / Driver / Network Error Detected")
        m_null.metadata.fields["context"].string_value = "null"
        test_result.metrics.append(m_null)

        m_node1 = pb.Metric(key="Node1 Metric")
        m_node1.metadata.fields["context"].string_value = "node1"
        test_result.metrics.append(m_node1)

        generator = BOHGenerator(self.test_json_path)
        split = generator._split_test_result_per_node(test_result)

        self.assertEqual(len(split), 2)
        node1_keys = [m.key for m in split[0].metrics]
        node2_keys = [m.key for m in split[1].metrics]

        self.assertIn(
            "TPU Hardware / Driver / Network Error Detected", node1_keys
        )
        self.assertIn(
            "TPU Hardware / Driver / Network Error Detected", node2_keys
        )
        self.assertIn("Node1 Metric", node1_keys)
        self.assertNotIn("Node1 Metric", node2_keys)

    def test_generate_file_error(self):
        """Test error handling for missing input file."""
        with mock.patch.object(chs.boh_generator, "logger") as mock_logger:
            generator = BOHGenerator("non_existent_file.json")
            report = generator.generate()
            self.assertIsInstance(report, pb.BillOfHealth)
            self.assertEqual(len(report.test_results), 0)
            mock_logger.error.assert_called_once()

    def test_ignore_chs(self):
        """Test that chs experiment is ignored."""
        data = {
            "experiments": [
                {
                    "experiment_name": "chs",
                    "SUCCESS_CRITERIA": {"criteria1": "PASSED"},
                },
                {
                    "experiment_name": "valid_exp",
                    "SUCCESS_CRITERIA": {"criteria1": "PASSED"},
                },
            ]
        }
        self._write_json(data)

        generator = BOHGenerator(self.test_json_path)
        report = generator.generate()

        self.assertEqual(len(report.test_results), 1)
        self.assertEqual(report.test_results[0].test_name, "valid_exp")

    def test_extract_test_info(self):
        """Test extraction of test name and level with PluginManager mocks."""
        with mock.patch(
            "chs.boh_generator.chs.core.plugin_manager.PluginManager"
        ) as mock_pm_cls:
            mock_pm = mock_pm_cls.return_value
            mock_plugin = mock.MagicMock()
            mock_pm.get_plugin.return_value = mock_plugin

            mock_pm.resolve_test_name.side_effect = lambda n: n

            generator = BOHGenerator(self.test_json_path)

            def mock_extract(exp):
                if exp.get("application_name") == "nvidia-dcgm":
                    parts = exp.get("experiment_name", "").split("-")
                    if len(parts) > 3 and parts[2] == "level":
                        return "dcgm", f"level-{parts[3]}"
                    return "dcgm", exp.get("workload_name", "")
                if exp.get("application_name") == "nccl-tests":
                    return exp.get("experiment_name", ""), exp.get(
                        "workload_name", ""
                    )
                return exp.get("experiment_name", ""), exp.get(
                    "workload_name", ""
                )

            mock_plugin.extract_test_info.side_effect = mock_extract

            # Test NCCL
            name, level = generator._extract_test_info(
                {
                    "experiment_name": "nccl-cluster",
                    "application_name": "nccl-tests",
                    "workload_name": "all_gather_perf",
                }
            )
            self.assertEqual(name, "nccl-cluster")
            self.assertEqual(level, "all_gather_perf")

            # Test DCGM
            name, level = generator._extract_test_info(
                {
                    "experiment_name": "nvidia-dcgm-level-3",
                    "application_name": "nvidia-dcgm",
                }
            )
            self.assertEqual(name, "dcgm")
            self.assertEqual(level, "level-3")

            # Test DCGM Fallback
            name, level = generator._extract_test_info(
                {
                    "experiment_name": "nvidia-dcgm",
                    "application_name": "nvidia-dcgm",
                    "workload_name": "diag",
                }
            )
            self.assertEqual(name, "dcgm")
            self.assertEqual(level, "diag")

            # Test Generic
            name, level = generator._extract_test_info(
                {
                    "experiment_name": "generic_test",
                    "workload_name": "workload",
                }
            )
            self.assertEqual(name, "generic_test")
            self.assertEqual(level, "workload")

    def test_extract_test_info_plugin_name(self):
        """Test that _extract_test_info uses class attribute test_name."""
        generator = BOHGenerator(self.test_json_path)

        exp = {
            "experiment_name": "chs-gkeramblett-standard-hvku-stream-gke-"
            "gkeramblett-a3-ultragpu-8g-a3-ult-bf64941f-b8xs",
            "application_name": "nvidia-stream",
            "workload_name": "standard",
        }

        name, level, desc = generator._extract_test_info(exp)
        self.assertEqual(name, "stream")
        self.assertEqual(level, "standard")

    def test_generate_with_thresholds_scalar(self):
        """Test threshold evaluation with 'scalar' type."""
        thresholds_data = {
            "default": {
                "my-test": {"type": "scalar", "thresholds": {"gpus": 8}}
            }
        }
        thresh_file = os.path.join(self.test_dir.name, "thresh.yaml")
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        # Pass case
        data_pass = {
            "experiments": [
                {
                    "experiment_name": "my-test",
                    "CONTEXTS": [
                        {"name": "null", "foms": [{"name": "gpus", "value": 8}]}
                    ],
                }
            ]
        }
        self._write_json(data_pass)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_SUCCESS
        )

        # Fail case
        data_fail = {
            "experiments": [
                {
                    "experiment_name": "my-test",
                    "CONTEXTS": [
                        {"name": "null", "foms": [{"name": "gpus", "value": 7}]}
                    ],
                }
            ]
        }
        self._write_json(data_fail)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_FAILED
        )

    def test_generate_with_thresholds_relative(self):
        """Test threshold evaluation with 'relative' type."""
        thresholds_data = {
            "default": {
                "stream": {
                    "type": "relative",
                    "thresholds": {"efficiency": 0.8},
                }
            }
        }
        thresh_file = os.path.join(self.test_dir.name, "thresh.yaml")
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        # Pass case: Achieved Bandwidth=85, PEAK=100 -> 0.85 >= 0.8
        data_pass = {
            "experiments": [
                {
                    "experiment_name": "stream",
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [{"name": "Peak Bandwidth", "value": 100}],
                        },
                        {
                            "name": "Device 0",
                            "foms": [
                                {"name": "Achieved Bandwidth", "value": 85}
                            ],
                        },
                    ],
                }
            ]
        }
        self._write_json(data_pass)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_SUCCESS
        )

        # Fail case: Achieved Bandwidth=75, PEAK=100 -> 0.75 < 0.8
        data_fail = {
            "experiments": [
                {
                    "experiment_name": "stream",
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [{"name": "Peak Bandwidth", "value": 100}],
                        },
                        {
                            "name": "Device 0",
                            "foms": [
                                {"name": "Achieved Bandwidth", "value": 75}
                            ],
                        },
                    ],
                }
            ]
        }
        self._write_json(data_fail)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_FAILED
        )

    def test_generate_with_thresholds_relative_unit_conversion(self):
        """Test 'relative' thresholds with unit normalization."""
        thresholds_data = {
            "default": {
                "stream": {
                    "type": "relative",
                    "thresholds": {"efficiency": 0.8},
                }
            }
        }
        thresh_file = os.path.join(self.test_dir.name, "thresh_unit.yaml")
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        # Pass case: 85000 MB/s -> 85 GB/s. 85/100 = 0.85 >= 0.8
        data_pass = {
            "experiments": [
                {
                    "experiment_name": "stream",
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [
                                {
                                    "name": "Peak Bandwidth",
                                    "value": 100,
                                    "units": "GB/s",
                                }
                            ],
                        },
                        {
                            "name": "Device 0 Copy",
                            "foms": [
                                {
                                    "name": "Achieved Bandwidth",
                                    "value": 85000,
                                    "units": "MB/s",
                                }
                            ],
                        },
                    ],
                }
            ]
        }
        self._write_json(data_pass)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_SUCCESS
        )
        # Verify the unit and value were updated in the report
        rate_metric = next(
            m
            for m in report.test_results[0].metrics
            if m.key == "Achieved Bandwidth"
        )
        self.assertEqual(rate_metric.unit, "GB/s")
        self.assertEqual(rate_metric.value.number_value, 85.0)

        # Fail case: 75000 MB/s -> 75 GB/s. 75/100 = 0.75 < 0.8
        data_fail = {
            "experiments": [
                {
                    "experiment_name": "stream",
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [
                                {
                                    "name": "Peak Bandwidth",
                                    "value": 100,
                                    "units": "GB/s",
                                }
                            ],
                        },
                        {
                            "name": "Device 0 Copy",
                            "foms": [
                                {
                                    "name": "Achieved Bandwidth",
                                    "value": 75000,
                                    "units": "MB/s",
                                }
                            ],
                        },
                    ],
                }
            ]
        }
        self._write_json(data_fail)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_FAILED
        )
        rate_metric = next(
            m
            for m in report.test_results[0].metrics
            if m.key == "Achieved Bandwidth"
        )
        self.assertEqual(rate_metric.unit, "GB/s")
        self.assertEqual(rate_metric.value.number_value, 75.0)

    def test_generate_fallback_string_match(self):
        """Test fallback string match is disabled when no thresholds defined."""
        data_pass = {
            "experiments": [
                {
                    "experiment_name": "unknown-test",
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [
                                {
                                    "name": "log",
                                    "value": "Gpu homework PASSED successfully",
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        self._write_json(data_pass)
        generator = BOHGenerator(self.test_json_path)
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_UNKNOWN
        )

        data_fail = {
            "experiments": [
                {
                    "experiment_name": "unknown-test",
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [
                                {"name": "log", "value": "Gpu homework FAILED"}
                            ],
                        }
                    ],
                }
            ]
        }
        self._write_json(data_fail)
        generator = BOHGenerator(self.test_json_path)
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_UNKNOWN
        )

    def test_generate_metadata_relative_log(self):
        """Test extraction of tags and log files with relative path."""
        log_path = os.path.join(self.test_dir.name, "experiments/log1.out")
        data = {
            "experiments": [
                {
                    "name": "exp1",
                    "TAGS": ["tag1", "tag2"],
                    "RAMBLE_VARIABLES": {"log_file": log_path},
                }
            ]
        }
        self._write_json(data)

        generator = BOHGenerator(
            self.test_json_path, base_log_dir=self.test_dir.name
        )
        report = generator.generate()

        metadata = report.test_results[0].metadata
        self.assertEqual(
            metadata.fields["log_file"].string_value, "experiments/log1.out"
        )

    def test_generate_metadata_gcs_log(self):
        """Test extraction of tags and log files with GCS path."""
        log_path = os.path.join(self.test_dir.name, "experiments/log1.out")
        data = {
            "workspace_name": "my_workspace",
            "experiments": [
                {
                    "name": "exp1",
                    "TAGS": ["tag1", "tag2"],
                    "RAMBLE_VARIABLES": {"log_file": log_path},
                }
            ],
        }
        self._write_json(data)

        generator = BOHGenerator(
            self.test_json_path,
            base_log_dir=self.test_dir.name,
            gcs_base_path="gs://my_bucket/workspaces/my_workspace",
        )
        report = generator.generate()

        metadata = report.test_results[0].metadata
        self.assertEqual(
            metadata.fields["log_file"].string_value, "experiments/log1.out"
        )
        self.assertEqual(
            metadata.fields["gcs_log_file"].string_value,
            "gs://my_bucket/workspaces/my_workspace/experiments/log1.out",
        )

    def test_generate_relative_zero_peak(self):
        """Test relative threshold evaluation when peak value is zero."""
        thresholds_data = {
            "default": {
                "stream": {
                    "type": "relative",
                    "thresholds": {"efficiency": 0.8},
                }
            }
        }
        thresh_file = os.path.join(self.test_dir.name, "thresh_zero.yaml")
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        data = {
            "experiments": [
                {
                    "experiment_name": "stream",
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [{"name": "Peak Bandwidth", "value": 0}],
                        },
                        {
                            "name": "Device 0",
                            "foms": [
                                {"name": "Achieved Bandwidth", "value": 50}
                            ],
                        },
                    ],
                }
            ]
        }
        self._write_json(data)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_FAILED
        )
        self.assertEqual(
            report.test_results[0].metrics[1].validation_criteria.result_status,
            pb.RESULT_STATUS_FAILED,
        )

    def test_generate_missing_fom_fails(self):
        """Test that missing FOM for a defined threshold causes failure."""
        thresholds_data = {
            "default": {
                "my-test": {
                    "type": "min",
                    "thresholds": {"bandwidth": 80, "non_existent_fom": 50},
                }
            }
        }
        thresh_file = os.path.join(self.test_dir.name, "thresh_missing.yaml")
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        data = {
            "experiments": [
                {
                    "experiment_name": "my-test",
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [{"name": "bandwidth", "value": 85}],
                        }
                    ],
                }
            ]
        }
        self._write_json(data)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_FAILED
        )

    def test_generate_machine_override_type(self):
        """Test that machine-specific config can override the default
        comparison type.
        """
        thresholds_data = {
            "default": {
                "my-test": {"type": "min", "thresholds": {"metric1": 80}}
            },
            "a3-ultragpu-8g": {
                "my-test": {"type": "scalar", "thresholds": {"metric1": 80}}
            },
        }
        thresh_file = os.path.join(self.test_dir.name, "thresh_override.yaml")
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        data = {
            "experiments": [
                {
                    "experiment_name": "my-test",
                    "RAMBLE_VARIABLES": {"machine_type": "a3-ultragpu-8g"},
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [{"name": "metric1", "value": 85}],
                        }
                    ],
                }
            ]
        }
        self._write_json(data)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_FAILED
        )

    def test_generate_skip_validation(self):
        """Test that setting skip_validation=True skips evaluation."""
        thresholds_data = {
            "default": {
                "my-test": {"type": "min", "thresholds": {"bandwidth": 80}}
            }
        }
        thresh_file = os.path.join(self.test_dir.name, "thresh.yaml")
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        data = {
            "experiments": [
                {
                    "experiment_name": "my-test",
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [{"name": "bandwidth", "value": 75}],
                        }
                    ],
                }
            ]
        }
        self._write_json(data)

        generator = BOHGenerator(
            self.test_json_path,
            thresholds_path=thresh_file,
            skip_validation=True,
        )
        report = generator.generate()

        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_UNKNOWN
        )
        self.assertFalse(
            report.test_results[0].metrics[0].HasField("validation_criteria")
        )

    @mock.patch("chs.boh_generator.ChsAppData")
    def test_generate_system_info(self, mock_app_data_cls):
        """Test that system info is populated from app_data."""
        mock_app_data = mock_app_data_cls.return_value
        mock_app_data.get_run.return_value = {
            "command_statement": (
                "chs run --scheduler slurm --machine-type a3-high "
                "--dry-run --tests t1,t2"
            ),
            "machine_type": "a3-highgpu-8g",
            "tests": [{"name": "t1"}, {"name": "t2"}],
            "storage": {"type": "gcs", "gcs": {"bucket_name": "my-bucket"}},
        }

        data = {"workspace_name": "test_workspace", "experiments": []}
        self._write_json(data)

        generator = BOHGenerator(self.test_json_path)
        report = generator.generate()

        self.assertEqual(report.report_id, "test_workspace")
        self.assertEqual(
            report.system_info.metadata.fields[
                "command_statement"
            ].string_value,
            (
                "chs run --scheduler slurm --machine-type a3-high "
                "--dry-run --tests t1,t2"
            ),
        )
        self.assertEqual(
            report.system_info.metadata.fields["machine_type"].string_value,
            "a3-highgpu-8g",
        )
        self.assertEqual(
            report.system_info.metadata.fields["tests"].string_value,
            "t1, t2",
        )
        self.assertEqual(
            report.system_info.metadata.fields["storage"].string_value,
            "gs://my-bucket",
        )
        # Verify that other fields are NOT there
        self.assertNotIn("scheduler", report.system_info.metadata.fields)

    @mock.patch("chs.boh_generator.ChsAppData")
    def test_generate_system_info_copies_cluster_metadata(
        self, mock_app_data_cls
    ):
        """Versions saved in the run entry are copied into system_info."""
        self._write_json({"workspace_name": "ws", "experiments": []})
        metadata = {
            "gke_version": "1.36.4-gke.2377000",
            "jax_version": "0.12.0",
            "libtpu_version": "0.0.50",
        }
        for run_entry, expected in (
            (
                {
                    "machine_type": "tpu7x-standard-4t",
                    "cluster_metadata": metadata,
                },
                metadata,
            ),
            ({"machine_type": "a3-megagpu-8g"}, {}),
        ):
            with self.subTest(expected=expected):
                mock_app_data_cls.return_value.get_run.return_value = run_entry

                report = BOHGenerator(
                    self.test_json_path, cluster_type="kubernetes"
                ).generate()

                fields = report.system_info.metadata.fields
                self.assertEqual(
                    {
                        k: fields[k].string_value
                        for k in metadata
                        if k in fields
                    },
                    expected,
                )

    def test_load_thresholds_invalid_yaml(self):
        """Test that invalid YAML logs warning and falls back."""
        thresh_file = os.path.join(self.test_dir.name, "bad_yaml.yaml")
        with open(thresh_file, "w") as f:
            f.write("invalid: yaml: [")

        with self.assertRaises(ValueError):
            BOHGenerator(self.test_json_path, thresholds_path=thresh_file)

    @mock.patch("chs.boh_generator.ChsAppData")
    def test_generate_incomplete_tests(self, mock_app_data_cls):
        """Tests that did not finish keep their status and reason code."""
        mock_app_data = mock_app_data_cls.return_value
        mock_app_data.get_run.return_value = {
            "job_entries": {
                "job1": {
                    "experiment_dir": "/path/to/exp_timeout",
                    "status": "TIMEOUT",
                },
                "job2": {
                    "experiment_dir": "/path/to/exp_deadline",
                    "status": "DEADLINE",
                    "reason_code": "IMAGE_PULL_FAILED",
                },
                "job3": {
                    "experiment_dir": "/path/to/exp_cancelled",
                    "status": "CANCELLED",
                },
                "job4": {
                    "experiment_dir": "/path/to/exp_done",
                    "status": "COMPLETED",
                },
            }
        }
        contexts = [{"name": "null", "foms": [{"name": "metric", "value": 1}]}]
        data = {
            "workspace_name": "test_workspace",
            "experiments": [
                {
                    "experiment_name": name,
                    "RAMBLE_VARIABLES": {"timeout": "240"},
                    "CONTEXTS": contexts,
                }
                for name in (
                    "exp_timeout",
                    "exp_deadline",
                    "exp_cancelled",
                    "exp_done",
                )
            ],
        }
        self._write_json(data)
        generator = BOHGenerator(self.test_json_path)
        report = generator.generate()

        self.assertEqual(
            [
                (
                    r.test_name,
                    r.result_status,
                    r.metadata.fields["reason_code"].string_value
                    if "reason_code" in r.metadata.fields
                    else None,
                )
                for r in report.test_results
            ],
            [
                ("exp_timeout", pb.RESULT_STATUS_TIMEOUT, None),
                (
                    "exp_deadline",
                    pb.RESULT_STATUS_DEADLINE,
                    "IMAGE_PULL_FAILED",
                ),
                ("exp_cancelled", pb.RESULT_STATUS_UNKNOWN, None),
                ("exp_done", pb.RESULT_STATUS_UNKNOWN, None),
            ],
        )

    @mock.patch("chs.core.plugin_manager.PluginManager.get_plugin")
    @mock.patch("chs.boh_generator.ChsAppData")
    def test_generate_time_exceeded_evaluates_finished_nodes(
        self, mock_app_data_cls, mock_get_plugin
    ):
        """Test only nodes without results keep an incomplete Job's status."""
        plugin = mock_get_plugin.return_value
        plugin.get_required_contexts.side_effect = lambda x: x
        plugin.get_fom_aliases.return_value = {}
        plugin.creates_per_node_results.return_value = True
        plugin.extract_test_info.return_value = ("exp", "check", "")
        plugin.parse_context_metadata.side_effect = lambda c: {"context": c}
        thresh_file = os.path.join(self.test_dir.name, "thresh.yaml")
        with open(thresh_file, "w") as f:
            json.dump(
                {"default": {"exp": {"type": "min", "thresholds": {"bw": 50}}}},
                f,
            )
        self._write_json(
            {
                "experiments": [
                    {
                        "experiment_name": "exp",
                        "RAMBLE_RAW_VARIABLES": {"nodes": ["n1", "n2", "n3"]},
                        "CONTEXTS": [
                            {
                                "name": "n1",
                                "foms": [{"name": "bw", "value": 100}],
                            },
                            {
                                "name": "n2",
                                "foms": [{"name": "bw", "value": 10}],
                            },
                            {
                                "name": "null",
                                "foms": [
                                    {
                                        "name": "Host Memory Error Detected",
                                        "value": "Killed",
                                    }
                                ],
                            },
                        ],
                    }
                ]
            }
        )

        for job_status, result_status in (
            ("TIMEOUT", pb.RESULT_STATUS_TIMEOUT),
            ("DEADLINE", pb.RESULT_STATUS_DEADLINE),
        ):
            with self.subTest(job_status=job_status):
                mock_app_data_cls.return_value.get_run.return_value = {
                    "job_entries": {
                        "job1": {
                            "experiment_dir": "/path/to/exp",
                            "status": job_status,
                            "reason_code": "SLOW_STARTUP",
                        }
                    }
                }

                report = BOHGenerator(
                    self.test_json_path, thresholds_path=thresh_file
                ).generate()

                self.assertEqual(
                    [
                        (r.result_status, "reason_code" in r.metadata.fields)
                        for r in report.test_results
                    ],
                    [
                        (pb.RESULT_STATUS_SUCCESS, False),
                        (pb.RESULT_STATUS_FAILED, False),
                        (result_status, True),
                    ],
                )

    def _per_node_plugin(self, mock_get_plugin):
        plugin = mock_get_plugin.return_value
        plugin.get_required_contexts.side_effect = lambda x: x
        plugin.get_fom_aliases.return_value = {}
        plugin.get_relative_fom_keys.return_value = []
        plugin.creates_per_node_results.return_value = True
        plugin.extract_test_info.return_value = ("exp", "check", "")
        plugin.parse_context_metadata.side_effect = lambda c: {"context": c}
        del plugin.post_process_test_result

    @mock.patch("chs.core.plugin_manager.PluginManager.get_plugin")
    @mock.patch("chs.boh_generator.ChsAppData")
    def test_generate_time_exceeded_keeps_nodes_without_verdict_incomplete(
        self, mock_app_data_cls, mock_get_plugin
    ):
        self._per_node_plugin(mock_get_plugin)
        thresh_file = os.path.join(self.test_dir.name, "thresh.yaml")
        with open(thresh_file, "w") as f:
            json.dump(
                {
                    "default": {
                        "exp": {
                            "type": "min",
                            "thresholds": {"bw": 50, "lat": 1},
                        }
                    }
                },
                f,
            )
        self._write_json(
            {
                "experiments": [
                    {
                        "experiment_name": "exp",
                        "RAMBLE_RAW_VARIABLES": {
                            "nodes": ["passed", "slow", "partial", "dead"]
                        },
                        "CONTEXTS": [
                            {
                                "name": "passed",
                                "foms": [
                                    {"name": "bw", "value": 100},
                                    {"name": "lat", "value": 5},
                                ],
                            },
                            {
                                "name": "slow",
                                "foms": [
                                    {"name": "bw", "value": 10},
                                    {"name": "lat", "value": 5},
                                ],
                            },
                            {
                                "name": "partial",
                                "foms": [{"name": "bw", "value": 100}],
                            },
                            {
                                "name": "dead",
                                "foms": [
                                    {
                                        "name": "Host Memory Error Detected",
                                        "value": "Killed",
                                    }
                                ],
                            },
                        ],
                    }
                ]
            }
        )
        mock_app_data_cls.return_value.get_run.return_value = {
            "job_entries": {
                "job1": {"experiment_dir": "/path/to/exp", "status": "TIMEOUT"}
            }
        }

        report = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        ).generate()

        self.assertEqual(
            {
                r.target_resources[0].node_name: r.result_status
                for r in report.test_results
            },
            {
                "passed": pb.RESULT_STATUS_SUCCESS,
                "slow": pb.RESULT_STATUS_FAILED,
                "partial": pb.RESULT_STATUS_TIMEOUT,
                "dead": pb.RESULT_STATUS_TIMEOUT,
            },
        )

    @mock.patch("chs.core.plugin_manager.PluginManager.get_plugin")
    @mock.patch("chs.boh_generator.ChsAppData")
    def test_generate_time_exceeded_keeps_early_stop_node_timeout(
        self, mock_app_data_cls, mock_get_plugin
    ):
        self._per_node_plugin(mock_get_plugin)
        thresh_file = os.path.join(self.test_dir.name, "cond_thresh.yaml")
        with open(thresh_file, "w") as f:
            json.dump(
                {
                    "default": {
                        "exp": {
                            "type": "min",
                            "thresholds": {
                                "bw": [
                                    {
                                        "value": 3200,
                                        "conditions": {"elements": 2147483648},
                                    }
                                ]
                            },
                        }
                    }
                },
                f,
            )
        self._write_json(
            {
                "experiments": [
                    {
                        "experiment_name": "exp",
                        "RAMBLE_RAW_VARIABLES": {
                            "nodes": ["passed", "slow", "early_stop"]
                        },
                        "CONTEXTS": [
                            {
                                "name": "passed,2147483648,bf16",
                                "foms": [{"name": "bw", "value": 3300}],
                            },
                            {
                                "name": "slow,2147483648,bf16",
                                "foms": [{"name": "bw", "value": 1000}],
                            },
                            {
                                "name": "early_stop,1048576,bf16",
                                "foms": [{"name": "bw", "value": 3300}],
                            },
                        ],
                    }
                ]
            }
        )
        mock_app_data_cls.return_value.get_run.return_value = {
            "job_entries": {
                "job1": {"experiment_dir": "/path/to/exp", "status": "TIMEOUT"}
            }
        }

        report = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        ).generate()

        self.assertEqual(
            {
                r.target_resources[0].node_name: r.result_status
                for r in report.test_results
            },
            {
                "passed": pb.RESULT_STATUS_SUCCESS,
                "slow": pb.RESULT_STATUS_FAILED,
                "early_stop": pb.RESULT_STATUS_TIMEOUT,
            },
        )

    @mock.patch("chs.core.plugin_manager.PluginManager.get_plugin")
    @mock.patch("chs.boh_generator.ChsAppData")
    def test_generate_routes_each_pod_error_to_its_own_node(
        self, mock_app_data_cls, mock_get_plugin
    ):
        from chs.core import report_data
        from chs.core.plugin_manager import PluginManager

        self._per_node_plugin(mock_get_plugin)
        mock_app_data_cls.return_value.get_run.return_value = {}
        sdc = {
            "name": "TPU SDC Error Detected",
            "value": "NODE:n2 EVENT:STRESS_FAIL. SDC (Bit flips) Detected",
            "origin": "tpu-error-detector",
        }
        crash = {
            "name": "System Error Detected",
            "value": "core dumped",
            "origin": "generic-error-detector",
        }
        unknown_oom = {
            "name": "TPU OOM Error Detected",
            "value": "ResourceExhaustedError",
            "origin": "tpu-error-detector",
        }
        self._write_json(
            {
                "experiments": [
                    {
                        "experiment_name": "exp",
                        "RAMBLE_RAW_VARIABLES": {"nodes": ["n1", "n2", "n3"]},
                        "CONTEXTS": [
                            {"name": "null", "foms": [crash]},
                            {"name": "unknown", "foms": [unknown_oom]},
                            {"name": "n2", "foms": [sdc]},
                        ],
                    }
                ]
            }
        )

        report = BOHGenerator(
            self.test_json_path, skip_validation=True
        ).generate()

        self.assertEqual(
            {
                r.target_resources[0].node_name: sorted(
                    m.key for m in r.metrics
                )
                for r in report.test_results
            },
            {
                "n1": [crash["name"], unknown_oom["name"]],
                "n2": [crash["name"], unknown_oom["name"], sdc["name"]],
                "n3": [crash["name"], unknown_oom["name"]],
            },
        )
        # Origin is preserved, and broadcast event copies are stamped
        # attributed=False so unattributed errors do not degrade every host.
        for r in report.test_results:
            for m in r.metrics:
                self.assertTrue(
                    m.metadata.fields["origin"].string_value.endswith(
                        "-error-detector"
                    )
                )
                if m.key == sdc["name"]:
                    self.assertNotIn("attributed", m.metadata.fields)
                else:
                    self.assertFalse(m.metadata.fields["attributed"].bool_value)

        statuses = {
            h.node: h.status.value
            for h in report_data.node_health(report, PluginManager(), {})
        }
        self.assertEqual(
            statuses,
            {"n1": "INCOMPLETE", "n2": "DEGRADED", "n3": "INCOMPLETE"},
        )

    def test_parse_tier_results_from_boh_with_time_exceeded_nodes(self):
        """Test a test with any timed-out node is never HEALTHY for tiering."""
        from chs.tier_manager import TestStatus

        T, S, F = (
            pb.RESULT_STATUS_TIMEOUT,
            pb.RESULT_STATUS_SUCCESS,
            pb.RESULT_STATUS_FAILED,
        )
        for statuses, expected in (
            ([S, T], TestStatus.ERROR),
            ([T, F, S], TestStatus.DEGRADED),
        ):
            boh = pb.BillOfHealth()
            for status in statuses:
                boh.test_results.add(test_name="tpu-hbm", result_status=status)
            tier_results, _ = chs.boh_generator.parse_tier_results_from_boh(
                boh, {"tpu-hbm"}
            )
            self.assertEqual(tier_results["tpu-hbm"], expected)

    def test_parse_tier_results_from_boh_with_prefixed_test_names(self):
        """Test parse_tier_results_from_boh correctly matches test names."""
        boh = pb.BillOfHealth()
        t1 = boh.test_results.add()
        t1.test_name = "tpu-collectives"
        t1.result_status = pb.RESULT_STATUS_SUCCESS

        t2 = boh.test_results.add()
        t2.test_name = "tpu-hbm"
        t2.result_status = pb.RESULT_STATUS_SUCCESS

        t3 = boh.test_results.add()
        t3.test_name = "tpu-gemm"
        t3.result_status = pb.RESULT_STATUS_FAILED

        expected = ["tpu-collectives", "tpu-hbm", "tpu-gemm", "tpu-info"]
        tier_results, hard_failure = (
            chs.boh_generator.parse_tier_results_from_boh(boh, expected)
        )

        from chs.tier_manager import TestStatus

        self.assertEqual(tier_results["tpu-collectives"], TestStatus.HEALTHY)
        self.assertEqual(tier_results["tpu-hbm"], TestStatus.HEALTHY)
        self.assertEqual(tier_results["tpu-gemm"], TestStatus.DEGRADED)
        self.assertEqual(tier_results["tpu-info"], TestStatus.ERROR)
        self.assertFalse(hard_failure)

    def test_generate_tpu_collectives_peak_bandwidth(self):
        """Test peak bandwidth threshold evaluation for tpu-collectives."""
        thresholds_data = {
            "default": {
                "tpu-collectives": {
                    "type": "min",
                    "thresholds": {
                        "peak_bandwidth": [
                            {
                                "value": 155.0,
                                "conditions": {
                                    "tpu_topology": "2x2x1",
                                    "workload_name": "all_gather",
                                },
                            }
                        ]
                    },
                }
            }
        }
        thresh_file = os.path.join(self.test_dir.name, "thresh.yaml")
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        data_pass = {
            "experiments": [
                {
                    "experiment_name": "tpu-collectives",
                    "workload_name": "all_gather",
                    "RAMBLE_VARIABLES": {
                        "machine_type": "tpu7x-standard-4t",
                        "tpu_topology": "2x2x1",
                    },
                    "CONTEXTS": [
                        {
                            "name": "node-1,1024,float32",
                            "foms": [
                                {
                                    "name": "Bandwidth (median)",
                                    "value": 100.0,
                                    "units": "GB/s",
                                }
                            ],
                        },
                        {
                            "name": "node-1,16384,float32",
                            "foms": [
                                {
                                    "name": "Bandwidth (median)",
                                    "value": 160.0,
                                    "units": "GB/s",
                                }
                            ],
                        },
                    ],
                }
            ]
        }
        self._write_json(data_pass)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()

        self.assertEqual(len(report.test_results), 1)
        res = report.test_results[0]
        self.assertEqual(res.result_status, pb.RESULT_STATUS_SUCCESS)

        self.assertEqual(len(res.metrics), 3)

        peak_metric = next(
            (m for m in res.metrics if m.key == "Peak Bandwidth (median)"), None
        )
        self.assertIsNotNone(peak_metric)
        self.assertEqual(peak_metric.value.number_value, 160.0)
        self.assertEqual(
            peak_metric.metadata.fields["context"].string_value,
            "node-1,peak,16384,float32",
        )
        self.assertEqual(
            peak_metric.validation_criteria.result_status,
            pb.RESULT_STATUS_SUCCESS,
        )

        # Test case 2: Failing peak (150.0 < 155.0)
        data_fail = {
            "experiments": [
                {
                    "experiment_name": "tpu-collectives",
                    "workload_name": "all_gather",
                    "RAMBLE_VARIABLES": {
                        "machine_type": "tpu7x-standard-4t",
                        "tpu_topology": "2x2x1",
                    },
                    "CONTEXTS": [
                        {
                            "name": "node-1,1024,float32",
                            "foms": [
                                {
                                    "name": "Bandwidth (median)",
                                    "value": 100.0,
                                    "units": "GB/s",
                                }
                            ],
                        },
                        {
                            "name": "node-1,16384,float32",
                            "foms": [
                                {
                                    "name": "Bandwidth (median)",
                                    "value": 140.0,
                                    "units": "GB/s",
                                }
                            ],
                        },
                    ],
                }
            ]
        }
        self._write_json(data_fail)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()

        self.assertEqual(len(report.test_results), 1)
        res = report.test_results[0]
        self.assertEqual(res.result_status, pb.RESULT_STATUS_FAILED)
        peak_metric = next(
            (m for m in res.metrics if m.key == "Peak Bandwidth (median)"), None
        )
        self.assertIsNotNone(peak_metric)
        self.assertEqual(peak_metric.value.number_value, 140.0)
        self.assertEqual(
            peak_metric.validation_criteria.result_status,
            pb.RESULT_STATUS_FAILED,
        )

    def test_split_test_result_per_node_prefix_isolation(self):
        """Test per-node splitting isolates node-1 from node-10 metrics."""
        test_result = pb.TestResult(test_name="tpu-info")
        test_result.target_resources.add(node_name="node-1")
        test_result.target_resources.add(node_name="node-10")
        test_result.target_resources.add(node_name="node-100")

        # Global metric (null context) - should be present in all
        m_global = pb.Metric(key="Global Metric")
        m_global.metadata.fields["context"].string_value = "null"
        test_result.metrics.append(m_global)

        # Metric for node-10 via context
        m_node10_ctx = pb.Metric(key="Node 10 Ctx Metric")
        m_node10_ctx.metadata.fields["context"].string_value = "Node node-10"
        test_result.metrics.append(m_node10_ctx)

        # Metric for my-node-1 (hyphenated prefix - should NOT match node-1)
        m_mynode1_ctx = pb.Metric(key="My Node 1 Ctx Metric")
        m_mynode1_ctx.metadata.fields["context"].string_value = "Node my-node-1"
        test_result.metrics.append(m_mynode1_ctx)

        # Metric for node-1-pool (hyphenated suffix - should NOT match node-1)
        m_node1pool_ctx = pb.Metric(key="Node 1 Pool Ctx Metric")
        m_node1pool_ctx.metadata.fields[
            "context"
        ].string_value = "Node node-1-pool"
        test_result.metrics.append(m_node1pool_ctx)

        # Metric for node-100 via explicit node metadata
        m_node100_meta = pb.Metric(key="Node 100 Meta Metric")
        m_node100_meta.metadata.fields["node"].string_value = "node-100"
        m_node100_meta.metadata.fields["context"].string_value = "Node node-100"
        test_result.metrics.append(m_node100_meta)

        # Metric for node-10 via explicit node metadata with null context
        m_node10_meta_null_ctx = pb.Metric(key="Node 10 Meta Null Ctx Metric")
        m_node10_meta_null_ctx.metadata.fields["node"].string_value = "node-10"
        m_node10_meta_null_ctx.metadata.fields["context"].string_value = "null"
        test_result.metrics.append(m_node10_meta_null_ctx)

        # Metric for node-1
        m_node1_ctx = pb.Metric(key="Node 1 Ctx Metric")
        m_node1_ctx.metadata.fields[
            "context"
        ].string_value = "node-1,1024,float32"
        test_result.metrics.append(m_node1_ctx)

        generator = BOHGenerator(self.test_json_path)
        split = generator._split_test_result_per_node(test_result)

        self.assertEqual(len(split), 3)

        # node-1 checks
        node1_keys = [m.key for m in split[0].metrics]
        self.assertIn("Global Metric", node1_keys)
        self.assertIn("Node 1 Ctx Metric", node1_keys)
        self.assertNotIn("Node 10 Ctx Metric", node1_keys)
        self.assertNotIn("My Node 1 Ctx Metric", node1_keys)
        self.assertNotIn("Node 1 Pool Ctx Metric", node1_keys)
        self.assertNotIn("Node 100 Meta Metric", node1_keys)
        self.assertNotIn("Node 10 Meta Null Ctx Metric", node1_keys)

        # node-10 checks
        node10_keys = [m.key for m in split[1].metrics]
        self.assertIn("Global Metric", node10_keys)
        self.assertIn("Node 10 Ctx Metric", node10_keys)
        self.assertIn("Node 10 Meta Null Ctx Metric", node10_keys)
        self.assertNotIn("Node 1 Ctx Metric", node10_keys)
        self.assertNotIn("Node 100 Meta Metric", node10_keys)

        # node-100 checks
        node100_keys = [m.key for m in split[2].metrics]
        self.assertIn("Global Metric", node100_keys)
        self.assertIn("Node 100 Meta Metric", node100_keys)
        self.assertNotIn("Node 1 Ctx Metric", node100_keys)
        self.assertNotIn("Node 10 Ctx Metric", node100_keys)
        self.assertNotIn("Node 10 Meta Null Ctx Metric", node100_keys)

    def test_generate_tpu_collectives_unconfigured_topology_unknown(self):
        """Test unconfigured topology results in UNKNOWN status."""
        thresholds_data = {
            "default": {
                "tpu-collectives": {
                    "type": "min",
                    "thresholds": {
                        "peak_bandwidth": [
                            {
                                "value": 155.0,
                                "conditions": {
                                    "tpu_topology": "2x2x1",
                                    "workload_name": "all_gather",
                                },
                            }
                        ]
                    },
                }
            }
        }
        thresh_file = os.path.join(
            self.test_dir.name, "thresh_unconfigured.yaml"
        )
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        data = {
            "experiments": [
                {
                    "experiment_name": "tpu-collectives",
                    "workload_name": "all_gather",
                    "RAMBLE_VARIABLES": {
                        "machine_type": "tpu7x-standard-4t",
                        "tpu_topology": "8x8x8",
                    },
                    "CONTEXTS": [
                        {
                            "name": "node-1,1024,float32",
                            "foms": [
                                {
                                    "name": "Bandwidth (median)",
                                    "value": 100.0,
                                    "units": "GB/s",
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        self._write_json(data)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()

        self.assertEqual(len(report.test_results), 1)
        res = report.test_results[0]
        self.assertEqual(res.result_status, pb.RESULT_STATUS_UNKNOWN)

        from chs.core.summary_aggregator import aggregate_boh_summary

        summary_data = aggregate_boh_summary(report, self.test_json_path)
        self.assertIsNotNone(summary_data)
        self.assertEqual(len(summary_data.test_summaries), 1)
        ts = summary_data.test_summaries[0]
        self.assertTrue(ts.group_has_no_thresholds)
        self.assertEqual(ts.met_threshold, 0)
        self.assertEqual(ts.failed_to_execute, 0)

    def test_generate_tpu_collectives_removed_workload_threshold_unknown(self):
        """Test removed workload thresholds result in UNKNOWN status."""
        thresholds_data = {
            "default": {
                "tpu-collectives": {
                    "type": "min",
                    "thresholds": {
                        "peak_bandwidth": [
                            {
                                "value": 155.0,
                                "conditions": {
                                    "tpu_topology": "2x2x1",
                                    "workload_name": "all_gather",
                                },
                            }
                        ],
                        "some_other_metric_for_all_gather": [
                            {
                                "value": 100.0,
                                "conditions": {
                                    "tpu_topology": "2x2x1",
                                    "workload_name": "all_gather",
                                },
                            }
                        ],
                    },
                }
            }
        }
        thresh_file = os.path.join(
            self.test_dir.name, "thresh_removed_workload.yaml"
        )
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        data = {
            "experiments": [
                {
                    "experiment_name": "tpu-collectives",
                    "workload_name": "psum",
                    "RAMBLE_VARIABLES": {
                        "machine_type": "tpu7x-standard-4t",
                        "tpu_topology": "2x2x1",
                    },
                    "CONTEXTS": [
                        {
                            "name": "node-1,1024,float32",
                            "foms": [
                                {
                                    "name": "Bandwidth (median)",
                                    "value": 100.0,
                                    "units": "GB/s",
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        self._write_json(data)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()

        self.assertEqual(len(report.test_results), 1)
        res = report.test_results[0]
        self.assertEqual(res.result_status, pb.RESULT_STATUS_UNKNOWN)

        from chs.core.summary_aggregator import aggregate_boh_summary

        summary_data = aggregate_boh_summary(report, self.test_json_path)
        self.assertIsNotNone(summary_data)
        self.assertEqual(len(summary_data.test_summaries), 1)
        ts = summary_data.test_summaries[0]
        self.assertTrue(ts.group_has_no_thresholds)
        self.assertEqual(ts.missing_metrics, 0)
        self.assertEqual(ts.met_threshold, 0)
        self.assertEqual(ts.failed_to_execute, 0)

    def test_tpu_test_names_prefix(self):
        """Ensure TPU-related tests in thresholds.yaml have 'tpu-' prefix."""
        generator = BOHGenerator(self.test_json_path)
        thresholds = generator._load_thresholds()
        for machine_type, tests in thresholds.items():
            if machine_type == "default":
                continue
            for test_name in tests:
                if "tpu" in test_name.lower():
                    msg = (
                        f"TPU test '{test_name}' under '{machine_type}' "
                        "must start with 'tpu-' prefix."
                    )
                    self.assertTrue(test_name.startswith("tpu-"), msg)

    def test_stream_and_nvidia_smi_thresholds(self):
        """Test default stream and nvidia-smi thresholds across GPU types."""
        generator = BOHGenerator(self.test_json_path)
        thresholds = generator._load_thresholds()

        # Check stream is in default configuration
        self.assertIn("stream", thresholds.get("default", {}))
        self.assertEqual(thresholds["default"]["stream"]["type"], "relative")
        self.assertEqual(
            thresholds["default"]["stream"]["thresholds"]["efficiency"], 0.85
        )

        # Check nvidia-smi for 8-GPU and 4-GPU machine types
        eight_gpu_machines = [
            "a3-ultragpu-8g",
            "a3-megagpu-8g",
            "a4-highgpu-8g",
        ]
        four_gpu_machines = [
            "a4x-highgpu-4g",
            "a4x-maxgpu-4g-metal",
            "a5x-highgpu-4g-metal",
        ]

        for mtype in eight_gpu_machines:
            self.assertIn(mtype, thresholds)
            self.assertIn("nvidia-smi", thresholds[mtype])
            self.assertEqual(thresholds[mtype]["nvidia-smi"]["type"], "scalar")
            self.assertEqual(
                thresholds[mtype]["nvidia-smi"]["thresholds"]["gpus"], 8
            )

        for mtype in four_gpu_machines:
            self.assertIn(mtype, thresholds)
            self.assertIn("nvidia-smi", thresholds[mtype])
            self.assertEqual(thresholds[mtype]["nvidia-smi"]["type"], "scalar")
            self.assertEqual(
                thresholds[mtype]["nvidia-smi"]["thresholds"]["gpus"], 4
            )

    def test_gpu_min_threshold_5_percent_reduction(self):
        """Test GPU min thresholds 5% reduction at runtime."""
        thresholds_data = {
            "a3-ultragpu-8g": {
                "my-gpu-test": {
                    "type": "min",
                    "thresholds": {"performance": 100},
                }
            }
        }
        thresh_file = os.path.join(self.test_dir.name, "thresh.yaml")
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        # 100 * 0.95 = 95. Value 96 passes reduced threshold (95), though < 100.
        data_pass_reduced = {
            "experiments": [
                {
                    "experiment_name": "my-gpu-test",
                    "RAMBLE_VARIABLES": {"machine_type": "a3-ultragpu-8g"},
                    "CONTEXTS": [
                        {
                            "name": "null",
                            "foms": [{"name": "performance", "value": 96}],
                        }
                    ],
                }
            ]
        }
        self._write_json(data_pass_reduced)
        generator = BOHGenerator(
            self.test_json_path, thresholds_path=thresh_file
        )
        report = generator.generate()
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_SUCCESS
        )
        self.assertEqual(
            report.test_results[0]
            .metrics[0]
            .validation_criteria.expected_value.number_value,
            95.0,
        )

    def test_pairwise_interdomain_and_intradomain_thresholds(self):
        """Test thresholds for interdomain and intradomain pairs."""
        thresholds_data = {
            "default": {
                "nccl-pairwise": {
                    "type": "min",
                    "thresholds": {
                        "bandwidth": [
                            {
                                "value": 100,
                                "conditions": {"domain_type": "intradomain"},
                            },
                            {
                                "value": 50,
                                "conditions": {"domain_type": "interdomain"},
                            },
                        ]
                    },
                }
            }
        }
        thresh_file = os.path.join(self.test_dir.name, "thresh_domain.yaml")
        with open(thresh_file, "w") as f:
            import yaml

            yaml.dump(thresholds_data, f)

        data = {
            "experiments": [
                {
                    "experiment_name": "nccl-pairwise-node-1-node-2",
                    "RAMBLE_VARIABLES": {
                        "chs_test_name": "nccl-pairwise",
                        "domain_type": "intradomain",
                    },
                    "RAMBLE_RAW_VARIABLES": {"nodes": ["node-1", "node-2"]},
                    "CONTEXTS": [
                        {
                            "name": "1073741824",
                            "foms": [
                                {
                                    "name": "Out of Place Bus Bandwidth",
                                    "value": 90,
                                }
                            ],
                        }
                    ],
                },
                {
                    "experiment_name": "nccl-pairwise-node-1-node-3",
                    "RAMBLE_VARIABLES": {
                        "chs_test_name": "nccl-pairwise",
                        "domain_type": "interdomain",
                    },
                    "RAMBLE_RAW_VARIABLES": {"nodes": ["node-1", "node-3"]},
                    "CONTEXTS": [
                        {
                            "name": "1073741824",
                            "foms": [
                                {
                                    "name": "Out of Place Bus Bandwidth",
                                    "value": 60,
                                }
                            ],
                        }
                    ],
                },
            ]
        }
        self._write_json(data)
        generator = BOHGenerator(
            self.test_json_path,
            thresholds_path=thresh_file,
        )
        report = generator.generate()

        self.assertEqual(len(report.test_results), 2)

        # Pair 1: node-1 <-> node-2 (intradomain) -> evaluated vs 95
        # (100 * 0.95) -> 90 < 95 => FAILED
        result_intra = next(
            r
            for r in report.test_results
            if {t.node_name for t in r.target_resources} == {"node-1", "node-2"}
        )
        self.assertEqual(result_intra.result_status, pb.RESULT_STATUS_FAILED)
        metric_intra = next(
            m
            for m in result_intra.metrics
            if m.validation_criteria.expected_value.number_value > 0
        )
        self.assertEqual(
            metric_intra.validation_criteria.expected_value.number_value,
            95.0,
        )

        # Pair 2: node-1 <-> node-3 (interdomain) -> evaluated vs 48
        # (50 * 0.95) -> 60 >= 48 => SUCCESS
        result_inter = next(
            r
            for r in report.test_results
            if {t.node_name for t in r.target_resources} == {"node-1", "node-3"}
        )
        self.assertEqual(result_inter.result_status, pb.RESULT_STATUS_SUCCESS)
        metric_inter = next(
            m
            for m in result_inter.metrics
            if m.validation_criteria.expected_value.number_value > 0
        )
        self.assertEqual(
            metric_inter.validation_criteria.expected_value.number_value,
            48.0,
        )

    def test_a4x_nccl_cluster_thresholds_gated_on_domain(self):
        """A4X nccl-cluster is validated intradomain only.

        Interdomain runs have no threshold and report UNKNOWN.
        """

        def exp(name, domain_type, value):
            return {
                "experiment_name": name,
                "workload_name": "all-reduce",
                "RAMBLE_VARIABLES": {
                    "chs_test_name": "nccl-cluster",
                    "machine_type": "a4x-highgpu-4g",
                    "domain_type": domain_type,
                },
                "RAMBLE_RAW_VARIABLES": {"nodes": [f"{name}-n1", f"{name}-n2"]},
                "CONTEXTS": [
                    {
                        "name": "8589934592",
                        "foms": [
                            {
                                "name": "Out of Place Bus Bandwidth",
                                "value": value,
                            }
                        ],
                    }
                ],
            }

        self._write_json(
            {
                "experiments": [
                    exp("intra", "intradomain", 780.0),
                    exp("inter", "interdomain", 400.0),
                ]
            }
        )
        report = BOHGenerator(self.test_json_path).generate()
        by_node = {
            r.target_resources[0].node_name: r for r in report.test_results
        }

        intra = by_node["intra-n1"]
        self.assertEqual(intra.result_status, pb.RESULT_STATUS_SUCCESS)
        self.assertIn(
            760.0,
            [
                m.validation_criteria.expected_value.number_value
                for m in intra.metrics
            ],
        )
        self.assertEqual(
            by_node["inter-n1"].result_status, pb.RESULT_STATUS_UNKNOWN
        )

    def test_generate_loads_run_data_once_across_many_experiments(self):
        """generate() reads app_data.get_run once across all experiments."""
        experiments = []
        job_entries = {}
        for i in range(10):
            exp_name = f"exp_{i}"
            exp_dir = f"/ws/experiments/{exp_name}"
            job_entries[f"job-{i}"] = {
                "status": "COMPLETED",
                "experiment_dir": exp_dir,
            }
            experiments.append(
                {
                    "experiment_name": exp_name,
                    "application_name": "dcgm",
                    "RAMBLE_VARIABLES": {
                        "experiment_run_dir": exp_dir,
                        "node": f"node-{i}",
                    },
                    "CONTEXTS": [],
                }
            )
        self._write_json(
            {"workspace_name": "ws-many", "experiments": experiments}
        )

        generator = BOHGenerator(self.test_json_path)
        with mock.patch.object(
            generator.app_data,
            "get_run",
            return_value={
                "node_to_instance_id": {
                    f"node-{i}": f"id-{i}" for i in range(10)
                },
                "job_entries": job_entries,
            },
        ) as mock_get_run:
            report = generator.generate()

        mock_get_run.assert_called_once_with("ws-many")
        self.assertEqual(len(report.test_results), 10)
        self.assertEqual(
            report.test_results[0].target_resources[0].instance_id, "id-0"
        )

    def test_split_test_result_per_node_exact_boundaries_and_complex_names(
        self,
    ):
        """Per-node split isolates prefix-overlapping and dotted node names."""
        self._write_json({"experiments": []})
        generator = BOHGenerator(self.test_json_path)

        tr = pb.TestResult(
            test_name="tpu-hbm",
            test_level="node",
            result_status=pb.RESULT_STATUS_SUCCESS,
        )
        tr.metadata.fields["log_file"].string_value = "test.out"
        for name in ("node-1", "node-10", "node-2.cluster.local"):
            tr.target_resources.add(node_name=name, instance_id=f"inst-{name}")

        # Explicit node metadata metric
        m_node = tr.metrics.add(key="node_meta")
        m_node.metadata.fields["node"].string_value = "node-1"

        # Context-matched metrics (node-1 must not match node-10)
        m_ctx1 = tr.metrics.add(key="ctx_1")
        m_ctx1.metadata.fields["context"].string_value = "host:node-1,chip:0"
        m_ctx10 = tr.metrics.add(key="ctx_10")
        m_ctx10.metadata.fields["context"].string_value = "host:node-10,chip:0"
        m_dotted = tr.metrics.add(key="ctx_dotted")
        m_dotted.metadata.fields[
            "context"
        ].string_value = "host:node-2.cluster.local,chip:0"

        # Shared metric (empty/null context)
        m_shared = tr.metrics.add(key="shared")
        m_shared.metadata.fields["context"].string_value = "null"

        split = generator._split_test_result_per_node(tr)
        by_node = {
            r.target_resources[0].node_name: [m.key for m in r.metrics]
            for r in split
        }
        self.assertEqual(by_node["node-1"], ["node_meta", "ctx_1", "shared"])
        self.assertEqual(by_node["node-10"], ["ctx_10", "shared"])
        self.assertEqual(
            by_node["node-2.cluster.local"], ["ctx_dotted", "shared"]
        )

    def test_split_test_result_per_node_dotted_names_next_to_punctuation(
        self,
    ):
        """Dotted names match when a '.' or punctuation borders them."""
        self._write_json({"experiments": []})
        generator = BOHGenerator(self.test_json_path)

        tr = pb.TestResult(test_name="tpu-hbm", test_level="node")
        for name in ("10.0.0.1", "10.0.0.2", "a.b"):
            tr.target_resources.add(node_name=name)
        contexts = {
            "trailing_dot": "peer 10.0.0.1.",
            "ip_in_path": "/hosts/10.0.0.2/log",
            "inside_fqdn": "x.a.b,chip:0",
            "prefix_only": "10.0.0.10",
            "glued_letter": "xa.b",
        }
        for key, ctx in contexts.items():
            tr.metrics.add(key=key).metadata.fields[
                "context"
            ].string_value = ctx

        by_node = {
            r.target_resources[0].node_name: [m.key for m in r.metrics]
            for r in generator._split_test_result_per_node(tr)
        }
        self.assertEqual(by_node["10.0.0.1"], ["trailing_dot"])
        self.assertEqual(by_node["10.0.0.2"], ["ip_in_path"])
        self.assertEqual(by_node["a.b"], ["inside_fqdn"])

    def test_generate_tolerates_job_entry_without_experiment_dir(self):
        """A job entry whose experiment_dir is None does not break matching."""
        self._write_json(
            {
                "workspace_name": "ws-none-dir",
                "experiments": [
                    {
                        "experiment_name": "exp_a",
                        "application_name": "dcgm",
                        "RAMBLE_VARIABLES": {
                            "experiment_run_dir": "/ws/exp_a",
                            "node": "node-a",
                        },
                        "CONTEXTS": [],
                    }
                ],
            }
        )
        generator = BOHGenerator(self.test_json_path)
        with mock.patch.object(
            generator.app_data,
            "get_run",
            return_value={
                "job_entries": {
                    "job-none": {"status": "COMPLETED", "experiment_dir": None},
                    "job-a": {
                        "status": "TIMEOUT",
                        "experiment_dir": "/ws/exp_a",
                    },
                }
            },
        ):
            report = generator.generate()

        self.assertEqual(len(report.test_results), 1)
        self.assertEqual(
            report.test_results[0].result_status, pb.RESULT_STATUS_TIMEOUT
        )

    def test_generate_appends_skipped_resources_from_run_data(self):
        """Appends RESULT_STATUS_SKIPPED with real (test_name, test_level)."""
        self._write_json(
            {
                "workspace_name": "ws-skipped",
                "experiments": [
                    {
                        "experiment_name": "exp_ok",
                        "application_name": "tpu-info",
                        "workload_name": "local",
                        "RAMBLE_VARIABLES": {"node": "node-ok"},
                        "CONTEXTS": [],
                    }
                ],
            }
        )

        generator = BOHGenerator(self.test_json_path)
        with mock.patch.object(
            generator.app_data,
            "get_run",
            return_value={
                "node_to_instance_id": {
                    "node-p1": "inst-p1",
                    "node-solo-1": "inst-solo-1",
                },
                "skipped_resources": {
                    "nodepools": {
                        "pool-bad": {
                            "reason": "Nodepool has 3/4 ready nodes",
                            "nodes": ["node-p1", "node-p2"],
                        },
                        "pool-empty": {
                            "reason": "No ready nodes in nodepool",
                            "nodes": [],
                        },
                    },
                    "nodes": {
                        "node-p1": "Duplicate should be deduped",
                        "node-solo-1": "Node is cordoned / unschedulable",
                        "node-solo-2": "Node is cordoned / unschedulable",
                    },
                },
            },
        ):
            report = generator.generate()

        skipped = [
            tr
            for tr in report.test_results
            if tr.result_status == pb.RESULT_STATUS_SKIPPED
        ]
        # 2 skipped nodepools + 1 reason-grouped individual node entry = 3
        self.assertEqual(len(skipped), 3)
        for tr in skipped:
            self.assertEqual(tr.test_name, "tpu-info")
            self.assertEqual(tr.test_level, "local")

        by_key = {
            (
                tr.metadata.fields["nodepool"].string_value
                if "nodepool" in tr.metadata.fields
                else tr.metadata.fields["reason"].string_value
            ): tr
            for tr in skipped
        }

        pool_bad = by_key["pool-bad"]
        self.assertEqual(
            pool_bad.metadata.fields["reason"].string_value,
            "Nodepool has 3/4 ready nodes",
        )
        self.assertEqual(
            [(t.node_name, t.instance_id) for t in pool_bad.target_resources],
            [("node-p1", "inst-p1"), ("node-p2", "")],
        )

        pool_empty = by_key["pool-empty"]
        self.assertEqual(
            [t.node_name for t in pool_empty.target_resources], ["pool-empty"]
        )

        solo = by_key["Node is cordoned / unschedulable"]
        self.assertEqual(
            [(t.node_name, t.instance_id) for t in solo.target_resources],
            [("node-solo-1", "inst-solo-1"), ("node-solo-2", "")],
        )


if __name__ == "__main__":
    unittest.main()
