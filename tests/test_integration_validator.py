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

"""Unit tests for IntegrationValidator and composable pure function checkers."""

import glob
import os
import unittest
from unittest import mock
import yaml

import chs.exceptions as ex
from tests.integration.test_utils.integration_test_util import (
    get_latest_boh,
    validate_integration_run,
)
from tests.integration.test_utils.validator import (
    IntegrationValidator,
    ValidationContext,
)


class TestIntegrationValidator(unittest.TestCase):
    def test_validation_context_defaults(self):
        ctx = ValidationContext(
            nodepool="pool-1", node_index=0, test_name="tpu-info"
        )
        self.assertEqual(ctx.nodepool, "pool-1")
        self.assertEqual(ctx.node_index, 0)
        self.assertEqual(ctx.actual_outcome, "PASSED")
        self.assertEqual(ctx.metrics, {})
        self.assertEqual(ctx.logs, "")
        self.assertEqual(ctx.stderr, "")
        self.assertIsNone(ctx.error_code)

    def test_outcome_checker(self):
        validator = IntegrationValidator()
        ctx_pass = ValidationContext(actual_outcome="PASSED")
        ctx_fail = ValidationContext(actual_outcome="FAILED")

        report1 = validator.validate(ctx_pass, {"outcome": "PASSED"})
        self.assertTrue(report1.passed)
        self.assertEqual(report1.results[0].check_name, "outcome")

        report2 = validator.validate(ctx_fail, {"outcome": "PASSED"})
        self.assertFalse(report2.passed)
        self.assertEqual(report2.results[0].expected, "PASSED")
        self.assertEqual(report2.results[0].actual, "FAILED")

    def test_unsuccessful_status_not_passed(self):
        ctx = ValidationContext.from_boh_result(
            boh_match={"status": "UNSUCCESSFUL"},
            target_scenario={"test": "tpu-info"},
        )
        self.assertEqual(ctx.actual_outcome, "UNSUCCESSFUL")
        self.assertNotEqual(ctx.actual_outcome, "PASSED")

    def test_none_error_code(self):
        ctx = ValidationContext.from_boh_result(
            boh_match={
                "status": "PASSED",
                "error_code": None,
                "metadata": None,
            },
            target_scenario={"test": "tpu-info"},
        )
        self.assertIsNone(ctx.error_code)

    def test_regex_error_code_safety(self):
        validator = IntegrationValidator()
        ctx = ValidationContext(error_code="ERR[404] (INVALID_CONFIG)")
        report_literal = validator.validate(
            ctx, {"error_code": "ERR[404] (INVALID_CONFIG)"}
        )
        self.assertTrue(report_literal.passed)

        report_regex = validator.validate(ctx, {"error_code": r"re:ERR\[\d+\]"})
        self.assertTrue(report_regex.passed)

    def test_index_metadata_key(self):
        validator = IntegrationValidator()
        ctx = ValidationContext(
            nodepool="pool-1",
            node_index=0,
            test_name="tpu-info",
            actual_outcome="PASSED",
        )
        scenario = {
            "nodepool": "pool-1",
            "index": 0,
            "test": "tpu-info",
            "outcome": "PASSED",
        }
        report = validator.validate(ctx, scenario)
        self.assertTrue(report.passed)

    def test_metrics_checker_exact_and_tolerance(self):
        validator = IntegrationValidator()
        ctx = ValidationContext(
            metrics={"Bandwidth (median)": 1200.0, "TFLOPS": 34.0, "count": 4}
        )

        report = validator.validate(
            ctx,
            {
                "metrics": {
                    "Bandwidth (median)": 1200.0,
                    "TFLOPS": 34.0,
                    "count": 4,
                }
            },
        )
        self.assertTrue(report.passed)

        # Missing metric test
        report_missing = validator.validate(
            ctx, {"metrics": {"missing_key": 10}}
        )
        self.assertFalse(report_missing.passed)
        self.assertIn(
            "Missing metric 'missing_key'", report_missing.results[0].message
        )

    def test_metrics_checker_expressions(self):
        validator = IntegrationValidator()
        ctx = ValidationContext(
            metrics={
                "iops": 1000.0,
                "latency": 0.5,
                "temp": -10.0,
                "bandwidth": 1200.0,
                "err_rate": 0.0,
            }
        )

        spec = {
            "metrics": {
                "iops": 1000.0,
                "latency": 0.5,
                "temp": -10.0,
                "bandwidth": 1200.0,
                "err_rate": 0.0,
            }
        }
        report = validator.validate(ctx, spec)
        self.assertTrue(report.passed)

    def test_error_code_and_stderr_checkers(self):
        validator = IntegrationValidator()
        ctx = ValidationContext(
            actual_outcome="FAILED",
            error_code="TPU_CHIP_INITIALIZATION_ERROR",
            stderr=(
                "RuntimeError: Unable to initialize TPU device 3: "
                "HbmTimeoutError"
            ),
        )

        spec = {
            "outcome": "FAILED",
            "error_code": "TPU_CHIP_INITIALIZATION_ERROR",
            "stderr": "Unable to initialize TPU device",
        }

        report = validator.validate(ctx, spec)
        self.assertTrue(report.passed)

    def test_logs_contain_and_exclude(self):
        validator = IntegrationValidator()
        ctx = ValidationContext(
            logs="HOST node-0: JAX Devices: 4\nHost Info: Linux x86_64"
        )

        spec_pass = {
            "logs_contain": ["JAX Devices: 4", "Linux x86_64"],
            "logs_exclude": ["Fatal Error", "Out of Memory"],
        }
        report_pass = validator.validate(ctx, spec_pass)
        self.assertTrue(report_pass.passed)

        spec_fail = {"logs_contain": ["Missing pattern"]}
        report_fail = validator.validate(ctx, spec_fail)
        self.assertFalse(report_fail.passed)

    def test_validate_all_blueprint_configs(self):
        """Validates all blueprint YAML configs parse and validate."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        config_pattern = os.path.join(base_dir, "integration/configs/**/*.yaml")
        config_paths = glob.glob(config_pattern, recursive=True)
        self.assertGreater(len(config_paths), 0)

        validator = IntegrationValidator()

        for config_path in config_paths:
            with open(config_path, "r") as f:
                data = yaml.safe_load(f) or {}

            for scenario in data.get("test_scenarios", []):
                if not isinstance(scenario, dict):
                    continue

                ctx = ValidationContext(
                    nodepool=scenario.get("nodepool", ""),
                    node_index=scenario.get("node_index", 0),
                    test_name=scenario.get("test", ""),
                    actual_outcome=scenario.get("outcome", "PASSED"),
                    metrics=scenario.get("metrics", {}),
                    error_code=scenario.get("error_code"),
                    stderr=scenario.get("stderr", ""),
                    degraded_links=scenario.get("degraded_links", []),
                )

                report = validator.validate(ctx, scenario)
                summary = report.format_summary()
                self.assertTrue(
                    report.passed,
                    f"Failed scenario in {config_path}:\n{summary}",
                )

    def test_validate_boh_and_output_success_and_failure(self):
        validator = IntegrationValidator()

        blueprint_config = {
            "nodepools": [{"name": "tpu-v6e-pool-01", "count": 2}],
            "test_scenarios": [
                {
                    "nodepool": "tpu-v6e-pool-01",
                    "node_index": 0,
                    "test": "tpu-hbm",
                    "outcome": "DEGRADED",
                    "metrics": {"Bandwidth (median)": 34.0},
                }
            ],
        }

        mock_boh = {
            "results": [
                {
                    "test_name": "tpu-hbm",
                    "status": "DEGRADED",
                    "metrics": {"Bandwidth (median)": 34.0},
                }
            ]
        }

        # 1. Test clean execution matching boh
        report_ok = validator.validate_boh_and_output(
            blueprint_config,
            mock_boh,
            exit_code=0,
            stdout="Bill of Health generated successfully.",
        )
        self.assertTrue(report_ok.passed)

        # 2. Test execution with string nodepools
        blueprint_str_pools = {
            "nodepools": ["tpu-v6e-pool-01"],
            "test_scenarios": [
                {
                    "nodepool": "tpu-v6e-pool-01",
                    "node_index": 0,
                    "test": "tpu-hbm",
                    "outcome": "DEGRADED",
                    "metrics": {"Bandwidth (median)": 34.0},
                }
            ],
        }
        report_str_pools = validator.validate_boh_and_output(
            blueprint_str_pools,
            mock_boh,
            exit_code=0,
            stdout="Bill of Health generated successfully.",
        )
        self.assertTrue(report_str_pools.passed)

        # 3. Test execution with unexpected non-zero exit code
        report_err_code = validator.validate_boh_and_output(
            blueprint_config, mock_boh, exit_code=1, stderr="Fatal error"
        )
        self.assertFalse(report_err_code.passed)

        # 4. Test execution with missing boh
        report_no_boh = validator.validate_boh_and_output(
            blueprint_config, boh=None, exit_code=0, stdout="Success"
        )
        self.assertFalse(report_no_boh.passed)

    def test_from_boh_result_does_not_use_scenario_fallbacks(self):
        """Verifies missing/unknown status not auto-populated."""
        ctx = ValidationContext.from_boh_result(
            boh_match={"status": "UNKNOWN", "metrics": []},
            target_scenario={
                "outcome": "PASSED",
                "error_code": "ERR_SPEC",
                "stderr": "expected err",
            },
        )
        self.assertEqual(ctx.actual_outcome, "UNKNOWN")
        self.assertIsNone(ctx.error_code)
        self.assertEqual(ctx.stderr, "")

        # When evaluated, UNKNOWN actual vs PASSED expected outcome must fail
        validator = IntegrationValidator()
        report = validator.validate(ctx, {"outcome": "PASSED"})
        self.assertFalse(report.passed)

    def test_invalid_regex_error_code_returns_failure(self):
        """Verifies invalid regex in error_code returns failed CheckResult."""
        validator = IntegrationValidator()
        ctx = ValidationContext(error_code="SOME_ERROR")
        report = validator.validate(ctx, {"error_code": "re:ERR[*"})
        self.assertFalse(report.passed)
        self.assertIn("Invalid regex pattern", report.results[0].message)

    def test_degraded_links_validation(self):
        """Verifies that degraded_links checker evaluates link expectations."""
        validator = IntegrationValidator()
        ctx = ValidationContext(
            actual_outcome="PASSED",
            degraded_links=[
                {
                    "source": {"nodepool": "p1", "node_index": 0},
                    "target": {"nodepool": "p1", "node_index": 1},
                    "metrics": {"Bandwidth": 10.0},
                }
            ],
        )
        report = validator.validate(
            ctx,
            {
                "degraded_links": [
                    {
                        "source": {"nodepool": "p1", "node_index": 0},
                        "target": {"nodepool": "p1", "node_index": 1},
                        "metrics": {"Bandwidth": 15.0},
                    }
                ]
            },
        )
        self.assertTrue(report.passed)

    def test_metrics_checker_threshold_bounds(self):
        """Verifies check_metrics evaluates min, max, and exact bounds."""
        validator = IntegrationValidator()
        ctx_ok = ValidationContext(
            metrics={"bandwidth": 1200.0, "latency": 1.2}
        )
        report_ok = validator.validate(
            ctx_ok,
            {
                "metrics": {
                    "bandwidth": {"min": 1100.0},
                    "latency": {"max": 2.0},
                }
            },
        )
        self.assertTrue(report_ok.passed)

        ctx_fail = ValidationContext(metrics={"bandwidth": 900.0})
        report_fail = validator.validate(
            ctx_fail, {"metrics": {"bandwidth": {"min": 1000.0}}}
        )
        self.assertFalse(report_fail.passed)
        self.assertIn("expected >= 1000.0", report_fail.results[0].message)

    def test_default_thresholds_resolution(self):
        """Verifies automatic fallback to default thresholds."""
        custom_thresholds = {
            "ct6e-standard-4t": {
                "tpu-hbm": {
                    "type": "min",
                    "thresholds": {"bandwidth": 1100.0},
                }
            }
        }
        validator = IntegrationValidator(thresholds_data=custom_thresholds)
        resolved = validator.resolve_default_thresholds(
            "ct6e-standard-4t", "tpu-hbm"
        )
        self.assertEqual(resolved, {"bandwidth": {"min": 1100.0}})

        blueprint_no_metrics = {
            "nodepools": [
                {"name": "tpu-v6e-pool-01", "machine_type": "ct6e-standard-4t"}
            ],
            "test_scenarios": [
                {
                    "nodepool": "tpu-v6e-pool-01",
                    "node_index": 0,
                    "test": "tpu-hbm",
                    "outcome": "PASSED",
                }
            ],
        }

        mock_boh_pass = {
            "results": [
                {
                    "nodepool": "tpu-v6e-pool-01",
                    "node_index": 0,
                    "test_name": "tpu-hbm",
                    "status": "PASSED",
                    "metrics": [{"key": "bandwidth", "value": 1200.0}],
                }
            ]
        }
        report = validator.validate_boh_and_output(
            blueprint_no_metrics, mock_boh_pass, exit_code=0
        )
        self.assertTrue(report.passed)

        mock_boh_fail = {
            "results": [
                {
                    "nodepool": "tpu-v6e-pool-01",
                    "node_index": 0,
                    "test_name": "tpu-hbm",
                    "status": "PASSED",
                    "metrics": [{"key": "bandwidth", "value": 800.0}],
                }
            ]
        }
        report_fail = validator.validate_boh_and_output(
            blueprint_no_metrics, mock_boh_fail, exit_code=0
        )
        self.assertFalse(report_fail.passed)

    def test_falsy_status_0_not_evaluated_as_passed(self):
        """Verifies integer 0 or falsy status is not converted to PASSED."""
        ctx = ValidationContext.from_boh_result(
            boh_match={"status": 0, "test": "nccl-test"},
            target_scenario={"test": "nccl-test"},
        )
        self.assertNotEqual(ctx.actual_outcome, "PASSED")

        validator = IntegrationValidator()
        mock_boh = {"results": [{"status": 0, "test_name": "nccl-test"}]}
        report = validator.validate_boh_and_output({}, mock_boh, exit_code=0)
        self.assertFalse(report.passed)

    def test_empty_expected_code_does_not_match_non_empty_actual(self):
        """Verifies empty string expected_code fails when actual is present."""
        validator = IntegrationValidator()
        ctx = ValidationContext(error_code="ERR_OOM")
        report = validator.validate(ctx, {"error_code": ""})
        self.assertFalse(report.passed)

    def test_check_stderr_fails_when_pattern_missing_even_with_error_code(self):
        """Verifies stderr check is not bypassed when error_code is present."""
        validator = IntegrationValidator()
        ctx = ValidationContext(
            error_code="SOME_ERROR",
            stderr="A completely different error message",
        )
        report = validator.validate(
            ctx, {"stderr": "ExpectedNonExistentPattern"}
        )
        self.assertFalse(report.passed)
        self.assertIn("not found in stderr/logs", report.results[0].message)

    def test_check_metrics_non_numeric_threshold_bounds(self):
        """Verifies non-numeric min/max thresholds fail cleanly."""
        validator = IntegrationValidator()
        ctx = ValidationContext(metrics={"bandwidth": 100.0})
        report_min = validator.validate(
            ctx, {"metrics": {"bandwidth": {"min": "not-a-number"}}}
        )
        self.assertFalse(report_min.passed)
        self.assertIn(
            "non-numeric min threshold", report_min.results[0].message
        )

        report_max = validator.validate(
            ctx, {"metrics": {"bandwidth": {"max": "not-a-number"}}}
        )
        self.assertFalse(report_max.passed)
        self.assertIn(
            "non-numeric max threshold", report_max.results[0].message
        )

    def test_from_boh_result_captures_error_metric(self):
        """Verifies error metrics in BOH are captured in ctx.stderr/logs."""
        boh_match = {
            "test_name": "tpu-info",
            "status": "FAILED",
            "metrics": [
                {
                    "key": "TPU Hardware / Driver / Network Error Detected",
                    "value": "HOST node-4: RuntimeError: ICI link failure",
                }
            ],
        }
        ctx = ValidationContext.from_boh_result(
            boh_match=boh_match,
            target_scenario={"test": "tpu-info"},
        )
        self.assertIn("RuntimeError: ICI link failure", ctx.stderr)
        self.assertIn("RuntimeError: ICI link failure", ctx.logs)

        validator = IntegrationValidator()
        report = validator.validate(
            ctx, {"stderr": "RuntimeError: ICI link failure"}
        )
        self.assertTrue(report.passed)

    def test_multi_workload_does_not_cherry_pick_passing_candidate(self):
        """Verifies conflicting candidates fail unless narrowed by level."""
        validator = IntegrationValidator()
        scenario = {
            "test": "nccl-pairwise",
            "outcome": "DEGRADED",
            "degraded_links": [
                {
                    "source": {"nodepool": "gpu-a4x-pool-01", "node_index": 0},
                    "target": {"nodepool": "gpu-a4x-pool-01", "node_index": 1},
                    "metrics": {"Bandwidth": 200.0},
                }
            ],
        }
        blueprint_config = {
            "nodepools": [{"name": "gpu-a4x-pool-01", "count": 2}],
            "test_scenarios": [scenario],
        }
        mock_boh = {
            "results": [
                {
                    "test_name": "nccl-pairwise",
                    "test_level": "all-gather",
                    "status": "PASSED",
                    "target_resources": [
                        {"node_name": "node-1"},
                        {"node_name": "node-2"},
                    ],
                    "metrics": [{"key": "Avg. Bus Bandwidth", "value": 5500.0}],
                },
                {
                    "test_name": "nccl-pairwise",
                    "test_level": "all-reduce",
                    "status": "FAILED",
                    "target_resources": [
                        {"node_name": "node-1"},
                        {"node_name": "node-2"},
                    ],
                    "metrics": [{"key": "Avg. Bus Bandwidth", "value": 200.0}],
                },
            ]
        }
        report = validator.validate_boh_and_output(
            blueprint_config, mock_boh, exit_code=0
        )
        self.assertFalse(report.passed)

        # Narrowing explicitly with test_level evaluates only that sub-workload.
        narrowed = {
            **blueprint_config,
            "test_scenarios": [{**scenario, "test_level": "all-reduce"}],
        }
        narrowed_report = validator.validate_boh_and_output(
            narrowed, mock_boh, exit_code=0
        )
        self.assertTrue(
            narrowed_report.passed,
            f"Report failed: {narrowed_report.format_summary()}",
        )

    def test_missing_error_code_on_failed_test_fails(self):
        validator = IntegrationValidator()
        for expected in ("EXPECTED_ERR", "re:EXPECTED_.*"):
            ctx = ValidationContext(actual_outcome="FAILED", error_code=None)
            report = validator.validate(
                ctx, {"outcome": "FAILED", "error_code": expected}
            )
            self.assertFalse(report.passed)
            err_check = next(
                r for r in report.results if r.check_name == "error_code"
            )
            self.assertFalse(err_check.passed)

        # Also verify end-to-end via validate_boh_and_output.
        blueprint = {
            "nodepools": [{"name": "p1", "count": 1}],
            "test_scenarios": [
                {
                    "nodepool": "p1",
                    "node_index": 0,
                    "test": "tpu-info",
                    "outcome": "FAILED",
                    "error_code": "EXPECTED_ERR",
                }
            ],
        }
        boh = {
            "results": [
                {
                    "test_name": "tpu-info",
                    "status": "FAILED",
                    "target_resources": [{"node_name": "node-1"}],
                }
            ]
        }
        self.assertFalse(
            validator.validate_boh_and_output(blueprint, boh, 0).passed
        )

    def test_missing_degraded_links_does_not_copy_expected_scenario(self):
        expected_links = [
            {
                "source": {"nodepool": "p1", "node_index": 0},
                "target": {"nodepool": "p1", "node_index": 1},
                "metrics": {"Bandwidth": 15.0},
            }
        ]
        ctx = ValidationContext.from_boh_result(
            boh_match={"test_name": "tpu-network-stress", "status": "FAILED"},
            target_scenario={
                "test": "tpu-network-stress",
                "degraded_links": expected_links,
            },
        )
        self.assertEqual(ctx.degraded_links, [])

        validator = IntegrationValidator()
        report = validator.validate(ctx, {"degraded_links": expected_links})
        self.assertFalse(report.passed)

    def test_per_node_degraded_links_validates_actual_endpoints(self):
        validator = IntegrationValidator()
        blueprint = {
            "nodepools": [{"name": "tpu-v6e-pool-01", "count": 4}],
            "test_scenarios": [
                {
                    "test": "tpu-network-stress",
                    "outcome": "DEGRADED",
                    "degraded_links": [
                        {
                            "source": {
                                "nodepool": "tpu-v6e-pool-01",
                                "node_index": 1,
                            },
                            "target": {
                                "nodepool": "tpu-v6e-pool-01",
                                "node_index": 2,
                            },
                            "metrics": {"Bandwidth": 15.0},
                        }
                    ],
                }
            ],
        }
        good_boh = {
            "results": [
                {
                    "test_name": "tpu-network-stress",
                    "status": "FAILED",
                    "target_resources": [{"node_name": "node-2"}],
                    "metrics": [{"key": "Bandwidth", "value": 15.0}],
                },
                {
                    "test_name": "tpu-network-stress",
                    "status": "FAILED",
                    "target_resources": [{"node_name": "node-3"}],
                    "metrics": [{"key": "Bandwidth", "value": 15.0}],
                },
            ]
        }
        self.assertTrue(
            validator.validate_boh_and_output(blueprint, good_boh, 0).passed
        )

        healthy_bw_boh = {
            "results": [
                good_boh["results"][0],
                {
                    "test_name": "tpu-network-stress",
                    "status": "FAILED",
                    "target_resources": [{"node_name": "node-3"}],
                    "metrics": [{"key": "Bandwidth", "value": 300.0}],
                },
            ]
        }
        self.assertFalse(
            validator.validate_boh_and_output(
                blueprint, healthy_bw_boh, 0
            ).passed
        )

        # Missing target endpoint, missing metric key, wrong outcome, and
        # pairwise FAILED entry with healthy bandwidth must all fail.
        missing_target = {"results": [good_boh["results"][0]]}
        self.assertFalse(
            validator.validate_boh_and_output(
                blueprint, missing_target, 0
            ).passed
        )
        missing_metric = {
            "results": [
                good_boh["results"][0],
                {
                    "test_name": "tpu-network-stress",
                    "status": "FAILED",
                    "target_resources": [{"node_name": "node-3"}],
                    "metrics": [],
                },
            ]
        }
        self.assertFalse(
            validator.validate_boh_and_output(
                blueprint, missing_metric, 0
            ).passed
        )
        wrong_outcome = {
            "results": [
                good_boh["results"][0],
                {
                    "test_name": "tpu-network-stress",
                    "status": "PASSED",
                    "target_resources": [{"node_name": "node-3"}],
                    "metrics": [{"key": "Bandwidth", "value": 15.0}],
                },
            ]
        }
        self.assertFalse(
            validator.validate_boh_and_output(
                blueprint, wrong_outcome, 0
            ).passed
        )
        pairwise_healthy_bw = {
            "results": [
                {
                    "test_name": "tpu-network-stress",
                    "status": "FAILED",
                    "target_resources": [
                        {"node_name": "node-2"},
                        {"node_name": "node-3"},
                    ],
                    "metrics": [{"key": "Avg. Bus Bandwidth", "value": 5500.0}],
                }
            ]
        }
        self.assertFalse(
            validator.validate_boh_and_output(
                blueprint, pairwise_healthy_bw, 0
            ).passed
        )

        # Malformed link specs (string endpoint or empty dict) must fail.
        for bad_link in (
            {"source": "node-2", "metrics": {"Bandwidth": 15.0}},
            {},
        ):
            bad_bp = {
                "nodepools": [{"name": "tpu-v6e-pool-01", "count": 4}],
                "test_scenarios": [
                    {
                        "test": "tpu-network-stress",
                        "outcome": "DEGRADED",
                        "degraded_links": [bad_link],
                    }
                ],
            }
            self.assertFalse(
                validator.validate_boh_and_output(bad_bp, good_boh, 0).passed
            )

    def test_multiple_matching_non_link_candidates_all_validated(self):
        validator = IntegrationValidator()
        blueprint = {
            "nodepools": [{"name": "p1", "count": 2}],
            "test_scenarios": [
                {
                    "nodepool": "p1",
                    "node_index": 0,
                    "test": "gemm",
                    "outcome": "PASSED",
                    "metrics": {"Throughput": 50000.0},
                }
            ],
        }
        failed_entry = {
            "test_name": "gemm",
            "test_level": "stress",
            "status": "FAILED",
            "target_resources": [{"node_name": "node-1"}],
            "metrics": [{"key": "Value", "value": 100.0}],
        }
        passed_entry = {
            "test_name": "gemm",
            "test_level": "",
            "status": "PASSED",
            "target_resources": [{"node_name": "node-1"}],
            "metrics": [{"key": "Value", "value": 50000.0}],
        }
        # Both candidate orders must fail (no cherry-picking).
        for ordered in (
            [failed_entry, passed_entry],
            [passed_entry, failed_entry],
        ):
            self.assertFalse(
                validator.validate_boh_and_output(
                    blueprint, {"results": ordered}, 0
                ).passed
            )

        # Narrowing with test_level (including "") selects only that level.
        empty_level_bp = {
            **blueprint,
            "test_scenarios": [
                {**blueprint["test_scenarios"][0], "test_level": ""}
            ],
        }
        self.assertTrue(
            validator.validate_boh_and_output(
                empty_level_bp, {"results": [failed_entry, passed_entry]}, 0
            ).passed
        )
        missing_level_bp = {
            **blueprint,
            "test_scenarios": [
                {**blueprint["test_scenarios"][0], "test_level": "nonexistent"}
            ],
        }
        self.assertFalse(
            validator.validate_boh_and_output(
                missing_level_bp, {"results": [failed_entry, passed_entry]}, 0
            ).passed
        )

    def test_all_unusable_pools_rejects_zero_exit_and_generic_output(self):
        validator = IntegrationValidator()
        blueprint = {
            "nodepools": [
                {
                    "name": "tpu-v6e-pool-01",
                    "count": 2,
                    "health": {
                        "ready_count": 0,
                        "unschedulable_count": 2,
                        "busy_count": 0,
                    },
                }
            ]
        }
        self.assertFalse(
            validator.validate_boh_and_output(
                blueprint,
                None,
                exit_code=0,
                stdout="No valid nodes remain available for testing.",
            ).passed
        )
        for bad_msg in (
            "some node was busy",
            "node unavailable",
            "Skipping TPU slice",
        ):
            self.assertFalse(
                validator.validate_boh_and_output(
                    blueprint, None, exit_code=1, stderr=bad_msg
                ).passed
            )
        for ok_msg in (
            "No valid nodes remain available for testing.",
            "Stale CHS jobs found",
        ):
            self.assertTrue(
                validator.validate_boh_and_output(
                    blueprint, None, exit_code=1, stderr=ok_msg
                ).passed
            )

    def test_partially_healthy_pools_are_validated_not_bypassed(self):
        validator = IntegrationValidator()
        for health in (
            {"ready_count": 1, "unschedulable_count": 1, "busy_count": 0},
            {"ready_count": 2, "unschedulable_count": 0, "busy_count": 1},
            {"ready_count": None, "unschedulable_count": None, "busy_count": 1},
        ):
            bp = {
                "nodepools": [{"name": "pool-1", "count": 2, "health": health}]
            }
            # Must NOT treat as all-unusable when usable_nodes > 0.
            self.assertFalse(
                validator.validate_boh_and_output(
                    bp,
                    None,
                    exit_code=1,
                    stderr="No valid nodes remain available for testing.",
                ).passed
            )
            # Must validate actual BoH results on exit_code=0.
            ok_boh = {
                "results": [{"test_name": "tpu-info", "status": "PASSED"}]
            }
            self.assertTrue(
                validator.validate_boh_and_output(
                    bp, ok_boh, exit_code=0
                ).passed
            )
            bad_boh = {
                "results": [{"test_name": "tpu-info", "status": "FAILED"}]
            }
            self.assertFalse(
                validator.validate_boh_and_output(
                    bp, bad_boh, exit_code=0
                ).passed
            )

    def test_nan_and_bool_rejected_and_empty_results_fail(self):
        validator = IntegrationValidator()
        self.assertFalse(
            validator.validate(
                ValidationContext(metrics={"bw": float("nan")}),
                {"metrics": {"bw": {"min": 10.0, "max": 20.0}}},
            ).passed
        )
        self.assertFalse(
            validator.validate(
                ValidationContext(metrics={"bw": False}),
                {"metrics": {"bw": {"max": 20.0}}},
            ).passed
        )
        self.assertFalse(
            validator.validate(
                ValidationContext(
                    degraded_links=[{"metrics": {"Bandwidth": float("nan")}}]
                ),
                {"degraded_links": [{"metrics": {"Bandwidth": 15.0}}]},
            ).passed
        )
        # Empty test_results with no scenarios must fail, not pass on exit 0.
        bp_empty = {"nodepools": [{"name": "p1", "count": 1}]}
        self.assertFalse(
            validator.validate_boh_and_output(
                bp_empty, {"report_id": "r1", "test_results": []}, exit_code=0
            ).passed
        )
        # Metadata-only scenario with missing result must fail.
        bp_meta = {
            "nodepools": [{"name": "p1", "count": 1}],
            "test_scenarios": [
                {"nodepool": "p1", "node_index": 0, "test": "tpu-info"}
            ],
        }
        self.assertFalse(
            validator.validate_boh_and_output(
                bp_meta, {"results": []}, exit_code=0
            ).passed
        )

    def test_default_path_rejects_missing_status_and_malformed_entries(self):
        validator = IntegrationValidator()
        bp = {"nodepools": [{"name": "p1", "count": 1}]}
        # Missing status must not default to PASSED.
        self.assertFalse(
            validator.validate_boh_and_output(
                bp, {"results": [{"test_name": "tpu-info"}]}, exit_code=0
            ).passed
        )
        # Non-dict BoH entry must fail rather than being silently skipped.
        self.assertFalse(
            validator.validate_boh_and_output(
                bp, {"results": ["not-a-dict"]}, exit_code=0
            ).passed
        )

    def test_malformed_scenarios_metrics_and_degraded_links_fail(self):
        validator = IntegrationValidator()
        ok_boh = {
            "results": [
                {
                    "test_name": "tpu-info",
                    "status": "PASSED",
                    "target_resources": [{"node_name": "node-1"}],
                }
            ]
        }
        # Non-list test_scenarios (e.g. missing YAML '-' prefix) must fail.
        self.assertFalse(
            validator.validate_boh_and_output(
                {
                    "nodepools": [{"name": "p1", "count": 1}],
                    "test_scenarios": {"test": "tpu-info", "outcome": "FAILED"},
                },
                ok_boh,
                exit_code=0,
            ).passed
        )
        # Non-dict item in test_scenarios must fail.
        self.assertFalse(
            validator.validate_boh_and_output(
                {
                    "nodepools": [{"name": "p1", "count": 1}],
                    "test_scenarios": ["not-a-dict"],
                },
                ok_boh,
                exit_code=0,
            ).passed
        )
        # YAML outcome: null must fail cleanly rather than raising.
        self.assertFalse(
            validator.validate_boh_and_output(
                {
                    "nodepools": [{"name": "p1", "count": 1}],
                    "test_scenarios": [
                        {
                            "nodepool": "p1",
                            "node_index": 0,
                            "test": "tpu-info",
                            "outcome": None,
                        }
                    ],
                },
                ok_boh,
                exit_code=0,
            ).passed
        )

        # Empty/typo threshold dicts and NaN==NaN exact matches must fail.
        ctx_bw = ValidationContext(metrics={"bw": 100.0})
        for bad_spec in ({}, {"maximum": 200.0}, {"min": None}):
            self.assertFalse(
                validator.validate(ctx_bw, {"metrics": {"bw": bad_spec}}).passed
            )
        ctx_nan = ValidationContext(metrics={"bw": float("nan")})
        self.assertFalse(
            validator.validate(
                ctx_nan, {"metrics": {"bw": float("nan")}}
            ).passed
        )
        self.assertFalse(
            validator.validate(
                ctx_nan, {"metrics": {"bw": {"exact": float("nan")}}}
            ).passed
        )

        # Non-dict metrics in check_degraded_links must fail cleanly, not crash.
        self.assertFalse(
            validator.validate(
                ValidationContext(
                    degraded_links=[{"metrics": {"Bandwidth": 10.0}}]
                ),
                {"degraded_links": [{"metrics": "bad"}]},
            ).passed
        )

        # Malformed degraded_links and endpoints must fail.
        link_boh = {
            "results": [
                {
                    "test_name": "nccl-pairwise",
                    "status": "FAILED",
                    "target_resources": [
                        {"node_name": "node-1"},
                        {"node_name": "node-2"},
                    ],
                    "metrics": [{"key": "Avg. Bus Bandwidth", "value": 10.0}],
                }
            ]
        }
        for bad_links in (
            None,
            [],
            {"source": {"nodepool": "p1", "node_index": 0}},
            [
                {
                    "source": {},
                    "target": {"nodepool": "p1", "node_index": 1},
                    "metrics": {"Bandwidth": 15.0},
                }
            ],
            [
                {
                    "source": {"node": "node-1"},
                    "metrics": {"Bandwidth": 15.0},
                }
            ],
            [
                {
                    "source": {"nodepool": "p1", "node_index": True},
                    "metrics": {"Bandwidth": 15.0},
                }
            ],
        ):
            self.assertFalse(
                validator.validate_boh_and_output(
                    {
                        "nodepools": [{"name": "p1", "count": 2}],
                        "test_scenarios": [
                            {
                                "test": "nccl-pairwise",
                                "degraded_links": bad_links,
                            }
                        ],
                    },
                    link_boh,
                    exit_code=0,
                ).passed
            )

        # Unrelated pairwise entries (node-1<->node-3 and node-2<->node-4)
        # must NOT satisfy a degraded_links expectation for node-1<->node-2.
        unrelated_pairs_boh = {
            "results": [
                {
                    "test_name": "nccl-pairwise",
                    "status": "FAILED",
                    "target_resources": [
                        {"node_name": "node-1"},
                        {"node_name": "node-3"},
                    ],
                    "metrics": [{"key": "Avg. Bus Bandwidth", "value": 100.0}],
                },
                {
                    "test_name": "nccl-pairwise",
                    "status": "FAILED",
                    "target_resources": [
                        {"node_name": "node-2"},
                        {"node_name": "node-4"},
                    ],
                    "metrics": [{"key": "Avg. Bus Bandwidth", "value": 100.0}],
                },
            ]
        }
        self.assertFalse(
            validator.validate_boh_and_output(
                {
                    "nodepools": [{"name": "p1", "count": 4}],
                    "test_scenarios": [
                        {
                            "test": "nccl-pairwise",
                            "outcome": "DEGRADED",
                            "degraded_links": [
                                {
                                    "source": {
                                        "nodepool": "p1",
                                        "node_index": 0,
                                    },
                                    "target": {
                                        "nodepool": "p1",
                                        "node_index": 1,
                                    },
                                    "metrics": {"Bandwidth": 200.0},
                                }
                            ],
                        }
                    ],
                },
                unrelated_pairs_boh,
                exit_code=0,
            ).passed
        )

    def _stream_ctx(self, metrics):
        return ValidationContext.from_boh_result(
            boh_match={
                "test_name": "stream",
                "status": "PASSED",
                "metrics": [{"key": k, "value": v} for k, v in metrics.items()],
            },
            target_scenario={"test": "stream", "nodepool": "gpu-pool"},
        )

    def test_stream_efficiency_calculation(self):
        """Verifies efficiency is derived from the achieved/peak bandwidth
        pair, for both the standardized and the legacy metric names.
        """
        cases = [
            (
                "standardized",
                {"Achieved Bandwidth": 2700.0, "Peak Bandwidth": 3000.0},
                0.9,
            ),
            (
                "legacy",
                {"Rate": 2400.0, "PEAK Bandwidth": 3000.0},
                0.8,
            ),
            (
                "mixed_precedence",
                {
                    "Achieved Bandwidth": 2700.0,
                    "Peak Bandwidth": 3000.0,
                    "Rate": 1500.0,
                    "PEAK Bandwidth": 3000.0,
                },
                0.9,
            ),
        ]

        validator = IntegrationValidator()
        for name, metrics, expected in cases:
            with self.subTest(keys=name):
                ctx = self._stream_ctx(metrics)
                self.assertIn("efficiency", ctx.metrics)
                self.assertAlmostEqual(ctx.metrics["efficiency"], expected)

                report = validator.validate(
                    ctx,
                    {
                        "outcome": "PASSED",
                        "metrics": {"efficiency": {"min": expected}},
                    },
                )
                self.assertTrue(report.passed)

    def test_stream_efficiency_zero_peak(self):
        """A zero peak bandwidth must not raise or emit a bogus efficiency."""
        ctx = self._stream_ctx(
            {"Achieved Bandwidth": 2700.0, "Peak Bandwidth": 0.0}
        )
        self.assertNotIn("efficiency", ctx.metrics)

    def test_stream_efficiency_non_numeric_falls_back_to_legacy(self):
        """An unparsable standardized value falls back to the legacy key."""
        ctx = self._stream_ctx(
            {
                "Achieved Bandwidth": "N/A",
                "Rate": 2400.0,
                "Peak Bandwidth": 3000.0,
            }
        )
        self.assertIn("efficiency", ctx.metrics)
        self.assertAlmostEqual(ctx.metrics["efficiency"], 0.8)


class TestIntegrationTestUtil(unittest.TestCase):
    """Tests for integration test utility functions."""

    def test_get_latest_boh_empty_registry(self):
        """Ensures get_latest_boh safely handles empty registry."""
        with mock.patch(
            "chs.utils.app_data.ChsAppData.get_latest_run_id"
        ) as mock_get:
            mock_get.side_effect = ex.NoPreviousRunsFoundException("No runs")
            boh, path = get_latest_boh()
            self.assertIsNone(boh)
            self.assertIsNone(path)

    def test_get_latest_boh_explicit_run_id(self):
        """Ensures get_latest_boh resolves specific run_id."""
        with (
            mock.patch(
                "chs.utils.app_data.ChsAppData.resolve_run_id"
            ) as mock_resolve,
            mock.patch(
                "chs.utils.app_data.ChsAppData.get_workspaces_dir"
            ) as mock_dir,
            mock.patch("os.path.exists") as mock_exists,
            mock.patch(
                "builtins.open",
                mock.mock_open(read_data='{"status": "PASSED"}'),
            ),
        ):
            mock_resolve.return_value = "ws-run-1"
            mock_dir.return_value = "/tmp/workspaces"
            mock_exists.return_value = True

            boh, path = get_latest_boh(run_id="run-1")
            self.assertEqual(boh, {"status": "PASSED"})
            self.assertEqual(
                path, "/tmp/workspaces/ws-run-1/bill_of_health.json"
            )
            mock_resolve.assert_called_once_with("run-1")

    def test_validate_integration_run_unusable_pools_without_boh(self):
        """Ensures validate_integration_run passes when all pools are unusable
        and no run or BOH was generated.
        """
        blueprint_config = {
            "nodepools": [
                {
                    "name": "tpu-v6e-pool-01",
                    "count": 2,
                    "health": {
                        "ready_count": 0,
                        "unschedulable_count": 2,
                        "busy_count": 0,
                    },
                },
                {
                    "name": "tpu-v6e-pool-02",
                    "count": 2,
                    "health": {
                        "ready_count": 1,
                        "unschedulable_count": 1,
                        "busy_count": 1,
                    },
                },
            ]
        }
        stdout = ""
        stderr = (
            "Skipped 4 node(s) due to unavailable or busy state.\n"
            "No valid nodes remain available for testing."
        )

        with mock.patch(
            "chs.utils.app_data.ChsAppData.get_latest_run_id"
        ) as mock_get:
            mock_get.side_effect = ex.NoPreviousRunsFoundException("No runs")
            report = validate_integration_run(
                blueprint_config, exit_code=1, stdout=stdout, stderr=stderr
            )
            self.assertTrue(report.passed)
            self.assertEqual(
                report.results[0].check_name, "execution_failure_expected"
            )


if __name__ == "__main__":
    unittest.main()
