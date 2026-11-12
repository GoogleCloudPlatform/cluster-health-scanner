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

"""Tests that error-detector findings reach the reports.

The gemm, stream and tpu-collectives validation filters keep only their
headline metric. Errors must still be reported, and a gemm crash must stay
FAILED instead of turning into UNKNOWN.
"""

import ast
import os
import tempfile
import unittest

import yaml

from chs.core import report_data
from chs.core.plugin_manager import PluginManager
from chs.core.summary_aggregator import aggregate_boh_summary
from chs.core.utils.rendering import is_event_metric
from chs.html_generator import HtmlReportGenerator
from chs.protos import bill_of_health_pb2 as pb
from chs.tests.gemm import GemmPlugin

NODE = "node-1"
MET = pb.RESULT_STATUS_SUCCESS


def _result(test_name, status, nodes=(NODE,), test_level="check"):
    res = pb.TestResult(
        test_name=test_name, test_level=test_level, result_status=status
    )
    for n in nodes:
        res.target_resources.add(node_name=n)
    return res


def _metric(res, key, number=None, context="", vc_status=None, text=None):
    m = res.metrics.add(key=key)
    if number is not None:
        m.value.number_value = number
    if text is not None:
        m.value.string_value = text
    m.metadata.fields["context"].string_value = context
    if vc_status is not None:
        m.validation_criteria.name = "performance"
        m.validation_criteria.comparator = pb.Comparator.COMPARATOR_GTE
        m.validation_criteria.expected_value.number_value = 1.0
        m.validation_criteria.result_status = vc_status
    return m


def _boh(*results):
    boh = pb.BillOfHealth(report_id="b581267742")
    boh.test_results.extend(results)
    return boh


def _events(boh):
    summary = aggregate_boh_summary(boh)
    return sorted((e.node, e.category) for e in summary.errors_and_warnings)


def _stream_with_xid():
    """Bug repro 2: passing bandwidth plus an Xid 31 ECC error."""
    res = _result("stream", pb.RESULT_STATUS_SUCCESS)
    _metric(res, "Achieved Bandwidth", 2900.0, "Triad GPU0", MET)
    _metric(res, "Achieved Bandwidth", 2800.0, "Triad GPU1", MET)
    _metric(res, "Hardware Error Detected", text="Xid 31")
    return res


def _gemm_oom(node="node-2", status=pb.RESULT_STATUS_FAILED):
    """Bug repro 1: gemm OOM crash with no performance numbers."""
    res = _result("gemm", status, nodes=(node,))
    _metric(res, "Host OOM Error Detected", text="out of memory")
    return res


def _tpu_collectives_with_errors():
    """Bug repro 3: contextless and non-first-node error metrics."""
    res = _result(
        "tpu-collectives",
        pb.RESULT_STATUS_SUCCESS,
        nodes=("node-0", "node-1"),
        test_level="all_gather",
    )
    _metric(res, "Peak Bandwidth (median)", 160.0, "node-0,peak,1", MET)
    _metric(res, "Peak Bandwidth (median)", 150.0, "node-1,peak,1", MET)
    _metric(res, "TPU OOM Error Detected", text="a")
    _metric(res, "Profiler Error Detected", context="node-1", text="b")
    return res


class ErrorEventsTest(unittest.TestCase):
    def test_stream_error_is_reported_and_test_still_passes(self):
        summary = aggregate_boh_summary(_boh(_stream_with_xid()))
        self.assertEqual(
            [(e.node, e.category) for e in summary.errors_and_warnings],
            [(NODE, "Hardware")],
        )
        self.assertEqual(summary.test_summaries[0].met_threshold, 1)

    def test_gemm_crash_error_is_reported(self):
        self.assertEqual(_events(_boh(_gemm_oom())), [("node-2", "Host OOM")])

    def test_tpu_collectives_routes_pod_errors_and_broadcasts_contextless(self):
        self.assertEqual(
            _events(_boh(_tpu_collectives_with_errors())),
            [
                ("node-0", "TPU OOM"),
                ("node-1", "Profiler"),
                ("node-1", "TPU OOM"),
            ],
        )

    def test_unfiltered_plugin_errors_reported_once(self):
        res = _result("nccl-cluster", pb.RESULT_STATUS_SUCCESS)
        _metric(res, "Network Error Detected", text="ibv timeout")
        self.assertEqual(_events(_boh(res)), [(NODE, "Network")])

    def test_same_error_from_every_pod_is_one_row_per_node(self):
        res = _result(
            "tpu-collectives",
            pb.RESULT_STATUS_FAILED,
            nodes=("node-0", "node-1"),
            test_level="all_gather",
        )
        for node in ("node-0", "node-1"):
            _metric(res, "TPU OOM Error Detected", context=node, text=node)

        summary = aggregate_boh_summary(_boh(res))
        self.assertEqual(
            sorted(
                (e.node, e.category, e.message)
                for e in summary.errors_and_warnings
            ),
            [
                ("node-0", "TPU OOM", "node-0"),
                ("node-1", "TPU OOM", "node-1"),
            ],
        )

    def test_html_report_shows_events_and_crash_status(self):
        data = HtmlReportGenerator().generate_report_data(
            _boh(_stream_with_xid(), _gemm_oom())
        )
        self.assertEqual(data["summary"]["potential_errors_count"], 2)
        nodes = {n["node_name"]: n for n in data["node_insights"]}
        self.assertTrue(nodes[NODE]["has_potential_errors"])
        self.assertEqual(nodes[NODE]["status"], "HEALTHY")
        self.assertEqual(
            nodes[NODE]["tests"][0]["status_str"], "✓ MET THRESHOLD"
        )
        self.assertTrue(nodes["node-2"]["has_potential_errors"])
        self.assertEqual(
            nodes["node-2"]["tests"][0]["status_str"], "✕ FAILED TO EXECUTE"
        )


class GemmCrashStatusTest(unittest.TestCase):
    def test_non_success_status_kept_without_median(self):
        for status in (
            pb.RESULT_STATUS_FAILED,
            pb.RESULT_STATUS_TIMEOUT,
            pb.RESULT_STATUS_CANCELLED,
            pb.RESULT_STATUS_DEADLINE,
        ):
            with self.subTest(status=pb.ResultStatus.Name(status)):
                out = GemmPlugin()._filter_validation_results(
                    [_gemm_oom(NODE, status)], [NODE]
                )
                self.assertEqual(out[0].result_status, status)

    def test_success_without_median_still_unknown(self):
        res = _result("gemm", pb.RESULT_STATUS_SUCCESS)
        _metric(res, "Value", 500.0, context="GPU0")
        out = GemmPlugin()._filter_validation_results([res], [NODE])
        self.assertEqual(out[0].result_status, pb.RESULT_STATUS_UNKNOWN)

    def test_median_still_decides_status(self):
        res = _result("gemm", pb.RESULT_STATUS_FAILED)
        _metric(res, "Value", 510.0, context="MEDIAN", vc_status=MET)
        out = GemmPlugin()._filter_validation_results([res], [NODE])
        self.assertEqual(out[0].result_status, pb.RESULT_STATUS_SUCCESS)


def _node_statuses(*results):
    data = HtmlReportGenerator().generate_report_data(_boh(*results))
    return {n["node_name"]: n["status"] for n in data["node_insights"]}


class NodeStatusRulesTest(unittest.TestCase):
    def _single_node(self, status, *metrics):
        res = _result("tpu-hbm-stress", status)
        for key, kwargs in metrics:
            _metric(res, key, **kwargs)
        return _node_statuses(res)[NODE]

    def test_status_of_a_single_node_test(self):
        error = ("TPU OOM Error Detected", {"text": "oom"})
        sdc = ("TPU SDC Error Detected", {"text": "SDC (Bit flips) Detected"})
        warning = ("Runtime Warning Detected", {"text": "slow"})
        timeout_err = ("Timeout Error Detected", {"text": "timed out"})
        env_err = (
            "TPU Environment / Configuration Error Detected",
            {"text": "command not found"},
        )
        profiler_err = (
            "Profiler Error Detected",
            {"text": "profiler runtime"},
        )
        bench_fail = (
            "TPU Benchmark Failure Detected",
            {"text": "Benchmark 'gemm' failed: TypeError"},
        )
        unlisted_err = ("Some New Error Detected", {"text": "new error"})
        met = ("bandwidth", {"number": 2.0, "vc_status": MET})
        failed = pb.RESULT_STATUS_FAILED
        for case, status, metrics, expected in (
            ("error, no metric", failed, [error], "DEGRADED"),
            ("no error, no metric", failed, [], "INCOMPLETE"),
            ("warning, no metric", failed, [warning], "INCOMPLETE"),
            (
                "timeout detector, no metric",
                failed,
                [timeout_err],
                "INCOMPLETE",
            ),
            ("env/config error, no metric", failed, [env_err], "INCOMPLETE"),
            ("profiler error, no metric", failed, [profiler_err], "INCOMPLETE"),
            (
                "bench fail wrapper, no metric",
                failed,
                [bench_fail],
                "INCOMPLETE",
            ),
            (
                "unlisted new error, no metric",
                failed,
                [unlisted_err],
                "INCOMPLETE",
            ),
            ("error, metric met", MET, [error, met], "HEALTHY"),
            ("sdc, metric met", MET, [sdc, met], "DEGRADED"),
            ("sdc, no metric", failed, [sdc], "DEGRADED"),
            (
                "sdc on timeout",
                pb.RESULT_STATUS_TIMEOUT,
                [sdc],
                "DEGRADED",
            ),
            (
                "timeout with error",
                pb.RESULT_STATUS_TIMEOUT,
                [error],
                "INCOMPLETE",
            ),
        ):
            with self.subTest(case=case):
                self.assertEqual(self._single_node(status, *metrics), expected)

    def test_sdc_outcome_preserves_metrics_and_blocks_tiering_clear(self):
        res = _result("tpu-network-stress", MET)
        _metric(res, "Bandwidth", 154.03, context=NODE, vc_status=MET)
        _metric(
            res,
            "TPU SDC Error Detected",
            context=NODE,
            text="Host: node-1 | Axis: X | FAILED: SDC (Bit flips) Detected",
        )
        data = HtmlReportGenerator().generate_report_data(_boh(res))
        node_info = data["node_insights"][0]
        self.assertEqual(node_info["status"], "DEGRADED")
        self.assertFalse(node_info["has_threshold_breach"])
        self.assertEqual(
            node_info["tests"][0]["status_str"], "✕ ERROR DETECTED"
        )
        self.assertFalse(node_info["tests"][0]["is_met"])
        self.assertEqual(
            data["validation_tables"][0]["rows"][0]["value"], 154.03
        )

        # SDC on a tier-2 test must not clear a tier-1 failure.
        tier1 = _result("tier1-test", pb.RESULT_STATUS_FAILED)
        _metric(
            tier1,
            "Throughput",
            0.5,
            context=NODE,
            vc_status=pb.RESULT_STATUS_FAILED,
        )
        tier2 = _result("tier2-test", MET)
        _metric(tier2, "Bandwidth", 154.03, context=NODE, vc_status=MET)
        _metric(
            tier2,
            "TPU SDC Error Detected",
            context=NODE,
            text="SDC (Bit flips) Detected",
        )
        (health,) = report_data.node_health(
            _boh(tier1, tier2),
            PluginManager(),
            {"tier1-test": ["tier2-test"]},
        )
        self.assertEqual(health.status, report_data.NodeStatus.DEGRADED)
        self.assertTrue(health.has_threshold_breach)
        outcomes = {t.canonical_name: t.outcome for t in health.tests}
        self.assertEqual(outcomes["tier2-test"], report_data.TestOutcome.ERROR)

    def test_error_only_degraded_node_does_not_set_has_threshold_breach(self):
        res = _result("tpu-hbm-stress", pb.RESULT_STATUS_FAILED)
        _metric(
            res,
            "TPU Hardware / Driver / Network Error Detected",
            context=NODE,
            text="TPU device reset",
        )
        data = HtmlReportGenerator().generate_report_data(_boh(res))
        node_info = data["node_insights"][0]
        self.assertEqual(node_info["status"], "DEGRADED")
        self.assertFalse(node_info["has_threshold_breach"])

    def test_degradation_yaml_matches_defined_detector_foms(self):
        modifiers_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "src",
            "chs",
            "repos",
            "modifiers",
        )
        expected_degrading = set()
        expected_always = set()
        for detector in (
            "tpu-error-detector",
            "generic-error-detector",
            "nccl-error-detector",
            "dcgm-error-detector",
        ):
            mod_path = os.path.join(modifiers_dir, detector, "modifier.py")
            yaml_path = os.path.join(
                modifiers_dir, detector, "degradation.yaml"
            )
            with open(mod_path) as f:
                tree = ast.parse(f.read())
            defined_foms = {
                ast.literal_eval(node.args[0])
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "figure_of_merit"
                and node.args
            }
            with open(yaml_path) as f:
                cfg = yaml.safe_load(f) or {}
            degrading = set(cfg.get("degrading") or ())
            always = set(cfg.get("always_degrading") or ())
            with self.subTest(detector=detector):
                self.assertLessEqual(degrading, defined_foms)
                self.assertLessEqual(always, defined_foms)
                self.assertTrue(degrading.isdisjoint(always))
            expected_degrading.update(degrading)
            expected_always.update(always)

        loaded_degrading, loaded_always = report_data._degradation_foms()
        self.assertEqual(loaded_degrading, frozenset(expected_degrading))
        self.assertEqual(loaded_always, frozenset(expected_always))
        self.assertTrue(loaded_degrading)
        self.assertIn("TPU SDC Error Detected", loaded_always)

    def test_collectives_pod_error_only_degrades_the_failing_node(self):
        nodes = ("node-0", "node-1", "node-2", "node-3")
        collectives = _result(
            "tpu-collectives",
            pb.RESULT_STATUS_FAILED,
            nodes=nodes,
            test_level="all_gather",
        )
        _metric(
            collectives, "TPU OOM Error Detected", context="node-1", text="oom"
        )
        network = _result("tpu-network-stress", MET, nodes=nodes)
        for node in nodes:
            _metric(network, "Bandwidth", 150.0, node, MET)

        self.assertEqual(
            _node_statuses(collectives, network),
            {
                "node-0": "INCOMPLETE",
                "node-1": "DEGRADED",
                "node-2": "INCOMPLETE",
                "node-3": "INCOMPLETE",
            },
        )
        self.assertEqual(
            _events(_boh(collectives, network)),
            [("node-1", "TPU OOM")],
        )

    def test_collectives_contextless_error_stays_incomplete_but_is_reported(
        self,
    ):
        nodes = ("node-0", "node-1")
        collectives = _result(
            "tpu-collectives",
            pb.RESULT_STATUS_FAILED,
            nodes=nodes,
            test_level="all_gather",
        )
        _metric(collectives, "TPU OOM Error Detected", context="", text="oom")
        network = _result("tpu-network-stress", MET, nodes=nodes)
        for node in nodes:
            _metric(network, "Bandwidth", 150.0, node, MET)

        self.assertEqual(
            _node_statuses(collectives, network),
            {"node-0": "INCOMPLETE", "node-1": "INCOMPLETE"},
        )
        self.assertEqual(
            _events(_boh(collectives, network)),
            [("node-0", "TPU OOM"), ("node-1", "TPU OOM")],
        )

    def test_multinode_unmatched_named_context_is_dropped(self):
        nodes = ("node-0", "node-1")
        collectives = _result(
            "tpu-collectives",
            pb.RESULT_STATUS_FAILED,
            nodes=nodes,
            test_level="all_gather",
        )
        _metric(
            collectives,
            "TPU OOM Error Detected",
            context="node-other",
            text="oom",
        )
        self.assertEqual(
            _node_statuses(collectives),
            {"node-0": "INCOMPLETE", "node-1": "INCOMPLETE"},
        )
        self.assertEqual(_events(_boh(collectives)), [])

    def test_is_event_metric_uses_origin_with_key_fallback(self):
        detector_metric = pb.Metric(key="Custom Detector Signal")
        detector_metric.metadata.fields[
            "origin"
        ].string_value = "tpu-error-detector"
        self.assertTrue(is_event_metric(detector_metric))

        app_metric = pb.Metric(key="Thermal Warning Count")
        app_metric.metadata.fields["origin"].string_value = "tpu-gemm"
        self.assertFalse(is_event_metric(app_metric))

        legacy_metric = pb.Metric(key="TPU OOM Error Detected")
        self.assertTrue(is_event_metric(legacy_metric))

    def test_multinode_unfiltered_pod_error_only_degrades_the_failing_node(
        self,
    ):
        nodes = ("node-0", "node-1")
        stress = _result(
            "tpu-network-stress",
            pb.RESULT_STATUS_FAILED,
            nodes=nodes,
        )
        _metric(
            stress,
            "TPU SDC Error Detected",
            context="node-1",
            text="SDC (Bit flips) Detected",
        )

        self.assertEqual(
            _node_statuses(stress),
            {"node-0": "INCOMPLETE", "node-1": "DEGRADED"},
        )

    def test_html_suite_card_matches_error_degraded_nodes(self):
        # 1) OOM crash with no metrics -> 1 DEGRADED (not MISSING METRICS).
        results_oom = []
        for i in range(4):
            node = f"node-{i}"
            if i == 0:
                res = _result(
                    "tpu-hbm-stress", pb.RESULT_STATUS_FAILED, nodes=(node,)
                )
                _metric(res, "TPU OOM Error Detected", context=node, text="oom")
            else:
                res = _result("tpu-hbm-stress", MET, nodes=(node,))
                _metric(res, "Bandwidth", 1500.0, context=node, vc_status=MET)
            results_oom.append(res)
        data = HtmlReportGenerator().generate_report_data(_boh(*results_oom))
        card = data["test_suite_breakdown"][0]
        self.assertEqual(card["status_badge"], "1 DEGRADED")
        self.assertEqual(card["badge_style"], "badge-degraded")
        self.assertEqual(
            card["ratio_str"], "3 / 3 evaluated nodes met threshold (4 total)"
        )

        # 2) SDC with passing metric -> 1 DEGRADED and 3 / 4 met threshold,
        # while measured bandwidth remains in validation_tables.
        results_sdc = []
        for i in range(4):
            node = f"node-{i}"
            res = _result("tpu-network-stress", MET, nodes=(node,))
            _metric(res, "Bandwidth", 154.03, context=node, vc_status=MET)
            if i == 0:
                _metric(
                    res,
                    "TPU SDC Error Detected",
                    context=node,
                    text="SDC (Bit flips) Detected",
                )
            results_sdc.append(res)
        data = HtmlReportGenerator().generate_report_data(_boh(*results_sdc))
        card = data["test_suite_breakdown"][0]
        self.assertEqual(card["status_badge"], "1 DEGRADED")
        self.assertEqual(card["badge_style"], "badge-degraded")
        self.assertEqual(card["ratio_str"], "3 / 4 nodes met threshold")
        self.assertEqual(len(data["validation_tables"][0]["rows"]), 4)

        # 3) Mixed: 1 threshold breach + 1 OOM crash + 2 healthy -> 2 DEGRADED.
        slow = _result(
            "tpu-hbm-stress", pb.RESULT_STATUS_FAILED, nodes=("node-1",)
        )
        _metric(
            slow,
            "Bandwidth",
            50.0,
            context="node-1",
            vc_status=pb.RESULT_STATUS_FAILED,
        )
        mixed = [results_oom[0], slow, results_oom[2], results_oom[3]]
        data = HtmlReportGenerator().generate_report_data(_boh(*mixed))
        card = data["test_suite_breakdown"][0]
        self.assertEqual(card["status_badge"], "2 DEGRADED")
        self.assertEqual(card["badge_style"], "badge-degraded")

        # 4) Missing metrics with NO degrading error -> stays MISSING METRICS.
        no_err = _result(
            "tpu-hbm-stress", pb.RESULT_STATUS_FAILED, nodes=("node-0",)
        )
        data = HtmlReportGenerator().generate_report_data(
            _boh(no_err, results_oom[1], results_oom[2], results_oom[3])
        )
        card = data["test_suite_breakdown"][0]
        self.assertEqual(card["status_badge"], "1 MISSING METRICS")
        self.assertEqual(card["badge_style"], "badge-slate")


class TestsWithoutThresholdsTest(unittest.TestCase):
    """Reports of a test no threshold applies to, like tpu-dcn-collectives."""

    @staticmethod
    def _dcn(node, *, bandwidth=None, error=None):
        res = _result(
            "tpu-dcn-collectives",
            pb.RESULT_STATUS_UNKNOWN,
            nodes=(node,),
            test_level="dcn_all_reduce",
        )
        if bandwidth is not None:
            _metric(
                res, "Peak Bandwidth per host (median)", bandwidth, context=node
            )
        if error is not None:
            _metric(res, "TPU OOM Error Detected", context=node, text=error)
        return res

    def test_a_host_without_thresholds_is_neither_met_nor_failed(self):
        data = HtmlReportGenerator().generate_report_data(
            _boh(self._dcn(NODE, bandwidth=290.0))
        )

        node_info = data["node_insights"][0]
        self.assertEqual(node_info["status"], "HEALTHY")
        (test,) = node_info["tests"]
        self.assertEqual(test["status_str"], "• EXECUTED (No thresholds set)")
        self.assertFalse(test["is_met"])
        self.assertTrue(test["no_threshold"])

    def test_a_test_with_thresholds_is_not_flagged(self):
        res = _result("tpu-hbm", MET)
        _metric(res, "Bandwidth (median)", 1200.0, context=NODE, vc_status=MET)

        data = HtmlReportGenerator().generate_report_data(_boh(res))

        (test,) = data["node_insights"][0]["tests"]
        self.assertTrue(test["is_met"])
        self.assertFalse(test["no_threshold"])

    def test_the_page_shows_such_hosts_as_healthy_in_neutral_grey(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "boh.html")
            HtmlReportGenerator().save_html(
                _boh(self._dcn(NODE, bandwidth=290.0)), path
            )
            with open(path) as f:
                page = f.read()

        self.assertIn("(t.is_met || t.no_threshold) && !hasTestBreach", page)
        self.assertIn("t.no_threshold ? 'text-slate-600 font-bold'", page)
        # The detailed reports' Healthy filter reads the same flag.
        self.assertIn("no_threshold: t.no_threshold", page)
        self.assertIn("(ts.is_met || ts.no_threshold) && !ts.has_breach", page)

    def test_a_host_that_only_logged_errors_did_not_execute(self):
        boh = _boh(
            self._dcn("node-0", bandwidth=290.0),
            self._dcn("node-1", error="transient OOM"),
        )

        (summary,) = aggregate_boh_summary(boh).test_summaries
        self.assertTrue(summary.group_has_no_thresholds)
        self.assertEqual(summary.failed_to_execute, 1)
        self.assertEqual(summary.failed_to_execute_resources, ["node-1"])
        card = HtmlReportGenerator().generate_report_data(boh)[
            "test_suite_breakdown"
        ][0]
        self.assertEqual(
            card["ratio_str"], "1 / 2 nodes executed (No thresholds set)"
        )


if __name__ == "__main__":
    unittest.main()
