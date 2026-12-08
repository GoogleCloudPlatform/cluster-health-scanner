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

"""Integration tests for K8s timeouts, pod failures, and startup errors."""

import contextlib
from pathlib import Path
import re
import time

import pytest

from chs.constants import (
    GANG_SCHEDULING_TIMEOUT_SECONDS,
    K8S_JOB_STARTUP_BUDGET_SEC,
    STOP_ON_POD_FAILURE_ANNOTATION,
)
from chs.core.report_data import NodeStatus
from chs.protos import bill_of_health_pb2 as pb
from chs.schedulers import kubernetes as k8s_scheduler
from chs.utils.lifecycle import ReasonCode
from tests.integration.mocks.mock_utils import (
    PodAction,
    resolve_node_mapping,
    set_pod_actions,
)
from tests.integration.mocks.output_generator import RambleOutputGenerator
from tests.integration.test_utils import boh_assertions
from tests.integration.test_utils import chs_cluster_state as cluster_state
from tests.integration.test_utils import integration_test_util as test_utils

TPU_CONFIG = "scenarios/tpu7x_two_healthy_pools.yaml"
SMALL_POOL = "tpu-v7-pool-01"
LARGE_POOL = "tpu-v7-pool-02"
_JOB_DEADLINE_MARGIN_SEC = 60


@pytest.fixture(scope="class")
def tpu_cluster():
    return test_utils.provision_kind_cluster(TPU_CONFIG)


def _run_tpu(
    cluster: dict,
    tests: str,
    nodepool: str,
    run_id: str,
    tmp_path: Path,
    *,
    job_mutator=None,
    captured_manifests=None,
) -> Path:
    code, out, actual_id, ws = test_utils.run_mocked_chs(
        cluster,
        [
            "run",
            "--tests",
            tests,
            "--nodepools",
            nodepool,
            "--run-id",
            run_id,
            "--storage-path",
            str(tmp_path),
            "-y",
        ],
        job_mutator=job_mutator,
        captured_manifests=captured_manifests,
    )
    assert code == 0, out
    assert actual_id and ws, f"Missing workspace for {run_id}:\n{out}"
    cluster_state.assert_run_left_nothing_behind(run_id)
    return ws


def _jobs_in(docs: list[dict]) -> list[dict]:
    return [d for d in docs if d.get("kind") == "Job"]


def _results_by_node(
    boh: pb.BillOfHealth, test_name: str
) -> dict[str, pb.TestResult]:
    results: dict[str, pb.TestResult] = {}
    for tr in boh.test_results:
        if tr.test_name != test_name:
            continue
        for target in tr.target_resources:
            assert (
                target.node_name not in results
            ), f"Duplicate TestResult for {test_name} on {target.node_name}"
            results[target.node_name] = tr
    return results


def _reason_code(tr: pb.TestResult) -> str:
    field = tr.metadata.fields.get("reason_code")
    return field.string_value if field else ""


def _read_test_log_files(ws_path: Path, test_name: str) -> list[str]:
    logs = sorted((ws_path / "experiments" / test_name).rglob("*.out"))
    return [p.read_text(errors="replace") for p in logs]


def _read_test_logs(ws_path: Path, test_name: str) -> str:
    return "\n".join(_read_test_log_files(ws_path, test_name))


def _mutate_image_pull(job: dict) -> None:
    for c in job["spec"]["template"]["spec"]["containers"]:
        c["image"] = "127.0.0.1:1/chs-nonexistent/image:bad"
        c["imagePullPolicy"] = "Always"


def _mutate_slow_init(job: dict) -> None:
    job["spec"]["activeDeadlineSeconds"] = 120
    job["spec"]["template"]["spec"]["initContainers"] = [
        {
            "name": "slow-init",
            "image": "alpine:latest",
            "imagePullPolicy": "IfNotPresent",
            "command": ["sleep", "60"],
        }
    ]


def _mutate_unschedulable(job: dict) -> None:
    job["spec"]["activeDeadlineSeconds"] = 120
    job["spec"]["template"]["spec"]["nodeSelector"] = {
        "chs-integration/nonexistent": "true"
    }


@pytest.mark.tpu
class TestTimeoutsAndStartupFailures:
    """Real Kind lifecycle coverage for timeouts and startup failure causes."""

    def test_rendered_job_templates_enforce_timeouts_and_failure_policy(
        self, tpu_cluster, tmp_path
    ):
        captured: dict[str, list[list[dict]]] = {}
        _run_tpu(
            tpu_cluster,
            "tpu-hbm,tpu-collectives",
            SMALL_POOL,
            "tpl-check",
            tmp_path,
            captured_manifests=captured,
        )

        overhead = (
            GANG_SCHEDULING_TIMEOUT_SECONDS
            + K8S_JOB_STARTUP_BUDGET_SEC
            + _JOB_DEADLINE_MARGIN_SEC
        )
        hbm_job = _jobs_in(captured["tpu-hbm"][0])[0]
        assert hbm_job["spec"]["backoffLimitPerIndex"] == 0
        assert STOP_ON_POD_FAILURE_ANNOTATION not in (
            hbm_job["metadata"].get("annotations") or {}
        )
        hbm_cmd = "\n".join(
            hbm_job["spec"]["template"]["spec"]["containers"][0]["command"]
        )
        timeout_match = re.search(r"timeout --kill-after=10 (\d+)\b", hbm_cmd)
        assert timeout_match, f"Missing timeout wrapper in command:\n{hbm_cmd}"
        assert "CHS_EXIT_CODE=124" in hbm_cmd
        assert (
            hbm_job["spec"]["activeDeadlineSeconds"]
            == int(timeout_match.group(1)) + overhead
        )

        coll_job = _jobs_in(captured["tpu-collectives"][0])[0]
        assert coll_job["spec"]["backoffLimitPerIndex"] == 0
        assert (coll_job["metadata"].get("annotations") or {}).get(
            STOP_ON_POD_FAILURE_ANNOTATION
        ) == "true"

    def test_single_host_partial_timeout_keeps_sibling_results_and_logs(
        self, tpu_cluster, tmp_path
    ):
        pool_nodes = resolve_node_mapping()[LARGE_POOL]
        timed_out_node, healthy_nodes = pool_nodes[0], set(pool_nodes[1:])
        healthy_log = RambleOutputGenerator(
            tpu_cluster["_config_path_str"]
        ).populate_hbm_logs(None)

        def mutate(test_name: str, docs: list[dict]) -> None:
            if test_name != "tpu-hbm":
                return
            set_pod_actions(
                docs,
                {
                    timed_out_node: PodAction(
                        stdout="HOST {node}: partial-before-timeout\n",
                        exit_code=124,
                        sleep_sec=2,
                    )
                },
                PodAction(stdout=healthy_log, exit_code=0, sleep_sec=6),
            )

        ws = _run_tpu(
            tpu_cluster,
            "tpu-hbm",
            LARGE_POOL,
            "partial-to",
            tmp_path,
            job_mutator=mutate,
        )
        assert "partial-before-timeout" in _read_test_logs(ws, "tpu-hbm")

        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        by_node = _results_by_node(reports.boh, "tpu-hbm")
        assert by_node[timed_out_node].result_status == pb.RESULT_STATUS_TIMEOUT
        assert _reason_code(by_node[timed_out_node]) == ""
        assert reports.statuses[timed_out_node] == NodeStatus.INCOMPLETE
        for node in healthy_nodes:
            assert by_node[node].result_status == pb.RESULT_STATUS_SUCCESS
            assert reports.statuses[node] == NodeStatus.HEALTHY

    def test_single_host_full_timeout(self, tpu_cluster, tmp_path):
        pool_nodes = resolve_node_mapping()[SMALL_POOL]

        def mutate(test_name: str, docs: list[dict]) -> None:
            if test_name == "tpu-hbm":
                set_pod_actions(
                    docs,
                    {},
                    PodAction(
                        stdout="HOST {node}: timed out\n",
                        exit_code=124,
                        sleep_sec=2,
                    ),
                )

        ws = _run_tpu(
            tpu_cluster,
            "tpu-hbm",
            SMALL_POOL,
            "full-to",
            tmp_path,
            job_mutator=mutate,
        )
        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        by_node = _results_by_node(reports.boh, "tpu-hbm")
        for node in pool_nodes:
            assert by_node[node].result_status == pb.RESULT_STATUS_TIMEOUT
            assert _reason_code(by_node[node]) == ""
            assert reports.statuses[node] == NodeStatus.INCOMPLETE

    def test_whole_slice_stops_early_and_preserves_logs_on_pod_failure(
        self, tpu_cluster, tmp_path
    ):
        pool_nodes = resolve_node_mapping()[SMALL_POOL]
        failing_node, peer_node = pool_nodes[0], pool_nodes[1]

        def mutate(test_name: str, docs: list[dict]) -> None:
            if test_name != "tpu-collectives":
                return
            set_pod_actions(
                docs,
                {
                    failing_node: PodAction(
                        stdout=(
                            "HOST {node}: jax.errors.JaxRuntimeError: "
                            "XlaRuntimeError: XLA compiler failed to compile\n"
                        ),
                        exit_code=1,
                        sleep_sec=5,
                    )
                },
                PodAction(
                    stdout="HOST {node}: peer-alive-before-stop\n",
                    exit_code=0,
                    sleep_sec=0,
                    post_sleep_sec=60,
                    post_stdout="HOST {node}: peer-finished-full-sleep\n",
                ),
            )

        started = time.monotonic()
        ws = _run_tpu(
            tpu_cluster,
            "tpu-collectives",
            SMALL_POOL,
            "slice-fail",
            tmp_path,
            job_mutator=mutate,
        )
        assert time.monotonic() - started < 60

        workload_logs = _read_test_log_files(ws, "tpu-collectives")
        assert len(workload_logs) == 1, (
            f"Expected 1 tpu-collectives workload log, got "
            f"{len(workload_logs)}"
        )
        for saved_log in workload_logs:
            assert f"CHS_POD_NODE:{failing_node}" in saved_log
            assert f"CHS_POD_NODE:{peer_node}" in saved_log
            assert "peer-alive-before-stop" in saved_log
            assert "peer-finished-full-sleep" not in saved_log

        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        assert reports.statuses[failing_node] == NodeStatus.DEGRADED
        assert reports.statuses[peer_node] == NodeStatus.INCOMPLETE
        assert {
            e["node"] for e in reports.html_data["potential_errors_list"]
        } == {failing_node}

    def test_whole_slice_stops_early_on_pod_timeout(
        self, tpu_cluster, tmp_path
    ):
        pool_nodes = resolve_node_mapping()[SMALL_POOL]
        timed_out_node, peer_node = pool_nodes[0], pool_nodes[1]

        def mutate(test_name: str, docs: list[dict]) -> None:
            if test_name != "tpu-network-stress":
                return
            set_pod_actions(
                docs,
                {
                    timed_out_node: PodAction(
                        stdout="HOST {node}: slice timed out\n",
                        exit_code=124,
                        sleep_sec=5,
                    )
                },
                PodAction(
                    stdout="HOST {node}: peer waiting\n",
                    exit_code=0,
                    sleep_sec=0,
                    post_sleep_sec=60,
                    post_stdout="HOST {node}: peer-finished-full-sleep\n",
                ),
            )

        started = time.monotonic()
        ws = _run_tpu(
            tpu_cluster,
            "tpu-network-stress",
            SMALL_POOL,
            "slice-to",
            tmp_path,
            job_mutator=mutate,
        )
        assert time.monotonic() - started < 60
        saved_log = _read_test_logs(ws, "tpu-network-stress")
        assert f"CHS_POD_NODE:{timed_out_node}" in saved_log
        assert f"CHS_POD_NODE:{peer_node}" in saved_log
        assert "peer waiting" in saved_log
        assert "peer-finished-full-sleep" not in saved_log

        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        by_node = _results_by_node(reports.boh, "tpu-network-stress")
        for node in pool_nodes:
            assert by_node[node].result_status == pb.RESULT_STATUS_TIMEOUT
            assert _reason_code(by_node[node]) == ""
            assert reports.statuses[node] == NodeStatus.INCOMPLETE

    @pytest.mark.parametrize(
        ("pods_started", "expected_status", "expected_reason"),
        [
            pytest.param(True, pb.RESULT_STATUS_TIMEOUT, "", id="started"),
            pytest.param(
                False,
                pb.RESULT_STATUS_DEADLINE,
                ReasonCode.SLOW_STARTUP.value,
                id="unstarted",
            ),
        ],
    )
    def test_active_deadline_distinguishes_started_vs_unstarted_pods(
        self,
        tpu_cluster,
        tmp_path,
        pods_started,
        expected_status,
        expected_reason,
    ):
        pool_nodes = resolve_node_mapping()[SMALL_POOL]

        def mutate(test_name: str, docs: list[dict]) -> None:
            if test_name != "tpu-hbm":
                return
            for job in _jobs_in(docs):
                if pods_started:
                    job["spec"]["template"]["spec"][
                        "terminationGracePeriodSeconds"
                    ] = 15
                    job["spec"]["activeDeadlineSeconds"] = 25
                else:
                    _mutate_slow_init(job)
                    job["spec"]["activeDeadlineSeconds"] = 6
            set_pod_actions(docs, {}, PodAction(exit_code=0, sleep_sec=60))

        ws = _run_tpu(
            tpu_cluster,
            "tpu-hbm",
            SMALL_POOL,
            "dl-started" if pods_started else "dl-unstarted",
            tmp_path,
            job_mutator=mutate,
        )
        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        by_node = _results_by_node(reports.boh, "tpu-hbm")
        for node in pool_nodes:
            assert by_node[node].result_status == expected_status
            assert _reason_code(by_node[node]) == expected_reason
            assert reports.statuses[node] == NodeStatus.INCOMPLETE

    @pytest.mark.parametrize(
        (
            "run_tag",
            "timer_attr",
            "timer_sec",
            "mutate_job",
            "expected_reason",
            "expected_detail_substr",
        ),
        [
            pytest.param(
                "img-pull",
                "_IMAGE_PULL_ERROR_GRACE_SECONDS",
                3,
                _mutate_image_pull,
                ReasonCode.IMAGE_PULL_FAILED,
                "Image pull failed",
                id="image_pull_failed",
            ),
            pytest.param(
                "slow-start",
                "K8S_JOB_STARTUP_BUDGET_SEC",
                5,
                _mutate_slow_init,
                ReasonCode.SLOW_STARTUP,
                "Pod didn't start within",
                id="slow_startup",
            ),
            pytest.param(
                "unsched",
                "GANG_SCHEDULING_TIMEOUT_SECONDS",
                5,
                _mutate_unschedulable,
                ReasonCode.NOT_SCHEDULED,
                "Not scheduled",
                id="not_scheduled",
            ),
        ],
    )
    def test_startup_failure_cancels_job_with_reason_code(
        self,
        tpu_cluster,
        tmp_path,
        monkeypatch,
        run_tag,
        timer_attr,
        timer_sec,
        mutate_job,
        expected_reason,
        expected_detail_substr,
    ):
        monkeypatch.setattr(k8s_scheduler, timer_attr, timer_sec)
        pool_nodes = resolve_node_mapping()[SMALL_POOL]

        def mutate(test_name: str, docs: list[dict]) -> None:
            if test_name == "tpu-hbm":
                for job in _jobs_in(docs):
                    mutate_job(job)

        ws = _run_tpu(
            tpu_cluster,
            "tpu-hbm",
            SMALL_POOL,
            run_tag,
            tmp_path,
            job_mutator=mutate,
        )
        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        by_node = _results_by_node(reports.boh, "tpu-hbm")
        for node in pool_nodes:
            assert by_node[node].result_status == pb.RESULT_STATUS_DEADLINE
            assert _reason_code(by_node[node]) == expected_reason.value
            assert reports.statuses[node] == NodeStatus.INCOMPLETE
        details = [
            t["status_detail"]
            for n in reports.html_data["node_insights"]
            for t in n["tests"]
        ]
        assert len(details) == len(pool_nodes) and all(
            expected_detail_substr in d for d in details
        ), details

    def test_mid_run_external_workload_marks_blocked_job_node_busy(
        self, tpu_cluster, tmp_path, monkeypatch
    ):
        """Covers the pre-start admission gate in KubernetesScheduler.

        ramble_mock strips container resource requests, so this does not cover
        the post-admission unschedulable-pod NODE_BUSY path.
        """
        pool_nodes = resolve_node_mapping()[SMALL_POOL]
        original_poll = k8s_scheduler.KubernetesScheduler.poll_jobs
        injected = False

        with contextlib.ExitStack() as stack:

            def poll_with_midrun_pod(self, job_ids):
                nonlocal injected
                if not injected:
                    stack.enter_context(
                        cluster_state.external_busy_pod(
                            pool_nodes[0], "google.com/tpu"
                        )
                    )
                    injected = True
                return original_poll(self, job_ids)

            monkeypatch.setattr(
                k8s_scheduler.KubernetesScheduler,
                "poll_jobs",
                poll_with_midrun_pod,
            )

            ws = _run_tpu(
                tpu_cluster,
                "tpu-info,tpu-hbm",
                SMALL_POOL,
                "midrun-busy",
                tmp_path,
            )
        assert injected

        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        per_test = {
            name: {
                node: (tr.result_status, _reason_code(tr))
                for node, tr in _results_by_node(reports.boh, name).items()
            }
            for name in ("tpu-info", "tpu-hbm")
        }
        all_ok = {n: (pb.RESULT_STATUS_SUCCESS, "") for n in pool_nodes}
        all_busy = {
            n: (pb.RESULT_STATUS_DEADLINE, ReasonCode.NODE_BUSY.value)
            for n in pool_nodes
        }
        assert list(per_test.values()) in (
            [all_ok, all_busy],
            [all_busy, all_ok],
        ), per_test

        busy_details = [
            t["status_detail"]
            for n in reports.html_data["node_insights"]
            for t in n["tests"]
            if t["status_detail"]
        ]
        assert len(busy_details) == len(pool_nodes) and all(
            d == "Node busy" for d in busy_details
        ), busy_details
        for node in pool_nodes:
            assert reports.statuses[node] == NodeStatus.INCOMPLETE
