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

"""Integration tests for Bill of Health JSON, HTML, and PDF content."""

import contextlib
from pathlib import Path
import sys

import pytest

from chs import tpu_runtime_versions
from chs.core.hardware_ids import AcceleratorIds
from chs.core.report_data import NodeStatus
from chs.protos import bill_of_health_pb2 as pb
from tests.integration.mocks.mock_utils import (
    PodAction,
    resolve_node_mapping,
    set_pod_actions,
)
from tests.integration.mocks.output_generator import RambleOutputGenerator
from tests.integration.test_utils import boh_assertions
from tests.integration.test_utils import chs_cluster_state as cluster_state
from tests.integration.test_utils import integration_test_util as test_utils

REPO_ROOT = Path(__file__).resolve().parents[2]
TPU_CONFIG = "scenarios/tpu7x_two_healthy_pools.yaml"
GPU_CONFIG = "concurrency/gpu_a4x_four_nodes.yaml"
SMALL_POOL = "tpu-v7-pool-01"
LARGE_POOL = "tpu-v7-pool-02"


@pytest.fixture(scope="class")
def tpu_cluster():
    return test_utils.provision_kind_cluster(TPU_CONFIG)


@pytest.fixture(scope="class")
def gpu_cluster():
    return test_utils.provision_kind_cluster(GPU_CONFIG)


def _sys_meta(boh) -> dict[str, str]:
    return {
        k: v.string_value for k, v in boh.system_info.metadata.fields.items()
    }


def _run_ok(
    cluster: dict, args: list[str], *, job_mutator=None
) -> tuple[str, Path]:
    code, out, run_id, ws = test_utils.run_mocked_chs(
        cluster, args, job_mutator=job_mutator
    )
    assert code == 0, out
    assert run_id and ws, f"Missing run_id/workspace:\n{out}"
    return run_id, ws


@contextlib.contextmanager
def _tpu_runtime_manifest(tmp_path: Path, monkeypatch):
    """Ensures tpu_runtime_versions.load() has a manifest to read.

    Only synthesizes a temporary manifest when running directly against a
    source checkout (`REPO_ROOT/src`). On non-source installed packages, a
    missing packaged manifest fails loudly instead of being masked.
    """
    manifest_path = Path(tpu_runtime_versions.MANIFEST_PATH)
    is_source_checkout = (
        Path(tpu_runtime_versions.__file__)
        .resolve()
        .is_relative_to((REPO_ROOT / "src").resolve())
    )
    if not manifest_path.is_file():
        assert (
            is_source_checkout
        ), f"Installed CHS package is missing {manifest_path}"
        manifest = tmp_path / "tpu_runtime_versions.json"
        tpu_runtime_versions.write_manifest(
            str(REPO_ROOT / "requirements.txt"), str(manifest)
        )
        monkeypatch.setattr(
            tpu_runtime_versions, "MANIFEST_PATH", str(manifest)
        )
    tpu_runtime_versions.load.cache_clear()
    try:
        yield
    finally:
        tpu_runtime_versions.load.cache_clear()


@pytest.mark.tpu
class TestTpuBillOfHealthContent:
    """Validates TPU BoH proto schema, metadata, PDF, and error attribution."""

    def test_metadata_versions_and_artifacts(
        self, tpu_cluster, tmp_path, monkeypatch
    ):
        """Checks metadata wiring via tpu_runtime_versions.load() -> BoH/PDF."""
        monkeypatch.chdir(tmp_path)
        expected_versions = tpu_runtime_versions.parse_requirements(
            (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
        )
        run_args = [
            "run",
            "--tests",
            "tpu-info,tpu-gemm",
            "--nodepools",
            SMALL_POOL,
            "--run-id",
            "boh-meta",
            "--storage-path",
            "gs://mock-integration-bucket/team-a",
            "-y",
        ]
        monkeypatch.setattr(sys, "argv", ["chs", *run_args])
        with _tpu_runtime_manifest(tmp_path, monkeypatch):
            run_id, ws = _run_ok(tpu_cluster, run_args)

        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        assert set(reports.statuses.values()) == {NodeStatus.HEALTHY}
        assert reports.boh.report_id == ws.name
        assert reports.boh.chs_version
        assert reports.boh.HasField("created_at")
        assert reports.boh.system_info.type == "KUBERNETES_CLUSTER"

        meta = _sys_meta(reports.boh)
        assert meta["machine_type"] == "tpu7x-standard-4t"
        assert set(meta["tests"].split(", ")) == {"tpu-info", "tpu-gemm"}
        assert meta["gke_version"]
        assert meta["jax_version"] == expected_versions["jax"]
        assert meta["libtpu_version"] == expected_versions["libtpu"]
        assert "gs://mock-integration-bucket/team-a" in meta["storage"]
        assert "--tests tpu-info,tpu-gemm" in meta["command_statement"]

        for needle in (
            run_id,
            "tpu7x-standard-4t",
            meta["gke_version"],
            expected_versions["jax"],
            expected_versions["libtpu"],
        ):
            assert needle in reports.pdf_text, f"Missing '{needle}' in PDF"

    def test_hardware_ids_deterministic_and_pdf_grouping(
        self, tpu_cluster, tmp_path
    ):
        node_map = resolve_node_mapping()
        all_nodes = node_map[SMALL_POOL] + node_map[LARGE_POOL]
        chip_ids = {
            node: [f"{node}-chip-{i}" for i in range(4)] for node in all_nodes
        }
        expected_ids = AcceleratorIds(chip_ids)

        with cluster_state.tpu_chip_ids_annotated(chip_ids):
            _, ws1 = _run_ok(
                tpu_cluster,
                [
                    "run",
                    "--tests",
                    "tpu-info",
                    "--nodepools",
                    f"{SMALL_POOL},{LARGE_POOL}",
                    "--run-id",
                    "boh-pools",
                    "--storage-path",
                    str(tmp_path / "run1"),
                    "-y",
                ],
            )
            r1 = boh_assertions.load_and_verify_reports(ws1, expect_pdf=True)
            entities = {
                e.metadata.fields["node_name"].string_value: e
                for e in r1.boh.system_info.entities
            }
            assert set(entities) == set(all_nodes)
            for node in all_nodes:
                assert entities[node].type == "CHS Host"
                assert entities[node].id == expected_ids.host_id(node)
                assert len(entities[node].id) == 32
                assert entities[node].id in r1.pdf_text
            assert "CHS Slice 1 of 2 (2x2x2)" in r1.pdf_text
            assert "CHS Slice 2 of 2 (2x2x4)" in r1.pdf_text
            assert (
                entities[node_map[SMALL_POOL][0]]
                .metadata.fields["tpu_topology"]
                .string_value
                == "2x2x2"
            )
            assert (
                entities[node_map[LARGE_POOL][0]]
                .metadata.fields["tpu_topology"]
                .string_value
                == "2x2x4"
            )

            target_nodes = node_map[SMALL_POOL]
            _, ws2 = _run_ok(
                tpu_cluster,
                [
                    "run",
                    "--tests",
                    "tpu-info",
                    "--nodes",
                    ",".join(target_nodes),
                    "--run-id",
                    "boh-nodes",
                    "--storage-path",
                    str(tmp_path / "run2"),
                    "-y",
                ],
            )
            r2 = boh_assertions.load_and_verify_reports(ws2, expect_pdf=True)
            ids2 = {
                e.metadata.fields["node_name"].string_value: e.id
                for e in r2.boh.system_info.entities
            }
            for node in target_nodes:
                assert ids2[node] == expected_ids.host_id(node)
            assert "CHS Slice" not in r2.pdf_text
            assert "Hosts — Results" in r2.pdf_text

    def test_per_node_error_attribution_does_not_leak_across_slice(
        self, tpu_cluster, tmp_path
    ):
        pool_nodes = resolve_node_mapping()[LARGE_POOL]
        bad_node, good_nodes = pool_nodes[0], set(pool_nodes[1:])
        healthy_log = RambleOutputGenerator(
            tpu_cluster["_config_path_str"]
        ).populate_tpu_gemm_logs(None)

        def mutate(test_name: str, docs: list[dict]) -> None:
            if test_name == "tpu-gemm":
                set_pod_actions(
                    docs,
                    {
                        bad_node: PodAction(
                            stdout=(
                                "HOST {node}: jax.errors.JaxRuntimeError: "
                                "XlaRuntimeError: XLA compiler failed to "
                                "compile\n"
                            ),
                            exit_code=0,
                            sleep_sec=2,
                        )
                    },
                    PodAction(stdout=healthy_log, exit_code=0, sleep_sec=2),
                )

        _, ws = _run_ok(
            tpu_cluster,
            [
                "run",
                "--tests",
                "tpu-gemm",
                "--nodepools",
                LARGE_POOL,
                "--run-id",
                "boh-err-attr",
                "--storage-path",
                str(tmp_path),
                "-y",
            ],
            job_mutator=mutate,
        )
        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        assert reports.statuses[bad_node] == NodeStatus.DEGRADED
        assert all(
            reports.statuses[n] == NodeStatus.HEALTHY for n in good_nodes
        )
        events = reports.html_data["potential_errors_list"]
        assert {e["node"] for e in events} == {bad_node}
        assert any("XLA Compilation" in e["category"] for e in events)
        assert "TPU/XLA Compilation" in reports.pdf_text
        assert "XlaRuntimeError" in reports.pdf_text

    def test_sdc_always_degrades_overriding_passing_metrics(
        self, tpu_cluster, tmp_path
    ):
        pool_nodes = resolve_node_mapping()[LARGE_POOL]
        sdc_node, good_nodes = pool_nodes[0], set(pool_nodes[1:])
        healthy_log = RambleOutputGenerator(
            tpu_cluster["_config_path_str"]
        ).populate_tpu_hbm_stress_logs(None)

        def mutate(test_name: str, docs: list[dict]) -> None:
            if test_name == "tpu-hbm-stress":
                set_pod_actions(
                    docs,
                    {
                        sdc_node: PodAction(
                            stdout=(
                                f"{healthy_log}"
                                "HOST {node}: NODE:{node} EVENT:STRESS_FAIL. "
                                "SDC (Bit flips) Detected\n"
                            ),
                            exit_code=0,
                            sleep_sec=2,
                        )
                    },
                    PodAction(stdout=healthy_log, exit_code=0, sleep_sec=2),
                )

        _, ws = _run_ok(
            tpu_cluster,
            [
                "run",
                "--tests",
                "tpu-hbm-stress",
                "--nodepools",
                LARGE_POOL,
                "--run-id",
                "boh-sdc",
                "--storage-path",
                str(tmp_path),
                "-y",
            ],
            job_mutator=mutate,
        )
        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        assert reports.statuses[sdc_node] == NodeStatus.DEGRADED
        assert all(
            reports.statuses[n] == NodeStatus.HEALTHY for n in good_nodes
        )

        sdc_result = next(
            tr
            for tr in reports.boh.test_results
            if tr.test_name == "tpu-hbm-stress"
            and any(t.node_name == sdc_node for t in tr.target_resources)
        )
        assert any(
            m.key == "Bandwidth"
            and m.validation_criteria.result_status == pb.RESULT_STATUS_SUCCESS
            for m in sdc_result.metrics
        ), f"Expected passing Bandwidth metric on {sdc_node}: {sdc_result}"
        sdc_insight = next(
            n
            for n in reports.html_data["node_insights"]
            if n["node_name"] == sdc_node
        )
        assert any(
            "ERROR DETECTED" in t["status_str"] for t in sdc_insight["tests"]
        )
        assert {
            e["node"] for e in reports.html_data["potential_errors_list"]
        } == {sdc_node}
        assert "TPU SDC" in reports.pdf_text
        assert "SDC (Bit flips) Detected" in reports.pdf_text

    def test_missing_metrics_marks_only_missing_host_incomplete(
        self, tpu_cluster, tmp_path
    ):
        pool_nodes = resolve_node_mapping()[LARGE_POOL]
        missing_node, good_nodes = pool_nodes[0], set(pool_nodes[1:])
        healthy_log = RambleOutputGenerator(
            tpu_cluster["_config_path_str"]
        ).populate_tpu_gemm_logs(None)

        def mutate(test_name: str, docs: list[dict]) -> None:
            if test_name == "tpu-gemm":
                set_pod_actions(
                    docs,
                    {
                        missing_node: PodAction(
                            stdout="HOST {node}: finished without metrics\n",
                            exit_code=0,
                            sleep_sec=2,
                        )
                    },
                    PodAction(stdout=healthy_log, exit_code=0, sleep_sec=2),
                )

        _, ws = _run_ok(
            tpu_cluster,
            [
                "run",
                "--tests",
                "tpu-gemm",
                "--nodepools",
                LARGE_POOL,
                "--run-id",
                "boh-missing",
                "--storage-path",
                str(tmp_path),
                "-y",
            ],
            job_mutator=mutate,
        )
        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        assert reports.statuses[missing_node] == NodeStatus.INCOMPLETE
        assert all(
            reports.statuses[n] == NodeStatus.HEALTHY for n in good_nodes
        )
        breakdown = reports.html_data["test_suite_breakdown"]
        assert len(breakdown) == 1
        assert breakdown[0]["status_badge"] == "1 MISSING METRICS"
        assert breakdown[0]["missing_metrics_resources"] == [missing_node]
        missing_insight = next(
            n
            for n in reports.html_data["node_insights"]
            if n["node_name"] == missing_node
        )
        assert any(
            "FAILED TO EXECUTE" in t["status_str"]
            for t in missing_insight["tests"]
        )
        assert "FAILED TO EXECUTE" in reports.pdf_text
        assert "TFLOP/s" in reports.pdf_text
        assert not reports.html_data["potential_errors_list"]

    def test_local_storage_path_exports_reports_and_logs(
        self, tpu_cluster, tmp_path
    ):
        export_root = tmp_path / "exported"
        run_id, ws = _run_ok(
            tpu_cluster,
            [
                "run",
                "--tests",
                "tpu-info",
                "--nodepools",
                SMALL_POOL,
                "--run-id",
                "boh-export",
                "--storage-path",
                str(export_root),
                "-y",
            ],
        )
        exported_dir = export_root / ws.name
        for artifact in (
            "bill_of_health.json",
            "bill_of_health.pdf",
        ):
            assert (exported_dir / artifact).is_file()
        assert not (exported_dir / "bill_of_health.html").exists()
        test_logs = [
            p
            for p in exported_dir.glob("*.log")
            if p.name != "internal.log" and p.stat().st_size > 0
        ]
        assert any("tpu-info" in p.name for p in test_logs), (
            f"Expected non-empty exported tpu-info raw logs in "
            f"{exported_dir}, found {[p.name for p in exported_dir.iterdir()]}"
        )

        res_code, res_out, _, _ = test_utils.run_mocked_chs(
            tpu_cluster, ["results", run_id]
        )
        assert res_code == 0, res_out
        assert run_id in res_out
        assert (
            f"Nodes under test: {len(resolve_node_mapping()[SMALL_POOL])} nodes"
            in res_out
        )


@pytest.mark.gpu
class TestGpuBillOfHealthContent:
    """Validates GPU BoH schema, metadata, and absence of TPU-only artifacts."""

    def test_gpu_boh_metadata_and_no_pdf(
        self, gpu_cluster, tmp_path, monkeypatch
    ):
        with _tpu_runtime_manifest(tmp_path, monkeypatch):
            _, ws = _run_ok(
                gpu_cluster,
                [
                    "run",
                    "--tests",
                    "nvidia-smi",
                    "--nodes",
                    "node-1,node-2",
                    "--run-id",
                    "gpu-boh",
                    "--storage-path",
                    str(tmp_path),
                    "-y",
                ],
            )
        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=False)
        assert reports.statuses == {
            "node-1": NodeStatus.HEALTHY,
            "node-2": NodeStatus.HEALTHY,
        }
        meta = _sys_meta(reports.boh)
        assert meta["machine_type"] == "a4x-highgpu-4g"
        assert meta["tests"] == "nvidia-smi"
        assert meta["gke_version"]
        assert "jax_version" not in meta
        assert "libtpu_version" not in meta
