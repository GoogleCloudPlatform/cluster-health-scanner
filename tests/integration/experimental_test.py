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

"""Integration tests for the `chs run --experimental` flag."""

from pathlib import Path

import pytest
import yaml

from chs.core.report_data import NodeStatus
from tests.integration.test_utils import boh_assertions
from tests.integration.test_utils import integration_test_util as test_utils

TPU_CONFIG = "scenarios/tpu7x_two_healthy_pools.yaml"
SMALL_POOL = "tpu-v7-pool-01"


@pytest.fixture(scope="class")
def tpu_cluster():
    return test_utils.provision_kind_cluster(TPU_CONFIG)


def _run_tpu(
    cluster: dict,
    tests: str,
    run_id: str,
    tmp_path: Path,
    *,
    experimental: bool = False,
    job_mutator=None,
    captured_manifests=None,
) -> Path:
    args = [
        "run",
        "--tests",
        tests,
        "--nodepools",
        SMALL_POOL,
        "--run-id",
        run_id,
        "--storage-path",
        str(tmp_path),
        "-y",
    ]
    if experimental:
        args.append("--experimental")
    code, out, actual_id, ws = test_utils.run_mocked_chs(
        cluster,
        args,
        job_mutator=job_mutator,
        captured_manifests=captured_manifests,
    )
    assert code == 0, out
    assert actual_id and ws, f"Missing workspace for {run_id}:\n{out}"
    return ws


@pytest.mark.tpu
class TestExperimentalFlag:
    """Verifies `--experimental` reaches stress manifests and BoH reporting."""

    @pytest.mark.parametrize("experimental", [False, True])
    def test_experimental_flag_plumbing_to_stress_manifests(
        self, tpu_cluster, tmp_path, experimental
    ):
        captured: dict[str, list[list[dict]]] = {}
        ws = _run_tpu(
            tpu_cluster,
            "tpu-compute-stress,tpu-hbm-stress",
            "exp-on" if experimental else "exp-off",
            tmp_path,
            experimental=experimental,
            captured_manifests=captured,
        )

        ramble_cfg = yaml.safe_load(
            (ws / "configs" / "ramble.yaml").read_text(encoding="utf-8")
        )
        expected_val = "true" if experimental else "false"
        assert (
            ramble_cfg["ramble"]["variables"]["chs_experimental"]
            == expected_val
        )

        for test_name in ("tpu-compute-stress", "tpu-hbm-stress"):
            job = next(
                d for d in captured[test_name][0] if d.get("kind") == "Job"
            )
            cmd = "\n".join(
                job["spec"]["template"]["spec"]["containers"][0]["command"]
            )
            assert f"CHS_EXPERIMENTAL={expected_val}" in cmd

        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        assert set(reports.statuses.values()) == {NodeStatus.HEALTHY}

    def test_experimental_flag_leaves_non_stress_tests_healthy(
        self, tpu_cluster, tmp_path
    ):
        captured: dict[str, list[list[dict]]] = {}
        ws = _run_tpu(
            tpu_cluster,
            "tpu-info,tpu-gemm",
            "exp-nonstress",
            tmp_path,
            experimental=True,
            captured_manifests=captured,
        )
        for test_name in ("tpu-info", "tpu-gemm"):
            job = next(
                d for d in captured[test_name][0] if d.get("kind") == "Job"
            )
            cmd = "\n".join(
                job["spec"]["template"]["spec"]["containers"][0]["command"]
            )
            assert "CHS_EXPERIMENTAL" not in cmd
        reports = boh_assertions.load_and_verify_reports(ws, expect_pdf=True)
        assert set(reports.statuses.values()) == {NodeStatus.HEALTHY}
