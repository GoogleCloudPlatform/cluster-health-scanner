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

from pathlib import Path

from chs.utils.app_data import ChsAppData
from tests.integration.mocks.output_generator import RambleOutputGenerator
from tests.integration.test_utils import boh_assertions
from tests.integration.test_utils import integration_test_util as test_utils

EXPECTED_STANDARD_DEADLINE_SEC = {"tpu": 2400, "gpu": 3600}


def test_standard_suite(active_cluster):
    cluster_config_path = active_cluster["_config_path_str"]
    cluster_name = active_cluster.get("cluster_name", "chs-cluster")

    output_gen = RambleOutputGenerator(cluster_config_path)
    nodes_str = test_utils.get_nodepools_csv(active_cluster)

    with test_utils.mock_chs_environment(cluster_name, output_gen):
        exit_code, stdout, stderr = test_utils.run_suite_and_capture(
            "standard", nodes_str
        )
        report = test_utils.validate_integration_run(
            active_cluster, exit_code, stdout, stderr
        )
        assert report.passed, (
            f"Integration validation failed for {cluster_config_path}:\n"
            f"{report.format_summary()}"
        )

        run_id = test_utils.extract_run_id(f"{stdout}\n{stderr}")
        if exit_code == 0:
            assert (
                run_id
            ), f"Missing Run ID in successful run:\n{stdout}\n{stderr}"
            ws_dir = test_utils.get_workspace_dir(run_id)
            assert ws_dir, f"Workspace missing for run {run_id}"
            ws_path = Path(ws_dir)
            is_tpu = cluster_config_path.startswith("tpu/")
            boh_assertions.load_and_verify_reports(ws_path, expect_pdf=is_tpu)

            run_entry = ChsAppData().get_run(ws_path.name) or {}
            accel = "tpu" if is_tpu else "gpu"
            assert (
                run_entry.get("deadline")
                == EXPECTED_STANDARD_DEADLINE_SEC[accel]
            )
