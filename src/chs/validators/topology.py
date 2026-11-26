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


from typing import Any

from chs import resources, testkit
from chs.validators.base import Validator


class TpuTopologyValidator(Validator):
    """Validates TPU topology requirements.

    On Kubernetes, single-host TPU tests support targeting individual nodes with
    --nodes, multi-host TPU tests require whole slices via --nodepools, and
    multi-slice TPU tests require two or more --nodepools of the same topology.
    On Slurm, discovery enforces whole TPU slices for both individual node
    names (--nodes) and hostlist ranges (--nodelists).
    """

    def validate(self, config: dict[str, Any]) -> list[str]:
        scheduler_obj = config.get("scheduler_obj")
        if not scheduler_obj or not resources.is_tpu(
            config.get("machine_type", "")
        ):
            return []

        scheduler_name = config.get("scheduler")
        tests = config.get("tests") or []
        nodes_arg = getattr(scheduler_obj, "nodes_arg", None)

        if scheduler_name == "kubernetes" and tests:
            if getattr(scheduler_obj, "superslice", False) is True:
                if all(testkit.requires_multiple_slices(t) for t in tests):
                    return [
                        f"TPU multi-slice test(s) {_test_names(tests)} "
                        "require multiple separate slices and cannot run "
                        "with --superslice."
                    ]
                return []
            if all(testkit.requires_multiple_slices(t) for t in tests):
                nodepools_arg = getattr(scheduler_obj, "nodepools_arg", None)
                nodepools = {
                    pool.strip()
                    for pool in (nodepools_arg or "").split(",")
                    if pool.strip()
                }
                if len(nodepools) < 2:
                    return [
                        f"TPU multi-slice test(s) {_test_names(tests)} "
                        "require two or more node pools of the same topology "
                        "(use --nodepools <pool-a>,<pool-b>)."
                    ]
            if nodes_arg and all(
                testkit.requires_whole_slice(t) for t in tests
            ):
                return [
                    f"TPU multi-host test(s) {_test_names(tests)} require an "
                    "entire slice (use --nodepools)."
                ]

        return []


def _test_names(tests: list[Any]) -> str:
    return ", ".join(
        f"'{t.get('name') if isinstance(t, dict) else t}'" for t in tests
    )
