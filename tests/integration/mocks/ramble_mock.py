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

import base64
import contextlib
import copy
import glob
import os
from unittest import mock

import yaml
from chs.ramble_manager import RambleManager
from tests.integration.mocks.mock_utils import generate_pod_mock_command


@contextlib.contextmanager
def mock_ramble_workloads(
    output_generator,
    *,
    job_mutator=None,
    captured_manifests=None,
):
    """Intercepts Ramble YAML generation to replace heavy accelerator tests
    with lightweight alpine mocks.

    Args:
      output_generator: Generator supplying healthy/degraded log templates.
      job_mutator: Optional callback ``(test_name, docs) -> None`` run after
        the default alpine rewrite to inject faults (timeouts, bad images,
        initContainers, non-zero exits, etc.).
      captured_manifests: Optional dict populated with deep copies of the
        unmodified Ramble-generated YAML docs keyed by ``test_name``.
    """

    original_setup = RambleManager.setup_workspace

    def hooked_setup_workspace(self, *args, **kwargs):
        # Let Ramble generate the full workspace natively
        original_setup(self, *args, **kwargs)

        # Before CHS executes the generated manifests, overwrite them!
        manifest_files = sorted(
            glob.glob(
                os.path.join(self.path, "experiments", "**", "*.yaml"),
                recursive=True,
            )
        )
        for manifest_path in manifest_files:
            # manifest_path looks like:
            # .../experiments/<test_name>/<level>/<run>/manifest.yaml
            # We want to extract <test_name> after "experiments"
            parts = manifest_path.split(os.sep)
            try:
                exp_index = parts.index("experiments")
                test_name = parts[exp_index + 1]
            except (ValueError, IndexError):
                # Fallback to basename if structure is unusual
                exp_dir = os.path.dirname(manifest_path)
                test_name = os.path.basename(exp_dir)

            output_data = output_generator.get_output_dict(test_name)

            if not output_data:
                raise ValueError(
                    "Output generator provided an empty output_map for test "
                    f"'{test_name}'."
                )

            with open(manifest_path, "r") as f:
                docs = list(yaml.safe_load_all(f))

            if captured_manifests is not None:
                captured_manifests.setdefault(test_name, []).append(
                    copy.deepcopy([d for d in docs if d])
                )

            sleep_sec = int(os.environ.get("CHS_MOCK_POD_SLEEP_SEC", "1"))
            cleaned_docs = []
            for doc in docs:
                if not doc:
                    continue
                # Filter out CRDs not installed in Kind (e.g. ComputeDomain)
                if doc.get("kind") in ("ComputeDomain",):
                    continue
                cleaned_docs.append(doc)

                specs = []
                if doc.get("kind") == "Job":
                    job_name = doc.get("metadata", {}).get("name")
                    job_spec = doc.get("spec", {})
                    job_spec["activeDeadlineSeconds"] = max(75, sleep_sec + 30)
                    pod_spec = job_spec.get("template", {}).get("spec", {})
                    if job_name and (
                        job_spec.get("parallelism", 1) > 1
                        or job_spec.get("completions", 1) > 1
                    ):
                        affinity = pod_spec.get("affinity") or {}
                        pod_spec["affinity"] = affinity
                        anti = affinity.setdefault("podAntiAffinity", {})
                        required = anti.setdefault(
                            "requiredDuringSchedulingIgnoredDuringExecution",
                            [],
                        )
                        required.append(
                            {
                                "labelSelector": {
                                    "matchLabels": {
                                        "batch.kubernetes.io/job-name": (
                                            job_name
                                        )
                                    }
                                },
                                "topologyKey": "kubernetes.io/hostname",
                            }
                        )
                    specs.append(pod_spec)
                elif doc.get("kind") == "Pod":
                    specs.append(doc.get("spec", {}))

                for spec in specs:
                    if not spec:
                        continue

                    # Strip DRA / hardware-specific resource claims
                    # and init containers
                    spec.pop("resourceClaims", None)
                    spec.pop("initContainers", None)

                    node_map = output_data.get("nodes", {})

                    b64_map = {
                        k: base64.b64encode(v.encode("utf-8")).decode("utf-8")
                        for k, v in node_map.items()
                    }
                    default_b64 = base64.b64encode(
                        output_data["default"].encode("utf-8")
                    ).decode("utf-8")

                    final_cmd = generate_pod_mock_command(b64_map, default_b64)

                    for c in spec.get("containers", []):
                        c["image"] = "alpine:latest"
                        c["imagePullPolicy"] = "IfNotPresent"
                        c["command"] = [
                            "/bin/sh",
                            "-c",
                            f"sleep {sleep_sec}; {final_cmd}",
                        ]
                        if "resources" in c:
                            c["resources"] = {}

            if job_mutator is not None:
                job_mutator(test_name, cleaned_docs)

            with open(manifest_path, "w") as f:
                yaml.dump_all(cleaned_docs, f)

    with mock.patch(
        "chs.ramble_manager.RambleManager.setup_workspace",
        new=hooked_setup_workspace,
    ):
        yield
