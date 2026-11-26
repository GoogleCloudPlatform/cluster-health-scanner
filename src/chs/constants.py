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

"""Constants used across the CHS package."""

CHS_NAMESPACE = "chs"
SLURM_RUN_ID_COMMENT_PREFIX = "chs-run-id="
MANAGED_BY_LABEL = "app.kubernetes.io/managed-by"
INSTANCE_LABEL = "app.kubernetes.io/instance"
COMPONENT_LABEL = "app.kubernetes.io/component"
STOP_ON_POD_FAILURE_ANNOTATION = "cluster-health-scanner/stop-on-pod-failure"
MANAGED_BY_CHS = "chs"
WORKER_COMPONENT = "worker"
DELETE_WAIT_TIMEOUT_SEC = 60
NAMESPACE_DELETE_TIMEOUT_SEC = 300
SLURM_CMD_TIMEOUT_SEC = 60
SLURM_EMPTY_VALUES = frozenset({"", "(null)", "n/a", "none"})
K8S_JOB_STARTUP_BUDGET_SEC = 300
GANG_SCHEDULING_TIMEOUT_SECONDS = 300

DEFAULT_OUTPUT_DIR = "chs-output"

# Dynamic Resource Allocation (DRA) of NVIDIA GPUs.
DRA_API_GROUP = "resource.k8s.io"
DRA_API_VERSION = "v1"
NVIDIA_GPU_RESOURCE = "nvidia.com/gpu"
NVIDIA_GPU_DRA_DRIVER = "gpu.nvidia.com"
NVIDIA_GPU_DEVICE_CLASS = "gpu.nvidia.com"
GPU_CLAIM_NAME = "gpu-claim"
GPU_CLAIM_TEMPLATE_SUFFIX = "-gpu-template"

SUPPORTED_DYNAMIC_SLICE_TOPOLOGY = "4x4x4"
DYNAMIC_SINGLE_HOST_TOPOLOGY = "2x2x1"

TOPOLOGY_TO_MESH = {
    # tpu7x
    "2x2x1": "2x2x2",
    "2x2x2": "4x2x2",
    "2x2x4": "4x4x2",
    "2x4x4": "8x4x2",
    "4x4x4": "16x4x2",
    # v6e
    "2x2": "2x2",
    "2x4": "4x2",
    "4x4": "4x4",
    "4x8": "8x4",
    "8x8": "8x8",
    "8x16": "16x8",
    "16x16": "16x16",
}
