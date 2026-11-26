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

"""Base scheduler module."""

import abc
from collections import defaultdict
from collections.abc import Iterable
import dataclasses
import json
import os
from typing import Any
import logging
from google.auth.exceptions import GoogleAuthError
from chs.exceptions import ChsSchedulerException
from chs.utils import gcp
from chs.utils.formatting import format_names
from chs.utils.lifecycle import JobState, ReasonCode

logger = logging.getLogger(__name__)

CHS_JOB_PREFIX = "chs-"
HARDWARE_IDS_FILENAME = "hardware_ids.json"
HOST_METADATA_FILENAME = "host_metadata.json"
TPU_SLICES_FILENAME = "tpu_slices.json"


@dataclasses.dataclass(frozen=True)
class TpuSliceSummary:
    slice_type: str
    topologies: dict[str, int]
    nodepool_count: int | None


class BaseScheduler(abc.ABC):
    """Base class for cluster schedulers."""

    submits_directly = False

    def __init__(self):
        """Initializes the scheduler."""
        self.node_to_instance_id: dict[
            str, str
        ] = {}  # Store node -> GCE instance_id
        self._instances_info: dict[str, dict[str, Any]] | None = None
        self.node_to_zone: dict[str, str] = {}  # Store node -> GCE zone
        self.node_to_physical_host: dict[str, str] = {}
        self.project_id: str | None = None  # Set by detect_nodes_hardware
        self.partially_busy_slices: dict[str, list[str]] = {}
        self.require_whole_slices: bool = False
        # Node -> skip reason, and nodepool -> (skip reason, skipped nodes).
        self.node_skip_reasons: dict[str, str] = {}
        self.skipped_nodepools: dict[str, tuple[str, list[str]]] = {}

    def _resolve_project_id(self, _node: str | None = None) -> str:
        """Resolves the GCP project ID from Application Default Credentials."""
        try:
            _, project = gcp.get_default_credentials()
            if not project:
                raise ChsSchedulerException(
                    "Could not determine GCP project from credentials. Please"
                    " set it using 'gcloud auth application-default login"
                    " --project <PROJECT>' or the GOOGLE_CLOUD_PROJECT"
                    " environment variable."
                )
            return project
        except GoogleAuthError as e:
            raise ChsSchedulerException("Failed to get GCP credentials.") from e

    def _get_instances_info(
        self, nodes: list[str]
    ) -> dict[str, dict[str, Any]]:
        """Returns GCE instance metadata for the given nodes."""
        try:
            if self._instances_info is None:
                project = self._resolve_project_id(nodes[0])
                self.project_id = project
                self._instances_info = gcp.query_gce_instances_info(
                    project, nodes
                )
            return self._instances_info
        except Exception as e:
            logger.debug("Could not retrieve GCE metadata for nodes: %s", e)
            return {}

    def detect_nodes_hardware(self, nodes: list[str]) -> list[str]:
        """Detects machine types and records instance metadata per node."""
        if not nodes:
            return []

        instances_info = self._get_instances_info(nodes)

        unique_types = set()
        for node in nodes:
            instance_info = instances_info.get(node)
            if instance_info:
                machine_type = instance_info["machine_type"]
                unique_types.add(machine_type)
                self.node_to_instance_id[node] = instance_info["instance_id"]
                if instance_info.get("zone"):
                    self.node_to_zone[node] = instance_info["zone"]
                if host := instance_info.get("physical_host"):
                    self.node_to_physical_host[node] = host
            else:
                logger.warning(
                    "Could not retrieve GCE metadata for node '%s'. Machine"
                    " type defaulted to 'unknown'. Ensure Compute Viewer IAM"
                    " permissions if running on GKE/GCE.",
                    node,
                )
                unique_types.add("unknown")

        return sorted(list(unique_types))

    def get_cluster_name(self) -> str | None:
        """Retrieves the cluster name. Overridden by subclasses.

        Returns:
            The cluster name as a string, or None.
        """
        return None

    def run_preflight_checks(
        self,
        tests: list[dict[str, Any]] | None = None,
        workspace_name: str | None = None,
        run_id: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """Runs preflight checks for the scheduler. Optional to implement."""
        return tests

    def setup_scheduler_resources(
        self,
        workspace_config_dir: str,
        tests: list[dict[str, Any]] | None = None,
        machine_type: str = "",
        workspace_name: str | None = None,
        run_id: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """Sets up scheduler-specific infrastructure resources.

        Optional to implement.
        """
        return tests

    def apply_scheduler_resources(self) -> None:
        """Applies generated scheduler resources to the cluster.

        Optional to implement.
        """
        pass

    @abc.abstractmethod
    def cancel_run(self, run_id: str) -> bool:
        """Cancels the run's jobs and deletes every resource it created.

        Selects the run's jobs and resources by its exact run ID, so other
        runs are never touched.

        Returns:
          Whether the run was active, i.e. had jobs or slices on the cluster.
        """
        pass

    @abc.abstractmethod
    def cancel_all_runs(self) -> None:
        """Cancels every CHS job and deletes every CHS resource."""
        pass

    @abc.abstractmethod
    def find_runs_targeting_nodes(
        self, nodes: list[str]
    ) -> dict[str, list[str]]:
        """Finds CHS runs whose jobs target the given nodes.

        A job targets the nodes it is pinned to while the scheduler still
        lists it: pending, suspended, running, and on Kubernetes also
        finished until the run's teardown deletes it.

        Returns:
          Mapping of run ID to the sorted subset of `nodes` its jobs target.
          Empty when no run targets any of the nodes.
        """
        pass

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """The name of the scheduler."""
        pass

    def get_extra_env(self) -> dict[str, str]:
        """Returns extra environment variables for the scheduler.

        Returns:
            A dictionary of extra environment variables.
        """
        return {}

    @abc.abstractmethod
    def get_topology(self) -> dict[str, dict[str, list[str]]]:
        """Determine the network topology of the cluster."""
        pass

    def allow_interdomain_pairs(self, machine_type: str = "") -> bool:
        """Returns whether the scheduler allows cross-domain node pairs."""
        return True

    def _write_topology_json(self, workspace_config_dir: str) -> None:
        """Writes the topology to topology.json in the workspace directory."""
        workspace_dir = os.path.dirname(workspace_config_dir)
        topo_path = os.path.join(workspace_dir, "topology.json")
        with open(topo_path, "w") as f:
            json.dump(self.get_topology(), f)

    def get_accelerator_ids(self, nodes: list[str]) -> dict[str, list[str]]:
        """Returns the hardware identifiers of each node's accelerators.

        Nodes whose identifiers are unknown are omitted.
        """
        return {}

    def get_tpu_slices_tested(self, nodes: list[str]) -> list[dict]:
        """Returns the whole multi-host TPU slices among the tested nodes.

        Each slice is {"topology": "<AxBxC>", "nodes": [sorted node names]}.
        """
        return []

    def get_host_metadata(self, nodes: list[str]) -> dict[str, dict[str, str]]:
        """Returns scheduler and instance metadata keyed by host name.

        Optional keys per host: 'nodepool', 'partition', 'instance_id', and
        'tpu_topology' (the topology the host's TPU tests ran on).
        """
        return {}

    def get_cluster_metadata(
        self, nodes: list[str], machine_type: str
    ) -> dict[str, str]:
        """Returns software versions of the tested nodes for the Bill of Health.

        Optional keys: 'gke_version', 'jax_version' and 'libtpu_version'.
        Unknown values are left out.
        """
        return {}

    def get_run_metadata(
        self, nodes: list[str], machine_type: str
    ) -> dict[str, Any]:
        """Returns run-level metadata to persist before jobs complete."""
        return {}

    def write_hardware_inventory(
        self, workspace_dir: str, nodes: list[str] | None = None
    ) -> None:
        """Best-effort write of TPU chip IDs, host metadata, and TPU slices.

        Files are written only when non-empty; a stale file cannot leak in
        because every run has its own workspace directory. Never raises, so
        a failed lookup cannot fail the run.
        """
        try:
            target_nodes = (
                self.get_nodes_under_test() if nodes is None else nodes
            ) or []
        except Exception as e:
            logger.debug("Failed to resolve nodes for inventory: %s", e)
            return
        metadata_nodes = list(
            dict.fromkeys(
                [
                    *target_nodes,
                    *self.node_skip_reasons,
                    *(
                        n
                        for _, pool_nodes in self.skipped_nodepools.values()
                        for n in pool_nodes
                    ),
                ]
            )
        )
        for filename, collect, collect_nodes in (
            (HARDWARE_IDS_FILENAME, self.get_accelerator_ids, metadata_nodes),
            (HOST_METADATA_FILENAME, self.get_host_metadata, metadata_nodes),
            (TPU_SLICES_FILENAME, self.get_tpu_slices_tested, target_nodes),
        ):
            try:
                data = collect(collect_nodes)
                if not data:
                    continue
                with open(os.path.join(workspace_dir, filename), "w") as f:
                    json.dump(data, f)
            except Exception as e:
                logger.debug("Failed to record %s: %s", filename, e)

    def record_skipped_nodes(self, nodes: Iterable[str], reason: str) -> None:
        """Records a skip reason for each node."""
        for node in nodes:
            self.node_skip_reasons[node] = reason

    def record_skipped_nodepool(
        self, pool: str, reason: str, nodes: Iterable[str] = ()
    ) -> None:
        """Records a skipped nodepool along with its member nodes."""
        self.skipped_nodepools[pool] = (reason, sorted(set(nodes)))

    def format_skipped_summary(self) -> str:
        """Formats skipped nodepools and reason-grouped skipped nodes."""
        skipped = self.get_skipped_resources()
        if not skipped:
            return ""
        parts = [
            f"Skipped nodepool '{pool}': {info['reason']}"
            for pool, info in skipped["nodepools"].items()
        ]
        by_reason: dict[str, list[str]] = defaultdict(list)
        for node, reason in skipped["nodes"].items():
            by_reason[reason].append(node)
        for reason, nodes in by_reason.items():
            if len(nodes) == 1:
                parts.append(f"Skipped node '{nodes[0]}': {reason}")
            else:
                parts.append(
                    f"Skipped {len(nodes)} nodes "
                    f"({format_names(nodes, max_display=3)}): {reason}"
                )
        return f" {' '.join(parts)}"

    def get_skipped_resources(self) -> dict[str, Any]:
        """Returns deduplicated skipped nodepools and nodes, or {} if none."""
        covered: set[str] = set()
        nodepools: dict[str, dict[str, Any]] = {}
        for pool, (reason, nodes) in sorted(self.skipped_nodepools.items()):
            covered.update(nodes)
            nodepools[pool] = {"reason": reason, "nodes": list(nodes)}
        nodes = {
            node: reason
            for node, reason in sorted(self.node_skip_reasons.items())
            if node not in covered
        }
        if not nodepools and not nodes:
            return {}
        return {"nodepools": nodepools, "nodes": nodes}

    @abc.abstractmethod
    def resolve_raw_nodes(self) -> list[str]:
        """Resolves raw targeted nodes based on CLI arguments purely."""
        pass

    @abc.abstractmethod
    def get_nodes_under_test(self) -> list[str]:
        """Determine which nodes to test based on provided parameters.

        Busy and not-ready nodes are excluded, and so are nodes targeted by
        other CHS runs, which are logged with the runs targeting them.
        """
        pass

    def get_tpu_slice_summary(self, nodes: list[str]) -> TpuSliceSummary | None:
        return None

    def get_tpu_nodepool_topologies(self) -> dict[str, str]:
        """Returns the slice topology of each targeted TPU node pool."""
        return {}

    def get_idle_tpu_nodepools(self, nodes: list[str]) -> set[str]:
        """Returns the TPU node pools of the nodes.

        Node pools with a busy node are left out.
        """
        return set()

    def run_preview_lines(self) -> list[str]:
        """Returns scheduler-specific lines for the run preview."""
        return []

    def supports_tiered_suites(self) -> bool:
        """Returns whether the current run plan supports tiered suites."""
        return True

    @abc.abstractmethod
    def write_ramble_config(
        self,
        workspace_config_dir: str,
        tests: list[dict[str, Any]] | None,
        machine_type: str,
        deadline: int | None = None,
        run_id: str | None = None,
        images_dir: str | None = None,
        experimental: bool = False,
    ) -> None:
        """Writes the Ramble configuration file for the workspace.

        Args:
          workspace_config_dir: Directory to write the config file to.
          tests: List of tests to run.
          machine_type: The machine type of the cluster nodes.
          deadline: The deadline for the job in seconds.
          run_id: The user-facing run ID.
          images_dir: Directory holding the container images.
          experimental: Whether alpha and beta features are enabled.
        """
        pass

    @abc.abstractmethod
    def cancel_jobs(self, job_ids: list[str]) -> None:
        """Cancels specific jobs by their IDs."""
        pass

    @abc.abstractmethod
    def extract_job_id(self, experiment_dir: str) -> str:
        """Extracts the job ID from the experiment directory.

        Args:
            experiment_dir: The path to the experiment directory.

        Returns:
            The job ID as a string.
        """
        pass

    @abc.abstractmethod
    def get_job_statuses(self, job_ids: list[str]) -> dict[str, str]:
        """Gets the status of the given jobs.

        Args:
            job_ids: A list of job IDs to check.

        Returns:
            A dictionary mapping job IDs to their status (e.g., 'RUNNING',
            'COMPLETED', 'FAILED').
        """
        pass

    def poll_jobs(self, job_ids: list[str]) -> dict[str, JobState]:
        """Starts waiting jobs that can run and returns their states."""
        return {
            job_id: JobState(status)
            for job_id, status in self.get_job_statuses(job_ids).items()
        }

    def get_start_failures(self, job_ids: list[str]) -> dict[str, ReasonCode]:
        """Returns active jobs that cannot schedule or start, with causes."""
        return {}

    def submit_experiments(self, experiment_dirs: list[str]) -> dict[str, str]:
        """Submits experiments without running the Ramble batch scripts."""
        raise NotImplementedError

    def uses_custom_submission(self, workspace_path: str) -> bool:
        """Whether to submit via submit_experiments instead of Ramble."""
        return self.submits_directly

    def bind_run_context(
        self, app_data: Any, workspace_name: str, workspace_path: str
    ) -> None:
        """Attaches workspace context for polling and metadata sync."""

    def sync_run_metadata(
        self, app_data: Any, workspace_name: str, workspace_path: str
    ) -> None:
        """Syncs scheduler-captured node metadata before report generation."""

    def manages_startup_timeout(self, job_id: str) -> bool:
        """Whether poll_jobs enforces startup timeouts for job_id directly."""
        return False

    @abc.abstractmethod
    def fetch_job_log(self, job_id: str, log_path: str) -> None:
        """Fetches the log for a completed job and saves it to the given path.

        Args:
            job_id: The ID of the job to fetch logs for.
            log_path: The path to save the log file to.
        """
        pass
