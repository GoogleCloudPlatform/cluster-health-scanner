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

"""Slurm scheduler implementation for Cluster Health Scanner."""

import collections
import concurrent.futures
from contextlib import ExitStack
import functools
import importlib.resources as pkg_resources
import itertools
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

import click
import google.auth
import yaml

from chs import exceptions as ex
from chs import image, resources, tpu_runtime_versions
from chs.constants import (
    SLURM_CMD_TIMEOUT_SEC,
    SLURM_EMPTY_VALUES,
    SLURM_RUN_ID_COMMENT_PREFIX,
)
from chs.resources import is_tpu, normalize_machine_type
from chs.schedulers import slurm_dynamic, slurm_tpu
from chs.schedulers.base import BaseScheduler, TpuSliceSummary
from chs.testkit import context as testkit_context
from chs.utils import file_utils
from chs.utils.formatting import (
    MAX_NAMES_SHOWN,
    format_names,
    format_skip_reasons,
    group_by_reason,
)
from chs.utils.lifecycle import JobState, JobStatus, ReasonCode
from chs.utils.topology import load_topology

_MAX_CONCURRENT_API_REQUESTS = 10
_MAX_CONCURRENT_HOSTLIST_EXPANSIONS = 10
_SETUP_ALLOWANCE_SEC = 900

_BENIGN_SCANCEL_ERROR = re.compile(
    r"already completing or completed|Invalid job id specified"
)


def _parse_slurm_config(output: str) -> dict[str, str]:
    """Parses the `Key = Value` lines of `scontrol show config`."""
    config = {}
    for line in output.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip():
            config[key.strip()] = value.strip()
    return config


def _read_exp_markers(exp_dir: str) -> tuple[int | None, str]:
    """Returns (exit_code, step_err) recorded for a slice experiment."""
    if not exp_dir:
        return None, ""
    try:
        raw_exit = Path(exp_dir, ".chs_exit").read_text().strip()
    except OSError:
        return None, ""
    if not raw_exit.isdigit():
        return None, ""
    try:
        step_err = Path(exp_dir, ".chs_step_err").read_text().strip()
    except OSError:
        step_err = ""
    return int(raw_exit), step_err


def _sbatch_nodes(script: str) -> list[str]:
    """Returns the node list from an experiment's `#SBATCH -w` header."""
    try:
        content = Path(script).read_text()
    except OSError as e:
        raise ex.ChsSchedulerException(f"Cannot read {script}: {e}") from e
    match = re.search(r"^#SBATCH\s+-w\s+(\S+)", content, re.MULTILINE)
    return [n for n in match.group(1).split(",") if n] if match else []


def _script_container_image(script: str) -> str:
    """Returns the expanded `--container-image` path from a script, or ''."""
    for candidate in (
        Path(script),
        Path(script).with_name("execute_experiment"),
    ):
        try:
            content = candidate.read_text()
        except OSError:
            continue
        match = re.search(r"--container-image[= ](\S+)", content)
        path = match.group(1).strip("'\"") if match else ""
        if path and "{" not in path:
            return path
    return ""


def boolean_representer(dumper, data):
    return dumper.represent_scalar("tag:yaml.org,2002:bool", str(data))


yaml.Dumper.add_representer(bool, boolean_representer)

logger = logging.getLogger(__name__)


def _chs_container_variables(chs_image: str) -> dict[str, str]:
    """Returns the variables that run TPU tests in the CHS image via pyxis.

    enroot names a registry image `docker://<registry>#<path>:<tag>`.
    """
    registry, _, path = chs_image.partition("/")
    return {
        "chs_container_uri": f"docker://{registry}#{path}",
        "chs_container_name": path.rsplit("/", 1)[-1],
    }


class SlurmScheduler(BaseScheduler):
    """Slurm scheduler implementation."""

    _INTERDOMAIN_RESTRICTED_MACHINE_TYPES = frozenset(
        {
            "a4x-highgpu-4g",
            "a4x-maxgpu-4g-metal",
        }
    )

    @property
    def _enroot_paths(self) -> dict[str, str]:
        """Dictionary of Enroot paths, allowing environment overrides."""
        # TODO: Find a more robust way to manage enroot paths.
        base = os.getenv(
            "ENROOT_BASE", os.path.join(os.path.expanduser("~"), ".enroot")
        )
        paths = {
            "ENROOT_RUNTIME_PATH": os.getenv(
                "ENROOT_RUNTIME_PATH", os.path.join(base, "run")
            ),
            "ENROOT_CACHE_PATH": os.getenv(
                "ENROOT_CACHE_PATH", os.path.join(base, "cache")
            ),
            "ENROOT_CONFIG_CREDENTIALS": os.getenv(
                "ENROOT_CONFIG_CREDENTIALS", os.path.join(base, ".credentials")
            ),
        }
        if self._runs_tpu:
            temp = os.getenv("ENROOT_TEMP_PATH") or os.path.join(
                tempfile.gettempdir(), str(os.getuid()), "tmp"
            )
            paths["ENROOT_TEMP_PATH"] = os.path.abspath(temp)
        return paths

    def __init__(
        self,
        nodes: str | None = None,
        nodelists: str | None = None,
        partitions: str | None = None,
        nodepools: str | None = None,
        layout: str | None = None,
        superslice: bool = False,
    ):
        super().__init__()

        if nodepools:
            raise ex.ChsValidationError(
                "The --nodepools flag is Kubernetes-specific and cannot be "
                "used with the Slurm scheduler. Please use --nodes, "
                "--nodelists, or --partitions instead."
            )
        if superslice:
            raise ex.ChsValidationError(
                "The --superslice flag is Kubernetes-specific and cannot be "
                "used with the Slurm scheduler."
            )

        self.nodes_arg = nodes
        self.nodelists_arg = nodelists
        self.partitions_arg = partitions
        self.layout_arg = layout
        self._resolved_nodes: list[str] | None = None
        self._resolved_raw_nodes: list[str] | None = None
        self._slurm_config: dict[str, str] | None = None
        self._tpu_inventory: slurm_tpu.TpuSliceInventory | None = None
        self._runs_tpu = False
        self._dynamic_partitions: dict[str, slurm_dynamic.DynamicPartition] = {}
        self._dynamic_plan: list[slurm_tpu.TpuSlice] = []
        self.suite_deadline: int | None = None
        self._boot_tracker: slurm_dynamic.SliceBootTracker | None = None
        self._app_data: Any = None
        self._workspace_name: str = ""
        self._workspace_path: str = ""
        self._run_id: str = ""
        self._lost_jobs: dict[str, ReasonCode] = {}
        self._refreshed_dirs: set[str] = set()
        self.node_to_accelerator_ids: dict[str, list[str]] = {}

    def bind_run_context(
        self, app_data: Any, workspace_name: str, workspace_path: str
    ) -> None:
        """Attaches run registry and workspace paths for polling."""
        self._app_data = app_data
        self._workspace_name = workspace_name
        self._workspace_path = workspace_path

    def sync_run_metadata(
        self, app_data: Any, workspace_name: str, workspace_path: str
    ) -> None:
        """Syncs node metadata and hardware inventory for slice runs."""
        self.bind_run_context(app_data, workspace_name, workspace_path)
        inv = self._load_workspace_tpu_inventory()
        if not inv.get("tpu_slice_jobs"):
            return
        if app_data and workspace_name:
            run_data = app_data.get_run(workspace_name) or {}
            for attr in (
                "node_to_instance_id",
                "node_to_physical_host",
                "node_to_accelerator_ids",
            ):
                for node, value in (run_data.get(attr) or {}).items():
                    getattr(self, attr).setdefault(node, value)
        self._ingest_slice_node_metadata()
        inv_nodes = inv.get("nodes") or []
        if inv_nodes and inv.get("tpu_slices"):
            self.write_hardware_inventory(self._workspace_path, nodes=inv_nodes)

    def manages_startup_timeout(self, job_id: str) -> bool:
        """Returns whether poll_jobs enforces startup timeout for job_id."""
        return ":" in job_id

    @property
    def name(self) -> str:
        return "slurm"

    def get_cluster_name(self) -> str | None:
        """Returns the Slurm cluster name, reusing the config if available."""
        try:
            name = self._read_slurm_config(timeout=5).get("ClusterName")
            return (
                name
                if name and name.lower() not in SLURM_EMPTY_VALUES
                else None
            )
        except (OSError, subprocess.SubprocessError) as e:
            logger.debug("scontrol query failed: %s", e)
            return None

    def _run_srun(self, args: list[str], timeout: int = 60) -> str:
        """Runs a command via srun and returns filtered output."""
        cmd = ["srun", "-N1", "-n1"]
        if self.partitions_arg:
            cmd.extend(["-p", self.partitions_arg])
        cmd.extend(args)
        result = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            check=True,
            timeout=timeout,
        )
        return result.stdout.strip()

    def _run_slurm_cmd(
        self,
        cmd: list[str],
        check: bool = False,
        timeout: int = SLURM_CMD_TIMEOUT_SEC,
    ) -> subprocess.CompletedProcess:
        """Runs a Slurm client command with a timeout."""
        return subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            check=check,
            timeout=timeout,
        )

    def _discover_network_interfaces(self) -> list[str]:
        """
        Discovers physical network interfaces from the routing table.
        Uses the default route interface as an anchor to find siblings.
        """
        try:
            default_out = self._run_srun(["ip", "route", "show", "default"])
            anchor_match = re.search(r"dev\s+(\S+)", default_out)

            prefix = ""
            if anchor_match and (
                m := re.match(r"^[a-zA-Z]+", anchor_match.group(1))
            ):
                prefix = m.group(0)
                logger.debug("Anchor interface prefix: %s", prefix)

            route_out = self._run_srun(["ip", "route", "show"])
            all_ifaces = set(re.findall(r"dev\s+(\S+)", route_out))
            excluded = ("docker", "veth", "br-", "lo")
            interfaces = sorted(
                [
                    iface
                    for iface in all_ifaces
                    if not iface.startswith(excluded)
                    and (prefix and iface.startswith(prefix))
                ]
            )

            logger.debug("Detected network interfaces: %r", interfaces)
            return interfaces

        except Exception as e:
            raise ex.NetworkDiscoveryException(
                f"Unexpected error during network discovery: {e}"
            ) from e

    def resolve_raw_nodes(self) -> list[str]:
        """Resolves targeted nodes from CLI args and discovers TPU slices."""
        if self._resolved_raw_nodes is not None:
            return self._resolved_raw_nodes

        self.node_skip_reasons = {}

        if (
            bool(self.nodes_arg)
            + bool(self.nodelists_arg)
            + bool(self.partitions_arg)
        ) > 1:
            raise click.UsageError(
                "Only one of --nodes, --nodelists, or --partitions can be "
                "provided."
            )

        raw_nodes = []
        if self.nodes_arg:
            raw_nodes = [
                n.strip() for n in self.nodes_arg.split(",") if n.strip()
            ]

        elif self.nodelists_arg:
            try:
                output = subprocess.run(
                    ["scontrol", "show", "hostname", self.nodelists_arg],
                    text=True,
                    check=True,
                    capture_output=True,
                    timeout=5,
                ).stdout.strip()
                raw_nodes = [n for n in output.split("\n") if n]
            except (subprocess.SubprocessError, FileNotFoundError) as e:
                raise ex.ChsSchedulerException(
                    f"Failed to expand nodelists: {e}"
                ) from e

        else:
            sinfo_cmd = ["sinfo", "-e", "-N", "-h", "-o", "%N"]
            if self.partitions_arg:
                sinfo_cmd.extend(["-p", self.partitions_arg])
            try:
                output = self._run_slurm_cmd(
                    sinfo_cmd, check=True
                ).stdout.strip()
                raw_nodes = [
                    line.strip() for line in output.split("\n") if line.strip()
                ]
            except (subprocess.SubprocessError, FileNotFoundError) as e:
                raise ex.ChsSchedulerException(
                    f"Failed to get raw nodes: {e}"
                ) from e

        raw_nodes = list(dict.fromkeys(raw_nodes))
        self._resolved_raw_nodes = self._select_tpu_nodes(raw_nodes)
        return self._resolved_raw_nodes

    def _slurm_stdout(self, cmd: list[str]) -> str:
        return self._run_slurm_cmd(cmd, check=True).stdout

    def _read_slurm_config(
        self, timeout: int = SLURM_CMD_TIMEOUT_SEC
    ) -> dict[str, str]:
        """Returns `scontrol show config`, read once per scheduler."""
        if self._slurm_config is None:
            self._slurm_config = _parse_slurm_config(
                self._run_slurm_cmd(
                    ["scontrol", "show", "config"], check=True, timeout=timeout
                ).stdout
            )
        return self._slurm_config

    def _requested_partitions(self) -> list[str]:
        return [
            p.strip()
            for p in (self.partitions_arg or "").split(",")
            if p.strip()
        ]

    def _record_skips(self, reasons: dict[str, str]) -> None:
        self.node_skip_reasons.update(reasons)
        for reason, count, names in group_by_reason(reasons):
            logger.warning("Skipping %d node(s), %s: %s", count, reason, names)

    def _find_targeted_nodes(self, nodes: list[str]) -> dict[str, str]:
        """Records the first competing run per node, in run ID order."""
        skipped: dict[str, str] = {}
        for run_id, run_nodes in sorted(
            self.find_runs_targeting_nodes(nodes).items()
        ):
            for node in run_nodes:
                skipped.setdefault(node, f"targeted by CHS run '{run_id}'")
        return skipped

    def _select_tpu_nodes(self, raw_nodes: list[str]) -> list[str]:
        """Filters raw_nodes to testable TPU nodes and plans slices."""
        if not raw_nodes:
            return raw_nodes
        try:
            nodes = slurm_tpu.list_nodes(self._slurm_stdout)
        except (OSError, subprocess.SubprocessError) as e:
            if self.layout_arg:
                raise ex.ChsSchedulerException(
                    "Could not list the GRES of the Slurm nodes to validate "
                    f"--layout: {ex.format_subprocess_error(e)}"
                ) from e
            logger.warning(
                "Could not list the GRES of the Slurm nodes, so TPU nodes "
                "are not detected: %s",
                ex.format_subprocess_error(e),
            )
            return raw_nodes
        tpu_nodes = [n for n in raw_nodes if n in nodes and nodes[n].is_tpu]
        if not tpu_nodes:
            if self.layout_arg:
                raise ex.ChsValidationError(
                    "--layout applies to TPU slices, and the targeted nodes "
                    "have no TPUs."
                )
            return raw_nodes

        named_flag = (
            "--nodes"
            if self.nodes_arg
            else ("--nodelists" if self.nodelists_arg else "")
        )

        @functools.cache
        def read_partitions() -> dict[str, slurm_tpu.SlurmPartition]:
            return slurm_tpu.parse_partitions(
                self._slurm_stdout(["scontrol", "show", "partition", "-o"])
            )

        requested = self._requested_partitions()
        try:
            slurm_cfg = self._read_slurm_config()
            slurm_tpu.check_tpu_support(slurm_cfg)
            plan = slurm_dynamic.plan_dynamic_slices(
                nodes,
                raw_nodes,
                requested=requested,
                named_flag=named_flag,
                layout=self.layout_arg,
                read_partitions=read_partitions,
                slurm_config=slurm_cfg,
                find_targeted_nodes=self._find_targeted_nodes,
            )
            if plan is not None:
                self._dynamic_partitions = plan.partitions
                self._dynamic_plan = plan.slices
                self._tpu_inventory = plan.inventory
                self._record_skips(plan.skip_reasons)
                return plan.selected_nodes
            if self.layout_arg:
                raise ex.ChsValidationError(
                    "--layout is only supported for dynamic TPU partitions; "
                    "static TPU slice shapes are fixed."
                )
            inventory = slurm_tpu.discover(
                self._slurm_stdout,
                self._expand_hostlists,
                nodes,
                tpu_nodes,
                requested,
                read_partitions=read_partitions,
            )
        except (OSError, subprocess.SubprocessError) as e:
            raise ex.ChsSchedulerException(
                "Failed to discover the TPU slices of the Slurm cluster: "
                f"{ex.format_subprocess_error(e)}"
            ) from e
        selected, reasons = slurm_tpu.select_static_nodes(
            nodes,
            raw_nodes,
            inventory,
        )
        self._tpu_inventory = inventory
        self._record_skips(reasons)
        if not any(n in nodes and nodes[n].is_tpu for n in selected):
            self._tpu_inventory = None
        if not selected:
            detail = format_skip_reasons(reasons)
            suffix = f" Skipped {detail}" if detail else ""
            raise ex.NoNodesProvidedException(
                f"No targeted TPU node can be tested.{suffix}"
            )
        return selected

    def _slice_time_limit(self) -> int:
        """Returns the slice job time limit in minutes."""
        deadline = self.suite_deadline or resources.DEFAULT_DEADLINE
        return math.ceil((deadline * 1.1 + _SETUP_ALLOWANCE_SEC) / 60)

    def run_preview_lines(self) -> list[str]:
        """Describes the dynamic slices the run will boot."""
        lines: list[str] = []
        for name, planned in itertools.groupby(
            self._dynamic_plan, key=lambda s: s.partition
        ):
            partition = self._dynamic_partitions[name]
            groups = collections.Counter(
                (s.nodeset, s.layout, len(s.nodes)) for s in planned
            )
            slices = "; ".join(
                f"{count} x {layout} ({vms} VM{'s' if vms > 1 else ''}) on "
                f"nodeset {nodeset}"
                for (nodeset, layout, vms), count in groups.items()
            )
            lines.append(
                f"Boots on {name}: {slices}; up to "
                f"{math.ceil(partition.boot_budget / 60)} min"
            )
            lines.append(
                f"Partition {name}: {len(partition.usable)} of "
                f"{partition.total_nodes} dynamic TPU slots idle"
            )
        return lines

    def supports_tiered_suites(self) -> bool:
        """Dynamic TPU slices disable tiered suites to avoid rebooting VMs
        between tiers.
        """
        return not self._dynamic_plan

    def detect_nodes_hardware(self, nodes: list[str]) -> list[str]:
        """Detects machine types; dynamic slices resolve type from GRES."""
        if self._dynamic_partitions and nodes:
            planned = {n for p in self._dynamic_plan for n in p.nodes}
            if planned.issuperset(nodes):
                if self.project_id is None:
                    try:
                        self.project_id = self._resolve_project_id()
                    except ex.ChsSchedulerException as e:
                        logger.debug(
                            "Could not resolve GCP project ID for dynamic "
                            "TPU run: %s",
                            e,
                        )
                return [
                    next(iter(self._dynamic_partitions.values())).machine_type
                ]
        machine_types = super().detect_nodes_hardware(nodes)
        if len(machine_types) == 1 and is_tpu(machine_types[0]):
            inventory = self._tpu_inventory
            if inventory is None or any(
                n not in inventory.node_partitions for n in nodes
            ):
                raise ex.ChsSchedulerException(
                    "Cannot verify the Slurm slice for every TPU node. "
                    "Check sinfo and the TPU GRES configuration."
                )
        return machine_types

    def _complete_slices(self, nodes: list[str]) -> list[slurm_tpu.TpuSlice]:
        if self._tpu_inventory is None:
            return []
        tested = set(nodes)
        return [
            tpu_slice
            for _, tpu_slice in sorted(self._tpu_inventory.slices.items())
            if tested.issuperset(tpu_slice.nodes)
        ]

    def _tpu_inventory_variables(self, nodes: list[str]) -> dict[str, Any]:
        """Returns complete TPU slices for the workspace inventory."""
        if self._tpu_inventory is None:
            return {}
        slices = self._complete_slices(nodes)
        dynamic_names = {s.name for s in self._dynamic_plan}
        slice_jobs: dict[str, dict[str, Any]] = {}
        for s in slices:
            part = (
                self._dynamic_partitions.get(s.partition)
                if s.name in dynamic_names
                else None
            )
            slice_jobs[s.name] = {
                "is_dynamic": s.name in dynamic_names,
                "job_id": "",
                "dir": "",
                "partition": s.partition,
                "layout": s.layout,
                "nodes": list(s.nodes),
                "boot_budget": (
                    part.boot_budget if part else slurm_dynamic.BOOT_MARGIN_SEC
                ),
            }
        result: dict[str, Any] = {
            "tpu_slices": {s.name: list(s.nodes) for s in slices},
            "tpu_slice_topologies": {s.name: s.topology for s in slices},
        }
        if slice_jobs:
            result["tpu_slice_jobs"] = slice_jobs
        return result

    def get_tpu_slice_summary(self, nodes: list[str]) -> TpuSliceSummary | None:
        """Counts the complete TPU slices of nodes per topology."""
        topologies = collections.Counter(
            s.topology for s in self._complete_slices(nodes)
        )
        if not topologies:
            return None
        return TpuSliceSummary(
            slice_type="dynamic" if self._dynamic_plan else "static",
            topologies=dict(sorted(topologies.items())),
            nodepool_count=None,
        )

    def get_accelerator_ids(self, nodes: list[str]) -> dict[str, list[str]]:
        """Returns TPU accelerator IDs pushed by booted slice nodes."""
        return {
            node: list(ids)
            for node in nodes
            if (ids := self.node_to_accelerator_ids.get(node))
        }

    def get_run_metadata(
        self, nodes: list[str], machine_type: str
    ) -> dict[str, Any]:
        """Records TPU physical hosts before Slurm releases the VMs."""
        if not is_tpu(normalize_machine_type(machine_type)):
            return {}
        return {"node_to_physical_host": dict(self.node_to_physical_host)}

    def get_cluster_metadata(
        self, nodes: list[str], machine_type: str
    ) -> dict[str, str]:
        """Returns JAX and libtpu versions from the CHS container image."""
        if not is_tpu(normalize_machine_type(machine_type)):
            return {}
        versions = tpu_runtime_versions.load()
        if versions is None:
            return {}
        return {"jax_version": versions.jax, "libtpu_version": versions.libtpu}

    def _load_workspace_tpu_inventory(
        self, workspace_path: str | None = None
    ) -> dict[str, Any]:
        """Loads chs_inventory.json for a workspace, or {} if unavailable."""
        path = workspace_path or self._workspace_path
        if not path:
            return {}
        try:
            return testkit_context.load_inventory(path, self.name)
        except (ex.ChsExecutionException, FileNotFoundError):
            return {}
        except ValueError as e:
            raise ex.ChsSchedulerException(
                f"Invalid TPU inventory in {path}: {e}"
            ) from e

    def _resolved_tpu_slices(
        self, nodes: list[str]
    ) -> tuple[list[tuple[tuple[str, ...], str]], dict[str, str]]:
        """Returns complete (slice_nodes, topology) pairs and partitions."""
        if self._tpu_inventory is not None:
            return (
                [(s.nodes, s.topology) for s in self._complete_slices(nodes)],
                dict(self._tpu_inventory.node_partitions),
            )
        inv = self._load_workspace_tpu_inventory()
        tpu_slices = inv.get("tpu_slices") or {}
        topologies = inv.get("tpu_slice_topologies") or {}
        tested = set(nodes)
        slices = [
            (tuple(slice_nodes), str(topologies.get(name) or ""))
            for name, slice_nodes in sorted(tpu_slices.items())
            if tested.issuperset(slice_nodes)
        ]
        node_partitions = {
            node: str(job["partition"])
            for name, job in (inv.get("tpu_slice_jobs") or {}).items()
            if isinstance(job, dict) and job.get("partition")
            for node in (job.get("nodes") or tpu_slices.get(name) or ())
        }
        return slices, node_partitions

    def get_tpu_slices_tested(self, nodes: list[str]) -> list[dict]:
        """Returns the multi-host TPU slices tested whole."""
        if not nodes:
            return []
        slices, _ = self._resolved_tpu_slices(nodes)
        return [
            {"topology": topo or "unknown", "nodes": sorted(slice_nodes)}
            for slice_nodes, topo in slices
            if len(slice_nodes) > 1
        ]

    def get_host_metadata(self, nodes: list[str]) -> dict[str, dict[str, str]]:
        """Returns partition, TPU topology, and GCE instance ID per node."""
        if not nodes:
            return {}
        slices, node_partitions = self._resolved_tpu_slices(nodes)
        node_topologies = {
            node: topo
            for slice_nodes, topo in slices
            if topo
            for node in slice_nodes
        }
        if not node_partitions and not node_topologies:
            return {}
        metadata_map: dict[str, dict[str, str]] = {}
        for node in nodes:
            entry: dict[str, str] = {}
            if partition := node_partitions.get(node, "").strip():
                entry["partition"] = partition
            if topo := node_topologies.get(node, "").strip():
                entry["tpu_topology"] = topo
            inst_id = str(self.node_to_instance_id.get(node, "")).strip()
            if (
                inst_id
                and not inst_id.startswith("default-")
                and inst_id != node
            ):
                entry["instance_id"] = inst_id
            if entry:
                metadata_map[node] = entry
        return metadata_map

    def get_nodes_under_test(self) -> list[str]:
        """Returns idle nodes not targeted by other CHS runs."""
        if self._resolved_nodes is not None:
            return self._resolved_nodes

        raw_nodes = self.resolve_raw_nodes()
        if self._dynamic_plan:
            self._resolved_nodes = raw_nodes
            return raw_nodes
        if not raw_nodes:
            self._resolved_nodes = []
            return []

        try:
            output = self._run_slurm_cmd(
                ["sinfo", "-e", "-t", "idle", "-N", "-h", "-o", "%N"],
                check=True,
            ).stdout.strip()
            idle_nodes = set(
                line.strip() for line in output.split("\n") if line.strip()
            )
        except (subprocess.SubprocessError, FileNotFoundError) as e:
            raise ex.ChsSchedulerException(
                f"Failed to get free nodes: {e}"
            ) from e

        busy_nodes = set(raw_nodes) - idle_nodes
        if busy_nodes:
            reason = (
                "Node is not idle (currently executing workloads or "
                "unavailable)."
            )
            logger.info(
                "Skipping %d node(s) (%s): %s",
                len(busy_nodes),
                format_names(sorted(busy_nodes)),
                reason,
            )
            self.record_skipped_nodes(busy_nodes, reason)

        targeted_nodes = set()
        for run_id, run_nodes in sorted(
            self.find_runs_targeting_nodes(raw_nodes).items()
        ):
            targeted_nodes.update(run_nodes)
            logger.warning(
                "Skipping %d node(s) targeted by CHS run '%s'.",
                len(run_nodes),
                run_id,
            )
            self.record_skipped_nodes(
                run_nodes, f"Targeted by CHS run '{run_id}'."
            )

        valid_nodes = [
            node
            for node in raw_nodes
            if node in idle_nodes and node not in targeted_nodes
        ]
        if self._tpu_inventory is not None:
            valid_nodes, dropped = slurm_tpu.apply_slice_completeness(
                self._tpu_inventory, valid_nodes
            )
            self._record_skips(dropped)
        self._resolved_nodes = valid_nodes
        return self._resolved_nodes

    def get_topology(self) -> dict[str, dict[str, list[str]]]:
        """Discovers network topology using the GCE API via gcloud.

        Returns a dictionary mapping block names to dicts of subblocks to lists
        of nodes. Dynamic TPU slices have no VMs before boot, so they return
        empty and populate topology.json from compute-node metadata after boot.
        """
        if self._dynamic_plan:
            return {}
        nodes = self.get_nodes_under_test()
        if not nodes:
            return {}

        # Lazy import to avoid heavy compute_v1 import overhead on CLI startup.
        from google.api_core.exceptions import GoogleAPICallError
        from google.cloud import compute_v1

        try:
            credentials, project = google.auth.default()
            if not project:
                logger.warning(
                    "Could not determine GCP project via Application Default"
                    " Credentials. GCE topology discovery skipped. Set"
                    " 'GOOGLE_CLOUD_PROJECT' or run 'gcloud auth"
                    " application-default login'."
                )
                return {}

            client = compute_v1.InstancesClient()
            topology: dict[str, dict[str, list[str]]] = {}
            batch_size = 100

            def fetch_batch(batch_nodes):
                filter_str = " OR ".join([f'name = "{n}"' for n in batch_nodes])
                request = compute_v1.AggregatedListInstancesRequest(
                    project=project,
                    filter=filter_str,
                )
                return client.aggregated_list(request=request)

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=_MAX_CONCURRENT_API_REQUESTS
            ) as executor:
                futures = [
                    executor.submit(fetch_batch, nodes[i : i + batch_size])
                    for i in range(0, len(nodes), batch_size)
                ]

                for future in concurrent.futures.as_completed(futures):
                    page_result = future.result()
                    for zone, instances_in_zone in page_result:
                        if instances_in_zone.instances:
                            for item in instances_in_zone.instances:
                                name = item.name
                                if not name:
                                    continue

                                resource_status = getattr(
                                    item, "resource_status", None
                                )
                                if not resource_status:
                                    continue
                                topo_info = getattr(
                                    resource_status,
                                    "physical_host_topology",
                                    None,
                                )
                                if not topo_info:
                                    continue

                                block = topo_info.block or "default-block"
                                subblock = (
                                    topo_info.subblock or "default-subblock"
                                )

                                topology.setdefault(block, {}).setdefault(
                                    subblock, []
                                ).append(name)

            return topology

        except GoogleAPICallError as e:
            logger.warning(
                "Failed to retrieve node topology information "
                "via the Slurm API. Error: %s",
                e,
            )
            return {}
        except Exception as e:
            logger.error(
                "Encountered an unexpected error while discovering "
                "Slurm node topology. Error: %s",
                e,
            )
            return {}

    def _ensure_enroot_directories(self) -> None:
        """Creates the Enroot directories, except the credentials file."""
        for k, d in self._enroot_paths.items():
            if k != "ENROOT_CONFIG_CREDENTIALS" and not os.path.exists(d):
                try:
                    os.makedirs(d, exist_ok=True)
                    logger.debug("Created Enroot directory: %s", d)
                except OSError as e:
                    raise ex.ChsSchedulerException(
                        f"Failed to create Enroot directory {d}: {e}"
                    ) from e

    def get_extra_env(self) -> dict[str, str]:
        """Returns extra environment variables for the scheduler."""
        return self._enroot_paths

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
        self._runs_tpu = is_tpu(machine_type)
        self._ensure_enroot_directories()
        nodes = self.get_nodes_under_test()
        logger.debug("Configuring workspace with slurm_template.yaml")
        template_path = pkg_resources.files("chs.schedulers").joinpath(
            "slurm_template.yaml"
        )
        with pkg_resources.as_file(template_path) as p:
            with open(p, "r") as f:
                config = yaml.safe_load(f)

        tcp_interfaces_str = ""
        if not self._runs_tpu:
            tcp_interfaces = self._discover_network_interfaces()
            if not tcp_interfaces:
                raise ex.NetworkDiscoveryException(
                    "Network discovery failed on Slurm. "
                    "Could not identify required TCP interfaces."
                )
            tcp_interfaces_str = ",".join(tcp_interfaces)

        images_dir_value = images_dir or "{workload_input_dir}"

        variables = config["ramble"]["variables"]
        variables["nodes"] = []
        variables["machine_type"] = machine_type
        variables["tests"] = tests or []
        variables["container_dir"] = images_dir_value
        variables["tcp_interfaces"] = tcp_interfaces_str

        if deadline is not None:
            variables["deadline"] = deadline
            self.suite_deadline = deadline
        if run_id:
            self._run_id = run_id

        variables["chs_run_id"] = run_id
        variables["chs_experimental"] = "true" if experimental else "false"
        variables["allow_interdomain_pairs"] = self.allow_interdomain_pairs(
            machine_type
        )
        if self._runs_tpu:
            variables.update(_chs_container_variables(image.get_image()))

        logger.debug("Configuration: %r", config)

        self._write_topology_json(workspace_config_dir)
        workspace = os.path.dirname(workspace_config_dir)
        self._workspace_path = workspace or self._workspace_path
        tpu_vars = self._tpu_inventory_variables(nodes)

        testkit_context.write_inventory(
            workspace_config_dir,
            {
                "nodes": nodes,
                **tpu_vars,
            },
        )

        with open(os.path.join(workspace_config_dir, "ramble.yaml"), "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    def allow_interdomain_pairs(self, machine_type: str = "") -> bool:
        """Returns whether the scheduler allows cross-domain node pairs."""
        # TODO: Revisit after we fix inter partition scheduling.
        return (
            normalize_machine_type(machine_type).lower()
            not in self._INTERDOMAIN_RESTRICTED_MACHINE_TYPES
        )

    def uses_custom_submission(self, workspace_path: str) -> bool:
        """Returns whether the workspace submits experiments via slice jobs."""
        return bool(
            self._load_workspace_tpu_inventory(workspace_path).get(
                "tpu_slice_jobs"
            )
        )

    def _group_slice_experiments(
        self,
        experiment_dirs: list[str],
        slice_jobs: dict[str, dict[str, Any]],
        tpu_slices: dict[str, list[str]],
    ) -> tuple[
        dict[str, list[tuple[str, str]]],
        dict[str, list[tuple[str, str]]],
    ]:
        """Validates experiment nodes and groups steps per slice."""
        node_slices = {
            node: name for name, nodes in tpu_slices.items() for node in nodes
        }
        rows: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
        by_slice: dict[str, list[tuple[str, str]]] = collections.defaultdict(
            list
        )
        batch_state: dict[str, tuple[str, int, set[str]]] = {}
        for experiment_dir in experiment_dirs:
            script = os.path.join(experiment_dir, "slurm_experiment_sbatch")
            nodes = _sbatch_nodes(script)
            app, workload, name = Path(experiment_dir).parts[-3:]
            slice_name = node_slices.get(nodes[0]) if nodes else None
            if slice_name not in slice_jobs or any(
                node_slices.get(node) != slice_name for node in nodes
            ):
                node_desc = format_names(nodes, MAX_NAMES_SHOWN) or "?"
                raise ex.ChsSchedulerException(
                    f"Experiment {name} runs on {node_desc}, "
                    "which is in no planned TPU slice."
                )
            base_group = f"{app}/{workload}"
            node_set = set(nodes)
            prev_base, batch_idx, used_nodes = batch_state.get(
                slice_name, ("", 0, set())
            )
            if prev_base != base_group:
                batch_idx, used_nodes = 0, set(node_set)
            elif used_nodes & node_set:
                batch_idx, used_nodes = batch_idx + 1, set(node_set)
            else:
                used_nodes |= node_set
            batch_state[slice_name] = (base_group, batch_idx, used_nodes)
            group = f"{base_group}#{batch_idx}" if batch_idx else base_group
            rows[slice_name].append((group, script))
            by_slice[slice_name].append(
                (f"{base_group}/{name}", experiment_dir)
            )
        return rows, by_slice

    def _slice_spec(
        self,
        name: str,
        raw_spec: dict[str, Any],
        tpu_slices: dict[str, list[str]],
    ) -> slurm_dynamic.SliceBootSpec:
        """Builds a SliceBootSpec, filling nodes from tpu_slices if absent."""
        if not raw_spec.get("nodes") and name in tpu_slices:
            raw_spec = {**raw_spec, "nodes": list(tpu_slices[name])}
        return slurm_dynamic.SliceBootSpec.from_inventory(name, raw_spec)

    def submit_experiments(self, experiment_dirs: list[str]) -> dict[str, str]:
        """Writes self-contained slice scripts and submits one job per slice."""
        if not experiment_dirs:
            return {}
        workspace = str(Path(experiment_dirs[0]).parents[3])
        self._workspace_path = workspace or self._workspace_path
        config_dir = os.path.join(workspace, "configs")
        inventory = testkit_context.load_inventory(workspace, self.name)
        slice_jobs = inventory.get("tpu_slice_jobs", {})
        tpu_slices = inventory.get("tpu_slices", {})
        rows, by_slice = self._group_slice_experiments(
            experiment_dirs, slice_jobs, tpu_slices
        )

        run_id = self._run_id
        ramble_path = os.path.join(config_dir, "ramble.yaml")
        if (not run_id or self.suite_deadline is None) and os.path.exists(
            ramble_path
        ):
            ramble_vars = (
                (yaml.safe_load(Path(ramble_path).read_text()) or {})
                .get("ramble", {})
                .get("variables", {})
            )
            run_id = run_id or str(ramble_vars.get("chs_run_id") or "")
            if (
                self.suite_deadline is None
                and ramble_vars.get("deadline") is not None
            ):
                self.suite_deadline = int(ramble_vars["deadline"])

        time_limit = self._slice_time_limit()
        slices_dir = os.path.join(workspace, "slices")
        nodes_dir = os.path.join(config_dir, "nodes")
        os.makedirs(slices_dir, exist_ok=True)
        os.makedirs(nodes_dir, exist_ok=True)
        commands: dict[str, list[str]] = {}
        max_budget = 0
        for slice_name, slice_rows in rows.items():
            spec = self._slice_spec(
                slice_name, slice_jobs[slice_name], tpu_slices
            )
            slice_script = os.path.join(slices_dir, f"{slice_name}.sh")
            started_path = os.path.join(slices_dir, f"{slice_name}.started")
            max_budget = max(max_budget, spec.boot_budget)
            Path(started_path).unlink(missing_ok=True)
            for _, exp_dir in by_slice[slice_name]:
                for marker in (".chs_exit", ".chs_step_err", ".chs_step_exit"):
                    Path(exp_dir, marker).unlink(missing_ok=True)
            container_image = next(
                (
                    img
                    for _, s in slice_rows
                    if (img := _script_container_image(s))
                ),
                "",
            )
            Path(slice_script).write_text(
                slurm_dynamic.render_slice_script(
                    slice_rows,
                    started_marker=started_path,
                    nodes_dir=nodes_dir,
                    container_image=container_image,
                )
            )
            os.chmod(slice_script, 0o755)
            commands[slice_name] = [
                "sbatch",
                "--parsable",
                "--exclusive",
                *([] if spec.is_dynamic else ["--no-requeue"]),
                "-p",
                spec.partition,
                f"--layout={spec.layout}",
                "-w",
                ",".join(spec.nodes),
                "-J",
                f"chs-slice-{slice_name}",
                f"--comment={SLURM_RUN_ID_COMMENT_PREFIX}{run_id}",
                f"--time={time_limit}",
                f"--deadline=now+{spec.boot_budget + time_limit * 60}seconds",
                f"--chdir={slices_dir}",
                "-o",
                os.path.join(slices_dir, f"{slice_name}-%j.out"),
                slice_script,
            ]

        active_slice_jobs: dict[str, dict[str, Any]] = {}
        job_to_dir: dict[str, str] = {}
        submitted: list[str] = []
        with ExitStack() as rollback:
            rollback.callback(
                self._cancel_slice_jobs,
                submitted,
                "partial TPU slice submission",
            )
            for slice_name, cmd in commands.items():
                raw_spec = slice_jobs[slice_name]
                try:
                    output = self._slurm_stdout(cmd).strip()
                except (OSError, subprocess.SubprocessError) as e:
                    raise ex.ChsSchedulerException(
                        f"Failed to submit TPU slice {slice_name} "
                        f"({raw_spec.get('layout', '')}): "
                        f"{ex.format_subprocess_error(e)}"
                    ) from e
                job_id = output.partition(";")[0]
                if not job_id.isdigit():
                    raise ex.ChsSchedulerException(
                        f"Unexpected job ID from sbatch for TPU slice "
                        f"{slice_name}: {output!r}"
                    )
                submitted.append(job_id)
                raw_spec.update(job_id=job_id, dir=slices_dir)
                active_slice_jobs[slice_name] = raw_spec
                for exp_key, exp_dir in by_slice[slice_name]:
                    job_to_dir[f"{job_id}:{exp_key}"] = exp_dir

            for full_id, exp_dir in job_to_dir.items():
                Path(exp_dir, ".slurm_job").write_text(
                    f"{full_id.partition(':')[0]}\n"
                )
            for name in slice_jobs.keys() - active_slice_jobs.keys():
                slice_jobs[name].update(job_id="", dir="")
            testkit_context.write_inventory(config_dir, inventory)
            rollback.pop_all()

        self._boot_tracker = None
        partitions = ", ".join(
            dict.fromkeys(
                j["partition"]
                for j in active_slice_jobs.values()
                if j.get("partition")
            )
        )
        logger.info(
            "Submitted %d TPU slice job(s)%s (jobs %s); tests begin once "
            "slices start (up to %d min).",
            len(submitted),
            f" on {partitions}" if partitions else "",
            format_names(submitted, MAX_NAMES_SHOWN),
            math.ceil(max_budget / 60),
        )
        return job_to_dir

    def _cancel_slice_jobs(self, job_ids: list[str], scope: str) -> None:
        try:
            self._scancel(job_ids, scope)
        except ex.ChsCancellationException as e:
            logger.warning("Could not cancel TPU jobs %s: %s", job_ids, e)

    def poll_jobs(self, job_ids: list[str]) -> dict[str, JobState]:
        """Returns job states; unstarted or lost slice tests get a reason."""
        statuses = self.get_job_statuses(job_ids)
        return {
            job_id: JobState(status, self._lost_jobs.get(job_id))
            for job_id, status in statuses.items()
        }

    def _show_slice_job(self, job_id: str) -> str:
        """Returns scontrol output for job_id, or '' if aged out."""
        try:
            result = self._run_slurm_cmd(["scontrol", "show", "job", job_id])
        except (OSError, subprocess.SubprocessError) as e:
            raise ex.ChsSchedulerException(
                f"Failed to query Slurm job {job_id}: "
                f"{ex.format_subprocess_error(e)}"
            ) from e
        if result.returncode == 0:
            return result.stdout.strip()
        stderr = result.stderr.strip()
        if "Invalid job id" in stderr:
            return ""
        raise ex.ChsSchedulerException(
            f"scontrol show job {job_id} failed: {stderr or result.returncode}"
        )

    def _ensure_boot_tracker(self) -> slurm_dynamic.SliceBootTracker | None:
        """Returns the SliceBootTracker for active slice jobs, if any."""
        if self._boot_tracker is not None:
            return self._boot_tracker
        inventory = self._load_workspace_tpu_inventory()
        raw_jobs = inventory.get("tpu_slice_jobs") or {}
        if not raw_jobs:
            return None
        tpu_slices = inventory.get("tpu_slices") or {}
        specs = {
            name: spec
            for name, data in raw_jobs.items()
            if (spec := self._slice_spec(name, data, tpu_slices)).job_id
        }
        if not specs:
            return None
        self._boot_tracker = slurm_dynamic.SliceBootTracker(specs)
        return self._boot_tracker

    def _ingest_slice_node_metadata(self) -> None:
        """Ingests per-node GCE metadata JSON pushed by booted slice nodes."""
        if not self._workspace_path:
            return
        nodes_dir = os.path.join(self._workspace_path, "configs", "nodes")
        if not os.path.isdir(nodes_dir):
            return
        slurm_dynamic.refresh_nfs_dir(nodes_dir)
        try:
            entries = sorted(os.listdir(nodes_dir))
        except OSError:
            return

        new_ids: dict[str, str] = {}
        new_hosts: dict[str, str] = {}
        new_acc: dict[str, list[str]] = {}
        new_topo: list[tuple[str, str, str]] = []
        for entry in entries:
            if entry.startswith(".") or not entry.endswith(".json"):
                continue
            payload = file_utils.load_json(os.path.join(nodes_dir, entry), dict)
            if not payload:
                continue
            node = str(
                payload.get("node") or entry.removesuffix(".json")
            ).strip()
            if not node:
                continue
            if inst_id := str(payload.get("instance_id") or "").strip():
                new_ids[node] = inst_id
            physical_host = str(payload.get("physical_host") or "").strip()
            topo = payload.get("physical_host_topology")
            if isinstance(topo, dict):
                block = str(topo.get("block") or "").strip()
                subblock = str(
                    topo.get("subblock") or topo.get("subBlock") or ""
                ).strip()
                host = str(topo.get("host") or "").strip()
                if not physical_host and block and subblock and host:
                    physical_host = f"/{block}/{subblock}/{host}"
                if block or subblock:
                    new_topo.append(
                        (
                            node,
                            block or "default-block",
                            subblock or "default-subblock",
                        )
                    )
            if physical_host:
                new_hosts[node] = physical_host
            raw_acc = payload.get("accelerator_ids")
            if isinstance(raw_acc, list):
                acc = sorted(
                    {
                        x.strip()
                        for x in raw_acc
                        if isinstance(x, str) and x.strip()
                    }
                )
                if acc:
                    new_acc[node] = acc

        if new_ids or new_hosts or new_acc:
            if self._app_data and self._workspace_name:
                run_data = self._app_data.get_run(self._workspace_name) or {}
                merged: dict[str, Any] = {
                    "node_to_instance_id": {
                        **(run_data.get("node_to_instance_id") or {}),
                        **new_ids,
                    },
                    "node_to_physical_host": {
                        **(run_data.get("node_to_physical_host") or {}),
                        **new_hosts,
                    },
                }
                if new_acc:
                    merged["node_to_accelerator_ids"] = {
                        **(run_data.get("node_to_accelerator_ids") or {}),
                        **new_acc,
                    }
                    self.node_to_accelerator_ids.update(
                        merged["node_to_accelerator_ids"]
                    )
                self.node_to_instance_id.update(merged["node_to_instance_id"])
                self.node_to_physical_host.update(
                    merged["node_to_physical_host"]
                )
                self._app_data.update_run(self._workspace_name, merged)
            else:
                self.node_to_instance_id.update(new_ids)
                self.node_to_physical_host.update(new_hosts)
                self.node_to_accelerator_ids.update(new_acc)

        if new_topo:
            topology = load_topology(self._workspace_path)
            for node, block, subblock in new_topo:
                nodes_list = topology.setdefault(block, {}).setdefault(
                    subblock, []
                )
                if node not in nodes_list:
                    nodes_list.append(node)
            topo_path = os.path.join(self._workspace_path, "topology.json")
            try:
                with file_utils.atomic_open(topo_path, "w") as f:
                    json.dump(topology, f)
            except OSError as e:
                logger.debug(
                    "Failed to update topology.json at %s: %s", topo_path, e
                )

    @staticmethod
    def _boot_failure_message(res: slurm_dynamic.BootResult) -> str:
        """Formats a failed or cancelled BootResult for logs."""
        if res.cancelled or not res.reason:
            return res.message
        return f"{res.reason}: {res.message}"

    def _poll_slice_startup(
        self, tracker: slurm_dynamic.SliceBootTracker
    ) -> None:
        """Polls unsettled slice startup, cancels failed slices, and logs."""
        if not tracker.unsettled:
            return
        newly_booted, newly_failed = tracker.poll(self._show_slice_job)
        for name in newly_booted:
            spec = tracker.slices[name]
            logger.info(
                "TPU slice %s (%s) is up on %s (job %s).",
                name,
                spec.layout or spec.partition,
                format_names(list(spec.nodes)),
                spec.job_id,
            )
        if not newly_failed:
            return
        self._cancel_slice_jobs(
            [res.job_id for res in newly_failed.values() if not res.cancelled],
            "TPU slices that did not come up",
        )
        all_failed = not tracker.unsettled and not tracker.booted
        if not all_failed:
            for name, res in newly_failed.items():
                spec = tracker.slices[name]
                logger.warning(
                    "TPU slice %s (%s) is not tested: %s",
                    name,
                    spec.layout or spec.partition,
                    self._boot_failure_message(res),
                )
            return
        if all(r.cancelled for r in tracker.results.values()):
            ids = format_names(
                [s.job_id for s in tracker.slices.values()], MAX_NAMES_SHOWN
            )
            raise ex.ChsExecutionException(
                f"Run cancelled while TPU slices were starting "
                f"(slice jobs {ids})."
            )
        parts = ", ".join(
            dict.fromkeys(
                s.partition for s in tracker.slices.values() if s.partition
            )
        )
        where = f" on {parts}" if parts else ""
        causes = "; ".join(
            f"{n}: {self._boot_failure_message(r)}"
            for n, r in tracker.results.items()
        )
        raise ex.ChsExecutionException(
            f"No TPU slice came up{where}: {causes.rstrip('.')}."
        )

    def _query_slice_holders(
        self, holders: list[str]
    ) -> dict[str, tuple[str, str]]:
        """Returns {job_id: (raw_state, JobStatus)} using squeue then sacct."""
        holder_set = set(holders)
        states: dict[str, str] = {}
        try:
            sq = self._run_slurm_cmd(
                ["squeue", "--all", "--noheader", "--format=%A|%T"]
            )
            if sq.returncode == 0:
                for line in sq.stdout.splitlines():
                    jid, _, state = line.partition("|")
                    jid = jid.strip()
                    tokens = state.strip().split()
                    if jid in holder_set and tokens:
                        states[jid] = tokens[0]
        except (OSError, subprocess.SubprocessError) as e:
            logger.debug("squeue failed for slice jobs: %s", e)

        remaining = [h for h in holders if h not in states]
        if remaining:
            cmd = [
                "sacct",
                "-j",
                ",".join(remaining),
                "-X",
                "--noheader",
                "-P",
                "--format=JobID,State",
            ]
            try:
                result = self._run_slurm_cmd(cmd)
                if result.returncode == 0:
                    for line in result.stdout.splitlines():
                        jid, _, state = line.partition("|")
                        jid = jid.strip()
                        tokens = state.strip().split()
                        if jid in holder_set and tokens:
                            states[jid] = tokens[0]
            except (OSError, subprocess.SubprocessError) as e:
                logger.debug("sacct failed for slice jobs: %s", e)

        resolved: dict[str, tuple[str, str]] = {}
        for holder in holders:
            state = states.get(holder)
            if state is None:
                state = slurm_dynamic.parse_scontrol_job(
                    self._show_slice_job(holder)
                ).state
                if not state:
                    raise ex.ChsSchedulerException(
                        f"Unable to determine state of Slurm job {holder}: "
                        "not found in squeue, sacct, or scontrol."
                    )
            resolved[holder] = (state, slurm_dynamic.holder_job_status(state))
        return resolved

    def _slice_experiment_statuses(self, job_ids: list[str]) -> dict[str, str]:
        """Returns statuses for slice-scoped experiment IDs."""
        tracker = self._ensure_boot_tracker()
        unsettled: set[str] = set()
        failed: dict[str, slurm_dynamic.BootResult] = {}
        if tracker is not None:
            self._poll_slice_startup(tracker)
            unsettled = {tracker.slices[n].job_id for n in tracker.unsettled}
            failed = {
                tracker.slices[n].job_id: r
                for n, r in tracker.results.items()
                if r.reason or r.cancelled
            }

        statuses: dict[str, str] = {}
        post_boot_ids: list[str] = []
        for job_id in job_ids:
            holder = job_id.partition(":")[0]
            if job_id in self._lost_jobs:
                statuses[job_id] = JobStatus.DEADLINE.value
            elif holder in unsettled:
                statuses[job_id] = JobStatus.PENDING.value
            elif holder in failed:
                res = failed[holder]
                if res.cancelled:
                    statuses[job_id] = JobStatus.CANCELLED.value
                else:
                    statuses[job_id] = JobStatus.DEADLINE.value
                    self._lost_jobs[job_id] = (
                        res.reason or ReasonCode.NOT_SCHEDULED
                    )
            else:
                post_boot_ids.append(job_id)

        if not post_boot_ids:
            return statuses

        holders = sorted({j.split(":", 1)[0] for j in post_boot_ids})
        holder_info = self._query_slice_holders(holders)
        requeued = (
            [
                hid
                for hid, (_, status) in holder_info.items()
                if status == JobStatus.PENDING.value
            ]
            if tracker is not None
            else []
        )
        requeued_set = set(requeued)
        lost: dict[tuple[str, str], list[str]] = {}
        for job_id in post_boot_ids:
            holder, _, exp_key = job_id.partition(":")
            state, status = holder_info[holder]
            ended = JobStatus.is_terminal(status) or holder in requeued_set
            exp_dir = (
                os.path.join(self._workspace_path, "experiments", exp_key)
                if self._workspace_path
                else ""
            )
            exit_code, step_err = _read_exp_markers(exp_dir)
            need_refresh = bool(exp_dir) and (
                (ended and exit_code is None)
                or (exit_code is not None and exit_code != 0 and not step_err)
            )
            if need_refresh and exp_dir not in self._refreshed_dirs:
                slurm_dynamic.refresh_nfs_dir(exp_dir)
                self._refreshed_dirs.add(exp_dir)
                exit_code, step_err = _read_exp_markers(exp_dir)
            node_fail = step_err == "node_fail"
            sig_codes = (130, 137, 143) if ended else (130, 143)
            if step_err == "timeout" and exit_code:
                statuses[job_id] = JobStatus.TIMEOUT.value
            elif (
                exit_code is not None
                and not node_fail
                and (
                    exit_code == 0
                    or (not step_err and exit_code not in sig_codes)
                    or status == JobStatus.COMPLETED.value
                )
            ):
                statuses[job_id] = JobStatus.COMPLETED.value
            elif not ended or (
                not node_fail
                and status
                in (
                    JobStatus.CANCELLED.value,
                    JobStatus.TIMEOUT.value,
                    JobStatus.DEADLINE.value,
                )
            ):
                statuses[job_id] = status
            else:
                statuses[job_id] = JobStatus.DEADLINE.value
                self._lost_jobs[job_id] = ReasonCode.SLICE_LOST
                lost_state = (
                    "NODE_FAIL"
                    if node_fail and status == JobStatus.COMPLETED.value
                    else state
                )
                lost.setdefault((holder, lost_state), []).append(exp_key)

        if requeued:
            self._cancel_slice_jobs(requeued, "requeued TPU slice jobs")
        for (holder, state), names in lost.items():
            logger.warning(
                "TPU slice job %s ended (%s) before %d test(s) finished: %s. "
                "They are reported as incomplete (TPU slice lost).",
                holder,
                state or "unknown state",
                len(names),
                format_names(names, MAX_NAMES_SHOWN),
            )
        return statuses

    def get_job_statuses(self, job_ids: list[str]) -> dict[str, str]:
        """Gets job statuses from live squeue first, falling back to sacct."""
        if not job_ids:
            return {}

        slice_ids = [job for job in job_ids if ":" in job]
        if slice_ids:
            statuses = self._slice_experiment_statuses(slice_ids)
            if len(slice_ids) != len(job_ids):
                ordinary = [job for job in job_ids if ":" not in job]
                statuses.update(self.get_job_statuses(ordinary))
            return statuses

        statuses = {jid: JobStatus.UNKNOWN.value for jid in job_ids}
        wanted = set(job_ids)
        seen: set[str] = set()
        squeue_cmd = [
            "squeue",
            "--all",
            "--noheader",
            "--format=%A|%T",
        ]
        try:
            sq = self._run_slurm_cmd(squeue_cmd)
            if sq.returncode == 0:
                for line in sq.stdout.splitlines():
                    if "|" in line:
                        jid, state = line.split("|", 1)
                        jid = jid.strip()
                        tokens = state.strip().split()
                        if jid in wanted and tokens:
                            statuses[jid] = JobStatus.from_string(tokens[0])
                            seen.add(jid)
            else:
                logger.debug(
                    "squeue failed (rc=%d): %s; falling back to sacct.",
                    sq.returncode,
                    sq.stderr,
                )
        except (OSError, subprocess.SubprocessError) as e:
            logger.debug("squeue unavailable (%s); falling back to sacct.", e)

        remaining = [jid for jid in job_ids if jid not in seen]
        if not remaining:
            return statuses

        cmd = [
            "sacct",
            "-j",
            ",".join(remaining),
            "--noheader",
            "--format=JobID,State",
            "-P",
        ]
        try:
            result = self._run_slurm_cmd(cmd)
            logger.debug(" sacct output: %r", result.stdout)
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    if "|" in line:
                        jid, state = line.split("|", 1)
                        jid = jid.strip()
                        if jid.isdigit():
                            statuses[jid] = JobStatus.from_string(
                                state.strip().split()[0]
                            )

        except FileNotFoundError:
            logger.debug(
                "The 'sacct' command was not found. Job states cannot be "
                "verified and will default to UNKNOWN."
            )
            logger.warning(
                "The 'sacct' command was not found. Unable to "
                "track job completion statuses."
            )
        except subprocess.TimeoutExpired:
            logger.warning(
                "Timed out querying job states with sacct. Job states will "
                "default to UNKNOWN."
            )

        return statuses

    def fetch_job_log(self, job_id: str, log_path: str) -> None:
        """Fetches the log for a completed job.

        For Slurm, logs are typically written directly to the shared
        filesystem by the job itself (via --output), so this might be a no-op
        """
        if os.path.exists(log_path):
            logger.debug("Log file for job %s exists at %s", job_id, log_path)
        else:
            logger.debug(
                "The execution log file for job ID '%s' "
                "could not be found at '%s'.",
                job_id,
                log_path,
            )

    def extract_job_id(self, experiment_dir: str) -> str:
        """Extracts the job ID from the experiment directory."""
        job_file = os.path.join(experiment_dir, ".slurm_job")
        try:
            with open(job_file, "r") as f:
                job_id = f.read().strip()
                if job_id.isdigit():
                    return job_id
            raise ex.ChsSchedulerException(
                f"Slurm job file {job_file} does not contain a valid job ID"
            )
        except IOError as e:
            raise ex.ChsSchedulerException(
                f"Failed to read Slurm job file at {job_file}: {e}"
            ) from e

    def cancel_jobs(self, job_ids: list[str]) -> None:
        """Cancels the given jobs (or their owning TPU slice jobs)."""
        if not job_ids:
            logger.warning("No job IDs to cancel.")
            return

        job_ids = list(dict.fromkeys(j.split(":", 1)[0] for j in job_ids))
        cmd = ["scancel", *job_ids]
        try:
            result = self._run_slurm_cmd(cmd)
            if result.returncode == 0:
                logger.debug("Successfully canceled jobs: %s", job_ids)
            else:
                logger.warning(
                    "The 'scancel' command failed while attempting "
                    "to terminate jobs. Error: %s",
                    result.stderr,
                )
        except FileNotFoundError:
            logger.warning(
                "Slurm CLI tool 'scancel' was not found in PATH. Please ensure"
                " Slurm client utilities (sacct/scancel) are installed and"
                " available in your PATH."
            )
        except (OSError, subprocess.SubprocessError) as e:
            err_msg = ex.format_subprocess_error(e)
            logger.error(
                "Failed to cancel active Slurm jobs. Error: %s", err_msg
            )
            raise ex.ChsCancellationException(
                f"Failed to cancel jobs: {err_msg}"
            ) from e

    def find_runs_targeting_nodes(
        self, nodes: list[str]
    ) -> dict[str, list[str]]:
        """Finds CHS runs whose unfinished jobs target the given nodes.

        A job targets the nodes it is allocated and, while pending, the nodes
        it requested.

        Raises:
          ChsSchedulerException: If Slurm cannot be queried.
        """
        if not nodes:
            return {}
        if self._jobs_are_private():
            logger.warning(
                "This Slurm cluster sets PrivateData=jobs, so jobs of other "
                "users are hidden unless you are a Slurm operator. CHS only "
                "guarantees exclusive nodes among your own runs."
            )
        try:
            run_hostlists = self._list_run_hostlists()
            nodes_by_hostlist = self._expand_hostlists(
                {hostlist for _, hostlist in run_hostlists}
            )
        except (OSError, subprocess.SubprocessError) as e:
            raise ex.ChsSchedulerException(
                "Failed to list active CHS jobs; cannot verify that no other "
                "CHS run targets the requested nodes: "
                f"{ex.format_subprocess_error(e)}"
            ) from e

        requested_nodes = set(nodes)
        targeted: dict[str, set[str]] = collections.defaultdict(set)
        for run_id, hostlist in run_hostlists:
            targeted[run_id] |= nodes_by_hostlist[hostlist] & requested_nodes
        return {
            run_id: sorted(run_nodes)
            for run_id, run_nodes in targeted.items()
            if run_nodes
        }

    def _list_run_hostlists(self) -> list[tuple[str, str]]:
        """Lists (run ID, hostlist) pairs of the visible CHS jobs.

        Each job contributes its requested and its allocated hostlist. Jobs
        without a run ID comment are skipped.
        """
        # The comment is free text, so it comes last.
        cmd = ["squeue", "--all", "--noheader", "--format=%n|%N|%k"]
        result = self._run_slurm_cmd(cmd, check=True)
        run_hostlists = []
        for line in result.stdout.splitlines():
            requested, _, rest = line.partition("|")
            allocated, _, comment = rest.partition("|")
            comment = comment.strip()
            if not comment.startswith(SLURM_RUN_ID_COMMENT_PREFIX):
                continue
            run_id = comment.removeprefix(SLURM_RUN_ID_COMMENT_PREFIX)
            run_hostlists.extend(
                (run_id, hostlist)
                for hostlist in (requested.strip(), allocated.strip())
                if hostlist.lower() not in SLURM_EMPTY_VALUES
            )
        return run_hostlists

    def _expand_hostlists(
        self, hostlists: set[str]
    ) -> dict[str, frozenset[str]]:
        """Expands Slurm hostlist expressions into node names, concurrently.

        `scontrol show hostnames` runs locally without contacting slurmctld.
        """

        def expand(hostlist: str) -> frozenset[str]:
            cmd = ["scontrol", "show", "hostnames", hostlist]
            return frozenset(
                self._run_slurm_cmd(cmd, check=True).stdout.split()
            )

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=_MAX_CONCURRENT_HOSTLIST_EXPANSIONS
        ) as executor:
            return dict(zip(hostlists, executor.map(expand, hostlists)))

    def _jobs_are_private(self) -> bool:
        """Returns whether Slurm hides other users' jobs (PrivateData=jobs)."""
        try:
            config = self._read_slurm_config()
        except (OSError, subprocess.SubprocessError) as e:
            logger.debug("Could not read the Slurm PrivateData setting: %s", e)
            return False
        value = config.get("PrivateData", "")
        return "jobs" in re.split(r"[,\s]+", value.lower())

    def cancel_run(self, run_id: str) -> bool:
        """Cancels the visible jobs whose comment stamps run_id.

        Returns:
          Whether the run was active, i.e. had jobs on the cluster.

        Raises:
          ChsCancellationException: If the jobs cannot be listed or any of
            them cannot be cancelled, e.g. another user's job without
            operator privileges.
        """
        comment = f"{SLURM_RUN_ID_COMMENT_PREFIX}{run_id}"
        job_ids = [
            job_id
            for job_id, job_comment in self._list_visible_jobs("%k")
            if job_comment == comment
        ]
        self._scancel(job_ids, f"run '{run_id}'")
        return bool(job_ids)

    def cancel_all_runs(self) -> None:
        """Cancels all CHS jobs visible to the caller.

        With PrivateData=jobs, only Slurm operators see other users' jobs.

        Raises:
          ChsCancellationException: If the jobs cannot be listed or any of
            them cannot be cancelled, e.g. another user's job without
            operator privileges.
        """
        if self._jobs_are_private():
            logger.warning(
                "This Slurm cluster sets PrivateData=jobs, so only your own "
                "CHS jobs are cancelled unless you are a Slurm operator."
            )
        self._scancel(
            [
                job_id
                for job_id, comment in self._list_visible_jobs("%k")
                if comment.startswith(SLURM_RUN_ID_COMMENT_PREFIX)
            ],
            "all CHS runs",
        )

    def _list_visible_jobs(self, field: str) -> list[tuple[str, str]]:
        """Lists (job ID, field value) pairs of the jobs visible to the caller.

        Raises:
          ChsCancellationException: If the jobs cannot be listed.
        """
        cmd = ["squeue", "--all", "--noheader", f"--format=%A|{field}"]
        try:
            result = self._run_slurm_cmd(cmd, check=True)
        except (OSError, subprocess.SubprocessError) as e:
            raise ex.ChsCancellationException(
                "Failed to list the Slurm jobs to cancel: "
                f"{ex.format_subprocess_error(e)}"
            ) from e
        return [
            (job_id.strip(), value.strip())
            for job_id, _, value in (
                line.partition("|") for line in result.stdout.splitlines()
            )
        ]

    def _scancel(self, job_ids: list[str], scope: str) -> None:
        """Cancels the jobs; jobs that already finished are not errors.

        Raises:
          ChsCancellationException: If any job cannot be cancelled.
        """
        if not job_ids:
            logger.debug("No Slurm jobs to cancel for %s.", scope)
            return
        logger.debug("Cancelling %d Slurm jobs of %s.", len(job_ids), scope)
        try:
            result = self._run_slurm_cmd(["scancel", *job_ids])
        except (OSError, subprocess.SubprocessError) as e:
            raise ex.ChsCancellationException(
                f"Failed to cancel the Slurm jobs of {scope}: "
                f"{ex.format_subprocess_error(e)}"
            ) from e
        if result.returncode == 0:
            return
        stderr = result.stderr.strip()
        errors = [
            line
            for line in stderr.splitlines()
            if line.strip() and not _BENIGN_SCANCEL_ERROR.search(line)
        ]
        if not stderr:
            errors = [f"scancel exited with code {result.returncode}"]
        if errors:
            raise ex.ChsCancellationException(
                f"Failed to cancel some Slurm jobs of {scope}. Jobs of other "
                "users can only be cancelled by their owner or a Slurm "
                "operator. Errors: " + "; ".join(errors)
            )
