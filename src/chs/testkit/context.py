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

import copy
import dataclasses
import json
import logging
import math
import os
import textwrap

from chs.constants import SLURM_RUN_ID_COMMENT_PREFIX
from chs.exceptions import ChsExecutionException, ChsSchedulerException
from chs.testkit import config as chs_config
from chs.utils import file_utils
from chs.utils.cluster import sanitize_dns_1123

logger = logging.getLogger(__name__)

_NODE_LIST_INDENT = 12

INVENTORY_FILE = "chs_inventory.json"
TPU_INVENTORY_KEYS = (
    "tpu_slices",
    "tpu_slice_topologies",
    "tpu_dynamic_pools",
    "tpu_single_host_pools",
    "tpu_static_single_host_pools",
    "tpu_node_addresses",
    "tpu_partially_busy_pools",
    "tpu_slice_jobs",
)
INVENTORY_KEYS = ("nodes",) + TPU_INVENTORY_KEYS
# Schedulers that write the inventory to INVENTORY_FILE, not ramble.yaml.
INVENTORY_SCHEDULERS = ("kubernetes", "slurm")


def write_inventory(config_dir: str, inventory: dict) -> None:
    """Writes the cluster-wide inventory next to ramble.yaml."""
    with file_utils.atomic_open(os.path.join(config_dir, INVENTORY_FILE)) as f:
        json.dump(inventory, f)


def load_inventory(workspace_root: str | None, scheduler: str | None) -> dict:
    """Returns the inventory written by write_inventory.

    Schedulers in INVENTORY_SCHEDULERS leave `nodes` empty in ramble.yaml, so
    a missing inventory file would silently produce empty experiments; raise
    instead. Other schedulers keep the inventory in ramble.yaml and get {}.

    Raises:
      ChsExecutionException: if the scheduler writes an inventory file and it
        is missing.
    """
    if scheduler not in INVENTORY_SCHEDULERS:
        return {}
    path = os.path.join(workspace_root or "", "configs", INVENTORY_FILE)
    if not workspace_root or not os.path.exists(path):
        raise ChsExecutionException(
            f"Cluster inventory {path} not found for scheduler {scheduler}. "
            "Recreate the workspace with `chs run`."
        )
    with open(path) as f:
        return json.load(f)


def _drop_tpu_inventory(ctx_vars: dict) -> None:
    for key in TPU_INVENTORY_KEYS:
        ctx_vars.pop(key, None)


def yaml_block(value: str, indent_spaces: int) -> str:
    return textwrap.indent(value.strip(), " " * indent_spaces)


def nodes_str(scheduler: str, nodes: list[str] | None) -> str:
    if not nodes:
        return ""
    if scheduler == "slurm":
        return ",".join(nodes)
    if scheduler == "kubernetes":
        return "\n".join(yaml_block(f"- {n}", _NODE_LIST_INDENT) for n in nodes)
    return ""


def kubernetes_affinity_yaml(nodes_block: str | None) -> str:
    """Returns the Kubernetes affinity YAML of a CHS test.

    Pods are only pinned to the nodes of nodes_block; CHS uses no pod
    (anti-)affinity, whose cost grows with the cluster size:
    - Every CHS pod requests all GPUs or TPU chips of its node, so CHS
      pods never share a node.
    - Gang admission only starts a Job once no running CHS Job of the run
      is pinned to any of its nodes.
    - A dynamic TPU slice covers exactly one node pool, which is the node
      set that its Job is pinned to, and CHS refuses to create a Slice that
      another CHS run already holds.
    """
    if not nodes_block:
        return ""
    return f"""nodeAffinity:
  requiredDuringSchedulingIgnoredDuringExecution:
    nodeSelectorTerms:
    - matchExpressions:
      - key: kubernetes.io/hostname
        operator: In
        values:
{nodes_block}"""


def apply_kubernetes_affinity(
    variables: dict,
    nodes_block: str | None,
) -> None:
    variables["affinity_yaml"] = kubernetes_affinity_yaml(nodes_block)


def sbatch_headers(headers: dict) -> str:
    lines = []
    for key, value in headers.items():
        if value is None:
            continue
        if key.startswith("--"):
            lines.append(f"#SBATCH {key}={value}")
        else:
            lines.append(f"#SBATCH {key} {value}")
    return "\n".join(lines)


def _int_var(variables: dict, name: str) -> int:
    value = variables.get(name)
    try:
        return int(value)
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"Invalid {name} value '{value}': must be an integer"
        ) from e


def common_sbatch_headers(variables: dict, nodes_block: str) -> dict:
    timeout_seconds = _int_var(variables, "timeout")
    deadline_seconds = _int_var(variables, "deadline")
    return {
        "-w": nodes_block,
        # Slurm takes whole minutes; round up so short timeouts are not 0.
        "--time": str(max(1, math.ceil(timeout_seconds / 60))),
        "--deadline": f"now+{deadline_seconds + timeout_seconds}seconds",
        "--comment": f"{SLURM_RUN_ID_COMMENT_PREFIX}{{chs_run_id}}",
    }


def merge_resolved_config(context_dict: dict, resolved: dict) -> None:
    _merge_section(resolved, "env_vars", context_dict, "env_vars")
    # Ramble's create_context_from_dict expects the key "success_criteria".
    _merge_section(
        resolved, "success_criteria", context_dict, "success_criteria"
    )
    _merge_section(resolved, "modifiers", context_dict, "modifiers")
    _merge_section(resolved, "variables", context_dict, "variables")


_UNSET = object()


def _is_empty(value) -> bool:
    """True when a value carries no choice: unset, null, or empty."""
    return value is _UNSET or value is None or value in ("", [], {}, ())


def _merge_section(
    src: dict,
    src_key: str,
    dst: dict,
    dst_key: str,
) -> None:
    if not isinstance(src, dict) or not isinstance(dst, dict):
        raise ValueError(
            f"Expected both source and destination to be dictionaries, "
            f"got src={type(src).__name__} and dst={type(dst).__name__}"
        )
    if src_key not in src:
        return

    source_value = src[src_key]
    if dst_key not in dst:
        if isinstance(source_value, dict):
            dst[dst_key] = {}
        elif isinstance(source_value, list):
            dst[dst_key] = []
        else:
            raise ValueError(
                f"Expected src_dict[{src_key}] to be a dictionary or list, "
                f"got {type(source_value).__name__}"
            )

    target_value = dst[dst_key]
    if isinstance(source_value, dict) and isinstance(target_value, dict):
        for key, value in source_value.items():
            if _is_empty(target_value.get(key, _UNSET)):
                target_value[key] = value
    elif isinstance(source_value, list) and isinstance(target_value, list):
        for item in source_value:
            if item not in target_value:
                target_value.append(item)
    else:
        raise ValueError(
            f"Expected src_dict[{src_key}] and dst_dict[{dst_key}] to be "
            f"dictionaries or lists, got src={type(source_value).__name__} "
            f"and dst={type(target_value).__name__}"
        )


def build_base_context(
    variables: dict,
    nodes_block: str,
    extra_context: dict | None = None,
    extra_sbatch_headers: dict | None = None,
    domain_type: str | None = None,
) -> dict:
    scheduler = variables.get("scheduler", "kubernetes")
    machine_type = variables.get("machine_type", "a3-ultragpu-8g")

    if domain_type:
        variables["domain_type"] = domain_type

    context_dict = {"variables": variables}
    if extra_context:
        if "variables" in extra_context:
            raise ValueError(
                "Cannot set 'variables' in extra_context; configure variables "
                "via config.yaml or prepare_variables()."
            )
        context_dict.update(copy.deepcopy(extra_context))

    merge_resolved_config(
        context_dict,
        chs_config.resolve_test(
            variables["chs_test_name"],
            machine_type,
            scheduler,
            domain_type,
        ),
    )

    if scheduler == "slurm":
        headers = common_sbatch_headers(variables, nodes_block)
        if extra_sbatch_headers:
            headers.update(extra_sbatch_headers)
        variables["extra_sbatch_headers"] = sbatch_headers(headers)
    elif scheduler == "kubernetes":
        apply_kubernetes_affinity(variables, nodes_block)

    return context_dict


def build_node_context(
    variables: dict,
    extra_context: dict | None = None,
    extra_sbatch_headers: dict | None = None,
    benchmark_config: str | None = None,
    benchmarks_dir: str | None = None,
) -> dict:
    ctx_vars = copy.deepcopy(variables)
    scheduler = ctx_vars.get("scheduler", "kubernetes")

    ctx_vars["node"] = ctx_vars.get("nodes")
    ctx_vars["nodes"] = "{node}"
    _drop_tpu_inventory(ctx_vars)
    ctx_vars["n_nodes"] = 1

    nodes_block = (
        "{node}"
        if scheduler == "slurm"
        else yaml_block(" - {node}", _NODE_LIST_INDENT)
    )

    context_dict = build_base_context(
        ctx_vars,
        nodes_block,
        extra_context=extra_context,
        extra_sbatch_headers=extra_sbatch_headers,
    )

    if benchmark_config:
        apply_benchmark_config(
            context_dict["variables"], benchmark_config, benchmarks_dir
        )

    return context_dict


def build_cluster_context(
    variables: dict,
    nodes_list: list[str] | None = None,
    extra_context: dict | None = None,
    extra_sbatch_headers: dict | None = None,
    benchmark_config: str | None = None,
    benchmarks_dir: str | None = None,
    domain_type: str | None = None,
) -> dict:
    ctx_vars = copy.deepcopy(variables)
    scheduler = ctx_vars.get("scheduler", "kubernetes")
    _drop_tpu_inventory(ctx_vars)

    if nodes_list is not None:
        ctx_vars["nodes"] = nodes_list
    else:
        nodes_list = ctx_vars.get("nodes", [])

    ctx_vars["n_nodes"] = len(nodes_list)

    context_dict = build_base_context(
        ctx_vars,
        nodes_str(scheduler, nodes_list),
        extra_context=extra_context,
        extra_sbatch_headers=extra_sbatch_headers,
        domain_type=domain_type,
    )

    if benchmark_config:
        apply_benchmark_config(
            context_dict["variables"], benchmark_config, benchmarks_dir
        )

    return context_dict


def build_slice_contexts(
    variables: dict,
    experiment_name: str,
    extra_context: dict | None = None,
    extra_sbatch_headers: dict | None = None,
    benchmark_config: str | None = None,
    benchmarks_dir: str | None = None,
    requires_whole_slice: bool = False,
) -> list[tuple[str, dict]]:
    """Builds per-slice experiments or per-host steps in Slurm slice jobs."""
    scheduler = variables.get("scheduler", "kubernetes")
    context_options: dict = {
        "extra_context": extra_context,
        "extra_sbatch_headers": extra_sbatch_headers,
        "benchmark_config": benchmark_config,
        "benchmarks_dir": benchmarks_dir,
    }
    if scheduler == "slurm" and not requires_whole_slice:
        if not variables.get("nodes"):
            return []
        context_dict = build_node_context(variables, **context_options)
        env = context_dict.setdefault("env_vars", {}).setdefault("set", {})
        env["MY_NODE_NAME"] = "{node}"
        add_slice_job_step_args(context_dict["variables"], "{node}")
        return [(f"{experiment_name}-{{node}}", context_dict)]

    tpu_slices = variables.get("tpu_slices", {})
    if not tpu_slices and scheduler != "slurm":
        tpu_slices = {"default-slice": variables.get("nodes", [])}

    slice_topologies = variables.get("tpu_slice_topologies", {})
    dynamic_pools = variables.get("tpu_dynamic_pools", [])
    single_host_pools = variables.get("tpu_single_host_pools", [])

    shared_vars = {
        k: v for k, v in variables.items() if k not in INVENTORY_KEYS
    }

    contexts = []
    for slice_id, slice_nodes in tpu_slices.items():
        if scheduler == "slurm" and not slice_nodes:
            continue
        slice_vars = {**shared_vars, "nodes": list(slice_nodes)}

        slice_topology = slice_topologies.get(slice_id)
        if slice_topology:
            slice_vars["tpu_topology"] = slice_topology

        if slice_id in dynamic_pools or slice_id in single_host_pools:
            annotate_slice_topology(slice_vars)

        if len(tpu_slices) == 1:
            slice_experiment_name = experiment_name
        else:
            slice_experiment_name = (
                f"{experiment_name}-{sanitize_dns_1123(str(slice_id))}"
            )

        context_dict = build_cluster_context(slice_vars, **context_options)
        if scheduler == "slurm":
            add_slice_job_step_args(
                context_dict["variables"], ",".join(slice_nodes)
            )
        if not slice_topology:
            context_dict["variables"]["node_selector_yaml"] = ""
        contexts.append((slice_experiment_name, context_dict))

    return contexts


@dataclasses.dataclass(frozen=True)
class TpuSlice:
    """A TPU slice of a multi-slice test, with its nodes in worker order."""

    pool: str
    nodes: tuple[str, ...]
    is_dynamic: bool = False


def list_tpu_slices(variables: dict) -> list[TpuSlice]:
    """Lists the slices of the targeted node pools that have no busy node.

    Each node of a single-host pool is a slice of its own, and any other pool
    is one slice.
    """
    pool_nodes = variables.get("tpu_slices", {})
    single_host_pools = set(variables.get("tpu_static_single_host_pools", []))
    dynamic_pools = set(variables.get("tpu_dynamic_pools", []))
    busy_pools = set(variables.get("tpu_partially_busy_pools", []))

    slices = []
    for pool in sorted(set(pool_nodes) - busy_pools):
        nodes = sorted(pool_nodes[pool])
        if not nodes:
            continue
        if pool in single_host_pools:
            slices.extend(TpuSlice(pool, (node,)) for node in nodes)
        else:
            slices.append(TpuSlice(pool, tuple(nodes), pool in dynamic_pools))
    return slices


def multislice_variables(
    slices: list[TpuSlice], node_addresses: dict[str, str]
) -> dict:
    """Returns the variables that tell each pod its slice, worker and peers.

    Raises:
      ChsSchedulerException: If the address of a node is unknown.
    """
    unknown_nodes = sorted(
        node
        for tpu_slice in slices
        for node in tpu_slice.nodes
        if node not in node_addresses
    )
    if unknown_nodes:
        raise ChsSchedulerException(
            "No internal IP address is known for TPU node(s): "
            f"{', '.join(unknown_nodes)}"
        )
    node_roles = ",".join(
        f"{node}={slice_id}:{worker_id}"
        for slice_id, tpu_slice in enumerate(slices)
        for worker_id, node in enumerate(tpu_slice.nodes)
    )
    slice_hosts = ";".join(
        f"{slice_id}="
        + ",".join(node_addresses[node] for node in tpu_slice.nodes)
        for slice_id, tpu_slice in enumerate(slices)
    )
    slice_pools = ";".join(
        f"{slice_id}={tpu_slice.pool}"
        for slice_id, tpu_slice in enumerate(slices)
    )
    return {
        "multislice_node_roles": node_roles,
        "multislice_slice_hosts": slice_hosts,
        "multislice_slice_pools": slice_pools,
        "multislice_coordinator_address": node_addresses[slices[0].nodes[0]],
        "multislice_num_slices": len(slices),
    }


def build_multislice_contexts(
    variables: dict,
    experiment_name: str,
    extra_context: dict | None = None,
    benchmark_config: str | None = None,
    benchmarks_dir: str | None = None,
) -> list[tuple[str, dict]]:
    """Builds one context that spans the slices of the idle node pools.

    The node pools must share one topology and add up to two or more slices.
    """
    topologies = set(variables.get("tpu_slice_topologies", {}).values())
    slices = list_tpu_slices(variables)
    if len(topologies) != 1 or len(slices) < 2:
        logger.warning(
            "Skipping %s: it needs two or more TPU slices of one topology, "
            "got %d of %s.",
            experiment_name,
            len(slices),
            ", ".join(sorted(topologies)) or "no topology",
        )
        return []

    # Only top-level keys change here; build_cluster_context() deep-copies.
    multislice_vars = dict(variables)
    multislice_vars["tpu_topology"] = topologies.pop()
    multislice_vars.update(
        multislice_variables(slices, variables.get("tpu_node_addresses", {}))
    )
    if any(tpu_slice.is_dynamic for tpu_slice in slices):
        annotate_slice_topology(multislice_vars)

    context_dict = build_cluster_context(
        multislice_vars,
        nodes_list=[node for tpu_slice in slices for node in tpu_slice.nodes],
        extra_context=extra_context,
        benchmark_config=benchmark_config,
        benchmarks_dir=benchmarks_dir,
    )
    return [(experiment_name, context_dict)]


def add_slice_job_step_args(variables: dict, nodes: str) -> None:
    """Pins each srun step of an experiment running inside a slice job."""
    node_list = [n for n in nodes.split(",") if n.strip()]
    if not node_list:
        return
    n_nodes = len(node_list)
    minutes = max(1, math.ceil(_int_var(variables, "timeout") / 60))
    step_args = (
        f"-N {n_nodes} -w {nodes} --gres=tpu:{{tpu_chips_per_node}} "
        f"--time={minutes}"
    )
    variables["srun_args"] = (
        f"{step_args} {variables.get('srun_args') or ''}".strip()
    )


def annotate_slice_topology(slice_vars: dict) -> None:
    """Tells GKE the shape of the dynamic TPU slice the pods run on."""
    topology = slice_vars.get("tpu_topology")
    shape = f'cloud.google.com/gke-tpu-slice-topology: "{topology}"'
    existing = slice_vars.get("pod_annotations_yaml", "").strip()
    slice_vars["pod_annotations_yaml"] = (
        f"{existing}\\n{shape}" if existing else shape
    )


def load_benchmark_config(filename: str | None, benchmarks_dir: str) -> str:
    if not filename:
        return ""
    path = os.path.join(benchmarks_dir, filename)
    try:
        with open(path, "r") as f:
            content = f.read()
    except OSError as e:
        logger.error(
            "Failed to read the benchmark input '%s' at %s: %s. Check that "
            "the file exists and is readable.",
            filename,
            path,
            e,
        )
        raise

    lines = content.splitlines()
    start = 0
    while start < len(lines):
        stripped = lines[start].strip()
        if not stripped or stripped.startswith("#"):
            start += 1
        else:
            break
    return "\n".join(lines[start:])


def apply_benchmark_config(
    variables: dict,
    default_filename: str | None,
    benchmarks_dir: str,
) -> None:
    filename = variables.get("benchmarks_yaml_file")
    if not filename:
        filename = default_filename
        variables["benchmarks_yaml_file"] = filename

    content = load_benchmark_config(filename, benchmarks_dir)
    variables["benchmarks_yaml_escaped"] = (
        content.replace("\\", "\\\\").replace("'", "'\\''").replace("\n", "\\n")
    )
