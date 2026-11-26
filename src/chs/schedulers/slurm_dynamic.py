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

"""Plans TPU slices on dynamic Slurm TPU partitions.

A dynamic TPU nodeset (node feature `tpu_dynamic`) has no VMs until a job
asks for a slice with `--layout=<type>=<topology>`; Slurm then creates one
slice of that shape from the nodeset and deletes it when the job ends
(PowerDownOnIdle=YES). A slice never spans nodesets. CHS plans slices from
Slurm alone, before any VM exists: the TPU type and chips per node come from
the nodes' GRES, and the slice shape from --layout. How the nodeset gets its
VMs (reservation, Spot, on demand) is up to Slurm.
"""

import collections
import dataclasses
import functools
import math
import pathlib
from collections.abc import Callable, Collection, Iterable, Sequence

from chs import exceptions as ex
from chs.schedulers.slurm_tpu import (
    TOPOLOGY_RE,
    SlurmNode,
    SlurmPartition,
    TpuSlice,
    TpuSliceInventory,
    nodeset_of,
    non_tpu_skip_reason,
    partition_rank,
    topology_chips,
)
from chs.testkit import config as chs_config
from chs.utils.formatting import MAX_NAMES_SHOWN, format_names

_USABLE_STATES = frozenset({"idle", "idle~", "idle%", "idle!"})
_DEFAULT_RESUME_TIMEOUT_SEC = 1200


@functools.cache
def _tpu_platform_metadata() -> (
    tuple[
        dict[tuple[str, int], str],
        dict[str, int],
    ]
):
    """Loads TPU Slurm metadata from platform YAML files."""
    machine_types: dict[tuple[str, int], str] = {}
    dimensions: dict[str, int] = {}
    for path in sorted(pathlib.Path(chs_config.PLATFORMS_ROOT).glob("*.yaml")):
        platform = chs_config.load_platform(path.stem)
        slurm_vars = platform.get("slurm", {}).get("variables", {})
        gres_type = slurm_vars.get("tpu_gres_type")
        if not gres_type:
            continue
        key = str(gres_type).lower()
        platform_vars = platform.get("variables", {})
        chips = platform_vars.get("tpu_chips_per_node")
        if chips:
            machine_types[(key, int(chips))] = path.stem
        dims = platform_vars.get("tpu_dimensions")
        if dims is not None:
            dimensions[key] = int(dims)
    return machine_types, dimensions


@dataclasses.dataclass(frozen=True)
class Nodeset:
    """The TPU nodes of one Slurm nodeset in a dynamic partition.

    Attributes:
      name: Nodeset name.
      nodes: All its nodes, in sinfo order.
      usable: Nodes that can join a slice now.
      states: Node to its sinfo state, for nodes that are not usable.
      powering_down: Usable nodes still powering down after the previous
        job.
    """

    name: str
    nodes: tuple[str, ...]
    usable: tuple[str, ...]
    states: dict[str, str] = dataclasses.field(default_factory=dict)
    powering_down: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class DynamicPartition:
    """A partition whose TPU nodes are all dynamic.

    Attributes:
      name: Partition name.
      tpu_type: GRES type of its nodes, also the `--layout` type.
      chips_per_node: TPU chips per node.
      nodesets: Its nodesets, in sinfo order of their first node.
      resume_timeout: Seconds Slurm waits for a VM to boot.
      suspend_timeout: Seconds Slurm allows a VM to power down.
    """

    name: str
    tpu_type: str
    chips_per_node: int
    nodesets: tuple[Nodeset, ...]
    resume_timeout: int = _DEFAULT_RESUME_TIMEOUT_SEC
    suspend_timeout: int = 0

    @property
    def usable(self) -> tuple[str, ...]:
        return tuple(n for s in self.nodesets for n in s.usable)

    @property
    def total_nodes(self) -> int:
        return sum(len(s.nodes) for s in self.nodesets)

    @property
    def powering_down(self) -> tuple[str, ...]:
        return tuple(n for s in self.nodesets for n in s.powering_down)

    @property
    def machine_type(self) -> str:
        """Returns the CHS machine type of the partition's nodes.

        Raises:
          ChsValidationError: If CHS has no platform for the GRES type.
        """
        mapping = _tpu_platform_metadata()[0]
        key = (self.tpu_type.lower(), self.chips_per_node)
        if key not in mapping:
            known = ", ".join(f"{t} ({c} chips)" for t, c in sorted(mapping))
            raise ex.ChsValidationError(
                f"Partition {self.name}: no CHS platform for TPU GRES type "
                f"'{self.tpu_type}' with {self.chips_per_node} chips per "
                f"node (known: {known})."
            )
        return mapping[key]


def find_dynamic_partitions(
    nodes: dict[str, SlurmNode],
    partitions: dict[str, SlurmPartition],
    resume_timeout: int | None = None,
    suspend_timeout: int | None = None,
    only_partitions: Iterable[str] | None = None,
) -> dict[str, DynamicPartition]:
    """Returns the dynamic TPU partitions by name.

    Args:
      nodes: All Slurm nodes, from slurm_tpu.list_nodes().
      partitions: All partitions, from slurm_tpu.parse_partitions().
      resume_timeout: The cluster's ResumeTimeout, for partitions that set
        none.
      suspend_timeout: The cluster's SuspendTimeout, for partitions that set
        none.
      only_partitions: Optional partition names to restrict inspection to.

    Raises:
      ChsValidationError: If the TPU nodes of a dynamic partition differ in
        GRES type or chips per node.
    """
    allowed = set(only_partitions) if only_partitions is not None else None
    by_partition: dict[str, list[SlurmNode]] = collections.defaultdict(list)
    for node in nodes.values():
        if not node.gres:
            continue
        for partition in node.partitions:
            if allowed is None or partition in allowed:
                by_partition[partition].append(node)

    result = {}
    for name, members in sorted(by_partition.items()):
        if not all(n.is_tpu and n.is_dynamic_tpu for n in members):
            continue
        gres = {(n.tpu_type.lower(), n.tpu_chips) for n in members}
        if len(gres) != 1:
            raise ex.ChsValidationError(
                f"Dynamic partition {name} mixes TPU GRES "
                f"{', '.join(f'{t}:{c}' for t, c in sorted(gres))}."
            )
        ((tpu_type, chips),) = gres
        if not tpu_type:
            raise ex.ChsValidationError(
                f"Dynamic partition {name} has untyped TPU GRES "
                f"(tpu:{chips}); expected tpu:<type>:<chips>."
            )
        partition = partitions.get(name)
        declared = partition.nodesets if partition else ()
        groups: dict[str, list[SlurmNode]] = {}
        for node in members:
            groups.setdefault(nodeset_of(node.name, declared), []).append(node)
        nodesets = []
        for nodeset, group in groups.items():
            usable = [n for n in group if n.state.lower() in _USABLE_STATES]
            nodesets.append(
                Nodeset(
                    name=nodeset,
                    nodes=tuple(n.name for n in group),
                    usable=tuple(n.name for n in usable),
                    states={
                        n.name: n.state
                        for n in group
                        if n.state.lower() not in _USABLE_STATES
                    },
                    powering_down=tuple(
                        n.name for n in usable if n.state.endswith(("%", "!"))
                    ),
                )
            )
        part_resume = partition.resume_timeout if partition else None
        part_suspend = partition.suspend_timeout if partition else None
        resolved_resume = (
            part_resume
            if part_resume is not None
            else (
                resume_timeout
                if resume_timeout is not None
                else _DEFAULT_RESUME_TIMEOUT_SEC
            )
        )
        resolved_suspend = (
            part_suspend
            if part_suspend is not None
            else (suspend_timeout if suspend_timeout is not None else 0)
        )
        result[name] = DynamicPartition(
            name=name,
            tpu_type=tpu_type,
            chips_per_node=chips,
            nodesets=tuple(nodesets),
            resume_timeout=resolved_resume,
            suspend_timeout=resolved_suspend,
        )
    return result


def topology_nodes(topology: str, chips_per_node: int) -> int:
    """Returns the VM count of a slice topology."""
    chips = topology_chips(topology)
    if chips_per_node <= 0 or chips % chips_per_node:
        raise ex.ChsValidationError(
            f"TPU topology {topology} has {chips} chips, not a multiple of "
            f"{chips_per_node} chips per VM."
        )
    return chips // chips_per_node


def is_valid_slice(topology: str, tpu_type: str, chips_per_node: int) -> bool:
    """Validates slice topology against GCE TPU slice shape rules."""
    if not TOPOLOGY_RE.fullmatch(topology):
        return False
    topology = topology.lower()
    sizes = [int(d) for d in topology.split("x")]
    chips = math.prod(sizes)
    if chips_per_node <= 0 or chips % chips_per_node:
        return False
    dims = _tpu_platform_metadata()[1].get(tpu_type.lower())
    if dims not in (2, 3) or len(sizes) != dims:
        return False
    if dims == 3:
        if chips < 64:
            return topology in ("2x2x1", "2x2x2", "2x2x4", "2x4x4")
        return sizes == sorted(sizes) and all(d % 4 == 0 for d in sizes)
    a, b = sizes
    return a >= 2 and (a & (a - 1)) == 0 and b in (a, 2 * a) and chips <= 256


def parse_layout(
    value: str, tpu_type: str, chips_per_node: int, target: str
) -> str:
    """Parses and validates --layout in Slurm's `<type>=<shape>` format."""
    value = value.strip()
    if "," in value:
        raise ex.ChsValidationError(
            f"--layout accepts one slice shape, got '{value}'."
        )
    prefix, sep, shape = value.partition("=")
    prefix = prefix.strip()
    shape = shape.strip()
    if not sep or not prefix or not shape:
        raise ex.ChsValidationError(
            f"--layout {value}: expected <type>=<shape>."
        )
    if prefix.lower() != tpu_type.lower():
        raise ex.ChsValidationError(
            f"--layout type {prefix} doesn't match {target} (TPU "
            f"type {tpu_type})."
        )
    shape = shape.lower()
    if not is_valid_slice(shape, tpu_type, chips_per_node):
        raise ex.ChsValidationError(
            f"--layout {tpu_type}={shape} is not a valid {tpu_type} slice."
        )
    return shape


def plan_layout(
    partition: DynamicPartition,
    topology: str,
    targets: Collection[str] | None = None,
) -> list[TpuSlice]:
    """Packs slices of topology within each nodeset of partition."""
    tpu_type, chips = partition.tpu_type, partition.chips_per_node
    size = topology_nodes(topology, chips)
    target_set = set(targets) if targets is not None else None
    idle = {
        s.name: [n for n in s.usable if target_set is None or n in target_set]
        for s in partition.nodesets
    }
    plans = []
    for nodeset in partition.nodesets:
        nodes = idle[nodeset.name]
        for k in range(len(nodes) // size):
            plans.append(
                TpuSlice(
                    name=f"{partition.name}-{len(plans)}",
                    nodes=tuple(nodes[k * size : (k + 1) * size]),
                    topology=topology,
                    partition=partition.name,
                    tpu_type=tpu_type,
                )
            )
    if not plans:
        detail = ", ".join(
            f"{s.name} {len(idle[s.name])}/{len(s.nodes)}"
            for s in partition.nodesets
            if target_set is None or any(n in target_set for n in s.nodes)
        )
        raise ex.NoNodesProvidedException(
            f"Partition {partition.name} has no nodeset with {size} idle "
            f"node{'s' if size > 1 else ''} for {tpu_type}={topology} "
            f"(idle/total: {detail})."
        )
    return plans


@dataclasses.dataclass(frozen=True)
class DynamicPlan:
    """Planned dynamic TPU slices and skip reasons for targeted partitions."""

    partitions: dict[str, DynamicPartition]
    slices: list[TpuSlice]
    skip_reasons: dict[str, str]
    selected_nodes: list[str]

    @property
    def inventory(self) -> TpuSliceInventory:
        return TpuSliceInventory(
            slices={s.name: s for s in self.slices},
            node_partitions={
                n: s.partition for s in self.slices for n in s.nodes
            },
        )


def _config_timeout(slurm_config: dict[str, str], key: str) -> int | None:
    tok = slurm_config.get(key, "").split()
    return int(tok[0]) if tok and tok[0].isdigit() else None


def plan_dynamic_slices(
    nodes: dict[str, SlurmNode],
    raw_nodes: list[str],
    *,
    requested: Sequence[str],
    named_flag: str,
    layout: str | None,
    read_partitions: Callable[[], dict[str, SlurmPartition]],
    slurm_config: dict[str, str],
    find_targeted_nodes: Callable[[list[str]], dict[str, str]],
) -> DynamicPlan | None:
    """Plans dynamic TPU slices for targeted partitions, or returns None."""
    requested = list(dict.fromkeys(requested))
    only_partitions: Iterable[str] | None = None
    if named_flag:
        named_dynamic = [
            n
            for n in raw_nodes
            if n in nodes and nodes[n].is_tpu and nodes[n].is_dynamic_tpu
        ]
        if not named_dynamic:
            return None
        non_dynamic = [
            n
            for n in raw_nodes
            if n in nodes
            and nodes[n].gres
            and not (nodes[n].is_tpu and nodes[n].is_dynamic_tpu)
        ]
        if non_dynamic:
            raise ex.ChsValidationError(
                f"{named_flag} mixes dynamic TPU "
                f"({format_names(named_dynamic, MAX_NAMES_SHOWN)}) with "
                f"non-dynamic ({format_names(non_dynamic, MAX_NAMES_SHOWN)}) "
                "nodes; run them separately."
            )
        only_partitions = {
            p for n in named_dynamic for p in nodes[n].partitions
        }
    elif requested:
        only_partitions = requested
    elif not layout and any(
        n.gres and not (n.is_tpu and n.is_dynamic_tpu) for n in nodes.values()
    ):
        return None

    partitions = read_partitions()
    dynamic = find_dynamic_partitions(
        nodes,
        partitions,
        _config_timeout(slurm_config, "ResumeTimeout"),
        _config_timeout(slurm_config, "SuspendTimeout"),
        only_partitions=only_partitions,
    )

    if not named_flag:
        if not dynamic:
            return None
        if not requested:
            raise ex.ChsValidationError(
                f"Dynamic TPU partition(s) {', '.join(dynamic)} require "
                "--partitions/--nodes/--nodelists and --layout=<type>=<shape>."
            )
        other = [p for p in requested if p not in dynamic]
        if other:
            raise ex.ChsValidationError(
                f"--partitions mixes non-dynamic ({', '.join(other)}) and "
                f"dynamic TPU ({', '.join(dynamic)}) partitions; run them "
                "separately."
            )

    members: dict[str, set[str]] = {}
    nodesets: dict[str, Nodeset] = {}
    for name in requested or dynamic:
        members[name] = set()
        for ns in dynamic[name].nodesets:
            members[name].update(ns.nodes)
            for n in ns.nodes:
                nodesets.setdefault(n, ns)
    if named_flag:
        orphan = [n for n in named_dynamic if n not in nodesets]
        if orphan:
            raise ex.ChsValidationError(
                f"{named_flag} names dynamic TPU node(s) "
                f"{format_names(orphan, MAX_NAMES_SHOWN)} that belong to "
                "no pure dynamic TPU partition."
            )
        candidates = {n: nodesets[n] for n in named_dynamic}
        by_nodeset: dict[str, list[str]] = {}
        for n, ns in candidates.items():
            by_nodeset.setdefault(ns.name, []).append(n)

        def rank(name: str) -> tuple[bool, bool, int, str]:
            return partition_rank(name, partitions, members)

        partition_targets: dict[str, set[str]] = {}
        for group in by_nodeset.values():
            options: dict[str, set[str]] = {}
            for n in group:
                for name in nodes[n].partitions:
                    if name in dynamic:
                        options.setdefault(name, set()).add(n)
            common = [
                name
                for name, names in options.items()
                if len(names) == len(group)
            ]
            choices = (
                [min(common, key=rank)] if common else sorted(options, key=rank)
            )
            for name in choices:
                partition_targets.setdefault(name, set()).update(options[name])
        packing_order = sorted(partition_targets, key=rank)
    else:
        candidates = nodesets
        partition_targets = members
        packing_order = requested

    chosen_partitions = [dynamic[name] for name in partition_targets]
    by_type: dict[str, list[str]] = {}
    for p in chosen_partitions:
        by_type.setdefault(p.machine_type, []).append(p.name)
    if len(by_type) > 1:
        detail = "; ".join(
            f"{', '.join(names)} ({mt})"
            for mt, names in sorted(by_type.items())
        )
        raise ex.ChsValidationError(
            f"Dynamic TPU partitions mix machine types ({detail}); "
            "run one machine type at a time."
        )

    first_partition = chosen_partitions[0]
    if not layout:
        names = ", ".join(p.name for p in chosen_partitions)
        raise ex.ChsValidationError(
            f"Dynamic TPU partition(s) {names} require "
            f"--layout={first_partition.tpu_type}=<shape>."
        )

    shape = parse_layout(
        layout,
        first_partition.tpu_type,
        first_partition.chips_per_node,
        f"partition {first_partition.name}",
    )

    candidate_nodes = list(candidates)
    targeted_skip = find_targeted_nodes(candidate_nodes)
    packed: dict[str, list[TpuSlice]] = {}
    fit_errors: list[str] = []
    claimed: set[str] = set()
    for name in packing_order:
        partition = dynamic[name]
        available = partition_targets[name].difference(claimed, targeted_skip)
        if not available:
            if partition_targets[name].issubset(targeted_skip):
                msg = (
                    f"All targeted nodes in partition {name} are "
                    "targeted by another CHS run."
                )
            else:
                msg = f"No available nodes remain in partition {name}."
            if len(chosen_partitions) == 1:
                raise ex.NoNodesProvidedException(msg)
            fit_errors.append(msg)
            continue
        try:
            packed[name] = plan_layout(partition, shape, available)
        except ex.NoNodesProvidedException as e:
            if len(chosen_partitions) == 1:
                raise
            fit_errors.append(str(e))
            continue
        claimed.update(n for s in packed[name] for n in s.nodes)

    if not packed:
        raise ex.NoNodesProvidedException(" ".join(fit_errors))

    active = {
        name: dynamic[name] for name in partition_targets if name in packed
    }
    plan = [s for name in active for s in packed[name]]
    skip_reasons: dict[str, str] = {}
    for n, nodeset in candidates.items():
        if n in claimed:
            continue
        skip_reasons[n] = targeted_skip.get(n) or (
            f"node state is '{nodeset.states[n]}', not available for jobs"
            if n in nodeset.states
            else (
                f"not enough idle nodes left in nodeset "
                f"{nodeset.name} for a {plan[0].layout} slice"
            )
        )
    for n in raw_nodes:
        if n not in candidates:
            skip_reasons[n] = (
                non_tpu_skip_reason(nodes.get(n))
                or "not in a planned slice on targeted dynamic partitions"
            )
    return DynamicPlan(
        partitions=active,
        slices=plan,
        skip_reasons=skip_reasons,
        selected_nodes=[n for p in plan for n in p.nodes],
    )
