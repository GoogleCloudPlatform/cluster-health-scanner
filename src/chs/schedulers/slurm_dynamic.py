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

"""Finds the dynamic TPU partitions of a Slurm cluster.

A dynamic TPU nodeset (node feature `tpu_dynamic`) has no VMs until a job
asks for a slice with `--layout=<type>=<topology>`; Slurm then creates one
slice of that shape from the nodeset and deletes it when the job ends
(PowerDownOnIdle=YES). CHS reads such partitions from Slurm alone, before
any VM exists: the TPU type and chips per node come from the nodes' GRES,
and the nodesets from the partition's NodeSets=.
"""

import collections
import dataclasses
import functools
import pathlib
from collections.abc import Sequence

from chs import exceptions as ex
from chs.schedulers.slurm_tpu import SlurmNode, SlurmPartition, nodeset_of
from chs.testkit import config as chs_config

_USABLE_STATES = frozenset({"idle", "idle~", "idle%", "idle!"})
_DEFAULT_RESUME_TIMEOUT_SEC = 1200


@functools.cache
def _gres_machine_types() -> dict[tuple[str, int], str]:
    """Builds (tpu_gres_type, tpu_chips_per_node) -> machine_type."""
    mapping: dict[tuple[str, int], str] = {}
    for path in sorted(pathlib.Path(chs_config.PLATFORMS_ROOT).glob("*.yaml")):
        platform = chs_config.load_platform(path.stem)
        gres_type = (
            platform.get("slurm", {}).get("variables", {}).get("tpu_gres_type")
        )
        chips = platform.get("variables", {}).get("tpu_chips_per_node")
        if gres_type and chips:
            mapping[(str(gres_type).lower(), int(chips))] = path.stem
    return mapping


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
        mapping = _gres_machine_types()
        key = (self.tpu_type.lower(), self.chips_per_node)
        if key not in mapping:
            known = ", ".join(f"{t} ({c} chips)" for t, c in sorted(mapping))
            raise ex.ChsValidationError(
                f"Partition {self.name}: no CHS platform for TPU GRES type "
                f"'{self.tpu_type}' with {self.chips_per_node} chips per "
                f"node (known: {known})."
            )
        return mapping[key]


def _is_dynamic(members: Sequence[SlurmNode]) -> bool:
    """Returns whether the partition's accelerator nodes are all dynamic TPU."""
    gres_nodes = [n for n in members if n.gres]
    tpu_nodes = [n for n in gres_nodes if n.is_tpu]
    return bool(tpu_nodes) and all(
        n.is_tpu and n.is_dynamic_tpu for n in gres_nodes
    )


def find_dynamic_partitions(
    nodes: dict[str, SlurmNode],
    partitions: dict[str, SlurmPartition],
    resume_timeout: int | None = None,
    suspend_timeout: int | None = None,
) -> dict[str, DynamicPartition]:
    """Returns the dynamic TPU partitions by name.

    Args:
      nodes: All Slurm nodes, from slurm_tpu.list_nodes().
      partitions: All partitions, from slurm_tpu.parse_partitions().
      resume_timeout: The cluster's ResumeTimeout, for partitions that set
        none.
      suspend_timeout: The cluster's SuspendTimeout, for partitions that set
        none.

    Raises:
      ChsValidationError: If the TPU nodes of a dynamic partition differ in
        GRES type or chips per node.
    """
    by_partition: dict[str, list[SlurmNode]] = collections.defaultdict(list)
    for node in nodes.values():
        for partition in node.partitions:
            by_partition[partition].append(node)

    result = {}
    for name, members in sorted(by_partition.items()):
        if not _is_dynamic(members):
            continue
        tpu_members = [n for n in members if n.is_tpu]
        gres = {(n.tpu_type.lower(), n.tpu_chips) for n in tpu_members}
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
        for node in tpu_members:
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
