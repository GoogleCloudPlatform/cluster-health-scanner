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

"""Reads Slurm TPU nodes and partitions and discovers static slices.

TPU-enabled Slurm (Slurm 26.05 with the `tpu` plugins, or 26.11) models
each TPU VM as a Slurm node with `Gres=tpu:<type>:<chips>`. Static TPU
nodes carry the `<type>_<topology>` feature (e.g. `v6e_2x4`, `tpu7x_2x2x2`)
and are grouped into blocks of a block topology (`scontrol show topoconf`);
dynamic TPU nodes carry the `tpu_dynamic` feature.
"""

import collections
import dataclasses
import logging
import math
import re
from collections.abc import Callable, Collection, Iterable

import yaml

from chs import exceptions as ex
from chs.constants import SLURM_EMPTY_VALUES
from chs.utils.formatting import MAX_NAMES_SHOWN, format_names

logger = logging.getLogger(__name__)

_DYNAMIC_FEATURE = "tpu_dynamic"
_SINFO_NODE_FORMAT = "%N|%P|%t|%f|%G"
_TPU_SLURM_REQUIREMENT = (
    "CHS TPU support on Slurm requires TPU-enabled Slurm: Google's TPU "
    "Slurm images (Slurm 26.05) or Slurm 26.11 or later."
)
_TPU_GRES_RE = re.compile(
    r"^tpu(?::(?P<type>[^:(]+))?:(?P<count>\d+)(?=$|\(|:)", re.IGNORECASE
)
TOPOLOGY_RE = re.compile(r"[1-9]\d*(?:x[1-9]\d*)+", re.IGNORECASE)
_UNAVAILABLE_STATE_SUFFIXES = ("~", "#", "%", "!", "*", "@", "^", "-", "$")
_UNAVAILABLE_STATES = frozenset(
    {
        "boot",
        "down",
        "drain",
        "drng",
        "drained",
        "fail",
        "failg",
        "futr",
        "inval",
        "maint",
        "plnd",
        "resv",
        "unk",
    }
)


def nodeset_of(node: str, nodesets: Iterable[str]) -> str:
    """Returns the nodeset of a node.

    Slurm doesn't report it directly. Matches `<cluster>-<nodeset>-<index>`
    against the nodeset names from the partition's `NodeSets=`; a node that
    matches none of them is grouped by its name without the index.
    """
    for name in sorted(nodesets, key=len, reverse=True):
        if re.search(rf"(?:^|-){re.escape(name)}-\d+$", node):
            return name
    return re.sub(r"-\d+$", "", node)


@dataclasses.dataclass(frozen=True)
class SlurmNode:
    """A Slurm node as listed by `sinfo -N`."""

    name: str
    partitions: tuple[str, ...]
    state: str
    features: tuple[str, ...]
    gres: tuple[str, ...]

    @property
    def _tpu_gres(self) -> re.Match | None:
        for entry in self.gres:
            match = _TPU_GRES_RE.match(entry)
            if match and int(match.group("count")) > 0:
                return match
        return None

    @property
    def is_tpu(self) -> bool:
        return self._tpu_gres is not None

    @property
    def tpu_type(self) -> str:
        match = self._tpu_gres
        return (match.group("type") or "") if match else ""

    @property
    def tpu_chips(self) -> int:
        match = self._tpu_gres
        return int(match.group("count")) if match else 0

    @property
    def is_dynamic_tpu(self) -> bool:
        return any(f.lower() == _DYNAMIC_FEATURE for f in self.features)

    @property
    def shape_topologies(self) -> list[str]:
        """Returns the topologies of the `<GRES type>_<topology>` features.

        Matches case-insensitively (e.g. `v6e_2X4`).
        """
        if not self.tpu_type:
            return []
        prefix = f"{self.tpu_type}_".lower()
        topologies = (
            feature.lower().removeprefix(prefix)
            for feature in self.features
            if feature.lower().startswith(prefix)
        )
        return list(
            dict.fromkeys(t for t in topologies if TOPOLOGY_RE.fullmatch(t))
        )

    @property
    def unavailable_state(self) -> bool:
        state = self.state.lower()
        return state.endswith(_UNAVAILABLE_STATE_SUFFIXES) or (
            state.rstrip("+") in _UNAVAILABLE_STATES
        )


@dataclasses.dataclass(frozen=True)
class SlurmPartition:
    """The parts of `scontrol show partition -o` that TPU support uses."""

    name: str
    topology: str
    is_default: bool
    nodesets: tuple[str, ...] = ()
    resume_timeout: int | None = None
    suspend_timeout: int | None = None
    state: str = "UP"

    @property
    def is_up(self) -> bool:
        return self.state == "UP"


def _split_list(value: str) -> tuple[str, ...]:
    value = value.strip()
    if value.lower() in SLURM_EMPTY_VALUES:
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _split_gres(value: str) -> tuple[str, ...]:
    """Splits a GRES string; commas inside `(S:0,1)` do not separate."""
    value = value.strip()
    if value.lower() in SLURM_EMPTY_VALUES:
        return ()
    return tuple(
        entry.strip()
        for entry in re.split(r",(?![^()]*\))", value)
        if entry.strip()
    )


def parse_sinfo_nodes(output: str) -> dict[str, SlurmNode]:
    """Parses `sinfo -N -h -o _SINFO_NODE_FORMAT` into nodes by name.

    A node in several partitions is listed once per partition; its
    partitions are merged. sinfo marks the default partition with `*`.
    """
    rows: dict[str, dict] = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) != 5:
            logger.debug("Ignoring unexpected sinfo line: %r", line)
            continue
        name, partition, state, features, gres = (f.strip() for f in fields)
        if not name:
            continue
        row = rows.setdefault(
            name,
            {
                "partitions": [],
                "state": state,
                "features": _split_list(features),
                "gres": _split_gres(gres),
            },
        )
        partition = partition.rstrip("*")
        if (
            partition.lower() not in SLURM_EMPTY_VALUES
            and partition not in row["partitions"]
        ):
            row["partitions"].append(partition)
    return {
        name: SlurmNode(
            name=name,
            partitions=tuple(row["partitions"]),
            state=row["state"],
            features=row["features"],
            gres=row["gres"],
        )
        for name, row in rows.items()
    }


def list_nodes(run_cmd: Callable[[list[str]], str]) -> dict[str, SlurmNode]:
    return parse_sinfo_nodes(
        run_cmd(["sinfo", "-N", "-h", "-o", _SINFO_NODE_FORMAT])
    )


def _key_values(line: str) -> dict[str, str]:
    """Parses the `Key=Value Key=Value` fields of a one-line scontrol record."""
    fields = {}
    for token in line.split():
        key, sep, value = token.partition("=")
        if sep:
            fields[key] = value
    return fields


def parse_partitions(output: str) -> dict[str, SlurmPartition]:
    """Parses `scontrol show partition -o` into partitions by name."""
    partitions = {}
    for line in output.splitlines():
        fields = _key_values(line)
        name = fields.get("PartitionName")
        if not name:
            continue
        topology = fields.get("Topology", "")
        resume_timeout = fields.get("ResumeTimeout", "")
        suspend_timeout = fields.get("SuspendTimeout", "")
        partitions[name] = SlurmPartition(
            name=name,
            topology="" if topology.lower() in SLURM_EMPTY_VALUES else topology,
            is_default=fields.get("Default", "").upper() == "YES",
            nodesets=_split_list(fields.get("NodeSets", "")),
            resume_timeout=(
                int(resume_timeout) if resume_timeout.isdigit() else None
            ),
            suspend_timeout=(
                int(suspend_timeout) if suspend_timeout.isdigit() else None
            ),
            state=(fields.get("State", "UP").upper() or "UP"),
        )
    return partitions


def check_tpu_support(config: dict[str, str]) -> None:
    """Checks that Slurm, with this config, can schedule TPU jobs.

    JobSubmitPlugins=tpu marks TPU-enabled Slurm: the job_submit/tpu plugin
    is absent from stock Slurm 26.05 and part of Slurm 26.11 (SchedMD branch
    slurm-26.11, src/plugins/job_submit/tpu). GresTypes=tpu makes the TPU
    chips requestable. CliFilterPlugins is not checked: Slurm 26.11 has no
    cli_filter/tpu plugin.

    Raises:
      ChsSchedulerException: If either setting lacks `tpu`.
    """
    plugins = {
        v.lower().removeprefix("job_submit/")
        for v in _split_list(config.get("JobSubmitPlugins", ""))
    }
    gres_types = {v.lower() for v in _split_list(config.get("GresTypes", ""))}
    missing = [
        key
        for key, values in (
            ("JobSubmitPlugins", plugins),
            ("GresTypes", gres_types),
        )
        if "tpu" not in values
    ]
    if missing:
        raise ex.ChsSchedulerException(
            "This Slurm cluster has TPU nodes, but "
            f"{' and '.join(missing)} do not include 'tpu'. "
            f"{_TPU_SLURM_REQUIREMENT}"
        )


@dataclasses.dataclass(frozen=True)
class TopologyConfig:
    """The topologies of `scontrol show topoconf`.

    Attributes:
      names: Every topology name, of any type.
      default: The cluster_default topology, "" if none is marked.
      blocks: Block topology name to its (block name, hostlist) pairs.
    """

    names: frozenset[str]
    default: str
    blocks: dict[str, list[tuple[str, str]]]


def parse_topology_config(output: str) -> TopologyConfig:
    """Parses `scontrol show topoconf`, the cluster's topology.yaml.

    topology.yaml is a list of topologies, each named by `topology:`, with a
    `block:` or `tree:` section. A block listed twice with the same nodes
    counts once; blocks without nodes are left out.

    Raises:
      ChsSchedulerException: If the output is not topology YAML.
    """
    names = set()
    default = ""
    blocks: dict[str, list[tuple[str, str]]] = {}
    try:
        for document in yaml.safe_load_all(output):
            for section in document or []:
                name = str(section["topology"])
                names.add(name)
                if section.get("cluster_default") and not default:
                    default = name
                if "block" not in section:
                    continue
                pairs = blocks.setdefault(name, [])
                for block in (section.get("block") or {}).get("blocks") or []:
                    hostlist = str(block.get("nodes") or "").strip()
                    pair = (str(block["block"]), hostlist)
                    if hostlist and pair not in pairs:
                        pairs.append(pair)
    except (yaml.YAMLError, TypeError, KeyError, AttributeError) as e:
        raise ex.ChsSchedulerException(
            f"Could not parse `scontrol show topoconf` as topology YAML: {e}"
        ) from e
    return TopologyConfig(frozenset(names), default, blocks)


def topology_chips(topology: str) -> int:
    """Returns the TPU chips of a slice topology, e.g. 8 for 2x2x2."""
    return math.prod(int(d) for d in topology.lower().split("x"))


@dataclasses.dataclass(frozen=True)
class Block:
    """A block of a block topology: a slice candidate."""

    topology: str
    name: str
    nodes: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class TpuSlice:
    """A static (topology block) or dynamic (planned) TPU slice."""

    name: str
    nodes: tuple[str, ...]
    topology: str
    partition: str
    tpu_type: str
    nodeset: str = ""

    @property
    def layout(self) -> str:
        """The slice as `sbatch --layout` takes it, e.g. tpu7x=2x2x2."""
        return f"{self.tpu_type}={self.topology}"


@dataclasses.dataclass
class TpuSliceInventory:
    """Discovered TPU slices, node-to-partition map, and skip reasons."""

    slices: dict[str, TpuSlice] = dataclasses.field(default_factory=dict)
    node_partitions: dict[str, str] = dataclasses.field(default_factory=dict)
    skip_reasons: dict[str, str] = dataclasses.field(default_factory=dict)


def discover(
    run_cmd: Callable[[list[str]], str],
    expand_hostlists: Callable[[set[str]], dict[str, frozenset[str]]],
    nodes: dict[str, SlurmNode],
    tpu_nodes: list[str],
    allowed_partitions: Collection[str] = (),
    *,
    read_partitions: Callable[[], dict[str, SlurmPartition]],
) -> TpuSliceInventory:
    """Discovers static TPU slices from partitions and block topology."""
    allowed_set = frozenset(allowed_partitions)
    static_tpu_nodes = [n for n in tpu_nodes if not nodes[n].is_dynamic_tpu]
    if not static_tpu_nodes:
        return build_inventory(nodes, tpu_nodes, {}, [])
    partitions = read_partitions()
    output = run_cmd(["scontrol", "show", "topoconf"])
    topologies = parse_topology_config(output)
    used = sorted(
        {
            p
            for n in static_tpu_nodes
            for p in nodes[n].partitions
            if p in partitions
        }
    )
    missing = [
        f"{p} (Topology={partitions[p].topology})"
        for p in used
        if (not allowed_set or p in allowed_set)
        and partitions[p].topology
        and partitions[p].topology not in topologies.names
    ]
    if missing:
        logger.debug("scontrol show topoconf printed: %r", output)
        raise ex.ChsSchedulerException(
            "`scontrol show topoconf` does not list the topology of "
            f"partition(s) {', '.join(missing)}, so CHS cannot find the "
            "TPU slices. Check the Slurm topology configuration."
        )

    used_topologies = {
        partitions[p].topology or topologies.default for p in used
    }
    pairs = [
        (topology, name, hostlist)
        for topology, blocks in sorted(topologies.blocks.items())
        if topology in used_topologies
        for name, hostlist in blocks
    ]
    expanded = (
        expand_hostlists({hostlist for *_, hostlist in pairs}) if pairs else {}
    )
    order = {name: i for i, name in enumerate(nodes)}

    def block_nodes(hostlist: str) -> tuple[str, ...]:
        return tuple(
            sorted(
                expanded[hostlist], key=lambda n: (order.get(n, len(order)), n)
            )
        )

    return build_inventory(
        nodes,
        tpu_nodes,
        partitions,
        [Block(t, name, block_nodes(h)) for t, name, h in pairs],
        default_topology=topologies.default,
        allowed_partitions=allowed_set,
    )


def _partition_members(nodes: dict[str, SlurmNode]) -> dict[str, set[str]]:
    members = collections.defaultdict(set)
    for node in nodes.values():
        for partition in node.partitions:
            members[partition].add(node.name)
    return members


def partition_rank(
    name: str,
    partitions: dict[str, SlurmPartition],
    members: dict[str, set[str]],
) -> tuple[bool, bool, int, str]:
    """Ranks UP partitions first, then cluster default, then most specific."""
    part = partitions.get(name)
    return (
        not (part.is_up if part else False),
        not (part.is_default if part else False),
        len(members.get(name, ())),
        name,
    )


def _slice_partition(
    block: Block,
    nodes: dict[str, SlurmNode],
    partitions: dict[str, SlurmPartition],
    members: dict[str, set[str]],
    default_topology: str,
    allowed_partitions: frozenset[str],
) -> tuple[str | None, str]:
    """Returns (partition, '') holding block with block.topology, or reason."""
    shared = set(nodes[block.nodes[0]].partitions) if block.nodes else set()
    for node_name in block.nodes[1:]:
        shared.intersection_update(nodes[node_name].partitions)
    candidates = [
        name
        for name in shared
        if name in partitions
        and (partitions[name].topology or default_topology) == block.topology
    ]
    if allowed_partitions:
        outside = [n for n in candidates if n not in allowed_partitions]
        candidates = [n for n in candidates if n in allowed_partitions]
        if outside and not candidates:
            return None, (
                f"only partition(s) {', '.join(sorted(outside))} hold the "
                f"whole slice with topology {block.topology}, and they were "
                "not requested with --partitions"
            )
    if not candidates:
        return None, (
            f"no partition with topology {block.topology} holds every node "
            f"of block '{block.name}'"
        )
    preferred = min(
        candidates, key=lambda name: partition_rank(name, partitions, members)
    )
    return preferred, ""


def _block_shape(
    block: Block, nodes: dict[str, SlurmNode]
) -> tuple[str | None, str]:
    """Returns (topology, '') if block is a valid slice, else (None, reason)."""
    unknown = [n for n in block.nodes if n not in nodes]
    if unknown:
        return None, (
            f"block '{block.name}' lists nodes that sinfo does not know: "
            f"{format_names(unknown, MAX_NAMES_SHOWN)}"
        )
    non_tpu = [n for n in block.nodes if not nodes[n].is_tpu]
    if non_tpu:
        return None, (
            f"block '{block.name}' has nodes without TPU GRES: "
            f"{format_names(non_tpu, MAX_NAMES_SHOWN)}"
        )
    untyped = [n for n in block.nodes if not nodes[n].tpu_type]
    if untyped:
        return None, (
            f"block '{block.name}' has nodes with untyped TPU GRES "
            "(expected tpu:<type>:<chips>): "
            f"{format_names(untyped, MAX_NAMES_SHOWN)}"
        )
    shapes = {
        (
            nodes[n].tpu_type.lower(),
            nodes[n].tpu_chips,
            tuple(nodes[n].shape_topologies),
        )
        for n in block.nodes
    }
    if all(not topologies for *_, topologies in shapes):
        return None, (
            "slice shape unknown: static TPU nodes need the "
            "<type>_<topology> node feature"
        )
    if len(shapes) != 1:
        return None, (
            f"nodes of block '{block.name}' differ in TPU type, chips or "
            "<type>_<topology> feature"
        )
    ((_, chips, topologies),) = shapes
    if len(topologies) != 1:
        return None, (
            f"nodes of block '{block.name}' have {len(topologies)} "
            "<type>_<topology> features"
        )
    (topology,) = topologies
    total_chips = topology_chips(topology)
    if total_chips != len(block.nodes) * chips:
        expected = total_chips / chips
        return None, (
            f"block '{block.name}' has {len(block.nodes)} node(s), but "
            f"topology {topology} with {chips} chips per node needs "
            f"{expected:g}"
        )
    return topology, ""


def build_inventory(
    nodes: dict[str, SlurmNode],
    tpu_nodes: list[str],
    partitions: dict[str, SlurmPartition],
    blocks: list[Block],
    default_topology: str = "",
    allowed_partitions: Collection[str] = (),
) -> TpuSliceInventory:
    """Groups static TPU nodes into slices and marks skipped nodes."""
    allowed_set = frozenset(allowed_partitions)
    inventory = TpuSliceInventory()
    members = _partition_members(nodes)
    non_bootable = {
        p
        for node in nodes.values()
        if node.gres and not (node.is_tpu and node.is_dynamic_tpu)
        for p in node.partitions
    }
    wanted = []
    for name in tpu_nodes:
        node = nodes[name]
        if (
            node.is_dynamic_tpu
            and node.partitions
            and non_bootable.issuperset(node.partitions)
        ):
            inventory.skip_reasons[name] = (
                f"dynamic TPU node in partition(s) "
                f"{', '.join(node.partitions)}, which also have static TPU "
                "or non-TPU accelerator nodes; CHS boots slices only in "
                "partitions whose accelerator nodes are all dynamic TPUs"
            )
        elif node.is_dynamic_tpu:
            part = (
                f" in partition(s) {', '.join(node.partitions)}"
                if node.partitions
                else ""
            )
            inventory.skip_reasons[name] = (
                f"dynamic TPU node{part} (feature {_DYNAMIC_FEATURE}); target "
                "it with --partitions, --nodes, or --nodelists and --layout "
                "to boot a slice"
            )
        else:
            wanted.append(name)
    wanted_set = set(wanted)

    name_counts = collections.Counter(block.name for block in blocks)
    reasons: dict[str, str] = {}
    resolved: list[tuple[Block, str, str]] = []
    for block in blocks:
        if wanted_set.isdisjoint(block.nodes):
            continue
        topology, reason = _block_shape(block, nodes)
        partition = None
        if topology:
            partition, reason = _slice_partition(
                block, nodes, partitions, members, default_topology, allowed_set
            )
        if reason or topology is None or partition is None:
            for node in wanted_set.intersection(block.nodes):
                reasons.setdefault(node, reason)
            continue
        resolved.append((block, topology, partition))

    resolved.sort(
        key=lambda item: (
            *partition_rank(item[2], partitions, members),
            item[0].name,
        )
    )
    for block, topology, partition in resolved:
        if any(n in inventory.node_partitions for n in block.nodes):
            reason = f"block '{block.name}' overlaps another TPU slice"
            for node in wanted_set.intersection(block.nodes):
                reasons.setdefault(node, reason)
            continue
        name = block.name
        if name_counts[name] > 1:
            base = f"{name}-{block.nodes[0]}"
            name = base
            suffix = 1
            while name in name_counts or name in inventory.slices:
                name = f"{base}-{suffix}"
                suffix += 1
        inventory.slices[name] = TpuSlice(
            name=name,
            nodes=block.nodes,
            topology=topology,
            partition=partition,
            tpu_type=nodes[block.nodes[0]].tpu_type.lower(),
        )
        for node in block.nodes:
            inventory.node_partitions[node] = partition

    for name in wanted:
        if name in inventory.node_partitions:
            continue
        candidates = [
            p
            for p in nodes[name].partitions
            if not allowed_set or p in allowed_set
        ]
        if not candidates:
            inventory.skip_reasons[name] = (
                "in none of the partitions requested with --partitions"
            )
            continue
        inventory.skip_reasons[name] = reasons.get(
            name, "not in any block of the block topology of its partitions"
        )
    return inventory


def non_tpu_skip_reason(node: SlurmNode | None) -> str | None:
    """Returns a skip reason for an unknown or GRES-less node, else None."""
    if node is None:
        return "not a Slurm node"
    if not node.gres:
        return "not a TPU node (no GRES)"
    return None


def apply_slice_completeness(
    inventory: TpuSliceInventory,
    nodes: list[str],
) -> tuple[list[str], dict[str, str]]:
    """Drops nodes in incomplete slices; returns (kept, dropped)."""
    tested = set(nodes)
    dropped: dict[str, str] = {}
    for tpu_slice in inventory.slices.values():
        present = [n for n in tpu_slice.nodes if n in tested]
        missing = [n for n in tpu_slice.nodes if n not in tested]
        if not present or not missing:
            continue
        missing_names = format_names(missing, MAX_NAMES_SHOWN)
        reason = (
            f"TPU slice '{tpu_slice.name}' is incomplete "
            f"({missing_names} not under test: busy, unavailable or not "
            "targeted); static TPU jobs require the full slice"
        )
        dropped.update((node, reason) for node in present)
    return [n for n in nodes if n not in dropped], dropped


def select_static_nodes(
    nodes: dict[str, SlurmNode],
    raw_nodes: list[str],
    inventory: TpuSliceInventory,
) -> tuple[list[str], dict[str, str]]:
    """Returns (selected, skip_reasons) for static TPU nodes."""
    reasons: dict[str, str] = {}
    for name in raw_nodes:
        node = nodes.get(name)
        non_tpu = non_tpu_skip_reason(node)
        if non_tpu:
            reasons[name] = non_tpu
        elif not node.is_tpu:
            continue
        elif name in inventory.skip_reasons:
            reasons[name] = inventory.skip_reasons[name]
        elif node.unavailable_state:
            reasons[name] = (
                f"node state is '{node.state}', not available for jobs"
            )
    return [n for n in raw_nodes if n not in reasons], reasons
