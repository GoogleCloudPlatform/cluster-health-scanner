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

"""Reads the TPU nodes, partitions and topology of a Slurm cluster.

TPU-enabled Slurm (Slurm 26.05 with the `tpu` plugins, or 26.11) models
each TPU VM as a Slurm node with `Gres=tpu:<type>:<chips>`. Static TPU
nodes carry the `<type>_<topology>` feature (e.g. `v6e_2x4`, `tpu7x_2x2x2`)
and are grouped into blocks of a block topology (`scontrol show topoconf`);
dynamic TPU nodes carry the `tpu_dynamic` feature.
"""

import dataclasses
import logging
import re
from collections.abc import Callable, Iterable

import yaml

from chs import exceptions as ex
from chs.constants import SLURM_EMPTY_VALUES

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
