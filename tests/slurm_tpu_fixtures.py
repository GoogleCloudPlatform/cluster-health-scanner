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

"""Fake Slurm TPU clusters for unit tests.

Each TPU node carries `Gres=tpu:<type>:4` and either `<type>_<topology>`
(static) or `tpu_dynamic` (dynamic). Static TPU partitions set
`Topology=tpu-block-topo` and other partitions set `Topology=topology/tree`.
The topology YAML holds the `topology/tree` default, a `topology/block`
section with all nodes, and `tpu-block-topo` with one block per static slice.
"""

import re
import subprocess
import textwrap

SLURM_CONFIG_TPU = textwrap.dedent(
    """\
    Configuration data as of 2026-11-20T10:00:00
    ClusterName             = v6e
    CliFilterPlugins        = tpu
    GresTypes               = gpu,tpu
    JobSubmitPlugins        = tpu
    PrivateData             = none
    SlurmctldParameters     = enable_async_reply
    """
)

SLURM_CONFIG_NO_TPU_PLUGIN = textwrap.dedent(
    """\
    Configuration data as of 2026-11-20T10:00:00
    ClusterName             = v6e
    GresTypes               = gpu
    JobSubmitPlugins        = (null)
    """
)

TREE = "topology/tree"
TPU_BLOCKS = "tpu-block-topo"

_PARTITION = (
    "PartitionName={name} AllowGroups=ALL AllowAccounts=ALL AllowQos=ALL "
    "AllocNodes=ALL Default={default} QoS=N/A DefaultTime=NONE "
    "DisableRootJobs=NO ExclusiveUser=NO GraceTime=0 Hidden=NO "
    "MaxNodes=UNLIMITED MaxTime=UNLIMITED MinNodes=0 LLN=NO "
    "Nodes={nodes} PriorityJobFactor=1 PriorityTier=1 RootOnly=NO "
    "ReqResv=NO OverSubscribe=EXCLUSIVE OverTimeLimit=NONE PreemptMode=OFF "
    "State=UP TotalCPUs=720 TotalNodes=4 SelectTypeParameters=NONE "
    "JobDefaults=(null) DefMemPerNode=UNLIMITED MaxMemPerNode=UNLIMITED "
    "TRES=cpu=720,mem=2880G,node=4,billing=720{topology} "
    "ResumeTimeout=1200 SuspendTimeout=600 SuspendTime=300 "
    "PowerDownOnIdle={power_down}"
)


def partition_line(name, nodes, topology="", default=False, dynamic=False):
    return _PARTITION.format(
        name=name,
        default="YES" if default else "NO",
        nodes=nodes,
        topology=f" Topology={topology}" if topology else "",
        power_down="YES" if dynamic else "NO",
    )


def _blocks(blocks):
    return "".join(
        f"    - block: {name}\n      nodes: '{hostlist}'\n"
        for name, hostlist in blocks
    )


def topoconf(tpu_blocks, cluster_blocks, extra_sections=""):
    """Renders a Slurm topology YAML with cluster and TPU block sections.

    Args:
      tpu_blocks: (name, hostlist) of the `tpu-block-topo` blocks.
      cluster_blocks: (name, hostlist) of the `topology/block` blocks: rack
        blocks, and one `slurm-root-*` block for instances without a
        physical host. The tree holds the same nodes.
      extra_sections: More topology sections, before `tpu-block-topo`.
    """
    all_nodes = ",".join(hostlist for _, hostlist in cluster_blocks if hostlist)
    return (
        "# Warning:\n"
        "# This file is managed by a script. Manual modifications will be "
        "overwritten.\n"
        "---\n\n"
        f"- topology: {TREE}\n"
        "  cluster_default: true\n"
        "  tree:\n"
        "    switches:\n"
        "    - switch: s0\n"
        f"      nodes: {all_nodes}\n"
        "- topology: topology/block\n"
        "  cluster_default: false\n"
        "  block:\n"
        "    block_sizes:\n"
        "    - 18\n"
        "    - 576\n"
        "    blocks:\n"
        f"{_blocks(cluster_blocks)}"
        f"{extra_sections}"
        f"- topology: {TPU_BLOCKS}\n"
        "  cluster_default: false\n"
        "  block:\n"
        "    block_sizes:\n"
        "    - 1\n"
        "    blocks:\n"
        f"{_blocks(tpu_blocks)}"
    )


def sinfo_line(node, partition, state, features, gres):
    return f"{node}|{partition}|{state}|{features}|{gres}"


def expand_hostlist(expr):
    """Expands `prefix-[0-3]`, `prefix-[0,2]` and comma-separated names."""
    names = []
    for part in re.findall(r"[^,\[]+(?:\[[^\]]*\])?", expr):
        match = re.fullmatch(r"(.*)\[(.*)\]", part)
        if not match:
            names.append(part)
            continue
        prefix, ranges = match.groups()
        for item in ranges.split(","):
            low, _, high = item.partition("-")
            for i in range(int(low), int(high or low) + 1):
                names.append(f"{prefix}{i}")
    return names


def _v6e_sinfo():
    lines = []
    for i in range(4):
        node = f"v6e-v6enodeset-{i}"
        for partition in ("v6e*", "v6e-all"):
            lines.append(
                sinfo_line(node, partition, "idle", "v6e_2x4", "tpu:v6e:4")
            )
    for i in range(2):
        node = f"v6e-v6esmall-{i}"
        for partition in ("v6e-small", "v6e-all"):
            lines.append(
                sinfo_line(
                    node, partition, "idle", "v6e_2x2", "tpu:v6e:4(S:0-1)"
                )
            )
    for i in range(2):
        lines.append(
            sinfo_line(
                f"v6e-v6edyn-{i}",
                "v6e-dyn",
                "idle~",
                "tpu_dynamic",
                "tpu:v6e:4",
            )
        )
    for i in range(2):
        lines.append(
            sinfo_line(
                f"v6e-debugnodeset-{i}", "debug", "idle", "(null)", "(null)"
            )
        )
    return "\n".join(lines) + "\n"


V6E_SINFO = _v6e_sinfo()
V6E_PARTITIONS = (
    "\n".join(
        [
            partition_line(
                "v6e", "v6e-v6enodeset-[0-3]", TPU_BLOCKS, default=True
            ),
            partition_line("v6e-small", "v6e-v6esmall-[0-1]", TPU_BLOCKS),
            partition_line(
                "v6e-all",
                "v6e-v6enodeset-[0-3],v6e-v6esmall-[0-1]",
                TPU_BLOCKS,
            ),
            partition_line("v6e-dyn", "v6e-v6edyn-[0-1]", TREE, dynamic=True),
            partition_line("debug", "v6e-debugnodeset-[0-1]", TREE),
        ]
    )
    + "\n"
)
V6E_TPU_BLOCKS = [
    ("v6enodeset-0", "v6e-v6enodeset-[0-1]"),
    ("v6enodeset-1", "v6e-v6enodeset-[2-3]"),
    ("v6esmall-0", "v6e-v6esmall-0"),
    ("v6esmall-1", "v6e-v6esmall-1"),
]
V6E_HOSTLIST = (
    "v6e-debugnodeset-[0-1],v6e-v6edyn-[0-1],v6e-v6enodeset-[0-3],"
    "v6e-v6esmall-[0-1]"
)
V6E_TOPOCONF = topoconf(V6E_TPU_BLOCKS, [("slurm-root-1a2b3c4", V6E_HOSTLIST)])
V6E_STATIC_NODES = [f"v6e-v6enodeset-{i}" for i in range(4)] + [
    f"v6e-v6esmall-{i}" for i in range(2)
]


def _tpu7x_sinfo():
    lines = [
        sinfo_line(
            f"tpu7x-tpunodeset-{i}",
            "tpu*",
            "idle",
            "tpu7x_2x2x2",
            "tpu:tpu7x:4",
        )
        for i in range(4)
    ]
    lines += [
        sinfo_line(
            f"tpu7x-tpudynnodeset-{i}",
            "tpu-dyn",
            "idle~",
            "tpu_dynamic",
            "tpu:tpu7x:4",
        )
        for i in range(4)
    ]
    return "\n".join(lines) + "\n"


TPU7X_SINFO = _tpu7x_sinfo()
TPU7X_PARTITIONS = (
    "\n".join(
        [
            partition_line(
                "tpu", "tpu7x-tpunodeset-[0-3]", TPU_BLOCKS, default=True
            ),
            partition_line(
                "tpu-dyn", "tpu7x-tpudynnodeset-[0-3]", TREE, dynamic=True
            ),
        ]
    )
    + "\n"
)
TPU7X_TOPOCONF = topoconf(
    [
        ("tpunodeset-0", "tpu7x-tpunodeset-[0-1]"),
        ("tpunodeset-1", "tpu7x-tpunodeset-[2-3]"),
    ],
    [
        (
            "slurm-root-5d6e7f8",
            "tpu7x-tpudynnodeset-[0-3],tpu7x-tpunodeset-[0-3]",
        )
    ],
)

GPU_SINFO = (
    "a3u-a3unodeset-0|a3u*|idle|(null)|gpu:8(S:0-1)\n"
    "a3u-a3unodeset-1|a3u*|idle|(null)|gpu:8(S:0-1)\n"
)


def _completed(stdout=""):
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout)


class FakeTpuSlurm:
    """Answers the Slurm CLI calls of a fake TPU cluster.

    Mirrors SlurmScheduler._run_slurm_cmd(cmd, check, timeout).
    """

    def __init__(
        self,
        sinfo=V6E_SINFO,
        partitions=V6E_PARTITIONS,
        topology=V6E_TOPOCONF,
        config=SLURM_CONFIG_TPU,
        idle=None,
    ):
        self.sinfo = sinfo
        self.partitions = partitions
        self.topology = topology
        self.config = config
        nodes = [line.split("|")[0] for line in sinfo.splitlines() if line]
        self.all_nodes = list(dict.fromkeys(nodes))
        self.idle = self.all_nodes if idle is None else idle
        self.calls = []

    def __call__(self, cmd, check=False, timeout=None):
        self.calls.append(cmd)
        if cmd[:3] == ["sinfo", "-N", "-h"]:
            return _completed(self.sinfo)
        if cmd[:3] == ["sinfo", "-e", "-t"]:
            return _completed("".join(f"{n}\n" for n in self.idle))
        if cmd[:2] == ["sinfo", "-e"]:
            if "-p" in cmd:
                wanted = set(cmd[cmd.index("-p") + 1].split(","))
                nodes = [
                    line.split("|")[0]
                    for line in self.sinfo.splitlines()
                    if line and line.split("|")[1].rstrip("*") in wanted
                ]
                nodes = list(dict.fromkeys(nodes))
            else:
                nodes = self.all_nodes
            return _completed("".join(f"{n}\n" for n in nodes))
        if cmd[:4] == ["scontrol", "show", "partition", "-o"]:
            return _completed(self.partitions)
        if cmd[:3] == ["scontrol", "show", "topoconf"]:
            return _completed(self.topology)
        if cmd[:3] == ["scontrol", "show", "config"]:
            return _completed(self.config)
        if cmd[:3] == ["scontrol", "show", "hostnames"]:
            return _completed("\n".join(expand_hostlist(cmd[3])) + "\n")
        if cmd[0] == "squeue":
            return _completed("")
        raise AssertionError(f"Unexpected command: {cmd}")

    def commands(self, *prefix):
        return [cmd for cmd in self.calls if cmd[: len(prefix)] == list(prefix)]

    def stdout(self, cmd):
        """Mirrors SlurmScheduler._slurm_stdout."""
        return self(cmd).stdout
