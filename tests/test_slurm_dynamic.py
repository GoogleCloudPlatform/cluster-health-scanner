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

"""Tests for dynamic Slurm TPU partitions."""

import unittest

from chs import exceptions as ex
from chs.schedulers import slurm_dynamic as dyn
from chs.schedulers import slurm_tpu

CHSTPU7X_SINFO = (
    "chstpu7x-tpudynnodeset-0|tpu-dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n"
    "chstpu7x-tpudynnodeset-1|tpu-dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n"
    "chstpu7x-tpunodeset-0|tpu*|idle|tpu7x_2x2x2|tpu:tpu7x:4\n"
    "chstpu7x-tpunodeset-1|tpu*|idle|tpu7x_2x2x2|tpu:tpu7x:4\n"
    "chstpu7x-tpunodeset-2|tpu*|idle|tpu7x_2x2x2|tpu:tpu7x:4\n"
    "chstpu7x-tpunodeset-3|tpu*|idle|tpu7x_2x2x2|tpu:tpu7x:4\n"
)
CHSTPU7X_PARTITIONS = (
    "PartitionName=tpu-dyn Default=NO NodeSets=tpudynnodeset "
    "Nodes=chstpu7x-tpudynnodeset-[0-1] Topology=topology/tree State=UP "
    "TotalNodes=2 ResumeTimeout=1200 SuspendTimeout=600 SuspendTime=300 "
    "PowerDownOnIdle=YES\n"
    "PartitionName=tpu Default=YES NodeSets=tpunodeset "
    "Nodes=chstpu7x-tpunodeset-[0-3] Topology=tpu-block-topo State=UP "
    "TotalNodes=4 ResumeTimeout=1200 SuspendTimeout=600 SuspendTime=300 "
    "PowerDownOnIdle=NO\n"
)
MULTI_SINFO = (
    "c-dyna-0|dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n"
    "c-dyna-1|dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n"
    "c-dynb-0|dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n"
    "c-dynb-1|dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n"
    "c-dynb-2|dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n"
    "c-dynb-3|dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n"
)
MULTI_PARTITIONS = (
    "PartitionName=dyn Default=YES NodeSets=dyna,dynb "
    "Nodes=c-dyna-[0-1],c-dynb-[0-3] Topology=topology/tree State=UP "
    "TotalNodes=6 ResumeTimeout=600 SuspendTimeout=300 PowerDownOnIdle=YES\n"
)


def _nodeset(name, n, usable=None, states=None):
    nodes = tuple(f"{name}-{i}" for i in range(n))
    return dyn.Nodeset(
        name=name,
        nodes=nodes,
        usable=nodes if usable is None else nodes[:usable],
        states=states or {},
    )


def _partition(*nodesets, tpu_type="tpu7x"):
    return dyn.DynamicPartition(
        name="tpu-dyn",
        tpu_type=tpu_type,
        chips_per_node=4,
        nodesets=nodesets or (_nodeset("dyn", 4),),
    )


class PartitionTest(unittest.TestCase):
    def test_finds_dynamic_partitions_from_gres_and_features(self):
        nodes = slurm_tpu.parse_sinfo_nodes(CHSTPU7X_SINFO)
        partitions = slurm_tpu.parse_partitions(CHSTPU7X_PARTITIONS)

        found = dyn.find_dynamic_partitions(nodes, partitions)

        self.assertEqual(list(found), ["tpu-dyn"])
        names = ("chstpu7x-tpudynnodeset-0", "chstpu7x-tpudynnodeset-1")
        self.assertEqual(
            found["tpu-dyn"],
            dyn.DynamicPartition(
                name="tpu-dyn",
                tpu_type="tpu7x",
                chips_per_node=4,
                nodesets=(dyn.Nodeset("tpudynnodeset", names, names),),
                resume_timeout=1200,
                suspend_timeout=600,
            ),
        )
        self.assertEqual(found["tpu-dyn"].machine_type, "tpu7x-standard-4t")

    def test_groups_nodes_by_nodeset(self):
        found = dyn.find_dynamic_partitions(
            slurm_tpu.parse_sinfo_nodes(MULTI_SINFO),
            slurm_tpu.parse_partitions(MULTI_PARTITIONS),
        )["dyn"]
        self.assertEqual(
            [(s.name, len(s.nodes)) for s in found.nodesets],
            [("dyna", 2), ("dynb", 4)],
        )
        self.assertEqual(found.total_nodes, 6)

    def test_nodeset_of_matches_declared_nodeset_names(self):
        nodeset_of = slurm_tpu.nodeset_of
        self.assertEqual(nodeset_of("c-dyn-12", ["dyn", "dyn2"]), "dyn")
        self.assertEqual(nodeset_of("c-dyn2-0", ["dyn", "dyn2"]), "dyn2")
        self.assertEqual(nodeset_of("c-other-3", ["dyn"]), "c-other")

    def test_busy_and_down_nodes_are_not_usable(self):
        sinfo = (
            "d-0|dyn|alloc#|tpu_dynamic|tpu:v6e:4\n"
            "d-1|dyn|idle~|tpu_dynamic|tpu:v6e:4\n"
            "d-2|dyn|down~|tpu_dynamic|tpu:v6e:4\n"
            "d-3|dyn|idle|tpu_dynamic|tpu:v6e:4\n"
            "d-4|dyn|idle%|tpu_dynamic|tpu:v6e:4\n"
            "d-5|dyn|mix|tpu_dynamic|tpu:v6e:4\n"
        )
        found = dyn.find_dynamic_partitions(
            slurm_tpu.parse_sinfo_nodes(sinfo), {}, resume_timeout=300
        )["dyn"]
        self.assertEqual(found.usable, ("d-1", "d-3", "d-4"))
        self.assertEqual(found.powering_down, ("d-4",))
        self.assertEqual(
            found.nodesets[0].states,
            {"d-0": "alloc#", "d-2": "down~", "d-5": "mix"},
        )
        self.assertEqual(found.total_nodes, 6)
        self.assertEqual(found.resume_timeout, 300)
        self.assertEqual(found.machine_type, "ct6e-standard-4t")

    def test_unknown_gres_type_has_no_machine_type(self):
        with self.assertRaisesRegex(
            ex.ChsValidationError, "no CHS platform for TPU GRES type 'v5p'"
        ):
            _ = _partition(tpu_type="v5p").machine_type

    def test_mixed_gres_is_an_error(self):
        sinfo = (
            "d-0|dyn|idle~|tpu_dynamic|tpu:v6e:4\n"
            "d-1|dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n"
        )
        with self.assertRaisesRegex(ex.ChsValidationError, "mixes TPU GRES"):
            dyn.find_dynamic_partitions(slurm_tpu.parse_sinfo_nodes(sinfo), {})

    def test_static_or_mixed_partitions_are_not_dynamic(self):
        nodes = slurm_tpu.parse_sinfo_nodes(
            "s-0|mix|idle|tpu7x_2x2x2|tpu:tpu7x:4\n"
            "d-0|mix|idle~|tpu_dynamic|tpu:tpu7x:4\n"
            "g-0|gpu-mix|idle|(null)|gpu:8\n"
            "d-1|gpu-mix|idle~|tpu_dynamic|tpu:tpu7x:4\n"
            "c-0|cpu|idle|(null)|(null)\n"
        )
        self.assertEqual(dyn.find_dynamic_partitions(nodes, {}), {})

    def test_cluster_suspend_timeout_fallback_and_explicit_zero(self):
        nodes = slurm_tpu.parse_sinfo_nodes(
            "d-0|dyn|idle~|tpu_dynamic|tpu:v6e:4\n"
        )
        parts = slurm_tpu.parse_partitions(
            "PartitionName=dyn ResumeTimeout=0 SuspendTimeout=NONE\n"
        )
        found = dyn.find_dynamic_partitions(
            nodes, parts, resume_timeout=900, suspend_timeout=450
        )["dyn"]
        self.assertEqual(found.resume_timeout, 0)
        self.assertEqual(found.suspend_timeout, 450)

    def test_untyped_tpu_gres_fails_fast(self):
        nodes = slurm_tpu.parse_sinfo_nodes("d-0|dyn|idle~|tpu_dynamic|tpu:4\n")
        with self.assertRaisesRegex(ex.ChsValidationError, "untyped TPU GRES"):
            dyn.find_dynamic_partitions(nodes, {})


if __name__ == "__main__":
    unittest.main()
