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

import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

from chs import exceptions as ex
from chs.schedulers import slurm, slurm_tpu
from chs.schedulers.base import TpuSliceSummary
from chs.schedulers.slurm import SlurmScheduler
from chs.testkit import context as testkit_context

from tests import slurm_tpu_fixtures as fx

V6E_2X4_NODES = [f"v6e-v6enodeset-{i}" for i in range(4)]


def _block_section(topology, blocks, cluster_default=False):
    lines = "".join(f"    - block: {b}\n      nodes: {n}\n" for b, n in blocks)
    return (
        f"- topology: {topology}\n"
        f"  cluster_default: {str(cluster_default).lower()}\n"
        "  block:\n"
        "    block_sizes: [1]\n"
        "    blocks:\n" + lines
    )


class ParseSinfoNodesTest(unittest.TestCase):
    def test_merges_partitions_and_strips_the_default_marker(self):
        nodes = slurm_tpu.parse_sinfo_nodes(fx.V6E_SINFO)

        node = nodes["v6e-v6enodeset-0"]
        self.assertEqual(node.partitions, ("v6e", "v6e-all"))
        self.assertEqual(node.features, ("v6e_2x4",))
        self.assertEqual(node.shape_topologies, ["2x4"])
        self.assertTrue(node.is_tpu)
        self.assertEqual(node.tpu_chips, 4)

    def test_socket_suffix_and_null_fields(self):
        nodes = slurm_tpu.parse_sinfo_nodes(fx.V6E_SINFO)

        self.assertEqual(nodes["v6e-v6esmall-0"].tpu_chips, 4)
        cpu = nodes["v6e-debugnodeset-0"]
        self.assertFalse(cpu.is_tpu)
        self.assertEqual((cpu.features, cpu.gres), ((), ()))

    def test_gpu_gres_is_not_tpu(self):
        nodes = slurm_tpu.parse_sinfo_nodes(fx.GPU_SINFO)
        self.assertFalse(any(node.is_tpu for node in nodes.values()))

    def test_zero_chip_tpu_gres_is_not_tpu(self):
        nodes = slurm_tpu.parse_sinfo_nodes(
            "g1|gpu|idle|(null)|gpu:8,tpu:0\n"
            "g2|gpu|idle|(null)|gpu:8,tpu:v6e:0\n"
            "t1|tpu|idle|v6e_2x2|tpu:v6e:0,tpu:v6e:4\n"
        )
        self.assertFalse(nodes["g1"].is_tpu)
        self.assertEqual(nodes["g1"].tpu_chips, 0)
        self.assertFalse(nodes["g2"].is_tpu)
        self.assertTrue(nodes["t1"].is_tpu)
        self.assertEqual(nodes["t1"].tpu_chips, 4)

    def test_tpu_among_several_gres(self):
        (node,) = slurm_tpu.parse_sinfo_nodes(
            "n1|p|idle|v6e_2x2|gpu:0,tpu:v6e:4(S:0,1)\n"
        ).values()
        self.assertEqual(node.gres, ("gpu:0", "tpu:v6e:4(S:0,1)"))
        self.assertEqual(node.tpu_chips, 4)

    def test_ignores_empty_partition_values(self):
        nodes = slurm_tpu.parse_sinfo_nodes(
            "n1|n/a|idle|tpu_dynamic|tpu:v6e:4\n"
            "n1|(null)|idle|tpu_dynamic|tpu:v6e:4\n"
            "n1|none|idle|tpu_dynamic|tpu:v6e:4\n"
        )
        self.assertEqual(nodes["n1"].partitions, ())

    def test_dynamic_and_unavailable_states(self):
        nodes = slurm_tpu.parse_sinfo_nodes(fx.TPU7X_SINFO)

        dynamic = nodes["tpu7x-tpudynnodeset-0"]
        self.assertTrue(dynamic.is_dynamic_tpu)
        self.assertEqual(dynamic.shape_topologies, [])
        self.assertTrue(dynamic.unavailable_state)
        self.assertFalse(nodes["tpu7x-tpunodeset-0"].unavailable_state)
        unavailable = (
            "drain",
            "down*",
            "idle#",
            "idle$",
            "boot",
            "idle@",
            "unk",
        )
        for state in unavailable + ("idle", "mix", "alloc"):
            node = slurm_tpu.SlurmNode("n", (), state, (), ())
            with self.subTest(state=state):
                self.assertEqual(node.unavailable_state, state in unavailable)

    def test_ignores_malformed_lines(self):
        self.assertEqual(
            slurm_tpu.parse_sinfo_nodes("node-1\n|p|idle|(null)|(null)\n\n"), {}
        )


class ShapeFeatureTest(unittest.TestCase):
    def topologies(self, features, gres):
        node = slurm_tpu.SlurmNode("n", (), "idle", features, (gres,))
        return node.shape_topologies

    def test_feature_is_the_gres_type_and_topology_in_any_case(self):
        self.assertEqual(self.topologies(("v6e_2X4",), "tpu:v6e:4"), ["2x4"])
        self.assertEqual(
            self.topologies(("tpu7x_2x2x2",), "tpu:tpu7x:4"), ["2x2x2"]
        )

    def test_other_features_are_not_shapes(self):
        features = (
            "v5e_2x2",
            "v6e_big",
            "tpu_dynamic",
            "v6e_2x4x",
            "v6e_02x04",
        )
        self.assertEqual(self.topologies(features, "tpu:v6e:4"), [])
        self.assertEqual(self.topologies(("v6e_2x4",), "tpu:4"), [])

    def test_deduplicates_case_variant_shapes(self):
        self.assertEqual(
            self.topologies(("v6e_2x4", "v6e_2X4"), "tpu:v6e:4"), ["2x4"]
        )


class ParsePartitionsTest(unittest.TestCase):
    def test_topology_and_default(self):
        partitions = slurm_tpu.parse_partitions(fx.V6E_PARTITIONS)

        self.assertEqual(
            partitions["v6e"],
            slurm_tpu.SlurmPartition(
                "v6e",
                "tpu-block-topo",
                True,
                resume_timeout=1200,
                suspend_timeout=600,
            ),
        )
        self.assertFalse(partitions["v6e-small"].is_default)
        self.assertEqual(partitions["v6e-dyn"].topology, "topology/tree")

    def test_nodesets_and_resume_timeout(self):
        partitions = slurm_tpu.parse_partitions(
            "PartitionName=p NodeSets=a,b ResumeTimeout=600\n"
            "PartitionName=q NodeSets=(null) ResumeTimeout=NONE\n"
        )
        self.assertEqual(partitions["p"].nodesets, ("a", "b"))
        self.assertEqual(partitions["p"].resume_timeout, 600)
        self.assertEqual(partitions["q"].nodesets, ())
        self.assertIsNone(partitions["q"].resume_timeout)

    def test_missing_or_null_topology(self):
        partitions = slurm_tpu.parse_partitions(
            "PartitionName=p Default=NO Topology=(null)\n"
            "PartitionName=q Default=NO\n"
        )
        self.assertEqual(partitions["p"].topology, "")
        self.assertEqual(partitions["q"].topology, "")

    def test_partition_state(self):
        partitions = slurm_tpu.parse_partitions(
            "PartitionName=up State=UP\n"
            "PartitionName=down State=DOWN\n"
            "PartitionName=drain State=DRAIN\n"
        )
        self.assertTrue(partitions["up"].is_up)
        self.assertFalse(partitions["down"].is_up)
        self.assertEqual(partitions["drain"].state, "DRAIN")


class ParseTopologyConfigTest(unittest.TestCase):
    def test_reads_topology_sections(self):
        config = slurm_tpu.parse_topology_config(fx.V6E_TOPOCONF)

        self.assertEqual(
            config.names, {"topology/tree", "topology/block", "tpu-block-topo"}
        )
        self.assertEqual(config.default, "topology/tree")
        self.assertEqual(
            config.blocks,
            {
                "topology/block": [("slurm-root-1a2b3c4", fx.V6E_HOSTLIST)],
                "tpu-block-topo": fx.V6E_TPU_BLOCKS,
            },
        )

    def test_repeated_and_empty_blocks(self):
        output = fx.topoconf(
            [("tpunodeset-0", "t-[0-1]"), ("tpunodeset-0", "t-[0-1]")],
            [("r1-1111111", "t-[0-1]"), ("r1-p1", "")],
        )
        config = slurm_tpu.parse_topology_config(output)
        self.assertEqual(
            config.blocks,
            {
                "topology/block": [("r1-1111111", "t-[0-1]")],
                "tpu-block-topo": [("tpunodeset-0", "t-[0-1]")],
            },
        )

    def test_one_name_for_two_node_sets_keeps_both(self):
        output = _block_section(
            "tpu-block-topo",
            [("tpunodeset-0", "c-tpunodeset1-0"), ("tpunodeset-0", "c-x2-0")],
        )
        config = slurm_tpu.parse_topology_config(output)
        self.assertEqual(
            config.blocks["tpu-block-topo"],
            [("tpunodeset-0", "c-tpunodeset1-0"), ("tpunodeset-0", "c-x2-0")],
        )

    def test_unknown_keys_are_ignored(self):
        output = (
            "- topology: t\n  extra: 1\n  tree: {switches: []}\n"
            "- topology: b\n  block:\n"
        )
        config = slurm_tpu.parse_topology_config(output)
        self.assertEqual((config.names, config.blocks), ({"t", "b"}, {"b": []}))

    def test_malformed_output_raises(self):
        for output in (
            "a: [b\n",
            "topology: t\n",
            "- just text\n",
            "- cluster_default: true\n",
            "- topology: t\n  block:\n    blocks:\n    - nodes: n-0\n",
        ):
            with (
                self.subTest(output=output),
                self.assertRaises(ex.ChsSchedulerException),
            ):
                slurm_tpu.parse_topology_config(output)


class CheckTpuSupportTest(unittest.TestCase):
    def test_tpu_enabled_slurm(self):
        slurm_tpu.check_tpu_support(
            {"JobSubmitPlugins": "tpu", "GresTypes": "gpu,tpu"}
        )

    def test_tpu_among_several_plugins(self):
        slurm_tpu.check_tpu_support(
            {"JobSubmitPlugins": "lua,tpu", "GresTypes": "gpu, tpu"}
        )

    def test_stock_slurm_fails_with_the_requirements(self):
        config = {"JobSubmitPlugins": "(null)", "GresTypes": "gpu"}
        with self.assertRaisesRegex(
            ex.ChsSchedulerException,
            r"JobSubmitPlugins and GresTypes do not include 'tpu'.*"
            r"Google's TPU Slurm images \(Slurm 26\.05\) or Slurm 26\.11 or "
            r"later",
        ):
            slurm_tpu.check_tpu_support(config)

    def test_job_submit_prefix_and_uppercase_topology_accepted(self):
        slurm_tpu.check_tpu_support(
            {"JobSubmitPlugins": "job_submit/tpu", "GresTypes": "tpu"}
        )
        self.assertIsNotNone(slurm_tpu.TOPOLOGY_RE.fullmatch("2X4"))


class SliceDiscoveryTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(logging.disable, logging.root.manager.disable)
        logging.disable(logging.CRITICAL)

    def discover(self, fake, tpu_nodes, allowed=()):
        scheduler = SlurmScheduler()
        nodes = slurm_tpu.list_nodes(fake.stdout)
        with patch.object(scheduler, "_run_slurm_cmd", side_effect=fake):
            return slurm_tpu.discover(
                fake.stdout,
                scheduler._expand_hostlists,
                nodes,
                tpu_nodes,
                allowed,
                read_partitions=lambda: slurm_tpu.parse_partitions(
                    fake.partitions
                ),
            )

    def test_v6e_slices_from_blocks(self):
        inv = self.discover(fx.FakeTpuSlurm(), fx.V6E_STATIC_NODES)
        self.assertEqual(inv.skip_reasons, {})
        self.assertEqual(
            inv.slices["v6enodeset-0"],
            slurm_tpu.TpuSlice(
                name="v6enodeset-0",
                nodes=("v6e-v6enodeset-0", "v6e-v6enodeset-1"),
                topology="2x4",
                partition="v6e",
                tpu_type="v6e",
            ),
        )
        self.assertEqual(inv.slices["v6enodeset-0"].layout, "v6e=2x4")
        self.assertEqual(
            sorted(inv.slices),
            ["v6enodeset-0", "v6enodeset-1", "v6esmall-0", "v6esmall-1"],
        )
        self.assertEqual(inv.slices["v6enodeset-1"].partition, "v6e")
        self.assertEqual(inv.slices["v6esmall-0"].partition, "v6e-small")
        self.assertEqual(inv.slices["v6esmall-0"].topology, "2x2")

    def test_unused_topologies_are_ignored(self):
        cluster_blocks = {
            "one rack per slice": [
                ("r1-1111111", "v6e-v6enodeset-[0-1]"),
                ("r2-2222222", "v6e-v6enodeset-[2-3]"),
                ("r3-3333333", "v6e-v6esmall-[0-1]"),
                ("slurm-root-1a2b3c4", "v6e-debugnodeset-[0-1]"),
                ("r1-p1", ""),
            ],
            "no blocks": [],
        }
        for label, blocks in cluster_blocks.items():
            with self.subTest(label):
                inv = self.discover(
                    fx.FakeTpuSlurm(
                        topology=fx.topoconf(fx.V6E_TPU_BLOCKS, blocks)
                    ),
                    fx.V6E_STATIC_NODES,
                )
                self.assertEqual(
                    sorted(inv.slices),
                    [
                        "v6enodeset-0",
                        "v6enodeset-1",
                        "v6esmall-0",
                        "v6esmall-1",
                    ],
                )
                self.assertEqual(inv.skip_reasons, {})

        racks = _block_section("a-racks", [("rack0", "v6e-v6enodeset-[0-3]")])
        fake = fx.FakeTpuSlurm(
            topology=fx.topoconf(
                fx.V6E_TPU_BLOCKS[:2], [], extra_sections=racks
            )
        )
        inv = self.discover(fake, V6E_2X4_NODES)
        self.assertEqual(sorted(inv.slices), ["v6enodeset-0", "v6enodeset-1"])
        self.assertNotIn(
            "v6e-v6enodeset-[0-3]",
            [cmd[3] for cmd in fake.commands("scontrol", "show", "hostnames")],
        )

    def test_block_naming_overlap_and_node_ordering(self):
        sinfo = "".join(
            f"t-{i}|{'a' if i < 2 else 'b'}|idle|v6e_2x4|tpu:v6e:4\n"
            for i in range(4)
        )
        parts = "\n".join(
            [
                fx.partition_line("a", "t-[0-1]", "topo-a"),
                fx.partition_line("b", "t-[2-3]", "topo-b"),
            ]
        )
        topo = _block_section(
            "topo-a", [("slice-0", "t-[0-1]")]
        ) + _block_section("topo-b", [("slice-0", "t-[2-3]")])
        inv = self.discover(
            fx.FakeTpuSlurm(sinfo=sinfo, partitions=parts, topology=topo),
            [f"t-{i}" for i in range(4)],
        )
        self.assertEqual(
            {k: s.nodes for k, s in inv.slices.items()},
            {"slice-0-t-0": ("t-0", "t-1"), "slice-0-t-2": ("t-2", "t-3")},
        )

        ov_sinfo = "".join(
            f"t-{i}|a|idle|v6e_2x4|tpu:v6e:4\n" for i in range(2)
        )
        ov_sinfo += "".join(
            f"t-{i}|b|idle|v6e_2x4|tpu:v6e:4\n" for i in range(2)
        )
        ov_parts = "\n".join(
            [
                fx.partition_line("a", "t-[0-1]", "topo-a"),
                fx.partition_line("b", "t-[0-1]", "topo-b"),
            ]
        )
        ov_topo = _block_section(
            "topo-a", [("a-0", "t-[0-1]")]
        ) + _block_section("topo-b", [("b-0", "t-[0-1]")])
        inv = self.discover(
            fx.FakeTpuSlurm(
                sinfo=ov_sinfo, partitions=ov_parts, topology=ov_topo
            ),
            ["t-0", "t-1"],
        )
        self.assertEqual(list(inv.slices), ["a-0"])
        self.assertEqual(inv.node_partitions, {"t-0": "a", "t-1": "a"})

        down_parts = "\n".join(
            [
                fx.partition_line("a", "t-[0-1]", "topo-a").replace(
                    "State=UP", "State=DOWN"
                ),
                fx.partition_line("b", "t-[0-1]", "topo-b"),
            ]
        )
        inv = self.discover(
            fx.FakeTpuSlurm(
                sinfo=ov_sinfo, partitions=down_parts, topology=ov_topo
            ),
            ["t-0", "t-1"],
        )
        self.assertEqual(list(inv.slices), ["b-0"])
        self.assertEqual(inv.node_partitions, {"t-0": "b", "t-1": "b"})

        inv = self.discover(
            fx.FakeTpuSlurm(
                sinfo="t-2|a|idle|v6e_2x4|tpu:v6e:4\nt-10|a|idle|v6e_2x4|tpu:v6e:4\n",
                partitions=fx.partition_line("a", "t-[2,10]", fx.TPU_BLOCKS),
                topology=fx.topoconf([("s-0", "t-[2,10]")], []),
            ),
            ["t-2", "t-10"],
        )
        self.assertEqual(inv.slices["s-0"].nodes, ("t-2", "t-10"))

    def test_generated_slice_names_do_not_overwrite_other_slices(self):
        blocks = [
            ("s", "n0"),
            ("s", "a-n1"),
            ("s-n0", "n2"),
            ("s-a", "n1"),
            ("s-a", "n3"),
        ]
        fake = fx.FakeTpuSlurm(
            sinfo="".join(
                f"{node}|tpu|idle|v6e_2x2|tpu:v6e:4\n" for _, node in blocks
            ),
            partitions=fx.partition_line("tpu", "n[0-3],a-n1", fx.TPU_BLOCKS),
            topology=fx.topoconf(blocks, []),
        )
        inv = self.discover(fake, fake.all_nodes)
        self.assertEqual(inv.slices["s-n0"].nodes, ("n2",))
        self.assertCountEqual(
            [n for s in inv.slices.values() for n in s.nodes], fake.all_nodes
        )
        self.assertCountEqual(inv.node_partitions, fake.all_nodes)

    def test_partition_selection_cluster_default_and_filtering(self):
        inv = self.discover(fx.FakeTpuSlurm(), ["v6e-v6enodeset-0"])
        self.assertEqual(
            inv.node_partitions,
            {"v6e-v6enodeset-0": "v6e", "v6e-v6enodeset-1": "v6e"},
        )
        down_default = fx.V6E_PARTITIONS.replace("State=UP", "State=DOWN", 1)
        inv = self.discover(
            fx.FakeTpuSlurm(partitions=down_default), V6E_2X4_NODES
        )
        self.assertEqual(inv.slices["v6enodeset-0"].partition, "v6e-all")
        inv = self.discover(
            fx.FakeTpuSlurm(), fx.V6E_STATIC_NODES, allowed=["v6e-all"]
        )
        self.assertEqual(
            {s.partition for s in inv.slices.values()}, {"v6e-all"}
        )
        inv = self.discover(
            fx.FakeTpuSlurm(), ["v6e-v6esmall-0"], allowed=["debug"]
        )
        self.assertEqual(
            inv.skip_reasons["v6e-v6esmall-0"],
            "in none of the partitions requested with --partitions",
        )
        parts = "\n".join(
            [
                fx.partition_line(
                    "v6e", "v6e-v6enodeset-[0-3]", fx.TPU_BLOCKS, True
                ),
                fx.partition_line("v6e-all", "v6e-v6enodeset-[0-3]", fx.TREE),
            ]
        )
        inv = self.discover(
            fx.FakeTpuSlurm(partitions=parts),
            ["v6e-v6enodeset-0"],
            allowed=["v6e-all"],
        )
        self.assertEqual(inv.slices, {})
        self.assertIn(
            "were not requested with --partitions",
            inv.skip_reasons["v6e-v6enodeset-0"],
        )
        self.assertEqual(inv.node_partitions, {})

        inv = self.discover(
            fx.FakeTpuSlurm(
                topology=_block_section(
                    "tpu-slices",
                    [("slice-a", "v6e-v6enodeset-[0-1]")],
                    cluster_default=True,
                ),
                partitions=fx.partition_line("v6e", "v6e-v6enodeset-[0-3]"),
            ),
            ["v6e-v6enodeset-0", "v6e-v6enodeset-1"],
        )
        self.assertEqual(
            (inv.slices["slice-a"].topology, inv.slices["slice-a"].partition),
            ("2x4", "v6e"),
        )
        inv = self.discover(
            fx.FakeTpuSlurm(
                sinfo=fx.V6E_SINFO.replace("|v6e_2x4|", "|v6e_2X4|")
            ),
            V6E_2X4_NODES,
        )
        self.assertEqual(inv.slices["v6enodeset-0"].topology, "2x4")

        bad_parts = "\n".join(
            [
                fx.partition_line(
                    "v6e", "v6e-v6enodeset-[0-3]", fx.TPU_BLOCKS, True
                ),
                fx.partition_line("v6e-all", "v6e-v6enodeset-[0-3]", "typo"),
            ]
        )
        inv = self.discover(
            fx.FakeTpuSlurm(partitions=bad_parts),
            V6E_2X4_NODES,
            allowed=["v6e"],
        )
        self.assertEqual(inv.slices["v6enodeset-0"].partition, "v6e")

        with self.assertRaisesRegex(
            ex.ChsSchedulerException,
            r"does not list the topology of partition\(s\) v6e "
            r"\(Topology=tpu-block-topo\)",
        ):
            self.discover(
                fx.FakeTpuSlurm(topology="- topology: other\n  tree: {}\n"),
                ["v6e-v6enodeset-0"],
            )

    def test_skipped_static_nodes_and_dynamic_skips(self):
        inv = self.discover(fx.FakeTpuSlurm(), ["v6e-v6edyn-0"])
        self.assertEqual(inv.slices, {})
        self.assertNotIn("v6e-v6edyn-0", inv.node_partitions)
        self.assertIn("tpu_dynamic", inv.skip_reasons["v6e-v6edyn-0"])

        gpu_dyn = slurm_tpu.parse_sinfo_nodes(
            "g-0|mix|idle|(null)|gpu:8\nd-0|mix|idle~|tpu_dynamic|tpu:v6e:4\n"
        )
        inv = slurm_tpu.build_inventory(gpu_dyn, ["d-0"], {}, [])
        self.assertNotIn("--layout to boot a slice", inv.skip_reasons["d-0"])
        self.assertIn("accelerator nodes", inv.skip_reasons["d-0"])

        inv = self.discover(
            fx.FakeTpuSlurm(
                sinfo=fx.V6E_SINFO
                + "v6e-extra-0|v6e-dyn|idle|v6e_2x2|tpu:v6e:4\n"
            ),
            ["v6e-extra-0"],
        )
        self.assertEqual(
            inv.skip_reasons["v6e-extra-0"],
            "not in any block of the block topology of its partitions",
        )
        self.assertEqual(inv.node_partitions, {})

        inv = self.discover(
            fx.FakeTpuSlurm(
                sinfo="t-0|a|idle|v6e_2x4|tpu:v6e:4\nt-1|b|idle|v6e_2x4|tpu:v6e:4\n",
                partitions="\n".join(
                    [
                        fx.partition_line("a", "t-0", fx.TPU_BLOCKS),
                        fx.partition_line("b", "t-1", fx.TPU_BLOCKS),
                    ]
                ),
                topology=fx.topoconf([("s-0", "t-[0-1]")], []),
            ),
            ["t-0", "t-1"],
        )
        self.assertEqual(inv.slices, {})
        self.assertEqual(
            inv.skip_reasons["t-0"],
            "no partition with topology tpu-block-topo holds every node of "
            "block 's-0'",
        )
        self.assertEqual(inv.node_partitions, {})

        bad_blocks = [
            (
                "missing shape",
                fx.FakeTpuSlurm(
                    sinfo=fx.V6E_SINFO.replace("|v6e_2x4|", "|(null)|")
                ),
                "slice shape unknown: static TPU nodes need the "
                "<type>_<topology> node feature",
            ),
            (
                "size mismatch",
                fx.FakeTpuSlurm(
                    topology=fx.topoconf(
                        [("v6enodeset-0", "v6e-v6enodeset-[0-2]")], []
                    )
                ),
                "block 'v6enodeset-0' has 3 node(s), but topology 2x4 with "
                "4 chips per node needs 2",
            ),
            (
                "mixed shapes",
                fx.FakeTpuSlurm(
                    topology=fx.topoconf(
                        [("mixed-0", "v6e-v6enodeset-0,v6e-v6esmall-0")], []
                    )
                ),
                "nodes of block 'mixed-0' differ in TPU type, chips or "
                "<type>_<topology> feature",
            ),
            (
                "unknown node",
                fx.FakeTpuSlurm(
                    topology=fx.topoconf(
                        [("v6enodeset-0", "v6e-v6enodeset-[0-1],ghost-0")], []
                    )
                ),
                "block 'v6enodeset-0' lists nodes that sinfo does not know: "
                "ghost-0",
            ),
            (
                "non-tpu node",
                fx.FakeTpuSlurm(
                    topology=fx.topoconf(
                        [
                            (
                                "v6enodeset-0",
                                "v6e-v6enodeset-0,v6e-debugnodeset-0",
                            )
                        ],
                        [],
                    )
                ),
                "block 'v6enodeset-0' has nodes without TPU GRES: "
                "v6e-debugnodeset-0",
            ),
            (
                "untyped gres",
                fx.FakeTpuSlurm(
                    sinfo=fx.V6E_SINFO.replace("tpu:v6e:4", "tpu:4")
                ),
                "block 'v6enodeset-0' has nodes with untyped TPU GRES "
                "(expected tpu:<type>:<chips>): "
                "v6e-v6enodeset-0, v6e-v6enodeset-1",
            ),
        ]
        for label, fake, reason in bad_blocks:
            with self.subTest(label):
                inv = self.discover(fake, ["v6e-v6enodeset-0"])
                self.assertEqual(inv.slices, {})
                self.assertEqual(inv.skip_reasons["v6e-v6enodeset-0"], reason)
                self.assertEqual(inv.node_partitions, {})


class SlurmTpuSchedulerTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(logging.disable, logging.root.manager.disable)
        logging.disable(logging.CRITICAL)
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.config_dir = os.path.join(self.tmp, "configs")
        os.makedirs(self.config_dir)

    def scheduler(self, fake, **kwargs):
        scheduler = SlurmScheduler(**kwargs)
        self.enterContext(
            patch.object(scheduler, "_run_slurm_cmd", side_effect=fake)
        )
        return scheduler

    def written_inventory(self, scheduler, machine_type="ct6e-standard-4t"):
        """Writes the workspace config and returns chs_inventory.json."""
        with (
            patch.object(scheduler, "_ensure_enroot_directories"),
            patch.object(scheduler, "get_topology", return_value={}),
            patch.object(scheduler, "_run_srun") as srun,
            patch("chs.image.get_version", return_value="0.6.0"),
        ):
            scheduler.write_ramble_config(
                self.config_dir, [{"name": "tpu-info"}], machine_type
            )
        srun.assert_not_called()
        with open(os.path.join(self.config_dir, "chs_inventory.json")) as f:
            return json.load(f)

    def test_static_slice_lost_before_first_poll_preserves_finished_test(self):
        scheduler = self.scheduler(fx.FakeTpuSlurm())
        inventory = self.written_inventory(scheduler)
        name, spec = next(iter(inventory["tpu_slice_jobs"].items()))
        slices_dir = Path(self.tmp, "slices")
        slices_dir.mkdir(parents=True)
        (slices_dir / f"{name}.started").touch()
        spec.update(job_id="301", dir=str(slices_dir))
        testkit_context.write_inventory(self.config_dir, inventory)
        done = Path(self.tmp, "experiments", "app", "w", "done")
        done.mkdir(parents=True)
        (done / ".chs_exit").write_text("1\n")
        scheduler._run_slurm_cmd.side_effect = [
            subprocess.CompletedProcess([], 0, "JobState=NODE_FAIL", ""),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, "301|NODE_FAIL", ""),
        ]
        states = scheduler.poll_jobs(["301:app/w/done", "301:app/w/next"])
        self.assertEqual(states["301:app/w/done"].status, "COMPLETED")
        self.assertEqual(states["301:app/w/next"].reason, "SLICE_LOST")

    def test_cluster_wide_run_skips_and_logging(self):
        scheduler = self.scheduler(fx.FakeTpuSlurm())
        logging.disable(logging.NOTSET)
        with self.assertLogs("chs.schedulers.slurm", level="WARNING") as logs:
            self.assertEqual(scheduler.resolve_raw_nodes(), fx.V6E_STATIC_NODES)
        reasons = scheduler.node_skip_reasons
        self.assertEqual(
            sorted(reasons),
            [
                "v6e-debugnodeset-0",
                "v6e-debugnodeset-1",
                "v6e-v6edyn-0",
                "v6e-v6edyn-1",
            ],
        )
        self.assertEqual(
            reasons["v6e-debugnodeset-0"], "not a TPU node (no GRES)"
        )
        self.assertIn("tpu_dynamic", reasons["v6e-v6edyn-0"])
        self.assertIn(
            "Skipping 2 node(s), not a TPU node (no GRES): "
            "v6e-debugnodeset-0, v6e-debugnodeset-1",
            [r.getMessage() for r in logs.records],
        )

        extra_sinfo = fx.V6E_SINFO + "".join(
            f"cpu-{i}|debug|idle|(null)|(null)\n" for i in range(15)
        )
        long_sched = self.scheduler(fx.FakeTpuSlurm(sinfo=extra_sinfo))
        with self.assertLogs("chs.schedulers.slurm", level="WARNING") as logs:
            long_sched.resolve_raw_nodes()
        (line,) = [m for m in logs.output if "no GRES" in m]
        self.assertTrue(line.endswith("and 7 others"), line)

        s = self.scheduler(
            fx.FakeTpuSlurm(), nodes="v6e-v6enodeset-0,typo-node"
        )
        self.assertEqual(s.resolve_raw_nodes(), ["v6e-v6enodeset-0"])
        self.assertEqual(s.node_skip_reasons, {"typo-node": "not a Slurm node"})

        s = self.scheduler(fx.FakeTpuSlurm(), partitions="v6e-all")
        self.assertEqual(s.resolve_raw_nodes(), fx.V6E_STATIC_NODES)
        self.assertEqual(
            {sl.partition for sl in s._tpu_inventory.slices.values()},
            {"v6e-all"},
        )

        s = self.scheduler(
            fx.FakeTpuSlurm(),
            nodes="v6e-v6enodeset-0,v6e-v6enodeset-1,v6e-v6enodeset-0",
        )
        self.assertEqual(
            s.resolve_raw_nodes(), ["v6e-v6enodeset-0", "v6e-v6enodeset-1"]
        )

    def test_unavailable_node_is_skipped_before_machine_type_lookup(self):
        for state in ("drain", "resv", "idle-"):
            sinfo = fx.V6E_SINFO.replace(
                "v6e-v6enodeset-1|v6e*|idle", f"v6e-v6enodeset-1|v6e*|{state}"
            )
            scheduler = self.scheduler(
                fx.FakeTpuSlurm(sinfo=sinfo), partitions="v6e"
            )
            with self.subTest(state):
                self.assertEqual(
                    scheduler.resolve_raw_nodes(),
                    [
                        "v6e-v6enodeset-0",
                        "v6e-v6enodeset-2",
                        "v6e-v6enodeset-3",
                    ],
                )
                self.assertEqual(
                    scheduler.node_skip_reasons["v6e-v6enodeset-1"],
                    f"node state is '{state}', not available for jobs",
                )

    def test_slurm_config_caching_and_errors(self):
        config = slurm._parse_slurm_config(fx.SLURM_CONFIG_TPU)
        self.assertEqual(config["JobSubmitPlugins"], "tpu")
        self.assertEqual(config["GresTypes"], "gpu,tpu")
        fake = fx.FakeTpuSlurm()
        scheduler = self.scheduler(fake, partitions="v6e")
        self.assertEqual(scheduler.get_nodes_under_test(), V6E_2X4_NODES)
        self.assertEqual(scheduler.get_cluster_name(), "v6e")
        self.assertEqual(len(fake.commands("scontrol", "show", "config")), 1)
        self.assertEqual(len(fake.commands("scontrol", "show", "partition")), 1)

        def failing_topoconf(cmd, check=False, timeout=None):
            if cmd[:3] == ["scontrol", "show", "topoconf"]:
                raise subprocess.CalledProcessError(
                    1, cmd, stderr="invalid entity"
                )
            return fake(cmd, check, timeout)

        drain_sinfo = fx.V6E_SINFO.replace(
            "v6e-v6enodeset-0|v6e*|idle", "v6e-v6enodeset-0|v6e*|drain", 1
        )
        err_cases = [
            (
                "layout on gpu only",
                self.scheduler(
                    fx.FakeTpuSlurm(sinfo=fx.GPU_SINFO), layout="tpu7x=2x2x2"
                ),
                ex.ChsValidationError,
                r"^--layout applies to TPU slices, and the targeted nodes "
                r"have no TPUs\.$",
            ),
            (
                "missing tpu plugin",
                self.scheduler(
                    fx.FakeTpuSlurm(config=fx.SLURM_CONFIG_NO_TPU_PLUGIN)
                ),
                ex.ChsSchedulerException,
                "do not include 'tpu'",
            ),
            (
                "failing topoconf",
                self.scheduler(failing_topoconf),
                ex.ChsSchedulerException,
                "Failed to discover the TPU slices of the Slurm cluster",
            ),
            (
                "no testable tpu nodes",
                self.scheduler(
                    fx.FakeTpuSlurm(sinfo=drain_sinfo),
                    nodes="v6e-v6enodeset-0,v6e-debugnodeset-0",
                ),
                ex.NoNodesProvidedException,
                r"No targeted TPU node can be tested. Skipped "
                r"v6e-v6enodeset-0: node state is 'drain', not available for "
                r"jobs; v6e-debugnodeset-0: not a TPU node \(no GRES\)$",
            ),
        ]
        for label, sched, exc_type, pattern in err_cases:
            with self.subTest(label), self.assertRaisesRegex(exc_type, pattern):
                sched.resolve_raw_nodes()

        s = self.scheduler(fx.FakeTpuSlurm(), layout="v6e=2x4")
        with (
            patch.object(
                slurm_tpu, "list_nodes", side_effect=OSError("sinfo missing")
            ),
            self.assertRaisesRegex(
                ex.ChsSchedulerException, "validate --layout"
            ),
        ):
            s.resolve_raw_nodes()

        s = SlurmScheduler(nodes="n1,n2")
        logging.disable(logging.NOTSET)
        with (
            patch.object(
                s,
                "_run_slurm_cmd",
                side_effect=subprocess.CalledProcessError(1, "sinfo"),
            ),
            self.assertLogs("chs.schedulers.slurm", level="WARNING") as logs,
        ):
            self.assertEqual(s.resolve_raw_nodes(), ["n1", "n2"])
        self.assertIn("TPU nodes are not detected", logs.output[0])

    def test_gpu_and_mixed_clusters(self):
        fake = fx.FakeTpuSlurm(sinfo=fx.GPU_SINFO)
        s = self.scheduler(fake)
        self.assertEqual(
            s.resolve_raw_nodes(), ["a3u-a3unodeset-0", "a3u-a3unodeset-1"]
        )
        self.assertEqual(s.node_skip_reasons, {})
        self.assertEqual(fake.commands("scontrol"), [])
        self.assertIsNone(s.get_tpu_slice_summary(fake.all_nodes))

        mixed = fx.V6E_SINFO + fx.GPU_SINFO.replace("a3u*", "v6e-all")
        s = self.scheduler(fx.FakeTpuSlurm(sinfo=mixed))
        self.assertIn("a3u-a3unodeset-0", s.resolve_raw_nodes())
        self.assertNotIn("a3u-a3unodeset-0", s.node_skip_reasons)

        s = self.scheduler(
            fx.FakeTpuSlurm(sinfo=fx.V6E_SINFO + fx.GPU_SINFO), layout="v6e=2x4"
        )
        with self.assertRaisesRegex(
            ex.ChsValidationError,
            r"Dynamic TPU partition\(s\) v6e-dyn require --partitions/--nodes",
        ):
            s.resolve_raw_nodes()

        dyn_fake = fx.FakeTpuSlurm(
            sinfo=fx.GPU_SINFO + "d-0|tpu-dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n",
            partitions="PartitionName=tpu-dyn Topology=missing-topo State=UP\n",
            topology="not valid yaml: [\n",
        )
        s = self.scheduler(dyn_fake)
        self.assertEqual(
            s.resolve_raw_nodes(), ["a3u-a3unodeset-0", "a3u-a3unodeset-1"]
        )
        self.assertIn("tpu-dyn", s.node_skip_reasons["d-0"])
        self.assertIsNone(s._tpu_inventory)
        self.assertEqual(dyn_fake.commands("scontrol", "show", "topoconf"), [])
        self.assertEqual(dyn_fake.commands("scontrol", "show", "partition"), [])

    def test_incomplete_and_unshaped_static_slices_are_skipped(self):
        idle = [n for n in fx.V6E_STATIC_NODES if n != "v6e-v6enodeset-3"]
        for require_whole in (False, True):
            with self.subTest(require_whole=require_whole):
                s = self.scheduler(fx.FakeTpuSlurm(idle=idle), partitions="v6e")
                s.require_whole_slices = require_whole
                logging.disable(logging.NOTSET)
                with self.assertLogs(
                    "chs.schedulers.slurm", level="WARNING"
                ) as logs:
                    nodes = s.get_nodes_under_test()
                self.assertEqual(
                    nodes, ["v6e-v6enodeset-0", "v6e-v6enodeset-1"]
                )
                self.assertEqual(
                    s.node_skip_reasons["v6e-v6enodeset-2"],
                    "TPU slice 'v6enodeset-1' is incomplete (v6e-v6enodeset-3 "
                    "not under test: busy, unavailable or not targeted); "
                    "static TPU jobs require the full slice",
                )
                self.assertIn(
                    "TPU slice 'v6enodeset-1' is incomplete", logs.output[-1]
                )
        inv = self.written_inventory(s)
        self.assertEqual(inv["tpu_slices"], {"v6enodeset-0": nodes})
        self.assertEqual(s.get_tpu_slice_summary(nodes).topologies, {"2x4": 1})

        no_shape = fx.V6E_SINFO.replace("|v6e_2x4|", "|(null)|")
        s = self.scheduler(fx.FakeTpuSlurm(sinfo=no_shape), partitions="v6e")
        with self.assertRaisesRegex(
            ex.NoNodesProvidedException, "slice shape unknown"
        ):
            s.get_nodes_under_test()

    def test_write_ramble_config_persists_slices_and_gpu_keeps_network(self):
        fake = fx.FakeTpuSlurm(
            sinfo=fx.TPU7X_SINFO,
            partitions=fx.TPU7X_PARTITIONS,
            topology=fx.TPU7X_TOPOCONF,
        )
        inv = self.written_inventory(self.scheduler(fake), "tpu7x-standard-4t")
        with open(os.path.join(self.config_dir, "ramble.yaml")) as f:
            variables = yaml.safe_load(f)["ramble"]["variables"]
        self.assertEqual(
            (variables["nodes"], variables["tcp_interfaces"]), ([], "")
        )
        self.assertEqual(
            variables["chs_container_uri"],
            "docker://us-docker.pkg.dev#gce-ai-infra/chs/chs:0.6.0",
        )
        self.assertEqual(variables["chs_container_name"], "chs:0.6.0")
        self.assertEqual(
            inv,
            {
                "nodes": [f"tpu7x-tpunodeset-{i}" for i in range(4)],
                "tpu_slices": {
                    "tpunodeset-0": [
                        "tpu7x-tpunodeset-0",
                        "tpu7x-tpunodeset-1",
                    ],
                    "tpunodeset-1": [
                        "tpu7x-tpunodeset-2",
                        "tpu7x-tpunodeset-3",
                    ],
                },
                "tpu_slice_topologies": {
                    "tpunodeset-0": "2x2x2",
                    "tpunodeset-1": "2x2x2",
                },
                "tpu_slice_jobs": {
                    f"tpunodeset-{i}": {
                        "is_dynamic": False,
                        "job_id": "",
                        "dir": "",
                        "partition": "tpu",
                        "layout": "tpu7x=2x2x2",
                        "nodes": [
                            f"tpu7x-tpunodeset-{2 * i}",
                            f"tpu7x-tpunodeset-{2 * i + 1}",
                        ],
                        "boot_budget": 300,
                    }
                    for i in range(2)
                },
            },
        )
        self.assertTrue(set(inv).issubset(testkit_context.INVENTORY_KEYS))

        gpu_sched = self.scheduler(fx.FakeTpuSlurm(sinfo=fx.GPU_SINFO))
        with (
            patch.object(gpu_sched, "_ensure_enroot_directories"),
            patch.object(gpu_sched, "get_topology", return_value={}),
            patch.object(
                gpu_sched,
                "_discover_network_interfaces",
                return_value=["enp0s1"],
            ),
        ):
            gpu_sched.write_ramble_config(
                self.config_dir, [{"name": "nccl-cluster"}], "a3-ultragpu-8g"
            )
        with open(os.path.join(self.config_dir, "ramble.yaml")) as f:
            variables = yaml.safe_load(f)["ramble"]["variables"]
        self.assertEqual(
            (variables["tcp_interfaces"], variables["nodes"]), ("enp0s1", [])
        )
        self.assertNotIn("chs_container_uri", variables)
        self.assertNotIn("ENROOT_TEMP_PATH", gpu_sched.get_extra_env())
        with open(os.path.join(self.config_dir, "chs_inventory.json")) as f:
            self.assertEqual(
                json.load(f),
                {"nodes": ["a3u-a3unodeset-0", "a3u-a3unodeset-1"]},
            )

    def test_tpu_enroot_temp_directory_and_overrides(self):
        default = os.path.join(self.tmp, str(os.getuid()), "tmp")
        mine = os.path.join(self.tmp, "mine")
        for override, expected in (
            (None, default),
            ("", default),
            (mine, mine),
            (os.path.relpath(mine), mine),
        ):
            with (
                self.subTest(override=override),
                patch.dict(
                    os.environ, ENROOT_BASE=os.path.join(self.tmp, "enroot")
                ),
                patch("tempfile.gettempdir", return_value=self.tmp),
                patch("chs.image.get_version", return_value="0.6.0"),
            ):
                for key in (
                    "ENROOT_RUNTIME_PATH",
                    "ENROOT_CACHE_PATH",
                    "ENROOT_TEMP_PATH",
                ):
                    os.environ.pop(key, None)
                if override is not None:
                    os.environ["ENROOT_TEMP_PATH"] = override
                scheduler = self.scheduler(fx.FakeTpuSlurm())
                with patch.object(scheduler, "get_topology", return_value={}):
                    scheduler.write_ramble_config(
                        self.config_dir,
                        [{"name": "tpu-info"}],
                        "ct6e-standard-4t",
                    )
                self.assertEqual(
                    scheduler.get_extra_env()["ENROOT_TEMP_PATH"], expected
                )
                self.assertTrue(os.path.isdir(expected))

    def test_slice_summary_busy_skip_reasons_and_edge_helpers(self):
        s = self.scheduler(fx.FakeTpuSlurm())
        s.resolve_raw_nodes()
        discovery_skips = dict(s.node_skip_reasons)
        nodes = s.get_nodes_under_test()
        self.assertIn("v6e-v6edyn-0", discovery_skips)
        self.assertEqual(s.get_skipped_resources()["nodes"], discovery_skips)
        self.assertEqual(
            s.get_tpu_slice_summary(nodes),
            TpuSliceSummary(
                slice_type="static",
                topologies={"2x2": 2, "2x4": 2},
                nodepool_count=None,
            ),
        )
        self.assertIsNone(s.get_tpu_slice_summary(["v6e-debugnodeset-0"]))

        fake = fx.FakeTpuSlurm(
            idle=[f"v6e-v6enodeset-{i}" for i in range(1, 4)]
        )
        s = self.scheduler(fake, partitions="v6e")
        with patch.object(
            s,
            "find_runs_targeting_nodes",
            return_value={"other-run": ["v6e-v6enodeset-1"]},
        ):
            s.resolve_raw_nodes()
            self.assertEqual(
                s.get_nodes_under_test(),
                ["v6e-v6enodeset-2", "v6e-v6enodeset-3"],
            )
        self.assertEqual(
            s.node_skip_reasons["v6e-v6enodeset-0"],
            "Node is not idle (currently executing workloads or unavailable).",
        )
        self.assertEqual(
            s.node_skip_reasons["v6e-v6enodeset-1"],
            "Targeted by CHS run 'other-run'.",
        )

        nodes_map = {
            "d-0": slurm_tpu.SlurmNode(
                "d-0", (), "idle~", ("tpu_dynamic",), ("tpu:v6e:4",)
            )
        }
        self.assertIn(
            "feature tpu_dynamic",
            slurm_tpu.build_inventory(nodes_map, ["d-0"], {}, []).skip_reasons[
                "d-0"
            ],
        )


if __name__ == "__main__":
    unittest.main()
