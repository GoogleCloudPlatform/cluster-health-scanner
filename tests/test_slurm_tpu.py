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

import unittest

from chs import exceptions as ex
from chs.schedulers import slurm_tpu
from tests import slurm_tpu_fixtures as fx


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


if __name__ == "__main__":
    unittest.main()
