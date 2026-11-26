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

import logging
import subprocess
import unittest
from unittest.mock import patch

from chs import exceptions as ex
from chs.schedulers import slurm_dynamic as dyn
from chs.schedulers import slurm_tpu
from chs.schedulers.slurm import SlurmScheduler
from tests import slurm_tpu_fixtures as fx

CHSTPU7X_SINFO = (
    "chstpu7x-tpudynnodeset-0|tpu-dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n"
    "chstpu7x-tpudynnodeset-1|tpu-dyn|idle~|tpu_dynamic|tpu:tpu7x:4\n"
    "chstpu7x-tpunodeset-0|tpu*|idle|tpu7x_2x2x2|tpu:tpu7x:4\n"
    "chstpu7x-tpunodeset-1|tpu*|idle|tpu7x_2x2x2|tpu:tpu7x:4\n"
    "chstpu7x-tpunodeset-2|tpu*|idle|tpu7x_2x2x2|tpu:tpu7x:4\n"
    "chstpu7x-tpunodeset-3|tpu*|idle|tpu7x_2x2x2|tpu:tpu7x:4\n"
)
_DYNAMIC_SINFO = "".join(
    line + "\n" for line in CHSTPU7X_SINFO.splitlines() if "tpudyn" in line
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
CHSTPU7X_TOPOCONF = fx.topoconf(
    [
        ("tpunodeset-0", "chstpu7x-tpunodeset-[0-1]"),
        ("tpunodeset-1", "chstpu7x-tpunodeset-[2-3]"),
    ],
    [
        (
            "slurm-root-1",
            "chstpu7x-tpudynnodeset-[0-1],chstpu7x-tpunodeset-[0-3]",
        )
    ],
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


class FakeDynamicSlurm(fx.FakeTpuSlurm):
    """A fake TPU cluster defaulting to the chstpu7x fixture."""

    def __init__(self, **kwargs):
        kwargs.setdefault("sinfo", CHSTPU7X_SINFO)
        kwargs.setdefault("partitions", CHSTPU7X_PARTITIONS)
        kwargs.setdefault("topology", CHSTPU7X_TOPOCONF)
        super().__init__(**kwargs)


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
        self.assertEqual(found["tpu-dyn"].boot_budget, 2100)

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
            "g-0|good|idle~|tpu_dynamic|tpu:v6e:4\n"
        )
        nodes = slurm_tpu.parse_sinfo_nodes(sinfo)
        with self.assertRaisesRegex(ex.ChsValidationError, "mixes TPU GRES"):
            dyn.find_dynamic_partitions(nodes, {})
        self.assertEqual(
            list(
                dyn.find_dynamic_partitions(nodes, {}, only_partitions=["good"])
            ),
            ["good"],
        )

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


def _layout(value, tpu_type="tpu7x"):
    return dyn.parse_layout(value, tpu_type, 4, "partition tpu-dyn")


def _dyn_sinfo(part, *names, state="idle~", gres="tpu:tpu7x:4"):
    return "".join(f"{n}|{part}|{state}|tpu_dynamic|{gres}\n" for n in names)


def _dyn_part(name, nodesets, nodes=""):
    extra = f" Nodes={nodes}" if nodes else ""
    return (
        f"PartitionName={name} Default=NO NodeSets={nodesets}{extra} "
        "Topology=topology/tree State=UP\n"
    )


_STATIC_SINFO = "".join(
    line + "\n" for line in CHSTPU7X_SINFO.splitlines() if "tpudyn" not in line
)


class LayoutTest(unittest.TestCase):
    def test_parses_type_equals_shape(self):
        self.assertEqual(_layout("tpu7x=2x2x4"), "2x2x4")
        self.assertEqual(_layout("TPU7X=2X2X1"), "2x2x1")
        self.assertEqual(_layout("v6e=4x8", "v6e"), "4x8")

    def test_rejects_bad_layouts(self):
        invalid = "not a valid tpu7x slice"
        fmt = "expected <type>=<shape>"
        cases = {
            "2x2x2": fmt,
            "=2x2x2": fmt,
            "tpu7x=": fmt,
            "tpu7x=2x2x3": invalid,
            "tpu7x=2x2": invalid,
            "tpu7x=02x02x02": invalid,
            "tpu7x=big": invalid,
            "v6e=2x2": "v6e doesn't match partition tpu-dyn",
            "tpu7x=2x2x2,tpu7x=2x2x2": "accepts one slice shape",
        }
        for value, message in cases.items():
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ex.ChsValidationError, message),
            ):
                _layout(value)
        for bad in ("v6e=6x6", "v6e=02x04"):
            with (
                self.subTest(bad=bad),
                self.assertRaises(ex.ChsValidationError),
            ):
                _layout(bad, "v6e")
        with self.assertRaisesRegex(
            ex.ChsValidationError, "not a valid v5p slice"
        ):
            _layout("v5p=2x2x1", "v5p")

    def test_slice_validity_and_helpers(self):
        for shape in (
            "2x2x1",
            "2x2x2",
            "2x2x4",
            "2x4x4",
            "4x4x4",
            "4x4x8",
            "4x8x8",
            "4x8x12",
            "8x8x8",
        ):
            self.assertTrue(dyn.is_valid_slice(shape, "tpu7x", 4), shape)
        for shape in (
            "2x2",
            "2x2x3",
            "2x4x2",
            "1x2x2",
            "4x4x6",
            "8x4x4",
            "big",
            "04x04x04",
        ):
            self.assertFalse(dyn.is_valid_slice(shape, "tpu7x", 4), shape)
        for shape in ("2x2", "2x4", "4x4", "4x8", "8x8", "8x16", "16x16"):
            self.assertTrue(dyn.is_valid_slice(shape, "v6e", 4), shape)
        for shape in ("2x2x2", "1x1", "2x8", "4x2", "16x32", "6x6", "10x10"):
            self.assertFalse(dyn.is_valid_slice(shape, "v6e", 4), shape)
        self.assertEqual(dyn.topology_nodes("2x2x1", 4), 1)
        self.assertEqual(dyn.topology_nodes("4x4x4", 4), 16)
        self.assertEqual(dyn.topology_nodes("2x4", 4), 2)
        with self.assertRaisesRegex(ex.ChsValidationError, "not a multiple"):
            dyn.topology_nodes("1x1x2", 4)


class PlanLayoutTest(unittest.TestCase):
    def test_plan_layout_packing_and_nodeset_boundaries(self):
        part = _partition(_nodeset("a", 8, usable=7))
        self.assertEqual(
            [p.nodes for p in dyn.plan_layout(part, "2x2x2")],
            [("a-0", "a-1"), ("a-2", "a-3"), ("a-4", "a-5")],
        )
        self.assertEqual(len(dyn.plan_layout(part, "2x2x1")), 7)

        multi = _partition(_nodeset("a", 2), _nodeset("b", 4))
        self.assertEqual(
            [p.nodes for p in dyn.plan_layout(multi, "2x2x2")],
            [
                ("a-0", "a-1"),
                ("b-0", "b-1"),
                ("b-2", "b-3"),
            ],
        )
        self.assertEqual(
            [p.nodes for p in dyn.plan_layout(multi, "2x2x4")],
            [("b-0", "b-1", "b-2", "b-3")],
        )

        targeted = _partition(_nodeset("a", 4), _nodeset("b", 4))
        self.assertEqual(
            [
                p.nodes
                for p in dyn.plan_layout(
                    targeted, "2x2x1", {"a-1", "b-0", "b-2", "x-9"}
                )
            ],
            [("a-1",), ("b-0",), ("b-2",)],
        )
        self.assertEqual(
            [
                p.nodes
                for p in dyn.plan_layout(
                    targeted, "2x2x2", {"b-0", "b-1", "b-2"}
                )
            ],
            [("b-0", "b-1")],
        )

    def test_no_slice_fits(self):
        three = _partition(_nodeset("a", 3), _nodeset("b", 3))
        with self.assertRaisesRegex(
            ex.NoNodesProvidedException,
            r"no nodeset with 4 idle nodes.*a 3/3, b 3/3",
        ):
            dyn.plan_layout(three, "2x2x4")
        with self.assertRaisesRegex(
            ex.NoNodesProvidedException,
            r"idle/total: b 1/3\)\.$",
        ):
            dyn.plan_layout(three, "2x2x2", {"b-0"})


_DYN0 = "chstpu7x-tpudynnodeset-0"
_DYN1 = "chstpu7x-tpudynnodeset-1"
_DYN_PAIR = [_DYN0, _DYN1]
_STATIC4 = [f"chstpu7x-tpunodeset-{i}" for i in range(4)]


class SchedulerPlanTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(logging.disable, logging.root.manager.disable)
        logging.disable(logging.CRITICAL)
        self.enterContext(
            patch.object(
                SlurmScheduler, "_resolve_project_id", return_value="test-proj"
            )
        )

    def scheduler(self, fake=None, **kwargs):
        fake = fake or FakeDynamicSlurm()
        scheduler = SlurmScheduler(**kwargs)
        self.enterContext(
            patch.object(scheduler, "_run_slurm_cmd", side_effect=fake)
        )
        return scheduler

    def _assert_err(
        self, pattern, fake=None, exc=ex.ChsValidationError, **kwargs
    ):
        s = self.scheduler(fake, **kwargs)
        with self.assertRaisesRegex(exc, pattern):
            s.resolve_raw_nodes()

    def test_dynamic_partition_plans_with_layout(self):
        scheduler = self.scheduler(partitions="tpu-dyn", layout="tpu7x=2x2x2")
        nodes = scheduler.resolve_raw_nodes()
        self.assertEqual(nodes, _DYN_PAIR)
        self.assertEqual(
            [p.layout for p in scheduler._dynamic_plan], ["tpu7x=2x2x2"]
        )
        with patch("chs.utils.gcp.query_gce_instances_info") as gce:
            self.assertEqual(
                scheduler.detect_nodes_hardware(nodes), ["tpu7x-standard-4t"]
            )
        gce.assert_not_called()
        self.assertEqual(scheduler.project_id, "test-proj")
        self.assertEqual(scheduler.detect_nodes_hardware([]), [])
        self.assertEqual(scheduler.get_nodes_under_test(), _DYN_PAIR)
        summary = scheduler.get_tpu_slice_summary(_DYN_PAIR)
        self.assertEqual(
            (summary.slice_type, summary.topologies), ("dynamic", {"2x2x2": 1})
        )
        self.assertFalse(scheduler.supports_tiered_suites())

    def test_preview_counts_powering_down_nodes_and_rounds_up_budget(self):
        fake = FakeDynamicSlurm(
            sinfo=_DYNAMIC_SINFO.replace("idle~", "idle%", 1),
            partitions=CHSTPU7X_PARTITIONS.replace("1200", "1201"),
        )
        scheduler = self.scheduler(
            fake, partitions="tpu-dyn", layout="tpu7x=2x2x2"
        )
        scheduler.resolve_raw_nodes()
        self.assertEqual(
            scheduler.run_preview_lines(),
            [
                "Boots on tpu-dyn: 1 x tpu7x=2x2x2 (2 VMs) on nodeset "
                "tpudynnodeset; up to 36 min",
                "Partition tpu-dyn: 2 of 2 dynamic TPU slots idle",
            ],
        )

    def test_dynamic_targets_require_layout_and_explicit_targeting(self):
        dyn_only = FakeDynamicSlurm(sinfo=_DYNAMIC_SINFO)
        req_layout = "tpu-dyn require --layout=tpu7x=<shape>"
        req_target = "require --partitions/--nodes/--nodelists and --layout"
        for fake, kwargs, pattern in (
            (None, {"partitions": "tpu-dyn"}, req_layout),
            (None, {"nodes": f"{_DYN0},{_DYN1}"}, req_layout),
            (dyn_only, {"layout": "tpu7x=2x2x1"}, req_target),
            (None, {"layout": "tpu7x=2x2x2"}, req_target),
            (dyn_only, {}, req_target),
            (
                FakeDynamicSlurm(
                    sinfo=_DYNAMIC_SINFO + "login-0|cpu|idle|(null)|(null)\n"
                ),
                {},
                req_target,
            ),
        ):
            with self.subTest(kwargs=kwargs, pattern=pattern):
                self._assert_err(pattern, fake=fake, **kwargs)

    def test_non_dynamic_runs_never_boot(self):
        cases = [
            ("plain mixed", CHSTPU7X_SINFO, {}, _STATIC4),
            ("plain static", _STATIC_SINFO, {}, _STATIC4),
            (
                "plain gpu+dyn",
                _DYNAMIC_SINFO + "a3u-0|gpu|idle|(null)|gpu:8\n",
                {},
                ["a3u-0"],
            ),
            ("static part", CHSTPU7X_SINFO, {"partitions": "tpu"}, _STATIC4),
            (
                "named static",
                CHSTPU7X_SINFO,
                {"nodes": f"{_STATIC4[0]},{_STATIC4[1]}"},
                _STATIC4[:2],
            ),
            (
                "mixed part",
                CHSTPU7X_SINFO.replace("|tpu-dyn|", "|tpu*|"),
                {"partitions": "tpu"},
                _STATIC4,
            ),
        ]
        for label, sinfo, kwargs, expected in cases:
            with self.subTest(label):
                s = self.scheduler(FakeDynamicSlurm(sinfo=sinfo), **kwargs)
                self.assertEqual(s.resolve_raw_nodes(), expected)
                self.assertEqual(s._dynamic_plan, [])
                self.assertEqual(s.run_preview_lines(), [])
                self.assertTrue(s.supports_tiered_suites())
                if label == "plain mixed":
                    self.assertIn("tpu_dynamic", s.node_skip_reasons[_DYN0])
                    self.assertIn("tpu-dyn", s.node_skip_reasons[_DYN0])
                if label == "mixed part":
                    self.assertIn(
                        "also have static TPU", s.node_skip_reasons[_DYN0]
                    )

    def test_named_dynamic_nodes_record_unknown_skip_cpu_and_reject_mixed_gpu(
        self,
    ):
        fake = FakeDynamicSlurm(
            sinfo=(
                _DYNAMIC_SINFO
                + "login-0|cpu|idle|(null)|(null)\n"
                + "a3u-0|gpu|idle|(null)|gpu:8\n"
            ),
            partitions=(
                CHSTPU7X_PARTITIONS
                + "PartitionName=cpu Nodes=login-0 State=UP TotalNodes=1\n"
                + "PartitionName=gpu Nodes=a3u-0 State=UP TotalNodes=1\n"
            ),
        )
        s = self.scheduler(
            fake, nodes=f"{_DYN0},{_DYN1},ghost-0,login-0", layout="tpu7x=2x2x2"
        )
        self.assertEqual(s.resolve_raw_nodes(), _DYN_PAIR)
        self.assertEqual(s.node_skip_reasons["ghost-0"], "not a Slurm node")
        self.assertEqual(
            s.node_skip_reasons["login-0"], "not a TPU node (no GRES)"
        )
        self._assert_err(
            rf"--nodes mixes dynamic TPU \({_DYN0}\) with non-dynamic "
            r"\(a3u-0\) nodes; run them separately\.",
            fake=fake,
            nodes=f"a3u-0,{_DYN0}",
            layout="tpu7x=2x2x1",
        )
        self._assert_err(
            r"--partitions mixes non-dynamic \(cpu\) and dynamic TPU "
            r"\(tpu-dyn\) partitions; run them separately\.",
            fake=fake,
            partitions="cpu,tpu-dyn",
            layout="tpu7x=2x2x2",
        )

    def test_multi_nodeset_partition_pins_each_slice(self):
        fake = FakeDynamicSlurm(sinfo=MULTI_SINFO, partitions=MULTI_PARTITIONS)
        s = self.scheduler(fake, partitions="dyn", layout="tpu7x=2x2x2")
        s.resolve_raw_nodes()
        self.assertEqual(
            [(p.layout, p.nodes) for p in s._dynamic_plan],
            [
                ("tpu7x=2x2x2", ("c-dyna-0", "c-dyna-1")),
                ("tpu7x=2x2x2", ("c-dynb-0", "c-dynb-1")),
                ("tpu7x=2x2x2", ("c-dynb-2", "c-dynb-3")),
            ],
        )

    def test_layout_rejected_on_static_targets(self):
        pattern = "--layout is only supported for dynamic TPU partitions"
        pair = f"{_STATIC4[0]},{_STATIC4[1]}"
        static_only = FakeDynamicSlurm(sinfo=_STATIC_SINFO)
        mixed_part = FakeDynamicSlurm(
            sinfo=CHSTPU7X_SINFO.replace("|tpu-dyn|", "|tpu*|")
        )
        for label, fake_i, kwargs in (
            (
                "static partition",
                None,
                {"partitions": "tpu", "layout": "tpu7x=2x2x2"},
            ),
            ("static nodes", None, {"nodes": pair, "layout": "tpu7x=2x2x2"}),
            ("static-only bare layout", static_only, {"layout": "tpu7x=2x2x2"}),
            (
                "mixed partition",
                mixed_part,
                {"partitions": "tpu", "layout": "tpu7x=2x2x2"},
            ),
        ):
            with self.subTest(label):
                self._assert_err(pattern, fake=fake_i, **kwargs)

    def test_multiple_dynamic_partitions_plan_slices_per_partition(self):
        multi = FakeDynamicSlurm(
            sinfo=_DYNAMIC_SINFO + MULTI_SINFO,
            partitions=CHSTPU7X_PARTITIONS + MULTI_PARTITIONS,
        )
        scheduler = self.scheduler(
            multi, partitions="tpu-dyn,dyn", layout="tpu7x=2x2x2"
        )
        nodes = scheduler.resolve_raw_nodes()
        self.assertEqual(
            [(p.name, p.partition, p.layout) for p in scheduler._dynamic_plan],
            [
                ("tpu-dyn-0", "tpu-dyn", "tpu7x=2x2x2"),
                ("dyn-0", "dyn", "tpu7x=2x2x2"),
                ("dyn-1", "dyn", "tpu7x=2x2x2"),
                ("dyn-2", "dyn", "tpu7x=2x2x2"),
            ],
        )
        self.assertEqual(len(nodes), 8)
        self.assertEqual(
            scheduler.detect_nodes_hardware(nodes), ["tpu7x-standard-4t"]
        )

        self.assertEqual(
            scheduler.run_preview_lines(),
            [
                "Boots on tpu-dyn: 1 x tpu7x=2x2x2 (2 VMs) on nodeset "
                "tpudynnodeset; up to 35 min",
                "Partition tpu-dyn: 2 of 2 dynamic TPU slots idle",
                "Boots on dyn: 1 x tpu7x=2x2x2 (2 VMs) on nodeset dyna; "
                "2 x tpu7x=2x2x2 (2 VMs) on nodeset dynb; up to 20 min",
                "Partition dyn: 6 of 6 dynamic TPU slots idle",
            ],
        )

        s_named = self.scheduler(
            multi, nodes=f"{_DYN0},c-dyna-0", layout="tpu7x=2x2x1"
        )
        self.assertEqual(s_named.resolve_raw_nodes(), [_DYN0, "c-dyna-0"])
        self.assertEqual(
            [(p.partition, p.nodes) for p in s_named._dynamic_plan],
            [("tpu-dyn", (_DYN0,)), ("dyn", ("c-dyna-0",))],
        )
        self.assertEqual(
            s_named.run_preview_lines()[0],
            "Boots on tpu-dyn: 1 x tpu7x=2x2x1 (1 VM) on nodeset "
            "tpudynnodeset; up to 35 min",
        )

    def test_multiple_dynamic_partitions_overlap_small_and_mixed_types(self):
        shared = FakeDynamicSlurm(
            sinfo=(
                _dyn_sinfo("dyn-sub", "c-dynb-0", "c-dynb-1")
                + _dyn_sinfo("dyn-dup", "c-dynb-0", "c-dynb-1")
                + MULTI_SINFO
            ),
            partitions=(
                _dyn_part("dyn-sub", "dynb", "c-dynb-[0-1]")
                + _dyn_part("dyn-dup", "dynb", "c-dynb-[0-1]")
                + MULTI_PARTITIONS
            ),
        )
        s = self.scheduler(
            shared,
            partitions="dyn-sub,dyn-dup,dyn-sub,dyn",
            layout="tpu7x=2x2x2",
        )
        nodes = s.resolve_raw_nodes()
        self.assertEqual(len(nodes), len(set(nodes)))
        self.assertEqual(
            [(p.partition, p.nodes) for p in s._dynamic_plan],
            [
                ("dyn-sub", ("c-dynb-0", "c-dynb-1")),
                ("dyn", ("c-dynb-2", "c-dynb-3")),
                ("dyn", ("c-dyna-0", "c-dyna-1")),
            ],
        )

        overlap = FakeDynamicSlurm(
            sinfo=(
                _dyn_sinfo("dyn-small", "c-dynb-0")
                + _dyn_sinfo("dyn-full", "c-dynb-0", "c-dynb-1")
            ),
            partitions=_dyn_part("dyn-small", "dynb")
            + _dyn_part("dyn-full", "dynb"),
        )
        s = self.scheduler(
            overlap, partitions="dyn-small,dyn-full", layout="tpu7x=2x2x2"
        )
        self.assertEqual(s.resolve_raw_nodes(), ["c-dynb-0", "c-dynb-1"])
        self.assertEqual(s._dynamic_plan[0].partition, "dyn-full")

        overlap_named = FakeDynamicSlurm(
            sinfo=(
                _dyn_sinfo("dyn-sub", "c-dynb-0", "c-dynb-1")
                + _dyn_sinfo("dyn-full", *(f"c-dynb-{i}" for i in range(4)))
            ),
            partitions=_dyn_part("dyn-sub", "dynb")
            + _dyn_part("dyn-full", "dynb"),
        )
        s = self.scheduler(
            overlap_named,
            nodes="c-dynb-0,c-dynb-1",
            layout="tpu7x=2x2x2",
        )
        self.assertEqual(s.resolve_raw_nodes(), ["c-dynb-0", "c-dynb-1"])
        self.assertEqual(s._dynamic_plan[0].partition, "dyn-sub")

        small = FakeDynamicSlurm(
            sinfo=_DYNAMIC_SINFO + _dyn_sinfo("dyn-one", "c-one-0"),
            partitions=CHSTPU7X_PARTITIONS
            + _dyn_part("dyn-one", "one", "c-one-0"),
        )
        s = self.scheduler(
            small, partitions="tpu-dyn,dyn-one", layout="tpu7x=2x2x2"
        )
        self.assertEqual(s.resolve_raw_nodes(), _DYN_PAIR)
        self.assertIn("not enough idle nodes", s.node_skip_reasons["c-one-0"])
        self._assert_err(
            "Partition tpu-dyn has no nodeset",
            fake=small,
            exc=ex.NoNodesProvidedException,
            partitions="tpu-dyn,dyn-one",
            layout="tpu7x=2x2x4",
        )

        mixed = FakeDynamicSlurm(
            sinfo=_DYNAMIC_SINFO + fx.V6E_SINFO,
            partitions=CHSTPU7X_PARTITIONS + fx.V6E_PARTITIONS,
        )
        self._assert_err(
            r"Dynamic TPU partitions mix machine types "
            r"\(v6e-dyn \(ct6e-standard-4t\); tpu-dyn \(tpu7x-standard-4t\)\)",
            fake=mixed,
            partitions="tpu-dyn,v6e-dyn",
            layout="tpu7x=2x2x2",
        )

    def test_named_overlap_claims_only_complete_slices(self):
        fake = FakeDynamicSlurm(
            sinfo=(
                _dyn_sinfo("a", "n-0")
                + _dyn_sinfo("b", "n-0", "n-1")
                + _dyn_sinfo("c", "n-2")
            ),
            partitions="".join(_dyn_part(p, "n") for p in "abc"),
        )
        s = self.scheduler(fake, nodes="n-0,n-1,n-2", layout="tpu7x=2x2x2")
        self.assertEqual(s.resolve_raw_nodes(), ["n-0", "n-1"])
        self.assertEqual(list(s._dynamic_partitions), ["b"])
        self.assertIn("not enough idle nodes", s.node_skip_reasons["n-2"])

    def test_partial_overlap_reuses_unclaimed_nodes_only(self):
        fake = FakeDynamicSlurm(
            sinfo=(
                _dyn_sinfo("a", "n-0", "n-1", "n-2")
                + _dyn_sinfo("b", "n-1", "n-2", "n-3", "n-4")
                + _dyn_sinfo("b", "n-5", state="down~")
            ),
            partitions=_dyn_part("a", "n") + _dyn_part("b", "n"),
        )
        s = self.scheduler(
            fake, nodes="n-3,n-2,n-1,n-0,n-5", layout="tpu7x=2x2x2"
        )
        self.assertEqual(s.resolve_raw_nodes(), ["n-0", "n-1", "n-2", "n-3"])
        self.assertEqual([p.partition for p in s._dynamic_plan], ["a", "b"])
        self.assertIn("down~", s.node_skip_reasons["n-5"])

    def test_named_rank_applies_even_if_another_nodeset_was_named_first(self):
        fake = FakeDynamicSlurm(
            sinfo=(
                _dyn_sinfo("b", "x-0", "x-1", "n-0", "n-1", "n-2")
                + _dyn_sinfo("a", "n-0", "n-3")
            ),
            partitions=_dyn_part("a", "n") + _dyn_part("b", "x,n"),
        )
        s = self.scheduler(
            fake, nodes="x-0,x-1,n-0,n-1,n-2,n-3", layout="tpu7x=2x2x2"
        )
        self.assertEqual(
            s.resolve_raw_nodes(), ["x-0", "x-1", "n-1", "n-2", "n-0", "n-3"]
        )
        self.assertEqual(
            [p.partition for p in s._dynamic_plan], ["b", "b", "a"]
        )

    def test_orphan_and_unrelated_broken_partition(self):
        orphan = FakeDynamicSlurm(
            sinfo=(
                _dyn_sinfo("mix", "d-0")
                + "s-0|mix|idle|tpu7x_2x2x1|tpu:tpu7x:4\n"
            ),
            partitions=_dyn_part("mix", "d"),
        )
        self._assert_err(
            r"belong to no pure dynamic TPU partition",
            fake=orphan,
            nodes="d-0",
            layout="tpu7x=2x2x1",
        )

        broken = FakeDynamicSlurm(
            sinfo=(
                CHSTPU7X_SINFO
                + _dyn_sinfo("broken", "b-0", gres="tpu:v6e:4")
                + _dyn_sinfo("broken", "b-1", gres="tpu:tpu7x:4")
            ),
            partitions=CHSTPU7X_PARTITIONS + _dyn_part("broken", "b"),
        )
        s = self.scheduler(broken, partitions="tpu-dyn", layout="tpu7x=2x2x2")
        self.assertEqual(s.resolve_raw_nodes(), _DYN_PAIR)
        s_static = self.scheduler(broken, partitions="tpu")
        self.assertEqual(s_static.resolve_raw_nodes(), _STATIC4)

    def test_validation_errors(self):
        for kwargs, msg in (
            (
                {"partitions": "tpu,tpu-dyn", "layout": "tpu7x=2x2x2"},
                r"mixes non-dynamic \(tpu\) and dynamic TPU \(tpu-dyn\)",
            ),
            (
                {"nodes": f"{_STATIC4[0]},{_DYN0}", "layout": "tpu7x=2x2x1"},
                rf"--nodes mixes dynamic TPU \({_DYN0}\) with non-dynamic "
                rf"\({_STATIC4[0]}\) nodes; run them separately",
            ),
            (
                {"partitions": "tpu-dyn", "layout": "2x2x2"},
                r"expected <type>=<shape>",
            ),
        ):
            with self.subTest(kwargs=kwargs):
                self._assert_err(msg, **kwargs)
        self._assert_err(
            "Partition tpu-dyn has no nodeset with 4 idle nodes",
            exc=ex.NoNodesProvidedException,
            partitions="tpu-dyn",
            layout="tpu7x=2x2x4",
        )

    def test_named_dynamic_nodes_and_nodelists(self):
        fake = FakeDynamicSlurm(sinfo=MULTI_SINFO, partitions=MULTI_PARTITIONS)
        for kwargs, expected in (
            (
                {"nodes": "c-dynb-1", "layout": "tpu7x=2x2x1"},
                [("tpu7x=2x2x1", ("c-dynb-1",))],
            ),
            (
                {
                    "nodes": "c-dyna-0,c-dyna-1,c-dynb-0,c-dynb-1,c-dynb-2",
                    "layout": "tpu7x=2x2x2",
                },
                [
                    ("tpu7x=2x2x2", ("c-dyna-0", "c-dyna-1")),
                    ("tpu7x=2x2x2", ("c-dynb-0", "c-dynb-1")),
                ],
            ),
        ):
            with self.subTest(kwargs=kwargs):
                s = self.scheduler(fake, **kwargs)
                s.resolve_raw_nodes()
                self.assertEqual(
                    [(p.layout, p.nodes) for p in s._dynamic_plan],
                    expected,
                )

        s = self.scheduler(
            nodelists="chstpu7x-tpudynnodeset-[0-1]", layout="tpu7x=2x2x2"
        )
        hostnames = subprocess.CompletedProcess([], 0, f"{_DYN0}\n{_DYN1}\n")
        with patch("subprocess.run", return_value=hostnames):
            self.assertEqual(s.resolve_raw_nodes(), _DYN_PAIR)
        self.assertEqual([p.layout for p in s._dynamic_plan], ["tpu7x=2x2x2"])

    def test_leftover_and_other_run_nodes_are_skipped(self):
        fake = FakeDynamicSlurm(
            sinfo=MULTI_SINFO.replace(
                "c-dynb-3|dyn|idle~", "c-dynb-3|dyn|alloc"
            ),
            partitions=MULTI_PARTITIONS,
        )
        s = self.scheduler(fake, partitions="dyn", layout="tpu7x=2x2x2")
        logging.disable(logging.NOTSET)
        with self.assertLogs("chs.schedulers.slurm", "WARNING") as logs:
            self.assertEqual(
                s.resolve_raw_nodes(),
                ["c-dyna-0", "c-dyna-1", "c-dynb-0", "c-dynb-1"],
            )
        self.assertEqual(len(logs.output), 2)
        self.assertIn("not enough idle nodes", s.node_skip_reasons["c-dynb-2"])
        self.assertIn("alloc", s.node_skip_reasons["c-dynb-3"])

        other = FakeDynamicSlurm(sinfo=MULTI_SINFO, partitions=MULTI_PARTITIONS)
        s = self.scheduler(other, partitions="dyn", layout="tpu7x=2x2x2")
        with (
            patch.object(
                s,
                "find_runs_targeting_nodes",
                return_value={"other-run": ["c-dyna-0", "c-dynb-0"]},
            ),
            self.assertLogs("chs.schedulers.slurm", "WARNING") as logs,
        ):
            self.assertEqual(s.resolve_raw_nodes(), ["c-dynb-1", "c-dynb-2"])
        self.assertEqual(sum("other-run" in line for line in logs.output), 1)
        for n in ("c-dyna-0", "c-dynb-0"):
            self.assertEqual(
                s.node_skip_reasons[n], "targeted by CHS run 'other-run'"
            )

    def test_untyped_gres_and_all_targeted_multi_part(self):
        untyped = FakeDynamicSlurm(
            sinfo=f"{_DYN0}|tpu-dyn|idle~|tpu_dynamic|tpu:4\n",
            partitions=CHSTPU7X_PARTITIONS,
        )
        self._assert_err("untyped TPU GRES", fake=untyped, partitions="tpu-dyn")

        multi = FakeDynamicSlurm(
            sinfo=_DYNAMIC_SINFO + MULTI_SINFO,
            partitions=CHSTPU7X_PARTITIONS + MULTI_PARTITIONS,
        )
        s = self.scheduler(
            multi, partitions="tpu-dyn,dyn", layout="tpu7x=2x2x2"
        )
        all_nodes = [
            *_DYN_PAIR,
            "c-dyna-0",
            "c-dyna-1",
            "c-dynb-0",
            "c-dynb-1",
            "c-dynb-2",
            "c-dynb-3",
        ]
        with patch.object(
            s, "find_runs_targeting_nodes", return_value={"other": all_nodes}
        ):
            with self.assertRaisesRegex(
                ex.NoNodesProvidedException, "targeted by another CHS run"
            ):
                s.resolve_raw_nodes()


if __name__ == "__main__":
    unittest.main()
