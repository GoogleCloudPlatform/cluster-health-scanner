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

"""Tests for keeping only Infrastructure IDs in BoH (--only-infra-id)."""

import json
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from google.protobuf import json_format

from chs.core import infra_ids, report_data
from chs.core.hardware_ids import SUBBLOCK_SCOPE, AcceleratorIds
from chs.protos import bill_of_health_pb2 as pb
from chs.ramble_manager import RambleManager


def _extract_embedded_html_json(html_text: str) -> dict:
    match = re.search(
        r'<script id="boh-overview-raw-data" type="application/json">'
        r"\s*(.*?)\s*</script>",
        html_text,
        re.DOTALL,
    )
    assert match is not None, "Could not locate embedded HTML JSON script"
    return json.loads(match.group(1))


class TestInfraIdsHelpers(unittest.TestCase):
    def test_build_host_id_map_numbers_hosts_without_chip_ids(self):
        hw_ids = {"node-1": ["chip-1", "chip-0"], "node-b": [], "node-a": []}
        host_map = infra_ids.build_host_id_map(hw_ids, ["node-1", "node-a"])
        self.assertEqual(
            host_map["node-1"], AcceleratorIds(hw_ids).host_id("node-1")
        )
        self.assertEqual(host_map["node-a"], "Unavailable-1")
        self.assertEqual(host_map["node-b"], "Unavailable-2")

    def test_build_host_id_map_single_missing_host_stays_unavailable(self):
        host_map = infra_ids.build_host_id_map({}, ["standalone-vm"])
        self.assertEqual(host_map, {"standalone-vm": "Unavailable"})

    def test_build_host_id_map_zero_pads_when_ten_or_more_missing(self):
        nodes = [f"gke-node-{i}" for i in range(12)]
        host_map = infra_ids.build_host_id_map({}, nodes)
        self.assertEqual(host_map["gke-node-0"], "Unavailable-01")
        self.assertEqual(host_map["gke-node-1"], "Unavailable-02")
        self.assertEqual(host_map["gke-node-9"], "Unavailable-12")

    def test_redact_boh_allowlist_and_numbered_host_entity_ids(self):
        boh = pb.BillOfHealth()
        meta = boh.system_info.metadata.fields
        meta["storage"].string_value = "gs://team-bucket"
        meta["machine_type"].string_value = "tpu7x-standard-4t"
        meta["command_statement"].string_value = "chs run --nodes=n1"
        group = boh.system_info.entities.add(id="Unavailable", type="CHS Slice")
        group.metadata.fields["topology"].string_value = "4x4x4"
        group.metadata.fields["nodeset"].string_value = "tpu-nodeset"
        host = group.sub_entities.add(id="Unavailable", type="CHS Host")
        host.metadata.fields["node_name"].string_value = "n1"
        host.metadata.fields["partition"].string_value = "part-a"
        result = boh.test_results.add()
        result.metadata.fields["description"].string_value = "desc"
        result.metadata.fields["log_file"].string_value = "raw/n1.out"

        infra_ids.redact_boh(boh, {"n1": "Unavailable-1"})

        self.assertEqual(
            sorted(boh.system_info.metadata.fields),
            ["machine_type", "storage"],
        )
        self.assertEqual(group.id, "Unavailable")
        self.assertEqual(
            list(group.metadata.fields),
            ["topology"],
        )
        self.assertEqual(host.id, "Unavailable-1")
        self.assertEqual(
            list(host.metadata.fields),
            ["node_name"],
        )
        self.assertEqual(
            host.metadata.fields["node_name"].string_value, "Unavailable-1"
        )
        self.assertEqual(list(result.metadata.fields), ["description"])

    def test_remap_pdf_inputs_allowlists_slices_and_fails_on_unmapped(self):
        hw, slices, meta = infra_ids.remap_pdf_inputs(
            {"n1": ["c1"]},
            [{"topology": "4x4x4", "nodes": ["n1"], "nodepool": "secret"}],
            {"n1": {"tpu_topology": "4x4x4", "nodepool": "secret"}},
            {"n1": "hid-1"},
        )
        self.assertEqual(hw, {"hid-1": ["c1"]})
        self.assertEqual(slices, [{"topology": "4x4x4", "nodes": ["hid-1"]}])
        self.assertEqual(meta, {"hid-1": {"tpu_topology": "4x4x4"}})
        with self.assertRaises(KeyError):
            infra_ids.remap_pdf_inputs({"unmapped": ["c1"]}, [], {}, {})

    def test_redact_boh_replaces_whole_host_names_only(self):
        boh = pb.BillOfHealth()
        result = boh.test_results.add()
        result.target_resources.add(node_name="node-1", instance_id="123")
        result.target_resources.add(node_name="node-10")
        metric = result.metrics.add(key="err")
        metric.metadata.fields["context"].string_value = "node-10,node-1"
        metric.metadata.fields["peer"].string_value = "node-1"
        metric.metadata.fields["count"].number_value = 3
        metric.value.string_value = "link down node-1 <-> node-10"

        infra_ids.redact_boh(boh, {"node-1": "hid-one", "node-10": "hid-ten"})

        self.assertEqual(
            [t.node_name for t in result.target_resources],
            ["hid-one", "hid-ten"],
        )
        self.assertEqual(result.target_resources[0].instance_id, "")
        self.assertEqual(
            metric.metadata.fields["context"].string_value, "hid-ten,hid-one"
        )
        self.assertEqual(metric.metadata.fields["peer"].string_value, "hid-one")
        self.assertEqual(metric.metadata.fields["count"].number_value, 3)
        self.assertEqual(
            metric.value.string_value, "link down hid-one <-> hid-ten"
        )

    def test_redact_boh_handles_special_chars_and_custom_metadata(self):
        boh = pb.BillOfHealth()
        result = boh.test_results.add()
        result.target_resources.add(node_name="n0.internal")
        metric = result.metrics.add(key="m")
        metric.metadata.fields["custom"].string_value = "seen on n0.internal!"
        metric.metadata.fields["flag"].bool_value = True

        infra_ids.redact_boh(boh, {"n0.internal": "hid-0"})

        self.assertEqual(result.target_resources[0].node_name, "hid-0")
        self.assertEqual(
            metric.metadata.fields["custom"].string_value, "seen on hid-0!"
        )
        self.assertEqual(
            metric.metadata.fields["flag"].WhichOneof("kind"), "bool_value"
        )
        self.assertTrue(metric.metadata.fields["flag"].bool_value)


class TestInfraIdsEndToEndGeneration(unittest.TestCase):
    def setUp(self):
        self.tmp_path = pathlib.Path(tempfile.mkdtemp())
        ramble_dir = self.tmp_path / "share" / "ramble"
        ramble_dir.mkdir(parents=True)
        (ramble_dir / "setup-env.sh").write_text("#!/bin/sh\n")

    def tearDown(self):
        shutil.rmtree(self.tmp_path, ignore_errors=True)

    def _run_generate_boh(
        self,
        ws_name: str,
        run_entry: dict,
        experiments: list[dict],
        *,
        hardware_ids: dict[str, list[str]] | None = None,
        tpu_slices: list[dict] | None = None,
        host_metadata: dict[str, dict[str, str]] | None = None,
    ) -> pathlib.Path:
        ws_dir = self.tmp_path / ws_name
        ws_dir.mkdir(parents=True, exist_ok=True)
        res_json = ws_dir / "results.latest.json"
        res_json.write_text(
            json.dumps({"workspace_name": ws_name, "experiments": experiments})
        )
        if hardware_ids is not None:
            (ws_dir / "hardware_ids.json").write_text(json.dumps(hardware_ids))
        if tpu_slices is not None:
            (ws_dir / "tpu_slices.json").write_text(json.dumps(tpu_slices))
        if host_metadata is not None:
            (ws_dir / "host_metadata.json").write_text(
                json.dumps(host_metadata)
            )

        fake_app = mock.MagicMock()
        fake_app.get_run.return_value = run_entry
        with (
            mock.patch(
                "sysconfig.get_path", lambda *_, **__: str(self.tmp_path)
            ),
            mock.patch("chs.ramble_manager.ChsAppData", lambda: fake_app),
            mock.patch("chs.boh_generator.ChsAppData", lambda: fake_app),
        ):
            mgr = RambleManager(
                base_dir=str(self.tmp_path), workspace_name=ws_name
            )
            mgr.generate_boh(str(res_json))
        return ws_dir

    def test_tpu_gke_infra_ids_scrubs_json_html_and_pdf(self):
        nodes = [f"gke-prod-tpu-pool-0-{i}" for i in range(4)]
        ws_name = "20261207-120000_lite-abc123"
        hw_ids = {n: [f"{n}-chip-0", f"{n}-chip-1"] for n in nodes}
        tpu_slices = [{"topology": "4x4x4", "nodes": nodes}]
        host_meta = {
            n: {
                "nodepool": "tpu-pool-1",
                "instance_id": f"900000000{i}",
                "tpu_topology": "4x4x4",
            }
            for i, n in enumerate(nodes)
        }
        experiments = [
            {
                "experiment_name": f"tpu-info-{nodes[0]}",
                "workload_name": "check",
                "TAGS": ["tpu"],
                "RAMBLE_VARIABLES": {
                    "node": nodes[0],
                    "log_file": str(
                        self.tmp_path
                        / ws_name
                        / "experiments"
                        / f"tpu-info-{nodes[0]}.out"
                    ),
                    "machine_type": "tpu7x-standard-4t",
                },
                "CONTEXTS": [
                    {
                        "name": f"Node {nodes[0]}",
                        "foms": [
                            {"name": "JAX Devices", "value": 8, "units": ""},
                            {
                                "name": "hardware_error",
                                "value": f"Error on {nodes[0]}: link down",
                                "units": "",
                                "origin": "tpu-error-detector",
                            },
                        ],
                    }
                ],
            },
            {
                "experiment_name": "tpu-collectives",
                "workload_name": "check",
                "TAGS": ["tpu"],
                "RAMBLE_VARIABLES": {
                    "log_file": str(
                        self.tmp_path
                        / ws_name
                        / "experiments"
                        / "tpu-collectives.out"
                    ),
                    "machine_type": "tpu7x-standard-4t",
                },
                "RAMBLE_RAW_VARIABLES": {"nodes": nodes},
                "CONTEXTS": [
                    {
                        "name": f"{n},all_reduce,1024,bf16",
                        "foms": [
                            {
                                "name": "Bandwidth",
                                "value": 310.0,
                                "units": "GB/s",
                            }
                        ],
                    }
                    for n in nodes
                ],
            },
        ]
        run_entry = {
            "run_id": "lite-abc123",
            "workspace_name": ws_name,
            "scheduler": "kubernetes",
            "machine_type": "tpu7x-standard-4t",
            "command_statement": (
                "chs run --nodepools=tpu-pool-1 --only-infra-id"
            ),
            "storage": {"type": "gcs", "gcs": {"bucket_name": "team-bucket"}},
            "node_to_instance_id": {
                n: f"900000000{i}" for i, n in enumerate(nodes)
            },
            "cluster_metadata": {
                "gke_version": "1.34.1-gke.100",
                "jax_version": "0.5.0",
                "libtpu_version": "0.1.0",
            },
            "infra_ids": True,
        }

        ws_dir = self._run_generate_boh(
            ws_name,
            run_entry,
            experiments,
            hardware_ids=hw_ids,
            tpu_slices=tpu_slices,
            host_metadata=host_meta,
        )

        # 1. Verify JSON BoH.
        boh_text = (ws_dir / "bill_of_health.json").read_text()
        boh_json = json.loads(boh_text)
        ids = AcceleratorIds(hw_ids)
        expected_subblock = ids.group_id(SUBBLOCK_SCOPE, nodes)

        self.assertEqual(boh_json["report_id"], ws_name)
        self.assertEqual(boh_json["system_info"]["type"], "KUBERNETES_CLUSTER")
        sys_meta = boh_json["system_info"]["metadata"]
        self.assertNotIn("command_statement", sys_meta)
        self.assertEqual(sys_meta["storage"], "gs://team-bucket")
        self.assertEqual(sys_meta["gke_version"], "1.34.1-gke.100")
        self.assertEqual(sys_meta["jax_version"], "0.5.0")
        self.assertEqual(sys_meta["libtpu_version"], "0.1.0")

        group_entity = boh_json["system_info"]["entities"][0]
        self.assertEqual(group_entity["id"], expected_subblock)
        self.assertEqual(group_entity["metadata"]["topology"], "4x4x4")
        self.assertNotIn("nodepool", group_entity["metadata"])
        for sub_entity in group_entity["sub_entities"]:
            self.assertEqual(sub_entity["type"], "CHS Host")
            self.assertEqual(
                sub_entity["metadata"],
                {"node_name": sub_entity["id"], "tpu_topology": "4x4x4"},
            )

        # Host topologies still resolve for HTML / `chs results` thresholds.
        boh_pb = json_format.Parse(boh_text, pb.BillOfHealth())
        self.assertEqual(
            report_data.collect_host_topologies(boh_pb),
            {ids.host_id(n): "4x4x4" for n in nodes},
        )

        for tr in boh_json["test_results"]:
            tr_meta = tr.get("metadata", {})
            self.assertNotIn("log_file", tr_meta)
            self.assertNotIn("gcs_log_file", tr_meta)
            for target in tr["target_resources"]:
                self.assertEqual(len(target["node_name"]), 32)
                self.assertNotIn("instance_id", target)

        for leaked in [*nodes, "tpu-pool-1", "9000000000", "9000000003"]:
            self.assertNotIn(leaked, boh_text)

        # 2. Verify HTML BoH.
        html_text = (ws_dir / "bill_of_health.html").read_text()
        html_data = _extract_embedded_html_json(html_text)
        self.assertEqual(html_data["metadata"]["command_statement"], "")
        self.assertEqual(
            {ni["node_name"] for ni in html_data["node_insights"]},
            {ids.host_id(n) for n in nodes},
        )
        for leaked in [*nodes, "tpu-pool-1", "9000000000"]:
            self.assertNotIn(leaked, html_text)

        # 3. Verify PDF BoH.
        pdf_path = ws_dir / "bill_of_health.pdf"
        self.assertTrue(pdf_path.exists())
        if shutil.which("pdftotext"):
            pdf_text = subprocess.run(
                ["pdftotext", str(pdf_path), "-"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self.assertIn("lite-abc123", pdf_text)
            self.assertIn("GKE", pdf_text)
            self.assertIn("1.34.1-gke.100", pdf_text)
            self.assertIn(expected_subblock, pdf_text)
            self.assertIn(ids.host_id(nodes[0]), pdf_text)
            for hidden_header in ("GKE Node", "Nodepool", "GCE Instance ID"):
                self.assertNotIn(hidden_header, pdf_text)
            for leaked in [*nodes, "tpu-pool-1", "9000000000"]:
                self.assertNotIn(leaked, pdf_text)

    def test_tpu_gke_missing_chip_ids_uses_unavailable_labels(self):
        nodes = ["gke-tpu-node-0", "gke-tpu-node-1"]
        ws_name = "20261207-120000_lite-def456"
        host_meta = {
            n: {"nodepool": "tpu-pool-2", "instance_id": f"800000{i}"}
            for i, n in enumerate(nodes)
        }
        experiments = [
            {
                "experiment_name": "tpu-network-stress",
                "workload_name": "check",
                "RAMBLE_VARIABLES": {"machine_type": "tpu7x-standard-4t"},
                "RAMBLE_RAW_VARIABLES": {"nodes": nodes},
                "CONTEXTS": [
                    {
                        "name": f"{n} Axis-X",
                        "foms": [
                            {
                                "name": "Bandwidth",
                                "value": 150.0 + i,
                                "units": "GB/s",
                            }
                        ],
                    }
                    for i, n in enumerate(nodes)
                ],
            }
        ]
        run_entry = {
            "run_id": "lite-def456",
            "workspace_name": ws_name,
            "scheduler": "kubernetes",
            "machine_type": "tpu7x-standard-4t",
            "command_statement": (
                "chs run --nodepools=tpu-pool-2 --only-infra-id"
            ),
            "infra_ids": True,
        }

        ws_dir = self._run_generate_boh(
            ws_name,
            run_entry,
            experiments,
            hardware_ids={n: [] for n in nodes},
            tpu_slices=[],
            host_metadata=host_meta,
        )

        boh_text = (ws_dir / "bill_of_health.json").read_text()
        boh_json = json.loads(boh_text)
        self.assertEqual(boh_json["system_info"]["type"], "KUBERNETES_CLUSTER")
        entity_ids = {e["id"] for e in boh_json["system_info"]["entities"]}
        self.assertEqual(entity_ids, {"Unavailable-1", "Unavailable-2"})
        targets = {
            t["node_name"]
            for tr in boh_json["test_results"]
            for t in tr["target_resources"]
        }
        self.assertEqual(targets, {"Unavailable-1", "Unavailable-2"})
        contexts = {
            m["metadata"]["context"]
            for tr in boh_json["test_results"]
            for m in tr.get("metrics", [])
            if "context" in m.get("metadata", {})
        }
        self.assertIn("Unavailable-1 Axis-X", contexts)
        self.assertIn("Unavailable-2 Axis-X", contexts)
        leaked_values = [*nodes, "tpu-pool-2", "8000000"]
        for leaked in leaked_values:
            self.assertNotIn(leaked, boh_text)

        if shutil.which("pdftotext"):
            pdf_text = subprocess.run(
                ["pdftotext", str(ws_dir / "bill_of_health.pdf"), "-"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self.assertIn("GKE", pdf_text)
            self.assertIn("Unavailable-1", pdf_text)
            self.assertIn("Unavailable-2", pdf_text)
            for hidden_header in ("GKE Node", "Nodepool", "GCE Instance ID"):
                self.assertNotIn(hidden_header, pdf_text)
            for leaked in leaked_values:
                self.assertNotIn(leaked, pdf_text)

    def test_tpu_standalone_missing_chip_id_hides_vm_host(self):
        vm_name = "my-standalone-tpu-vm"
        ws_name = "20261207-120000_lite-std789"
        experiments = [
            {
                "experiment_name": f"tpu-info-{vm_name}",
                "workload_name": "check",
                "RAMBLE_VARIABLES": {
                    "node": vm_name,
                    "machine_type": "tpu7x-standard-4t",
                },
                "CONTEXTS": [
                    {
                        "name": f"Node {vm_name}",
                        "foms": [
                            {"name": "JAX Devices", "value": 4, "units": ""}
                        ],
                    }
                ],
            }
        ]
        run_entry = {
            "run_id": "lite-std789",
            "workspace_name": ws_name,
            "scheduler": "standalone",
            "machine_type": "tpu7x-standard-4t",
            "command_statement": (
                "chs run --scheduler standalone --only-infra-id"
            ),
            "infra_ids": True,
        }
        ws_dir = self._run_generate_boh(
            ws_name,
            run_entry,
            experiments,
            hardware_ids={},
            tpu_slices=[],
            host_metadata={vm_name: {"instance_id": "555555"}},
        )
        boh_text = (ws_dir / "bill_of_health.json").read_text()
        boh_json = json.loads(boh_text)
        self.assertEqual(boh_json["system_info"]["type"], "STANDALONE_CLUSTER")
        self.assertEqual(
            boh_json["test_results"][0]["target_resources"][0]["node_name"],
            "Unavailable",
        )
        self.assertNotIn(vm_name, boh_text)
        self.assertNotIn("555555", boh_text)

        pdf_path = ws_dir / "bill_of_health.pdf"
        self.assertTrue(pdf_path.exists())
        if shutil.which("pdftotext"):
            pdf_text = subprocess.run(
                ["pdftotext", str(pdf_path), "-"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self.assertIn("Standalone", pdf_text)
            self.assertIn("Unavailable", pdf_text)
            for hidden_header in ("VM Host", "GCE Instance ID"):
                self.assertNotIn(hidden_header, pdf_text)
            self.assertNotIn(vm_name, pdf_text)
            self.assertNotIn("555555", pdf_text)

    def test_gpu_run_ignores_infra_ids_flag(self):
        ws_name = "20261207-120000_gpu-cluster-lite-999"
        experiments = [
            {
                "experiment_name": "nvidia-smi-gpu-node-1",
                "workload_name": "check",
                "RAMBLE_VARIABLES": {
                    "node": "gpu-node-1",
                    "log_file": str(
                        self.tmp_path / ws_name / "experiments" / "gpu.out"
                    ),
                    "machine_type": "a3-megagpu-8g",
                },
                "CONTEXTS": [{"name": "null", "foms": []}],
            }
        ]
        run_entry = {
            "run_id": "gpu-cluster-lite-999",
            "workspace_name": ws_name,
            "scheduler": "slurm",
            "machine_type": "a3-megagpu-8g",
            "command_statement": "chs run --only-infra-id",
            "node_to_instance_id": {"gpu-node-1": "777777"},
            "infra_ids": True,
        }

        ws_dir = self._run_generate_boh(
            ws_name,
            run_entry,
            experiments,
        )
        boh_json = json.loads((ws_dir / "bill_of_health.json").read_text())
        self.assertEqual(
            boh_json["system_info"]["metadata"]["command_statement"],
            "chs run --only-infra-id",
        )
        self.assertEqual(
            boh_json["test_results"][0]["target_resources"][0]["node_name"],
            "gpu-node-1",
        )
        self.assertEqual(
            boh_json["test_results"][0]["target_resources"][0]["instance_id"],
            "777777",
        )
        self.assertIn("log_file", boh_json["test_results"][0]["metadata"])
        self.assertFalse((ws_dir / "bill_of_health.pdf").exists())

    def test_unknown_machine_type_still_redacts_when_infra_ids_active(self):
        node = "gke-unknown-node-0"
        ws_name = "20261207-120000_lite-unk001"
        ws_dir = self.tmp_path / ws_name
        ws_dir.mkdir(parents=True, exist_ok=True)
        (ws_dir / "bill_of_health.pdf").write_text("stale pdf")
        (ws_dir / "topology.json").write_text(
            json.dumps({"b0": {"sb0": [node]}})
        )
        hw_ids = {node: ["chip-a", "chip-b"]}
        experiments = [
            {
                "experiment_name": f"tpu-info-{node}",
                "workload_name": "check",
                "RAMBLE_VARIABLES": {"node": node},
                "CONTEXTS": [
                    {
                        "name": f"Node {node}",
                        "foms": [{"name": "JAX Devices", "value": 8}],
                    }
                ],
            }
        ]
        run_entry = {
            "run_id": "lite-unk001",
            "workspace_name": ws_name,
            "scheduler": "kubernetes",
            "command_statement": "chs run --only-infra-id",
            "infra_ids": True,
        }
        with mock.patch(
            "chs.ramble_manager.load_topology",
            side_effect=AssertionError("topology should not be loaded"),
        ):
            ws_dir = self._run_generate_boh(
                ws_name, run_entry, experiments, hardware_ids=hw_ids
            )
        boh_text = (ws_dir / "bill_of_health.json").read_text()
        self.assertNotIn(node, boh_text)
        self.assertIn(AcceleratorIds(hw_ids).host_id(node), boh_text)
        self.assertFalse((ws_dir / "bill_of_health.pdf").exists())

    def _write_stale_boh(self, ws_dir: pathlib.Path) -> None:
        ws_dir.mkdir(parents=True, exist_ok=True)
        for name in (
            "bill_of_health.json",
            "bill_of_health.html",
            "bill_of_health.pdf",
        ):
            (ws_dir / name).write_text("stale")

    def _assert_no_stale_boh(self, ws_dir: pathlib.Path) -> None:
        for name in (
            "bill_of_health.json",
            "bill_of_health.html",
            "bill_of_health.pdf",
        ):
            self.assertFalse((ws_dir / name).exists())

    def test_corrupt_hardware_files_clear_stale_outputs_and_raise(self):
        cases = [
            ("hardware_ids.json", '{"gke-node-0": ["chip"'),
            ("tpu_slices.json", json.dumps({"not": "a list"})),
            ("host_metadata.json", json.dumps({"gke-node-0": "bad-entry"})),
        ]
        for idx, (filename, bad_content) in enumerate(cases):
            ws_name = f"20261207-120000_lite-err00{idx}"
            ws_dir = self.tmp_path / ws_name
            self._write_stale_boh(ws_dir)
            (ws_dir / filename).write_text(bad_content)
            run_entry = {
                "run_id": f"lite-err00{idx}",
                "workspace_name": ws_name,
                "scheduler": "kubernetes",
                "machine_type": "tpu7x-standard-4t",
                "infra_ids": True,
            }
            with self.assertRaises(ValueError):
                self._run_generate_boh(ws_name, run_entry, [])
            self._assert_no_stale_boh(ws_dir)

    def test_redaction_failure_clears_stale_outputs_and_raises(self):
        ws_name = "20261207-120000_lite-err100"
        ws_dir = self.tmp_path / ws_name
        self._write_stale_boh(ws_dir)
        run_entry = {
            "run_id": "lite-err100",
            "workspace_name": ws_name,
            "scheduler": "kubernetes",
            "machine_type": "tpu7x-standard-4t",
            "infra_ids": True,
        }
        with self.assertRaises(KeyError):
            self._run_generate_boh(
                ws_name,
                run_entry,
                [],
                hardware_ids={"gke-n0": ["chip-0"]},
                tpu_slices=[{"topology": "2x2x1", "nodes": ["gke-n0", ""]}],
            )
        self._assert_no_stale_boh(ws_dir)

    def test_html_failure_clears_stale_html_under_infra_ids(self):
        ws_name = "20261207-120000_lite-err200"
        ws_dir = self.tmp_path / ws_name
        self._write_stale_boh(ws_dir)
        run_entry = {
            "run_id": "lite-err200",
            "workspace_name": ws_name,
            "scheduler": "kubernetes",
            "machine_type": "tpu7x-standard-4t",
            "infra_ids": True,
        }
        with mock.patch(
            "chs.ramble_manager.HtmlReportGenerator.save_html",
            side_effect=RuntimeError("html render failed"),
        ):
            self._run_generate_boh(
                ws_name,
                run_entry,
                [],
                hardware_ids={"gke-n0": ["chip-0"]},
            )
        self.assertTrue((ws_dir / "bill_of_health.json").exists())
        self.assertTrue((ws_dir / "bill_of_health.pdf").exists())
        self.assertFalse((ws_dir / "bill_of_health.html").exists())

    def test_redact_boh_drops_empty_skipped_pool_and_redacts_skipped_hosts(
        self,
    ):
        """0-node skipped pools are dropped instead of inflating host counts."""
        boh = pb.BillOfHealth(report_id="lite-skip1", chs_version="0.6.1")
        tr_ok = boh.test_results.add(
            test_name="tpu-info",
            test_level="local",
            result_status=pb.RESULT_STATUS_SUCCESS,
        )
        tr_ok.target_resources.add(node_name="gke-n0", instance_id="1001")

        tr_skip_host = boh.test_results.add(
            test_name="tpu-info",
            test_level="local",
            result_status=pb.RESULT_STATUS_SKIPPED,
        )
        tr_skip_host.target_resources.add(
            node_name="gke-n1", instance_id="1002"
        )
        tr_skip_host.metadata.fields[
            "reason"
        ].string_value = "Targeted by CHS run 'secret-run'."
        tr_skip_host.metadata.fields["nodepool"].string_value = "secret-pool"

        tr_empty_pool = boh.test_results.add(
            test_name="tpu-info",
            test_level="local",
            result_status=pb.RESULT_STATUS_SKIPPED,
        )
        tr_empty_pool.target_resources.add(node_name="empty-pool")
        tr_empty_pool.metadata.fields["nodepool"].string_value = "empty-pool"
        tr_empty_pool.metadata.fields["reason"].string_value = "0 nodes."

        hw_ids = {"gke-n0": ["chip-0"], "gke-n1": ["chip-1"]}
        nodes = infra_ids.collect_boh_nodes(boh)
        self.assertEqual(nodes, {"gke-n0", "gke-n1"})

        host_id_map = infra_ids.build_host_id_map(hw_ids, nodes)
        infra_ids.redact_boh(boh, host_id_map)

        self.assertEqual(len(boh.test_results), 2)
        skipped_res = [
            r
            for r in boh.test_results
            if r.result_status == pb.RESULT_STATUS_SKIPPED
        ]
        self.assertEqual(len(skipped_res), 1)
        self.assertEqual(
            [t.node_name for t in skipped_res[0].target_resources],
            [host_id_map["gke-n1"]],
        )
        self.assertEqual(list(skipped_res[0].metadata.fields.keys()), [])


if __name__ == "__main__":
    unittest.main()
