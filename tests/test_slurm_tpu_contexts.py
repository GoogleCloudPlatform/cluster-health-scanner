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

"""Slurm job contexts of the TPU tests, built from the real test packages."""

import types
import unittest

from chs.testkit import config as chs_config
from chs.testkit import context as testkit_context
from chs.testkit import loader
from chs.testkit.spec import build_test_request

TPU_SRUN_ARGS = (
    "-n {n_ranks} --cpu-bind=none --wait=60 --kill-on-bad-exit=1 "
    "--container-image={container_path} "
    "--container-mounts=/dev/vfio:/dev/vfio,"
    "{experiment_run_dir}:{experiment_run_dir} "
    "--container-workdir={experiment_run_dir} --container-writable"
)

V6E_INVENTORY = {
    "nodes": ["v6e-a-0", "v6e-a-1", "v6e-b-0"],
    "tpu_slices": {"a-0": ["v6e-a-0", "v6e-a-1"], "b-0": ["v6e-b-0"]},
    "tpu_slice_topologies": {"a-0": "2x4", "b-0": "2x2"},
}

TPU7X_INVENTORY = {
    "nodes": ["t-0", "t-1", "t-2", "t-3"],
    "tpu_slices": {"s-0": ["t-0", "t-1"], "s-1": ["t-2", "t-3"]},
    "tpu_slice_topologies": {"s-0": "2x2x2", "s-1": "2x2x2"},
}


def build_specs(
    test_name, inventory, machine_type="ct6e-standard-4t", workloads=()
):
    request = build_test_request(
        base_vars={
            "scheduler": "slurm",
            "machine_type": machine_type,
            "chs_run_id": "run-1",
            **inventory,
        },
        test_model=types.SimpleNamespace(
            name=test_name, variables={}, workloads=workloads
        ),
        base_prefix="chs-run-1",
        suite_deadline=1080,
    )
    return loader.load_plugin(test_name).build(request)


class SlurmTpuNodeJobsTest(unittest.TestCase):
    def test_per_node_job_sets_srun_args_and_node_env(self):
        (spec,) = build_specs("tpu-gemm", V6E_INVENTORY)
        variables = spec.context["variables"]
        self.assertEqual(spec.name, "chs-run-1-tpu-gemm-check-{node}")
        self.assertEqual(variables["node"], V6E_INVENTORY["nodes"])
        self.assertEqual(variables["n_nodes"], 1)
        self.assertEqual(variables["nodes"], "{node}")
        self.assertEqual(variables["tpu_chips_per_node"], 4)
        self.assertEqual(
            variables["extra_sbatch_headers"],
            "#SBATCH -w {node}\n"
            "#SBATCH --time=18\n"
            "#SBATCH --deadline=now+2160seconds\n"
            "#SBATCH --comment=chs-run-id={chs_run_id}",
        )
        self.assertEqual(
            spec.context["env_vars"]["set"]["MY_NODE_NAME"], "{node}"
        )
        self.assertEqual(
            variables["srun_args"],
            "-N 1 -w {node} --gres=tpu:{tpu_chips_per_node} --time=18 "
            + TPU_SRUN_ARGS,
        )

    def test_no_nodes_means_no_job(self):
        self.assertEqual(build_specs("tpu-gemm", {"nodes": []}), [])

    def test_inventory_maps_stay_out_of_the_experiments(self):
        for spec in build_specs("tpu-hbm", V6E_INVENTORY):
            for key in V6E_INVENTORY.keys() - {"nodes"}:
                self.assertNotIn(key, spec.context["variables"])

    def test_add_slice_job_step_args_ignores_empty_nodes(self):
        variables = {"timeout": 60}
        testkit_context.add_slice_job_step_args(variables, "")
        self.assertNotIn("srun_args", variables)


class SlurmTpuSliceJobsTest(unittest.TestCase):
    def test_one_job_per_complete_slice_across_its_nodes(self):
        specs = build_specs(
            "tpu-network-stress", TPU7X_INVENTORY, "tpu7x-standard-4t"
        )

        self.assertEqual(
            [s.name for s in specs],
            [
                "chs-run-1-tpu-network-stress-s-0",
                "chs-run-1-tpu-network-stress-s-1",
            ],
        )
        variables = specs[0].context["variables"]
        self.assertEqual(variables["nodes"], ["t-0", "t-1"])
        self.assertEqual(variables["n_nodes"], 2)
        self.assertEqual(variables["tpu_topology"], "2x2x2")
        self.assertEqual(
            variables["extra_sbatch_headers"],
            "#SBATCH -w t-0,t-1\n"
            "#SBATCH --time=18\n"
            "#SBATCH --deadline=now+2160seconds\n"
            "#SBATCH --comment=chs-run-id={chs_run_id}",
        )
        self.assertEqual(
            variables["srun_args"],
            "-N 2 -w t-0,t-1 --gres=tpu:{tpu_chips_per_node} --time=18 "
            + TPU_SRUN_ARGS,
        )
        self.assertNotIn(
            "MY_NODE_NAME", specs[0].context.get("env_vars", {}).get("set", {})
        )

    def test_collectives_mesh_uses_the_slice_topology(self):
        specs = build_specs(
            "tpu-collectives",
            TPU7X_INVENTORY,
            "tpu7x-standard-4t",
            workloads=("psum",),
        )
        self.assertEqual(len(specs), 2)
        variables = specs[0].context["variables"]
        self.assertEqual(variables["cores_per_chip"], 2)
        self.assertIn("4x2x2", variables["benchmarks_yaml_escaped"])

    def test_single_host_slice_is_a_one_node_slice_job(self):
        specs = build_specs(
            "tpu-collectives", V6E_INVENTORY, workloads=("psum",)
        )
        by_name = {s.name: s.context["variables"] for s in specs}
        small = by_name["chs-run-1-tpu-collectives-psum-b-0"]
        self.assertTrue(small["srun_args"].startswith("-N 1 -w v6e-b-0 "))
        self.assertEqual((small["n_nodes"], small["tpu_topology"]), (1, "2x2"))

    def test_no_complete_slice_means_no_job(self):
        for slices in ({}, {"s-0": []}):
            inventory = {"nodes": ["n1"], "tpu_slices": slices}
            self.assertEqual(build_specs("tpu-network-stress", inventory), [])


class TpuPlatformVariablesTest(unittest.TestCase):
    def test_cores_per_chip_resolves_on_kubernetes_and_slurm(self):
        for machine_type, cores in (
            ("tpu7x-standard-4t", 2),
            ("ct6e-standard-4t", 1),
        ):
            for scheduler in ("kubernetes", "slurm"):
                with self.subTest(machine=machine_type, scheduler=scheduler):
                    resolved = chs_config.resolve_test(
                        "tpu-collectives", machine_type, scheduler
                    )
                    self.assertEqual(
                        resolved["variables"]["cores_per_chip"], cores
                    )


if __name__ == "__main__":
    unittest.main()
