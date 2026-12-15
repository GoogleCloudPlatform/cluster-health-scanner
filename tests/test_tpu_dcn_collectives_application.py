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

"""Checks tpu-dcn-collectives regexes and its multi-slice launcher."""

import os
import re
import subprocess
import unittest
from unittest.mock import MagicMock

import yaml

from chs.testkit import config as chs_config

_TEST_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), "../src/chs/tests/tpu-dcn-collectives"
    )
)
_LAUNCHER = os.path.join(_TEST_DIR, "run_multislice.sh")

_SAMPLE_LOG = "\n".join(
    [
        "HOST node-a (pool-a, slice 0/2): Initializing JAX distributed "
        "system...",
        "HOST node-a (pool-a, slice 0/2): Running [1/1] dcn_all_reduce "
        "(dim_524288_op_sum)...",
        "HOST node-a (pool-a, slice 0/2): Success [1/1] dcn_all_reduce. "
        "Metrics: {'shard_size_mib': 1024.0, "
        "'transfer_size_per_device_mib': 1024.0, 'replica_group_rank': 2, "
        "'wall_clock_p50_ms': 293.9589420000033, "
        "'wall_clock_bandwidth_per_host_gbps': 116.88618190767477, "
        "'xprof_p50_ms': 292.41, 'xprof_bandwidth_per_host_gbps': 117.5}",
        "HOST node-b (pool-b, slice 1/2): Running [1/1] dcn_all_reduce "
        "(dim_1048576_op_sum)...",
        "HOST node-b (pool-b, slice 1/2): Success [1/1] dcn_all_reduce. "
        "Metrics: {'shard_size_mib': np.float64(2048.0), "
        "'transfer_size_per_device_mib': np.float64(2048.0), "
        "'wall_clock_p50_ms': np.float64(579.39), "
        "'wall_clock_bandwidth_per_host_gbps': np.float64(1.186e+02), "
        "'xprof_p50_ms': np.float64(577.2), "
        "'xprof_bandwidth_per_host_gbps': np.float64(1.19e+02)}",
    ]
)
# A host whose XProf trace had no steps reports no bandwidth.
_NO_XPROF_LINE = (
    "HOST node-c (pool-a, slice 0/2): Success [1/1] dcn_all_reduce. "
    "Metrics: {'shard_size_mib': 1024.0, 'wall_clock_p50_ms': 294.0, "
    "'wall_clock_bandwidth_per_host_gbps': 116.8, 'xprof_p50_ms': None, "
    "'xprof_bandwidth_per_host_gbps': None}"
)


def _load_application_directives():
    """Executes application.py with stubbed Ramble directives."""
    foms = {}
    contexts = {}

    def figure_of_merit(name, **kwargs):
        foms[name] = kwargs

    def figure_of_merit_context(name, **kwargs):
        contexts[name] = kwargs

    namespace = {
        "ExecutableApplication": object,
        "FomType": MagicMock(),
        "figure_of_merit": figure_of_merit,
        "figure_of_merit_context": figure_of_merit_context,
    }
    for directive in (
        "maintainers",
        "tags",
        "variable",
        "executable",
        "workload",
    ):
        namespace[directive] = MagicMock()

    application_path = os.path.join(_TEST_DIR, "application.py")
    with open(application_path) as f:
        source = f.read().replace("from ramble.appkit import *", "")
    exec(compile(source, application_path, "exec"), namespace)
    return foms, contexts


class TestTpuDcnCollectivesApplication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.foms, cls.contexts = _load_application_directives()

    def _matches(self, regex):
        return [
            m
            for m in (
                re.match(regex, line) for line in _SAMPLE_LOG.splitlines()
            )
            if m
        ]

    def test_context_names_the_node_its_pool_and_the_matrix_dim(self):
        context = self.contexts["params"]

        contexts = [
            context["output_format"].format(**m.groupdict())
            for m in self._matches(context["regex"])
        ]

        self.assertEqual(
            contexts, ["node-a,pool-a,524288", "node-b,pool-b,1048576"]
        )

    def test_metrics_are_read_from_the_benchmark_results(self):
        expected = {
            "Bandwidth per host (median)": (
                "bandwidth",
                ["117.5", "1.19e+02"],
            ),
            "Wall-clock Bandwidth per host (median)": (
                "bandwidth",
                ["116.88618190767477", "1.186e+02"],
            ),
            "Shard Size per Device": ("size", ["1024.0", "2048.0"]),
            "Transfer Size per Device": ("size", ["1024.0", "2048.0"]),
            "Time Taken (median)": ("time", ["292.41", "577.2"]),
        }
        for name, (group, values) in expected.items():
            with self.subTest(fom=name):
                fom = self.foms[name]
                matches = self._matches(fom["fom_regex"])
                self.assertEqual([m.group(group) for m in matches], values)

    def test_a_host_without_xprof_steps_reports_no_bandwidth(self):
        for name, matched in (
            ("Bandwidth per host (median)", False),
            ("Time Taken (median)", False),
            ("Wall-clock Bandwidth per host (median)", True),
        ):
            with self.subTest(fom=name):
                match = re.match(self.foms[name]["fom_regex"], _NO_XPROF_LINE)
                self.assertEqual(matched, match is not None)


class TestBenchmarkInputs(unittest.TestCase):
    """Each platform sweeps the size per device, from 1 GiB up."""

    @staticmethod
    def benchmark(rel_path):
        with open(os.path.join(_TEST_DIR, "benchmarks", rel_path)) as f:
            return yaml.safe_load(f)["benchmark"]

    def test_each_platform_sweeps_its_sizes_in_20_timed_runs(self):
        for machine, rel_path, sizes_gib in (
            ("tpu7x-standard-4t", "tpu7x/dcn_all_reduce.yaml", [1, 2, 4]),
            ("ct6e-standard-4t", "tpuv6e/dcn_all_reduce.yaml", [1, 2]),
        ):
            with self.subTest(machine=machine):
                resolved = chs_config.resolve_test(
                    "tpu-dcn-collectives", machine, "kubernetes"
                )
                self.assertEqual(
                    rel_path, resolved["variables"]["benchmarks_yaml_file"]
                )
                benchmark = self.benchmark(rel_path)
                params = benchmark["params"]
                self.assertEqual("dcn_all_reduce", benchmark["name"])
                self.assertTrue(benchmark["xprof_timing"])
                # Each host reports its own slowest device per step.
                self.assertEqual(
                    "local_slowest_per_step",
                    benchmark["xprof_device_timing_aggregation"],
                )
                self.assertNotIn("matrix_dim", params)
                self.assertEqual("bfloat16", params["dtype"])
                # Each device holds a (matrix_dim, 8, 128) bf16 array.
                self.assertEqual(
                    [gib * 2**30 for gib in sizes_gib],
                    [
                        matrix_dim * 8 * 128 * 2
                        for matrix_dim in benchmark["sweep"]["matrix_dim"]
                    ],
                )
                self.assertEqual(20, params["warmup_tries"])
                self.assertEqual(20, params["num_runs"])

    def test_the_fallback_input_matches_tpu7x(self):
        self.assertEqual(
            self.benchmark("tpu7x/dcn_all_reduce.yaml"),
            self.benchmark("dcn_all_reduce.yaml"),
        )


class TestRunMultislice(unittest.TestCase):
    MULTI_HOST_SLICES = {
        "MULTISLICE_NODE_ROLES": "node-a=0:0,node-b=0:1,node-c=1:0,node-d=1:1",
        "MULTISLICE_SLICE_HOSTS": "0=10.0.0.1,10.0.0.2;1=10.0.1.1,10.0.1.2",
        "MULTISLICE_SLICE_POOLS": "0=pool-a;1=pool-b",
        "MULTISLICE_COORDINATOR_ADDRESS": "10.0.0.1",
        "MULTISLICE_NUM_SLICES": "2",
    }
    SINGLE_HOST_SLICES = {
        "MULTISLICE_NODE_ROLES": "node-a=0:0,node-b=1:0",
        "MULTISLICE_SLICE_HOSTS": "0=10.0.0.1;1=10.0.1.1",
        "MULTISLICE_SLICE_POOLS": "0=pool-a;1=pool-a",
        "MULTISLICE_COORDINATOR_ADDRESS": "10.0.0.1",
        "MULTISLICE_NUM_SLICES": "2",
    }
    GKE_INJECTED_ENV = {
        "TPU_WORKER_ID": "1",
        "TPU_WORKER_HOSTNAMES": "localhost",
        "TPU_PROCESS_ADDRESSES": "localhost:8471",
    }

    def run_launcher(self, node_name, command, slices=MULTI_HOST_SLICES):
        env = {
            "PATH": os.environ["PATH"],
            "MY_NODE_NAME": node_name,
            "MEGASCALE_PORT": "8081",
            **self.GKE_INJECTED_ENV,
            **slices,
        }
        return subprocess.run(
            ["bash", _LAUNCHER, *command],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def exported(self, node_name, slices=MULTI_HOST_SLICES):
        result = self.run_launcher(node_name, ["env"], slices)
        self.assertEqual(result.returncode, 0, result.stderr)
        return dict(
            line.split("): ", 1)[1].split("=", 1)
            for line in result.stdout.splitlines()
            if "=" in line
        )

    def test_a_worker_gets_its_slice_and_peers(self):
        exported = self.exported("node-d")

        self.assertEqual(exported["TPU_WORKER_ID"], "1")
        self.assertEqual(exported["TPU_WORKER_HOSTNAMES"], "10.0.1.1,10.0.1.2")
        self.assertEqual(
            exported["TPU_PROCESS_ADDRESSES"], "10.0.1.1:8471,10.0.1.2:8471"
        )
        self.assertEqual(exported["MEGASCALE_SLICE_ID"], "1")
        self.assertEqual(exported["MEGASCALE_NUM_SLICES"], "2")
        self.assertEqual(
            exported["MEGASCALE_COORDINATOR_ADDRESS"], "10.0.0.1:8081"
        )

    def test_a_single_host_slice_drops_the_injected_process_addresses(self):
        exported = self.exported("node-b", self.SINGLE_HOST_SLICES)

        self.assertEqual(exported["TPU_WORKER_ID"], "0")
        self.assertEqual(exported["TPU_WORKER_HOSTNAMES"], "10.0.1.1")
        self.assertNotIn("TPU_PROCESS_ADDRESSES", exported)

    def test_output_is_prefixed_with_the_host_its_pool_and_slice(self):
        result = self.run_launcher("node-c", ["echo", "hello"])

        self.assertEqual(
            result.stdout, "HOST node-c (pool-b, slice 1/2): hello\n"
        )

    def test_the_command_exit_code_is_kept(self):
        result = self.run_launcher("node-a", ["false"])

        self.assertNotEqual(result.returncode, 0)

    def test_a_node_without_a_role_fails(self):
        result = self.run_launcher("node-z", ["true"])

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("node-z", result.stderr)

    def test_a_slice_without_hosts_fails(self):
        slices = {
            **self.MULTI_HOST_SLICES,
            "MULTISLICE_SLICE_HOSTS": "0=10.0.0.1",
        }

        result = self.run_launcher("node-c", ["echo", "launched"], slices)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Slice 1 has no hosts", result.stderr)
        self.assertNotIn("launched", result.stdout)

    def test_a_slice_without_a_node_pool_fails(self):
        slices = {
            **self.MULTI_HOST_SLICES,
            "MULTISLICE_SLICE_POOLS": "0=pool-a",
        }

        result = self.run_launcher("node-c", ["echo", "launched"], slices)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Slice 1 has no node pool", result.stderr)
        self.assertNotIn("launched", result.stdout)


if __name__ == "__main__":
    unittest.main()
