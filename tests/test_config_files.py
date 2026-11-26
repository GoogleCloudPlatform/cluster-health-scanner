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

"""Consistency checks on the shipped platform, config and threshold files."""

import collections
import itertools
import pathlib
import unittest

from chs import resources
from chs.testkit import build_catalog, build_thresholds
from chs.testkit import config as chs_config
from chs.testkit import loader
from chs.testkit import spec
from chs.testkit import thresholds as chs_thresholds

PLATFORMS_DIR = pathlib.Path(chs_config.PLATFORMS_ROOT)
TESTS_DIR = pathlib.Path(chs_config.TESTS_ROOT)

TPU_MACHINES = ("ct6e-standard-4t", "tpu7x-standard-4t")

SCHEDULER_ONLY_MODIFIERS = {
    "gpu-persistence-mode": {"kubernetes", "standalone"},
    "pyxis-enroot": {"slurm"},
    "tpu-slurm-device-check": {"slurm"},
}

SCHEDULERS = set(chs_config.SCHEDULERS)
DOMAIN_TYPES = set(chs_config.DOMAIN_TYPES)
SECTIONS = {"variables", "env_vars", "modifiers", "success_criteria"}
TOP_LEVEL_KEYS = {"enabled", "platforms", "defaults", "machines"}
THRESHOLD_TYPES = {"min", "relative", "scalar"}


def _supported_combinations():
    """Returns (test, machine_type, scheduler) for each supported setup."""
    return [
        (test_name, machine, scheduler)
        for test_name in loader.available_tests()
        for scheduler, machine in sorted(
            chs_config.supported_platforms(
                chs_config.load_test_config(test_name)
            )
        )
    ]


def _benchmarks_named_in(config):
    if isinstance(config, dict):
        names = set()
        for key, value in config.items():
            if key in (
                "benchmarks_yaml_file",
                "benchmarks_yaml_d2h_file",
            ) and isinstance(value, str):
                names.add(value)
            else:
                names |= _benchmarks_named_in(value)
        return names
    if isinstance(config, list):
        return set().union(*(_benchmarks_named_in(item) for item in config))
    return set()


def _benchmarks_chosen_by(plugin):
    names = {plugin.benchmark_config} if plugin.benchmark_config else set()
    if getattr(plugin, "benchmark_config_d2h", None):
        names.add(plugin.benchmark_config_d2h)
    request = spec.TestRequest(variables={}, base_prefix="chs-test")
    for workload in plugin.default_workloads:
        variables = {}
        plugin.prepare_variables(variables, workload, request)
        if variables.get("benchmarks_yaml_file"):
            names.add(variables["benchmarks_yaml_file"])
        if variables.get("benchmarks_yaml_d2h_file"):
            names.add(variables["benchmarks_yaml_d2h_file"])
    return names


def _benchmarks_used_by(test_name):
    return _benchmarks_chosen_by(
        loader.load_plugin(test_name)
    ) | _benchmarks_named_in(chs_config.load_test_config(test_name))


class PlatformFilesTest(unittest.TestCase):
    def test_every_platform_file_is_used_by_a_test(self):
        declared = {machine for _, machine, _ in _supported_combinations()}
        on_disk = {path.stem for path in PLATFORMS_DIR.glob("*.yaml")}

        self.assertEqual(on_disk, declared)

    def test_slurm_tpu_support_matrix(self):
        common = {
            "tpu-collectives",
            "tpu-compute-stress",
            "tpu-gemm",
            "tpu-hbm",
            "tpu-hbm-stress",
            "tpu-host-device",
            "tpu-info",
            "tpu-network-stress",
        }
        expected = set(itertools.product(common, TPU_MACHINES))
        expected.add(("tpu-gemm-pulse", "tpu7x-standard-4t"))
        actual = {
            (test, machine)
            for test, machine, scheduler in _supported_combinations()
            if scheduler == "slurm" and resources.is_tpu(machine)
        }
        self.assertEqual(actual, expected)


class TestConfigFilesTest(unittest.TestCase):
    def test_machines_blocks_only_name_declared_machines(self):
        for test_name in loader.available_tests():
            config = chs_config.load_test_config(test_name)
            declared = {
                machine for _, machine in chs_config.supported_platforms(config)
            }
            with self.subTest(test=test_name):
                self.assertLessEqual(set(config.get("machines", {})), declared)

    def test_scheduler_restrictions_leave_out_a_supported_scheduler(self):
        """A restriction listing every scheduler should be a bare name."""
        for test_name in loader.available_tests():
            config = chs_config.load_test_config(test_name)
            for entry in config["platforms"]:
                if isinstance(entry, str):
                    continue
                ((machine, schedulers),) = entry.items()
                platform = chs_config.load_platform(machine)
                with self.subTest(test=test_name, machine=machine):
                    self.assertLess(
                        set(schedulers), set(platform["schedulers"])
                    )

    def test_scheduler_overrides_differ_from_the_defaults(self):
        for test_name in loader.available_tests():
            defaults = chs_config.load_test_config(test_name).get(
                "defaults", {}
            )
            for scheduler in chs_config.SCHEDULERS:
                for section, values in defaults.get(scheduler, {}).items():
                    if not isinstance(values, dict):
                        continue
                    for key, value in values.items():
                        with self.subTest(
                            test=test_name, scheduler=scheduler, key=key
                        ):
                            self.assertNotEqual(
                                defaults.get(section, {}).get(key, object()),
                                value,
                            )


class ResolveShippedFilesTest(unittest.TestCase):
    def test_every_supported_combination_resolves(self):
        combinations = _supported_combinations()
        self.assertTrue(combinations)
        for test_name, machine, scheduler in combinations:
            for domain_type in (None, *chs_config.DOMAIN_TYPES):
                with self.subTest(
                    test=test_name,
                    machine=machine,
                    scheduler=scheduler,
                    domain=domain_type,
                ):
                    chs_config.resolve_test(
                        test_name, machine, scheduler, domain_type
                    )

    def test_standalone_container_tests_get_an_image(self):
        for test_name, machine, scheduler in _supported_combinations():
            if scheduler != "standalone":
                continue
            resolved = chs_config.resolve_test(test_name, machine, scheduler)
            with self.subTest(test=test_name, machine=machine):
                if resolved["variables"].get("runtime") == "tpu":
                    self.assertIsNone(
                        resolved["variables"].get("container_image")
                    )
                else:
                    self.assertTrue(
                        resolved["variables"].get("container_image")
                    )

    def test_standalone_containers_match_their_kubernetes_pods(self):
        """Standalone repeats the K8s pod's image, workdir and MPI command."""
        combinations = set(_supported_combinations())
        for test_name, machine, scheduler in combinations:
            if scheduler != "standalone":
                continue
            standalone = chs_config.resolve_test(test_name, machine, scheduler)
            if standalone["variables"].get("runtime") == "tpu":
                continue
            with self.subTest(test=test_name, machine=machine):
                self.assertEqual(
                    standalone["variables"].get("privileged"), "true"
                )
                self.assertIn((test_name, machine, "kubernetes"), combinations)
                k8s = chs_config.resolve_test(test_name, machine, "kubernetes")
                k8s_modifiers = {m["name"] for m in k8s["modifiers"]}
                if "gpu-persistence-mode" in k8s_modifiers:
                    self.assertIn(
                        "gpu-persistence-mode",
                        {m["name"] for m in standalone["modifiers"]},
                    )
                for key in ("container_image", "app_workdir", "mpi_command"):
                    # Unset and '' both leave the scheduler template's ''.
                    self.assertEqual(
                        standalone["variables"].get(key) or "",
                        k8s["variables"].get(key) or "",
                        key,
                    )

    def test_standalone_gets_no_tpu_env_modifier(self):
        """The native runner sets a standalone test's TPU environment."""
        for test_name, machine, scheduler in _supported_combinations():
            if scheduler != "standalone":
                continue
            resolved = chs_config.resolve_test(test_name, machine, scheduler)
            with self.subTest(test=test_name, machine=machine):
                self.assertNotIn(
                    "tpu-node-local-init",
                    {m["name"] for m in resolved.get("modifiers", [])},
                )

    def test_tpu_env_modifier_stays_on_cluster_schedulers(self):
        tests = ("tpu-info", "tpu-compute-stress", "tpu-hbm-stress")
        for test, machine, scheduler in itertools.product(
            tests, TPU_MACHINES, ("kubernetes", "slurm")
        ):
            with self.subTest(test=test, machine=machine, scheduler=scheduler):
                resolved = chs_config.resolve_test(test, machine, scheduler)
                self.assertIn(
                    "tpu-node-local-init",
                    {m["name"] for m in resolved["modifiers"]},
                )

    def test_slurm_tpu_tests_use_the_wrapper(self):
        for app in TESTS_DIR.glob("tpu-*/*.py"):
            with self.subTest(app=app):
                self.assertNotRegex(app.read_text(), r"\bsrun\s+[-{$]")
        slurm_tpu_tests = set()
        for test_name, machine, scheduler in _supported_combinations():
            if scheduler != "slurm" or not resources.is_tpu(machine):
                continue
            slurm_tpu_tests.add(test_name)
            with self.subTest(test=test_name, machine=machine):
                resolved = chs_config.resolve_test(
                    test_name, machine, scheduler
                )
                variables = resolved["variables"]
                self.assertEqual(
                    variables["container_name"], "{chs_container_name}"
                )
                self.assertEqual(
                    variables["container_uri"], "{chs_container_uri}"
                )
                wrapper = variables["tpu_run_wrapper"]
                self.assertTrue(
                    wrapper.startswith(
                        "bash chs_tpu_srun.sh {srun_args} /bin/bash -c "
                    ),
                    wrapper,
                )
                self.assertIn("CHS_POD_NODE:$SLURMD_NODENAME", wrapper)
                self.assertIn(
                    "bash chs_tpu_device_check.sh "
                    '{tpu_vfio_devices_per_node} && exec "$@"',
                    wrapper,
                )
                if test_name == "tpu-compute-stress":
                    self.assertIn("max_p_state", variables)
        for test_name in sorted(slurm_tpu_tests):
            app = TESTS_DIR / test_name / "application.py"
            with self.subTest(test=test_name, app=app):
                self.assertIn("{tpu_run_wrapper}", app.read_text())

    def test_scheduler_only_modifiers_stay_on_their_scheduler(self):
        for test_name, machine, scheduler in _supported_combinations():
            resolved = chs_config.resolve_test(test_name, machine, scheduler)
            names = {m["name"] for m in resolved.get("modifiers", [])}
            with self.subTest(
                test=test_name, machine=machine, scheduler=scheduler
            ):
                if scheduler == "slurm" and resources.is_tpu(machine):
                    self.assertIn("pyxis-enroot", names)
                    self.assertIn("tpu-slurm-device-check", names)
                for name, only_on in SCHEDULER_ONLY_MODIFIERS.items():
                    if scheduler not in only_on:
                        self.assertNotIn(name, names)

    def test_a4x_nccl_tests_get_a_compute_domain(self):
        """NCCL on A4X needs a ComputeDomain for IMEX.

        Without it, cross-node MNNVL/NVLS setup fails with CUDA error 801.
        """
        for test_name in (
            "nccl-single-node",
            "nccl-cluster",
            "nccl-pairwise",
            "nccl-domain",
        ):
            for domain_type in (None, *chs_config.DOMAIN_TYPES):
                resolved = chs_config.resolve_test(
                    test_name, "a4x-highgpu-4g", "kubernetes", domain_type
                )
                with self.subTest(test=test_name, domain=domain_type):
                    self.assertIn(
                        "kind: ComputeDomain",
                        resolved["variables"]["custom_resources_yaml"],
                    )


class KnownKeysTest(unittest.TestCase):
    """Catches typos such as 'varaibles:' that resolve would ignore."""

    def test_test_configs_use_known_keys(self):
        for test_name in loader.available_tests():
            config = chs_config.load_test_config(test_name)
            with self.subTest(test=test_name):
                self.assertLessEqual(set(config), TOP_LEVEL_KEYS)
                for block in (
                    config.get("defaults", {}),
                    *config.get("machines", {}).values(),
                ):
                    self.assertLessEqual(
                        set(block), SECTIONS | SCHEDULERS | DOMAIN_TYPES
                    )
                    scopes = [block]
                    for scheduler in SCHEDULERS & set(block):
                        self.assertLessEqual(
                            set(block[scheduler]), SECTIONS | DOMAIN_TYPES
                        )
                        scopes.append(block[scheduler])
                    for scope in scopes:
                        for domain_type in DOMAIN_TYPES & set(scope):
                            self.assertLessEqual(
                                set(scope[domain_type]), {"variables"}
                            )

    def test_platform_files_use_known_keys(self):
        for path in PLATFORMS_DIR.glob("*.yaml"):
            platform = chs_config.load_platform(path.stem)
            with self.subTest(machine_type=path.stem):
                self.assertLessEqual(
                    set(platform), {"schedulers", "variables"} | SCHEDULERS
                )
                self.assertLessEqual(set(platform["schedulers"]), SCHEDULERS)
                for scheduler in SCHEDULERS & set(platform):
                    self.assertLessEqual(
                        set(platform[scheduler]), {"variables"}
                    )

    def test_threshold_files_use_known_types_and_machine_types(self):
        for test_name in loader.available_tests():
            thresholds = chs_thresholds.load_test_thresholds(test_name)
            if not thresholds:
                continue
            machine_types = {
                machine_type
                for _, machine_type in chs_config.supported_platforms(
                    chs_config.load_test_config(test_name)
                )
            }
            with self.subTest(test=test_name):
                self.assertIn(thresholds["type"], THRESHOLD_TYPES)
                self.assertLessEqual(
                    set(thresholds) - {"type"}, machine_types | {"default"}
                )


class CatalogTest(unittest.TestCase):
    def test_the_catalog_lists_exactly_the_enabled_tests(self):
        enabled = {test_name for test_name, _ in loader.enabled_tests()}

        self.assertEqual(
            enabled, {entry["name"] for entry in build_catalog()["tests"]}
        )


class BenchmarkInputTest(unittest.TestCase):
    def test_every_benchmark_input_a_test_uses_exists(self):
        for test_name in loader.available_tests():
            benchmarks_dir = loader.load_plugin(test_name).benchmarks_dir
            for name in _benchmarks_used_by(test_name):
                with self.subTest(test=test_name, input=name):
                    self.assertTrue(
                        pathlib.Path(benchmarks_dir, name).is_file()
                    )

    def test_every_shipped_benchmark_input_is_used(self):
        used = collections.defaultdict(set)
        for test_name in loader.available_tests():
            benchmarks_dir = loader.load_plugin(test_name).benchmarks_dir
            used[pathlib.Path(benchmarks_dir).resolve()] |= _benchmarks_used_by(
                test_name
            )

        benchmark_dirs = sorted(TESTS_DIR.glob("*/benchmarks"))
        self.assertTrue(benchmark_dirs)
        for benchmarks in benchmark_dirs:
            on_disk = {
                str(path.relative_to(benchmarks))
                for path in benchmarks.rglob("*.yaml")
            }
            with self.subTest(directory=benchmarks.parent.name):
                self.assertEqual(set(), on_disk - used[benchmarks.resolve()])


class ThresholdsTest(unittest.TestCase):
    def test_every_enabled_threshold_file_reaches_the_assembled_map(self):
        expected = {
            test_name
            for test_name, _ in loader.enabled_tests()
            if chs_thresholds.load_test_thresholds(test_name)
        }

        published = {
            test_name
            for tests in build_thresholds().values()
            for test_name in tests
        }

        self.assertEqual(expected, published)


if __name__ == "__main__":
    unittest.main()
