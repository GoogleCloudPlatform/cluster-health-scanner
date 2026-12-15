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
import sys
import os
import re
import importlib.util
from unittest.mock import MagicMock, call, patch

# Mock jax and jax.numpy
mock_jax = MagicMock()
mock_jnp = MagicMock()
sys.modules["jax"] = mock_jax
sys.modules["jax.numpy"] = mock_jnp

_GIB = 1024**3
# HBM `bytes_limit` reported by jax on real hosts: tpu7x (per core) and v6e.
_TPU7X_HBM_BYTES = 101724454912
_V6E_HBM_BYTES = 33546043392


def _load_app(accel_type, bytes_limit=16 * _GIB):
    """Imports tpu_hbm_stress.py fresh, as it would run on a host.

    The module sizes the burn buffer and the capacity walk from the first
    device's HBM limit at import time, so the device has to be mocked before
    the module is loaded.
    """
    os.environ["ACCELERATOR_TYPE"] = accel_type
    if "LIBTPU_INIT_ARGS" in os.environ:
        del os.environ["LIBTPU_INIT_ARGS"]

    # Other test modules swap in their own jax mock, so configure whichever
    # mock the module will import right now.
    jax = sys.modules["jax"]
    device = MagicMock()
    device.memory_stats.return_value = {"bytes_limit": bytes_limit}
    jax.local_devices.return_value = [device]
    # `import jax.numpy as jnp` binds the parent mock's attribute.
    for jnp in (sys.modules["jax.numpy"], jax.numpy):
        jnp.dtype.return_value.itemsize = 4

    # Load module manually because folder contains hyphens
    module_name = "tpu_hbm_stress"
    module_path = os.path.join(
        os.path.dirname(__file__),
        "../src/chs/tests/tpu-hbm-stress/tpu_hbm_stress.py",
    )
    module_path = os.path.abspath(module_path)

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    app = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = app
    spec.loader.exec_module(app)
    return app


class TestTpuHbmStressRegex(unittest.TestCase):
    def setUp(self):
        # FOM Regexes from application.py
        self.node_regex = re.compile(
            r"NODE:(?P<node>[a-zA-Z0-9_-]+) EVENT:MEASURE_END.*"
        )
        self.fom_regex = re.compile(
            r"NODE:.* EVENT:MEASURE_END DURATION:.*s BANDWIDTH_GBPS:(?P<bandwidth>[0-9.]+)"  # noqa: E501
        )

    def test_node_regex(self):
        log_line = "2026-08-09 03:00:00 - INFO - NODE:test-node-1 EVENT:MEASURE_END DURATION:10.50s BANDWIDTH_GBPS:15.53"  # noqa: E501
        match = self.node_regex.search(log_line)
        self.assertIsNotNone(match)
        self.assertEqual(match.group("node"), "test-node-1")

        log_line2 = (
            "NODE:tpu-worker-0 EVENT:MEASURE_END DURATION:5s BANDWIDTH_GBPS:5"
        )
        match2 = self.node_regex.search(log_line2)
        self.assertIsNotNone(match2)
        self.assertEqual(match2.group("node"), "tpu-worker-0")

        # Shouldn't match non-MEASURE_END
        log_line3 = "NODE:tpu-worker-0 EVENT:MEASURE_START"
        match3 = self.node_regex.search(log_line3)
        self.assertIsNone(match3)

    def test_bandwidth_regex(self):
        log_line = "2026-08-09 03:00:00 - INFO - NODE:test-node-1 EVENT:MEASURE_END DURATION:10.50s BANDWIDTH_GBPS:15.53"  # noqa: E501
        match = self.fom_regex.search(log_line)
        self.assertIsNotNone(match)
        self.assertEqual(match.group("bandwidth"), "15.53")


class TestTpuHbmStressApp(unittest.TestCase):
    def load_app_with_env(self, accel_type, bytes_limit=16 * _GIB):
        return _load_app(accel_type, bytes_limit)

    def test_v6e_env_vars(self):
        self.load_app_with_env("v6e-256")
        self.assertIn(
            "--xla_tpu_dvfs_p_state=3", os.environ["LIBTPU_INIT_ARGS"]
        )
        self.assertIn(
            "--xla_tpu_scoped_vmem_limit_kib=65536",
            os.environ["LIBTPU_INIT_ARGS"],
        )
        self.assertIn(
            "--megascale_error_reporter_abort_on_hang=true",
            os.environ["LIBTPU_INIT_ARGS"],
        )
        self.assertNotIn(
            "--tpu_link_up_check_timeout", os.environ["LIBTPU_INIT_ARGS"]
        )
        self.assertIn(
            "--xla_jf_bounds_check=false", os.environ["LIBTPU_INIT_ARGS"]
        )

    def test_v5e_env_vars(self):
        self.load_app_with_env("v5e-256")
        self.assertIn(
            "--xla_tpu_dvfs_p_state=3", os.environ["LIBTPU_INIT_ARGS"]
        )

    def test_ct6e_env_vars(self):
        self.load_app_with_env("ct6e-256")
        self.assertIn(
            "--xla_tpu_dvfs_p_state=3", os.environ["LIBTPU_INIT_ARGS"]
        )

    def test_v4_env_vars(self):
        self.load_app_with_env("v4-128")
        self.assertIn(
            "--xla_tpu_dvfs_p_state=7", os.environ["LIBTPU_INIT_ARGS"]
        )

    def test_v5p_env_vars(self):
        self.load_app_with_env("v5p-256")
        self.assertIn(
            "--xla_tpu_dvfs_p_state=7", os.environ["LIBTPU_INIT_ARGS"]
        )

    def test_measured_burn_leaves_the_original_data_in_place(self):
        app = self.load_app_with_env("v4-128")
        self.assertEqual(
            2 * app.NUM_BURN_ROUND_TRIPS, app.NUM_ITERATIONS_MEASURE
        )

    def test_burn_loop_iteration_count_is_static(self):
        app = self.load_app_with_env("v4-128")
        burn_loop_jit = [
            jit_call
            for jit_call in app.jax.jit.call_args_list
            if jit_call.args[0].__name__ == "_hbm_burn_device_loop"
        ][-1]
        self.assertEqual((1,), burn_loop_jit.kwargs.get("static_argnums"))
        self.assertNotIn("donate_argnums", burn_loop_jit.kwargs)

    def _record_burn_order(self):
        app = self.load_app_with_env("v4-128")
        app.jax.local_devices.return_value = [MagicMock()]
        app.jax.process_index.return_value = 0
        app.count_mismatches_both_polarities = MagicMock(return_value=0)
        app.capacity_walk = MagicMock(return_value=0)
        events = []
        burns = {
            app.NUM_ITERATIONS_WARMUP: MagicMock(
                side_effect=lambda a: events.append("warmup")
            ),
            app.NUM_ITERATIONS_MEASURE: MagicMock(
                side_effect=lambda a: events.append("measure")
            ),
        }

        def compile_hbm_burn(a, num_iters):
            events.append(("compile", num_iters))
            return burns[num_iters]

        def clock():
            events.append("clock")
            return float(len(events))

        app.compile_hbm_burn = MagicMock(side_effect=compile_hbm_burn)
        with (
            patch.object(app, "time") as mock_time,
            patch.object(app.logging, "info"),
            patch.object(app.logging, "error"),
        ):
            mock_time.time.side_effect = clock
            app.main()
        return app, events, burns

    def test_measured_burn_is_one_precompiled_call(self):
        app, events, burns = self._record_burn_order()
        self.assertEqual(
            [
                ("compile", app.NUM_ITERATIONS_WARMUP),
                ("compile", app.NUM_ITERATIONS_MEASURE),
                "warmup",
                "clock",
                "measure",
                "clock",
            ],
            events,
        )
        burns[app.NUM_ITERATIONS_MEASURE].assert_called_once()

    def _run_main(self, app, burn_mismatches=0, walk_mismatches=0):
        app.jax.process_index.return_value = 0
        app.compile_hbm_burn = MagicMock(
            return_value=MagicMock(return_value="mock_outputs")
        )
        app.count_mismatches_both_polarities = MagicMock(
            return_value=burn_mismatches
        )
        app.capacity_walk = MagicMock(return_value=walk_mismatches)
        with (
            patch.dict(os.environ, {"MY_NODE_NAME": "node-1"}),
            patch.object(app.logging, "info") as mock_info,
            patch.object(app.logging, "error") as mock_error,
        ):
            app.main()
        return (
            [c.args[0] for c in mock_info.call_args_list],
            [c.args[0] for c in mock_error.call_args_list],
        )

    def test_main_pass(self):
        app = self.load_app_with_env("v4-128")
        app.jax.local_devices.return_value = [MagicMock()]

        info, errors = self._run_main(app)

        self.assertEqual([], errors)
        self.assertTrue(any("STRESS_PASS" in line for line in info))
        self.assertIn("NODE:node-1 EVENT:HBM_MISMATCHES BURN:0 WALK:0", info)

    def test_burn_buffer_is_regenerated_on_every_device(self):
        app = self.load_app_with_env("v4-128")
        app.jax.local_devices.return_value = [MagicMock(), MagicMock()]
        app.random_words_on_every_device = MagicMock(return_value="burn")

        self._run_main(app)

        app.random_words_on_every_device.assert_called_once_with(
            app.BURN_DATA_STREAM, app.NUM_ELEMENTS
        )
        app.count_mismatches_both_polarities.assert_called_once_with(
            ["mock_outputs"], [app.BURN_DATA_STREAM]
        )
        app.capacity_walk.assert_called_once_with()

    def test_verification_runs_regardless_of_chs_experimental(self):
        for value in (None, "false"):
            with self.subTest(CHS_EXPERIMENTAL=value), patch.dict(os.environ):
                os.environ.pop("CHS_EXPERIMENTAL", None)
                if value is not None:
                    os.environ["CHS_EXPERIMENTAL"] = value
                app = self.load_app_with_env("v4-128")
                app.jax.local_devices.return_value = [MagicMock()]

                info, _ = self._run_main(app)

                app.capacity_walk.assert_called_once_with()
                self.assertTrue(
                    any("EVENT:HBM_MISMATCHES" in line for line in info)
                )

    def test_burn_mismatch_fails(self):
        app = self.load_app_with_env("v4-128")
        app.jax.local_devices.return_value = [MagicMock(), MagicMock()]

        info, errors = self._run_main(app, burn_mismatches=1)

        self.assertEqual(
            ["NODE:node-1 EVENT:STRESS_FAIL. SDC (Bit flips) Detected"],
            errors,
        )
        self.assertIn("NODE:node-1 EVENT:HBM_MISMATCHES BURN:1 WALK:0", info)
        self.assertFalse(any("EVENT:MEASURE_END" in line for line in info))

    def test_walk_mismatch_alone_fails(self):
        app = self.load_app_with_env("v4-128")
        app.jax.local_devices.return_value = [MagicMock()]

        info, errors = self._run_main(app, walk_mismatches=4096)

        self.assertEqual(
            ["NODE:node-1 EVENT:STRESS_FAIL. SDC (Bit flips) Detected"],
            errors,
        )
        self.assertIn("NODE:node-1 EVENT:HBM_MISMATCHES BURN:0 WALK:4096", info)


class TestTpuHbmStressSizing(unittest.TestCase):
    def test_burn_buffer_is_a_power_of_two_under_a_fifth_of_hbm(self):
        app = _load_app("v4-128", bytes_limit=16 * _GIB)

        self.assertEqual(2**29, app.NUM_ELEMENTS)  # 2 GiB of uint32 words
        self.assertLessEqual(app.NUM_ELEMENTS * 4, 0.2 * 16 * _GIB)
        self.assertGreater(app.NUM_ELEMENTS * 8, 0.2 * 16 * _GIB)

    def test_walk_chunk_is_one_gib_of_uint32_words(self):
        app = _load_app("v4-128")

        self.assertEqual(_GIB, app.WALK_CHUNK_BYTES)
        self.assertEqual(2**28, app.WALK_CHUNK_WORDS)

    def test_walk_chunk_count_matches_the_hosts_hbm(self):
        for machine, bytes_limit, expected in (
            ("16 GiB", 16 * _GIB, 12),
            ("v6e", _V6E_HBM_BYTES, 26),
            ("tpu7x", _TPU7X_HBM_BYTES, 83),
        ):
            with self.subTest(machine=machine):
                app = _load_app("v4-128", bytes_limit=bytes_limit)
                self.assertEqual(expected, app.walk_chunk_count())

    def test_walk_and_its_scratch_chunks_stay_under_the_peak_fraction(self):
        for bytes_limit in (16 * _GIB, _V6E_HBM_BYTES, _TPU7X_HBM_BYTES):
            with self.subTest(bytes_limit=bytes_limit):
                app = _load_app("v4-128", bytes_limit=bytes_limit)
                peak_bytes = (
                    app.walk_chunk_count() + app.WALK_VERIFY_TEMP_CHUNKS
                ) * app.WALK_CHUNK_BYTES
                self.assertLessEqual(
                    peak_bytes, app.WALK_PEAK_FRACTION_OF_LIMIT * bytes_limit
                )
                self.assertGreater(
                    peak_bytes + app.WALK_CHUNK_BYTES,
                    app.WALK_PEAK_FRACTION_OF_LIMIT * bytes_limit,
                )


class TestHbmVerification(unittest.TestCase):
    """Direct tests of the burn verification and the capacity walk."""

    def setUp(self):
        self.app = _load_app("v4-128", bytes_limit=16 * _GIB)
        self.app._invert_in_place = MagicMock(side_effect=lambda buf: f"~{buf}")

    def _count_mismatches(self, counts, buffers, streams):
        self.app.count_mismatches_per_device = MagicMock(
            side_effect=lambda buf, stream, inverted: counts[(buf, inverted)]
        )
        with patch.object(self.app.jax, "device_get", side_effect=lambda x: x):
            return self.app.count_mismatches_both_polarities(buffers, streams)

    def test_counts_mismatches_in_both_polarities(self):
        counts = {
            ("buf-a", False): 3,
            ("buf-b", False): 0,
            ("~buf-a", True): 0,
            ("~buf-b", True): 5,
        }

        total = self._count_mismatches(counts, ["buf-a", "buf-b"], [7, 8])

        self.assertEqual(8, total)
        self.assertEqual(
            [
                call("buf-a", 7, inverted=False),
                call("buf-b", 8, inverted=False),
                call("~buf-a", 7, inverted=True),
                call("~buf-b", 8, inverted=True),
            ],
            self.app.count_mismatches_per_device.call_args_list,
        )

    def test_inverted_pass_checks_the_inverted_buffers(self):
        counts = {("buf", False): 0, ("~buf", True): 2}

        self.assertEqual(2, self._count_mismatches(counts, ["buf"], [1]))
        self.app._invert_in_place.assert_called_once_with("buf")

    def test_clean_memory_has_no_mismatches(self):
        counts = {("buf", False): 0, ("~buf", True): 0}

        self.assertEqual(0, self._count_mismatches(counts, ["buf"], [1]))

    def test_capacity_walk_verifies_every_chunk_after_the_burn_stream(self):
        app = self.app
        app.random_words_on_every_device = MagicMock(
            side_effect=lambda stream, words: f"chunk-{stream}"
        )
        app.count_mismatches_both_polarities = MagicMock(return_value=4096)
        expected_streams = list(range(1, 13))  # 12 chunks for 16 GiB

        self.assertEqual(4096, app.capacity_walk())

        self.assertEqual(
            [call(stream, app.WALK_CHUNK_WORDS) for stream in expected_streams],
            app.random_words_on_every_device.call_args_list,
        )
        (chunks, streams), _ = app.count_mismatches_both_polarities.call_args
        self.assertEqual(expected_streams, list(streams))
        self.assertNotIn(app.BURN_DATA_STREAM, streams)
        self.assertEqual(
            [f"chunk-{stream}" for stream in expected_streams], chunks
        )


if __name__ == "__main__":
    unittest.main()
