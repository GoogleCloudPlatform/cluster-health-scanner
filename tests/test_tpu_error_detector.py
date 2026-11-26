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

import ast
import os
import re
import unittest


class TestTpuErrorDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os

        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        cls.modifier_path = os.path.join(
            project_root,
            "src",
            "chs",
            "repos",
            "modifiers",
            "tpu-error-detector",
            "modifier.py",
        )

        # Read the file content
        with open(cls.modifier_path, "r") as f:
            cls.content = f.read()

        # Extract regexes
        cls.oom_regex = cls.extract_regex("TPU OOM Error Detected")
        cls.host_mem_regex = cls.extract_regex("Host Memory Error Detected")
        cls.sdc_regex = cls.extract_regex("TPU SDC Error Detected")
        cls.hardware_regex = cls.extract_regex(
            "TPU Hardware / Driver / Network Error Detected"
        )
        cls.comp_regex = cls.extract_regex("TPU/XLA Compilation Error Detected")
        cls.profiler_regex = cls.extract_regex("Profiler Error Detected")
        cls.env_config_regex = cls.extract_regex(
            "TPU Environment / Configuration Error Detected"
        )
        cls.bench_fail_regex = cls.extract_regex(
            "TPU Benchmark Failure Detected"
        )

    @classmethod
    def extract_regex(cls, name):
        pattern = (
            rf'figure_of_merit\(\s*"{name}",\s*'
            r'fom_regex=r"((?:\(\?i\))?\(\?P<[^>]+>[^"]+\))"'
        )
        match = re.search(pattern, cls.content, re.DOTALL)
        if match:
            return match.group(1)
        raise ValueError(f"Could not find regex for {name}")

    def test_oom_regex(self):
        regex = self.oom_regex
        self.assertTrue(re.match(regex, "jax.errors.ResourceExhaustedError"))
        self.assertTrue(re.match(regex, "Resource exhausted during allocation"))
        self.assertTrue(
            re.match(regex, "[node-1] Resource exhausted: Out of memory")
        )
        self.assertTrue(re.match(regex, "Out of memory on device"))
        self.assertFalse(re.match(regex, "Normal allocation succeeded"))

    def test_host_mem_regex(self):
        regex = self.host_mem_regex
        self.assertTrue(re.match(regex, "MemoryError"))
        self.assertTrue(re.match(regex, "Killed"))
        self.assertTrue(
            re.match(regex, "[node-2] Host process Killed by OOM-killer")
        )
        self.assertFalse(re.match(regex, "Memory usage is 10%"))

    def test_sdc_regex(self):
        regex = self.sdc_regex
        self.assertTrue(
            re.match(
                regex, "Host: n1 | Axis: X | FAILED: SDC (Bit flips) Detected"
            )
        )
        self.assertTrue(
            re.match(
                regex,
                "ERROR:root:CHECKSUM MISMATCH within host 0: local diverging",
            )
        )
        self.assertTrue(
            re.match(
                regex,
                "ERROR:root:Checksum check incomplete: 7 of 8 expected devices",
            )
        )
        self.assertTrue(
            re.match(
                regex,
                "ERROR:root:Degenerate chain result (inf/NaN or all zeros)",
            )
        )
        self.assertTrue(
            re.match(regex, "ERROR:root:Degenerate result detected")
        )
        self.assertFalse(re.match(regex, "TPU initialized successfully"))

    def test_hardware_regex(self):
        regex = self.hardware_regex
        failure = "HOST tpu-0: CHS-PREFLIGHT FAILED host=tpu-0: found 0 VFIO"
        match = re.match(regex, failure)
        self.assertIsNotNone(match)
        self.assertEqual(match["hardware_error"], failure)
        self.assertFalse(
            re.match(regex, "CHS-PREFLIGHT host=tpu-0 expected=8 memlock=64")
        )
        self.assertFalse(
            re.match(regex, "CHS-PREFLIGHT WARNING host=tpu-0: memlock limit")
        )
        self.assertTrue(re.match(regex, "TPU device reset"))
        self.assertTrue(re.match(regex, "Hardware error occurred"))
        self.assertTrue(re.match(regex, "Failed to initialize PJRT client"))
        self.assertTrue(re.match(regex, "PjRtClient initialization failed"))
        self.assertTrue(re.match(regex, "ICI link failure detected"))
        self.assertTrue(
            re.match(
                regex,
                "Check failed: vf_helper_->TearDownMesh() is OK "
                "(INTERNAL: GRPC_ERROR error message: STOP_SESSION failed",
            )
        )
        self.assertFalse(re.match(regex, "Collective operation timed out"))
        self.assertFalse(re.match(regex, "ERROR: libtpu not found."))
        self.assertFalse(
            re.match(
                regex,
                "PermissionError: [Errno 13] Permission denied: '/dev/vfio/0'",
            )
        )
        self.assertFalse(
            re.match(
                regex,
                "ERROR:root:CHECKSUM MISMATCH within host 0: local diverging",
            )
        )
        self.assertFalse(re.match(regex, "TPU initialized successfully"))

    def test_comp_regex(self):
        regex = self.comp_regex
        self.assertTrue(
            re.match(regex, "jax.errors.XlaRuntimeError: compilation failed")
        )
        self.assertTrue(re.match(regex, "XLA compiler failure"))
        self.assertTrue(re.match(regex, "failed to compile graph"))
        self.assertTrue(
            re.match(regex, "Mesh geometry does not match physical devices")
        )
        self.assertFalse(
            re.match(regex, "TypeError: unsupported operand type(s)")
        )
        self.assertFalse(re.match(regex, "Compilation succeeded in 1.2s"))

    def test_profiler_regex(self):
        regex = self.profiler_regex
        self.assertTrue(re.match(regex, "Failed to start profiler"))
        self.assertTrue(
            re.match(regex, "profiler runtime error: already running")
        )
        self.assertTrue(
            re.match(regex, "permission error writing to trace directory")
        )
        self.assertFalse(re.match(regex, "Profiler finished trace"))

    def test_env_config_regex(self):
        regex = self.env_config_regex
        self.assertTrue(
            re.match(regex, "libtpu version: N/A (incompatible environment)")
        )
        self.assertTrue(re.match(regex, "tpu-info: No such file or directory"))
        self.assertTrue(re.match(regex, "ERROR: libtpu not found."))
        self.assertTrue(
            re.match(
                regex,
                "PermissionError: [Errno 13] Permission denied: '/dev/vfio/0'",
            )
        )
        self.assertTrue(
            re.match(
                regex,
                "PermissionError: [Errno 13] Permission denied: '/dev/accel0'",
            )
        )
        self.assertTrue(
            re.match(regex, "TypeError: unsupported operand type(s)")
        )
        self.assertFalse(re.match(regex, "libtpu version: 0.0.24"))

    def test_bench_fail_regex(self):
        regex = self.bench_fail_regex
        self.assertTrue(
            re.match(regex, "Benchmark 'gemm' failed: ResourceExhaustedError")
        )
        self.assertTrue(
            re.match(
                regex,
                "HOST node-1: Benchmark 'host_to_device' failed:"
                " 'Failed to initialize PJRT client'",
            )
        )
        self.assertFalse(
            re.match(regex, "Benchmark func failed: ResourceExhaustedError")
        )
        self.assertFalse(re.match(regex, "Success [1/1] gemm. Metrics: {}"))

    def test_every_stress_script_logs_sdc_in_the_spelling_detected(self):
        tests_dir = os.path.join(
            os.path.dirname(os.path.dirname(self.modifier_path)),
            os.pardir,
            os.pardir,
            "tests",
        )
        for test in ("hbm", "compute", "network"):
            script = os.path.join(
                tests_dir, f"tpu-{test}-stress", f"tpu_{test}_stress.py"
            )
            with self.subTest(script=script):
                error_texts = _logged_error_texts(script)
                self.assertTrue(
                    any(re.match(self.sdc_regex, text) for text in error_texts),
                    error_texts,
                )


def _logged_error_texts(script_path):
    with open(script_path) as f:
        tree = ast.parse(f.read())
    texts = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "error"
            and node.args
        ):
            message = node.args[0]
            parts = (
                message.values
                if isinstance(message, ast.JoinedStr)
                else [message]
            )
            texts.append(
                "".join(
                    p.value if isinstance(p, ast.Constant) else "x"
                    for p in parts
                )
            )
    return texts


if __name__ == "__main__":
    unittest.main()
