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

import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
import termios
import unittest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "src/chs/repos/modifiers/tpu-slurm-device-check/tpu_device_check.sh"
)


class TpuDeviceCheckTest(unittest.TestCase):
    """Runs the device check on a fake /dev tree (CHS_DEV_ROOT)."""

    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.dev = Path(root) / "dev"
        (self.dev / "vfio/devices").mkdir(parents=True)

    def blocked_device(self, *, busy=False):
        """Give the shell a real character device that rejects open()."""
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        if busy:
            fcntl.ioctl(slave, termios.TIOCEXCL)
        else:
            os.fchmod(slave, 0)
        return os.ttyname(slave)

    def tpu7x_host(self, count=8, *, cdev=os.devnull, group=os.devnull):
        (self.dev / "iommu").symlink_to(cdev)
        (self.dev / "vfio/vfio").symlink_to(os.devnull)
        for i in range(count):
            (self.dev / f"vfio/devices/vfio{i}").symlink_to(cdev)
            (self.dev / f"vfio/{i}").symlink_to(group)

    def run_check(self, expected, *, limited_memlock=False):
        cmd = ["bash", SCRIPT, str(expected)]
        if limited_memlock:
            cmd = ["bash", "-c", 'ulimit -S -l 64 && exec "$@"', "bash", *cmd]
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "SLURMD_NODENAME": "tpu-0",
                "CHS_DEV_ROOT": self.dev.parent,
            },
            timeout=30,
        )

    def skip_if_root(self):
        if os.geteuid() == 0:
            self.skipTest("root can open any file")

    def test_root_only_cdevs_pass_through_usable_groups(self):
        self.skip_if_root()
        self.tpu7x_host(cdev=self.blocked_device())
        result = self.run_check(8)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(
            result.stdout,
            r"CHS-PREFLIGHT host=tpu-0 expected=8 iommufd_devices=8 "
            r"iommufd_usable=0 group_devices=8 group_usable=8 memlock=\S+",
        )

    def test_usable_cdevs_pass(self):
        self.skip_if_root()
        self.tpu7x_host(group=self.blocked_device())
        result = self.run_check(8)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("iommufd_usable=8", result.stdout)
        self.assertIn("group_usable=0", result.stdout)

    def test_unusable_devices_fail(self):
        self.skip_if_root()
        denied = self.blocked_device()
        self.tpu7x_host(cdev=denied, group=denied)
        result = self.run_check(8)
        self.assertEqual(result.returncode, 1)
        self.assertIn("can open only 0 VFIO devices", result.stderr)

    def test_too_few_devices_fail(self):
        self.tpu7x_host(count=4)
        result = self.run_check(8)
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "CHS-PREFLIGHT FAILED host=tpu-0: found 4 VFIO", result.stderr
        )

    def test_missing_iommu_fails_and_is_not_created(self):
        for i in range(8):
            (self.dev / f"vfio/devices/vfio{i}").symlink_to(os.devnull)
        result = self.run_check(8)
        self.assertEqual(result.returncode, 1)
        self.assertIn("iommufd_usable=0", result.stdout)
        self.assertFalse((self.dev / "iommu").exists())

    def test_regular_file_does_not_count_as_a_device(self):
        self.tpu7x_host(count=7)
        (self.dev / "vfio/7").touch()
        (self.dev / "vfio/devices/vfio7").touch()
        result = self.run_check(8)
        self.assertEqual(result.returncode, 1)
        self.assertIn("iommufd_usable=7", result.stdout)
        self.assertIn("group_usable=7", result.stdout)

    def test_busy_device_is_not_usable(self):
        self.skip_if_root()
        self.tpu7x_host(count=7)
        (self.dev / "vfio/7").symlink_to(self.blocked_device(busy=True))
        result = self.run_check(8)
        self.assertEqual(result.returncode, 1)
        self.assertIn("group_usable=7", result.stdout)
        self.assertIn("no leftover process holds a TPU", result.stderr)

        (self.dev / "vfio/devices/vfio7").symlink_to(os.devnull)
        self.assertEqual(self.run_check(8).returncode, 1)

    def test_limited_memlock_warns(self):
        self.tpu7x_host()
        result = self.run_check(8, limited_memlock=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "CHS-PREFLIGHT WARNING host=tpu-0: memlock limit is 64 KiB",
            result.stderr,
        )

    def test_v6e_four_devices_pass(self):
        (self.dev / "vfio/vfio").symlink_to(os.devnull)
        for i in range(4):
            (self.dev / f"vfio/{i}").symlink_to(os.devnull)
        result = self.run_check(4)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("expected=4", result.stdout)
        self.assertIn("group_usable=4", result.stdout)


if __name__ == "__main__":
    unittest.main()
