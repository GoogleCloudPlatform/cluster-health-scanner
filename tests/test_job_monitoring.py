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

import threading
import unittest
from unittest.mock import ANY, MagicMock, patch

from chs.exceptions import ChsSchedulerException
from chs.ramble_manager import RambleManager  # noqa: E402
from chs.schedulers.slurm import SlurmScheduler  # noqa: E402
from chs.utils.lifecycle import JobState, ReasonCode


class TestJobMonitoring(unittest.TestCase):
    def setUp(self):
        self.mock_run_command = MagicMock()
        with patch("os.path.exists", return_value=True), patch("os.makedirs"):
            self.manager = RambleManager(
                base_dir="/tmp/test_workspaces",
                workspace_name="test_run",
                run_command=self.mock_run_command,
            )
        self.enterContext(
            patch.object(
                self.manager, "get_scheduler_type", return_value="kubernetes"
            )
        )

    @patch("os.listdir")
    @patch("os.path.exists")
    def test_map_jobs_to_log_paths(
        self,
        mock_exists,
        mock_listdir,
    ):
        self.manager._app_data = MagicMock()
        self.manager._app_data.get_run.return_value = {
            "job_entries": {
                "job-123": {
                    "status": "PENDING",
                    "experiment_dir": "/tmp/workspaces/exp1",
                }
            }
        }
        mock_exists.return_value = True
        mock_listdir.return_value = ["job-123.out", "execute.log"]

        mapping = self.manager._map_jobs_to_log_paths()

        self.assertEqual(
            mapping,
            {"job-123": ("/tmp/workspaces/exp1/job-123.out")},
        )

    @patch("time.sleep")
    @patch("chs.ramble_manager.get_scheduler")
    def test_monitor_jobs_fetches_logs_kubernetes(
        self, mock_get_scheduler, mock_sleep
    ):
        # Setup
        mock_scheduler = MagicMock()
        mock_get_scheduler.return_value = mock_scheduler

        with (
            patch.object(
                self.manager, "get_job_ids", return_value=["job-1", "job-2"]
            ),
            patch.object(
                self.manager,
                "_map_jobs_to_log_paths",
                return_value={
                    "job-1": "/path/to/job-1.log",
                    "job-2": "/path/to/job-2.log",
                },
            ),
        ):
            # Mock job completion (job-1 running -> completed, job-2 completed)
            mock_scheduler.poll_jobs.side_effect = [
                {"job-1": JobState("RUNNING"), "job-2": JobState("COMPLETED")},
                {"job-1": JobState("COMPLETED")},
            ]

            # Execute
            self.manager._monitor_jobs(MagicMock(), poll_interval=1, tier=None)

            # Verify calls
            mock_scheduler.fetch_job_log.assert_any_call(
                "job-2", "/path/to/job-2.log"
            )
            mock_scheduler.fetch_job_log.assert_any_call(
                "job-1", "/path/to/job-1.log"
            )
            self.assertEqual(mock_scheduler.fetch_job_log.call_count, 2)

    @patch("chs.ramble_manager.get_scheduler")
    def test_monitor_jobs_handles_fetch_error(self, mock_get_scheduler):
        # Setup
        mock_scheduler = MagicMock()
        mock_get_scheduler.return_value = mock_scheduler

        with (
            patch.object(self.manager, "get_job_ids", return_value=["job-1"]),
            patch.object(
                self.manager,
                "_map_jobs_to_log_paths",
                return_value={"job-1": "/path/log"},
            ),
        ):
            mock_scheduler.poll_jobs.return_value = {
                "job-1": JobState("COMPLETED")
            }
            mock_scheduler.fetch_job_log.side_effect = Exception("Fetch failed")

            # Execute (should not raise)
            self.manager._monitor_jobs(MagicMock(), poll_interval=1, tier=None)

            # Verify
            mock_scheduler.fetch_job_log.assert_called_once_with(
                "job-1", "/path/log"
            )

    @patch("os.path.exists", return_value=False)
    def test_map_jobs_to_log_paths_handles_missing_dir(self, mock_exists):
        self.manager._app_data = MagicMock()
        self.manager._app_data.get_run.return_value = {
            "job_entries": {
                "job-123": {
                    "status": "PENDING",
                    "experiment_dir": "/tmp/workspaces/exp1",
                }
            }
        }
        mapping = self.manager._map_jobs_to_log_paths()
        self.assertEqual(mapping, {})

    @patch("chs.ramble_manager.get_scheduler")
    @patch("chs.ramble_manager.time")
    def test_monitor_jobs_slurm_defers_only_slice_timeouts(
        self, clock, factory
    ):
        factory.side_effect = AssertionError("Replaced configured scheduler")
        scheduler = self.manager._scheduler = SlurmScheduler()
        slice_job = "301:tpu-info/w/info-0"
        app_data = self.manager._app_data = MagicMock()
        app_data.get_run.return_value = {
            "deadline": 1,
            "job_entries": {slice_job: {}, "302": {}},
        }
        pending = dict.fromkeys([slice_job, "302"], JobState("PENDING"))
        clock.time.side_effect = lambda: sum(
            call.args[0] for call in clock.sleep.call_args_list
        )
        with (
            patch.object(
                scheduler,
                "poll_jobs",
                side_effect=[
                    pending,
                    pending.copy(),
                    {slice_job: JobState("COMPLETED")},
                ],
            ),
            patch.object(scheduler, "cancel_jobs") as cancel,
            patch.object(scheduler, "fetch_job_log") as fetch,
        ):
            self.manager.wait_for_jobs(app_data, poll_interval=2)

        self.assertEqual(scheduler._workspace_path, self.manager.path)
        cancel.assert_called_once_with(["302"])
        fetch.assert_not_called()
        app_data.update_run_status.assert_called_with(
            "test_run", {slice_job: JobState("COMPLETED")}
        )

    @patch("time.sleep", side_effect=KeyboardInterrupt)
    @patch("chs.ramble_manager.get_scheduler")
    def test_monitor_jobs_propagates_keyboard_interrupt(
        self, mock_get_scheduler, mock_sleep
    ):
        mock_scheduler = MagicMock()
        mock_get_scheduler.return_value = mock_scheduler
        mock_scheduler.poll_jobs.return_value = {"job-1": JobState("RUNNING")}

        with (
            patch.object(self.manager, "get_job_ids", return_value=["job-1"]),
            patch.object(
                self.manager, "_map_jobs_to_log_paths", return_value={}
            ),
        ):
            with self.assertRaises(KeyboardInterrupt):
                self.manager._monitor_jobs(
                    MagicMock(), poll_interval=1, tier=None
                )

    @patch("time.sleep", side_effect=KeyboardInterrupt)
    @patch("chs.ramble_manager.get_scheduler")
    def test_monitor_jobs_interrupt_does_not_wait_for_log_fetches(
        self, mock_get_scheduler, mock_sleep
    ):
        release_fetch = threading.Event()
        fetch_finished = threading.Event()

        def slow_fetch(job_id, log_path):
            release_fetch.wait(timeout=10)
            fetch_finished.set()

        mock_scheduler = MagicMock()
        mock_get_scheduler.return_value = mock_scheduler
        mock_scheduler.poll_jobs.return_value = {
            "job-1": JobState("COMPLETED"),
            "job-2": JobState("RUNNING"),
        }
        mock_scheduler.fetch_job_log.side_effect = slow_fetch

        with (
            patch.object(
                self.manager, "get_job_ids", return_value=["job-1", "job-2"]
            ),
            patch.object(
                self.manager,
                "_map_jobs_to_log_paths",
                return_value={"job-1": "/path/to/job-1.log"},
            ),
        ):
            with self.assertRaises(KeyboardInterrupt):
                self.manager._monitor_jobs(
                    MagicMock(), poll_interval=1, tier=None
                )
            interrupted_before_fetch_finished = not fetch_finished.is_set()
            release_fetch.set()

        self.assertTrue(interrupted_before_fetch_finished)

    @patch("time.sleep")
    @patch("chs.ramble_manager.get_scheduler")
    def test_monitor_jobs_polls_in_registry_order(
        self, mock_get_scheduler, mock_sleep
    ):
        mock_scheduler = MagicMock()
        mock_get_scheduler.return_value = mock_scheduler
        mock_scheduler.poll_jobs.return_value = {
            "job-b": JobState("COMPLETED"),
            "job-a": JobState("COMPLETED"),
            "job-c": JobState("COMPLETED"),
        }

        with (
            patch.object(
                self.manager,
                "get_job_ids",
                return_value=["job-b", "job-a", "job-c"],
            ),
            patch.object(
                self.manager, "_map_jobs_to_log_paths", return_value={}
            ),
        ):
            mock_app_data = MagicMock()
            mock_app_data.get_run.return_value = {}
            self.manager._monitor_jobs(
                mock_app_data, poll_interval=1, tier=None
            )

            mock_scheduler.poll_jobs.assert_called_once_with(
                ["job-b", "job-a", "job-c"]
            )

    @patch("time.sleep")
    @patch("chs.ramble_manager.get_scheduler")
    def test_monitor_jobs_retries_failed_poll(
        self, mock_get_scheduler, mock_sleep
    ):
        mock_scheduler = MagicMock()
        mock_get_scheduler.return_value = mock_scheduler
        mock_scheduler.poll_jobs.side_effect = [
            ChsSchedulerException("connection reset"),
            {"job-1": JobState("COMPLETED")},
        ]

        with (
            patch.object(self.manager, "get_job_ids", return_value=["job-1"]),
            patch.object(
                self.manager, "_map_jobs_to_log_paths", return_value={}
            ),
        ):
            mock_app_data = MagicMock()
            mock_app_data.get_run.return_value = {}
            self.manager._monitor_jobs(
                mock_app_data, poll_interval=1, tier=None
            )

            self.assertEqual(mock_scheduler.poll_jobs.call_count, 2)
            mock_sleep.assert_called()
            mock_app_data.update_run_status.assert_called_once_with(
                ANY, {"job-1": JobState("COMPLETED")}
            )

    @patch("chs.ramble_manager.time")
    @patch("chs.ramble_manager.get_scheduler")
    def test_monitor_jobs_marks_deadline_after_poll_outage(
        self, mock_get_scheduler, mock_time
    ):
        mock_time.time.side_effect = lambda: sum(
            call.args[0] for call in mock_time.sleep.call_args_list
        )
        mock_scheduler = MagicMock()
        mock_get_scheduler.return_value = mock_scheduler
        mock_scheduler.poll_jobs.side_effect = ChsSchedulerException(
            "connection refused"
        )

        with (
            patch.object(self.manager, "get_job_ids", return_value=["job-1"]),
            patch.object(
                self.manager,
                "_map_jobs_to_log_paths",
                return_value={"job-1": "/tmp/job-1.log"},
            ),
            patch.object(self.manager, "_safe_fetch_log") as mock_fetch_log,
        ):
            mock_app_data = MagicMock()
            mock_app_data.get_run.return_value = {}
            self.manager._monitor_jobs(
                mock_app_data, poll_interval=60, tier=None
            )

        self.assertEqual(mock_scheduler.poll_jobs.call_count, 4)
        mock_fetch_log.assert_not_called()
        mock_app_data.update_run_status.assert_called_once_with(
            ANY,
            {
                "job-1": JobState(
                    "DEADLINE",
                    ReasonCode.STATUS_UNAVAILABLE,
                )
            },
        )

    @patch("chs.ramble_manager.time")
    @patch("chs.ramble_manager.get_scheduler")
    def test_monitor_jobs_cancels_job_pending_past_queue_timeout(
        self, mock_get_scheduler, mock_time
    ):
        mock_time.time.side_effect = lambda: sum(
            call.args[0] for call in mock_time.sleep.call_args_list
        )
        mock_scheduler = MagicMock()
        mock_get_scheduler.return_value = mock_scheduler
        mock_scheduler.poll_jobs.return_value = {"job-1": JobState("PENDING")}
        mock_scheduler.manages_startup_timeout.return_value = False
        mock_scheduler.get_start_failures.return_value = {}

        with (
            patch.object(self.manager, "get_job_ids", return_value=["job-1"]),
            patch.object(
                self.manager, "_map_jobs_to_log_paths", return_value={}
            ),
        ):
            mock_app_data = MagicMock()
            mock_app_data.get_run.return_value = {"deadline": 120}
            self.manager._monitor_jobs(
                mock_app_data, poll_interval=60, tier=None
            )

        mock_scheduler.cancel_jobs.assert_called_once_with(["job-1"])
        mock_scheduler.get_start_failures.assert_called_with([])
        mock_app_data.update_run_status.assert_called_with(
            ANY,
            {
                "job-1": JobState(
                    "DEADLINE",
                    ReasonCode.NOT_SCHEDULED,
                )
            },
        )

    @patch("time.sleep")
    @patch("chs.ramble_manager.get_scheduler")
    def test_monitor_jobs_cancels_unschedulable_jobs_as_deadline(
        self, mock_get_scheduler, mock_sleep
    ):
        mock_scheduler = MagicMock()
        mock_get_scheduler.return_value = mock_scheduler
        mock_scheduler.poll_jobs.return_value = {"job-1": JobState("PENDING")}
        not_scheduled = ReasonCode.NOT_SCHEDULED
        mock_scheduler.get_start_failures.return_value = {
            "job-1": not_scheduled
        }

        with (
            patch.object(self.manager, "get_job_ids", return_value=["job-1"]),
            patch.object(
                self.manager, "_map_jobs_to_log_paths", return_value={}
            ),
        ):
            mock_app_data = MagicMock()
            mock_app_data.get_run.return_value = {}
            self.manager._monitor_jobs(
                mock_app_data, poll_interval=1, tier=None
            )

            mock_scheduler.cancel_jobs.assert_called_once_with(["job-1"])
            mock_app_data.update_run_status.assert_called_with(
                ANY, {"job-1": JobState("DEADLINE", not_scheduled)}
            )
            mock_sleep.assert_not_called()

    @patch("time.sleep")
    @patch("chs.ramble_manager.get_scheduler")
    def test_monitor_jobs_cancels_startup_failures_as_deadline(
        self, mock_get_scheduler, mock_sleep
    ):
        mock_scheduler = MagicMock()
        mock_get_scheduler.return_value = mock_scheduler
        mock_scheduler.poll_jobs.return_value = {
            "job-1": JobState("RUNNING"),
            "job-2": JobState("PENDING"),
        }
        slow = ReasonCode.SLOW_STARTUP
        not_scheduled = ReasonCode.NOT_SCHEDULED
        mock_scheduler.get_start_failures.return_value = {
            "job-1": slow,
            "job-2": not_scheduled,
        }

        with (
            patch.object(
                self.manager, "get_job_ids", return_value=["job-1", "job-2"]
            ),
            patch.object(
                self.manager, "_map_jobs_to_log_paths", return_value={}
            ),
        ):
            mock_app_data = MagicMock()
            mock_app_data.get_run.return_value = {}
            self.manager._monitor_jobs(
                mock_app_data, poll_interval=1, tier=None
            )

            (checked,) = mock_scheduler.get_start_failures.call_args.args
            self.assertCountEqual(checked, ["job-1", "job-2"])
            (cancelled,) = mock_scheduler.cancel_jobs.call_args.args
            self.assertCountEqual(cancelled, ["job-1", "job-2"])
            mock_app_data.update_run_status.assert_called_with(
                ANY,
                {
                    "job-1": JobState("DEADLINE", slow),
                    "job-2": JobState("DEADLINE", not_scheduled),
                },
            )


if __name__ == "__main__":
    unittest.main()
