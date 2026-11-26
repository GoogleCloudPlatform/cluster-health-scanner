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

"""Manages Ramble workspaces for Cluster Health Scanner runs.

This module provides the RambleManager class, which encapsulates
the creation, setup, and execution of Ramble workspaces for CHS test runs.
"""

import datetime
import importlib.resources as pkg_resources
import json
import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys
import sysconfig
import time
import chs
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any

import click
import yaml
from google.protobuf.json_format import MessageToJson
from rich.console import Console

from chs import exceptions as ex
from chs import resources
from chs.boh_generator import BOHGenerator
from chs.core import infra_ids
from chs.html_generator import HtmlReportGenerator
from chs.pdf_generator import PdfReportGenerator
from chs.protos import bill_of_health_pb2 as pb
from chs.utils import file_utils
from chs.schedulers import get_scheduler
from chs.schedulers.base import BaseScheduler
from chs.storage import StorageProviderFactory
from chs.telemetry import reporting as telemetry_reporting
from chs.utils import theme
from chs.utils.app_data import ChsAppData
from chs.utils.lifecycle import JobState, JobStatus, ReasonCode
from chs.utils.topology import load_topology

logger = logging.getLogger(__name__)

_JOB_POLL_INTERVAL_SECONDS = 5
_MAX_POLL_OUTAGE_SECONDS = 180


def _file_size(path: str | os.PathLike[str] | None) -> int:
    try:
        return os.path.getsize(path) if path else 0
    except Exception:
        return 0


class RambleManager:
    """A manager for Ramble workspaces used in CHS runs."""

    _scheduler: BaseScheduler | None = None

    def __init__(
        self,
        base_dir: str,
        workspace_name: str,
        run_command: Callable[
            ..., subprocess.CompletedProcess[str]
        ] = subprocess.run,
        run_id: str | None = None,
        debug: bool = False,
    ) -> None:
        """Initializes the RambleManager.

        Args:
          base_dir: The base directory where Ramble workspaces will be created.
          workspace_name: The physical workspace directory name.
          run_command: The function to use for running subprocess commands.
            Defaults to `subprocess.run`.
          run_id: The user-facing run ID.
          debug: Whether to pass `-d` (debug logging) to every Ramble
            command. It slows Ramble down considerably at scale, so it is
            only on with `chs -v`; Ramble's errors are reported without it.

        Raises:
          click.UsageError: If the Ramble setup script is not found.
          OSError: If the workspace directory cannot be created.
        """

        self._base_dir = base_dir
        self._workspace_name = workspace_name
        self._run_id = run_id
        self._run_command = run_command
        self._debug_flag = ["-d"] if debug else []
        self._app_data = ChsAppData()
        self._path = os.path.join(self._base_dir, self._workspace_name)
        self.boh_pdf_uploaded = False

        # Ensure the directory exists for logging and execution
        os.makedirs(self._path, exist_ok=True)

        logger.debug(
            "Initialized manager with run_id='%s', workspace_name='%s', "
            "path='%s'",
            self._run_id,
            self._workspace_name,
            self._path,
        )

        site_packages_dir = sysconfig.get_path("purelib")
        logger.debug("Python site-packages directory: %s", site_packages_dir)

        self._ramble_setup_script = os.path.abspath(
            os.path.join(
                site_packages_dir,
                "share/ramble/setup-env.sh",
            )
        )
        if not os.path.exists(self._ramble_setup_script):
            raise click.UsageError("Please ensure CHS is installed correctly.")

    def __repr__(self) -> str:
        return (
            f"RambleManager(run_id='{self._run_id}',"
            f" workspace_name='{self._workspace_name}',"
            f" path='{self._path}')"
        )

    @property
    def path(self) -> str:
        """The absolute path to the Ramble workspace."""
        return self._path

    @property
    def workspace_name(self) -> str:
        """The physical workspace directory name."""
        return self._workspace_name

    @property
    def run_id(self) -> str | None:
        """The user-facing run ID."""
        return self._run_id

    def _prepare_ramble_command(self, cmd: list[str]) -> list[str]:
        """Prepares a Ramble command by sourcing setup script."""
        command_str = (
            f'export RAMBLE_PYTHON="{sys.executable}" && '
            f'source {self._ramble_setup_script} && exec "$@"'
        )
        logger.debug(
            "Sourcing %s before running command.",
            self._ramble_setup_script,
        )
        return ["bash", "-eo", "pipefail", "-c", command_str, "bash"] + cmd

    def _execute_shell_command(
        self,
        cmd: list[str],
        check: bool = True,
        cwd: str | None = None,
        capture_output: bool = False,
        env: dict[str, str] | None = None,
        error_context: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Executes a command with consistent logging and error handling.

        Args:
          cmd: The command to execute as a list of strings.
          check: If True, raises a CalledProcessError if the command returns a
            non-zero exit code.
          cwd: The current working directory to run the command in.
          capture_output: If True, captures stdout and stderr.
          env: A dictionary of environment variables to add to the command
            execution.
          error_context: Optional context message to prepend to the error
            message if the command fails.

        Returns:
          The CompletedProcess object from the execution command.

        Raises:
          ex.ChsException: If the command fails when check=True.
        """
        logger.debug("Running command: %s", cmd)
        if env:
            run_env = os.environ.copy()
            run_env.update(env)
        else:
            run_env = None

        log_file_path = os.path.join(self.path, "internal.log")

        try:
            with open(log_file_path, "a") as log_file:
                log_file.write(
                    f"\n[{datetime.datetime.now()}] "
                    f"Running command: {' '.join(cmd)}\n"
                )
                log_file.flush()

                completed_process = self._run_command(
                    cmd,
                    cwd=cwd,
                    env=run_env,
                    capture_output=capture_output,
                    text=True,
                    check=False,
                )
                if completed_process.stdout:
                    log_file.write(completed_process.stdout)
                if completed_process.stderr:
                    log_file.write(completed_process.stderr)

                if check and completed_process.returncode != 0:
                    msg = (
                        "Command failed with exit code "
                        f"{completed_process.returncode}."
                    )

                    if completed_process.stderr:
                        msg += f"\n{completed_process.stderr.strip()}"
                    elif completed_process.stdout:
                        msg += f"\n{completed_process.stdout.strip()}"

                    if error_context:
                        msg = f"{error_context}. {msg}"
                    raise ex.ChsException(msg)

                return completed_process

        except ex.ChsException:
            raise

        except Exception as e:
            msg = f"Failed to execute command: {e}."
            if error_context:
                msg = f"{error_context}: {msg}"
            raise ex.ChsException(msg)

    def _execute_ramble_command(
        self,
        subcommand: str,
        args: list[str],
        capture_output: bool = False,
        env: dict[str, str] | None = None,
        error_context: str | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """Runs a Ramble subcommand in the workspace context.

        This is a wrapper around _execute_shell_command that prepends
        'ramble [-d] -w self.path' to the command and sets cwd to self.path.

        Args:
          subcommand: The Ramble subcommand to execute (e.g., 'workspace',
            'on').
          args: A list of arguments for the Ramble subcommand.
          capture_output: Whether to capture stdout/stderr.
          env: A dictionary of environment variables to add to the command
            execution.
          error_context: Optional context message to prepend to the error
            message if the command fails.
          check: If True, raises a ChsException if the command returns a
            non-zero exit code.

        Returns:
          The CompletedProcess object from the execution command.

        Raises:
          ex.ChsException: If the Ramble command fails.
        """
        cmd = ["ramble", *self._debug_flag, "-w", self.path, subcommand] + args
        exec_cmd = self._prepare_ramble_command(cmd)

        merged_env = env.copy() if env else {}
        if self._scheduler is not None:
            merged_env.update(self._scheduler.get_extra_env())

        return self._execute_shell_command(
            exec_cmd,
            check=check,
            cwd=self.path,
            capture_output=capture_output,
            env=merged_env,
            error_context=error_context,
        )

    def create_workspace(self) -> None:
        """Creates the Ramble workspace directory and initializes it.

        Raises:
          click.ClickException: If the workspace creation command fails.
        """
        logger.debug("Creating workspace at: %s", self.path)
        # The second `-d` is `workspace create`'s directory option.
        cmd = [
            "ramble",
            *self._debug_flag,
            "workspace",
            "create",
            "-a",
            "-d",
            self.path,
        ]
        exec_cmd = self._prepare_ramble_command(cmd)
        self._execute_shell_command(
            exec_cmd,
            capture_output=True,
            error_context="Failed to create workspace",
        )

    def add_custom_repository(self) -> None:
        """Adds the CHS repositories to the Ramble workspace.

        Raises:
          click.ClickException: If the repository addition command fails.
        """
        logger.debug("Adding custom CHS repository to workspace...")
        repo_path = pkg_resources.files(chs).joinpath("repos")
        with pkg_resources.as_file(repo_path) as p:
            self._execute_ramble_command(
                subcommand="repo",
                args=["add", str(p)],
                capture_output=True,
                error_context="Failed to add custom repository",
            )

        logger.debug("Adding CHS test catalog repository to workspace...")
        tests_path = pkg_resources.files(chs).joinpath("tests")
        with pkg_resources.as_file(tests_path) as p:
            self._execute_ramble_command(
                subcommand="repo",
                args=["add", "-t", "applications", str(p)],
                capture_output=True,
                error_context="Failed to add test catalog repository",
            )

    def configure_workspace(
        self,
        scheduler: BaseScheduler,
        tests: list[str] | None,
        machine_type: str,
        deadline: int | None = None,
        experimental: bool = False,
    ) -> None:
        """Configures the Ramble workspace for the CHS run.

        Args:
          scheduler: The scheduler plugin to use (e.g., SlurmScheduler).
          tests: An optional list of names of specific tests to run.
          machine_type: The machine type.
          deadline: Suite-level deadline in seconds.
          experimental: Whether alpha and beta features are enabled.
        """
        self._scheduler = scheduler

        logger.debug("Configuring Ramble workspace in %s...", self.path)
        logger.debug("Configuring workspace for scheduler: %s", scheduler.name)
        if tests:
            logger.debug("Configuring workspace for tests: %s", tests)

        workspace_config_dir = os.path.join(self.path, "configs")
        os.makedirs(workspace_config_dir, exist_ok=True)

        scheduler.write_ramble_config(
            workspace_config_dir=workspace_config_dir,
            tests=tests,
            machine_type=machine_type,
            deadline=deadline,
            run_id=self.run_id,
            images_dir=self._app_data.get_images_dir(),
            experimental=experimental,
        )
        run_entry = self._app_data.get_run(self._workspace_name)
        if self._should_generate_pdf(run_entry, machine_type=machine_type):
            scheduler.write_hardware_inventory(self.path)

    def setup_workspace(self) -> None:
        """Sets up the Ramble workspace by running 'ramble workspace setup'.

        Raises:
          click.ClickException: If the workspace setup command fails.
        """

        logger.debug("Setting up workspace in %s...", self.path)
        self._execute_ramble_command(
            subcommand="workspace",
            args=["setup"],
            capture_output=True,
            env={"TQDM_DISABLE": "1", "TERM": "dumb"},
            error_context="Failed to setup workspace",
        )

    def execute_experiments(
        self, tier: int = 1, active_tests: list[str] | None = None
    ) -> list[str]:
        """Executes experiments in the Ramble workspace.

        Returns:
          A list of submitted Job IDs.

        Raises:
          ex.ChsException: If the experiment execution command fails.
        """

        logger.debug("Executing experiments in %s...", self.path)
        scheduler = self._get_scheduler()
        experiment_dirs = self._experiment_dirs_in_suite_order(active_tests)
        if scheduler.uses_custom_submission(self.path):
            for experiment_dir in experiment_dirs:
                self._write_submission_log(experiment_dir)
            job_to_dir = scheduler.submit_experiments(experiment_dirs)
        else:
            self._run_experiment_scripts(active_tests)
            job_to_dir = {
                scheduler.extract_job_id(d): d for d in experiment_dirs
            }

        if job_to_dir:
            self._update_registry(job_to_dir, tier=tier)

        run_entry = self._app_data.get_run(self._workspace_name) or {}
        run_entry["submission_complete"] = True
        self._app_data.update_run(self._workspace_name, run_entry)
        logger.debug(
            "All Jobs submitted successfully. submission_complete set to True."
        )

        return list(job_to_dir.keys())

    def _run_experiment_scripts(self, active_tests: list[str] | None) -> None:
        cmd_script = os.path.join(self.path, "all_experiments")

        if not active_tests:
            logger.debug("Running experiments via all_experiments script...")
            self._execute_shell_command(
                cmd=["bash", "-eo", "pipefail", "-c", cmd_script],
                capture_output=True,
                error_context="Failed to submit diagnostic jobs",
            )
        else:
            logger.debug(
                "Running selected experiments for active tests: %s",
                active_tests,
            )
            test_pattern = "|".join(active_tests)
            self._execute_shell_command(
                cmd=[
                    "bash",
                    "-eo",
                    "pipefail",
                    "-c",
                    f"grep -E '{test_pattern}' {cmd_script} | "
                    "bash -eo pipefail",
                ],
                capture_output=True,
                error_context="Failed to execute selected experiments",
            )

    def _experiment_dirs_in_suite_order(
        self, active_tests: list[str] | None
    ) -> list[str]:
        experiment_dirs = []
        with open(os.path.join(self.path, "all_experiments")) as script:
            for line in script:
                command = line.strip()
                if not command.endswith("/batch_submit"):
                    continue
                experiment_dir = os.path.dirname(command)
                app_name = os.path.basename(
                    os.path.dirname(os.path.dirname(experiment_dir))
                )
                experiment_name = os.path.basename(experiment_dir)
                if app_name == "chs":
                    continue
                if active_tests and not any(
                    t in experiment_name for t in active_tests
                ):
                    continue
                experiment_dirs.append(experiment_dir)
        return experiment_dirs

    @staticmethod
    def _write_submission_log(experiment_dir: str) -> None:
        experiment_name = os.path.basename(experiment_dir)
        log_path = os.path.join(experiment_dir, f"{experiment_name}.out")
        with open(log_path, "w") as log_file:
            log_file.write(
                f"Submitted {experiment_name} at {datetime.datetime.now()}\n"
            )

    def cancel_experiments(self, scheduler_name: str | None = None) -> None:
        """Cancels running experiments in the Ramble workspace.

        This calls the scheduler to cancel all jobs and resources of the run,
        selected by its run ID, guaranteeing stateless cleanup even if jobs
        weren't registered.
        Args:
          scheduler_name: Name of the scheduler that runs the jobs.
        Raises:
          ChsCancellationException: If the jobs cannot be cancelled.
        """
        if scheduler_name is None:
            scheduler_name = self.get_scheduler_type()
        logger.debug("Using scheduler '%s' for canceling jobs.", scheduler_name)
        logger.debug("Canceling run %s in %s...", self._run_id, self.path)
        get_scheduler(scheduler_name).cancel_run(self._run_id)

    def _update_registry(
        self, job_to_dir: dict[str, str], tier: int = 1
    ) -> None:
        """Updates the runs registry with the current run information."""
        logger.debug(
            "Updating registry for run %s with job mappings %s (tier %d)",
            self._workspace_name,
            job_to_dir,
            tier,
        )
        run_entry = self._app_data.get_run(self._workspace_name) or {}

        job_entries = run_entry.get("job_entries", {})
        for job_id, exp_dir in job_to_dir.items():
            job_entries[job_id] = {
                "status": JobStatus.PENDING.value,
                "experiment_dir": exp_dir,
                "tier": tier,
            }

        run_entry.update(
            {
                "run_id": self.run_id,
                "workspace_path": self.path,
                "job_entries": job_entries,
                "submission_time": (
                    datetime.datetime.now(datetime.UTC).isoformat()
                ),
                "scheduler": self.get_scheduler_type(),
            }
        )
        self._app_data.update_run(self._workspace_name, run_entry)

    def get_job_ids(self) -> list[str]:
        """Retrieves job IDs for this workspace from the registry."""
        entry = self._app_data.get_run(self._workspace_name)
        if entry:
            return list(entry.get("job_entries", {}).keys())
        return []

    def _map_jobs_to_log_paths(self) -> dict[str, str]:
        """Maps Job IDs to their expected log paths on the filesystem.

        Uses the experiment_dir registered in runs.json to find the log files.
        """
        run_entry = self._app_data.get_run(self._workspace_name) or {}
        job_entries = run_entry.get("job_entries", {})
        mapping = {}
        for job_id, info in job_entries.items():
            exp_dir = info.get("experiment_dir")
            if not exp_dir or not os.path.exists(exp_dir):
                logger.debug(
                    "Experiment directory %s for job %s does not exist",
                    exp_dir,
                    job_id,
                )
                logger.warning(
                    "No diagnostic logs found for job '%s'. Some results "
                    "may be missing from the final report.",
                    job_id,
                )
                continue

            try:
                files = os.listdir(exp_dir)
                out_files = [
                    f
                    for f in files
                    if f.endswith(".out")
                    and f != "execute.log"
                    and not f.startswith("execute")
                ]

                if not out_files:
                    logger.debug(
                        "No .out file found in %s for job %s",
                        exp_dir,
                        job_id,
                    )
                    continue

                # Priority 1: File containing job_id
                log_path = None
                for out_file in out_files:
                    if job_id in out_file:
                        log_path = os.path.join(exp_dir, out_file)
                        break

                # Priority 2: Any other .out file (fallback)
                if not log_path:
                    log_path = os.path.join(exp_dir, out_files[0])

                if log_path:
                    mapping[job_id] = log_path
            except OSError as e:
                logger.debug(
                    "Failed to list directory %s for job %s: %s",
                    exp_dir,
                    job_id,
                    e,
                )
                logger.warning(
                    "Unable to read the log files for job '%s'. "
                    "Metrics for this job will be skipped.",
                    job_id,
                )

        return mapping

    def wait_for_jobs(
        self,
        app_data: ChsAppData,
        poll_interval: int = _JOB_POLL_INTERVAL_SECONDS,
        tier: int | None = None,
    ) -> None:
        """Waits for all jobs in the workspace to complete and fetches logs.

        Args:
            app_data: ChsAppData to update run status.
            poll_interval: Seconds to wait between checks.
            tier: Optional tier to filter which jobs to wait for.
        """
        logger.debug("Waiting for jobs to complete for run %s...", self._run_id)
        self._monitor_jobs(app_data, poll_interval, tier)

    def _monitor_jobs(
        self, app_data: ChsAppData, poll_interval: int, tier: int | None
    ) -> None:
        """Generic wait logic to monitor job progress and fetch logs.

        Polls job statuses for all jobs in the registry. When a job completes,
        attempts to fetch its log (if a path is mapped) in parallel.
        Logs progress.
        """
        job_log_map = self._map_jobs_to_log_paths()
        pending_log_fetches = set(job_log_map.keys())
        scheduler = self._get_scheduler()
        scheduler.bind_run_context(
            app_data, self._workspace_name, getattr(self, "_path", "")
        )

        job_order = self.get_job_ids()
        registry_jobs = set(job_order)
        if not registry_jobs:
            logger.debug("No jobs found in registry.")
            return

        # We poll ALL registry jobs for status, but filter active_jobs to just
        # this tier
        run_entry = app_data.get_run(self._workspace_name) or {}
        job_entries = run_entry.get("job_entries", {})

        active_jobs = registry_jobs.copy()
        if tier is not None:
            active_jobs = {
                job_id
                for job_id in active_jobs
                if job_entries.get(job_id, {}).get("tier", 1) == tier
            }

        QUEUE_TIMEOUT_SECONDS = run_entry.get(
            "deadline", resources.DEFAULT_DEADLINE
        )
        pending_start_times = {}

        max_workers = 32

        logger.debug(
            "Starting log fetching executor with %d workers", max_workers
        )

        start_time = time.time()
        submission_time_str = run_entry.get("submission_time")
        if isinstance(submission_time_str, str):
            try:
                submission_dt = datetime.datetime.fromisoformat(
                    submission_time_str
                )
                start_time = submission_dt.timestamp()
            except ValueError:
                pass

        def get_jobs_desc() -> str:
            elapsed = max(0, time.time() - start_time)
            elapsed_delta = datetime.timedelta(seconds=int(elapsed))
            elapsed_str = str(elapsed_delta).split(".")[0]
            header_style = theme.CHS_HEADER_STYLE
            title_style = theme.CHS_TITLE_STYLE
            jobs = (
                f"[{header_style}]Tests Remaining:[/{header_style}] "
                f"[{title_style}]{len(active_jobs)}[/{title_style}]"
            )
            time_str = (
                f"[{header_style}]Time Elapsed:[/{header_style}] "
                f"[{title_style}]{elapsed_str}[/{title_style}]"
            )
            return (
                f"{jobs} | {time_str}\n \n"
                f"[dim]Press Ctrl+C to cancel this run.[/dim]"
            )

        executor = ThreadPoolExecutor(max_workers=max_workers)
        try:
            futures = []

            with theme.get_progress_spinner(
                "Waiting for test execution to complete...", show_time=False
            ) as (
                live_context,
                task_id,
            ):

                def wait_for_next_poll() -> None:
                    if not live_context:
                        elapsed = int(time.time() - start_time)
                        elapsed_td = datetime.timedelta(seconds=elapsed)
                        logger.debug(
                            "Jobs remaining: %d | Elapsed time: %s. "
                            "Waiting %s seconds...",
                            len(active_jobs),
                            elapsed_td,
                            poll_interval,
                        )
                        time.sleep(poll_interval)
                    else:
                        for _ in range(poll_interval):
                            if task_id is not None:
                                live_context.update(
                                    task_id, description=get_jobs_desc()
                                )
                            time.sleep(1)

                last_successful_poll = time.time()
                while active_jobs:
                    if live_context and task_id is not None:
                        live_context.update(
                            task_id, description=get_jobs_desc()
                        )
                    try:
                        states = scheduler.poll_jobs(
                            [j for j in job_order if j in active_jobs]
                        )
                    except ex.ChsSchedulerException as e:
                        if (
                            time.time() - last_successful_poll
                            < _MAX_POLL_OUTAGE_SECONDS
                        ):
                            logger.warning(
                                "Failed to check the status of the tests. "
                                "Retrying in %d seconds. Error: %s",
                                poll_interval,
                                e,
                            )
                            wait_for_next_poll()
                            continue
                        logger.error(
                            "Failed to check the status of the tests for %d "
                            "seconds. Marking the %d unfinished tests as "
                            "DEADLINE. Error: %s",
                            _MAX_POLL_OUTAGE_SECONDS,
                            len(active_jobs),
                            e,
                        )
                        states = dict.fromkeys(
                            active_jobs,
                            JobState(
                                JobStatus.DEADLINE.value,
                                ReasonCode.STATUS_UNAVAILABLE,
                            ),
                        )
                        pending_log_fetches.difference_update(active_jobs)
                    else:
                        last_successful_poll = time.time()

                    jobs_to_cancel: dict[str, ReasonCode] = {}
                    for job_id, state in states.items():
                        status = state.status
                        if JobStatus.is_terminal(status):
                            # Job finished
                            pending_start_times.pop(job_id, None)
                            if job_id in pending_log_fetches:
                                log_path = job_log_map.get(job_id)
                                if log_path:
                                    logger.debug(
                                        "Fetching log for completed job: %s",
                                        job_id,
                                    )
                                    future = executor.submit(
                                        self._safe_fetch_log,
                                        scheduler,
                                        job_id,
                                        log_path,
                                    )
                                    futures.append(future)
                                pending_log_fetches.remove(job_id)

                            active_jobs.remove(job_id)
                        elif (
                            status == JobStatus.PENDING
                            and not scheduler.manages_startup_timeout(job_id)
                        ):
                            if job_id not in pending_start_times:
                                pending_start_times[job_id] = time.time()

                            if (
                                time.time() - pending_start_times[job_id]
                                > QUEUE_TIMEOUT_SECONDS
                            ):
                                logger.error(
                                    "Job '%s' has exceeded the maximum "
                                    "queue wait time of %d "
                                    "seconds. It will be cancelled to "
                                    "free up resources.",
                                    job_id,
                                    QUEUE_TIMEOUT_SECONDS,
                                )
                                jobs_to_cancel[job_id] = (
                                    ReasonCode.NOT_SCHEDULED
                                )
                        else:
                            pending_start_times.pop(job_id, None)

                    remaining_jobs = [
                        job_id
                        for job_id in active_jobs
                        if job_id not in jobs_to_cancel
                    ]
                    start_failures = scheduler.get_start_failures(
                        remaining_jobs
                    )
                    for job_id, reason in start_failures.items():
                        if reason in (
                            ReasonCode.NOT_SCHEDULED,
                            ReasonCode.NODE_BUSY,
                        ):
                            logger.error(
                                "Job '%s' could not schedule all of its pods "
                                "in time. It will be cancelled so that no "
                                "partial set of its pods keeps running.",
                                job_id,
                            )
                    jobs_to_cancel |= start_failures

                    if jobs_to_cancel:
                        scheduler.cancel_jobs(list(jobs_to_cancel))
                        for canceled_job, reason in jobs_to_cancel.items():
                            states[canceled_job] = JobState(
                                JobStatus.DEADLINE.value, reason
                            )
                            if canceled_job in active_jobs:
                                active_jobs.remove(canceled_job)
                            pending_start_times.pop(canceled_job, None)

                    try:
                        app_data.update_run_status(self._workspace_name, states)
                    except Exception as e:
                        logger.warning(
                            "Failed to update the CHS run status in the "
                            "internal registry. Error: %s",
                            e,
                        )

                    if active_jobs:
                        wait_for_next_poll()

                if live_context and task_id is not None:
                    live_context.update(
                        task_id,
                        description=get_jobs_desc(),
                        force_print=True,
                    )

                if futures:
                    if live_context and task_id is not None:
                        live_context.update(
                            task_id,
                            description=(
                                f"[{theme.CHS_HEADER_STYLE}]Fetching test "
                                "logs..."
                                f"[/{theme.CHS_HEADER_STYLE}]"
                            ),
                            force_print=True,
                        )

                    while True:
                        pending_count = sum(1 for f in futures if not f.done())
                        if pending_count == 0:
                            if live_context and task_id is not None:
                                live_context.update(
                                    task_id,
                                    description=(
                                        f"[{theme.CHS_HEADER_STYLE}]"
                                        "All test logs fetched "
                                        "successfully."
                                        f"[/{theme.CHS_HEADER_STYLE}]"
                                    ),
                                )
                            break
                        if live_context and task_id is not None:
                            live_context.update(
                                task_id,
                                description=(
                                    f"[{theme.CHS_HEADER_STYLE}]"
                                    "Fetching test logs..."
                                    f"[/{theme.CHS_HEADER_STYLE}]"
                                ),
                            )
                        wait(futures, timeout=1)
                    for f in futures:
                        try:
                            f.result()
                        except Exception as e:
                            logger.debug("Log fetch task failed: %s", e)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        logger.debug(
            "All jobs completed and logs fetched for run %s.",
            self._run_id,
        )
        Console().print(
            f"[{theme.CHS_SUCCESS_STYLE}]Tests execution completed."
            f"[/{theme.CHS_SUCCESS_STYLE}]"
        )

    def _safe_fetch_log(
        self, scheduler: BaseScheduler, job_id: str, log_path: str
    ) -> None:
        """Helper to run fetch_job_log safely in a thread."""
        try:
            scheduler.fetch_job_log(job_id, log_path)
            logger.debug("Successfully fetched log for %s", job_id)
        except Exception as e:
            logger.error(
                "Failed to retrieve execution logs for job ID '%s'. Error: %s",
                job_id,
                e,
            )
            raise

    def _get_scheduler(self) -> BaseScheduler:
        return self._scheduler or get_scheduler(self.get_scheduler_type())

    def get_scheduler_type(self) -> str:
        """Returns the configured scheduler name or the one on record."""
        if self._scheduler is not None:
            return self._scheduler.name

        entry = self._app_data.get_run(self._workspace_name) or {}
        return entry.get("scheduler", "slurm")

    def _get_application_names(self, results_data: dict[str, Any]) -> set[str]:
        """Extracts unique application names from results data.

        Args:
            results_data: The dictionary containing the Ramble results.

        Returns:
            A set of application names found in the results.
        """
        app_names = set()
        for experiment in results_data.get("experiments", []):
            app_name = experiment.get("application_name")
            if app_name:
                app_names.add(app_name)
        return app_names

    def _get_success_criteria_mapping(
        self, names: set[str], key_type: str = "applications"
    ) -> dict[str, dict[str, str]]:
        """Fetches success criteria mapping for a set of names.

        Args:
            names: A set of names (applications or workflow_managers).
            key_type: The type of keys ("applications" or "workflow_managers").

        Returns:
            A dictionary mapping names to their success criteria mapping
            (which maps criteria names to FOM regexes).
        """
        mapping_result = {}

        for name in names:
            item_mapping = {}
            try:
                process = self._execute_ramble_command(
                    subcommand="info",
                    args=[
                        "--type",
                        key_type,
                        name,
                        "--attrs",
                        "success_criteria",
                        "-v",
                    ],
                    capture_output=True,
                    env={"TQDM_DISABLE": "1", "TERM": "dumb"},
                    check=False,
                )

                if process.returncode == 3:
                    logger.debug(
                        "No success criteria mapping found for %s %s"
                        " (ramble info exit code 3).",
                        key_type,
                        name,
                    )
                    continue
                elif process.returncode != 0:
                    logger.debug(
                        "Failed to evaluate success criteria for "
                        "%s '%s' (Exit Code: %s). "
                        "The analysis will proceed without "
                        "this validation.",
                        key_type,
                        name,
                        process.returncode,
                    )
                    continue

                output = process.stdout
                if "success_criteria" not in output:
                    continue

                parts = output.split("success_criteria #")
                if len(parts) < 2:
                    continue

                yaml_content = parts[1].strip()
                if yaml_content.startswith("####################"):
                    yaml_content = yaml_content[20:].strip()

                def quote_formula(match):
                    return match.group(1) + json.dumps(match.group(2).strip())

                yaml_content = re.sub(
                    r"^(\s*formula:\s*)(.*)$",
                    quote_formula,
                    yaml_content,
                    flags=re.MULTILINE,
                )

                criteria_defs = yaml.safe_load(yaml_content)
                if not isinstance(criteria_defs, dict):
                    continue

                for criteria_name, definition in criteria_defs.items():
                    if isinstance(definition, dict):
                        item_mapping[criteria_name] = definition

                if item_mapping:
                    mapping_result[name] = item_mapping

                logger.debug(
                    "Success criteria mapping for %s %s: %s",
                    key_type,
                    name,
                    item_mapping,
                )

            except (
                yaml.YAMLError,
                Exception,
            ) as e:
                logger.warning(
                    "Encountered an error while evaluating success "
                    "criteria for %s '%s'. The "
                    "analysis will proceed without this "
                    "validation. Error: %s",
                    key_type,
                    name,
                    e,
                )

        return mapping_result

    def _reset_experiment_statuses(self) -> None:
        """Resets Ramble experiment statuses to force re-analysis."""
        logger.debug("Resetting experiment statuses to 'SETUP' for analysis...")
        experiments_dir = os.path.join(self.path, "experiments")
        if os.path.exists(experiments_dir):
            for root, _, files in os.walk(experiments_dir):
                if "ramble_status.json" in files:
                    status_path = os.path.join(root, "ramble_status.json")
                    try:
                        with file_utils.atomic_open(status_path, "w") as f:
                            json.dump({"experiment_status": "SETUP"}, f)
                    except OSError as e:
                        logger.warning(
                            "Failed to reset the internal state file at '%s'. "
                            "Subsequent runs may be affected. Error: %s",
                            status_path,
                            e,
                        )

    def analyze_experiments(self) -> str:
        """Analyzes the results of the Ramble experiments.

        Returns:
          The path to the results.latest.json file.

        Raises:
          click.ClickException: If the experiment analyze command fails.
        """
        self._reset_experiment_statuses()

        logger.debug("Analyzing experiments in %s...", self.path)
        self._execute_ramble_command(
            subcommand="workspace",
            args=[
                "analyze",
                "-f",
                "json",
                "--fom-origin-types",
                "modifier",
                "--fom-origin-types",
                "application",
            ],
            capture_output=True,
            env={"TQDM_DISABLE": "1", "TERM": "dumb"},
            error_context="Failed to analyze results",
        ).stdout

        results_json_path = os.path.join(self.path, "results.latest.json")

        if not os.path.exists(results_json_path):
            raise ex.ChsException(
                "Failed to generate results. Ensure jobs are complete and try "
                "running 'chs run' again."
            )
        self._cleanup_inputs_dir()
        return results_json_path

    def generate_boh(
        self,
        results_json_path: str,
        thresholds_path: str | None = None,
        skip_validation: bool = False,
    ) -> str:
        """Generates Bill of Health from results.latest.json.

        Args:
          results_json_path: Path to the results.latest.json file.
          thresholds_path: Path to thresholds YAML file.

        Returns:
          The path to the directory containing the analysis results and Bill of
          Health.
        """

        workspace_dir = pathlib.Path(self._path)

        scheduler = self._get_scheduler()
        scheduler.sync_run_metadata(
            self._app_data, self._workspace_name, self._path
        )

        run_entry = self._app_data.get_run(self._workspace_name)
        storage_config = (
            run_entry.get("storage") if isinstance(run_entry, dict) else None
        )
        gcs_base_path = None
        if storage_config and storage_config.get("type") == "gcs":
            gcs_dict = storage_config.get("gcs", {})
            bucket_name = gcs_dict.get("bucket_name", "").strip("/")
            prefix = gcs_dict.get("prefix", "").strip("/")
            if bucket_name:
                gcs_root = f"{bucket_name}/{prefix}" if prefix else bucket_name
                gcs_base_path = (
                    f"gs://{gcs_root}/workspaces/{self._workspace_name}"
                )

        boh_generator = BOHGenerator(
            results_json_path,
            base_log_dir=str(workspace_dir),
            cluster_type=scheduler.name,
            gcs_base_path=gcs_base_path,
            thresholds_path=thresholds_path,
            skip_validation=skip_validation,
        )
        logger.debug("Generating Bill of Health from %s", results_json_path)
        boh = boh_generator.generate()
        logger.debug("Bill of Health generated successfully.")

        run_machine_type = (
            boh.system_info.metadata.fields.get("machine_type").string_value
            if "machine_type" in boh.system_info.metadata.fields
            else ""
        )
        pdf_enabled = self._should_generate_pdf(
            run_entry, machine_type=run_machine_type
        )
        resolved_machine = run_machine_type or (
            run_entry.get("machine_type", "")
            if isinstance(run_entry, dict)
            else ""
        )
        normalized_machine = resources.normalize_machine_type(resolved_machine)
        html_enabled = not resources.is_tpu(normalized_machine)
        infra_ids_only = bool(
            isinstance(run_entry, dict) and run_entry.get("infra_ids")
        ) and not resources.is_gpu(normalized_machine)
        pdf_gen = None
        if pdf_enabled or infra_ids_only:
            try:
                pdf_gen = PdfReportGenerator.from_workspace(
                    str(workspace_dir), strict=infra_ids_only
                )
                pdf_gen.populate_entities(boh, machine_type=resolved_machine)
                if infra_ids_only:
                    if not pdf_gen.hardware_ids:
                        logger.warning(
                            "No TPU hardware IDs found while --only-infra-id "
                            "is active; host IDs will be reported as "
                            "Unavailable."
                        )
                    pdf_gen = self._redact_for_infra_ids(boh, pdf_gen)
            except Exception as e:
                if infra_ids_only:
                    for filename in (
                        "bill_of_health.json",
                        "bill_of_health.html",
                        "bill_of_health.pdf",
                    ):
                        (workspace_dir / filename).unlink(missing_ok=True)
                    raise
                logger.warning(
                    "Failed to add CHS hardware IDs to Bill of Health "
                    "JSON. Error: %s",
                    e,
                )

        boh_path = workspace_dir / "bill_of_health.json"
        with file_utils.atomic_open(boh_path, "w") as f:
            f.write(MessageToJson(boh, preserving_proto_field_name=True))

        html_path = workspace_dir / "bill_of_health.html"
        if html_enabled:
            try:
                if infra_ids_only:
                    html_path.unlink(missing_ok=True)
                html_gen = HtmlReportGenerator(
                    topology=(
                        None if infra_ids_only else load_topology(workspace_dir)
                    )
                )
                html_gen.save_html(boh, str(html_path))
                logger.debug(
                    "Interactive health report generated successfully."
                )
            except Exception as e:
                logger.warning(
                    "Failed to generate the interactive health "
                    "report summary. Error: %s",
                    e,
                )
        else:
            # HTML report generation is deprecated for TPU runs.
            html_path.unlink(missing_ok=True)

        if pdf_enabled:
            self._save_pdf_report(boh, workspace_dir, pdf_gen=pdf_gen)
        elif infra_ids_only:
            (workspace_dir / "bill_of_health.pdf").unlink(missing_ok=True)

        return str(workspace_dir)

    @staticmethod
    def _redact_for_infra_ids(
        boh: pb.BillOfHealth,
        pdf_gen: PdfReportGenerator,
    ) -> PdfReportGenerator:
        """Rewrites `boh` and PDF inputs to only include Infrastructure IDs."""
        extra_nodes = infra_ids.collect_boh_nodes(boh) | set(
            pdf_gen.host_metadata
        )
        for s in pdf_gen.tpu_slices:
            extra_nodes.update(s["nodes"])
        host_id_map = infra_ids.build_host_id_map(
            pdf_gen.hardware_ids, extra_nodes
        )
        infra_ids.redact_boh(boh, host_id_map)
        remapped = infra_ids.remap_pdf_inputs(
            pdf_gen.hardware_ids,
            pdf_gen.tpu_slices,
            pdf_gen.host_metadata,
            host_id_map,
        )
        return PdfReportGenerator(*remapped, infra_ids=True)

    def _should_generate_pdf(
        self, run_entry: dict[str, Any] | None, machine_type: str = ""
    ) -> bool:
        """Returns whether TPU PDF Bill of Health generation applies."""
        resolved = resources.normalize_machine_type(
            machine_type
            or (
                run_entry.get("machine_type", "")
                if isinstance(run_entry, dict)
                else ""
            )
        )
        return resources.is_tpu(resolved)

    def _save_pdf_report(
        self,
        boh: pb.BillOfHealth,
        workspace_dir: pathlib.Path,
        pdf_gen: PdfReportGenerator | None = None,
    ) -> None:
        """Renders the Bill of Health as a PDF next to its JSON; never raises.

        A PDF left by an earlier generation is removed first, so a failed
        render never leaves a stale report behind to be uploaded or exported.
        """
        pdf_path = workspace_dir / "bill_of_health.pdf"
        try:
            pdf_path.unlink(missing_ok=True)
            generator = pdf_gen or PdfReportGenerator.from_workspace(
                workspace_dir
            )
            generator.save_pdf(boh, str(pdf_path))
            logger.debug("PDF Bill of Health generated successfully.")
        except Exception as e:
            logger.warning(
                "Failed to generate the PDF Bill of Health. Error: %s", e
            )
            logger.debug("PDF Bill of Health failure details", exc_info=True)

    def _upload_boh(self, provider) -> tuple[str | None, str | None, bool]:
        """Uploads the Bill of Health JSON, HTML and (if generated) PDF files.

        The PDF is uploaded only after the JSON and HTML uploads succeed, so
        the reported locations never mix remote and local copies.

        Returns:
            A tuple of (json_destination, html_destination, success).
        """
        boh_path = os.path.join(self.path, "bill_of_health.json")
        html_path = os.path.join(self.path, "bill_of_health.html")

        if not os.path.exists(boh_path):
            logger.debug(
                "Bill of Health file %s does not exist. Skipping BOH archival.",
                boh_path,
            )
            return None, None, True

        logger.debug("Uploading Bill of Health...")
        boh_json_dest = None
        boh_html_dest = None
        upload_success = True

        try:
            boh_json_dest = f"bills_of_health/{self._workspace_name}.json"
            provider.upload_file(boh_path, boh_json_dest)
        except Exception as e:
            logger.debug("Failed to archive Bill of Health JSON: %s", e)
            upload_success = False
            boh_json_dest = None

        if os.path.exists(html_path):
            try:
                boh_html_dest = f"bills_of_health/{self._workspace_name}.html"
                provider.upload_file(html_path, boh_html_dest)
                logger.debug(
                    "Interactive health report uploaded successfully to %s",
                    boh_html_dest,
                )
            except Exception as e:
                logger.debug("Failed to archive Bill of Health HTML: %s", e)
                upload_success = False
                boh_html_dest = None

        self.boh_pdf_uploaded = upload_success and self._upload_boh_pdf(
            provider
        )

        if upload_success:
            logger.debug("Bill of Health uploaded successfully.")

        return boh_json_dest, boh_html_dest, upload_success

    def _upload_boh_pdf(self, provider) -> bool:
        """Uploads the PDF Bill of Health if present; returns success.

        Failure only warns and never affects the outcome of the core Bill of
        Health upload.
        """
        pdf_path = os.path.join(self.path, "bill_of_health.pdf")
        if not os.path.exists(pdf_path):
            return False
        try:
            provider.upload_file(pdf_path, self.boh_pdf_destination)
            return True
        except Exception as e:
            logger.warning("Failed to archive the PDF Bill of Health: %s", e)
            return False

    @property
    def boh_pdf_destination(self) -> str:
        """Storage path the PDF Bill of Health is archived to, if generated."""
        return f"bills_of_health/{self._workspace_name}.pdf"

    def _get_archive_dir(self) -> str:
        """Returns the local workspace archive directory."""
        return os.path.join(self.path, "archive")

    def _create_workspace_archive(self) -> pathlib.Path | None:
        """Archives the workspace into a local tarball."""

        if not os.path.exists(self.path):
            logger.debug(
                "The workspace directory '%s' was not found. "
                "Skipping the archival process.",
                self.path,
            )
            return None

        logger.debug("Archiving workspace locally...")
        try:
            self._execute_ramble_command(
                "workspace",
                [
                    "archive",
                    "-t",
                    "--archive-pattern",
                    "bill_of_health.json",
                    "--archive-pattern",
                    "internal.log",
                    "--archive-pattern",
                    "debug.txt",
                    "--archive-pattern",
                    "slices/*",
                ],
                capture_output=True,
                error_context="Failed to archive workspace",
            )

            archive_dir = pathlib.Path(self._get_archive_dir())
            archives = [
                p
                for p in (
                    *archive_dir.glob("*.tar.gz"),
                    *archive_dir.glob("*.tgz"),
                )
                if not p.is_symlink() and p.is_file()
            ]
            if not archives:
                raise ex.ChsArchiveException(
                    "Workspace archive file not found."
                )
            return max(archives, key=lambda p: p.stat().st_mtime)
        except Exception as e:
            self._log_workspace_archive_failure(e)
            return None

    def _upload_workspace_archive(
        self, provider, archive_file: pathlib.Path
    ) -> str | None:
        """Uploads a local workspace tarball, then deletes it."""
        try:
            logger.debug("Uploading workspace archive %s...", archive_file.name)
            dest = f"workspaces/{self._workspace_name}.tar.gz"
            provider.upload_file(str(archive_file), dest)
            logger.debug("Workspace archive uploaded successfully.")
            try:
                self._remove_local_archive(archive_file)
            except OSError as e:
                logger.debug(
                    "Failed to remove local workspace archive %s: %s",
                    archive_file,
                    e,
                )
            return dest
        except Exception as e:
            self._log_workspace_archive_failure(e)
            return None

    @staticmethod
    def _remove_local_archive(archive_file: pathlib.Path) -> None:
        """Deletes an uploaded tarball and the directory Ramble staged it from.

        Dangling `archive.latest*` symlinks left behind are removed too.
        """
        archive_dir = archive_file.parent
        archive_file.unlink()
        shutil.rmtree(
            archive_dir
            / archive_file.name.removesuffix(".tar.gz").removesuffix(".tgz"),
            ignore_errors=True,
        )
        for entry in archive_dir.iterdir():
            if entry.is_symlink() and not entry.exists():
                entry.unlink(missing_ok=True)

    def _log_workspace_archive_failure(self, error: Exception) -> None:
        """Logs a failure to archive or upload the workspace."""
        logger.debug(
            "Failed to archive and upload the workspace "
            "archive to remote storage. Your "
            "local CHS results under '%s' have been "
            "preserved. Error: %s",
            self.path,
            error,
        )

    def has_bill_of_health(self) -> bool:
        """Returns True if bill_of_health.json exists in the workspace."""
        return os.path.exists(os.path.join(self.path, "bill_of_health.json"))

    @property
    def export_logs_dir(self) -> str | None:
        """Directory this run's logs are exported to, or None if disabled."""
        run_entry = self._app_data.get_run(self._workspace_name) or {}
        value = run_entry.get("export_logs_dir")
        return value if isinstance(value, str) and value else None

    def update_run_entry(self, updates: dict[str, Any]) -> None:
        """Merges `updates` into this run's entry in the local registry."""
        self._app_data.update_run(self._workspace_name, updates)

    def export_logs(self, target_dir: str | os.PathLike[str]) -> list[str]:
        """Copies the run's logs into a single flat directory.

        Each test log is copied as ``<experiment>.log`` where ``<experiment>``
        is the experiment directory name without its ``chs-<run_id>-`` prefix.
        ``bill_of_health.html``, ``bill_of_health.json``,
        ``bill_of_health.pdf``, ``debug.txt``, and ``internal.log`` are copied
        as-is when present.

        Args:
          target_dir: Directory to copy the logs into. Created if missing.

        Returns:
          The paths of the files that were copied.

        Raises:
          OSError: If ``target_dir`` cannot be created or any file fails to
            copy. Files that could be copied are still exported.
        """
        target = pathlib.Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)
        exported: list[str] = []
        failures: list[OSError] = []

        def copy(src: pathlib.Path, dest_name: str) -> None:
            dest = target / dest_name
            try:
                shutil.copy2(src, dest)
            except OSError as e:
                logger.debug("Failed to export %s to %s: %s", src, dest, e)
                failures.append(e)
                return
            exported.append(str(dest))

        prefix = f"chs-{self._run_id}-" if self._run_id else ""
        run_entry = self._app_data.get_run(self._workspace_name) or {}
        for job_id, info in run_entry.get("job_entries", {}).items():
            exp_dir = info.get("experiment_dir")
            if not exp_dir:
                continue
            exp_name = os.path.basename(exp_dir)
            src = pathlib.Path(exp_dir) / f"{exp_name}.out"
            if not src.is_file():
                logger.debug("No log to export for job %s at %s", job_id, src)
                continue
            copy(src, exp_name.removeprefix(prefix) + ".log")

        for name in (
            "bill_of_health.html",
            "bill_of_health.json",
            "bill_of_health.pdf",
            "debug.txt",
            "internal.log",
        ):
            src = pathlib.Path(self.path) / name
            if src.is_file():
                copy(src, name)

        if failures:
            first = failures[0]
            raise OSError(
                first.errno,
                f"{len(failures)} file(s) failed to copy: "
                f"{first.strerror or first}",
            )
        return exported

    def is_archived(self) -> bool:
        """Returns True if workspace has been archived.

        Checks against configured storage provider (if any).
        """
        from chs.storage import StorageProviderFactory

        storage_provider = StorageProviderFactory.get_provider_for_run(
            self.workspace_name
        )
        if storage_provider:
            run_entry = self._app_data.get_run(self.workspace_name) or {}
            return bool(run_entry.get("is_archived", False))
        return True

    @property
    def is_workspace_created(self) -> bool:
        """Returns True if the workspace directory exists on disk."""
        return os.path.exists(self.path) and os.path.exists(
            os.path.join(self.path, ".ramble-workspace")
        )

    def archive(self) -> tuple[str | None, str | None, str | None, bool]:
        """Orchestrates archival of BoH and workspace using active provider.

        Returns:
            A tuple of (workspace_uri, json_boh_uri, html_boh_uri,
                        all_uploads_succeeded). Returns local paths if no
            storage provider is configured.
        """
        local_json_path = os.path.join(self.path, "bill_of_health.json")
        local_html_path = os.path.join(self.path, "bill_of_health.html")

        if not self.is_workspace_created:
            logger.debug(
                "Workspace %s is not a valid Ramble workspace. "
                "Skipping archival.",
                self.path,
            )
            return None, None, None, False

        try:
            provider = StorageProviderFactory.get_provider_for_run(
                self._workspace_name
            )
            if not provider:
                raise ex.ChsException(
                    "No storage provider configured for this run"
                )
        except Exception as e:
            logger.debug(
                "Storage provider not configured or failed to load. "
                "Skipping archival: %s",
                e,
            )
            return (
                None,
                local_json_path if os.path.exists(local_json_path) else None,
                local_html_path if os.path.exists(local_html_path) else None,
                False,
            )

        all_uploads_succeeded = True
        with ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="chs-boh-upload"
        ) as executor:
            boh_future = executor.submit(self._upload_boh, provider)
            archive_file = self._create_workspace_archive()
            boh_json_dest, boh_html_dest, boh_success = boh_future.result()

        if not boh_success:
            logger.debug("Failed to upload Bill of Health.")
            all_uploads_succeeded = False

        archive_size = _file_size(archive_file)
        ws_dest = (
            self._upload_workspace_archive(provider, archive_file)
            if archive_file
            else None
        )
        if not ws_dest:
            logger.debug("Failed to upload workspace archive.")
            all_uploads_succeeded = False

        uploads = {"workspace": (bool(ws_dest), archive_size)}
        if boh_json_dest or not boh_success:
            uploads["bill_of_health"] = (
                boh_success,
                sum(
                    _file_size(path)
                    for path, dest in (
                        (local_json_path, boh_json_dest),
                        (local_html_path, boh_html_dest),
                    )
                    if dest
                ),
            )
        telemetry_reporting.record_uploads(provider, uploads)

        return (
            provider.get_uri(ws_dest)
            if ws_dest
            else (
                str(archive_file)
                if archive_file and archive_file.exists()
                else None
            ),
            provider.get_uri(boh_json_dest)
            if boh_json_dest
            else (local_json_path if os.path.exists(local_json_path) else None),
            provider.get_uri(boh_html_dest)
            if boh_html_dest
            else (local_html_path if os.path.exists(local_html_path) else None),
            all_uploads_succeeded,
        )

    def _cleanup_inputs_dir(self) -> None:
        """Deletes the inputs directory in the workspace."""
        inputs_dir = os.path.join(self.path, "inputs")
        if os.path.exists(inputs_dir):
            logger.debug("Deleting inputs directory: %s", inputs_dir)
            try:
                shutil.rmtree(inputs_dir)
            except OSError as e:
                logger.debug(
                    "Failed to clean up the temporary inputs "
                    "directory at '%s'. Error: %s",
                    inputs_dir,
                    e,
                )

    def cleanup_workspace(self) -> None:
        # TODO: Implement the logic for this method.
        pass
