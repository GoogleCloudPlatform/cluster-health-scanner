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

"""Tests for Slurm TPU slice scripts, async startup, and job tracking."""

import http.server
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch

from chs import exceptions as ex
from chs.schedulers import slurm_dynamic as dyn
from chs.schedulers.slurm import SlurmScheduler, _script_container_image
from chs.testkit import context as testkit_context
from chs.utils.app_data import ChsAppData
from chs.utils.lifecycle import ReasonCode
from tests import slurm_tpu_fixtures as fx
from tests import test_slurm_dynamic as plan_tests

_D0, _D1 = "chstpu7x-tpudynnodeset-0", "chstpu7x-tpudynnodeset-1"
_DPAIR = [_D0, _D1]
_LOST = ("DEADLINE", ReasonCode.SLICE_LOST)
_OK, _RUN, _PEND = ("COMPLETED", None), ("RUNNING", None), ("PENDING", None)
_CANCEL, _TO = ("CANCELLED", None), ("TIMEOUT", None)


def _cp(out="", rc=0, err="", cmd=()):
    return subprocess.CompletedProcess(list(cmd), rc, out, err)


def _text(*parts):
    return Path(*parts).read_text().strip()


def _load(*parts):
    return json.loads(Path(*parts).read_text())


def _job(
    state,
    reason="None",
    nodes="(null)",
    admin="",
    job_id="301",
):
    return (
        f"JobId={job_id} JobName=chs-slice\n"
        f"   JobState={state} Reason={reason}\n"
        f"   NodeList={nodes}\n   Comment=chs-run-id=r1\n"
        f"   AdminComment={admin}\n"
    )


def _exp(ws, app, name, nodes):
    exp_dir = Path(ws, "experiments", app, "w", name)
    exp_dir.mkdir(parents=True, exist_ok=True)
    script = exp_dir / "slurm_experiment_sbatch"
    script.write_text(f"#!/bin/bash\n#SBATCH -N 1\n#SBATCH -w {nodes}\necho\n")
    return str(exp_dir)


def _spec(**overrides):
    base = dict(
        name="s-0",
        job_id="301",
        dir="",
        partition="tpu-dyn",
        layout="tpu7x=2x2x2",
        nodes=("d-0", "d-1"),
        is_dynamic=True,
        boot_budget=1800,
    )
    return dyn.SliceBootSpec(**{**base, **overrides})


def _pairs(states):
    return {k: (v.status, v.reason) for k, v in states.items()}


class FakeBootSlurm(plan_tests.FakeDynamicSlurm):
    """Answers sbatch, scontrol show job, sacct, squeue, and scancel."""

    def __init__(self, job_lines=None, sacct_lines=None, squeue="", **kwargs):
        super().__init__(**kwargs)
        self.job_lines = dict(job_lines or {})
        self.sacct_lines = dict(sacct_lines or {})
        self.squeue = squeue
        self.next_job = 301

    def __call__(self, cmd, check=False, timeout=None):
        if cmd[:2] == ["sbatch", "--parsable"]:
            self.calls.append(cmd)
            jid = str(self.next_job)
            self.next_job += 1
            return _cp(f"{jid};c\n", cmd=cmd)
        if cmd[:3] == ["scontrol", "show", "job"]:
            self.calls.append(cmd)
            if cmd[3] in self.job_lines:
                return _cp(self.job_lines[cmd[3]], cmd=cmd)
            return _cp(rc=1, err="Invalid job id specified", cmd=cmd)
        if cmd[0] in ("sacct", "squeue", "scancel"):
            self.calls.append(cmd)
            out = (
                "".join(self.sacct_lines.values())
                if cmd[0] == "sacct"
                else (self.squeue if cmd[0] == "squeue" else "")
            )
            return _cp(out, cmd=cmd)
        return super().__call__(cmd, check, timeout)


class SliceBootTrackerTest(unittest.TestCase):
    def wait(self, timeline, budget=1800, slice_dir="", is_dynamic=True):
        now = [0.0]
        spec = _spec(dir=slice_dir, boot_budget=budget, is_dynamic=is_dynamic)
        tracker = dyn.SliceBootTracker({"s-0": spec}, clock=lambda: now[0])

        def show(_job_id):
            return [v for at, v in timeline if now[0] >= at][-1]

        for _ in range(500):
            if not tracker.unsettled:
                return tracker.results["s-0"]
            tracker.poll(show)
            now[0] += 10
        self.fail("SliceBootTracker did not settle")

    def test_parse_scontrol_job_preserves_multiline_admin_comment(self):
        admin = "GCP Error: Network=foo Reason=bar\nline 2 details"
        text = (
            _job(
                "PENDING",
                "launch failed requeued held",
                "(null)",
                admin,
            )
            + "   WorkDir=/ws/slices\n"
        )
        parsed = dyn.parse_scontrol_job(text)
        want = dyn.SlurmJob("PENDING", "launch failed requeued held", admin)
        self.assertEqual(parsed, want)
        self.assertEqual(dyn.parse_scontrol_job(_job("PENDING")).reason, "")
        for st in ("STAGE_OUT", "SIGNALING", "RESIZING"):
            self.assertEqual(dyn.holder_job_status(st), "RUNNING", st)
        self.assertEqual(dyn.holder_job_status("REQUEUE_FED"), "PENDING")

    def test_boot_success_fast_completion_and_marker_refresh(self):
        ok = dyn.BootResult("301")
        run = _job("RUNNING", nodes="d-0")
        timelines = (
            [(0, _job("PENDING")), (10, _job("CONFIGURING")), (170, run)],
            [
                (0, _job("PENDING", "Resources", admin="benign-tag")),
                (240, _job("CONFIGURING")),
                (420, run),
            ],
            [(0, _job("COMPLETED", nodes="d-[0-1]"))],
        )
        for tl in timelines:
            self.assertEqual(self.wait(tl), ok)

        with tempfile.TemporaryDirectory() as tmp:
            tr = dyn.SliceBootTracker(
                {"s-0": _spec(dir=tmp)}, clock=lambda: 0.0
            )
            self.assertEqual(tr.poll(lambda _: _job("COMPLETING")), ([], {}))

            def touch(d):
                Path(d, "s-0.started").write_text("")

            with patch("chs.schedulers.slurm_dynamic.refresh_nfs_dir", touch):
                got = tr.poll(lambda _: _job("REQUEUED", nodes="d-0"))
            self.assertEqual(got, (["s-0"], {}))
            self.assertEqual(
                self.wait([(0, _job("REQUEUED"))], slice_dir=tmp), ok
            )

    def test_failures_timeouts_and_spec_defaults(self):
        ns = ReasonCode.NOT_SCHEDULED
        cfg, can = _job("CONFIGURING"), _job("CANCELLED")
        cases = (
            ([(0, _job("PENDING", "Resources"))], ns, False),
            ([(0, _job("PENDING", "PartitionTimeLimit"))], ns, False),
            ([(0, _job("PENDING", "BeginTime", admin="GCP Quota"))], ns, False),
            ([(0, _job("NODE_FAIL", "ResumeTimeout"))], ns, False),
            ([(0, cfg), (30, can)], None, True),
            ([(0, cfg)], ns, False),
        )
        for tl, reason, cancelled in cases:
            res = self.wait(tl, budget=600)
            self.assertEqual((res.reason, res.cancelled), (reason, cancelled))
        self.assertNotIn("reason None", self.wait([(0, cfg)], 600).message)

        st = dyn.SliceBootSpec.from_inventory(
            "s-0", {"is_dynamic": False, "nodes": ["t-0"]}
        )
        dy = dyn.SliceBootSpec.from_inventory("s-1", {"is_dynamic": True})
        self.assertEqual(st.boot_budget, dyn.BOOT_MARGIN_SEC)
        self.assertEqual(dy.boot_budget, 1200 + dyn.BOOT_MARGIN_SEC)


class SliceSubmissionAndLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(logging.disable, logging.root.manager.disable)
        logging.disable(logging.CRITICAL)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.ws = self.tmp / "ws1"
        self.cfg = self.ws / "configs"
        self.slices_dir = self.ws / "slices"
        self.nodes_dir = self.cfg / "nodes"
        self.app_data = ChsAppData(data_dir=str(self.tmp / "app_data"))
        self.gce = self.enterContext(
            patch("chs.utils.gcp.query_gce_instances_info")
        )
        self.resolve_project = self.enterContext(
            patch(
                "chs.schedulers.base.BaseScheduler._resolve_project_id",
                return_value="p",
            )
        )

    def scheduler(self, fake, partitions="tpu-dyn", layout="tpu7x=2x2x2"):
        sched = SlurmScheduler(partitions=partitions, layout=layout)
        self.enterContext(
            patch.object(sched, "_run_slurm_cmd", side_effect=fake)
        )
        sched.resolve_raw_nodes()
        sched.suite_deadline = 1080
        return sched

    def submit(self, sched, specs, ws=None, app_data=None):
        tws = Path(ws or self.ws)
        tcfg = tws / "configs"
        tcfg.mkdir(parents=True, exist_ok=True)
        with (
            patch.object(sched, "_ensure_enroot_directories"),
            patch("chs.image.get_version", return_value="0.6.0"),
        ):
            sched.write_ramble_config(
                str(tcfg),
                [{"name": "tpu-info"}],
                "tpu7x-standard-4t",
                sched.suite_deadline,
                "r1",
            )
        dirs = [_exp(tws, app, name, nodes) for app, name, nodes in specs]
        sched.bind_run_context(app_data or self.app_data, "ws1", str(tws))
        return sched.submit_experiments(dirs)

    def write_inv(self, nodes=("d-0", "d-1"), job_id=""):
        self.cfg.mkdir(parents=True, exist_ok=True)
        self.slices_dir.mkdir(parents=True, exist_ok=True)
        job = {
            "is_dynamic": True,
            "job_id": job_id,
            "dir": str(self.slices_dir),
            "partition": "tpu-dyn",
            "layout": "tpu7x=2x2x2",
            "nodes": list(nodes),
        }
        inv = {
            "nodes": list(nodes),
            "tpu_slices": {"s-0": list(nodes)},
            "tpu_slice_topologies": {"s-0": "2x2x2"},
            "tpu_slice_jobs": {"s-0": job},
        }
        testkit_context.write_inventory(str(self.cfg), inv)

    def mark(self, key, code, err=None):
        d = self.ws / "experiments" / key
        d.mkdir(parents=True, exist_ok=True)
        (d / ".chs_exit").write_text(f"{code}\n")
        if err:
            (d / ".chs_step_err").write_text(f"{err}\n")

    def poll_holder(self, sacct_st, scontrol="", ids=(), sched=None):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            if cmd[0] == "sacct":
                return _cp(f"301|{sacct_st}\n")
            return (
                _cp(scontrol)
                if cmd[:3] == ["scontrol", "show", "job"]
                else _cp()
            )

        s = sched or SlurmScheduler()
        s.bind_run_context(None, "", str(self.ws))
        with patch.object(s, "_run_slurm_cmd", side_effect=run):
            return s.poll_jobs(list(ids)), calls

    def test_pre_submit_hardware_topology_and_direct_submission(self):
        sched = self.scheduler(FakeBootSlurm())
        self.assertEqual(
            sched.detect_nodes_hardware(_DPAIR), ["tpu7x-standard-4t"]
        )
        self.assertEqual(sched.project_id, "p")
        self.gce.assert_not_called()

        self.resolve_project.side_effect = ex.ChsSchedulerException("no adc")
        sched2 = self.scheduler(FakeBootSlurm())
        self.assertEqual(
            sched2.detect_nodes_hardware(_DPAIR), ["tpu7x-standard-4t"]
        )
        self.assertIsNone(sched2.project_id)

        self.assertFalse(SlurmScheduler().uses_custom_submission(str(self.ws)))
        self.cfg.mkdir(parents=True, exist_ok=True)
        with (
            patch.object(sched, "_ensure_enroot_directories"),
            patch("chs.image.get_version", return_value="0.6.0"),
            patch("google.auth.default") as mock_auth,
        ):
            sched.write_ramble_config(
                str(self.cfg),
                [{"name": "tpu-info"}],
                "tpu7x-standard-4t",
                1080,
                "r1",
            )
        mock_auth.assert_not_called()
        self.assertEqual(_load(self.ws, "topology.json"), {})
        self.assertTrue(sched.uses_custom_submission(str(self.ws)))

    def test_submit_sbatch_flags_grouping_resubmit_and_tier2(self):
        fake = FakeBootSlurm()
        sched = self.scheduler(fake)
        j2d = self.submit(
            sched,
            [
                ("info", "i0", _D0),
                ("info", "i1", _D1),
                ("coll", "c", ",".join(_DPAIR)),
            ],
        )
        self.assertEqual(
            set(j2d), {"301:info/w/i0", "301:info/w/i1", "301:coll/w/c"}
        )
        (sbatch,) = fake.commands("sbatch", "--parsable")
        script = self.slices_dir / "tpu-dyn-0.sh"
        flags = {
            "--layout=tpu7x=2x2x2",
            ",".join(_DPAIR),
            "chs-slice-tpu-dyn-0",
            "--comment=chs-run-id=r1",
            "--time=35",
            f"--chdir={self.slices_dir}",
            str(self.slices_dir / "tpu-dyn-0-%j.out"),
        }
        self.assertTrue(flags <= set(sbatch))
        self.assertNotIn("--gres", " ".join(sbatch))
        self.assertEqual(sbatch[-1], str(script))
        self.assertTrue(os.access(script, os.X_OK))
        body = script.read_text()
        self.assertIn("i0/slurm_experiment_sbatch &", body)
        self.assertIn("wait\n", body)
        self.assertIn("c/slurm_experiment_sbatch &\nwait\n", body)
        self.assertEqual(_text(j2d["301:info/w/i0"], ".slurm_job"), "301")

        exp0 = j2d["301:info/w/i0"]
        markers = [
            self.slices_dir / "tpu-dyn-0.started",
            *(
                Path(exp0, f)
                for f in (".chs_exit", ".chs_step_exit", ".chs_step_err")
            ),
        ]
        for m in markers:
            m.write_text("1")
        ov = [
            _exp(self.ws, "info", "d0", _D0),
            _exp(self.ws, "info", "d1", ",".join(_DPAIR)),
        ]
        self.assertEqual(len(sched.submit_experiments([exp0, *ov])), 3)
        self.assertFalse(any(m.exists() for m in markers))
        self.assertIn("info/w#1", script.read_text())

        sf = FakeBootSlurm(
            sinfo=fx.TPU7X_SINFO,
            partitions=fx.TPU7X_PARTITIONS,
            topology=fx.TPU7X_TOPOCONF,
        )
        static = self.scheduler(sf, partitions="tpu", layout=None)
        sws = self.tmp / "static_ws"
        with patch.object(static, "get_topology", return_value={}):
            self.submit(static, [("info", "f", "tpu7x-tpunodeset-0")], ws=sws)
        (scmd,) = sf.commands("sbatch", "--parsable")
        self.assertIn(f"--deadline=now+{300 + 35 * 60}seconds", scmd)
        self.assertIn("--no-requeue", scmd)
        self.assertIn("--exclusive", scmd)
        self.assertNotIn("--gres", " ".join(scmd))
        t2 = _exp(sws, "gemm", "s", "tpu7x-tpunodeset-2")
        fresh = SlurmScheduler()
        with patch.object(fresh, "_run_slurm_cmd", side_effect=sf):
            self.assertEqual(
                fresh.submit_experiments([t2]), {"302:gemm/w/s": t2}
            )
        ids = [s.job_id for s in fresh._ensure_boot_tracker().slices.values()]
        self.assertEqual(ids, ["302"])

    def test_submit_validation_rollback_and_cancel_dedup(self):
        fake = FakeBootSlurm()
        sched = self.scheduler(fake, layout="tpu7x=2x2x1")
        with self.assertRaisesRegex(ex.ChsSchedulerException, "in no planned"):
            self.submit(
                sched, [("info", "ok", _D0), ("coll", "bad", ",".join(_DPAIR))]
            )
        self.assertEqual(fake.commands("sbatch"), [])

        def fail_second(cmd, **kw):
            if cmd[0] == "sbatch" and fake.commands("sbatch"):
                raise subprocess.CalledProcessError(1, cmd, stderr="down")
            return fake(cmd, **kw)

        with patch.object(sched, "_run_slurm_cmd", side_effect=fail_second):
            with self.assertRaisesRegex(ex.ChsSchedulerException, "down"):
                self.submit(sched, [("info", "a", _D0), ("info", "b", _D1)])
        self.assertEqual(fake.commands("scancel"), [["scancel", "301"]])

        fake2 = FakeBootSlurm()
        sched2 = self.scheduler(fake2, layout="tpu7x=2x2x1")
        orig_write = testkit_context.write_inventory

        def fail_inv(cfg, inv):
            if fake2.commands("sbatch"):
                raise OSError("disk full")
            orig_write(cfg, inv)

        with patch.object(
            testkit_context, "write_inventory", side_effect=fail_inv
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.submit(sched2, [("info", "a", _D0), ("info", "b", _D1)])
        self.assertEqual(fake2.commands("scancel"), [["scancel", "301", "302"]])

        with patch.object(sched2, "_run_slurm_cmd", return_value=_cp()) as run:
            sched2.cancel_jobs(["301:a", "301:b", "88"])
        run.assert_called_once_with(["scancel", "301", "88"])

    def test_async_boot_partial_failure_retry_and_all_failed(self):
        j301 = _job("NODE_FAIL", "ResumeTimeout", job_id="301")
        j302 = _job("RUNNING", job_id="302")
        fake = FakeBootSlurm(
            {"301": j301, "302": j302},
            {"302": "302|RUNNING\n"},
        )
        sched = self.scheduler(fake, layout="tpu7x=2x2x1")
        jobs = self.submit(sched, [("info", "a", _D0), ("info", "b", _D1)])
        with patch.object(
            sched,
            "_show_slice_job",
            side_effect=[j301, ex.ChsSchedulerException("t")],
        ):
            with self.assertRaises(ex.ChsSchedulerException):
                sched.poll_jobs(list(jobs))

        want = {
            "301:info/w/a": ("DEADLINE", ReasonCode.NOT_SCHEDULED),
            "302:info/w/b": _RUN,
        }
        self.assertEqual(_pairs(sched.poll_jobs(list(jobs))), want)
        self.assertEqual(fake.commands("scancel"), [["scancel", "301"]])

        for i, (line, cancel) in enumerate(
            (
                (_job("NODE_FAIL", "ResumeTimeout"), [["scancel", "301"]]),
                (_job("CANCELLED"), []),
            )
        ):
            f_all = FakeBootSlurm({"301": line})
            s_all = self.scheduler(f_all)
            j_all = self.submit(s_all, [("info", "i", _D0)], self.tmp / f"w{i}")
            with self.assertRaises(ex.ChsExecutionException):
                s_all.poll_jobs(list(j_all))
            self.assertEqual(f_all.commands("scancel"), cancel)

        err_cp = _cp(rc=1, err="Socket timed out")
        with patch.object(sched, "_run_slurm_cmd", return_value=err_cp):
            with self.assertRaisesRegex(ex.ChsSchedulerException, "timed out"):
                sched._show_slice_job("301")

    def test_node_metadata_ingestion_sync(self):
        wd = str(self.slices_dir)
        fake = FakeBootSlurm(
            {"301": _job("RUNNING", nodes=f"{_D0},{_D1}")},
            {"301": "301|RUNNING\n"},
        )
        sched = self.scheduler(fake)
        self.app_data.update_run("ws1", {"run_id": "r1"})
        jobs = self.submit(sched, [("info", "i0", _D0), ("info", "i1", _D1)])

        def write_node(node, inst, phys_host, **topo):
            data = {
                "node": node,
                "instance_id": inst,
                "physical_host": phys_host,
                "physical_host_topology": topo,
            }
            (self.nodes_dir / f"{node}.json").write_text(json.dumps(data))

        write_node(_D0, "id-0", "/b/s1/h0", block="b", subblock="s1", host="h0")
        write_node(_D1, "id-1", "", block="b", subBlock="s2", host="h1")
        d0_path = self.nodes_dir / f"{_D0}.json"
        d0_data = json.loads(d0_path.read_text())
        d0_data["accelerator_ids"] = [
            "chip_b_" + "x" * 24,
            "chip_a_" + "x" * 24,
        ]
        d0_path.write_text(json.dumps(d0_data))
        (self.slices_dir / "tpu-dyn-0.started").write_text("")
        self.mark("info/w/i0", 0)
        got = _pairs(sched.poll_jobs(list(jobs)))
        self.assertEqual(got, {"301:info/w/i0": _OK, "301:info/w/i1": _RUN})
        self.gce.assert_not_called()

        fresh = SlurmScheduler()
        fresh.sync_run_metadata(self.app_data, "ws1", str(self.ws))
        rec = self.app_data.get_run("ws1")
        self.assertEqual(rec["node_to_instance_id"], {_D0: "id-0", _D1: "id-1"})
        self.assertEqual(
            rec["node_to_physical_host"], {_D0: "/b/s1/h0", _D1: "/b/s2/h1"}
        )
        self.assertEqual(
            _load(self.ws, "topology.json"), {"b": {"s1": [_D0], "s2": [_D1]}}
        )
        hm0 = {
            "partition": "tpu-dyn",
            "tpu_topology": "2x2x2",
            "instance_id": "id-0",
        }
        self.assertEqual(_load(self.ws, "host_metadata.json")[_D0], hm0)
        want_hw = {_D0: ["chip_a_" + "x" * 24, "chip_b_" + "x" * 24]}
        self.assertEqual(_load(self.ws, "hardware_ids.json"), want_hw)
        shutil.rmtree(self.nodes_dir)
        (self.ws / "hardware_ids.json").unlink()
        static_fresh = SlurmScheduler()
        static_fresh.sync_run_metadata(self.app_data, "ws1", str(self.ws))
        self.assertEqual(_load(self.ws, "host_metadata.json")[_D0], hm0)
        self.assertEqual(static_fresh.get_accelerator_ids(_DPAIR), want_hw)
        self.assertEqual(_load(self.ws, "hardware_ids.json"), want_hw)
        dyn.refresh_nfs_dir(wd)
        self.assertFalse(list(self.slices_dir.glob(".chs_nfs_sync.*")))
        dyn.refresh_nfs_dir(str(self.ws / "missing"))
        dyn.refresh_nfs_dir("")

    def test_status_mapping_signals_and_ordinary_jobs(self):
        self.write_inv()
        self.mark("a/w/done", 1)
        sched = SlurmScheduler()
        sched.bind_run_context(None, "", str(self.ws))

        def mixed_cmd(cmd, **kw):
            if cmd[0] == "squeue":
                return _cp("301|RUNNING\n")
            return (
                _cp("301|PENDING\n") if "-X" in cmd else _cp("77|COMPLETED\n")
            )

        with patch.object(sched, "_run_slurm_cmd", side_effect=mixed_cmd):
            got = _pairs(
                sched.poll_jobs(["301:a/w/done", "301:a/w/next", "77"])
            )
        self.assertEqual(
            got, {"301:a/w/done": _OK, "301:a/w/next": _RUN, "77": _OK}
        )

        def one(state, key):
            return _pairs(self.poll_holder(state, ids=[key])[0])[key]

        for s in ("NODE_FAIL", "PREEMPTED", "COMPLETED"):
            self.assertEqual(one(s, "301:a/w/next"), _LOST, s)
        for s, exp in (
            ("CANCELLED", _CANCEL),
            ("CANCELLED by 1000", _CANCEL),
            ("TIMEOUT", _TO),
            ("CONFIGURING", _PEND),
            ("PENDING", _PEND),
            ("RUNNING", _RUN),
        ):
            self.assertEqual(one(s, "301:a/w/next"), exp, s)

        self.mark("a/w/crash", 134)
        self.assertEqual(one("RUNNING", "301:a/w/crash"), _OK)
        self.assertEqual(one("NODE_FAIL", "301:a/w/crash"), _OK)
        self.mark("a/w/oom", 137)
        self.assertEqual(one("RUNNING", "301:a/w/oom"), _OK)
        self.assertEqual(one("CANCELLED", "301:a/w/oom"), _CANCEL)
        self.assertEqual(one("COMPLETED", "301:a/w/oom"), _OK)
        self.assertEqual(one("SUSPENDED", "301:a/w/next"), _RUN)
        self.assertEqual(one("STOPPED", "301:a/w/next"), _RUN)

        self.mark("a/w/sig", 143)
        for s, exp in (
            ("CANCELLED", _CANCEL),
            ("NODE_FAIL", _LOST),
            ("RUNNING", _RUN),
            ("COMPLETING", _RUN),
            ("COMPLETED", _OK),
        ):
            self.assertEqual(one(s, "301:a/w/sig"), exp, s)

        self.mark("a/w/dead", 1, "node_fail")
        self.mark("a/w/hung", 143, "timeout")
        self.mark("a/w/abrt", 143, "aborted")
        flushing = self.ws / "experiments" / "a/w/flushing"
        flushing.mkdir(parents=True)
        (flushing / ".chs_step_err").write_text("timeout\n")
        self.assertEqual(one("RUNNING", "301:a/w/dead"), _RUN)
        self.assertEqual(one("TIMEOUT", "301:a/w/dead"), _LOST)
        self.assertEqual(one("RUNNING", "301:a/w/flushing"), _RUN)
        ids = ["301:a/w/done", "301:a/w/dead", "301:a/w/hung", "301:a/w/abrt"]
        logging.disable(logging.NOTSET)
        with self.assertLogs("chs.schedulers.slurm", "WARNING") as logs:
            ended, _ = self.poll_holder("COMPLETED", ids=ids)
        want = {
            "301:a/w/done": _OK,
            "301:a/w/dead": _LOST,
            "301:a/w/hung": _TO,
            "301:a/w/abrt": _OK,
        }
        self.assertEqual(_pairs(ended), want)
        self.assertIn("TPU slice job 301 ended (NODE_FAIL)", logs.output[0])
        nf_ids = ["301:a/w/done", "301:a/w/abrt", "301:a/w/none"]
        nf, _ = self.poll_holder("NODE_FAIL", ids=nf_ids)
        self.assertEqual(
            _pairs(nf),
            {"301:a/w/done": _OK, "301:a/w/abrt": _LOST, "301:a/w/none": _LOST},
        )

    def test_sticky_lost_late_nfs_and_errors(self):
        self.write_inv(job_id="301")
        (self.slices_dir / "s-0.started").write_text("")
        self.mark("a/w/a", 0)
        sched = SlurmScheduler()
        st, calls = self.poll_holder("REQUEUED", ids=["301:a/w/a", "301:a/w/b"])
        self.assertEqual(_pairs(st), {"301:a/w/a": _OK, "301:a/w/b": _LOST})
        self.assertIn(["scancel", "301"], calls)
        st, _ = self.poll_holder(
            "NODE_FAIL", _job("NODE_FAIL"), ["301:a/w/a", "301:a/w/b"], sched
        )
        self.assertEqual(_pairs(st), {"301:a/w/a": _OK, "301:a/w/b": _LOST})
        with patch.object(
            sched,
            "_run_slurm_cmd",
            return_value=_cp("301|CANCELLED\n"),
        ):
            self.assertEqual(
                _pairs(sched.poll_jobs(["301:a/w/b"]))["301:a/w/b"], _LOST
            )

        late = self.ws / "experiments" / "a/w/late"
        late.mkdir(parents=True)

        def appear(d):
            if d == str(late):
                self.mark("a/w/late", 0)

        with patch("chs.schedulers.slurm_dynamic.refresh_nfs_dir", appear):
            got, _ = self.poll_holder("COMPLETED", ids=["301:a/w/late"])
        self.assertEqual(got["301:a/w/late"].status, "COMPLETED")

        for sacct_resp in (_cp(rc=1, err="db busy"), _cp("")):

            def failing(cmd, resp=sacct_resp, **kw):
                if cmd[0] == "sacct":
                    return resp
                return _cp(rc=1, err="slurm_load_jobs error: Invalid job id")

            with patch.object(
                SlurmScheduler, "_run_slurm_cmd", side_effect=failing
            ):
                with self.assertRaises(ex.ChsSchedulerException):
                    SlurmScheduler().poll_jobs(["301:a/w/a"])

        (self.ws / "configs" / "chs_inventory.json").write_text("{bad")
        with self.assertRaises(ex.ChsSchedulerException):
            sched.uses_custom_submission(str(self.ws))

    def test_run_host_slice_and_cluster_metadata_hooks(self):
        sched = SlurmScheduler(partitions="tpu-dyn", layout="tpu7x=2x2x2")
        with patch.object(sched, "_run_slurm_cmd", side_effect=FakeBootSlurm()):
            nodes = sched.get_nodes_under_test()
        sched.node_to_instance_id[_D0] = "12345"
        sched.node_to_physical_host[_D0] = "/c/r/h0"
        self.assertEqual(
            sched.get_run_metadata(["n1"], "tpu7x-standard-4t"),
            {"node_to_physical_host": {_D0: "/c/r/h0"}},
        )
        self.assertEqual(sched.get_run_metadata(["n1"], "a3-megagpu-8g"), {})
        self.assertEqual(
            sched.get_tpu_slices_tested(nodes),
            [{"topology": "2x2x2", "nodes": _DPAIR}],
        )
        base = {"partition": "tpu-dyn", "tpu_topology": "2x2x2"}
        self.assertEqual(
            sched.get_host_metadata(nodes),
            {_D0: {**base, "instance_id": "12345"}, _D1: base},
        )
        self.write_inv(nodes=_DPAIR)
        det = SlurmScheduler()
        det.bind_run_context(None, "", str(self.ws))
        self.assertEqual(det.get_host_metadata(_DPAIR)[_D0], base)
        gpu = SlurmScheduler()
        gpu.node_to_instance_id["gpu-0"] = "999"
        self.assertEqual(gpu.get_host_metadata(["gpu-0"]), {})
        ver = Mock(jax="0.12.0", libtpu="0.0.50")
        with patch("chs.tpu_runtime_versions.load", return_value=ver):
            got = sched.get_cluster_metadata(nodes, "tpu7x-standard-4t")
            self.assertEqual(
                got, {"jax_version": "0.12.0", "libtpu_version": "0.0.50"}
            )
            self.assertEqual(
                sched.get_cluster_metadata(nodes, "a3-megagpu-8g"), {}
            )


class SliceScriptTest(unittest.TestCase):
    """Runs rendered self-contained slice scripts with bash."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.script = self.dir / "s-0.sh"
        self.started = self.dir / "s-0.started"
        self.nodes_dir = self.dir / "configs" / "nodes"
        self.log = self.dir / "order.log"
        self.stub_bin = self.dir / "stub_bin"
        stub = self.stub_bin / "srun"
        stub.parent.mkdir(parents=True)
        stub.write_text("#!/bin/bash\nexit 0\n")
        stub.chmod(0o755)

    def exp(self, name, code=0, sleep=0, extra=""):
        script = self.dir / name / "slurm_experiment_sbatch"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(
            f"cat >/dev/null\necho start {name} >> {self.log}\n"
            f"pwd > cwd.txt\nsleep {sleep}\necho end {name} >> {self.log}\n"
            f"echo out-{name}\n{extra}exit {code}\n"
        )
        return str(script)

    def run_slice(self, rows, env=None):
        self.script.write_text(
            dyn.render_slice_script(
                rows,
                started_marker=str(self.started),
                nodes_dir=str(self.nodes_dir),
            )
        )
        self.script.chmod(0o755)
        extra_env = dict(env or {})
        path = extra_env.pop("PATH", f"{self.stub_bin}:{os.environ['PATH']}")
        return subprocess.run(
            ["bash", str(self.script)],
            cwd=self.dir,
            env={"PATH": path, "SLURM_JOB_ID": "301", **extra_env},
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_runs_groups_and_propagates_step_exit(self):
        sib = self.nodes_dir / "other-slice.json"
        sib.parent.mkdir(parents=True)
        sib.write_text('{"instance_id": "keep"}\n')
        tail = "date +%s > .slurm_script_end_time\n"
        rows = [
            ("g1", self.exp("a", sleep=0.1)),
            ("g1", self.exp("b", code=3)),
            ("g2", self.exp("c", extra=f"echo 2 > .chs_step_exit\n{tail}")),
        ]
        res = self.run_slice(rows)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue(sib.exists())
        for name, code in (("a", "0"), ("b", "3"), ("c", "2")):
            self.assertEqual(_text(self.dir, name, ".chs_exit"), code)
            self.assertEqual(
                _text(self.dir, name, "cwd.txt"), str(self.dir / name)
            )
        self.assertEqual(_text(self.dir, "a", "slurm-301.out"), "out-a")
        order = _text(self.log).splitlines()
        self.assertGreater(
            order.index("start c"),
            max(order.index("end a"), order.index("end b")),
        )
        self.log.unlink()
        req = self.run_slice(
            [("g", self.exp("a"))], {"SLURM_RESTART_COUNT": "1"}
        )
        self.assertEqual(req.returncode, 1)
        self.assertFalse(self.log.exists())

    def test_captures_node_metadata_before_touching_started(self):
        seen, topo = (
            [],
            {"cluster": "c1", "block": "b1", "subBlock": "sb1", "host": "h1"},
        )
        url = "/computeMetadata/v1/instance/attributes/physical_host_topology"
        routes = {
            "/computeMetadata/v1/instance/id": b"987654321",
            url: json.dumps(topo).encode(),
        }

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.headers.get("Metadata-Flavor"))
                body = routes.get(self.path)
                self.send_response(200 if body is not None else 404)
                self.end_headers()
                if body is not None:
                    self.wfile.write(body)

            def log_message(self, *_args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        srun = self.dir / "bin" / "srun"
        srun.parent.mkdir(parents=True)
        srun.write_text(
            f"#!/bin/bash\n[[ -e {self.started} ]] && exit 9\n"
            "while [[ $# -gt 0 && $1 != python3 ]]; do shift; done\nshift 2\n"
            'code="${1//http:\\/\\/metadata.google.internal\\//'
            f'http:\\/\\/127.0.0.1:{srv.server_address[1]}\\/}}"\n'
            'SLURMD_NODENAME=dyn-0 python3 -c "$code" "$2"\n'
        )
        srun.chmod(0o755)
        res = self.run_slice(
            [("g", self.exp("a"))],
            {
                "PATH": f"{srun.parent}:{os.environ['PATH']}",
                "SLURM_JOB_NUM_NODES": "1",
            },
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue(self.started.exists())
        self.assertEqual(seen, ["Google", "Google", "Google"])
        self.assertEqual(
            _load(self.nodes_dir, "dyn-0.json"),
            {
                "node": "dyn-0",
                "instance_id": "987654321",
                "physical_host": "",
                "physical_host_topology": topo,
            },
        )

    def test_forwards_term_and_int_to_experiment_scripts(self):
        for sig, want_rc in ((signal.SIGTERM, 143), (signal.SIGINT, 130)):
            for count in (1, 2):
                with self.subTest(sig=sig.name, count=count):
                    ready = self.dir / f"ready-{sig.name}-{count}"
                    caught = self.dir / f"caught-{sig.name}-{count}"
                    rows = []
                    for i in range(count):
                        s = self.dir / f"exp-{sig.name}-{count}-{i}.sh"
                        s.write_text(
                            f"#!/bin/bash\n"
                            f"trap 'echo {i} >> {caught}; exit 0' TERM\n"
                            f"echo {i} >> {ready}\n"
                            f"sleep 10 & wait\n"
                        )
                        rows.append(("g", str(s)))
                    self.script.write_text(
                        dyn.render_slice_script(
                            rows,
                            started_marker=str(self.started),
                            nodes_dir=str(self.nodes_dir),
                        )
                    )
                    self.started.unlink(missing_ok=True)
                    proc = subprocess.Popen(
                        ["bash", str(self.script)],
                        cwd=self.dir,
                        env={
                            "PATH": f"{self.stub_bin}:{os.environ['PATH']}",
                            "SLURM_JOB_ID": "301",
                        },
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if (
                            ready.exists()
                            and len(ready.read_text().splitlines()) == count
                        ):
                            break
                        time.sleep(0.05)
                    self.assertTrue(ready.exists())
                    self.assertEqual(len(ready.read_text().splitlines()), count)
                    proc.send_signal(sig)
                    _, err = proc.communicate(timeout=5)
                    self.assertEqual(proc.returncode, want_rc, err)
                    self.assertEqual(
                        sorted(caught.read_text().splitlines()),
                        [str(i) for i in range(count)],
                    )

    def test_waits_for_nested_wrapper_cleanup_and_skips_next_step(self):
        ready = self.dir / "nested-ready"
        flushed = self.dir / "nested-flushed"
        step2 = self.dir / "nested-step2"
        inner = self.dir / "inner.sh"
        inner.write_text(
            f"#!/bin/bash\n"
            f"trap 'sleep 0.2; echo ok > {flushed}; exit 143' TERM\n"
            f"echo ok > {ready}\n"
            f"sleep 10 & wait\n"
        )
        exp = self.dir / "nested-exp.sh"
        exp.write_text(f"#!/bin/bash\nbash {inner}\necho bad > {step2}\n")
        self.script.write_text(
            dyn.render_slice_script(
                [("g", str(exp))],
                started_marker=str(self.started),
                nodes_dir=str(self.nodes_dir),
            )
        )
        self.started.unlink(missing_ok=True)
        proc = subprocess.Popen(
            ["bash", str(self.script)],
            cwd=self.dir,
            env={
                "PATH": f"{self.stub_bin}:{os.environ['PATH']}",
                "SLURM_JOB_ID": "301",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not ready.exists():
            time.sleep(0.05)
        self.assertTrue(ready.exists())
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=5)
        self.assertEqual(proc.returncode, 143, err)
        self.assertTrue(flushed.exists())
        self.assertFalse(step2.exists())


class TestAcceleratorIdProbe(unittest.TestCase):
    @staticmethod
    def _varint(val: int) -> bytes:
        out = bytearray()
        while True:
            b = val & 0x7F
            val >>= 7
            out.append(b | 0x80 if val else b)
            if not val:
                return bytes(out)

    @classmethod
    def _ld(cls, field: int, data: bytes) -> bytes:
        return cls._varint((field << 3) | 2) + cls._varint(len(data)) + data

    @classmethod
    def _resp(cls, chips: list[str | None]) -> bytes:
        buf = bytearray()
        for idx, chip in enumerate(chips):
            entry = bytearray()
            entry += cls._varint((1 << 3) | 0) + cls._varint(idx)
            entry += cls._varint((2 << 3) | 1) + b"\x00" * 8
            if chip is not None:
                entry += cls._ld(3, chip.encode("utf-8"))
            entry += cls._varint((4 << 3) | 5) + b"\x00" * 4
            entry += cls._ld(20, b"ignored")
            buf += cls._ld(1, bytes(entry))
        return bytes(buf)

    @staticmethod
    def _probe_ns() -> dict:
        ns: dict = {"__name__": "probe"}
        exec(dyn._ACCELERATOR_IDS_PYTHON, ns)
        return ns

    def test_decode_and_validate(self):
        ns = self._probe_ns()
        decode = ns["_decode_chip_ids"]
        valid = ns["_valid_chip_ids"]
        id_a = "A" * 15 + "_-" + "a" * 15
        id_b = "B" * 30
        self.assertEqual(decode(b""), [])
        self.assertEqual(
            decode(self._resp([id_b, id_a, id_b])), [id_b, id_a, id_b]
        )
        self.assertEqual(
            valid(decode(self._resp([id_b, id_a, id_b]))), [id_a, id_b]
        )
        self.assertEqual(decode(self._resp([id_a, None])), [id_a, ""])
        for bad in (
            [],
            ["0", "1"],
            ["9" * 32],
            ["short"],
            [id_a, "1"],
            [id_a, ""],
        ):
            self.assertEqual(valid(bad), [])
        for raw in (
            b"\x80",
            b"\x0a\x05ab",
            b"\x08",
            b"\x0b",
            b"\x00",
            b"\x11\x00",
        ):
            with self.assertRaises(ValueError):
                decode(raw)

    def test_fetch_retries_and_non_retryable(self):
        ns = self._probe_ns()
        fetch = ns["_fetch_accelerator_ids"]
        id_a = "A" * 30

        class FakeRpcError(Exception):
            def __init__(self, code):
                self._code = code

            def code(self):
                return self._code

        codes = types.SimpleNamespace(
            UNAVAILABLE="UNAVAILABLE",
            DATA_LOSS="DATA_LOSS",
            DEADLINE_EXCEEDED="DEADLINE_EXCEEDED",
            UNIMPLEMENTED="UNIMPLEMENTED",
        )
        seen_opts = []
        outcomes = iter(
            [
                FakeRpcError(codes.UNAVAILABLE),
                FakeRpcError(codes.DATA_LOSS),
                self._resp(["0", "1"]),
                self._resp([]),
                self._resp([id_a, id_a]),
            ]
        )

        class FakeChannel:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def unary_unary(self, method):
                assert method == "/libtpu.tpunetd.VBARControl/GetHostMetrics"

                def call(req, timeout=None):
                    assert req == b""
                    nxt = next(outcomes)
                    if isinstance(nxt, Exception):
                        raise nxt
                    return nxt

                return call

        fake_grpc = types.SimpleNamespace(
            StatusCode=codes,
            RpcError=FakeRpcError,
            insecure_channel=lambda t, options=None: (
                seen_opts.append((t, options)) or FakeChannel()
            ),
        )
        with (
            patch.dict(sys.modules, {"grpc": fake_grpc}),
            patch("time.sleep"),
        ):
            self.assertEqual(fetch(budget_sec=5.0), [id_a])
        self.assertEqual(
            seen_opts, [("localhost:8353", [("grpc.enable_http_proxy", 0)])]
        )

        outcomes = iter([FakeRpcError(codes.UNIMPLEMENTED)])
        with (
            patch.dict(sys.modules, {"grpc": fake_grpc}),
            patch("time.sleep") as mock_sleep,
        ):
            self.assertEqual(fetch(budget_sec=5.0), [])
        mock_sleep.assert_not_called()

        with patch.dict(sys.modules, {"grpc": None}):
            self.assertEqual(fetch(budget_sec=1.0), [])

    def test_script_container_image_and_render_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "chs:0.6.sqsh"
            img.write_text("")
            s1 = root / "s1.sh"
            s1.write_text(
                f"srun --container-image={img} --container-writable\n"
            )
            self.assertEqual(_script_container_image(str(s1)), str(img))
            s2 = root / "s2.sh"
            s2.write_text("srun --container-image={container_path}\n")
            self.assertEqual(_script_container_image(str(s2)), "")
            s3 = root / "s3.sh"
            s3.write_text("srun echo hi\n")
            self.assertEqual(_script_container_image(str(s3)), "")
            exp_dir = root / "exp"
            exp_dir.mkdir()
            sbatch = exp_dir / "slurm_experiment_sbatch"
            sbatch.write_text('. "execute_experiment"\n')
            (exp_dir / "execute_experiment").write_text(
                f"srun --container-image={img} --container-writable\n"
            )
            self.assertEqual(_script_container_image(str(sbatch)), str(img))
            rendered = dyn.render_slice_script(
                [("g", str(s1))],
                started_marker=str(root / "started"),
                nodes_dir=str(root / "nodes"),
                container_image=str(img),
            )
            self.assertIn(f"--container-image={img}", rendered)
            self.assertIn(
                f"--container-mounts={root / 'nodes'}:{root / 'nodes'}",
                rendered,
            )
            self.assertIn(
                "env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV", rendered
            )
            self.assertLess(
                rendered.index("touch "), rendered.index("--container-image=")
            )
            no_img = dyn.render_slice_script([("g", str(s3))])
            self.assertNotIn("--container-image=", no_img)

    def test_main_merges_without_clobbering_existing_fields(self):
        ns = self._probe_ns()
        id_a = "A" * 30
        with tempfile.TemporaryDirectory() as tmp:
            node_file = Path(tmp) / "dyn-0.json"
            node_file.write_text(
                json.dumps({"node": "dyn-0", "instance_id": "42"})
            )
            ns["_fetch_accelerator_ids"] = lambda: []
            with (
                patch.dict(os.environ, {"SLURMD_NODENAME": "dyn-0"}),
                patch.object(sys, "argv", ["probe", tmp]),
            ):
                ns["_main"]()
            self.assertEqual(
                json.loads(node_file.read_text()),
                {"node": "dyn-0", "instance_id": "42"},
            )
            ns["_fetch_accelerator_ids"] = lambda: [id_a]
            with (
                patch.dict(os.environ, {"SLURMD_NODENAME": "dyn-0"}),
                patch.object(sys, "argv", ["probe", tmp]),
            ):
                ns["_main"]()
            self.assertEqual(
                json.loads(node_file.read_text()),
                {
                    "node": "dyn-0",
                    "instance_id": "42",
                    "accelerator_ids": [id_a],
                },
            )


if __name__ == "__main__":
    unittest.main()
