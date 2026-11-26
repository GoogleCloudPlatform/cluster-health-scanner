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

"""Generates Bill of Health from Ramble JSON results."""

from datetime import UTC, datetime
import json
import logging
import os
import re
import chs.core.plugin_manager
from chs.core.utils.rendering import is_event_metric
from typing import Any
import uuid
import yaml
from chs.protos import bill_of_health_pb2 as pb
from chs.tier_manager import TestStatus
from google.protobuf.timestamp_pb2 import Timestamp
from google.protobuf import json_format
from chs.testkit import build_thresholds
from chs.utils.app_data import ChsAppData
from chs.utils import formatting, lifecycle
from chs.version import get_version


logger = logging.getLogger(__name__)

_NODE_NAME_RE = re.compile(r"[a-zA-Z0-9_-]+")
_DOTTED_NODE_NAME_RE = re.compile(r"[a-zA-Z0-9_.-]+")


def _has_verdict(result: pb.TestResult) -> bool:
    return result.result_status == pb.RESULT_STATUS_SUCCESS or any(
        m.validation_criteria.result_status == pb.RESULT_STATUS_FAILED
        for m in result.metrics
    )


def _dot_segment_spans(token: str) -> set[str]:
    """Returns every run of whole dot-separated segments in token.

    "x.a.b." yields "x", "a", "b", "x.a", "a.b", "x.a.b" (and spans with
    the empty trailing segment), so a dotted node name matches wherever a
    "." or a non-name character borders it, as with the per-node regex.
    """
    parts = token.split(".")
    return {
        ".".join(parts[i:j])
        for i in range(len(parts))
        for j in range(i + 1, len(parts) + 1)
    }


class NodeContextMatcher:
    """Boundary-safe O(tokens) matcher for finding target node names in text.

    A name matches when no letter, digit, "_" or "-" touches either end.
    """

    def __init__(self, target_names: set[str]):
        self._simple_targets = {
            name for name in target_names if _NODE_NAME_RE.fullmatch(name)
        }
        self._dotted_targets = {
            name
            for name in target_names
            if name not in self._simple_targets
            and _DOTTED_NODE_NAME_RE.fullmatch(name)
        }
        self._complex_targets = [
            (
                name,
                re.compile(
                    r"(?<![a-zA-Z0-9_-])"
                    + re.escape(name)
                    + r"(?![a-zA-Z0-9_-])"
                ),
            )
            for name in target_names
            if name not in self._simple_targets
            and name not in self._dotted_targets
        ]
        self._cache: dict[str, tuple[str, ...]] = {}

    def match(self, ctx: str) -> tuple[str, ...]:
        """Returns target node names appearing as whole tokens in ctx."""
        matched = self._cache.get(ctx)
        if matched is not None:
            return matched

        found: list[str] = []
        if self._simple_targets:
            tokens = set(_NODE_NAME_RE.findall(ctx))
            found.extend(tokens & self._simple_targets)
        if self._dotted_targets:
            spans = set()
            for token in _DOTTED_NODE_NAME_RE.findall(ctx):
                spans |= _dot_segment_spans(token)
            found.extend(spans & self._dotted_targets)
        for name, pat in self._complex_targets:
            if pat.search(ctx):
                found.append(name)
        matched = tuple(found)
        self._cache[ctx] = matched
        return matched


class BOHGenerator:
    """Generates Bill of Health from Ramble JSON results."""

    def __init__(
        self,
        file_path: str,
        base_log_dir: str | None = None,
        cluster_type: str = "slurm",
        success_criteria_mapping: (
            dict[str, dict[str, dict[str, str]]] | None
        ) = None,
        gcs_base_path: str | None = None,
        thresholds_path: str | None = None,
        skip_validation: bool = False,
    ):
        self.file_path = file_path
        self.base_log_dir = base_log_dir
        self.cluster_type = cluster_type
        self.report = pb.BillOfHealth()
        self.success_criteria_mapping = success_criteria_mapping or {}
        self.pm = chs.core.plugin_manager.PluginManager()
        self.gcs_base_path = gcs_base_path
        self.thresholds_path = thresholds_path
        self.skip_validation = skip_validation
        self.raw_thresholds = {} if skip_validation else self._load_thresholds()
        self.app_data = ChsAppData()

    def _load_thresholds(self) -> dict:
        """Loads thresholds from workspace or default path."""
        path = self.thresholds_path
        explicit = bool(path)
        if not path and self.file_path:
            workspace_dir = os.path.dirname(self.file_path)
            path = os.path.join(workspace_dir, "thresholds.yaml")

        if path:
            if os.path.exists(path):
                try:
                    with open(path, "r") as f:
                        logger.debug("Loading thresholds from %s", path)
                        data = yaml.safe_load(f) or {}
                        return data
                except (yaml.YAMLError, OSError) as e:
                    logger.warning(
                        "Failed to load performance thresholds "
                        "configuration file from '%s'. Error: %s",
                        path,
                        e,
                    )
                    if explicit:
                        raise ValueError(
                            f"Failed to load explicit thresholds file {path}: "
                            f"{e}"
                        ) from e
            else:
                if explicit:
                    raise FileNotFoundError(
                        f"Explicit thresholds file not found at {path}"
                    )

        return build_thresholds()

    def _get_timestamp(self) -> Timestamp:
        ts = Timestamp()
        ts.FromDatetime(datetime.now(UTC))
        return ts

    def _parse_foms(self, foms: list[dict[str, Any]]) -> list[pb.Metric]:
        """Extracts metrics from list of FOM objects."""
        metrics = []
        for fom in foms:
            key = fom.get("name", "unknown")
            raw_val = fom.get("value")
            unit = fom.get("units", "")

            metric = pb.Metric(key=key)
            if unit:
                metric.unit = unit
            origin = fom.get("origin")
            if origin:
                metric.metadata.fields["origin"].string_value = str(origin)

            if isinstance(raw_val, bool):
                metric.value.bool_value = raw_val
            elif isinstance(raw_val, (int, float)):
                metric.value.number_value = float(raw_val)
            elif raw_val is not None:
                val = str(raw_val)
                lower_val = val.lower()
                if lower_val == "true":
                    metric.value.bool_value = True
                elif lower_val == "false":
                    metric.value.bool_value = False
                else:
                    try:
                        metric.value.number_value = float(val)
                    except ValueError:
                        metric.value.string_value = val

            metrics.append(metric)
        return metrics

    def _evaluate_metric_conditions(
        self,
        metric: pb.Metric | None,
        conditions: dict[str, Any],
        aliases: dict[str, str],
        ramble_vars: dict[str, Any] = None,
    ) -> bool:
        """Evaluates conditions against run variables and metric context."""
        if not conditions:
            return True

        metric_context = (
            metric.metadata.fields["context"].string_value
            if metric and "context" in metric.metadata.fields
            else ""
        )
        context_parts = (
            [part.strip() for part in metric_context.split(",")]
            if metric_context
            else []
        )

        for condition_name, expected_condition_value in conditions.items():
            resolved_condition_name = aliases.get(
                condition_name, condition_name
            )

            if ramble_vars and resolved_condition_name in ramble_vars:
                if str(ramble_vars[resolved_condition_name]) != str(
                    expected_condition_value
                ):
                    return False
            elif metric is not None:
                if str(expected_condition_value) not in context_parts:
                    return False
        return True

    def _split_test_result_per_node(
        self, test_result: pb.TestResult
    ) -> list[pb.TestResult]:
        targets = list(test_result.target_resources)
        if not targets:
            return []

        template = pb.TestResult()
        template.CopyFrom(test_result)
        template.ClearField("target_resources")
        template.ClearField("metrics")

        target_names = {t.node_name.strip() for t in targets}
        matcher = NodeContextMatcher(target_names)
        metrics_by_node: dict[str, list[pb.Metric]] = {
            name: [] for name in target_names
        }

        for metric in test_result.metrics:
            fields = metric.metadata.fields
            if "node" in fields:
                metric_node = fields["node"].string_value.strip()
                bucket = metrics_by_node.get(metric_node)
                if bucket is not None:
                    bucket.append(metric)
                continue

            ctx = (
                fields["context"].string_value.strip()
                if "context" in fields
                else ""
            )
            if not ctx or ctx in ("null", "unknown"):
                if is_event_metric(metric) and len(target_names) > 1:
                    broadcast = pb.Metric()
                    broadcast.CopyFrom(metric)
                    broadcast.metadata.fields["attributed"].bool_value = False
                    metric = broadcast
                for bucket in metrics_by_node.values():
                    bucket.append(metric)
                continue

            for name in matcher.match(ctx):
                metrics_by_node[name].append(metric)

        physical_hosts: dict[str, str] = {}
        if "physical_hosts" in template.metadata.fields:
            physical_hosts = dict(template.metadata["physical_hosts"])
            del template.metadata.fields["physical_hosts"]
        split_results = []
        for target in targets:
            node_result = pb.TestResult()
            node_result.CopyFrom(template)
            node_result.target_resources.add(
                node_name=target.node_name, instance_id=target.instance_id
            )
            if node_host := physical_hosts.get(target.node_name):
                node_result.metadata.update(
                    {"physical_hosts": {target.node_name: node_host}}
                )
            node_result.metrics.extend(
                metrics_by_node[target.node_name.strip()]
            )
            split_results.append(node_result)
        return split_results

    def _evaluate_thresholds(
        self,
        machine_type: str,
        test_result: pb.TestResult,
        ramble_vars: dict[str, Any] = None,
    ) -> None:
        """Evaluates metrics against thresholds defined in thresholds.yaml."""
        test_name = test_result.test_name

        default_cfg = self.raw_thresholds.get("default", {}).get(test_name, {})
        machine_cfg = self.raw_thresholds.get(machine_type, {}).get(
            test_name, {}
        )

        if not default_cfg and not machine_cfg:
            test_result.result_status = pb.RESULT_STATUS_UNKNOWN
            return

        merged_thresholds = {}
        merged_thresholds.update(default_cfg.get("thresholds", {}))
        merged_thresholds.update(machine_cfg.get("thresholds", {}))

        comp_type = machine_cfg.get("type") or default_cfg.get("type")
        if not comp_type:
            logger.debug(
                "Missing comparison type configuration for test "
                "'%s'. Validation will be skipped.",
                test_name,
            )
            test_result.result_status = pb.RESULT_STATUS_UNKNOWN
            return

        resolved_name = self.pm.resolve_test_name(test_name)
        plugin = self.pm.get_plugin(resolved_name or test_name)
        aliases = plugin.get_fom_aliases()
        relative_pairs = plugin.get_relative_fom_keys()

        overall_success = True
        metrics_map = {m.key: m for m in test_result.metrics}

        flattened_thresholds = []
        for metric_name, metric_threshold_configs in merged_thresholds.items():
            threshold_config_list = (
                metric_threshold_configs
                if isinstance(metric_threshold_configs, list)
                else [metric_threshold_configs]
            )

            for threshold_config in threshold_config_list:
                if isinstance(threshold_config, dict):
                    threshold_value = threshold_config.get("value")
                    conditions = threshold_config.get("conditions", {})
                else:
                    threshold_value = threshold_config
                    conditions = {}

                # Reduce numeric TPU/GPU test thresholds by 5% at runtime
                # to account for typical performance variance and our
                # rounding logic requirements.
                if (
                    isinstance(threshold_value, (int, float))
                    and not isinstance(threshold_value, bool)
                    and comp_type == "min"
                ):
                    reduced_value = float(threshold_value) * 0.95
                    threshold_value = round(reduced_value)

                if not self._evaluate_metric_conditions(
                    None, conditions, aliases, ramble_vars
                ):
                    continue

                flattened_thresholds.append(
                    (metric_name, threshold_value, conditions)
                )

        if not flattened_thresholds:
            test_result.result_status = pb.RESULT_STATUS_UNKNOWN
            return

        if comp_type == "relative":
            for th_key, th_val, conditions in flattened_thresholds:
                validation = pb.ValidationCriteria(
                    comparator=pb.Comparator.COMPARATOR_GTE, name=th_key
                )
                validation.expected_value.number_value = float(th_val)

                for pair in relative_pairs:
                    ach_key, peak_key = pair
                    peak_metric = metrics_map.get(peak_key)
                    if not peak_metric:
                        logger.debug(
                            "Missing metric: Peak metric '%s' is "
                            "required for the "
                            "relative threshold but was not found",
                            peak_key,
                        )
                        overall_success = False
                        continue

                    achieved_metric_found = False
                    for m in test_result.metrics:
                        if m.key == ach_key:
                            achieved_metric_found = True
                            if not self._evaluate_metric_conditions(
                                m,
                                conditions,
                                aliases,
                                ramble_vars,
                            ):
                                continue
                            ach_val = (
                                m.value.number_value
                                if m.value.HasField("number_value")
                                else 0
                            )
                            peak_val = (
                                peak_metric.value.number_value
                                if peak_metric.value.HasField("number_value")
                                else 0
                            )

                            if peak_val > 0:
                                ratio = ach_val / peak_val
                                is_pass = ratio >= float(th_val)
                            else:
                                ratio = 0
                                is_pass = False

                            m.metadata.fields["relative"].number_value = ratio
                            m.metadata.fields[
                                "relative_formula"
                            ].string_value = f"{ach_key} / {peak_key}"

                            m_validation = pb.ValidationCriteria()
                            m_validation.CopyFrom(validation)
                            m_validation.result_status = (
                                pb.RESULT_STATUS_SUCCESS
                                if is_pass
                                else pb.RESULT_STATUS_FAILED
                            )
                            m.validation_criteria.CopyFrom(m_validation)

                            if not is_pass:
                                overall_success = False

                    if not achieved_metric_found:
                        overall_success = False

        else:
            for th_key, th_val, conditions in flattened_thresholds:
                raw_fom_name = aliases.get(th_key, th_key)

                found_metric = False
                for metric in test_result.metrics:
                    if metric.key == raw_fom_name:
                        found_metric = True
                        if not self._evaluate_metric_conditions(
                            metric,
                            conditions,
                            aliases,
                            ramble_vars,
                        ):
                            continue
                        validation = pb.ValidationCriteria(name=th_key)
                        if isinstance(th_val, bool):
                            validation.comparator = pb.Comparator.COMPARATOR_EQ
                        elif comp_type == "min":
                            validation.comparator = pb.Comparator.COMPARATOR_GTE
                        elif comp_type == "scalar":
                            validation.comparator = pb.Comparator.COMPARATOR_EQ

                        if isinstance(th_val, bool):
                            validation.expected_value.bool_value = th_val
                        elif isinstance(th_val, (int, float)):
                            validation.expected_value.number_value = float(
                                th_val
                            )
                        else:
                            validation.expected_value.string_value = str(th_val)

                        is_pass = False
                        if (
                            metric.value.HasField("number_value")
                            and isinstance(th_val, (int, float))
                            and not isinstance(th_val, bool)
                        ):
                            obs_val = metric.value.number_value
                            if comp_type == "min":
                                is_pass = obs_val >= float(th_val)
                            elif comp_type == "scalar":
                                is_pass = obs_val == float(th_val)
                        elif metric.value.HasField("bool_value") and isinstance(
                            th_val, bool
                        ):
                            obs_val = metric.value.bool_value
                            is_pass = obs_val == th_val
                        elif metric.value.HasField(
                            "string_value"
                        ) and not isinstance(th_val, bool):
                            obs_val = metric.value.string_value
                            is_pass = obs_val.lower() == str(th_val).lower()

                        validation.result_status = (
                            pb.RESULT_STATUS_SUCCESS
                            if is_pass
                            else pb.RESULT_STATUS_FAILED
                        )
                        metric.validation_criteria.CopyFrom(validation)

                        if not is_pass:
                            overall_success = False

                if not found_metric:
                    overall_success = False

        if overall_success and not any(
            m.HasField("validation_criteria") for m in test_result.metrics
        ):
            test_result.result_status = pb.RESULT_STATUS_UNKNOWN
            return

        test_result.result_status = (
            pb.RESULT_STATUS_SUCCESS
            if overall_success
            else pb.RESULT_STATUS_FAILED
        )

    def _extract_test_info(self, exp: dict[str, Any]) -> tuple[str, str, str]:
        """Extracts test name and level, delegating to plugins if available."""
        exp_name = exp.get("experiment_name", "test_name_unidentified")
        app_name = exp.get("application_name", "")

        resolved_name = self.pm.resolve_test_name(exp_name)
        if resolved_name is None and app_name:
            resolved_name = self.pm.resolve_test_name(app_name)

        plugin = self.pm.get_plugin(resolved_name or exp_name)

        return plugin.extract_test_info(exp)

    def _get_result_status(self, success_criteria: dict[str, str]) -> int:
        """Maps experiment success criteria to ResultStatus."""
        if not success_criteria:
            return pb.RESULT_STATUS_UNKNOWN

        statuses = {s.upper() for s in success_criteria.values()}

        if "FAILED" in statuses:
            return pb.RESULT_STATUS_FAILED
        if "TIMEOUT" in statuses:
            return pb.RESULT_STATUS_TIMEOUT
        if "CANCELLED" in statuses:
            return pb.RESULT_STATUS_CANCELLED
        if statuses == {"PASSED"}:
            return pb.RESULT_STATUS_SUCCESS

        return pb.RESULT_STATUS_UNKNOWN

    def _add_system_info_from_app_data(self, run_data: dict[str, Any]) -> None:
        """Adds system information to the report from the run entry."""
        try:
            if run_data:
                command_statement = run_data.get("command_statement", "")
                if command_statement:
                    self.report.system_info.metadata.fields[
                        "command_statement"
                    ].string_value = command_statement
                machine_type = run_data.get("machine_type", "")
                if machine_type:
                    self.report.system_info.metadata.fields[
                        "machine_type"
                    ].string_value = machine_type
                tests = run_data.get("tests", [])
                if tests:
                    self.report.system_info.metadata.fields[
                        "tests"
                    ].string_value = ", ".join(t["name"] for t in tests)
                storage = run_data.get("storage")
                if storage:
                    self.report.system_info.metadata.fields[
                        "storage"
                    ].string_value = formatting.format_storage_path(storage)
                for key, value in run_data.get("cluster_metadata", {}).items():
                    if value:
                        self.report.system_info.metadata.fields[
                            key
                        ].string_value = str(value)
        except Exception as e:
            logger.debug(
                "Failed to retrieve system information from "
                "application data cache. Error: %s",
                e,
            )

    def generate(self) -> pb.BillOfHealth:
        """Generates the Bill of Health report."""
        try:
            with open(self.file_path, "r") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.debug("Error reading JSON results: %s", e)
            logger.error(
                "Failed to read raw diagnostic results. The final Bill "
                "of Health report cannot be generated."
            )
            return self.report

        self.report.report_id = data.get("workspace_name", str(uuid.uuid4()))
        self.report.chs_version = get_version()
        self.report.created_at.CopyFrom(self._get_timestamp())

        self.report.system_info.type = f"{self.cluster_type.upper()}_CLUSTER"
        if self.skip_validation:
            self.report.metadata.fields["skip_validation"].bool_value = True

        run_data = self.app_data.get_run(self.report.report_id) or {}
        self._add_system_info_from_app_data(run_data)

        node_mapping = run_data.get("node_to_instance_id", {})
        host_mapping = run_data.get("node_to_physical_host") or {}
        job_entries = run_data.get("job_entries", {})
        executed_exp_dirs = {
            job.get("experiment_dir")
            for job in job_entries.values()
            if job.get("experiment_dir")
        }
        # First job entry per experiment directory name.
        job_entry_by_exp_name: dict[str, dict[str, Any]] = {}
        for entry in job_entries.values():
            job_entry_by_exp_name.setdefault(
                os.path.basename(entry.get("experiment_dir") or ""), entry
            )

        for exp in data.get("experiments", []):
            exp_name = exp.get("experiment_name", "")
            # Experiment chs is used to inject other experiments;
            # hardcoding the skip for now.
            if exp_name == "chs":
                continue

            # Skip experiments that were never submitted for execution
            exp_dir = exp.get("RAMBLE_VARIABLES", {}).get("experiment_run_dir")
            if (
                executed_exp_dirs
                and exp_dir
                and exp_dir not in executed_exp_dirs
            ):
                continue

            test_result = pb.TestResult()
            desc = ""
            (
                test_result.test_name,
                test_result.test_level,
                desc,
            ) = self._extract_test_info(exp)

            if desc:
                test_result.metadata.fields["description"].string_value = desc

            tags = exp.get("TAGS", [])
            if tags:
                test_result.metadata.fields["tags"].list_value.extend(tags)

            ramble_vars = exp.get("RAMBLE_VARIABLES", {})
            ramble_raw_vars = exp.get("RAMBLE_RAW_VARIABLES", {})

            log_file = ramble_vars.get("log_file")
            # TODO: Update log file link to point to the actual log file in
            # bucket. Currently, it points to log files inside workspace. I'll
            # update it after the followup PR on uploading logs to bucket.
            if log_file:
                if self.base_log_dir:
                    log_file = os.path.relpath(log_file, self.base_log_dir)
                test_result.metadata.fields["log_file"].string_value = log_file
            else:
                test_result.metadata.fields["log_file"].string_value = ""
            if self.gcs_base_path:
                gcs_path = f"{self.gcs_base_path}/{log_file}"
                test_result.metadata.fields[
                    "gcs_log_file"
                ].string_value = gcs_path

            node = ramble_vars.get("node")
            target_nodes = [node] if node else ramble_raw_vars.get("nodes", [])
            for n in target_nodes:
                test_result.target_resources.add(
                    node_name=n, instance_id=node_mapping.get(n, "")
                )
            hosts = {
                n: host_mapping[n] for n in target_nodes if host_mapping.get(n)
            }
            if hosts:
                test_result.metadata.update({"physical_hosts": hosts})

            resolved_name = self.pm.resolve_test_name(test_result.test_name)
            plugin = self.pm.get_plugin(resolved_name)

            contexts = exp.get("CONTEXTS", [])
            if contexts:
                contexts_to_process = plugin.get_required_contexts(contexts)

                for ctx in contexts_to_process:
                    foms = ctx.get("foms", [])
                    metrics = self._parse_foms(foms)

                    ctx_name = ctx.get("name", "unknown")
                    parsed_metadata = (
                        plugin.parse_context_metadata(ctx_name) or {}
                    )
                    context = parsed_metadata.get("context", ctx_name)
                    if context in ("null", "unknown", None):
                        context = ""
                    parsed_metadata["context"] = context

                    for metric in metrics:
                        for k, v in parsed_metadata.items():
                            if isinstance(v, bool):
                                metric.metadata.fields[k].bool_value = v
                            elif isinstance(v, (int, float)):
                                metric.metadata.fields[k].number_value = float(
                                    v
                                )
                            else:
                                metric.metadata.fields[k].string_value = str(v)

                    test_result.metrics.extend(metrics)

            matching_entry = job_entry_by_exp_name.get(exp_name, {})
            job_status = matching_entry.get("status", "UNKNOWN").upper()
            machine_type = ramble_vars.get("machine_type", "default")
            incomplete = job_status in lifecycle.TIME_EXCEEDED_PB_STATUSES
            reason_code = ""

            if incomplete:
                test_result.result_status = lifecycle.TIME_EXCEEDED_PB_STATUSES[
                    job_status
                ]
                reason_code = matching_entry.get("reason_code", "")
            elif self.skip_validation:
                test_result.result_status = pb.RESULT_STATUS_UNKNOWN

            results_to_add = [test_result]
            per_node_results = (
                plugin.creates_per_node_results()
                and len(test_result.target_resources) > 1
            )
            if per_node_results:
                results_to_add = self._split_test_result_per_node(test_result)

            for result in results_to_add:
                if hasattr(plugin, "post_process_test_result"):
                    plugin.post_process_test_result(result)

                node_reported_metrics = per_node_results and any(
                    m.metadata.fields["context"].string_value
                    and not is_event_metric(m)
                    for m in result.metrics
                )
                if not self.skip_validation and (
                    not incomplete or node_reported_metrics
                ):
                    self._evaluate_thresholds(
                        machine_type, result, exp | ramble_vars
                    )
                if incomplete and not _has_verdict(result):
                    result.result_status = test_result.result_status
                    if reason_code:
                        result.metadata.fields[
                            "reason_code"
                        ].string_value = reason_code
                self.report.test_results.append(result)

        self._append_skipped_resources(
            run_data.get("skipped_resources"), node_mapping
        )
        return self.report

    def _append_skipped_resources(
        self,
        skipped_data: dict[str, Any] | None,
        node_mapping: dict[str, str],
    ) -> None:
        """Appends RESULT_STATUS_SKIPPED entries from run metadata."""
        if not skipped_data:
            return

        nodepools = skipped_data.get("nodepools", {})
        nodes_dict = skipped_data.get("nodes", {})
        if not nodepools and not nodes_dict:
            return

        executed_tests = list(
            dict.fromkeys(
                (tr.test_name, tr.test_level) for tr in self.report.test_results
            )
        )
        if not executed_tests:
            tests_field = self.report.system_info.metadata.fields.get("tests")
            if tests_field and tests_field.string_value:
                executed_tests = [
                    (t.strip(), "")
                    for t in tests_field.string_value.split(",")
                    if t.strip()
                ]
        if not executed_tests:
            executed_tests = [("pre-flight", "")]

        pool_nodes_seen = {
            n for info in nodepools.values() for n in info.get("nodes", [])
        }
        nodes_by_reason: dict[str, list[str]] = {}
        for node_name, reason in nodes_dict.items():
            if node_name not in pool_nodes_seen:
                nodes_by_reason.setdefault(reason, []).append(node_name)

        def _add_skipped(
            test_name: str,
            test_level: str,
            targets: list[str],
            reason: str,
            nodepool: str = "",
        ) -> None:
            tr = pb.TestResult(
                test_name=test_name,
                test_level=test_level,
                result_status=pb.RESULT_STATUS_SKIPPED,
            )
            for name in targets:
                tr.target_resources.add(
                    node_name=name,
                    instance_id=node_mapping.get(name, ""),
                )
            tr.metadata.fields["reason"].string_value = reason
            if nodepool:
                tr.metadata.fields["nodepool"].string_value = nodepool
            self.report.test_results.append(tr)

        for test_name, test_level in executed_tests:
            for pool, info in nodepools.items():
                pool_nodes = info.get("nodes", [])
                _add_skipped(
                    test_name,
                    test_level,
                    pool_nodes or [pool],
                    info.get("reason", ""),
                    nodepool=pool,
                )
            for reason, node_names in nodes_by_reason.items():
                _add_skipped(test_name, test_level, node_names, reason)


def parse_tier_results_from_boh(
    boh: pb.BillOfHealth | str, expected_tests: set[str]
) -> tuple[dict[str, TestStatus], bool]:
    """
    Parses the protobuf into a dictionary of explicit TestStatus enums.
    Missing data defaults to ERROR.
    """
    if isinstance(boh, str):
        with open(boh, "r") as f:
            boh_json = f.read()
        boh_pb = pb.BillOfHealth()
        json_format.Parse(boh_json, boh_pb)
        boh = boh_pb

    tier_results = {test: TestStatus.ERROR for test in expected_tests}
    incomplete_tests = {
        r.test_name
        for r in boh.test_results
        if r.result_status in lifecycle.TIME_EXCEEDED_PB_STATUSES.values()
    }
    has_hard_failure = False

    for result in boh.test_results:
        test = result.test_name
        if test in expected_tests:
            if result.result_status == pb.ResultStatus.RESULT_STATUS_FAILED:
                tier_results[test] = TestStatus.DEGRADED
            elif result.result_status == pb.ResultStatus.RESULT_STATUS_SUCCESS:
                if (
                    tier_results[test] != TestStatus.DEGRADED
                    and test not in incomplete_tests
                ):
                    tier_results[test] = TestStatus.HEALTHY

        for m in result.metrics:
            if is_event_metric(m):
                has_hard_failure = True

    return tier_results, has_hard_failure
