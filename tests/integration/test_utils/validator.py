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

"""Generic Integration Test Validator Utility for CHS."""

from dataclasses import dataclass, field
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional

import yaml

from chs.testkit import build_thresholds


def _is_finite_number(val: Any) -> bool:
    """Returns True for finite int/float values (excluding bool and NaN/inf)."""
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
    )


def _metric_value_ci(metrics: Dict[str, Any], key: str) -> Any:
    """Looks up a metric value by exact key, falling back to case-folding."""
    if key in metrics:
        return metrics[key]
    key_lower = key.lower()
    for actual_key, value in metrics.items():
        if actual_key.lower() == key_lower:
            return value
    return None


def _check_metric_caps(
    actual_metrics: Dict[str, Any], expected_metrics: Dict[str, Any]
) -> tuple[List[str], Dict[str, Any]]:
    """Checks upper-bound (<=) numeric caps or string equality for link metrics.

    Returns:
      (failures, checked_actual) containing only the checked metric keys.
    """
    failures: List[str] = []
    checked_actual: Dict[str, Any] = {}
    for key, exp_val in expected_metrics.items():
        act_val = _metric_value_ci(actual_metrics, key)
        checked_actual[key] = act_val
        if act_val is None:
            failures.append(f"Missing metric '{key}'")
        elif isinstance(exp_val, (int, float)) and not isinstance(
            exp_val, bool
        ):
            if not math.isfinite(exp_val):
                failures.append(f"{key}: non-finite max threshold '{exp_val}'")
            elif not _is_finite_number(act_val) or float(act_val) > float(
                exp_val
            ):
                failures.append(f"{key}: expected <= {exp_val}, got {act_val}")
        elif str(act_val) != str(exp_val):
            failures.append(f"{key}: expected {exp_val}, got {act_val}")
    return failures, checked_actual


def _first_numeric_metric(
    metrics: Dict[str, Any], keys: tuple[str, ...]
) -> Optional[float]:
    """Returns the first key in `keys` that holds a numeric value.

    Keys are tried in order so that standardized metric names take precedence
    over legacy aliases. Values that cannot be coerced to a float are skipped
    rather than aborting the lookup.
    """
    for key in keys:
        value = metrics.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (ValueError, TypeError):
            continue
    return None


@dataclass(frozen=True)
class ValidationContext:
    """Normalized, scheduler-agnostic test execution context."""

    nodepool: str = ""
    node_index: int = 0
    test_name: str = ""
    actual_outcome: str = "PASSED"
    metrics: Dict[str, Any] = field(default_factory=dict)
    degraded_links: List[Dict[str, Any]] = field(default_factory=list)
    logs: str = ""
    stderr: str = ""
    error_code: Optional[str] = None

    @classmethod
    def from_boh_result(
        cls,
        boh_match: Dict[str, Any],
        target_scenario: Dict[str, Any],
        combined_logs: str = "",
        stderr: str = "",
    ) -> "ValidationContext":
        """Normalizes raw BOH TestResult into ValidationContext."""
        raw_status = None
        for k in ("status", "result_status", "resultStatus"):
            if k in boh_match and boh_match[k] is not None:
                raw_status = boh_match[k]
                break
        if raw_status is None or str(raw_status).upper() in (
            "RESULT_STATUS_UNKNOWN",
            "UNKNOWN",
        ):
            status_val = "UNKNOWN"
        else:
            status_val = str(raw_status)
        test_name = boh_match.get("test_name") or boh_match.get("test", "")
        raw_metrics = boh_match.get("metrics", [])
        metadata = boh_match.get("metadata")
        raw_err = boh_match.get("error_code") or (
            metadata.get("error_code") if isinstance(metadata, dict) else None
        )
        error_code = (
            str(raw_err) if raw_err is not None and str(raw_err) != "" else None
        )

        status_upper = status_val.strip().upper()
        if status_upper.startswith("RESULT_STATUS_"):
            status_upper = status_upper[len("RESULT_STATUS_") :]

        PASSED_TOKENS = {"SUCCESS", "PASSED", "1"}
        FAILED_TOKENS = {"FAILED", "FAILURE", "2"}
        if status_upper in PASSED_TOKENS:
            status = "PASSED"
        elif status_upper in FAILED_TOKENS:
            status = "FAILED"
        else:
            status = status_upper

        metrics_dict = {}
        if isinstance(raw_metrics, list):
            for m in raw_metrics:
                if isinstance(m, dict) and "key" in m:
                    val = m.get("value")
                    if isinstance(val, dict):
                        val = val.get(
                            "numberValue",
                            val.get("stringValue", val.get("boolValue", val)),
                        )
                    metrics_dict[m["key"]] = val
        elif isinstance(raw_metrics, dict):
            metrics_dict = dict(raw_metrics)

        alias_map = {
            "Peak Detected Bandwidth": "bandwidth",
            "Avg. Bus Bandwidth": "bandwidth",
            "bandwidth (median)": "bandwidth",
            "Throughput (median)": "Throughput",
            "Value": "Throughput",
        }
        for orig_k, alias_k in alias_map.items():
            if orig_k in metrics_dict and alias_k not in metrics_dict:
                metrics_dict[alias_k] = metrics_dict[orig_k]
        if "Value" in metrics_dict and "performance" not in metrics_dict:
            metrics_dict["performance"] = metrics_dict["Value"]
        rate_val = _first_numeric_metric(
            metrics_dict, ("Achieved Bandwidth", "Rate")
        )
        peak_val = _first_numeric_metric(
            metrics_dict, ("Peak Bandwidth", "PEAK Bandwidth")
        )

        if (
            rate_val is not None
            and peak_val is not None
            and peak_val > 0
            and "efficiency" not in metrics_dict
        ):
            metrics_dict["efficiency"] = rate_val / peak_val

        raw_degraded = boh_match.get("degraded_links", [])
        if not isinstance(raw_degraded, list):
            raw_degraded = []

        # Collect error strings from metrics and metadata
        error_parts = []
        if stderr:
            error_parts.append(stderr)

        for m_key, m_val in metrics_dict.items():
            if isinstance(m_val, str) and any(
                term in m_key.lower()
                for term in ("error", "fail", "stderr", "fault", "warn")
            ):
                error_parts.append(m_val)

        if isinstance(metadata, dict):
            for meta_key in (
                "error_message",
                "error",
                "stderr",
                "failure_reason",
            ):
                meta_val = metadata.get(meta_key)
                if isinstance(meta_val, str) and meta_val:
                    error_parts.append(meta_val)

        actual_stderr = "\n".join(error_parts)
        actual_logs = (
            f"{combined_logs}\n{actual_stderr}"
            if actual_stderr
            else combined_logs
        )

        return cls(
            nodepool=target_scenario.get("nodepool", ""),
            node_index=target_scenario.get(
                "node_index", target_scenario.get("index", 0)
            ),
            test_name=test_name or target_scenario.get("test", ""),
            actual_outcome=status,
            metrics=metrics_dict,
            degraded_links=raw_degraded,
            logs=actual_logs,
            stderr=actual_stderr,
            error_code=error_code,
        )


@dataclass(frozen=True)
class CheckResult:
    """Diagnostic output of a single validation check evaluation."""

    check_name: str
    passed: bool
    message: str
    expected: Any = None
    actual: Any = None


@dataclass
class ValidationReport:
    """Aggregated validation report for a test run context."""

    passed: bool
    results: List[CheckResult] = field(default_factory=list)

    def format_summary(self) -> str:
        """Returns a human-readable summary of all validation checks."""
        status = "PASSED" if self.passed else "FAILED"
        lines = [f"=== Integration Validation Report: {status} ==="]
        for r in self.results:
            tag = "[OK]" if r.passed else "[FAIL]"
            lines.append(f"  {tag} {r.check_name}: {r.message}")
            if not r.passed and r.expected is not None:
                lines.append(
                    f"       Expected: {r.expected} | Actual: {r.actual}"
                )
        return "\n".join(lines)


CheckerFunc = Callable[[ValidationContext, Any], CheckResult]


def check_outcome(ctx: ValidationContext, expected: str) -> CheckResult:
    """Validates execution outcome (case-insensitive)."""
    expected_upper = str(expected).upper()
    if expected_upper.startswith("RESULT_STATUS_"):
        expected_upper = expected_upper[len("RESULT_STATUS_") :]

    actual_upper = ctx.actual_outcome.upper()
    if actual_upper.startswith("RESULT_STATUS_"):
        actual_upper = actual_upper[len("RESULT_STATUS_") :]

    if expected_upper == "DEGRADED":
        # CHS Bill of Health proto defines RESULT_STATUS_FAILED (there is no
        # RESULT_STATUS_DEGRADED enum value). A test whose performance is
        # degraded fails threshold checks and receives RESULT_STATUS_FAILED.
        passed = actual_upper in {"DEGRADED", "FAILED"}
    else:
        passed = actual_upper == expected_upper
    msg = (
        f"Outcome matched '{expected}'"
        if passed
        else f"Mismatch: expected '{expected}', got '{ctx.actual_outcome}'"
    )
    return CheckResult(
        check_name="outcome",
        passed=passed,
        message=msg,
        expected=expected,
        actual=ctx.actual_outcome,
    )


def _check_exact_metric(
    key: str, actual_val: Any, expected_val: Any
) -> Optional[str]:
    """Checks exact numeric (with finite-number guard) or string equality."""
    if isinstance(expected_val, (int, float)) and not isinstance(
        expected_val, bool
    ):
        if not math.isfinite(expected_val):
            return f"{key}: non-finite expected value '{expected_val}'"
        if not _is_finite_number(actual_val) or not math.isclose(
            float(actual_val), float(expected_val)
        ):
            return f"{key}: expected {expected_val}, got {actual_val}"
        return None
    if str(actual_val) != str(expected_val):
        return f"{key}: expected {expected_val}, got {actual_val}"
    return None


def check_metrics(
    ctx: ValidationContext,
    expected_metrics: Dict[str, Any],
) -> CheckResult:
    """Validates metrics against expected numeric or threshold bounds."""
    failures = []
    for key, expected_val in expected_metrics.items():
        if key not in ctx.metrics:
            failures.append(f"Missing metric '{key}'")
            continue

        actual_val = ctx.metrics[key]

        if isinstance(expected_val, dict):
            unknown_keys = sorted(set(expected_val) - {"min", "max", "exact"})
            if unknown_keys:
                failures.append(
                    f"{key}: unknown threshold key(s) {unknown_keys}"
                )
            min_val = expected_val.get("min")
            max_val = expected_val.get("max")
            exact_val = expected_val.get("exact")
            if min_val is None and max_val is None and exact_val is None:
                failures.append(
                    f"{key}: threshold dict specifies none of min/max/exact"
                )

            if min_val is not None:
                if not _is_finite_number(min_val):
                    failures.append(
                        f"{key}: non-numeric min threshold '{min_val}'"
                    )
                elif _is_finite_number(actual_val):
                    if float(actual_val) < float(min_val):
                        failures.append(
                            f"{key}: expected >= {min_val}, got {actual_val}"
                        )
                else:
                    failures.append(
                        f"{key}: non-numeric value '{actual_val}' "
                        "for min comparison"
                    )

            if max_val is not None:
                if not _is_finite_number(max_val):
                    failures.append(
                        f"{key}: non-numeric max threshold '{max_val}'"
                    )
                elif _is_finite_number(actual_val):
                    if float(actual_val) > float(max_val):
                        failures.append(
                            f"{key}: expected <= {max_val}, got {actual_val}"
                        )
                else:
                    failures.append(
                        f"{key}: non-numeric value '{actual_val}' "
                        "for max comparison"
                    )

            if exact_val is not None:
                err = _check_exact_metric(key, actual_val, exact_val)
                if err:
                    failures.append(err)
        else:
            err = _check_exact_metric(key, actual_val, expected_val)
            if err:
                failures.append(err)

    passed = len(failures) == 0
    msg = "All metric expectations satisfied" if passed else "; ".join(failures)
    return CheckResult(
        check_name="metrics",
        passed=passed,
        message=msg,
        expected=expected_metrics,
        actual=ctx.metrics,
    )


def check_error_code(ctx: ValidationContext, expected_code: str) -> CheckResult:
    """Validates expected error_code against context error_code."""
    actual_code = ctx.error_code or ""
    if expected_code.startswith("re:") or expected_code.startswith("regex:"):
        pattern = expected_code.split(":", 1)[1]
        try:
            passed = bool(re.search(pattern, actual_code))
        except re.error as e:
            return CheckResult(
                check_name="error_code",
                passed=False,
                message=(
                    f"Invalid regex pattern '{pattern}' in error_code spec: {e}"
                ),
                expected=expected_code,
                actual=ctx.error_code,
            )
    else:
        if not expected_code:
            passed = not actual_code
        else:
            passed = (
                actual_code == expected_code or expected_code in actual_code
            )
    msg = (
        f"Error code matched '{expected_code}'"
        if passed
        else f"Mismatch: expected '{expected_code}', got '{ctx.error_code}'"
    )
    return CheckResult(
        check_name="error_code",
        passed=passed,
        message=msg,
        expected=expected_code,
        actual=ctx.error_code,
    )


def check_stderr(ctx: ValidationContext, expected_pattern: str) -> CheckResult:
    """Validates stderr output contains expected pattern."""
    raw_text = f"{ctx.stderr}\n{ctx.logs}"
    target_text = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", raw_text)
    passed = (
        bool(re.search(expected_pattern, target_text))
        or expected_pattern in target_text
    )
    msg = (
        "Found expected pattern in stderr/logs"
        if passed
        else f"Pattern '{expected_pattern}' not found in stderr/logs"
    )
    return CheckResult(
        check_name="stderr",
        passed=passed,
        message=msg,
        expected=expected_pattern,
        actual=target_text[:200] if target_text else "",
    )


def check_logs_contain(
    ctx: ValidationContext, patterns: List[str]
) -> CheckResult:
    """Validates that all required patterns are found in logs/stderr."""
    combined_logs = f"{ctx.logs}\n{ctx.stderr}"
    missing = [p for p in patterns if not re.search(p, combined_logs)]
    passed = len(missing) == 0
    msg = (
        "All required log patterns found"
        if passed
        else f"Missing required log patterns: {missing}"
    )
    return CheckResult(
        check_name="logs_contain",
        passed=passed,
        message=msg,
        expected=patterns,
        actual=combined_logs[:200] if combined_logs else "",
    )


def check_logs_exclude(
    ctx: ValidationContext, patterns: List[str]
) -> CheckResult:
    """Validates that no forbidden patterns are present in logs/stderr."""
    combined_logs = f"{ctx.logs}\n{ctx.stderr}"
    found = [p for p in patterns if re.search(p, combined_logs)]
    passed = len(found) == 0
    msg = (
        "No forbidden log patterns found"
        if passed
        else f"Forbidden log patterns detected: {found}"
    )
    return CheckResult(
        check_name="logs_exclude",
        passed=passed,
        message=msg,
        expected=f"Excluding {patterns}",
        actual=found,
    )


def check_degraded_links(
    ctx: ValidationContext, expected: List[Dict[str, Any]]
) -> CheckResult:
    """Validates link-level degraded_links bandwidth metrics."""
    if not expected:
        return CheckResult(
            check_name="degraded_links",
            passed=True,
            message="No degraded_links expected",
            expected=expected,
            actual=ctx.degraded_links,
        )

    passed = True
    missing_links = []
    for exp_link in expected:
        if not isinstance(exp_link, dict):
            passed = False
            missing_links.append(exp_link)
            continue
        raw_exp_metrics = exp_link.get("metrics")
        if raw_exp_metrics is None:
            exp_metrics = {}
        elif isinstance(raw_exp_metrics, dict):
            exp_metrics = raw_exp_metrics
        else:
            passed = False
            missing_links.append(exp_link)
            continue
        found = False
        for actual_link in ctx.degraded_links:
            if not isinstance(actual_link, dict):
                continue
            src_match = not exp_link.get("source") or exp_link.get(
                "source"
            ) == actual_link.get("source")
            tgt_match = not exp_link.get("target") or exp_link.get(
                "target"
            ) == actual_link.get("target")
            if src_match and tgt_match:
                actual_link_metrics = actual_link.get("metrics")
                if not isinstance(actual_link_metrics, dict):
                    continue
                cap_failures, _ = _check_metric_caps(
                    actual_link_metrics, exp_metrics
                )
                if not cap_failures:
                    found = True
                    break
        if not found:
            passed = False
            missing_links.append(exp_link)

    msg = (
        "Degraded links matched expectations"
        if passed
        else (
            f"Degraded links mismatch: missing or exceeding expectations: "
            f"{missing_links}"
        )
    )
    return CheckResult(
        check_name="degraded_links",
        passed=passed,
        message=msg,
        expected=expected,
        actual=ctx.degraded_links,
    )


CHECKERS: Dict[str, CheckerFunc] = {
    "outcome": check_outcome,
    "metrics": check_metrics,
    "degraded_links": check_degraded_links,
    "error_code": check_error_code,
    "stderr": check_stderr,
    "logs_contain": check_logs_contain,
    "logs_exclude": check_logs_exclude,
}

METADATA_KEYS = {"nodepool", "node_index", "index", "test", "test_level"}

_POOL_NODE_RE = re.compile(r"^(.*?)[-_]node[-_]?(\d+)$")
_TRAILING_IDX_RE = re.compile(r"[-_](\d+)$")


def _target_matches(
    curr_nodepool: Any,
    curr_node_idx: Any,
    target_nodepool: str,
    target_node_idx: int,
) -> bool:
    idx_matches = (
        curr_node_idx == target_node_idx
        if curr_node_idx is not None
        else (target_node_idx == 0)
    )
    pool_matches = (
        not target_nodepool
        or not curr_nodepool
        or curr_nodepool == target_nodepool
    )
    return idx_matches and pool_matches


def _entry_matches_target(
    result: Dict[str, Any], target_nodepool: str, target_node_idx: int
) -> bool:
    """Returns whether a BoH TestResult dict targets (nodepool, node_index)."""
    r_nodepool = result.get("nodepool")
    r_node_idx = (
        result["node_index"] if "node_index" in result else result.get("index")
    )
    target_res = result.get("target_resources", [])
    res_list = target_res if isinstance(target_res, list) else []

    if not res_list:
        return _target_matches(
            r_nodepool, r_node_idx, target_nodepool, target_node_idx
        )

    for res in res_list:
        if not isinstance(res, dict):
            continue
        node_name = res.get("node_name") or res.get("nodeName") or ""
        curr_nodepool = r_nodepool
        curr_node_idx = r_node_idx
        if curr_node_idx is None or not curr_nodepool:
            m = _POOL_NODE_RE.search(node_name) or _TRAILING_IDX_RE.search(
                node_name
            )
            if m:
                if not curr_nodepool and len(m.groups()) > 1:
                    curr_nodepool = m.group(1)
                if curr_node_idx is None:
                    parsed = int(m.group(len(m.groups())))
                    curr_node_idx = (
                        parsed - 1
                        if "node-" in node_name or "node_" in node_name
                        else parsed
                    )

        if _target_matches(
            curr_nodepool, curr_node_idx, target_nodepool, target_node_idx
        ):
            return True
    return False


def _is_valid_endpoint(endpoint: Any) -> bool:
    """Returns whether a link endpoint dict identifies a nodepool/index."""
    if not isinstance(endpoint, dict):
        return False
    pool = endpoint.get("nodepool")
    has_idx = "node_index" in endpoint or "index" in endpoint
    raw_idx = (
        endpoint["node_index"]
        if "node_index" in endpoint
        else endpoint.get("index")
    )
    if pool is not None and (not isinstance(pool, str) or not pool):
        return False
    if (
        has_idx
        and raw_idx is not None
        and (not isinstance(raw_idx, int) or isinstance(raw_idx, bool))
    ):
        return False
    return bool(pool) or (has_idx and raw_idx is not None)


def _matches_endpoint(entry: Dict[str, Any], endpoint: Any) -> bool:
    """Returns whether a BoH entry matches a link endpoint dict."""
    if not isinstance(endpoint, dict):
        return False
    raw_idx = (
        endpoint["node_index"]
        if "node_index" in endpoint
        else endpoint.get("index")
    )
    idx = 0 if raw_idx is None else raw_idx
    return _entry_matches_target(entry, endpoint.get("nodepool") or "", idx)


def _entry_test_level(entry: Dict[str, Any]) -> Any:
    if "test_level" in entry:
        return entry["test_level"]
    return entry.get("testLevel")


def _entry_scope(
    test_name: str, entry: Dict[str, Any], fallback: str = ""
) -> str:
    """Builds a concise identifier for a validated BoH entry in failure logs."""
    level = _entry_test_level(entry)
    header = f"{test_name}({level})" if level else test_name
    target_res = entry.get("target_resources")
    if isinstance(target_res, list) and target_res:
        nodes = [
            r.get("node_name") or r.get("nodeName")
            for r in target_res
            if isinstance(r, dict) and (r.get("node_name") or r.get("nodeName"))
        ]
        if nodes:
            return f"{header}:{','.join(nodes)}"
    return f"{header}:{fallback}" if fallback else header


def _scope_results(results: List[CheckResult], scope: str) -> List[CheckResult]:
    """Attaches a scenario/entry scope to CheckResult.check_name."""
    return [
        CheckResult(
            check_name=f"{r.check_name}[{scope}]",
            passed=r.passed,
            message=r.message,
            expected=r.expected,
            actual=r.actual,
        )
        for r in results
    ]


def _is_skipped_result(entry: dict) -> bool:
    for k in ("status", "result_status", "resultStatus"):
        if k in entry and entry[k] is not None:
            return str(entry[k]).upper() in {
                "SKIPPED",
                "RESULT_STATUS_SKIPPED",
                "6",
            }
    return False


def _make_nodepool_skipped_result(nodepool: str, test_name: str) -> CheckResult:
    return CheckResult(
        check_name=f"nodepool_skipped[{nodepool}:{test_name}]",
        passed=True,
        message=(
            f"Nodepool '{nodepool}' test '{test_name}' was expectedly skipped "
            "due to unavailable nodes"
        ),
        expected="Skipped due to unavailable nodes",
        actual="Skipped",
    )


def _link_pools(links: List[Any]) -> set[str]:
    pools: set[str] = set()
    for link in links:
        if not isinstance(link, dict):
            continue
        for ep_key in ("source", "target"):
            ep = link.get(ep_key)
            if isinstance(ep, dict) and ep.get("nodepool"):
                pools.add(ep["nodepool"])
    return pools


def _check_entry_link_metrics(
    ctx: ValidationContext, exp_link: Any, scope: str
) -> CheckResult:
    """Checks an expected degraded link's metric caps against actual metrics."""
    check_name = f"degraded_links[{scope}]"
    if not isinstance(exp_link, dict):
        return CheckResult(
            check_name=check_name,
            passed=False,
            message="Expected degraded link entry must be a dict",
            expected=exp_link,
            actual=None,
        )
    exp_metrics = exp_link.get("metrics")
    if not isinstance(exp_metrics, dict) or not exp_metrics:
        return CheckResult(
            check_name=check_name,
            passed=False,
            message="Expected degraded link entry defines no metrics to check",
            expected=exp_link,
            actual={},
        )
    failures, checked_actual = _check_metric_caps(ctx.metrics, exp_metrics)
    passed = not failures
    return CheckResult(
        check_name=check_name,
        passed=passed,
        message=(
            "Degraded link metrics matched expectations"
            if passed
            else f"Degraded link mismatch: {'; '.join(failures)}"
        ),
        expected=exp_metrics,
        actual=checked_actual,
    )


class IntegrationValidator:
    """Data-driven integration test validator engine."""

    def __init__(
        self,
        checkers: Optional[Dict[str, CheckerFunc]] = None,
        thresholds_path: Optional[str] = None,
        thresholds_data: Optional[Dict[str, Any]] = None,
    ):
        """Initializes validator instance."""
        self.checkers = checkers if checkers is not None else CHECKERS
        if thresholds_data is not None:
            self.thresholds = thresholds_data
        else:
            self.thresholds = self._load_thresholds(thresholds_path)

    def _load_thresholds(self, path: Optional[str]) -> Dict[str, Any]:
        """Loads thresholds configuration YAML file."""
        if path is None:
            return build_thresholds()
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    data = yaml.safe_load(f)
                    return data if isinstance(data, dict) else {}
            except (yaml.YAMLError, OSError):
                return {}
        return {}

    def resolve_default_thresholds(
        self, machine_type: str, test_name: str
    ) -> Dict[str, Any]:
        """Resolves default metrics expectation dict from thresholds.yaml."""
        if not self.thresholds:
            return {}

        machine_cfg = self.thresholds.get(machine_type) or self.thresholds.get(
            "default", {}
        )
        if not isinstance(machine_cfg, dict):
            return {}

        test_cfg = machine_cfg.get(test_name)
        if not isinstance(test_cfg, dict):
            return {}

        thresh_type = test_cfg.get("type", "min")
        raw_thresh = test_cfg.get("thresholds", {})
        if not isinstance(raw_thresh, dict):
            return {}

        resolved: Dict[str, Any] = {}
        for metric_name, val_spec in raw_thresh.items():
            val = val_spec
            if isinstance(val_spec, list) and val_spec:
                matched_val = None
                for item in val_spec:
                    if isinstance(item, dict):
                        if "value" in item and not item.get("conditions"):
                            matched_val = item.get("value")
                            break
                    else:
                        matched_val = item
                        break
                if matched_val is None:
                    first = val_spec[0]
                    matched_val = (
                        first.get("value") if isinstance(first, dict) else first
                    )
                val = matched_val

            if val is None:
                continue

            if thresh_type in ("min", "relative") and isinstance(
                val, (int, float)
            ):
                resolved[metric_name] = {"min": float(val)}
            else:
                resolved[metric_name] = val

        return resolved

    def validate(
        self, ctx: ValidationContext, expectation_spec: Dict[str, Any]
    ) -> ValidationReport:
        """Evaluates a context against an expectation specification dict."""
        results: List[CheckResult] = []

        for key, expected_value in expectation_spec.items():
            if key in METADATA_KEYS:
                continue

            checker = self.checkers.get(key)
            if checker:
                results.append(checker(ctx, expected_value))
            else:
                results.append(
                    CheckResult(
                        check_name=key,
                        passed=False,
                        message=f"No validator registered for check '{key}'",
                        expected=expected_value,
                        actual=None,
                    )
                )

        overall_pass = all(r.passed for r in results) if results else True
        return ValidationReport(passed=overall_pass, results=results)

    def validate_boh_and_output(
        self,
        blueprint_config: Dict[str, Any],
        boh: Optional[Dict[str, Any]],
        exit_code: int,
        stdout: str = "",
        stderr: str = "",
    ) -> ValidationReport:
        """Validates CHS execution evaluating boh and CHS CLI output."""
        results: List[CheckResult] = []

        # Map nodepools to machine_type for default threshold resolution
        nodepool_machine_types: Dict[str, str] = {}
        nodepool_unusable: Dict[str, bool] = {}
        nodepools = blueprint_config.get("nodepools") or []
        all_target_pools_unusable = bool(nodepools)

        for pool in nodepools:
            if isinstance(pool, str):
                all_target_pools_unusable = False
                nodepool_machine_types[pool] = "default"
                nodepool_unusable[pool] = False
            elif isinstance(pool, dict):
                p_name = pool.get("name", "")
                if p_name:
                    nodepool_machine_types[p_name] = (
                        pool.get("machine_type") or "default"
                    )
                health = (
                    pool.get("health")
                    if isinstance(pool.get("health"), dict)
                    else {}
                )
                raw_count = pool.get("count")
                count = max(1, 1 if raw_count is None else raw_count)
                raw_ready = health.get("ready_count")
                raw_unsched = health.get("unschedulable_count")
                raw_busy = health.get("busy_count")
                ready_cnt = max(0, count if raw_ready is None else raw_ready)
                unsched_cnt = max(0, 0 if raw_unsched is None else raw_unsched)
                busy_cnt = max(0, 0 if raw_busy is None else raw_busy)

                # Matches create_kind_cluster.py, which cordons indices from
                # the tail (i >= ready_cnt or i >= count - unsched_cnt) and
                # places busy stub pods from the head (i < busy_cnt).
                schedulable_cnt = min(ready_cnt, max(0, count - unsched_cnt))
                usable_nodes = max(0, schedulable_cnt - busy_cnt)
                is_unusable = usable_nodes == 0
                if p_name:
                    nodepool_unusable[p_name] = is_unusable

                if not is_unusable:
                    all_target_pools_unusable = False

        combined_output = f"{stdout}\n{stderr}"

        if all_target_pools_unusable:
            passed = exit_code != 0 and (
                "No valid nodes" in combined_output
                or "Stale CHS" in combined_output
            )
            results.append(
                CheckResult(
                    check_name="execution_failure_expected",
                    passed=passed,
                    message="Excluded node failure caught in CHS output"
                    if passed
                    else "Expected node exclusion failure missing in output",
                    expected=(
                        "exit_code != 0 and ('No valid nodes' or 'Stale CHS')"
                    ),
                    actual=f"exit_code={exit_code}, "
                    f"output={combined_output[-200:]}",
                )
            )
            return ValidationReport(passed=passed, results=results)

        passed_exit = exit_code == 0
        results.append(
            CheckResult(
                check_name="exit_code_zero",
                passed=passed_exit,
                message="CHS CLI output exited cleanly (0)"
                if passed_exit
                else f"CHS CLI output failed with exit code {exit_code}",
                expected=0,
                actual=exit_code,
            )
        )

        if not passed_exit:
            return ValidationReport(passed=False, results=results)

        if not boh:
            results.append(
                CheckResult(
                    check_name="boh_presence",
                    passed=False,
                    message="Bill of Health dict is missing or empty",
                    expected="Valid boh dict",
                    actual=None,
                )
            )
            return ValidationReport(passed=False, results=results)

        boh_results = (
            boh.get("results")
            or boh.get("test_results")
            or boh.get("testResults")
            or []
        )
        raw_scenarios = blueprint_config.get("test_scenarios")
        if raw_scenarios is not None and not isinstance(raw_scenarios, list):
            results.append(
                CheckResult(
                    check_name="test_scenarios_format",
                    passed=False,
                    message="blueprint_config.test_scenarios must be a list",
                    expected="list of scenario dicts",
                    actual=type(raw_scenarios).__name__,
                )
            )
            return ValidationReport(passed=False, results=results)
        scenarios = raw_scenarios or []

        for idx, scenario in enumerate(scenarios):
            if not isinstance(scenario, dict):
                results.append(
                    CheckResult(
                        check_name=f"test_scenario_format[{idx}]",
                        passed=False,
                        message=f"Scenario at index {idx} must be a dict",
                        expected="dict",
                        actual=scenario,
                    )
                )
                continue
            target_nodepool = scenario.get("nodepool") or ""
            raw_idx = (
                scenario["node_index"]
                if "node_index" in scenario
                else scenario.get("index")
            )
            target_node_idx = 0 if raw_idx is None else raw_idx
            target_test_name = scenario.get("test") or ""
            target_level = scenario.get("test_level")

            expect_skipped = (scenario.get("outcome") or "").upper() == (
                "SKIPPED"
            )
            test_entries = [
                r
                for r in (boh_results if isinstance(boh_results, list) else [])
                if isinstance(r, dict)
                and (expect_skipped or not _is_skipped_result(r))
                and (r.get("test_name") or r.get("test")) == target_test_name
                and (
                    target_level is None or _entry_test_level(r) == target_level
                )
            ]

            # Evaluate degraded_links against actual pairwise (or per-endpoint)
            # BoH entries without copying expectations from the scenario config.
            if "degraded_links" in scenario:
                raw_links = scenario["degraded_links"]
                if not isinstance(raw_links, list) or not raw_links:
                    results.append(
                        CheckResult(
                            check_name=f"degraded_links[{target_test_name}]",
                            passed=False,
                            message=(
                                f"Invalid degraded_links for "
                                f"'{target_test_name}': expected non-empty list"
                            ),
                            expected="non-empty list of degraded link specs",
                            actual=raw_links,
                        )
                    )
                    continue
                referenced_pools = _link_pools(raw_links)
                if not referenced_pools and target_nodepool:
                    referenced_pools = {target_nodepool}
                if (
                    not test_entries
                    and referenced_pools
                    and all(
                        nodepool_unusable.get(p, False)
                        for p in referenced_pools
                    )
                ):
                    results.append(
                        _make_nodepool_skipped_result(
                            ",".join(sorted(referenced_pools)), target_test_name
                        )
                    )
                    continue
                results.extend(
                    self._validate_degraded_links_from_boh(
                        test_entries,
                        target_test_name,
                        scenario,
                        combined_output,
                        stderr,
                    )
                )
                continue

            # If scenario omits explicit metrics, resolve default thresholds
            # ONLY if outcome is PASSED
            eval_scenario = scenario
            if (
                "metrics" not in scenario
                and (scenario.get("outcome") or "PASSED").upper() == "PASSED"
                and self.thresholds
            ):
                m_type = nodepool_machine_types.get(target_nodepool, "default")
                def_metrics = self.resolve_default_thresholds(
                    machine_type=m_type, test_name=target_test_name
                )
                if def_metrics:
                    eval_scenario = {**scenario, "metrics": def_metrics}

            candidate_matches = [
                r
                for r in test_entries
                if _entry_matches_target(r, target_nodepool, target_node_idx)
            ]
            fallback_target = (
                f"{target_nodepool}:{target_node_idx}"
                if target_nodepool
                else str(target_node_idx)
            )

            if not candidate_matches:
                if target_nodepool and nodepool_unusable.get(
                    target_nodepool, False
                ):
                    results.append(
                        _make_nodepool_skipped_result(
                            target_nodepool, target_test_name
                        )
                    )
                    continue
                scope = f"{target_test_name}:{fallback_target}"
                results.append(
                    CheckResult(
                        check_name=f"result_present[{scope}]",
                        passed=False,
                        message=(
                            f"Missing BoH result for test '{target_test_name}' "
                            f"on target '{fallback_target}'"
                        ),
                        expected="At least one matching TestResult",
                        actual="MISSING",
                    )
                )
                ctx = ValidationContext(
                    nodepool=target_nodepool,
                    node_index=target_node_idx,
                    test_name=target_test_name,
                    actual_outcome="MISSING",
                    logs=combined_output,
                    stderr=stderr,
                )
                results.extend(
                    _scope_results(
                        self.validate(ctx, eval_scenario).results, scope
                    )
                )
                continue

            # Validate every matching result instead of selecting whichever
            # candidate passes. Use `test_level` to narrow multi-level tests.
            for match in candidate_matches:
                ctx = ValidationContext.from_boh_result(
                    boh_match=match,
                    target_scenario=eval_scenario,
                    combined_logs=combined_output,
                    stderr=stderr,
                )
                scope = _entry_scope(target_test_name, match, fallback_target)
                results.extend(
                    _scope_results(
                        self.validate(ctx, eval_scenario).results, scope
                    )
                )

        if not scenarios:
            if not isinstance(boh_results, list) or not boh_results:
                results.append(
                    CheckResult(
                        check_name="boh_results_present",
                        passed=False,
                        message="Bill of Health contains no test results",
                        expected="Non-empty list of test results",
                        actual=boh_results,
                    )
                )
                return ValidationReport(passed=False, results=results)
            for idx, r in enumerate(boh_results):
                if not isinstance(r, dict):
                    results.append(
                        CheckResult(
                            check_name=f"default_boh_result_format[{idx}]",
                            passed=False,
                            message=(
                                f"Bill of Health entry at index {idx} "
                                "must be a dict"
                            ),
                            expected="dict",
                            actual=r,
                        )
                    )
                    continue
                if _is_skipped_result(r):
                    continue
                raw_st = None
                for k in ("status", "result_status", "resultStatus"):
                    if k in r and r[k] is not None:
                        raw_st = r[k]
                        break
                if raw_st is None:
                    raw_st = "UNKNOWN"
                status = str(raw_st).upper()
                passed = status in {
                    "PASSED",
                    "SUCCESS",
                    "RESULT_STATUS_SUCCESS",
                    "1",
                }
                nodepool_name = r.get("nodepool", "default")
                test_name = r.get("test_name") or r.get("test", "unknown")
                test_id = f"{nodepool_name}:{test_name}"
                results.append(
                    CheckResult(
                        check_name=f"default_boh_status[{test_id}]",
                        passed=passed,
                        message=f"Default node result status is '{status}'",
                        expected="PASSED",
                        actual=status,
                    )
                )

                # Validate against default thresholds if available
                m_type = nodepool_machine_types.get(nodepool_name, "default")
                def_metrics = self.resolve_default_thresholds(
                    machine_type=m_type, test_name=test_name
                )
                if def_metrics:
                    ctx = ValidationContext.from_boh_result(
                        boh_match=r,
                        target_scenario={
                            "nodepool": nodepool_name,
                            "test": test_name,
                        },
                        combined_logs=combined_output,
                        stderr=stderr,
                    )
                    sub_report = self.validate(ctx, {"metrics": def_metrics})
                    results.extend(sub_report.results)

        overall_pass = all(r.passed for r in results) if results else True
        return ValidationReport(passed=overall_pass, results=results)

    def _validate_degraded_links_from_boh(
        self,
        test_entries: List[Dict[str, Any]],
        test_name: str,
        scenario: Dict[str, Any],
        combined_output: str,
        stderr: str,
    ) -> List[CheckResult]:
        """Checks every degraded_links entry against matching BoH results."""
        results: List[CheckResult] = []
        non_link_spec = {
            k: v
            for k, v in scenario.items()
            if k != "degraded_links" and k not in METADATA_KEYS
        }
        for exp_link in scenario["degraded_links"]:
            if not isinstance(exp_link, dict):
                results.append(
                    CheckResult(
                        check_name=f"degraded_links[{test_name}]",
                        passed=False,
                        message=(
                            f"Invalid degraded_links entry for '{test_name}': "
                            "expected dict"
                        ),
                        expected="dict with source/target/metrics",
                        actual=exp_link,
                    )
                )
                continue

            src = exp_link.get("source")
            tgt = exp_link.get("target")
            if (src is not None and not _is_valid_endpoint(src)) or (
                tgt is not None and not _is_valid_endpoint(tgt)
            ):
                results.append(
                    CheckResult(
                        check_name=f"degraded_links[{test_name}]",
                        passed=False,
                        message=(
                            f"Invalid link endpoint in '{test_name}': "
                            "source and target must specify nodepool/index"
                        ),
                        expected=exp_link,
                        actual={"source": src, "target": tgt},
                    )
                )
                continue

            pairwise = (
                [
                    r
                    for r in test_entries
                    if _matches_endpoint(r, src) and _matches_endpoint(r, tgt)
                ]
                if src and tgt
                else []
            )
            if pairwise:
                groups = [("pair", pairwise)]
            else:
                # When both endpoints are specified and no pairwise entry
                # matched, fall back only to single-node entries so unrelated
                # pairs (e.g. A-C and B-D) cannot satisfy an A-B expectation.
                fallback_entries = (
                    [
                        r
                        for r in test_entries
                        if not isinstance(r.get("target_resources"), list)
                        or len(r["target_resources"]) <= 1
                    ]
                    if src and tgt
                    else test_entries
                )
                groups = []
                if src:
                    groups.append(
                        (
                            "source",
                            [
                                r
                                for r in fallback_entries
                                if _matches_endpoint(r, src)
                            ],
                        )
                    )
                if tgt:
                    groups.append(
                        (
                            "target",
                            [
                                r
                                for r in fallback_entries
                                if _matches_endpoint(r, tgt)
                            ],
                        )
                    )
                if not groups:
                    results.append(
                        CheckResult(
                            check_name=f"degraded_links[{test_name}]",
                            passed=False,
                            message=(
                                f"Degraded link for '{test_name}' specifies "
                                "neither source nor target"
                            ),
                            expected=exp_link,
                            actual=None,
                        )
                    )
                    continue

            for label, entries in groups:
                if not entries:
                    results.append(
                        CheckResult(
                            check_name=f"degraded_links[{test_name}:{label}]",
                            passed=False,
                            message=(
                                f"Missing {label} result for test '{test_name}'"
                            ),
                            expected=exp_link,
                            actual=[],
                        )
                    )
                    continue
                for entry in entries:
                    ctx = ValidationContext.from_boh_result(
                        boh_match=entry,
                        target_scenario=scenario,
                        combined_logs=combined_output,
                        stderr=stderr,
                    )
                    scope = _entry_scope(test_name, entry, label)
                    if non_link_spec:
                        results.extend(
                            _scope_results(
                                self.validate(ctx, non_link_spec).results, scope
                            )
                        )
                    if "degraded_links" in entry:
                        exp_metrics = exp_link.get("metrics")
                        if not isinstance(exp_metrics, dict) or not exp_metrics:
                            results.append(
                                _check_entry_link_metrics(ctx, exp_link, scope)
                            )
                        else:
                            results.extend(
                                _scope_results(
                                    [check_degraded_links(ctx, [exp_link])],
                                    scope,
                                )
                            )
                    else:
                        results.append(
                            _check_entry_link_metrics(ctx, exp_link, scope)
                        )
        return results
