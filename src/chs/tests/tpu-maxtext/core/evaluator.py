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

"""Slow-TPU evaluation of MaxText runs against VM baselines.

Reads per-step metrics written by MaxText (`metrics_file`, one JSON object per
step), computes each model's steady-state step time, compares it against the
model's VM baseline, and applies the slow-TPU rule:

  slow = slow_zscore >= slow_tpu_zscore_threshold
         and slow_percent >= slow_tpu_min_percent      (per model)
  FAIL = at least slow_tpu_min_slow_models are slow    (per tray)

Exit code: 0 PASS, 1 FAIL, 2 ERROR (no verdict could be reached).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
import os
import re
import statistics
import sys
import types
from typing import Any

import tracker as tracker_lib

VERDICT_SCHEMA = 'slow_tpu_verdict.v1'
SLOW_TPU = tracker_lib.SLOW_TPU

PASS = 'PASS'
FAIL = 'FAIL'
ERROR = 'ERROR'
EXIT_CODES: Mapping[str, int] = types.MappingProxyType({
    PASS: 0,
    FAIL: 1,
    ERROR: 2,
})

# Per-model statuses.
OK = 'ok'
SLOW = 'slow'
NO_METRICS = 'no-metrics'
TOO_FEW_STEPS = 'too-few-steps'
NO_BASELINE = 'no-baseline'
INVALID_BASELINE = 'invalid-baseline'

STEP_TIME_KEY = 'perf/step_time_seconds'
_DVFS_P_STATE_RE = re.compile(r'--xla_tpu_dvfs_p_state(?:=|\s+)(-?\d+)')
_SAFE_MODEL_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')

DEFAULT_THRESHOLDS: Mapping[str, float | int] = types.MappingProxyType({
    'slow_tpu_zscore_threshold': 10.0,
    'slow_tpu_min_percent': 50.0,
    'slow_tpu_min_slow_models': tracker_lib.DEFAULT_SLOW_TPU_MIN_SLOW_MODELS,
    'warmup_steps_to_drop': 3,
    'min_steps_required': 10,
})


def compute_slow_metrics(
    step_time: float,
    mean: float,
    stdev: float,
) -> tuple[float, float]:
  """Computes the slow z-score and slow percentage against a baseline.

  Args:
    step_time: Measured steady-state step time in seconds.
    mean: Baseline step time in seconds.
    stdev: Baseline standard deviation (or robust sigma) in seconds.

  Returns:
    Tuple of `(slow_zscore, slow_percent)`.
  """
  if stdev > 0.0:
    slow_zscore = (step_time - mean) / stdev
  elif step_time == mean:
    slow_zscore = 0.0
  elif step_time > mean:
    slow_zscore = float('inf')
  else:
    slow_zscore = float('-inf')

  if mean > 0.0:
    slow_percent = ((step_time - mean) / mean) * 100.0
  elif step_time == 0.0:
    slow_percent = 0.0
  else:
    slow_percent = float('inf')

  return slow_zscore, slow_percent


def _to_positive_finite_float(value: Any) -> float:
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError('expected finite positive number')
  result = float(value)
  if not (math.isfinite(result) and result > 0.0):
    raise ValueError('expected finite positive number')
  return result


def _parse_step_index(step: Any) -> int | None:
  if isinstance(step, bool):
    return None
  if isinstance(step, int):
    return step if 0 <= step <= 2**63 - 1 else None
  if isinstance(step, float) and math.isfinite(step) and 0 <= step <= 2**63 - 1:
    return int(step) if step.is_integer() else None
  return None


def read_step_times(metrics_file: str) -> list[float]:
  """Returns the step times of one MaxText run in step order.

  Args:
    metrics_file: Path to MaxText's `metrics_file` JSONL output, where each line
      is a JSON object containing `step` and `perf/step_time_seconds`.
  """
  by_step: dict[int, float] = {}
  with open(metrics_file, encoding='utf-8') as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      try:
        record = json.loads(line)
      except json.JSONDecodeError:
        continue
      if not isinstance(record, dict):
        continue
      step_idx = _parse_step_index(record.get('step'))
      if step_idx is None:
        continue
      try:
        by_step[step_idx] = _to_positive_finite_float(record.get(STEP_TIME_KEY))
      except (TypeError, ValueError, OverflowError):
        continue
  return [by_step[step] for step in sorted(by_step)]


def steady_state_step_time(
    step_times: Sequence[float],
    warmup_steps_to_drop: int,
) -> float:
  """Returns the median step time after dropping leading warmup steps.

  Args:
    step_times: Step times ordered by training step.
    warmup_steps_to_drop: Number of initial recorded steps to drop positionally
      before computing steady-state step time.

  Returns:
    Median step time in seconds across the remaining steady-state steps.

  Raises:
    ValueError: If `warmup_steps_to_drop` is negative, any step time is not a
      finite positive number, or no steps remain after dropping warmup steps.
  """
  if warmup_steps_to_drop < 0:
    raise ValueError('warmup_steps_to_drop must be non-negative.')
  try:
    validated = [_to_positive_finite_float(t) for t in step_times]
  except OverflowError as exc:
    raise ValueError('step time overflows float64') from exc
  steady = validated[warmup_steps_to_drop:]
  if not steady:
    raise ValueError('No steady-state steps remain after dropping warmup.')
  return float(statistics.median(steady))


def _round(value: float | None, digits: int = 6) -> float | None:
  if value is None or not math.isfinite(value):
    return None
  return round(value, digits)


def evaluate_model(
    name: str,
    step_times: Sequence[float] | None,
    baseline: Mapping[str, Any] | None,
    thresholds: Mapping[str, Any],
) -> dict[str, Any]:
  """Evaluates one model against its VM baseline and slow-TPU thresholds.

  Args:
    name: Configured model name.
    step_times: Recorded step times in step order, or None/empty if missing.
    baseline: Baseline entry with `mean_step_time_secs` and
      `stdev_step_time_secs`, or None if unavailable.
    thresholds: Threshold mapping (`warmup_steps_to_drop`, `min_steps_required`,
      `slow_tpu_zscore_threshold`, `slow_tpu_min_percent`).

  Returns:
    Per-model evaluation entry dictionary with `name`, `steps`, `status`, and
    either error details or timing/z-score metrics.
  """
  if not isinstance(thresholds, Mapping):
    raise TypeError('thresholds must be a mapping')
  result: dict[str, Any] = {'name': name, 'steps': len(step_times or ())}
  warmup = int(thresholds['warmup_steps_to_drop'])
  min_steps = int(thresholds['min_steps_required'])
  if not step_times:
    result.update(status=NO_METRICS, error='no step metrics were written')
    return result
  if len(step_times) < min_steps or len(step_times) <= warmup:
    required_steps = max(min_steps, warmup + 1)
    result.update(
        status=TOO_FEW_STEPS,
        error=f'{len(step_times)} steps; need at least {required_steps}',
    )
    return result
  step_time = steady_state_step_time(step_times, warmup)
  result.update(
      steps_used=len(step_times) - warmup,
      step_time_secs=_round(step_time),
  )
  if baseline is None or (isinstance(baseline, Mapping) and not baseline):
    result.update(status=NO_BASELINE, error='no VM baseline for this model')
    return result
  if not isinstance(baseline, Mapping):
    result.update(status=INVALID_BASELINE, error='invalid VM baseline stats')
    return result
  mean_raw = baseline.get('mean_step_time_secs')
  stdev_raw = baseline.get('stdev_step_time_secs')
  if (
      mean_raw is None
      or isinstance(mean_raw, bool)
      or stdev_raw is None
      or isinstance(stdev_raw, bool)
  ):
    result.update(status=INVALID_BASELINE, error='invalid VM baseline stats')
    return result
  try:
    mean = float(mean_raw)
    stdev = float(stdev_raw)
  except (TypeError, ValueError, OverflowError):
    result.update(status=INVALID_BASELINE, error='invalid VM baseline stats')
    return result
  if not (
      math.isfinite(mean)
      and mean > 0.0
      and math.isfinite(stdev)
      and stdev > 0.0
  ):
    result.update(
        status=INVALID_BASELINE,
        error='baseline mean and stdev must be positive finite numbers',
    )
    return result
  slow_zscore, slow_percent = compute_slow_metrics(step_time, mean, stdev)
  is_slow = slow_zscore >= float(
      thresholds['slow_tpu_zscore_threshold']
  ) and slow_percent >= float(thresholds['slow_tpu_min_percent'])
  result.update(
      status=SLOW if is_slow else OK,
      baseline_step_time_secs=_round(mean),
      baseline_stdev_secs=_round(stdev),
      slow_zscore=_round(slow_zscore, 2),
      slow_percent=_round(slow_percent, 2),
  )
  return result


def _parse_dvfs_p_state(libtpu_init_args: object) -> int | None:
  if not isinstance(libtpu_init_args, str):
    return None
  matches = _DVFS_P_STATE_RE.findall(libtpu_init_args)
  return int(matches[-1]) if matches else None


def _fmt_metric(value: float | None, precision: int) -> str:
  if value is None or not math.isfinite(value):
    return 'inf'
  return f'{value:.{precision}f}'


def _slow_msg(target: str, model: Mapping[str, Any]) -> str:
  """Formats the `maxtext-slow-tpu` message for one slow model."""
  return (
      f'Target={target},'
      f"slow_zscore={_fmt_metric(model.get('slow_zscore'), 2)},"
      f"slow_percent={_fmt_metric(model.get('slow_percent'), 2)}%,"
      f"step_time_secs={_fmt_metric(model.get('step_time_secs'), 4)},"
      'baseline_step_time_secs='
      f"{_fmt_metric(model.get('baseline_step_time_secs'), 4)},"
      f"model={model['name']}"
  )


def _validate_models_list(raw_models: object) -> Sequence[Mapping[str, Any]]:
  if raw_models is None:
    return ()
  if isinstance(raw_models, (str, bytes)) or not isinstance(
      raw_models, Sequence
  ):
    raise TypeError('models_config["models"] must be a sequence')
  for spec in raw_models:
    if not isinstance(spec, Mapping):
      raise TypeError('each entry in models_config["models"] must be an object')
  return raw_models


def evaluate(
    models_config: Mapping[str, Any],
    baselines: Mapping[str, Any],
    step_times_by_model: Mapping[str, Sequence[float] | None],
    target: str = 'tray',
) -> dict[str, Any]:
  """Evaluates every configured model and reaches a tray-level verdict.

  Args:
    models_config: Parsed `models_config.json`.
    baselines: Parsed `vm_baselines.json`.
    step_times_by_model: Step times keyed by configured model name; None or
      empty if a model produced no metrics.
    target: Name of the tray or VM included in failure messages.

  Returns:
    Verdict dictionary with `verdict` (`PASS`, `FAIL`, or `ERROR`), `symptom`,
    `msg`, `slow_models`, `thresholds`, and per-model `models` entries.
  """
  if not isinstance(models_config, Mapping):
    raise TypeError('models_config must be a mapping')
  if not isinstance(baselines, Mapping):
    raise TypeError('baselines must be a mapping')
  if not isinstance(step_times_by_model, Mapping):
    raise TypeError('step_times_by_model must be a mapping')

  raw_thresholds = models_config.get('thresholds')
  if raw_thresholds is not None and not isinstance(raw_thresholds, Mapping):
    raise TypeError('models_config["thresholds"] must be a mapping')
  thresholds = {**DEFAULT_THRESHOLDS, **(raw_thresholds or {})}

  raw_baselines = baselines.get('baselines')
  if raw_baselines is not None and not isinstance(raw_baselines, Mapping):
    raise TypeError('baselines["baselines"] must be a mapping')
  baseline_by_model: Mapping[str, Any] = raw_baselines or {}

  problems: list[str] = []
  if baselines.get('platform') != models_config.get('platform'):
    problems.append(
        f"baselines are for {baselines.get('platform')!r}, models for "
        f"{models_config.get('platform')!r}"
    )
  baseline_pstate = baselines.get('dvfs_p_state')
  config_pstate = _parse_dvfs_p_state(models_config.get('libtpu_init_args'))
  if (
      isinstance(baseline_pstate, int)
      and not isinstance(baseline_pstate, bool)
      and config_pstate is not None
      and config_pstate != baseline_pstate
  ):
    problems.append(
        f'baselines are for dvfs_p_state={baseline_pstate}, '
        f'models use {config_pstate}'
    )
  tray = tracker_lib.TraySlowTpuTracker(
      min_slow_models=int(thresholds['slow_tpu_min_slow_models'])
  )
  models: list[dict[str, Any]] = []
  for spec in _validate_models_list(models_config.get('models')):
    name = spec['name']
    entry = evaluate_model(
        name,
        step_times_by_model.get(name),
        None if problems else baseline_by_model.get(name),
        thresholds,
    )
    if entry['status'] in (OK, SLOW):
      tray.observe(name, entry['status'] == SLOW)
      if entry['status'] == SLOW:
        entry['msg'] = _slow_msg(target, entry)
    models.append(entry)

  errors = [m for m in models if m['status'] not in (OK, SLOW)]
  if tray.tray_is_slow:
    verdict, symptom = FAIL, SLOW_TPU
    slow = [m for m in models if m['status'] == SLOW]
    for entry in slow:
      entry['symptom'] = SLOW_TPU
    msg = '; '.join(_slow_msg(target, m) for m in slow)
  elif errors or problems or not models:
    verdict, symptom = ERROR, ''
    msg = (
        '; '.join(
            problems
            + [f"{m['name']}: {m.get('error', m['status'])}" for m in errors]
        )
        or 'no models configured'
    )
  else:
    verdict, symptom, msg = PASS, '', ''
  return {
      'schema': VERDICT_SCHEMA,
      'platform': models_config.get('platform'),
      'target': target,
      'verdict': verdict,
      'symptom': symptom,
      'msg': msg,
      'slow_models': list(tray.slow_models),
      'thresholds': thresholds,
      'models': models,
  }


def load_json(path: str) -> dict[str, Any]:
  """Loads a UTF-8 JSON object from `path`."""
  with open(path, encoding='utf-8') as f:
    data = json.load(f)
  if not isinstance(data, dict):
    raise TypeError(f'Expected JSON object in {path}')
  return data


def step_times_from_dir(
    metrics_dir: str,
    models_config: Mapping[str, Any],
) -> dict[str, list[float] | None]:
  """Reads `<metrics_dir>/<model_name>.jsonl` for every configured model."""
  if not isinstance(models_config, Mapping):
    raise TypeError('models_config must be a mapping')
  base_dir = os.path.realpath(metrics_dir)
  out: dict[str, list[float] | None] = {}
  for spec in _validate_models_list(models_config.get('models')):
    name = spec['name']
    if (
        not isinstance(name, str)
        or '..' in name
        or not _SAFE_MODEL_NAME_RE.fullmatch(name)
    ):
      raise ValueError(f'Invalid model name: {name!r}')
    path = os.path.realpath(os.path.join(base_dir, f'{name}.jsonl'))
    if os.path.commonpath([base_dir, path]) != base_dir:
      raise ValueError(f'Model metrics path escapes metrics_dir: {name!r}')
    out[name] = read_step_times(path) if os.path.isfile(path) else None
  return out


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  # Stdlib only; exported outside internal repos where absl is unavailable.
  parser = argparse.ArgumentParser(
      description='Slow-TPU evaluation of MaxText runs against VM baselines.'
  )
  parser.add_argument('--models_config', required=True)
  parser.add_argument('--baselines', required=True)
  parser.add_argument('--metrics_dir', required=True)
  parser.add_argument('--output_json', required=True)
  parser.add_argument('--target', default='tray')
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  args = _parse_args(argv)
  try:
    models_config = load_json(args.models_config)
    verdict = evaluate(
        models_config,
        load_json(args.baselines),
        step_times_from_dir(args.metrics_dir, models_config),
        target=args.target,
    )
    with open(args.output_json, 'w', encoding='utf-8') as f:
      json.dump(verdict, f, indent=2, sort_keys=True, allow_nan=False)
      f.write('\n')
    return EXIT_CODES[verdict['verdict']]
  except (
      OSError,
      json.JSONDecodeError,
      UnicodeDecodeError,
      KeyError,
      ValueError,
      TypeError,
      OverflowError,
  ) as exc:
    sys.stderr.write(f'slow_tpu evaluator failed: {exc}\n')
    error_verdict = {
        'schema': VERDICT_SCHEMA,
        'target': args.target,
        'verdict': ERROR,
        'symptom': '',
        'msg': str(exc),
        'slow_models': [],
        'models': [],
    }
    try:
      with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(error_verdict, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
    except OSError:
      pass
    return EXIT_CODES[ERROR]


if __name__ == '__main__':
  sys.exit(main())
