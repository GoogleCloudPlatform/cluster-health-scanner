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

"""Per-tray multi-model gate for the MaxText slow-TPU diagnosis.

`maxtext-slow-tpu` is held back until at least `min_slow_models`
distinct models on the tray were slow in the same run.
"""

from __future__ import annotations

import dataclasses

SLOW_TPU = 'maxtext-slow-tpu'
DEFAULT_SLOW_TPU_MIN_SLOW_MODELS = 2


@dataclasses.dataclass
class TraySlowTpuTracker:
  """Tracks distinct slow models on one tray across a MaxText run.

  Attributes:
    min_slow_models: Minimum distinct slow models on the tray required before
      emitting `maxtext-slow-tpu`.
    slow_models: Distinct model names on this tray that met the slow-TPU
      thresholds in the current run, in the order they were seen.
  """

  min_slow_models: int = DEFAULT_SLOW_TPU_MIN_SLOW_MODELS
  slow_models: list[str] = dataclasses.field(default_factory=list)

  def __post_init__(self) -> None:
    if self.min_slow_models < 1:
      raise ValueError(
          f'min_slow_models must be >= 1, got {self.min_slow_models}'
      )

  def observe(self, model_name: str, is_slow: bool) -> bool:
    """Records one evaluated model and returns whether its symptom is emitted.

    Args:
      model_name: Name of the evaluated model on this tray.
      is_slow: Whether the model met the slow-TPU thresholds.

    Returns:
      True once at least `min_slow_models` distinct models on the tray have
      been slow (and this model is slow); False otherwise.
    """
    if not is_slow:
      return False
    if model_name not in self.slow_models:
      self.slow_models.append(model_name)
    return len(self.slow_models) >= self.min_slow_models

  @property
  def tray_is_slow(self) -> bool:
    """Whether enough distinct models on the tray were slow to fail."""
    return len(self.slow_models) >= self.min_slow_models
