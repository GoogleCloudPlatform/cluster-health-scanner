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


"""Contexts of tpu-maxtext: "<node>,<model>" per model, "<node>" per host."""

from typing import Any

from chs.core.default_plugin.extractor import DefaultExtractor

TEST_NAME = "tpu-maxtext"


class TpuMaxtextExtractor(DefaultExtractor):
    @classmethod
    def parse_context_metadata(cls, ctx_name: str) -> dict[str, Any]:
        parts = [part.strip() for part in ctx_name.split(",")]
        if len(parts) == 2 and all(parts):
            return {"node": parts[0], "model": parts[1], "context": ctx_name}
        if len(parts) == 1 and parts[0] not in ("", "null", "unknown"):
            return {"node": parts[0], "context": ctx_name}
        return {"context": ctx_name}

    def get_required_contexts(
        self, contexts: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return contexts

    def extract_test_info(self, exp: dict[str, Any]) -> tuple[str, str, str]:
        level = exp.get("workload_name", "train")
        return TEST_NAME, level, self.get_description(TEST_NAME)
