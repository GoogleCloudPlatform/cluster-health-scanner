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

_MODIFIERS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "src",
    "chs",
    "repos",
    "modifiers",
)
_DETECTORS = ("tpu-error-detector", "generic-error-detector")


def _directive_calls(detector, directive):
    with open(os.path.join(_MODIFIERS_DIR, detector, "modifier.py")) as f:
        tree = ast.parse(f.read())
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == directive
    ]


def _keywords(call, *names):
    return {
        k.arg: ast.literal_eval(k.value)
        for k in call.keywords
        if k.arg in names
    }


class ErrorDetectorPodNodeTest(unittest.TestCase):
    def test_every_detector_fom_belongs_to_the_pod_node_context(self):
        for detector in _DETECTORS:
            foms = _directive_calls(detector, "figure_of_merit")
            self.assertTrue(foms)
            for fom in foms:
                with self.subTest(
                    detector=detector, fom=ast.literal_eval(fom.args[0])
                ):
                    self.assertEqual(
                        _keywords(fom, "contexts")["contexts"], ["pod_node"]
                    )

    def test_pod_node_context_names_the_node_of_the_marker_line(self):
        for detector in _DETECTORS:
            with self.subTest(detector=detector):
                (context,) = _directive_calls(
                    detector, "figure_of_merit_context"
                )
                definition = _keywords(context, "regex", "output_format")
                regex = re.compile(definition["regex"])

                match = regex.match("CHS_POD_NODE:gke-tpu-a1.b-7570\r\n")

                self.assertEqual(ast.literal_eval(context.args[0]), "pod_node")
                self.assertEqual(
                    definition["output_format"].format(**match.groupdict()),
                    "gke-tpu-a1.b-7570",
                )
                self.assertIsNone(regex.match("Host: gke-tpu | Axis: X"))

    def test_both_detectors_define_the_same_pod_node_context(self):
        definitions = [
            _keywords(
                _directive_calls(d, "figure_of_merit_context")[0],
                "regex",
                "output_format",
            )
            for d in _DETECTORS
        ]
        self.assertEqual(definitions[0], definitions[1])


if __name__ == "__main__":
    unittest.main()
