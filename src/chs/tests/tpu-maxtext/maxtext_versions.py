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

"""Versions of the Python that runs MaxText's trainer."""

import inspect
import json
import os
import subprocess
import sys

PINNED_KEYS = ("maxtext", "jax", "libtpu")
_PRINT_PROBE = "\nimport json\nprint(json.dumps(probe()))\n"


def probe():
    """Returns this Python's MaxText, JAX and libtpu versions and base.yml.

    probe_trainer() also runs it in the MaxText venv from its source, so it
    imports only the standard library, inside the function.
    """
    import importlib.util
    import os
    import platform
    from importlib import metadata

    distributions = {
        "jax": ("jax",),
        "jaxlib": ("jaxlib",),
        "libtpu": ("libtpu", "libtpu-nightly"),
        "maxtext": ("maxtext", "MaxText"),
    }
    versions = {"python": platform.python_version()}
    for key, names in distributions.items():
        for name in names:
            try:
                versions[key] = metadata.version(name)
                break
            except metadata.PackageNotFoundError:
                continue
    try:
        spec = importlib.util.find_spec("maxtext")
    except (ImportError, ValueError):
        spec = None
    locations = (spec.submodule_search_locations or ()) if spec else ()
    configs = [os.path.join(path, "configs", "base.yml") for path in locations]
    base_config = next((c for c in configs if os.path.isfile(c)), None)
    return {"versions": versions, "base_config": base_config}


def probe_trainer(trainer_python):
    """Returns (versions, base.yml path) of trainer_python."""
    # Paths as given: every venv's python links to the same binary.
    if os.path.abspath(trainer_python) == os.path.abspath(sys.executable):
        found = probe()
    else:
        code = inspect.getsource(probe) + _PRINT_PROBE
        try:
            out = subprocess.run(
                [trainer_python, "-c", code],
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            ).stdout
            found = json.loads(out.strip().splitlines()[-1])
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            IndexError,
        ) as e:
            stderr = getattr(e, "stderr", None) or ""
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            tail = " ".join(stderr.split()[-60:])
            print(
                f"MaxText venv probe failed: {e!r} {tail}".rstrip(),
                file=sys.stderr,
                flush=True,
            )
            return {"python": "missing"}, None
    return found.get("versions", {}), found.get("base_config")


def pin_mismatches(pin, versions):
    return [
        f"{key} {versions.get(key, 'missing')} (pinned {pin[key]})"
        for key in PINNED_KEYS
        if pin.get(key) and versions.get(key) != pin[key]
    ]
