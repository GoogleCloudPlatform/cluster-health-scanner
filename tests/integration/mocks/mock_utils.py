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

import base64
from dataclasses import dataclass
import json
import shlex
import subprocess


@dataclass(frozen=True)
class PodAction:
    """Behavior a mocked container executes on a specific Kind node."""

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    sleep_sec: int = 1
    post_sleep_sec: int = 0
    post_stdout: str = ""


def _action_snippet(action: PodAction) -> str:
    """Renders POSIX /bin/sh statements for one PodAction."""
    cmds = []
    if action.sleep_sec > 0:
        cmds.append(f"sleep {int(action.sleep_sec)}")
    if action.stdout:
        b64 = base64.b64encode(action.stdout.encode("utf-8")).decode("utf-8")
        cmds.append(
            f'echo {b64} | base64 -d | sed "s/{{node}}/$MY_NODE_NAME/g"'
        )
    if action.stderr:
        b64 = base64.b64encode(action.stderr.encode("utf-8")).decode("utf-8")
        cmds.append(
            f'echo {b64} | base64 -d | sed "s/{{node}}/$MY_NODE_NAME/g" >&2'
        )
    if action.post_sleep_sec > 0:
        cmds.append(f"sleep {int(action.post_sleep_sec)}")
    if action.post_stdout:
        b64 = base64.b64encode(action.post_stdout.encode("utf-8")).decode(
            "utf-8"
        )
        cmds.append(
            f'echo {b64} | base64 -d | sed "s/{{node}}/$MY_NODE_NAME/g"'
        )
    cmds.append(f"exit {int(action.exit_code)}")
    return "; ".join(cmds)


def generate_pod_action_command(
    node_actions: dict[str, PodAction], default_action: PodAction
) -> str:
    """Generates a /bin/sh script routing per-node output, sleep and exit."""
    cases = [
        f"{shlex.quote(node)}) {_action_snippet(action)} ;;"
        for node, action in sorted(node_actions.items())
    ]
    cases.append(f"*) {_action_snippet(default_action)} ;;")
    body = " ".join(cases)
    return (
        'MY_NODE_NAME="${MY_NODE_NAME:-$(hostname)}"; '
        f'case "$MY_NODE_NAME" in {body} esac'
    )


def set_pod_actions(
    docs: list[dict],
    node_actions: dict[str, PodAction],
    default_action: PodAction,
) -> None:
    """Rewrites every Job container command in docs to run PodActions."""
    cmd = generate_pod_action_command(node_actions, default_action)
    for doc in docs:
        if doc.get("kind") == "Job":
            for container in doc["spec"]["template"]["spec"]["containers"]:
                container["command"] = ["/bin/sh", "-c", cmd]


def get_node_metadata(cluster_name: str) -> dict:
    res = subprocess.run(
        ["kubectl", "get", "nodes", "-o", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout)
    node_meta = {}

    for item in data.get("items", []):
        name = item["metadata"]["name"]

        labels = item["metadata"].get("labels", {})

        # Exclude control planes from the GCP mock entirely
        if "node-role.kubernetes.io/control-plane" in labels:
            continue

        machine_type = labels.get("node.kubernetes.io/instance-type", "unknown")
        instance_id = name
        node_meta[name] = {
            "machine_type": machine_type,
            "instance_id": instance_id,
        }

    return node_meta


def resolve_node_mapping() -> dict[str, list[str]]:
    """Maps configured nodepools to their sorted node hostnames."""
    res = subprocess.run(
        ["kubectl", "get", "nodes", "-o", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout)
    pool_nodes = {}
    for item in data.get("items", []):
        name = item["metadata"]["name"]
        labels = item["metadata"].get("labels", {})
        pool = labels.get("chs-integration-nodepool")
        if pool:
            pool_nodes.setdefault(pool, []).append(name)

    for pool in pool_nodes:
        pool_nodes[pool].sort()
    return pool_nodes


def generate_pod_mock_command(
    node_b64_map: dict[str, str], default_b64: str
) -> str:
    """Generates shell command to route pod logs by node hostname."""
    node_actions = {
        node: PodAction(
            stdout=base64.b64decode(encoded).decode("utf-8"), sleep_sec=0
        )
        for node, encoded in node_b64_map.items()
    }
    default_action = PodAction(
        stdout=base64.b64decode(default_b64).decode("utf-8"), sleep_sec=0
    )
    return generate_pod_action_command(node_actions, default_action)
