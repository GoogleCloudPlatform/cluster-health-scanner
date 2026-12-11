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

"""Keeps only Infrastructure IDs in Bill of Health outputs (--only-infra-id)."""

from collections.abc import Callable, Iterable
import re

from google.protobuf import struct_pb2

from chs.core.hardware_ids import UNAVAILABLE, AcceleratorIds, sort_key
from chs.protos import bill_of_health_pb2 as pb

_SYSTEM_INFO_METADATA_ALLOWLIST = frozenset(
    {
        "machine_type",
        "tests",
        "storage",
        "gke_version",
        "jax_version",
        "libtpu_version",
    }
)
_GROUP_ENTITY_METADATA_ALLOWLIST = frozenset({"topology"})
_HOST_ENTITY_METADATA_ALLOWLIST = frozenset({"node_name", "tpu_topology"})
_TEST_METADATA_ALLOWLIST = frozenset({"description", "tags", "reason_code"})


def _filter_struct_fields(
    struct_msg: struct_pb2.Struct, allowlist: frozenset[str]
) -> None:
    """Drops every field of `struct_msg` that is not in `allowlist`."""
    for key in list(struct_msg.fields):
        if key not in allowlist:
            del struct_msg.fields[key]


def _is_empty_skipped_pool(result: pb.TestResult) -> bool:
    """Returns True for a 0-node skipped nodepool placeholder result."""
    if result.result_status != pb.RESULT_STATUS_SKIPPED:
        return False
    pool = result.metadata.fields.get("nodepool")
    if not pool or not pool.string_value:
        return False
    targets = [t.node_name for t in result.target_resources if t.node_name]
    return targets == [pool.string_value]


def collect_boh_nodes(boh: pb.BillOfHealth) -> set[str]:
    """Returns the host names the test results refer to."""
    nodes: set[str] = set()
    for result in boh.test_results:
        if _is_empty_skipped_pool(result):
            continue
        nodes.update(t.node_name for t in result.target_resources)
        for metric in result.metrics:
            if node := metric.metadata.fields.get("node"):
                nodes.add(node.string_value)
    nodes.discard("")
    return nodes


def build_host_id_map(
    hardware_ids: dict[str, list[str]], nodes: Iterable[str] = ()
) -> dict[str, str]:
    """Maps each host name to its CHS Host ID.

    Hosts without TPU chip IDs get Unavailable, zero-padded
    (Unavailable-01, ...) when 10+ hosts lack IDs so filtering and sorting stay
    unambiguous.
    """
    ids = AcceleratorIds(hardware_ids)
    all_nodes = {n for n in (set(hardware_ids) | set(nodes)) if n}
    ordered = sorted(all_nodes, key=lambda n: (sort_key(ids.host_id(n)), n))
    unavailable = [n for n in ordered if ids.host_id(n) == UNAVAILABLE]

    host_id_map = {n: ids.host_id(n) for n in ordered}
    if len(unavailable) > 1:
        width = len(str(len(unavailable))) if len(unavailable) >= 10 else 1
        for i, node in enumerate(unavailable, start=1):
            host_id_map[node] = f"{UNAVAILABLE}-{i:0{width}d}"
    return host_id_map


_SIMPLE_TOKEN_RE = re.compile(r"[a-zA-Z0-9_-]+")


def _build_host_replacer(
    host_id_map: dict[str, str],
) -> Callable[[str], str]:
    """Returns a boundary-safe string replacer mapping hosts to IDs."""
    names = sorted((n for n in host_id_map if n), key=len, reverse=True)
    if not names:
        return lambda text: text
    if all(_SIMPLE_TOKEN_RE.fullmatch(n) for n in names):

        def replace(text: str) -> str:
            if not text:
                return text
            if (direct := host_id_map.get(text)) is not None:
                return direct
            return _SIMPLE_TOKEN_RE.sub(
                lambda m: host_id_map.get(m.group(0), m.group(0)), text
            )

        return replace

    pattern = re.compile(
        r"(?<![a-zA-Z0-9_-])("
        + "|".join(map(re.escape, names))
        + r")(?![a-zA-Z0-9_-])"
    )

    def replace_fallback(text: str) -> str:
        if not text:
            return text
        if (direct := host_id_map.get(text)) is not None:
            return direct
        return pattern.sub(lambda m: host_id_map[m.group(1)], text)

    return replace_fallback


def redact_boh(boh: pb.BillOfHealth, host_id_map: dict[str, str]) -> None:
    """Rewrites `boh` to only include CHS Infrastructure IDs."""
    _filter_struct_fields(
        boh.system_info.metadata, _SYSTEM_INFO_METADATA_ALLOWLIST
    )

    def scrub(entity: pb.ResourceEntity) -> None:
        is_host = entity.type == "CHS Host"
        _filter_struct_fields(
            entity.metadata,
            _HOST_ENTITY_METADATA_ALLOWLIST
            if is_host
            else _GROUP_ENTITY_METADATA_ALLOWLIST,
        )
        if is_host:
            node_name = entity.metadata.fields.get("node_name")
            if node_name and node_name.string_value:
                mapped = host_id_map[node_name.string_value]
                entity.id = node_name.string_value = mapped
        for sub in entity.sub_entities:
            scrub(sub)

    for entity in boh.system_info.entities:
        scrub(entity)

    replace = _build_host_replacer(host_id_map)

    kept = [r for r in boh.test_results if not _is_empty_skipped_pool(r)]
    if len(kept) != len(boh.test_results):
        boh.ClearField("test_results")
        boh.test_results.extend(kept)

    for result in boh.test_results:
        _filter_struct_fields(result.metadata, _TEST_METADATA_ALLOWLIST)
        for target in result.target_resources:
            target.node_name = replace(target.node_name)
            target.ClearField("instance_id")
        for metric in result.metrics:
            for value in metric.metadata.fields.values():
                if value.WhichOneof("kind") == "string_value":
                    value.string_value = replace(value.string_value)
            if metric.value.WhichOneof("kind") == "string_value":
                metric.value.string_value = replace(metric.value.string_value)


def remap_pdf_inputs(
    hardware_ids: dict[str, list[str]],
    tpu_slices: list[dict],
    host_metadata: dict[str, dict[str, str]],
    host_id_map: dict[str, str],
) -> tuple[dict[str, list[str]], list[dict], dict[str, dict[str, str]]]:
    """Re-keys the PDF inventory by CHS Host ID, keeping only topology."""
    hw = {host_id_map[n]: chips for n, chips in hardware_ids.items()}
    slices = [
        {
            "topology": s["topology"],
            "nodes": [host_id_map[n] for n in s["nodes"]],
        }
        for s in tpu_slices
    ]
    meta = {
        host_id_map[n]: {"tpu_topology": m["tpu_topology"]}
        for n, m in host_metadata.items()
        if m.get("tpu_topology")
    }
    return hw, slices, meta
