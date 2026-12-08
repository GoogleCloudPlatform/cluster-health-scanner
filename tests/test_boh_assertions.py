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

"""Unit tests for row-level PDF host-status extraction and parity checks."""

from pathlib import Path
from unittest import mock
import zlib

import pytest

from chs.core import report_data
from chs.pdf_generator import model, report
from chs.protos import bill_of_health_pb2 as pb
from tests.integration.test_utils import boh_assertions


def _row(
    name: str,
    status: str,
    *,
    pool: str = "",
    instance_id: str = "",
    cells: tuple[list[model.Point], ...] = (),
) -> model.Row:
    return model.Row(
        label=name,
        name=name,
        pool=pool,
        instance_id=instance_id,
        hardware_id="0123456789abcdef0123456789abcdef",
        status=status,
        cells=list(cells),
    )


def _render_report(tmp_path: Path, sections: list[model.Section]) -> Path:
    pdf_path = tmp_path / "bill_of_health.pdf"
    doc = model.Report(
        title="tpu7x-standard-4t Bill of Health",
        run_info=[("Run ID", "test-run")],
        tests=[],
        sections=sections,
        id_footer="CHS Host ID footer",
    )
    report.render(doc, str(pdf_path))
    return pdf_path


def test_extract_pdf_host_statuses_multi_section_wrapped_and_optional_cols(
    tmp_path: Path,
):
    long_node = (
        "gke-very-long-cluster-name-tpu7x-pool-01-9f8e7d6c-wrapped-host-0001"
    )
    many_cols = [f"test-col-{i}" for i in range(8)]
    sections = [
        model.Section(
            title="CHS Slice 1 of 2 (2x2x2)",
            topology="2x2x2",
            group_id=None,
            group_id_label=None,
            pool_summary="pool-a",
            host_label="GKE Node",
            pool_label="Nodepool",
            columns=many_cols,
            charts=[],
            hosts=[
                _row(
                    long_node,
                    "HEALTHY",
                    pool="pool-a",
                    instance_id="1234567890",
                    cells=tuple(
                        [model.Point(long_node, 7000.0, "7000", False)]
                        for _ in many_cols
                    ),
                ),
                _row(
                    "node-degraded",
                    "DEGRADED",
                    pool="pool-a",
                    instance_id="1234567891",
                    cells=tuple(
                        [model.Point("node-degraded", 100.0, "100", True)]
                        for _ in many_cols
                    ),
                ),
            ],
            events=[],
        ),
        model.Section(
            title="Hosts",
            topology=None,
            group_id=None,
            group_id_label=None,
            pool_summary="",
            host_label="GKE Node",
            pool_label="",
            columns=[],
            charts=[],
            hosts=[
                _row("node-potential", "POTENTIALLY DEGRADED"),
                _row("node-incomplete", "INCOMPLETE"),
            ],
            events=[],
        ),
    ]
    pdf_path = _render_report(tmp_path, sections)

    assert (
        long_node not in boh_assertions.extract_pdf_text(pdf_path).splitlines()
    )
    assert boh_assertions.extract_pdf_host_statuses(pdf_path) == {
        long_node: "HEALTHY",
        "node-degraded": "DEGRADED",
        "node-potential": "POTENTIALLY DEGRADED",
        "node-incomplete": "INCOMPLETE",
    }


def test_extract_pdf_host_statuses_across_paginated_table(tmp_path: Path):
    statuses = ("HEALTHY", "DEGRADED", "POTENTIALLY DEGRADED", "INCOMPLETE")
    expected = {f"node-{i:02d}": statuses[i % len(statuses)] for i in range(60)}
    section = model.Section(
        title="CHS Slice (4x4x4)",
        topology="4x4x4",
        group_id=None,
        group_id_label=None,
        pool_summary="pool-big",
        host_label="GKE Node",
        pool_label="Nodepool",
        columns=["tpu-info"],
        charts=[],
        hosts=[
            _row(name, status, pool="pool-big")
            for name, status in expected.items()
        ],
        events=[],
    )
    pdf_path = _render_report(tmp_path, [section])

    assert len(boh_assertions._read_pdf_pages(pdf_path)) >= 3
    assert boh_assertions.extract_pdf_host_statuses(pdf_path) == expected


@pytest.mark.parametrize(
    "pdf_statuses",
    [
        {"node-a": "DEGRADED", "node-b": "DEGRADED"},
        {"node-a": "DEGRADED", "node-b": "HEALTHY"},
    ],
)
def test_assert_report_parity_rejects_wrong_or_swapped_pdf_status(
    pdf_statuses: dict[str, str],
):
    health = [
        mock.Mock(node="node-a", status=report_data.NodeStatus.HEALTHY),
        mock.Mock(node="node-b", status=report_data.NodeStatus.DEGRADED),
    ]
    html_data = {
        "node_insights": [
            {"node_name": "node-a", "status": "HEALTHY"},
            {"node_name": "node-b", "status": "DEGRADED"},
        ]
    }
    with mock.patch.object(report_data, "node_health", return_value=health):
        with pytest.raises(AssertionError, match="PDF host statuses"):
            boh_assertions.assert_report_parity(
                pb.BillOfHealth(), html_data, pdf_statuses
            )


def test_assert_report_parity_rejects_empty_and_duplicate_html_entries():
    with mock.patch.object(report_data, "node_health", return_value=[]):
        with pytest.raises(AssertionError, match="at least one host"):
            boh_assertions.assert_report_parity(pb.BillOfHealth(), {})

    health = [mock.Mock(node="node-a", status=report_data.NodeStatus.HEALTHY)]
    dup_html = {
        "node_insights": [
            {"node_name": "node-a", "status": "HEALTHY"},
            {"node_name": "node-a", "status": "HEALTHY"},
        ]
    }
    with mock.patch.object(report_data, "node_health", return_value=health):
        with pytest.raises(AssertionError, match="Duplicate host entries"):
            boh_assertions.assert_report_parity(pb.BillOfHealth(), dup_html)


def test_extract_pdf_host_statuses_fails_on_corrupt_stream(
    tmp_path: Path, monkeypatch
):
    bad_payload = b"not-valid-zlib"
    pdf_path = tmp_path / "corrupt.pdf"
    pdf_path.write_bytes(
        b"%PDF-1.4\n1 0 obj\n"
        + f"<< /Length {len(bad_payload)} /Filter /FlateDecode >>\n".encode()
        + b"stream\n"
        + bad_payload
        + b"\nendstream\nendobj\n%%EOF\n"
    )
    monkeypatch.delenv("CHS_REQUIRE_GS", raising=False)
    monkeypatch.setattr(boh_assertions.shutil, "which", lambda _: None)
    with pytest.raises(zlib.error):
        boh_assertions.extract_pdf_host_statuses(pdf_path)
