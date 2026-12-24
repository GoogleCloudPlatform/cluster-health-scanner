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

"""Assertions and parsers for Bill of Health JSON, HTML, and PDF artifacts."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import zlib

from google.protobuf import json_format

from chs.core import report_data
from chs.core.plugin_manager import PluginManager
from chs.html_generator import HtmlReportGenerator
from chs.pdf_generator import layout as pdf_layout
from chs.protos import bill_of_health_pb2 as pb


@dataclass(frozen=True)
class BohArtifacts:
    """Parsed Bill of Health JSON, HTML, PDF, and evaluated host statuses."""

    boh: pb.BillOfHealth
    html_data: dict
    pdf_text: str | None
    statuses: dict[str, report_data.NodeStatus]


_HTML_JSON_RE = re.compile(
    r'<script\s+id="boh-overview-raw-data"\s+type="application/json">\s*'
    r"(.*?)\s*</script>",
    re.DOTALL,
)
_PDF_STREAM_HEADER_RE = re.compile(
    rb"<<\s*/Length\s+(\d+)\s+/Filter\s+/FlateDecode\s*>>\r?\nstream\r?\n"
)
_PDF_STREAM_END_RE = re.compile(rb"\r?\nendstream")
_PDF_TEXT_OP_RE = re.compile(
    rb"(?:([-\d.]+) ([-\d.]+) Td|(?:[-\d.]+ ){6}Tm) "
    rb"\(((?:\\.|[^\\)])*)\) Tj"
)
_COORD_TOLERANCE_PT = 0.5


def parse_boh_proto(boh_json_path: str | Path) -> pb.BillOfHealth:
    """Parses bill_of_health.json strictly against bill_of_health.proto."""
    raw = Path(boh_json_path).read_text(encoding="utf-8")
    return json_format.Parse(
        raw, pb.BillOfHealth(), ignore_unknown_fields=False
    )


def extract_html_report_data(html_path: str | Path) -> dict:
    """Extracts the embedded JSON data object from bill_of_health.html."""
    html = Path(html_path).read_text(encoding="utf-8")
    match = _HTML_JSON_RE.search(html)
    assert match, f"Missing embedded BoH JSON script block in {html_path}"
    return json.loads(match.group(1))


def _unescape_pdf_literal(raw: bytes) -> str:
    """Unescapes a PDF literal string written by chs.pdf_generator.pdfwriter."""
    text = raw.decode("cp1252", errors="replace")
    return re.sub(r"\\([()\\])", r"\1", text)


def _read_pdf_pages(
    pdf_path: str | Path,
) -> list[list[tuple[float | None, float | None, str]]]:
    """Validates a PDF Bill of Health and extracts text ops per page stream.

    Decompresses FlateDecode streams in pure Python so this works without
    external PDF tools in CI containers; also runs Ghostscript if installed.
    """
    path = Path(pdf_path)
    pdf_bytes = path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-1.4"), f"Invalid PDF header in {path}"
    assert b"%%EOF" in pdf_bytes[-32:], f"Missing %%EOF trailer in {path}"

    gs_bin = shutil.which("gs")
    if gs_bin:
        res = subprocess.run(
            [
                gs_bin,
                "-dSAFER",
                "-dNOPAUSE",
                "-dBATCH",
                "-dPDFSTOPONERROR",
                "-sDEVICE=nullpage",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert res.returncode == 0, (
            f"Ghostscript rejected {path} (rc={res.returncode}):\n"
            f"{res.stdout}\n{res.stderr}"
        )
    elif os.environ.get("CHS_REQUIRE_GS") == "1":
        raise AssertionError(
            "Ghostscript ('gs') is required when CHS_REQUIRE_GS=1"
        )

    pages: list[list[tuple[float | None, float | None, str]]] = []
    for match in _PDF_STREAM_HEADER_RE.finditer(pdf_bytes):
        length = int(match.group(1))
        start = match.end()
        end = start + length
        assert _PDF_STREAM_END_RE.match(pdf_bytes, end), (
            f"PDF stream at offset {start} in {path} does not end after "
            f"{length} bytes"
        )
        content = zlib.decompress(pdf_bytes[start:end])
        ops = [
            (
                float(m.group(1)) if m.group(1) is not None else None,
                float(m.group(2)) if m.group(2) is not None else None,
                _unescape_pdf_literal(m.group(3)),
            )
            for m in _PDF_TEXT_OP_RE.finditer(content)
        ]
        if ops:
            pages.append(ops)
    assert pages, f"No text streams extracted from {path}"
    return pages


def _parse_header_columns(
    ops: list[tuple[float, float, str]], start: int
) -> tuple[float, float, float, int]:
    """Parses a rendered host-table header row starting at ops[start].

    Returns:
      (host_x, status_x, header_y, next_index).
    """
    prev_x, header_y, _ = ops[start]
    cols: list[tuple[float, list[str]]] = []
    idx = start
    while idx < len(ops):
        x, y, text = ops[idx]
        if (
            x < prev_x - _COORD_TOLERANCE_PT
            or y > header_y + _COORD_TOLERANCE_PT
        ):
            break
        if cols and abs(x - prev_x) < _COORD_TOLERANCE_PT:
            cols[-1][1].append(text)
        else:
            cols.append((x, [text]))
            prev_x = x
        idx += 1
    titles = {" ".join(parts): x for x, parts in cols}
    assert (
        "CHS Host ID" in titles and "Status" in titles
    ), f"Unexpected PDF host-table header columns: {list(titles)}"
    return cols[0][0], titles["Status"], header_y, idx


def _parse_pdf_host_statuses(
    pages: list[list[tuple[float | None, float | None, str]]],
) -> dict[str, str]:
    """Extracts {host_name: status} from every 'Per-host results' PDF table."""
    statuses: dict[str, str] = {}
    in_table = False

    def is_section_heading(x: float, text: str, expected_text: str) -> bool:
        return (
            text == expected_text
            and abs(x - pdf_layout.MARGIN) < _COORD_TOLERANCE_PT
        )

    def record(host_parts: list[str], status_parts: list[str]) -> None:
        if not host_parts:
            return
        host = "".join(host_parts)
        status = " ".join(status_parts)
        assert status, f"Missing status in PDF host row for '{host}'"
        assert host not in statuses, (
            f"Duplicate host '{host}' in PDF host tables "
            f"({statuses[host]!r} vs {status!r})"
        )
        statuses[host] = status

    for raw_page in pages:
        ops = [
            (x, y, t) for x, y, t in raw_page if x is not None and y is not None
        ]
        idx = 0
        while idx < len(ops):
            x, _, text = ops[idx]
            if not in_table:
                if is_section_heading(x, text, "Per-host results"):
                    in_table = True
                idx += 1
                continue

            if is_section_heading(x, text, "Potential errors and warnings"):
                in_table = False
                idx += 1
                continue

            host_x, status_x, header_y, idx = _parse_header_columns(ops, idx)
            host_parts: list[str] = []
            status_parts: list[str] = []
            in_host_col = False
            while idx < len(ops):
                x, y, text = ops[idx]
                if is_section_heading(x, text, "Potential errors and warnings"):
                    in_table = False
                    idx += 1
                    break
                if y > header_y + _COORD_TOLERANCE_PT:
                    idx = len(ops)
                    break
                if abs(x - host_x) < _COORD_TOLERANCE_PT:
                    if not in_host_col:
                        record(host_parts, status_parts)
                        host_parts, status_parts = [text], []
                        in_host_col = True
                    else:
                        host_parts.append(text)
                else:
                    in_host_col = False
                    if abs(x - status_x) < _COORD_TOLERANCE_PT:
                        status_parts.append(text)
                idx += 1
            record(host_parts, status_parts)

    assert not in_table, "Unterminated 'Per-host results' section in PDF"
    return statuses


def extract_pdf_text(pdf_path: str | Path) -> str:
    """Validates a PDF Bill of Health and extracts all rendered text lines."""
    return "\n".join(
        text for page in _read_pdf_pages(pdf_path) for _, _, text in page
    )


def extract_pdf_host_statuses(pdf_path: str | Path) -> dict[str, str]:
    """Validates a PDF Bill of Health and maps each table host to its status."""
    return _parse_pdf_host_statuses(_read_pdf_pages(pdf_path))


def assert_report_parity(
    boh: pb.BillOfHealth,
    html_data: dict,
    pdf_host_statuses: dict[str, str] | None = None,
) -> dict[str, report_data.NodeStatus]:
    """Verifies JSON proto, HTML embedded data, and PDF agree on host status.

    Returns:
      Mapping of node name to its evaluated NodeStatus.
    """
    pm = PluginManager()
    health_list = report_data.node_health(boh, pm, report_data.load_tiering())
    expected = {h.node: h.status for h in health_list}
    expected_values = {n: s.value for n, s in expected.items()}
    assert expected_values, "Expected at least one host status in BoH"

    insights = html_data.get("node_insights", [])
    html_nodes = {entry["node_name"]: entry["status"] for entry in insights}
    assert len(html_nodes) == len(
        insights
    ), f"Duplicate host entries in HTML node_insights: {insights}"
    assert html_nodes == expected_values, (
        f"HTML host statuses {html_nodes} disagree with BoH proto "
        f"{expected_values}"
    )

    if pdf_host_statuses is not None:
        assert pdf_host_statuses == expected_values, (
            f"PDF host statuses {pdf_host_statuses} disagree with BoH proto "
            f"{expected_values}"
        )

    return expected


def load_and_verify_reports(
    ws_path: str | Path, *, expect_pdf: bool
) -> BohArtifacts:
    """Loads JSON/HTML/(PDF), checks strict proto parse and report parity."""
    ws = Path(ws_path)
    boh = parse_boh_proto(ws / "bill_of_health.json")
    html_path = ws / "bill_of_health.html"
    pdf_path = ws / "bill_of_health.pdf"
    if expect_pdf:
        # TPU runs write no HTML file; build the same data from the BoH.
        assert not html_path.exists(), f"Unexpected HTML at {html_path}"
        html_data = HtmlReportGenerator().generate_report_data(boh)
        assert pdf_path.is_file(), f"Missing expected PDF at {pdf_path}"
        pages = _read_pdf_pages(pdf_path)
        pdf_text = "\n".join(text for page in pages for _, _, text in page)
        pdf_host_statuses = _parse_pdf_host_statuses(pages)
    else:
        html_data = extract_html_report_data(html_path)
        assert not pdf_path.exists(), f"Unexpected PDF generated at {pdf_path}"
        pdf_text = None
        pdf_host_statuses = None
    statuses = assert_report_parity(boh, html_data, pdf_host_statuses)
    return BohArtifacts(
        boh=boh, html_data=html_data, pdf_text=pdf_text, statuses=statuses
    )
