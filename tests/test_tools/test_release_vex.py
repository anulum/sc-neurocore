# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The VEX document of a release, against OSV answers over a real socket

"""Build VEX documents from real SBOM shapes, with OSV answers served over a loopback socket.

The server answers in the format of ``https://api.osv.dev/v1/querybatch``. The advisories it knows
are those OSV gave for the same package URLs on 2026-12-22.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any
import urllib.request

import pytest

from tools.release_vex import BATCH, main, read_analyses, read_components
from tools.security_scan.locked_dependency_reports import audit_osv_queries

ROOT = Path(__file__).resolve().parents[2]
SERIAL = "3f1c9a52-7d6e-4b1a-9c55-0a6f2d9b8e10"
#: Advisories OSV listed on 2026-12-22, by package URL.
KNOWN = {
    "pkg:pypi/pyyaml@5.3": ["GHSA-6757-jp84-gxfx", "GHSA-8q59-q68h-6hv4"],
    "pkg:cargo/time@0.1.40": ["RUSTSEC-2020-0071"],
}
PYYAML = {
    "id": "GHSA-6757-jp84-gxfx",
    "component": "pkg:pypi/pyyaml",
    "state": "not_affected",
    "justification": "code_not_reachable",
    "detail": "The package reads YAML with the safe loader only.",
}
SECOND = {**PYYAML, "id": "GHSA-8q59-q68h-6hv4"}
TIME = {
    "id": "RUSTSEC-2020-0071",
    "component": "pkg:cargo/time",
    "state": "false_positive",
    "detail": "The crate is a build dependency and is not in the wheel.",
}


class _Osv(BaseHTTPRequestHandler):
    """Answer a batch query as OSV does."""

    def do_POST(self) -> None:
        """Look up each package URL of the batch."""
        length = int(self.headers["Content-Length"])
        queries = json.loads(self.rfile.read(length))["queries"]
        rows = [
            {"vulns": [{"id": name} for name in names]} if names else {}
            for names in (KNOWN.get(query["package"]["purl"]) for query in queries)
        ]
        body = json.dumps({"results": rows}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output free of access lines."""


@pytest.fixture
def osv() -> Iterator[partial[dict[str, Any]]]:
    """Serve OSV answers on a loopback port and yield the client that asks there.

    Yields
    ------
    partial[dict[str, Any]]
        ``audit_osv_queries`` with an opener that sends each request to the loopback server.
    """
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Osv)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()

    def open_there(request: urllib.request.Request, /, *, timeout: float) -> Any:
        """Send the prepared request to the loopback server."""
        there = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/v1/querybatch",
            data=request.data,
            headers=dict(request.header_items()),
        )
        return urllib.request.urlopen(there, timeout=timeout)

    try:
        yield partial(audit_osv_queries, opener=open_there)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _component(purl: str, **fields: object) -> dict[str, object]:
    """Return a library component as cyclonedx-py and syft write it."""
    name = purl.rsplit("@", 1)[0].rsplit("/", 1)[-1]
    return {"bom-ref": f"ref-{name}", "type": "library", "name": name, "purl": purl, **fields}


def _sbom(*components: object, serial: str = SERIAL) -> dict[str, object]:
    """Return a CycloneDX document with these components."""
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "serialNumber": f"urn:uuid:{serial}",
        "version": 1,
        "components": list(components),
    }


def _run(
    directory: Path,
    osv: partial[dict[str, Any]],
    sboms: list[dict[str, object]],
    analyses: object,
    timestamp: str = "2026-12-22T03:00:00+01:00",
) -> int:
    """Write the inputs of a release and run the command on them."""
    arguments = ["--version", "4.4.0", "--timestamp", timestamp]
    for number, sbom in enumerate(sboms):
        path = directory / f"sbom-{number}.json"
        path.write_text(json.dumps(sbom), "utf-8")
        arguments += ["--sbom", str(path)]
    (directory / "analyses.json").write_text(json.dumps(analyses), "utf-8")
    arguments += ["--analyses", str(directory / "analyses.json")]
    arguments += ["--evidence", str(directory / "osv"), "--output", str(directory / "vex.json")]
    return main(arguments, osv)


def test_a_release_without_known_vulnerabilities_says_so(
    tmp_path: Path, osv: partial[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    """The document lists no vulnerability and names the SBOMs and the number of components."""
    sboms = [
        _sbom(_component("pkg:pypi/numpy@2.5.5"), _component("pkg:pypi/pyyaml@6.0.5")),
        _sbom(
            _component("pkg:npm/%40babel/core@7.29.0?package-id=ab12"),
            {"type": "file", "name": "package-lock.json", "bom-ref": "file"},
            serial=SERIAL.replace("3f", "4a", 1),
        ),
    ]
    assert _run(tmp_path, osv, sboms, {"analyses": []}) == 0
    document = json.loads((tmp_path / "vex.json").read_text("utf-8"))
    assert document["vulnerabilities"] == []
    assert document["specVersion"] == "1.6"
    assert document["metadata"]["timestamp"] == "2026-12-22T02:00:00Z"
    assert document["metadata"]["component"]["purl"] == "pkg:pypi/sc-neurocore@4.4.0"
    assert document["metadata"]["properties"] == [
        {"name": "sc-neurocore:vex:sbom", "value": f"urn:cdx:{SERIAL}/1"},
        {
            "name": "sc-neurocore:vex:sbom",
            "value": f"urn:cdx:{SERIAL.replace('3f', '4a', 1)}/1",
        },
        {"name": "sc-neurocore:vex:audited-components", "value": "3"},
    ]
    asked = json.loads((tmp_path / "osv/batch-1/request-1.json").read_text("utf-8"))["queries"]
    assert asked[2] == {"package": {"purl": "pkg:npm/%40babel/core@7.29.0"}}
    assert capsys.readouterr().out == "vex.json: 3 components, 0 statements\n"


def test_each_vulnerability_gets_its_reviewed_analysis(
    tmp_path: Path, osv: partial[dict[str, Any]]
) -> None:
    """A statement names every component of the package, the source and the analysis."""
    twice = [
        _component("pkg:cargo/time@0.1.40"),
        {**_component("pkg:cargo/time@0.1.40"), "bom-ref": "ref-time-again"},
    ]
    sboms = [_sbom(_component("pkg:pypi/pyyaml@5.3"), *twice)]
    assert _run(tmp_path, osv, sboms, {"analyses": [TIME, PYYAML, SECOND]}) == 0
    document = json.loads((tmp_path / "vex.json").read_text("utf-8"))
    time, first, second = document["vulnerabilities"]
    link = f"urn:cdx:{SERIAL}/1"
    assert time["affects"] == [{"ref": f"{link}#ref-time"}, {"ref": f"{link}#ref-time-again"}]
    assert time["analysis"] == {"state": "false_positive", "detail": TIME["detail"]}
    assert first == {
        "bom-ref": "GHSA-6757-jp84-gxfx@pkg:pypi/pyyaml",
        "id": "GHSA-6757-jp84-gxfx",
        "source": {
            "name": "OSV",
            "url": "https://osv.dev/vulnerability/GHSA-6757-jp84-gxfx",
        },
        "affects": [{"ref": f"{link}#ref-pyyaml"}],
        "analysis": {
            "state": "not_affected",
            "detail": PYYAML["detail"],
            "justification": "code_not_reachable",
        },
    }
    assert second["id"] == SECOND["id"]


@pytest.mark.parametrize(
    ("analyses", "refusal"),
    [
        ([PYYAML], "GHSA-8q59-q68h-6hv4 in pkg:pypi/pyyaml needs exactly one reviewed analysis"),
        ([PYYAML, PYYAML, SECOND], "GHSA-6757-jp84-gxfx in pkg:pypi/pyyaml needs exactly one"),
        ([PYYAML, SECOND, TIME], "analyses match no reported vulnerability: RUSTSEC-2020-0071"),
    ],
    ids=["missing", "repeated", "stale"],
)
def test_a_release_stops_when_findings_and_analyses_differ(
    tmp_path: Path,
    osv: partial[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    analyses: list[object],
    refusal: str,
) -> None:
    """Every finding needs one analysis, and every analysis a finding."""
    sboms = [_sbom(_component("pkg:pypi/pyyaml@5.3"))]
    assert _run(tmp_path, osv, sboms, {"analyses": analyses}) == 1
    assert refusal in capsys.readouterr().err
    assert not (tmp_path / "vex.json").exists()


def test_more_components_than_one_batch_are_all_asked(
    tmp_path: Path, osv: partial[dict[str, Any]]
) -> None:
    """The components after the first batch reach OSV too, and keep their own answers."""
    many = [_component(f"pkg:pypi/part-{number}@1.0") for number in range(BATCH)]
    sboms = [_sbom(*many, _component("pkg:cargo/time@0.1.40"))]
    assert _run(tmp_path, osv, sboms, {"analyses": [TIME]}) == 0
    document = json.loads((tmp_path / "vex.json").read_text("utf-8"))
    assert [item["id"] for item in document["vulnerabilities"]] == ["RUSTSEC-2020-0071"]
    assert (tmp_path / "osv/batch-2/request-1.json").is_file()


@pytest.mark.parametrize(
    ("document", "refusal"),
    [
        ([], "analyses file must be"),
        ({"analyses": {}}, "analyses file must be"),
        ({"analyses": ["GHSA-6757-jp84-gxfx"]}, "has only the fields"),
        ({"analyses": [{**PYYAML, "reviewer": "someone"}]}, "has only the fields"),
        ({"analyses": [{**PYYAML, "detail": " "}]}, "needs an id, a component, a state"),
        ({"analyses": [{**PYYAML, "state": "exploitable"}]}, "cannot ship in the state"),
        (
            {"analyses": [{**PYYAML, "justification": "unlikely"}]},
            "needs a CycloneDX justification",
        ),
        ({"analyses": [{**TIME, "justification": "code_not_present"}]}, "only not_affected takes"),
    ],
)
def test_an_analysis_that_cannot_ship_is_refused(
    tmp_path: Path,
    osv: partial[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    document: object,
    refusal: str,
) -> None:
    """A malformed analysis, or one that admits an exploitable release, stops the release."""
    assert _run(tmp_path, osv, [_sbom()], document) == 1
    assert refusal in capsys.readouterr().err


@pytest.mark.parametrize(
    ("sbom", "refusal"),
    [
        ([], "must be a CycloneDX JSON document"),
        ({**_sbom(), "serialNumber": None}, "needs a serial number"),
        ({**_sbom(), "serialNumber": "urn:uuid:1"}, "needs a serial number"),
        ({**_sbom(), "version": True}, "needs a serial number"),
        ({**_sbom(), "components": None}, "needs a serial number"),
        (_sbom("numpy"), "component must be an object"),
        (_sbom({"type": "library", "name": "bare", "bom-ref": "r"}), "'bare' needs a reference"),
        (_sbom(_component("pkg:pypi/numpy")), "'numpy' needs a reference and a versioned purl"),
        (_sbom({**_component("pkg:pypi/numpy@2.5.5"), "bom-ref": 7}), "needs a reference"),
    ],
)
def test_an_sbom_that_hides_a_component_is_refused(
    tmp_path: Path,
    osv: partial[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    sbom: Any,
    refusal: str,
) -> None:
    """No library may drop out of the audit because OSV cannot be asked about it."""
    assert _run(tmp_path, osv, [sbom], {"analyses": []}) == 1
    assert refusal in capsys.readouterr().err


def test_unreadable_inputs_and_times_are_refused(
    tmp_path: Path, osv: partial[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    """A time without a zone, a word for a time and a missing file each stop the release."""
    assert _run(tmp_path, osv, [_sbom()], {"analyses": []}, "2026-12-22T03:00:00") == 1
    assert "has no time zone" in capsys.readouterr().err
    assert _run(tmp_path, osv, [_sbom()], {"analyses": []}, "today") == 1
    assert "Invalid isoformat string" in capsys.readouterr().err
    arguments = ["--version", "4.4.0", "--timestamp", "2026-12-22T03:00:00Z"]
    arguments += ["--sbom", str(tmp_path / "absent.json"), "--evidence", str(tmp_path / "osv")]
    arguments += ["--analyses", str(ROOT / "security/vex_analyses.json")]
    assert main([*arguments, "--output", str(tmp_path / "vex.json")], osv) == 1
    assert "cannot read absent.json" in capsys.readouterr().err


def test_the_repository_inputs_are_usable() -> None:
    """The reviewed analyses of the repository can be read, and its SBOM shape is understood."""
    analyses = json.loads((ROOT / "security/vex_analyses.json").read_text("utf-8"))
    assert isinstance(read_analyses(analyses), list)
    link, components = read_components(_sbom(_component("pkg:golang/std@1.27.5#net/http")))
    assert link == f"urn:cdx:{SERIAL}/1"
    assert [(item.package, item.version) for item in components] == [("pkg:golang/std", "1.27.5")]
