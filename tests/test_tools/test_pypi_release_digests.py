# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the comparison with the files on PyPI

"""The comparison of built distributions with a simple index, over real HTTP on loopback.

The index is a small server of this process, so the request that the tool sends, with its
path, its accepted form and its User-Agent, is observed rather than assumed.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import http.server
import json
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from tools.host_limits import time_limit
from tools.pypi_release_digests import (
    USER_AGENT,
    built_distributions,
    differing_files,
    main,
    project_of,
    published_digests,
)

ROOT = Path(__file__).resolve().parents[2]
WHEEL = "sc_neurocore_engine-5.0.0-cp314-cp314-manylinux_2_34_x86_64.whl"
ARCHIVE = "sc_neurocore-5.0.0.tar.gz"


class _Index(http.server.ThreadingHTTPServer):
    """Loopback index with one answer for each project."""

    def __init__(self, answers: dict[str, tuple[int, bytes]]) -> None:
        super().__init__(("127.0.0.1", 0), _IndexHandler)
        self.answers = answers
        self.requests: list[tuple[str, str | None, str | None]] = []


class _IndexHandler(http.server.BaseHTTPRequestHandler):
    """Record what the request asks for, then send the answer of its project."""

    server: _Index

    def do_GET(self) -> None:
        """Answer one project query, with 404 for a project that has no answer.

        The status 0 sends the body alone, without anything that HTTP asks for.
        """
        self.server.requests.append(
            (self.path, self.headers.get("Accept"), self.headers.get("User-Agent"))
        )
        status, body = self.server.answers.get(self.path, (404, b""))
        if status == 0:
            self.wfile.write(body)
            return
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the server's request log out of the test output."""


@contextmanager
def index(answers: dict[str, tuple[int, bytes]]) -> Iterator[tuple[str, _Index]]:
    """Serve an index on an ephemeral loopback port.

    Parameters
    ----------
    answers : dict of str to tuple of (int, bytes)
        HTTP status and body for each request path.

    Yields
    ------
    tuple
        The base address of the index and the running server.
    """
    server = _Index(answers)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/simple", server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=time_limit(300))


def listing(files: dict[str, bytes]) -> tuple[int, bytes]:
    """Return the JSON answer of an index that holds the given files."""
    entries = [
        {"filename": name, "hashes": {"sha256": hashlib.sha256(content).hexdigest()}}
        for name, content in files.items()
    ]
    return 200, json.dumps({"meta": {"api-version": "1.4"}, "files": entries}).encode()


@pytest.fixture
def built(tmp_path: Path) -> Path:
    """Give a folder with one engine wheel, one source archive and an unrelated file."""
    (tmp_path / WHEEL).write_bytes(b"engine wheel of this run")
    (tmp_path / ARCHIVE).write_bytes(b"source archive of this run")
    (tmp_path / "SHA256SUMS").write_text("no distribution\n", encoding="utf-8")
    return tmp_path


def test_only_distributions_are_compared_under_their_normalised_project(built: Path) -> None:
    """Wheels and source archives count, and their projects are spelt as the index does."""
    files = built_distributions(built)
    assert [path.name for path in files] == [ARCHIVE, WHEEL]
    assert [project_of(path) for path in files] == ["sc-neurocore", "sc-neurocore-engine"]


def test_the_request_asks_for_json_and_names_the_project() -> None:
    """The query states the form it reads and identifies its sender."""
    with index({"/simple/sc-neurocore/": listing({ARCHIVE: b"x"})}) as (base, server):
        held = published_digests("sc-neurocore", base)
    assert held == {ARCHIVE: hashlib.sha256(b"x").hexdigest()}
    assert server.requests == [
        ("/simple/sc-neurocore/", "application/vnd.pypi.simple.v1+json", USER_AGENT)
    ]


def test_new_and_equal_files_pass(built: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A repeated run with the same bytes passes, and so does a file PyPI does not hold."""
    answers = {"/simple/sc-neurocore/": listing({ARCHIVE: b"source archive of this run"})}
    with index(answers) as (base, _):
        assert main([str(built), "--index", base]) == 0
    captured = capsys.readouterr()
    assert captured.out == "2 built files compared: 1 equal on PyPI, 1 new.\n"
    assert captured.err == ""


def test_a_file_with_other_bytes_is_refused(
    built: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A rebuilt file that differs stops the run and names both digests."""
    answers = {"/simple/sc-neurocore-engine/": listing({WHEEL: b"engine wheel of a former run"})}
    with index(answers) as (base, _):
        assert main([str(built), "--index", base]) == 1
        assert differing_files([built / ARCHIVE], published_digests("sc-neurocore", base)) == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert WHEEL in captured.err and ARCHIVE not in captured.err
    for content in (b"engine wheel of this run", b"engine wheel of a former run"):
        assert hashlib.sha256(content).hexdigest() in captured.err
    assert "Re-run only the failed jobs" in captured.err


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ((503, b""), "HTTP 503"),
        ((301, b""), "HTTP 301"),
        ((0, b"no answer of a web server\r\n"), "no answer of a web server"),
        ((200, b'{"files": [{"filename": "a.whl", "hashes": {}}]}'), "no SHA-256 digest"),
        ((200, b'{"meta": {}}'), "no SHA-256 digest"),
        ((200, b"[]"), "no SHA-256 digest"),
        ((200, b"<html>"), "Expecting value"),
    ],
)
def test_an_index_that_does_not_answer_the_question_stops_the_run(
    built: Path, capsys: pytest.CaptureFixture[str], answer: tuple[int, bytes], reason: str
) -> None:
    """An error, a file without a digest and a text that is no JSON never count as equal.

    Parameters
    ----------
    built : Path
        Folder of built distributions.
    capsys : pytest.CaptureFixture
        Captured standard output and error.
    answer : tuple of (int, bytes)
        HTTP status and body of the index.
    reason : str
        Part of the reported cause.
    """
    with index({"/simple/sc-neurocore/": answer}) as (base, _):
        assert main([str(built), "--index", base]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "were not compared" in captured.err and reason in captured.err


def test_an_unreachable_index_and_an_empty_folder_stop_the_run(
    built: Path, tmp_path_factory: pytest.TempPathFactory, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without an answer or without a file there was no comparison, so the run fails."""
    with index({}) as (base, _):
        closed = base
    assert main([str(built), "--index", closed]) == 1
    assert "were not compared" in capsys.readouterr().err
    assert main([str(tmp_path_factory.mktemp("empty"))]) == 1
    assert "holds no wheel and no source archive" in capsys.readouterr().err


def test_an_address_that_is_no_web_address_is_refused(
    built: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder of this host is never read in place of an index."""
    assert main([str(built), "--index", built.as_uri()]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{built.as_uri()} is no HTTPS or HTTP address." in captured.err


def test_the_script_runs_from_the_command_line(built: Path) -> None:
    """The workflow starts the file itself, so its exit status reaches the step."""
    with index({}) as (base, _):
        completed = subprocess.run(
            [sys.executable, str(ROOT / "tools/pypi_release_digests.py"), built, "--index", base],
            capture_output=True,
            text=True,
            check=False,
            timeout=time_limit(300),
        )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "2 built files compared: 0 equal on PyPI, 2 new.\n"
