# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — cli serve tests

"""Exercise cli serve behaviour through the public CLI."""

from __future__ import annotations

import json
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import nir
import numpy as np
import pytest

from tests import nir_file_support as files
from tests.cli_test_support import run_cli

from tools.host_limits import time_limit


def _command(model: Path, port: int) -> list[str]:
    """Return the command line that serves a file."""
    command = [sys.executable, "-u", "-m", "sc_neurocore.cli", "serve", str(model)]
    return [*command, "--port", str(port), "--dt", "1.0"]


#: The command in a process that hears Ctrl-C also where its parent was told to ignore it.
_HEARS_CTRL_C = """
import signal
import sys

from sc_neurocore.cli import main

signal.signal(signal.SIGINT, signal.default_int_handler)
raise SystemExit(main(sys.argv[1:]))
"""


def _write_product(model: Path) -> Path:
    """Write a network that multiplies two inputs by a matrix."""
    nodes = {
        "input": nir.Input(input_type={"input": np.array([2])}),
        "weights": nir.Linear(weight=np.array([[0.5, 0.25], [2.0, -1.0]])),
        "output": nir.Output(output_type={"output": np.array([2])}),
    }
    edges = [("input", "weights"), ("weights", "output")]
    nir.write(model, nir.NIRGraph(nodes=nodes, edges=edges))
    return model


def _free_port() -> int:
    """Return a port of this host that no program holds."""
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port: int = probe.getsockname()[1]
    return port


def _wait_for(port: int, server: subprocess.Popen[str]) -> None:
    """Return as soon as the server answers, or fail with its exit code."""
    deadline = time.monotonic() + time_limit(120)
    while time.monotonic() < deadline and server.poll() is None:
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=time_limit(30)):
                return
        except URLError:
            time.sleep(0.1)
    pytest.fail(f"the server did not answer, exit code {server.poll()}")


def _step(port: int, values: list[float]) -> dict[str, Any]:
    """Advance the served network by one step and return what it answers."""
    body = json.dumps({"inputs": {"input": values}}).encode()
    with urlopen(
        Request(f"http://127.0.0.1:{port}/step", data=body), timeout=time_limit(60)
    ) as answer:
        result: dict[str, Any] = json.load(answer)
    return result


class TestServeCommand:
    """Tests for ``sc-neurocore serve`` input and server wiring."""

    def test_serve_without_model_arg_returns_1(self, capsys: pytest.CaptureFixture[str]) -> None:
        """`sc-neurocore serve` with no model argument prints usage and exits 1."""
        rc = run_cli("serve")
        assert rc == 1
        out = capsys.readouterr().out
        assert "serve requires a model file" in out

    def test_serve_rejects_non_nir_extension(self, capsys: pytest.CaptureFixture[str]) -> None:
        """`.pt` and other extensions are not yet supported by serve; exit 1."""
        rc = run_cli("serve", "model.pt")
        assert rc == 1
        assert "supports .nir files only" in capsys.readouterr().out

    def test_serve_answers_with_the_network_of_the_file(self, tmp_path: Path) -> None:
        """The command keeps running and multiplies by the weights that the file holds."""
        model = _write_product(tmp_path / "model.nir")
        port = _free_port()
        with subprocess.Popen(_command(model, port), stdout=subprocess.PIPE, text=True) as server:
            try:
                _wait_for(port, server)
                answer = _step(port, [4.0, 8.0])
            finally:
                server.terminate()
            out, _ = server.communicate(timeout=time_limit(60))
        assert answer == {"outputs": {"output": [4.0, 0.0]}, "timestep": 1}
        assert "Loaded NIR graph with 3 nodes" in out

    def test_serve_refuses_a_graph_with_values_of_another_file(self, tmp_path: Path) -> None:
        """The process ends by itself; a server that took the file would run on."""
        model = files.changed_graph(tmp_path / "model.nir", files.external_link)
        ended = subprocess.run(
            _command(model, 0), capture_output=True, text=True, timeout=time_limit(120), check=False
        )
        assert ended.returncode == 1
        assert "'/node/nodes/w' in this NIR file holds the link 'weight'" in ended.stderr
        assert "Loaded" not in ended.stdout

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows sends Ctrl-C to a whole console")
    def test_ctrl_c_ends_the_server_with_zero(self, tmp_path: Path) -> None:
        """The user reads that the server stopped and no traceback, and the port is free again."""
        model = _write_product(tmp_path / "model.nir")
        port = _free_port()
        command = [sys.executable, "-P", "-u", "-c", _HEARS_CTRL_C, "serve", str(model)]
        with subprocess.Popen(
            [*command, "--port", str(port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as server:
            try:
                _wait_for(port, server)
                server.send_signal(signal.SIGINT)
                out, err = server.communicate(timeout=time_limit(60))
            finally:
                server.kill()
        assert server.returncode == 0, err
        assert out.endswith("GET /health\nServer stopped\n")
        assert "Traceback" not in err
        with socket.create_server(("127.0.0.1", port)):
            pass
