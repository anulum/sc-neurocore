# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One host CPU model rule for dispatch, conversion and Studio

"""Hold dispatch, the dense IF comparison and Studio's contribution to one host CPU model rule.

The ``model name`` line of ``/proc/cpuinfo``, else :func:`platform.processor`, else ``"unknown"``;
an unreadable or undecodable file falls back the same way. The dense IF comparison used to raise
``StopIteration`` on a host without a ``model name`` line, and reading the rule must not pull the
acceleration package into the conversion module.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore import _host_identity
from sc_neurocore.conversion import if_benchmark_order
from tests.studio_linked_installation import linked_installation, run_in_installation
from tools.host_limits import time_limit

#: The answer of a host whose CPU description names no model.
_PLATFORM = platform.processor() or "unknown"
#: Ask the three readers of the rule; the comparison record is the argument.
_READERS = """
import json, os, sys
from sc_neurocore.accel import backend_selection
from sc_neurocore.conversion import if_benchmark_order
from sc_neurocore.studio import benchmark_contribution
os.environ["SC_NEUROCORE_IF_BENCHMARK"] = sys.argv[1]
try:
    comparison = list(if_benchmark_order.measured_order())
except RuntimeError as error:
    comparison = str(error)
print(json.dumps({
    "dispatch": backend_selection.current_cpu(),
    "studio": benchmark_contribution.safe_environment()["cpu"],
    "comparison": comparison,
}))
"""


def _cpuinfo(tmp_path: Path, text: str | bytes) -> Path:
    """Write a CPU description in the form of ``/proc/cpuinfo`` and return its path."""
    path = tmp_path / "cpuinfo"
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def test_the_model_name_line_names_the_cpu(tmp_path: Path) -> None:
    """The first ``model name`` value, stripped, is the model."""
    info = "processor\t: 0\nmodel name\t: AMD EPYC 7302 16-Core Processor\nmodel name\t: other\n"
    assert _host_identity.cpu_model(_cpuinfo(tmp_path, info)) == "AMD EPYC 7302 16-Core Processor"


@pytest.mark.parametrize(
    "text",
    [
        "processor\t: 0\nvendor_id\t: GenuineIntel\n",
        "model name\n",
        "model name\t:   \n",
        b"\xff\xfe",
    ],
    ids=["no-model-line", "no-colon", "empty-value", "not-utf8"],
)
def test_a_missing_or_unusable_model_line_falls_back_to_the_platform(
    tmp_path: Path, text: str | bytes
) -> None:
    """No line, a line without a value, or undecodable bytes give ``platform.processor``."""
    assert _host_identity.cpu_model(_cpuinfo(tmp_path, text)) == _PLATFORM


def test_a_bad_byte_elsewhere_keeps_the_model_line(tmp_path: Path) -> None:
    """One undecodable byte in another line does not cost the model name."""
    info = b"processor\t: 0\nflags\t: \xff\xfe\nmodel name\t: Ampere Altra\n"
    assert _host_identity.cpu_model(_cpuinfo(tmp_path, info)) == "Ampere Altra"


def test_a_file_that_vanishes_after_a_bad_read_falls_back(tmp_path: Path) -> None:
    """If the byte-level reread fails, the platform answers, as for an unreadable file.

    The description is a named pipe. It gives its undecodable line to the first reader and is gone for the second.
    """
    path = tmp_path / "cpuinfo"
    os.mkfifo(path)

    def serve_once() -> None:
        with path.open("wb") as writer:
            path.unlink()
            writer.write(b"model name\t: \xff\n")

    server = threading.Thread(target=serve_once, daemon=True)
    server.start()
    assert _host_identity.cpu_model(path) == _PLATFORM
    server.join(time_limit(60))
    assert not server.is_alive()
    assert not path.exists()


def test_an_absent_file_and_an_empty_platform_give_unknown(tmp_path: Path) -> None:
    """With nothing to read anywhere, the model is ``"unknown"``.

    Python asks ``uname`` for the processor, and a process whose search path is empty does not find it.
    """
    probe = (
        "import json, pathlib, platform, sys\n"
        "from sc_neurocore import _host_identity\n"
        "answer = _host_identity.cpu_model(pathlib.Path(sys.argv[1]))\n"
        "print(json.dumps([platform.processor(), answer]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe, str(tmp_path / "absent")],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PATH": str(tmp_path)},
        timeout=time_limit(120),
    )
    assert json.loads(result.stdout) == ["", "unknown"]


def _ask_readers(root: Path, description: str, measured_on: str) -> dict[str, Any]:
    """Ask the three readers on a host with this CPU description, for a record of another host."""
    source = linked_installation(root / "installation", real_files=["_host_identity.py"])
    module = source / "sc_neurocore/_host_identity.py"
    text = module.read_text(encoding="utf-8")
    assert text.count('Path("/proc/cpuinfo")') == 1
    cpuinfo = _cpuinfo(root, description)
    module.write_text(text.replace('"/proc/cpuinfo"', repr(str(cpuinfo))), encoding="utf-8")
    record = {
        "schema_version": "sc-neurocore.dense-if-comparison.v1",
        "kernel": "dense-if-f64-sequential-v1",
        "meta": {"cpu": measured_on},
    }
    comparison = root / "comparison.json"
    comparison.write_text(json.dumps(record), encoding="utf-8")
    return run_in_installation(source, _READERS, str(comparison))


def test_dispatch_studio_and_conversion_read_the_same_rule(tmp_path: Path) -> None:
    """One CPU description decides what all three report.

    The comparison accepts the record as its own host's, and only then refuses it for the figures that it lacks.
    """
    answer = _ask_readers(tmp_path, "model name\t: one-rule-cpu\n", "one-rule-cpu")
    assert answer["dispatch"] == "one-rule-cpu"
    assert answer["studio"] == "one-rule-cpu"
    assert isinstance(answer["comparison"], str), answer


@pytest.mark.parametrize(
    "description",
    ["model name\t: one-rule-cpu\n", "processor\t: 0\n"],
    ids=["another-model", "no-model-line"],
)
def test_the_dense_if_comparison_uses_the_static_order_on_another_host(
    tmp_path: Path, description: str
) -> None:
    """A host whose model differs, including one with no ``model name`` line, keeps the static order."""
    answer = _ask_readers(tmp_path, description, "the measuring host")
    assert answer["comparison"] == list(if_benchmark_order.STATIC_ORDER)


def test_reading_the_rule_does_not_import_the_acceleration_package() -> None:
    """The dense IF comparison promises no native runtime import; the rule keeps that true."""
    probe = (
        "import sys\n"
        "import sc_neurocore.conversion.if_benchmark_order\n"
        "print('sc_neurocore.accel' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(120),
    )
    assert result.stdout.strip() == "False"
