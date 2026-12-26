# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The demonstration of the experimental modules

"""Run the demonstration of the experimental modules as a user does."""

import hashlib
import re
import subprocess
import sys

import pytest

from sc_neurocore.experiments.experimental_horizons_demo import run_horizons_demo
from tools.host_limits import time_limit


def test_the_demo_prints_what_each_module_returns(capsys: pytest.CaptureFixture[str]) -> None:
    """The stored bits come back, and the commitment is the digest of the stream it is made for.

    The commitment and the challenge it asks for are recomputed here from the stream: no nonce, then
    the element type and the shape with their length, then the entries.
    """
    run_horizons_demo()
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    layout = bytes(8) + (7).to_bytes(8, "big") + b"|u1(4,)" + bytes([1, 1, 0, 1])
    digest = hashlib.sha256(layout).hexdigest()
    assert "Decoded Bits: [1 0 0 1 1 1]" in lines
    assert f"Commitment: {digest[:16]}..." in lines
    assert f"Challenge Index: {int(digest[:8], 16) % 10}" in lines
    assert lines[-1] == "Verification: True"


def test_the_program_runs_the_demonstration() -> None:
    """Started as a module, it prints the same parts in their order."""
    done = subprocess.run(
        [sys.executable, "-m", "sc_neurocore.experiments.experimental_horizons_demo"],
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(60.0),
    )
    numbered = re.findall(r"^\[(\d)\] Testing ", done.stdout, flags=re.MULTILINE)
    assert numbered == ["1", "2", "3", "4"]
