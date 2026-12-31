# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the random order of a pytest run

"""Real pytest runs in a random order: what stays together, what a seed repeats, what it finds."""

from __future__ import annotations

from itertools import groupby
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[2]
MODULE = """
class TestFirst:
    def test_a(self): pass
    def test_b(self): pass
    def test_c(self): pass


class TestSecond:
    def test_d(self): pass
    def test_e(self): pass


def test_f(): pass
def test_g(): pass
"""


def _run(folder: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run pytest in a folder with the plugin of this repository and nothing of the outer run."""
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("COV_", "PYTEST_"))}
    environment["PYTHONPATH"] = str(ROOT)
    command = [sys.executable, "-m", "pytest", "-p", "tools.random_test_order", "-c", "/dev/null"]
    return subprocess.run(
        [*command, "--rootdir", str(folder), "-p", "no:cacheprovider", *arguments, str(folder)],
        cwd=folder,
        env=environment,
        capture_output=True,
        text=True,
        timeout=time_limit(300),
        check=False,
    )


def _order(folder: Path, seed: int) -> list[str]:
    """Return the tests in the order in which one run executed them."""
    done = _run(folder, "-v", f"--random-order-seed={seed}")
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"tests in random order: --random-order-seed={seed}" in done.stdout
    return re.findall(r"^(\S+::\S+) PASSED", done.stdout, re.MULTILINE)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """Write three modules with two classes and two functions each."""
    for name in ("one", "two", "three"):
        (tmp_path / f"test_{name}.py").write_text(MODULE, encoding="utf-8")
    return tmp_path


def test_a_seed_repeats_its_order_and_another_seed_gives_another(folder: Path) -> None:
    """Every test runs once, in the order of the seed and not in that of the file."""
    first, again, other = (_order(folder, seed) for seed in (7, 7, 8))
    assert first == again != other
    assert sorted(first) == sorted(other) and len(set(first)) == 21
    assert first != sorted(first)


def test_modules_and_classes_stay_together(folder: Path) -> None:
    """A shared fixture is made once, because its tests follow one another."""
    order = _order(folder, 3)
    modules = [name for name, _ in groupby(test.split("::")[0] for test in order)]
    assert sorted(modules) == ["test_one.py", "test_three.py", "test_two.py"]
    places = [name for name, _ in groupby(test.rpartition("::")[0] for test in order)]
    assert len(places) == len(set(places)) == 9


def test_a_test_that_needs_another_one_first_is_found(tmp_path: Path) -> None:
    """The pair passes in the order of its file and fails for a seed that turns it round."""
    (tmp_path / "test_pair.py").write_text(
        "seen = []\n\n\ndef test_a():\n    seen.append(1)\n\n\ndef test_b():\n    assert seen\n",
        encoding="utf-8",
    )
    outcomes = {_run(tmp_path, f"--random-order-seed={seed}").returncode for seed in range(4)}
    assert outcomes == {0, 1}


def test_a_run_without_a_seed_is_refused(folder: Path) -> None:
    """An order that nobody can repeat is no order to run in."""
    done = _run(folder)
    assert done.returncode == 4
    assert "--random-order-seed" in done.stderr
