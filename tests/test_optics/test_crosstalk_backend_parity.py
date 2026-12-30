# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine and Python agree on waveguide crosstalk

"""The installed engine gives the crosstalk that Python works out on a host without the engine."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.optics.photonic_emitter import CrosstalkModel
from tests.crosstalk_without_the_engine import answers_without_the_engine
from tests.engine_requirement import require_engine
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter
from tools.host_limits import time_limit

#: Banks by waveguides, gap, length, wavelength, core index and cladding index: the usual one, one
#: whose gap leaves nothing measurable of the light, touching waveguides, a single pair, no pair,
#: and a low-contrast guide at another wavelength.
BANKS: list[list[Any]] = [
    [6, 250.0, 12.0, 1550.0, 3.48, 1.45],
    [4, 3000.0, 10.0, 1550.0, 3.48, 1.45],
    [5, 0.0, 7.0, 1550.0, 3.48, 1.45],
    [2, 2e-306, 0.5, 1550.0, 1e308, 1.45],
    [3, 5e307, 0.5, 1550.0, 1e-307, 5e-308],
    [3, 0.02, 0.0005, 0.5, 3.48, 1.45],
    [2, 200.0, 0.0, 1550.0, 3.48, 1.45],
    [1, 200.0, 10.0, 1550.0, 3.48, 1.45],
    [7, 400.0, 30.0, 1310.0, 1.9, 1.45],
    [sys.maxsize + 3, 200.0, 200.0, 1550.0, 3.48, 1.45],
    [2, 100.0, 55.88, 1550.0, 3.48, 1.45],
    [3, 100.0, 55.88, 1550.0, 3.48, 1.45],
    [3, 10000.0, 0.5, 1550.0, math.nextafter(1.45, math.inf), 1.45],
    [3, 10000.0, 0.5, 1550.0, 1.45000001, 1.45],
    [3, 10000.0, 0.5, 1550.0, 1.450001, 1.45],
]
#: Four pairs with a gap and a length each, at the default and at another wavelength and guide.
PAIRS: list[list[Any]] = [
    [
        [[0, 1], [1, 2], [0, 2], [3, 4]],
        [200.0, 300.0, 500.0, 150.0],
        [10.0, 15.0, 20.0, 5.0],
        *guide,
    ]
    for guide in (
        (1550.0, 3.48, 1.45),
        (1310.0, 1.9, 1.45),
        (1550.0, math.nextafter(1.45, math.inf), 1.45),
        (1550.0, 1.45000001, 1.45),
        (1550.0, 1.450001, 1.45),
    )
]


def _assert_agree(native: dict[str, Any], python: dict[str, Any]) -> None:
    """Require the same answer from both sides, apart from the name of the backend.

    Parameters
    ----------
    native : dict[str, Any]
        Answer of the engine.
    python : dict[str, Any]
        Answer of the host without the engine.
    """
    assert (native.pop("backend"), python.pop("backend")) == ("rust", "python")
    assert native.keys() == python.keys()
    for name, value in python.items():
        # The two mathematical libraries may round a sine or a logarithm differently.
        assert native[name] == pytest.approx(value, rel=1e-9, abs=1e-12), name


@pytest.mark.parametrize("without_engine", [False, True])
def test_optics_benchmark_reports_only_measured_backends(
    tmp_path: Path, without_engine: bool
) -> None:
    """Run the benchmark with the host packages and in an interpreter without the engine.

    Parameters
    ----------
    tmp_path : Path
        Private directory for the executable copy and the timings it writes.
    without_engine : bool
        Whether to exclude the engine distribution from the interpreter.
    """
    python = Path(sys.executable)
    if without_engine:
        python = reduced_interpreter(tmp_path / "python", withheld=["sc-neurocore-engine"])
    benchmark = Path(__file__).resolve().parents[2] / "benchmarks" / "bench_optics.py"
    script = shutil.copy(benchmark, tmp_path)
    run = subprocess.run(
        [str(python), "-B", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(benchmark.parents[1] / "src")},
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
        check=True,
    )
    output = (tmp_path / "results" / "bench_optics.json").read_bytes()
    assert output.endswith(b"}\n") and b"\r" not in output
    report = json.loads(output)
    assert report["analyze_bank_python"]["calls_per_s"] > 0
    assert report["analyze_pairs_python"]["wall_ms_best_of_5"] > 0
    assert report["fdtd2d_200x100_500steps"]["field_energy"] > 0
    native = (
        not without_engine and CrosstalkModel().analyze_bank(100, 200.0, 10.0)["backend"] == "rust"
    )
    for method in ("analyze_bank", "analyze_pairs"):
        assert (f"{method}_rust" in report) is native
        assert (f"{method}_speedup" in report) is native
        assert (f"{method} rust" in run.stdout) is native
        assert (f"{method} speedup" in run.stdout) is native


def test_explicit_native_requests_fail_without_disabling_python(tmp_path: Path) -> None:
    """Retain the same isolation result after each unavailable native call.

    Parameters
    ----------
    tmp_path : Path
        Private folder for an interpreter without the engine.
    """
    python = reduced_interpreter(tmp_path / "plain", withheld=["sc-neurocore-engine"])
    answer = run_in_reduced_interpreter(
        python,
        """
import json
from sc_neurocore.optics import photonic_emitter as optics
model = optics.CrosstalkModel()
bank = model.analyze_bank(2, 200.0, 200.0)
for analyzer, args in (
    (optics.py_ph_analyze_crosstalk_bank, (2, 200.0, 200.0)),
    (optics.py_ph_analyze_crosstalk_pairs, ([0], [1], [200.0], [200.0])),
):
    try:
        analyzer(*args)
    except ImportError as exc:
        assert "Rust photonic crosstalk" in str(exc)
    else:
        raise AssertionError("the native call succeeded without the engine")
    assert model.analyze_bank(2, 200.0, 200.0) == bank
print(json.dumps(bank))
""",
    )
    assert answer["backend"] == "python"
    assert answer["crosstalk_safe"]
    assert answer["worst_isolation_db"] == pytest.approx(32.823153424825705)


class TestBackendParity:
    """Both sides solve the same coupled-mode equations, so their answers agree."""

    def test_analyze_bank_rust_matches_python(self, tmp_path: Path) -> None:
        """Every number of a bank is the same from the engine and from Python.

        Parameters
        ----------
        tmp_path : Path
            Folder of the test, for an interpreter in which the engine is not installed.
        """
        require_engine()
        calls = [("analyze_bank", bank) for bank in BANKS]
        for bank, python in zip(
            BANKS, answers_without_the_engine(tmp_path / "plain", *calls), strict=True
        ):
            _assert_agree(CrosstalkModel().analyze_bank(*bank), python)

    def test_analyze_pairs_rust_matches_python(self, tmp_path: Path) -> None:
        """Every number of a list of pairs is the same from the engine and from Python.

        Parameters
        ----------
        tmp_path : Path
            Folder of the test, for an interpreter in which the engine is not installed.
        """
        require_engine()
        calls = [("analyze_pairs", pairs) for pairs in PAIRS]
        for pairs, python in zip(
            PAIRS, answers_without_the_engine(tmp_path / "plain", *calls), strict=True
        ):
            _assert_agree(CrosstalkModel().analyze_pairs(*pairs), python)
