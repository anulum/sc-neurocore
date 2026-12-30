# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Function-domain benchmark CLI and measurement refusals
"""Execute the real benchmark and reject invalid or inconsistent evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil
import pytest

from benchmarks import bench_function_call_domains as bench
from tests.studio_linked_installation import REPOSITORY, linked_installation
from tools.host_limits import time_limit

PROGRAM = "benchmarks/bench_function_call_domains.py"
CONTEXT = "benchmarks/_benchmark_context.py"
#: The module that collects the contracts, below the package.
COLLECTOR = "compiler/function_call_domains.py"
#: The shortest measurement.
ONCE = ("--calls", "1", "--repeats", "1")


def _repository(root: Path, *real_files: str) -> Path:
    """Lay out a repository with the program and the package. The named files of the package are copies."""
    repository = root / "repository"
    linked_installation(repository, real_files=real_files)
    (repository / "benchmarks").mkdir()
    for name in (PROGRAM, CONTEXT):
        shutil.copyfile(REPOSITORY / name, repository / name)
    return repository


def _change(source: Path, written: str, instead: str) -> None:
    """Replace a passage that stands in a copied source once."""
    text = source.read_text(encoding="utf-8")
    assert text.count(written) == 1
    source.write_text(text.replace(written, instead), encoding="utf-8")


def _command(repository: Path, *options: str) -> list[str]:
    """Return the command that starts the program of a repository."""
    return [sys.executable, "-B", str(repository / PROGRAM), *options]


def _start(repository: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """Start the program of a repository and wait for its end."""
    return subprocess.run(
        _command(repository, *options),
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )


def _expect_error(run: subprocess.CompletedProcess[str], error: str) -> None:
    """Check that a run printed no measurement and ended with an error."""
    assert (run.returncode, run.stdout) == (1, "")
    assert run.stderr.endswith(f"{error}\n")


def test_real_cli_measures_every_case_with_source_and_cache_scope(tmp_path: Path) -> None:
    """The parent launches real workers and writes complete, reproducible contracts.

    Parameters
    ----------
    tmp_path : Path
        Output directory for this short run.
    """
    output = tmp_path / "domains.json"
    assert bench.main(["--calls", "2", "--repeats", "2", "--output", str(output)]) == 0
    data = json.loads(output.read_text())
    assert data["schema_version"] == "sc-neurocore.function-call-domain-benchmark.v1"
    assert data["production_speed_claimed"] is False
    assert data["source_unchanged_during_capture"] is True
    assert set(data["cases"]) == set(bench.CASES)
    assert len(data["source_head_at_capture"]) == 40
    assert set(data["source_sha256"]) == set(bench.SOURCE_PATHS)
    for path, digest in data["source_sha256"].items():
        assert hashlib.sha256((bench.ROOT / path).read_bytes()).hexdigest() == digest
    assert data["measurement_context"]["cpu_model"]
    assert data["measurement_context"]["production_rerun_requirement"]
    for name, result in data["cases"].items():
        assert result["first_call_ns"] > 0
        assert len(result["cached_ns_per_call"]) == 2
        assert min(result["cached_ns_per_call"]) > 0
        assert result["all_repeats_equal"] is True
        contracts = result["contracts"]
        expected = bench.measure_case(name, 1, 1)
        assert contracts == expected["contracts"]
        assert result["contract_sha256"] == expected["contract_sha256"]
        assert all(call["accuracy"]["codes_evaluated"] > 0 for call in contracts)
    paired = data["cases"]["paired_exponentials"]["contracts"]
    assert [call["accuracy"]["codes_evaluated"] for call in paired] == [256, 64]
    events = data["cases"]["exponential_euler_events"]["contracts"]
    assert any(call["implicit"] and call["function"] == "exprel" for call in events)


@pytest.mark.parametrize(("calls", "repeats"), [(0, 1), (1, 0), (-1, 1), (1, -1)])
def test_nonpositive_counts_do_not_produce_evidence(calls: int, repeats: int) -> None:
    """Both worker and parent reject empty measurement runs.

    Parameters
    ----------
    calls, repeats : int
        One invalid count and one positive count.
    """
    with pytest.raises(ValueError, match="must be positive"):
        bench.measure_case(bench.CASES[0], calls, repeats)
    with pytest.raises(ValueError, match="must be positive"):
        bench.build_payload(calls, repeats)


def test_worker_cli_and_unknown_model(capsys: pytest.CaptureFixture[str]) -> None:
    """Worker output is parseable JSON; unknown cases cannot silently fall back.

    Parameters
    ----------
    capsys : CaptureFixture
        Captures the actual worker protocol output.
    """
    assert (
        bench.main(["--measure-case", "paired_exponentials", "--calls", "1", "--repeats", "1"]) == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert data["first_call_ns"] > 0 and len(data["contracts"]) == 2
    with pytest.raises(KeyError):
        bench.measure_case("unknown", 1, 1)
    with pytest.raises(SystemExit) as error:
        bench.main(["--measure-case", "unknown"])
    assert error.value.code == 2


@pytest.mark.parametrize("expression", ["I", "exp(I,None)"], ids=["no call", "a refused call"])
def test_a_model_without_complete_evidence_is_not_timed(tmp_path: Path, expression: str) -> None:
    """A case that has no call, or one that the hardware refuses, ends the worker before the cached runs.

    Parameters
    ----------
    tmp_path : Path
        Folder for the repository of the program.
    expression : str
        What the first case computes in the place of its two exponentials.
    """
    repository = _repository(tmp_path)
    _change(repository / PROGRAM, "exp(I)+exp(I/4)", expression)
    _expect_error(
        _start(repository, "--measure-case", "paired_exponentials", *ONCE),
        "ValueError: benchmark model has no complete call-domain evidence",
    )


def test_a_collector_that_changes_its_answer_is_refused(tmp_path: Path) -> None:
    """A repetition whose contracts differ from the first call gives no timing.

    Parameters
    ----------
    tmp_path : Path
        Folder for the repository of the program.
    """
    repository = _repository(tmp_path, COLLECTOR)
    _change(
        repository / "src/sc_neurocore" / COLLECTOR,
        "    return tuple(calls)\n",
        "    _ANSWERS.append(len(_ANSWERS))\n"
        "    return tuple(calls) if len(_ANSWERS) == 1 else tuple(reversed(calls))\n\n\n"
        "_ANSWERS: list[int] = []\n",
    )
    _expect_error(
        _start(repository, "--measure-case", "paired_exponentials", *ONCE),
        "ValueError: call-domain contracts changed between repetitions",
    )


def test_a_collector_of_another_checkout_is_refused(tmp_path: Path) -> None:
    """A program without a package beside it imports the installed one, whose sources it cannot name.

    Parameters
    ----------
    tmp_path : Path
        Folder for the repository of the program.
    """
    repository = _repository(tmp_path)
    (repository / "src").rename(tmp_path / "elsewhere")
    _expect_error(
        _start(repository, *ONCE, "--output", str(tmp_path / "receipt.json")),
        "RuntimeError: collector import does not belong to this checkout",
    )
    assert not (tmp_path / "receipt.json").exists()


def test_a_source_that_changes_during_the_measurement_gives_no_receipt(tmp_path: Path) -> None:
    """The digests are taken before the first worker starts. A comment that is added after that is enough.

    Parameters
    ----------
    tmp_path : Path
        Folder for the repository of the program.
    """
    repository, receipt = _repository(tmp_path), tmp_path / "receipt.json"
    command = _command(repository, *ONCE, "--output", str(receipt))
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True) as program:
        observed = psutil.Process(program.pid)
        while program.poll() is None and not observed.children():
            time.sleep(0.01)
        with (repository / CONTEXT).open("a", encoding="utf-8") as source:
            source.write("# another comment\n")
        _, errors = program.communicate(timeout=time_limit(600))
    assert program.returncode == 1
    assert errors.endswith("ValueError: measured sources changed during capture\n")
    assert not receipt.exists()


def test_recorded_timings_are_the_figures_published_in_the_guide() -> None:
    """The measured receipt, blocking gate and guide describe the same four cases."""
    path = "benchmarks/results/bench_function_call_domains.json"
    data = json.loads((bench.ROOT / path).read_text())
    guide = (bench.ROOT / "docs/guides/function_call_domains.md").read_text()
    manifest = json.loads((bench.ROOT / "benchmarks/benchmark_regression_gates.json").read_text())
    (gate,) = [entry for entry in manifest["gates"] if entry["artefact"] == path]
    assert data["configuration"] == {"calls": 100, "repeats": 7, "data_width": 8, "fraction": 4}
    assert set(data["reference_dependency_versions"]) == {"numpy", "scipy", "sympy"}
    assert all(data["reference_dependency_versions"].values())
    assert data["production_speed_claimed"] is False
    assert data["source_unchanged_during_capture"] is True
    assert set(data["cases"]) == set(bench.CASES)
    assert gate["source_hashes"] == {p: f"source_sha256.{p}" for p in data["source_sha256"]}
    for name in bench.CASES:
        result = data["cases"][name]
        assert len(result["cached_ns_per_call"]) == 7
        assert result["first_call_ns"] > 0 and min(result["cached_ns_per_call"]) > 0
        assert result["all_repeats_equal"] is True
        assert (
            f"| {result['first_call_ns'] / 1e6:.2f} | {result['cached_median_ns_per_call'] / 1e3:.2f} |"
            in guide
        )
