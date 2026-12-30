# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Retained benchmark repetition contracts

"""Exercise repetition retention through the maintained Python MAT dispatcher."""

from collections.abc import Mapping

import os
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from benchmarks._repeated_measurements import compare_trajectories
from benchmarks._repeated_measurements import measure_repetitions, summarize_repetitions
from sc_neurocore.accel.mat import simulate_mat
from tests.benchmark_program import BenchmarkHost, benchmark_host
from tests.benchmark_program_five_lanes import measure_five_lanes

#: A short measurement with a repetition in the middle.
SHORT = ("--steps", "64", "--repeats", "3")


def test_all_repetitions_preserve_complete_mat_trajectories() -> None:
    """Keep all five full trajectories and events beside their measured samples."""
    currents = np.full(128, 0.7, dtype=np.float64)
    original = currents.copy()
    samples, results = measure_repetitions(simulate_mat, currents, backend="python", repeats=5)
    control = simulate_mat(currents, backend="python")
    assert len(samples) == len(results) == 5
    assert all(sample > 0 for sample in samples)
    for result in results:
        for key in ("voltages", "theta1", "theta2", "refractory", "events"):
            np.testing.assert_array_equal(result[key], control[key])
        for key in ("v_final", "theta1_final", "theta2_final", "refractory_final"):
            assert result[key] == control[key]
    np.testing.assert_array_equal(currents, original)


def test_runtime_owned_arrays_cannot_rewrite_retained_repetitions() -> None:
    """Preserve measured trajectories after the dispatcher owner changes its arrays."""
    returned: list[Mapping[str, object]] = []

    def recording_dispatcher(
        currents: npt.NDArray[np.float64], *, backend: str
    ) -> Mapping[str, object]:
        """Retain the actual MAT result so its owner can later change its arrays."""
        result = simulate_mat(currents, backend=backend)
        returned.append(result)
        return result

    currents = np.full(64, 0.7, dtype=np.float64)
    samples, results = measure_repetitions(
        recording_dispatcher, currents, backend="python", repeats=5
    )
    assert len(returned) == 6
    assert len(samples) == len(results) == 5
    control = simulate_mat(currents, backend="python")
    for raw in returned:
        for value in raw.values():
            if isinstance(value, np.ndarray):
                value.fill(0)
    for result in results:
        assert all(result is not raw for raw in returned)
        for key in ("voltages", "theta1", "theta2", "refractory", "events"):
            np.testing.assert_array_equal(result[key], control[key])
            for raw in returned:
                assert not np.shares_memory(result[key], raw[key])


@pytest.mark.parametrize("repeats", [0, -1])
def test_nonpositive_repetitions_refuse_before_dispatch(repeats: int) -> None:
    """Refuse an invalid count before an independently invalid current can run."""
    with pytest.raises(ValueError, match="^repeats must be positive$"):
        measure_repetitions(simulate_mat, np.array([np.nan]), backend="python", repeats=repeats)


def test_dispatcher_error_is_not_replaced_by_success() -> None:
    """Propagate a real dispatcher refusal rather than returning timing evidence."""
    with pytest.raises(ValueError, match="unknown MAT backend"):
        measure_repetitions(
            simulate_mat, np.full(64, 0.7), backend="unavailable-runtime", repeats=5
        )


@pytest.mark.parametrize(
    "kernel", ["mat", "sc_resetting_mat", "non_resetting_lif", "sc_non_resetting_adaptive_lif"]
)
def test_a_program_retains_every_repetition_of_every_runtime(tmp_path: Path, kernel: str) -> None:
    """Every sample stands beside the verdict on its own trajectory."""
    run = measure_five_lanes(benchmark_host(tmp_path, kernel), *SHORT)
    if run is None:
        return
    assert (run.returncode, run.errors) == (0, "")
    payload = run.written()
    assert "host" not in payload
    assert payload["platform"] and payload["python"]
    assert payload["steps"] == 64
    assert payload["repeats"] == 3
    assert payload["production_speed_claim"] is False
    assert payload["evidence_class"] == "local_regression_non_isolated"
    assert set(payload["backend_summary"]) == {"python", "rust", "julia", "go", "mojo"}
    for row in payload["backend_summary"].values():
        assert len(row["repetitions"]) == len(row["samples_ns"]) == 3
        assert row["trace_matches_python"]
        assert row["event_vector_matches_python"]
        assert row["parity_max_abs_diff"] == max(
            check["parity_max_abs_diff"] for check in row["repetitions"]
        )
        for sample, check in zip(row["samples_ns"], row["repetitions"], strict=True):
            assert sample > 0
            assert check["samples_ns"] == [sample]
            assert check["median_ns_per_step"] == sample / 64
            assert check["trace_matches_python"]
            assert check["event_vector_matches_python"]
            assert len(check["trace_sha256"]) == 64
            assert np.isfinite(check["final_state"]).all()
        assert row["trace_sha256"] == row["repetitions"][-1]["trace_sha256"]
        assert row["final_state"] == row["repetitions"][-1]["final_state"]
    versions = payload["tool_versions"]
    for tool in ("rustc", "go", "go_cli", "julia", "julia_cli", "mojo"):
        assert versions[tool] and versions[tool] != "unavailable"
        assert not versions[tool].startswith("exit ")
    assert versions["go"].startswith("go1.")
    assert versions["julia"].startswith("julia version ")
    context = payload["measurement_context"]
    assert "host" not in context
    assert context["architecture"]
    assert context["cpu_model"]
    assert context["logical_cpu_count"] == os.cpu_count()
    assert context["python_version"]
    assert context["numpy_version"] == np.__version__
    if hasattr(os, "sysconf"):
        assert context["ram_bytes"] == os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    assert "load_average_before" in context
    assert "load_average_after" in context
    for path in ("benchmarks/_repeated_measurements.py", "benchmarks/_benchmark_context.py"):
        assert len(payload["source_hashes"][path]) == 64


#: What the Go lane does on its third call, and the end of the program that follows from it. The first call warms the lane
#: up, the third is therefore the second measured repetition.
FAULTS = {
    "state": ("theta1Trace[0] = 1.0e12", 3, "MAT* parity failed; evidence was not written\n", ""),
    "event": ("events[0] = 1 - events[0]", 3, "MAT* parity failed; evidence was not written\n", ""),
    "nan": (
        "theta1Trace[0] = C.double(math.NaN())",
        1,
        "",
        "FloatingPointError: MAT backend returned malformed theta1\n",
    ),
}


def _counted(host: BenchmarkHost, call: int, fault: str) -> None:
    """Build the Go library of a host with a fault in one of its calls."""
    last = "\t*(*C.double)(vFinalPtr) = C.double(state.V)\n"
    faulty = f"\tif calls++; calls == {call} {{\n\t\t{fault}\n\t}}\n{last}"
    used = '"math"\n\t"unsafe"' if "math." in fault else '"unsafe"'
    with (
        host.other_source("go", '"unsafe"', used),
        host.other_source("go", "func main() {}", "var calls int\n\nfunc main() {}"),
        host.other_source("go", last, faulty),
    ):
        host.build_library("go")


@pytest.mark.parametrize("fault", FAULTS)
def test_a_bad_middle_repetition_gives_no_record(tmp_path: Path, fault: str) -> None:
    """One wrong trajectory between two right ones ends the program, whatever the last one says."""
    passage, code, output, errors = FAULTS[fault]
    host = benchmark_host(tmp_path, "mat")
    _counted(host, 3, passage)
    run = measure_five_lanes(host, *SHORT)
    if run is not None:
        assert (run.returncode, run.output, run.report) == (code, output, None)
        assert run.errors.endswith(errors)


def test_the_call_that_warms_a_lane_up_is_not_judged(tmp_path: Path) -> None:
    """The same fault in the first call is no part of the measurement, and the record is written."""
    host = benchmark_host(tmp_path, "mat")
    _counted(host, 1, FAULTS["state"][0])
    run = measure_five_lanes(host, *SHORT)
    if run is not None:
        assert (run.returncode, run.errors) == (0, "")
        row = run.written()["backend_summary"]["go"]
        assert [check["trace_matches_python"] for check in row["repetitions"]] == [True] * 3


def test_a_trajectory_of_another_length_does_not_match() -> None:
    """A result that ends one step early differs, although each of its numbers is right."""
    longer, shorter = (simulate_mat(np.full(steps, 0.7), backend="python") for steps in (64, 63))
    states = ("voltages", "theta1", "theta2", "refractory")
    assert compare_trajectories(longer, longer, states, 0.0) == (0.0, True, True)
    assert compare_trajectories(shorter, longer, states, 1.0) == (float("inf"), False, False)


@pytest.mark.parametrize("remove_sample", [False, True])
def test_summary_refuses_missing_trajectory_evidence(remove_sample: bool) -> None:
    """Refuse empty or unequal evidence produced from real retained MAT runs."""
    samples, results = measure_repetitions(
        simulate_mat, np.full(64, 0.7), backend="python", repeats=3
    )
    if remove_sample:
        samples.pop()
    else:
        samples.clear()
        results.clear()
    with pytest.raises(ValueError, match="each timed repetition requires one retained trajectory"):
        summarize_repetitions(
            samples,
            results,
            lambda _samples, _result: pytest.fail("invalid evidence reached model comparison"),
        )
