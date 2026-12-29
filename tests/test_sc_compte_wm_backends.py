# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the runtimes of the Compte working-memory network

"""Public dispatch, failure, and consolidated custody tests for the SC network."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import FrameType
from typing import cast

import numpy as np
import pytest

from sc_neurocore.network import (
    SCCompteWMBackend,
    SCCompteWMBackendUnavailable,
    SCCompteWMNetworkSpec,
    SCCompteWMStimulus,
    run_sc_compte_wm_network,
    sc_compte_wm_backend_status,
)
from tests.benchmark_history_support import assert_committed_source_hashes
from tests.sc_compte_wm_cases import REFUSED_RUNS
from tests.toolchain_support import require_executable
from tools.host_limits import time_limit

REPOSITORY = Path(__file__).resolve().parents[1]
BACKENDS: tuple[SCCompteWMBackend, ...] = ("python", "rust", "julia", "go", "mojo")
#: The runtimes that a command of another toolchain executes, with the name of its tool.
TOOLS: dict[SCCompteWMBackend, str] = {"rust": "cargo", "julia": "julia", "go": "go"}
DISPATCHER = REPOSITORY / "src/sc_neurocore/network/sc_compte_wm_backends.py"
RUST_RUNNER = REPOSITORY / "engine/examples/sc_compte_wm_network_run.rs"
RUST_SOURCE = REPOSITORY / "engine/src/sc_compte_wm_network.rs"
JULIA_RUNNER = (
    REPOSITORY / "src/sc_neurocore/accel/julia/sc_compte_wm_network/run_sc_compte_wm_network.jl"
)
GO_RUNNER = REPOSITORY / "src/sc_neurocore/accel/go/cmd/run_sc_compte_wm_network/main.go"
BENCHMARK = REPOSITORY / "benchmarks/bench_sc_compte_wm_network_all_runtimes.py"
RESULT = REPOSITORY / "benchmarks/results/bench_sc_compte_wm_network_all_runtimes.json"
EXPECTED_INPUT = "9e0a75fc79cbf1d985d3d58664116c0aa2fa0adda85a317a625a54176051cfd6"
EXPECTED_SPIKES = "59ec91dcb7dc65b5f928091cb0e25c26729a0a4453ebe7d8244fc1ceae7d9712"


def test_public_status_reports_every_runtime_active_without_auto_fallback() -> None:
    """All five runtimes are available here, in the documented order and modes."""
    statuses = sc_compte_wm_backend_status()
    assert tuple(status.backend for status in statuses) == BACKENDS
    assert all(status.available and status.reason is None for status in statuses)
    assert {status.execution_mode for status in statuses} == {
        "in-process",
        "repository-native-command",
        "in-process-shared-library",
    }


@pytest.mark.parametrize("backend", BACKENDS)
def test_explicit_backends_execute_exact_five_step_custody(backend: SCCompteWMBackend) -> None:
    """Every runtime gives the committed input and spike digests of five steps."""
    result = run_sc_compte_wm_network(
        0.1, backend=backend, statistics_window_ms=0.1, timeout_s=time_limit(600)
    )
    assert result.backend == backend
    assert result.execution_ns > 0
    assert result.receipt.steps == 5
    assert result.receipt.input_sha256 == EXPECTED_INPUT
    assert result.receipt.spike_sha256 == EXPECTED_SPIKES
    assert result.receipt.excitatory_spikes == result.receipt.inhibitory_spikes == 0
    assert len(result.receipt.windows) == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_explicit_backends_execute_full_population_stimulus(
    backend: SCCompteWMBackend,
) -> None:
    """A strong current makes every excitatory cell spike on every runtime."""
    stimulus = SCCompteWMStimulus(0.0, 0.02, 600_000.0, kind="global_current", center_deg=None)
    result = run_sc_compte_wm_network(
        0.02,
        backend=backend,
        stimuli=(stimulus,),
        statistics_window_ms=0.02,
        timeout_s=time_limit(600),
    )
    assert result.receipt.excitatory_spikes == 2048
    assert result.receipt.inhibitory_spikes == 0
    assert result.receipt.windows[0].statistics is not None


def test_native_dispatch_rejects_unrepresented_spec_and_unknown_backends() -> None:
    """A changed constant and an unknown name are refused before a runner starts."""
    with pytest.raises(ValueError, match="fix these specification fields: dt_ms$"):
        run_sc_compte_wm_network(
            0.02,
            backend="rust",
            spec=SCCompteWMNetworkSpec(dt_ms=0.01),
            statistics_window_ms=0.02,
        )
    with pytest.raises(ValueError, match="unknown"):
        run_sc_compte_wm_network(
            0.02,
            backend=cast(SCCompteWMBackend, "auto"),
            statistics_window_ms=0.02,
        )


def test_native_adapters_and_public_dispatch_are_documented() -> None:
    """The runners and the public Rust types state what they are."""
    assert "without fallback" in DISPATCHER.read_text(encoding="utf-8")
    assert "JSON command adapter" in RUST_RUNNER.read_text(encoding="utf-8")
    assert "JSON command adapter" in JULIA_RUNNER.read_text(encoding="utf-8")
    assert "JSON adapter for public Go dispatch" in GO_RUNNER.read_text(encoding="utf-8")
    rust = RUST_SOURCE.read_text(encoding="utf-8")
    for symbol in (
        "pub enum SCCompteWMStimulusKind",
        "pub struct SCCompteWMStimulus",
        "pub struct SCCompteWMActivityStatistics",
        "pub struct SCCompteWMWindowReceipt",
        "pub struct SCCompteWMRunReceipt",
        "pub fn run(",
        "pub fn state_sha256(",
    ):
        offset = rust.index(symbol)
        assert "///" in rust[max(0, offset - 500) : offset]


def test_consolidated_benchmark_is_source_bound_and_five_runtime_exact() -> None:
    """The record compares all runtimes and names the sources of the commit that wrote it."""
    payload = json.loads(RESULT.read_text(encoding="utf-8"))
    assert payload["model"] == "SC-COMPTE-WM-NETWORK"
    assert payload["configuration"]["cells"] == 2560
    assert payload["configuration"]["steps"] == 1000
    assert payload["configuration"]["repeats"] == 3
    assert tuple(payload["backends"]) == BACKENDS
    assert payload["all_backends_available"] is True
    assert payload["all_runtime_input_spike_count_exact"] is True
    assert payload["all_repeat_receipts_exact"] is True
    assert payload["passed"] is True
    assert payload["persistent_bump_claimed"] is False
    assert payload["distractor_resistance_claimed"] is False
    for backend in BACKENDS:
        assert payload["backends"][backend]["repeat_receipts_exact"] is True
    sources = {
        path.relative_to(REPOSITORY).as_posix()
        for path in (DISPATCHER, RUST_RUNNER, JULIA_RUNNER, GO_RUNNER, BENCHMARK)
    }
    assert_committed_source_hashes(
        RESULT,
        repo_root=REPOSITORY,
        source_hashes={name: payload["source_sha256"][name] for name in sources},
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_float32_epochs_use_the_same_inclusive_current_limit(backend: SCCompteWMBackend) -> None:
    """At the limit the last step before the end of a NumPy epoch still receives current."""
    start, duration, first, second = np.asarray([0, 0.1, 8e9, 1e9], dtype=np.float32)
    # The float32 value of 0.1 lies just above the sixth sample at 0.10 ms.
    stimuli = tuple(
        SCCompteWMStimulus(start, duration, current, kind="global_current", center_deg=None)
        for current in (first, second)
    )
    measured = run_sc_compte_wm_network(
        0.12, backend=backend, stimuli=stimuli, statistics_window_ms=0.02, timeout_s=time_limit(600)
    )
    full = SCCompteWMStimulus(0.0, 0.12, 9e9, kind="global_current", center_deg=None)
    expected = run_sc_compte_wm_network(
        0.12, backend="python", stimuli=(full,), statistics_window_ms=0.02
    )
    assert measured.receipt.steps == expected.receipt.steps == 6
    assert measured.receipt.input_sha256 == expected.receipt.input_sha256
    assert measured.receipt.spike_sha256 == expected.receipt.spike_sha256


@pytest.mark.parametrize("backend", BACKENDS)
def test_numpy_numbers_give_the_run_of_plain_numbers(backend: SCCompteWMBackend) -> None:
    """Times, currents and centres from NumPy arrays reach every runtime as the same numbers."""
    times = np.asarray([0.0, 0.02, 0.04, 90.0, 6.0e5])
    from_arrays = run_sc_compte_wm_network(
        times[2],
        backend=backend,
        spec=SCCompteWMNetworkSpec(seed=cast(int, np.int64(7))),
        stimuli=(SCCompteWMStimulus(times[0], times[1], times[4], center_deg=times[3]),),
        statistics_window_ms=times[1],
        timeout_s=time_limit(600),
    )
    plain = run_sc_compte_wm_network(
        0.04,
        backend=backend,
        spec=SCCompteWMNetworkSpec(seed=7),
        stimuli=(SCCompteWMStimulus(0.0, 0.02, 6.0e5, center_deg=90.0),),
        statistics_window_ms=0.02,
        timeout_s=time_limit(600),
    )
    assert from_arrays.receipt == plain.receipt
    assert plain.receipt.excitatory_spikes > 0
    assert len(plain.receipt.windows) == 2


@pytest.mark.parametrize("backend", [*TOOLS, "mojo"])
@pytest.mark.parametrize(
    "changed",
    [
        pytest.param(SCCompteWMNetworkSpec(structured_ei=True), id="structured_ei"),
        pytest.param(SCCompteWMNetworkSpec(modulated=True), id="modulated"),
        pytest.param(SCCompteWMNetworkSpec(allow_recurrent_autapses=True), id="autapses"),
    ],
)
def test_every_mode_flag_reaches_the_runtime(
    backend: SCCompteWMBackend, changed: SCCompteWMNetworkSpec
) -> None:
    """After a strong cue each flag gives another final state, and the spikes that Python gives.

    The run is longer than the refractory time, because a cell that is held at its reset voltage
    does not show whether it takes its own gate.
    """
    cue = SCCompteWMStimulus(0.0, 0.02, 2.0e6, center_deg=90.0)
    runtimes: tuple[SCCompteWMBackend, ...] = (backend, "python")
    final_states = []
    for spec in (changed, SCCompteWMNetworkSpec()):
        ours, reference = (
            run_sc_compte_wm_network(
                2.2,
                backend=runtime,
                spec=spec,
                stimuli=(cue,),
                statistics_window_ms=2.2,
                timeout_s=time_limit(600),
            ).receipt
            for runtime in runtimes
        )
        assert ours.excitatory_spikes > 0
        assert ours.spike_sha256 == reference.spike_sha256
        final_states.append(ours.final_state_sha256)
    assert final_states[0] != final_states[1]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("duration", "window", "stimuli", "refusal"), REFUSED_RUNS)
def test_every_backend_refuses_a_wrong_run_as_a_value(
    backend: SCCompteWMBackend,
    duration: float,
    window: float | None,
    stimuli: tuple[SCCompteWMStimulus, ...],
    refusal: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The refusal names the wrong bound and does not ask for a tool, so none is on the path."""
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ValueError, match=refusal):
        run_sc_compte_wm_network(
            duration, backend=backend, stimuli=stimuli, statistics_window_ms=window
        )


@pytest.mark.parametrize("timeout_s", [0.0, -1.0, math.nan, math.inf])
def test_a_time_limit_that_is_no_time_is_refused(timeout_s: float) -> None:
    """A time limit is a finite positive number of seconds."""
    with pytest.raises(ValueError, match="^timeout_s must be finite and positive$"):
        run_sc_compte_wm_network(0.02, backend="python", timeout_s=timeout_s)


def test_a_path_without_the_tools_makes_their_runtimes_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The status names each absent runtime, a run on it is refused, and Python still computes."""
    monkeypatch.setenv("PATH", str(tmp_path))
    status = {entry.backend: entry for entry in sc_compte_wm_backend_status()}
    for backend in TOOLS:
        reason = f"repository-local {backend} runtime is unavailable"
        assert (status[backend].available, status[backend].reason) == (False, reason)
        with pytest.raises(SCCompteWMBackendUnavailable, match=f"^{reason}$"):
            run_sc_compte_wm_network(0.02, backend=backend, statistics_window_ms=0.02)
    assert status["python"].available is True
    result = run_sc_compte_wm_network(0.02, backend="python", statistics_window_ms=0.02)
    assert result.receipt.steps == 1


@pytest.mark.parametrize("backend", TOOLS)
def test_a_tool_name_that_leads_to_another_program_is_an_error(
    backend: SCCompteWMBackend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The Python interpreter under the name of the tool ends with a usage error, which is shown."""
    (tmp_path / TOOLS[backend]).symlink_to(sys.executable)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SCCompteWMBackendUnavailable) as refused:
        run_sc_compte_wm_network(
            0.02, backend=backend, statistics_window_ms=0.02, timeout_s=time_limit(60)
        )
    message = str(refused.value)
    assert message.startswith(f"{backend} execution exited 2: ")
    assert "can't open file" in message or "unknown option" in message.lower()


@pytest.mark.parametrize("backend", TOOLS)
def test_a_tool_that_is_no_program_is_an_error(
    backend: SCCompteWMBackend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The operating system refuses to start a file without a program in it."""
    tool = tmp_path / TOOLS[backend]
    tool.write_bytes(b"\x00 no program")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SCCompteWMBackendUnavailable, match=f"^{backend} execution failed: ") as no:
        run_sc_compte_wm_network(0.02, backend=backend, statistics_window_ms=0.02)
    assert isinstance(no.value.__cause__, OSError)


def test_a_tool_that_disappears_before_its_start_is_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Remove a real Go link after the public inventory returns and before launch."""
    tool = tmp_path / "go"
    tool.symlink_to(require_executable("go"))
    monkeypatch.setenv("PATH", str(tmp_path))

    def remove_after_inventory(frame: FrameType, event: str, _result: object) -> None:
        """Change the filesystem at the handoff without replacing the inventory or its result."""
        if event == "return" and frame.f_code is sc_compte_wm_backend_status.__code__:
            tool.unlink()

    assert sys.getprofile() is None
    sys.setprofile(remove_after_inventory)
    try:
        with pytest.raises(SCCompteWMBackendUnavailable) as refused:
            run_sc_compte_wm_network(0.02, backend="go", statistics_window_ms=0.02)
    finally:
        sys.setprofile(None)
    assert not tool.is_symlink()
    assert str(refused.value) == "required go runtime is not on PATH"


def test_a_start_that_takes_longer_than_the_time_limit_is_stopped() -> None:
    """A thousandth of a second is too short for the real tool."""
    require_executable("go")
    limit = 0.001  # expires: the test is about the end of this limit
    with pytest.raises(SCCompteWMBackendUnavailable, match="^go execution failed: ") as stopped:
        run_sc_compte_wm_network(0.02, backend="go", statistics_window_ms=0.02, timeout_s=limit)
    assert isinstance(stopped.value.__cause__, subprocess.TimeoutExpired)


@pytest.mark.parametrize(
    ("written", "instead", "cause"),
    [
        pytest.param(
            'runOutput{"go", elapsed', 'runOutput{"julia", elapsed', ValueError, id="name"
        ),
        pytest.param('runOutput{"go", elapsed', 'runOutput{"go", -1', ValueError, id="time"),
        pytest.param("Encode(convert(", "Encode([]any{convert(", ValueError, id="list"),
        pytest.param('json:"steps"', 'json:"number_of_steps"', KeyError, id="field"),
        pytest.param('json:"windows"', 'json:"-"', KeyError, id="windows"),
        pytest.param("NewEncoder(os.Stdout)", "NewEncoder(os.Stderr)", ValueError, id="silence"),
    ],
)
def test_the_answer_of_another_runner_is_refused(
    written: str,
    instead: str,
    cause: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A Go runner built from changed sources names another runtime or gives no complete receipt."""
    require_executable("go")
    source = GO_RUNNER.read_text(encoding="utf-8")
    assert source.count(written) == 1
    changed = source.replace(written, instead)
    if instead.startswith("Encode([]any{"):
        changed = changed.replace(".Nanoseconds()));", ".Nanoseconds())});")
    (tmp_path / "main.go").write_text(changed, encoding="utf-8")
    overlay = tmp_path / "overlay.json"
    overlay.write_text(json.dumps({"Replace": {str(GO_RUNNER): str(tmp_path / "main.go")}}))
    flags = f"{os.environ.get('GOFLAGS', '')} -overlay={overlay}".strip()
    monkeypatch.setenv("GOFLAGS", flags)
    with pytest.raises(SCCompteWMBackendUnavailable) as refused:
        run_sc_compte_wm_network(
            0.02, backend="go", statistics_window_ms=0.02, timeout_s=time_limit(600)
        )
    assert str(refused.value) == "go emitted an invalid run receipt"
    assert isinstance(refused.value.__cause__, cause)
