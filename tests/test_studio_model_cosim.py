# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio selected-model real RTL co-simulation tests

"""Verify Studio co-simulation against compiled fixed-point and RTL traces."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import replace
from typing import cast

import pytest

from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.studio.model_compile_configuration import (
    ResolvedModelCompileConfiguration,
    resolve_model_compile_configuration,
)
from sc_neurocore.studio.model_cosim import (
    STUDIO_COSIM_PARITY_SCHEMA_VERSION,
    _first_mismatch,
    _parse_trace,
    _resolve_tool,
    _run_checked,
    _tool_version,
    StimulusPhase,
    run_model_cosim,
    simulate_phases,
)

HAS_COSIM_TOOLS = all(shutil.which(tool) is not None for tool in ("gcc", "iverilog", "vvp"))


def _map_configuration() -> ResolvedModelCompileConfiguration:
    return resolve_model_compile_configuration(
        {
            "model_name": "AdaptiveThresholdIFNeuron",
            "integrator": "map",
            "q_format": "Q8.8",
        }
    )


@pytest.mark.skipif(not HAS_COSIM_TOOLS, reason="GCC and Icarus Verilog are required")
def test_model_cosim_compares_every_real_rtl_state_cycle_bit_exactly() -> None:
    """Compare spikes and state words cycle by cycle through reset and extreme inputs."""
    execution = run_model_cosim(_map_configuration(), current=10.0, n_steps=16)

    report = execution.report
    assert report["schema_version"] == STUDIO_COSIM_PARITY_SCHEMA_VERSION
    assert report["bit_exact"] is True
    assert report["first_mismatch"] is None
    assert report["sample_count"] == 16
    assert report["signals"] == ["spike_out", "v_out", "theta_out"]
    assert execution.rtl_trace == execution.reference_trace
    rtl = cast(dict[str, str], report["rtl"])
    reference = cast(dict[str, str], report["reference"])
    assert rtl["trace_sha256"] == reference["trace_sha256"]
    assert set(cast(dict[str, str], report["tools"])) == {"gcc", "iverilog", "vvp"}
    boundary = cast(dict[str, object], report["boundary"])
    assert boundary["compared"] == "rtl_vs_bittrue"
    stress = cast(dict[str, object], report["stress"])
    assert (stress["bit_exact"], stress["first_mismatch"], stress["sample_count"]) == (
        True,
        None,
        56,
    )
    assert stress["schedule"] == [
        {"input_q": -32768, "steps": 16, "reset_before": True},
        {"input_q": 32767, "steps": 16, "reset_before": False},
        {"input_q": 2560, "steps": 16, "reset_before": True},
        {"input_q": 0, "steps": 8, "reset_before": False},
    ]
    assert len(execution.stress_rtl_trace) == 56
    assert execution.stress_rtl_trace == execution.stress_reference_trace
    assert stress["rtl_trace_sha256"] == stress["reference_trace_sha256"]
    assert "rst_n=0; #1; rst_n=1;" in execution.rtl_testbench


def test_model_cosim_rejects_integrator_without_bit_true_reference() -> None:
    """Reject integrators that have no bit-true reference implementation."""
    configuration = resolve_model_compile_configuration(
        {"model_name": "SCLapicqueLIFNeuron", "integrator": "exp_euler", "q_format": "Q8.8"}
    )

    with pytest.raises(ValueError, match="supports integrators euler, map"):
        run_model_cosim(configuration, current=10.0, n_steps=16)


def test_model_cosim_rejects_unavailable_external_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Identify the missing Icarus runtime before starting co-simulation."""
    monkeypatch.setattr(
        "sc_neurocore.studio.model_cosim._resolve_tool",
        lambda name: None if name == "vvp" else f"/usr/bin/{name}",
    )

    with pytest.raises(RuntimeError, match="tools unavailable: vvp"):
        run_model_cosim(_map_configuration(), current=10.0, n_steps=16)


@pytest.mark.parametrize("current", [True, float("nan")])
def test_model_cosim_rejects_invalid_current(current: object) -> None:
    """Reject nonnumeric and nonfinite current values before encoding the stimulus."""
    with pytest.raises(ValueError, match="current must be a finite number"):
        run_model_cosim(_map_configuration(), current=current, n_steps=16)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_steps", [True, 0, 2049])
def test_model_cosim_rejects_invalid_step_count(n_steps: object) -> None:
    """Reject step counts outside the permitted simulation range."""
    with pytest.raises(ValueError, match="n_steps must be between"):
        run_model_cosim(_map_configuration(), current=1.0, n_steps=n_steps)  # type: ignore[arg-type]


@pytest.mark.parametrize("q_format", [QFormat(7, 8), QFormat(32, 32)])
def test_model_cosim_rejects_unsupported_q_width(q_format: QFormat) -> None:
    """Reject word widths unsupported by the compiled reference kernel."""
    configuration = replace(_map_configuration(), q_format=q_format)

    with pytest.raises(ValueError, match="8, 16 or 32-bit"):
        run_model_cosim(configuration, current=1.0, n_steps=4)


def test_model_cosim_tool_and_subprocess_failures_are_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report unsupported tools and failed commands while tolerating absent version output."""
    with pytest.raises(ValueError, match="Unsupported native tool"):
        _resolve_tool("shell")

    monkeypatch.setattr(
        "sc_neurocore.hdl.native_tools.subprocess.run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=["gcc"], returncode=2, stdout="", stderr="compile\nfailed"
        ),
    )
    with pytest.raises(RuntimeError, match="exited 2: compile failed"):
        _run_checked(["/usr/bin/gcc"], timeout_seconds=1)

    monkeypatch.setattr(
        "sc_neurocore.hdl.native_tools.subprocess.run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(FileNotFoundError()),
    )
    with pytest.raises(RuntimeError, match="command failed: gcc"):
        _run_checked(["/usr/bin/gcc"], timeout_seconds=1)

    assert _tool_version("/usr/bin/gcc", "gcc") == "available-version-unreported"


def test_model_cosim_rejects_incomplete_external_trace() -> None:
    """Reject truncated traces even when the simulator also emits diagnostics."""
    with pytest.raises(RuntimeError, match="emitted 1 of 2 trace rows"):
        _parse_trace("0 1\ndiagnostic", n_steps=2, n_signals=2, label="RTL")


def test_model_cosim_reports_first_cycle_and_signal_mismatch() -> None:
    """Report all differing signals at the first divergent cycle with both state vectors."""
    mismatch = _first_mismatch(
        [[0, 1, 2], [1, 4, 6]],
        [[0, 1, 2], [0, 4, 5]],
        ["spike_out", "v_out", "theta_out"],
    )

    assert mismatch == {
        "cycle": 2,
        "reference": {"spike_out": 0, "v_out": 4, "theta_out": 5},
        "rtl": {"spike_out": 1, "v_out": 4, "theta_out": 6},
        "signals": ["spike_out", "theta_out"],
    }


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"model_name": "SCLapicqueLIFNeuron", "module_name": "bad module"}, "Verilog identifier"),
        ({"model_name": "SCLapicqueLIFNeuron", "q_format": "Q1.0"}, "between 2 and 64"),
        ({"model_name": "SCLapicqueLIFNeuron", "params": {"missing": 1.0}}, "Unknown schema"),
    ],
)
def test_shared_model_compile_configuration_fails_closed(
    payload: dict[str, object], message: str
) -> None:
    """Reject invalid module names, fixed-point formats and unknown model parameters."""
    with pytest.raises(ValueError, match=message):
        resolve_model_compile_configuration(payload)


def test_model_cosim_refuses_a_current_the_input_word_would_wrap() -> None:
    """Reject a current that would wrap when encoded as a signed input word."""
    with pytest.raises(ValueError, match=r"current 200\.0 is outside Q8\.8"):
        run_model_cosim(_map_configuration(), current=200.0, n_steps=4)


def test_phase_simulation_names_a_missing_tool() -> None:
    """Identify the missing C compiler when starting a phased simulation."""
    configuration = _map_configuration()
    with pytest.raises(RuntimeError, match="tools unavailable: gcc"):
        simulate_phases(
            configuration.neuron.to_equation_neuron(),
            configuration.to_verilog(),
            configuration.module_name,
            (StimulusPhase(0, 1),),
            data_width=16,
            fraction=8,
            tools={"gcc": None, "iverilog": "iverilog", "vvp": "vvp"},
        )
