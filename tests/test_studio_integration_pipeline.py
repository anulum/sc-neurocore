# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio integration pipeline

"""Focused suite: TestPipeline from former test_studio_integration.py."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any, cast

import pytest

from sc_neurocore.studio.project_pipeline import PIPELINE_COSIM_STEP_LIMIT
from sc_neurocore.studio.synthesis import EdaProcessLimits
from tests.studio_integration_support import (
    PIPELINE_ROUTE,
    create_population,
    create_projection,
    run_pipeline,
)


class TestPipeline:
    """The Studio design-to-hardware pipeline."""

    def test_single_population_does_not_load_cortical_delay_statistics(self) -> None:
        """Run a real Studio graph in a fresh process so other tests cannot preload SciPy."""
        population = create_population(
            count=1,
            model="SCLapicqueLIFNeuron",
            drive={"kind": "constant", "current": 1.2},
        )
        graph = {"populations": [population], "projections": [], "dt": 0.1, "duration": 100}
        program = """
import json, sys
from sc_neurocore.studio.network_graph import simulate_graph

result = simulate_graph(json.load(sys.stdin))
print(json.dumps([result, "scipy.stats" in sys.modules]))
"""
        child = subprocess.run(
            [sys.executable, "-c", program],
            input=json.dumps(graph),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert child.returncode == 0, child.stderr
        result, loaded_statistics = json.loads(child.stdout)
        assert result["success"], result
        assert result["n_total"] == 1
        assert result["n_steps"] == 1000
        assert loaded_statistics is False

    def _make_graph(self) -> dict[str, object]:
        exc = create_population(count=30, neuron_type="excitatory", model="AdExNeuron")
        inh = create_population(count=10, neuron_type="inhibitory", model="AdExNeuron")
        proj = create_projection(exc["id"], inh["id"])
        return {"populations": [exc, inh], "projections": [proj], "duration": 30.0}

    def _supported_graph(self) -> dict[str, Any]:
        """Two small integrator populations with exactly representable values."""
        src = create_population(
            count=2,
            model="PerfectIntegratorNeuron",
            params={"c_m": 1.0, "v_threshold": 1.0},
            drive={"kind": "constant", "current": 0.375},
        )
        dst = create_population(
            count=2, model="PerfectIntegratorNeuron", params={"c_m": 1.0, "v_threshold": 1.0}
        )
        proj = create_projection(src["id"], dst["id"], weight=0.5, delay=2.0)
        return {"populations": [src, dst], "projections": [proj], "duration": 12.0, "dt": 1.0}

    def test_a_supported_network_reaches_synthesis_with_its_trace(self) -> None:
        """A supported network reaches synthesis with a bit-true co-simulation and a full trace."""
        result = run_pipeline(self._supported_graph())

        assert result["pipeline"] == PIPELINE_ROUTE
        assert list(result["steps"]) == [
            "validate",
            "simulate",
            "lower",
            "cosimulate",
            "synthesise",
        ]
        cosim = result["steps"]["cosimulate"]
        assert cosim["rtl_matches_bit_true_model"] is True
        assert cosim["studio_agreement"] == {"identical": True, "first_divergent_step": None}
        assert cosim["steps"] == cosim["run_steps"] == 12
        assert result["steps"]["simulate"]["n_steps"] == 12
        assert result["trace"]["input_sha256"] == result["steps"]["lower"]["input_sha256"]
        assert set(result["trace"]) == {
            "input_sha256",
            "rtl_sha256",
            "bit_true_model_sha256",
            "synthesis_source_sha256",
        }
        synthesis = result["steps"]["synthesise"]
        assert result["success"] is synthesis["success"] is True
        assert synthesis["resources"]["ffs"] > 0
        # A four-neuron network fits the UP5K, and the result says so.
        assert synthesis["fits_device"] is True
        assert synthesis["exceeds_capacity"] == {}

    def test_a_run_longer_than_the_comparison_says_how_many_steps_were_compared(self) -> None:
        """A longer run is compared over its first steps, and the result names both numbers.

        This neuron spikes once, after the last compared step, and in the
        hardware some steps later than in the Studio. So the comparison finds no
        difference, and only the two numbers show what it did not look at.
        """
        neuron = create_population(
            count=1,
            model="PerfectIntegratorNeuron",
            params={"c_m": 1.0, "v_threshold": 1.0},
            drive={"kind": "constant", "current": 32.25 / 65536},
        )
        graph = {"populations": [neuron], "projections": [], "duration": 2100.0, "dt": 1.0}
        steps = run_pipeline(graph, q_format="Q16.16")["steps"]

        assert steps["simulate"] == {"n_spikes": 1, "n_total": 1, "n_steps": 2100}
        cosim = steps["cosimulate"]
        assert (cosim["steps"], cosim["run_steps"]) == (PIPELINE_COSIM_STEP_LIMIT, 2100)
        assert cosim["studio_agreement"] == {"identical": True, "first_divergent_step": None}
        assert cosim["spike_counts"] == {"rtl": 0, "bit_true_model": 0, "studio": 0}

    def test_a_design_the_device_cannot_hold_is_not_a_completed_pipeline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A design too large for the device fails at the fit step."""
        # Real synthesis of the real network; only the device is shrunk to
        # fewer LUTs than the design needs. (A design that overflows the real
        # UP5K costs about a minute of synthesis: 20 neurons, 6237 LUTs.)
        from sc_neurocore.studio import synthesis as synthesis_module

        monkeypatch.setitem(
            cast(Any, synthesis_module)._DEVICE_CAPACITY,
            "ice40",
            {"luts": 10, "ffs": 5280, "brams": 30, "dsps": 8},
        )
        result = run_pipeline(self._supported_graph())

        assert result["success"] is False
        assert result["step"] == "fit"
        synthesis = result["steps"]["synthesise"]
        assert synthesis["success"] is True
        assert synthesis["fits_device"] is False
        needed = synthesis["exceeds_capacity"]["luts"]["needed"]
        assert needed > 10
        assert result["error"] == (
            f"synthesis succeeded, but the design needs {needed} LUTs (the device has 10): "
            "it does not fit the iCE40 UP5K"
        )
        assert set(result["trace"]) >= {"rtl_sha256", "synthesis_source_sha256"}

    def test_a_synthesis_that_runs_out_of_time_says_so_with_the_network_size(self) -> None:
        """The steps before synthesis use up the time; the answer names the network's size."""
        # A large canvas network reaches the limit, and the canvas said
        # "Pipeline failed at synthesise: unknown".
        # expires: the co-simulation alone takes longer than a hundredth of a second.
        limits = EdaProcessLimits(wall_seconds=0.01)
        result = run_pipeline(self._supported_graph(), process_limits=limits)

        assert result["success"] is False
        assert result["step"] == "synthesise"
        assert result["steps"]["synthesise"]["timed_out"] is True
        assert result["error"] == (
            "yosys did not finish within the 0.01 s this run may take. "
            "In the Studio the limit follows SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS; "
            "a Python caller sets wall_seconds of EdaProcessLimits. "
            "Whether this 4-neuron network fits the iCE40 UP5K is unknown. Synthesis time "
            "grows quickly with network size, so fewer neurons may finish in time."
        )
        assert "rtl_sha256" in result["trace"]

    def test_a_synthesis_that_fails_carries_yosys_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed synthesis carries the Yosys message."""
        from sc_neurocore.studio import synthesis as synthesis_module

        monkeypatch.setitem(
            cast(Any, synthesis_module)._TARGETS["ice40"],
            "synth_cmd",
            "synth_ice40 -no_such_option",
        )
        result = run_pipeline(self._supported_graph())

        assert result["success"] is False
        assert result["step"] == "synthesise"
        # Yosys's own error, not the help text it prints after it.
        assert result["error"].startswith(
            "synthesis produced no netlist: Synthesis failed: ERROR: Command syntax error"
        )
        assert "map_ram" not in result["error"]

    def test_two_different_networks_give_different_hardware(self) -> None:
        """Two different networks give different hardware hashes."""
        first = run_pipeline(self._supported_graph())
        graph = self._supported_graph()
        cast(list[dict[str, Any]], graph["projections"])[0]["weight"] = 0.25
        second = run_pipeline(graph)
        for key in ("input_sha256", "rtl_sha256", "synthesis_source_sha256"):
            assert first["trace"][key] != second["trace"][key], key

    def test_the_format_is_the_callers_choice_among_two(self) -> None:
        """The caller chooses one of the two fixed-point formats."""
        result = run_pipeline(self._supported_graph(), q_format="Q16.16")
        assert result["steps"]["lower"]["q_format"] == "Q16.16"
        with pytest.raises(ValueError, match="q_format must be one of"):
            run_pipeline(self._supported_graph(), q_format="Q4.4")

    def test_pipeline_empty_graph(self) -> None:
        """An empty graph fails at validation."""
        result = run_pipeline({"populations": [], "projections": []})
        assert result["success"] is False
        assert result["step"] == "validate"

    def test_pipeline_target(self) -> None:
        """The pipeline reports the requested target."""
        result = run_pipeline(self._make_graph(), target="ecp5")
        assert result.get("target") == "ecp5"

    def test_pipeline_reports_simulation_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failed simulation is reported as the pipeline result."""
        graph = self._make_graph()

        def fail_simulation(_graph: dict[str, Any]) -> dict[str, object]:
            """Stand in for a simulation that fails."""
            return {"success": False, "errors": ["sim failed"]}

        monkeypatch.setattr(
            "sc_neurocore.studio.network_graph.simulate_graph",
            fail_simulation,
        )

        result = run_pipeline(graph)

        assert result == {
            "success": False,
            "step": "simulate",
            "errors": ["sim failed"],
        }

    def test_a_graph_it_cannot_lower_is_refused_with_every_reason(self) -> None:
        """No stand-in is synthesised: the step names what the hardware cannot be."""
        result = run_pipeline(self._make_graph())

        assert result["success"] is False
        assert result["step"] == "lower"
        assert result["error"] == "the graph cannot be lowered to hardware exactly"
        assert len(result["reasons"]) == 2
        assert all("model AdExNeuron has no hardware lowering" in r for r in result["reasons"])
        assert "synthesise" not in result["steps"]

    def test_the_refusal_leaks_nothing_about_the_host(self) -> None:
        """A refusal shows no traceback or host paths."""
        text = str(run_pipeline(self._make_graph()))
        assert "Traceback" not in text
        assert "/home/" not in text
        assert "/media/" not in text

    def test_the_simulation_it_did_run_is_still_reported(self) -> None:
        """The validation and simulation that ran are still reported."""
        result = run_pipeline(self._make_graph())
        assert result["steps"]["validate"] == {"passed": True}
        assert "n_spikes" in result["steps"]["simulate"]

    def test_a_network_the_compiler_cannot_hold_stops_at_compile(self) -> None:
        """1050 neurons fully connected exceed the compiler's synapse bound."""
        pop = create_population(
            count=1050, model="PerfectIntegratorNeuron", params={"c_m": 1.0, "v_threshold": 1.0}
        )
        proj = create_projection(pop["id"], pop["id"], weight=0.5, rule="all_to_all")
        graph = {"populations": [pop], "projections": [proj], "duration": 2.0, "dt": 1.0}

        result = run_pipeline(graph)

        assert result["step"] == "compile"
        assert result["error"].startswith("the network compiler refused the lowered graph:")
        assert "lower" in result["steps"]

    def test_without_simulators_the_pipeline_stops_before_synthesis(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty PATH is an installation without Icarus Verilog or a C compiler."""
        monkeypatch.setenv("PATH", str(tmp_path))
        result = run_pipeline(self._supported_graph())
        assert result["step"] == "cosimulate"
        assert "needs iverilog, vvp, gcc" in result["error"]
        assert "synthesise" not in result["steps"]

    def test_rtl_that_is_not_its_model_is_never_synthesised(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fault injection: the compiler's real output with one weight altered.

        The only way to reach this guard is a compiler that emits the wrong
        network, which no correct build does; the injected RTL stands in for
        that defect, and everything around it is real.
        """
        import dataclasses

        from sc_neurocore.studio import network_hardware_cosim

        real = network_hardware_cosim.compile_lowered

        def miscompiled(lowered: Any) -> Any:
            """Compile the lowered network and alter one shift constant in its top module."""
            result = real(lowered)
            return dataclasses.replace(
                result, top_module=result.top_module.replace("sh000000080", "sh000000040")
            )

        monkeypatch.setattr(network_hardware_cosim, "compile_lowered", miscompiled)
        result = run_pipeline(self._supported_graph())

        assert result["step"] == "cosimulate"
        assert result["steps"]["cosimulate"]["rtl_matches_bit_true_model"] is False
        assert "does not reproduce its bit-true model" in result["error"]
        assert "synthesise" not in result["steps"]
