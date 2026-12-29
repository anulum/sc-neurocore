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
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.project_pipeline import PIPELINE_COSIM_STEP_LIMIT
from sc_neurocore.studio.synthesis import EdaProcessLimits
from tests.formal_proof_tools import program_before
from tests.studio_integration_support import client as client
from tests.studio_integration_support import (
    PIPELINE_ROUTE,
    create_population,
    create_projection,
    run_pipeline,
)
from tools.host_limits import time_limit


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
            timeout=time_limit(1800),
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

    def test_a_design_the_device_cannot_hold_is_not_a_completed_pipeline(self) -> None:
        """A hundred and ten integrators synthesise, and need more LUTs than the UP5K has."""
        neurons = create_population(
            count=110,
            model="PerfectIntegratorNeuron",
            params={"c_m": 1.0, "v_threshold": 1.0},
            drive={"kind": "constant", "current": 0.375},
        )
        graph = {"populations": [neurons], "projections": [], "duration": 4.0, "dt": 1.0}
        result = run_pipeline(graph)

        assert result["success"] is False
        assert result["step"] == "fit"
        synthesis = result["steps"]["synthesise"]
        assert synthesis["success"] is True
        assert synthesis["fits_device"] is False
        needed = synthesis["exceeds_capacity"]["luts"]["needed"]
        assert needed == synthesis["resources"]["luts"] > 5280
        assert result["error"] == (
            f"synthesis succeeded, but the design needs {needed} LUTs (the device has 5280): "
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
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The real Yosys refuses an option here, as it refuses one that an older release lacks."""
        real = shutil.which("yosys")
        script = f"#!/bin/sh\nexec '{real}' -p 'synth_ice40 -no_such_option'\n"
        program_before(tmp_path / "bin", monkeypatch, "yosys", script)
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

    def _overflowing_graph(self) -> dict[str, Any]:
        """One neuron whose first step already leaves the range of a number."""
        neuron = create_population(
            count=1,
            model="PerfectIntegratorNeuron",
            params={"c_m": 1e-300, "v_threshold": 1.0},
            drive={"kind": "constant", "current": 1e308},
        )
        return {"populations": [neuron], "projections": [], "duration": 5.0, "dt": 0.1}

    def test_a_simulation_that_fails_is_the_step_it_ends_at(self) -> None:
        """The result keeps the step before it and says what became of the network."""
        assert run_pipeline(self._overflowing_graph(), target="ecp5") == {
            "success": False,
            "step": "simulate",
            "target": "ecp5",
            "steps": {"validate": {"passed": True}},
            "error": "the network cannot be simulated: "
            "graph execution could not produce a finite result",
            "pipeline": PIPELINE_ROUTE,
        }

    def test_the_route_answers_with_the_simulation_that_failed(self, client: TestClient) -> None:
        """The run is a result like the others that stop early, not a fault of the Studio."""
        answer = client.post(
            "/api/pipeline/run", json={"graph": self._overflowing_graph(), "target": "ice40"}
        )
        assert answer.status_code == 200, answer.text
        assert (answer.json()["success"], answer.json()["step"]) == (False, "simulate")
        assert answer.json()["error"].startswith("the network cannot be simulated: ")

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
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty PATH is an installation without Icarus Verilog or a C compiler."""
        monkeypatch.setenv("PATH", str(tmp_path))
        result = run_pipeline(self._supported_graph())
        assert result["step"] == "cosimulate"
        assert "needs iverilog, vvp, gcc" in result["error"]
        assert "synthesise" not in result["steps"]

    def test_rtl_that_is_not_its_model_is_never_synthesised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The simulator builds a circuit with one weight halved, everything around it is real.

        A compiler that emits the wrong network would look the same to the comparison.
        """
        real = shutil.which("iverilog")
        script = (
            '#!/bin/sh\nfor file in "$@"; do case "$file" in *.v)\n'
            '  sed -i s/sh000000080/sh000000040/ "$file";; esac; done\n'
            f"exec '{real}' \"$@\"\n"
        )
        program_before(tmp_path / "bin", monkeypatch, "iverilog", script)
        result = run_pipeline(self._supported_graph())

        assert result["step"] == "cosimulate"
        assert result["steps"]["cosimulate"]["rtl_matches_bit_true_model"] is False
        assert "does not reproduce its bit-true model" in result["error"]
        assert "synthesise" not in result["steps"]
