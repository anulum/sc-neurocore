# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio rust integration batch simulate

"""Focused suite: TestRustBatchSimulate from former test_studio_rust_integration.py."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Never

import numpy as np
import pytest
from tests.studio_rust_integration_support import (
    _bridge_engine,
    _inner_engine,
)


class TestRustBatchSimulate:
    """The Rust batch simulator behind the Studio."""

    def test_batch_adex(self) -> None:
        """An AdEx batch run gives 1000 finite voltages."""
        sce = _inner_engine()
        current = np.full(1000, 500.0)
        r = sce.py_batch_simulate("AdEx", 1000, current)
        assert len(r["voltages"]) == 1000
        assert all(np.isfinite(r["voltages"]))

    def test_batch_hodgkin_huxley(self) -> None:
        """A Hodgkin-Huxley batch run gives 500 voltages and steps."""
        sce = _inner_engine()
        current = np.full(500, 15.0)
        r = sce.py_batch_simulate("HodgkinHuxley", 500, current)
        assert len(r["voltages"]) == 500
        assert r["n_steps"] == 500

    def test_batch_izhikevich(self) -> None:
        """An Izhikevich batch run spikes."""
        sce = _inner_engine()
        current = np.full(1000, 10.0)
        r = sce.py_batch_simulate("Izhikevich", 1000, current)
        spikes = r["spikes"].tolist()
        assert len(spikes) > 0, "Izhikevich with I=10 should spike"

    def test_batch_unsupported_model(self) -> None:
        """An unsupported model raises (the check accepts any exception)."""
        sce = _inner_engine()
        current = np.full(100, 10.0)
        with pytest.raises(Exception):
            sce.py_batch_simulate("NonexistentModel", 100, current)

    def test_model_simulate_uses_rust(self) -> None:
        """Rust fast path in simulate_model must use the maintained bridge."""
        _bridge_engine()
        from sc_neurocore.studio.models import _try_rust_simulate
        from sc_neurocore.studio.simulation import _make_current_trace

        I = _make_current_trace("constant", 500.0, 1000)
        result = _try_rust_simulate("AdExNeuron", 1000, I, 0.1)
        assert result is not None
        assert "states" in result
        assert "v" in result["states"]
        assert result["state_layout"]["recorded"] == ["v"]

    def test_catalogue_step_cap_survives_an_overflowing_ratio_with_native_execution(self) -> None:
        """Run the actual native backend for the capped prefix of a finite request."""
        _bridge_engine()
        from sc_neurocore.studio.models import simulate_model

        result = simulate_model("AdExNeuron", duration=1e308, current=10.0, max_steps=3)
        reference = _inner_engine().py_batch_simulate("AdExNeuron", 3, np.full(3, 10.0))
        assert result["effective_inputs"]["backend"] == "rust"
        assert result["effective_inputs"]["steps_truncated"] is True
        assert result["n_steps"] == 3
        assert result["raw"]["drive"] == [10.0] * 3
        assert result["raw"]["states"]["v"] == reference["voltages"].tolist()

    def test_constructor_contract_reads_integral_and_fractional_native_defaults(self) -> None:
        """Use unannotated PyO3 constructors to build and step real fixed and float neurons."""
        from sc_neurocore.studio.model_run_contract import model_parameter_contracts

        engine = _inner_engine()
        fixed_contracts = model_parameter_contracts(engine.FixedPointLif)
        assert fixed_contracts.overridable["data_width"].kind == "int"
        assert fixed_contracts.overridable["fraction"].default == 8
        assert fixed_contracts.overridable["v_threshold"].kind == "int"
        fixed = engine.FixedPointLif(v_threshold=128)
        assert fixed.step(0, 256, 64) == (0, 64)
        assert fixed.step(0, 256, 64) == (1, 0)

        contracts = model_parameter_contracts(engine.LapicqueNeuron)
        assert contracts.overridable["tau"].kind == "float"
        assert contracts.overridable["dt"].default == 1.0
        tau, resistance, dt = 12.5, 2.25, 0.125
        neuron = engine.LapicqueNeuron(tau=tau, resistance=resistance, threshold=2.0, dt=dt)
        expected = 0.0
        decay = math.exp(-dt / tau)
        for sample in (0.5, 0.25, 1.0):
            expected = expected * decay + resistance * sample * (1.0 - decay)
            assert neuron.step(sample) == 0
            assert neuron.get_state()["v"] == pytest.approx(expected)

    def test_constructor_contract_keeps_the_native_graph_handle_private(self) -> None:
        """Verify the actual builder result without advertising its ownership handle."""
        from sc_neurocore.studio.model_run_contract import model_parameter_contracts

        engine = _bridge_engine()
        builder = engine.ScGraphBuilder("contract_sample")
        sample = builder.input("current", "i16")
        builder.output("drive", sample)
        graph = builder.build()
        assert graph.verify() is None
        assert graph.name == "contract_sample"
        contract = model_parameter_contracts(type(graph))
        assert contract.overridable == {}
        assert contract.unsupported["_inner"] == "private model state is not an input"

    @pytest.mark.parametrize("is_on", [True, False], ids=["on-centre", "off-centre"])
    def test_constructor_contract_preserves_native_retinal_polarity(self, is_on: bool) -> None:
        """Keep the native boolean polarity out of the scalar tuning contract."""
        from sc_neurocore.neurons.models.direction_selective_rgc import DirectionSelectiveRGC
        from sc_neurocore.studio.model_run_contract import model_parameter_contracts

        native_type = _inner_engine().RustDirectionSelectiveRGC
        contract = model_parameter_contracts(native_type)
        assert "is_on" not in contract.overridable
        assert contract.unsupported["is_on"].startswith("non-numeric field")
        with pytest.raises(TypeError, match="bool"):
            native_type(is_on=int(is_on))

        native = native_type(is_on=is_on)
        reference = DirectionSelectiveRGC(is_on_centre=is_on)
        events = []
        for intensity, surround in ((8.0, 0.0), (8.0, 0.0), (0.0, 8.0), (0.0, 8.0)):
            event = native.step_rf(intensity, surround)
            events.append(event)
            assert event == reference.step_rf(intensity, surround)
            state = native.get_state()
            assert state["is_on_centre"] is is_on
            assert state["v"] == pytest.approx(reference.v)
        assert events == ([1, 0, 0, 0] if is_on else [0, 0, 0, 0])

    def test_model_simulation_refuses_nonfinite_native_voltage(self) -> None:
        """Preserve the first numerical failure from the actual batch backend."""
        _bridge_engine()
        from sc_neurocore.studio.model_run_contract import ModelSimulationFailure
        from sc_neurocore.studio.models import simulate_model

        with pytest.raises(ModelSimulationFailure) as refused:
            simulate_model("HodgkinHuxleyNeuron", duration=2.0, current=1e20)
        detail = refused.value.to_public_detail()
        assert detail["error"] == "model_simulation_failed"
        assert detail["model"] == "HodgkinHuxleyNeuron"
        assert detail["backend"] == "rust"
        assert detail["step"] == 0 and detail["time_ms"] == 0.0
        assert "state 'v' became non-finite" in str(detail["diagnostic"])

    @pytest.mark.skipif(
        sys.platform != "linux", reason="The probe uses Linux process memory limits."
    )
    def test_native_allocation_refusal_does_not_fall_back_to_python(self) -> None:
        """Keep the native failure cause and run the same model after restoring memory."""
        _bridge_engine()
        code = """
import os
import resource
from pathlib import Path

from sc_neurocore.studio.model_simulate import RustStudioBackendError, simulate_model

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
small_run = {"duration": 0.5, "current": 0.75}
before = simulate_model("AdExNeuron", **small_run)
assert before["effective_inputs"]["backend"] == "rust"
limits = resource.getrlimit(resource.RLIMIT_AS)
allocated = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")

# Allow space for the 800 kB drive but insufficient space for both native copies.
resource.setrlimit(resource.RLIMIT_AS, (allocated + 1_200_000, limits[1]))
try:
    simulate_model("AdExNeuron", duration=10_000.0, current=0.75)
except RustStudioBackendError as exc:
    assert "AdExNeuron" in str(exc)
    assert isinstance(exc.__cause__, MemoryError), repr(exc.__cause__)
    assert str(exc.__cause__) in {
        "current snapshot cannot be allocated", "voltage trace cannot be allocated"
    }
else:
    raise AssertionError("the run hid an allocation failure")
finally:
    resource.setrlimit(resource.RLIMIT_AS, limits)

after = simulate_model("AdExNeuron", **small_run)
assert after["effective_inputs"]["backend"] == "rust"
assert after["raw"] == before["raw"]
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            env=os.environ
            | {
                "MALLOC_MMAP_THRESHOLD_": "65536",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            },
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    @pytest.mark.parametrize(
        ("model", "variable"),
        [
            ("ThresholdLinearRateNeuron", "r"),
            ("SigmoidRateNeuron", "r"),
            ("AstrocyteModel", "ca"),
        ],
    )
    def test_catalogue_graded_models_retain_state_without_synthetic_spikes(
        self, model: str, variable: str
    ) -> None:
        """Keep the actual continuous trace when the native adapter thresholds it."""
        _bridge_engine()
        from sc_neurocore.studio.models import simulate_model

        duration_ms = 2000.0 if model == "AstrocyteModel" else 2.0
        result = simulate_model(model, current=10.0, duration=duration_ms, max_steps=4)
        reference = simulate_model(
            model, current=10.0, duration=duration_ms, max_steps=4, use_fast_path=False
        )
        assert result["spike_count"] == 0
        assert result["raw"]["states"][variable] == reference["raw"]["states"][variable]
        assert result["raw"]["states"][variable][-1] > 0.0
        assert result["final_state"] == reference["final_state"]
        assert result["effective_inputs"]["backend"] == "python"

    def test_catalogue_discrete_run_uses_python_when_engine_is_absent(self, tmp_path: Path) -> None:
        """Run a real discrete recurrence from an interpreter without the engine."""
        from studio.hosted.test_host_jobs_python_only import _python_without_engine

        checkout = Path(__file__).resolve().parents[1]
        python = _python_without_engine(tmp_path / "runtime")
        code = """
from importlib.util import find_spec

from sc_neurocore.neurons.models.gated_lif import GatedLIFNeuron
from sc_neurocore.studio.models import simulate_model

assert find_spec("sc_neurocore_engine") is None
reference = GatedLIFNeuron()
events = []
voltages = []
for index in range(6):
    if reference.step(0.4):
        events.append(index)
    voltages.append(reference.v)
result = simulate_model("GatedLIFNeuron", current=0.4, duration=6.0)
assert result["effective_inputs"]["backend"] == "python"
assert result["spikes"] == events
assert result["raw"]["states"]["v"] == voltages
assert result["final_state"]["v"] == reference.v
"""
        result = subprocess.run(
            [str(python), "-B", "-c", code],
            cwd=checkout,
            env=os.environ | {"PYTHONPATH": str(checkout / "src"), "PYTHONNOUSERSITE": "1"},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    def test_rust_path_names_nothing_for_an_undeclared_model(self) -> None:
        """The lane's export needs a declared name; `AdEx` has no declaration.

        The Rust factory accepts short aliases the Python contract layer does
        not know, and the payload used to place the lane's soma voltage under
        `states["v"]` beside a layout with no variables at all. The run
        contract refuses such a name before this point in production, so this
        drives the private boundary directly.
        """
        _bridge_engine()
        from sc_neurocore.studio.models import _try_rust_simulate
        from sc_neurocore.studio.simulation import _make_current_trace

        I = _make_current_trace("constant", 500.0, 100)
        result = _try_rust_simulate("AdEx", 100, I, 0.1)

        assert result is not None
        assert result["states"] == {}
        assert result["final_state"] == {}
        assert any("does not declare" in note for note in result["state_layout"]["custody_notes"])

    def test_model_simulate_returns_none_when_backend_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unavailable backend gives None."""
        import sc_neurocore.studio.model_simulate as simulate_mod
        import sc_neurocore.studio.models as mod

        def _unavailable() -> Never:
            raise mod.RustStudioBackendUnavailable("no bridge")

        # Patch the defining module — ``models`` is a thin re-export facade.
        monkeypatch.setattr(simulate_mod, "_load_rust_batch_simulate", _unavailable)
        current = np.full(10, 1.0)
        assert mod._try_rust_simulate("AdEx", 10, current, 0.1) is None

    def test_model_simulate_raises_on_runtime_backend_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A runtime backend failure raises the Rust backend error."""
        import sc_neurocore.studio.model_simulate as simulate_mod
        import sc_neurocore.studio.models as mod

        def _broken(_name: str, _n_steps: int, _current: np.ndarray[Any, Any]) -> Never:
            raise RuntimeError("ffi exploded")

        monkeypatch.setattr(simulate_mod, "_load_rust_batch_simulate", lambda: _broken)
        current = np.full(10, 1.0)
        with pytest.raises(mod.RustStudioBackendError, match="AdEx"):
            mod._try_rust_simulate("AdEx", 10, current, 0.1)
