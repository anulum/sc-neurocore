# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCoSimulation from former test_cosim_emitters.py

"""Focused suite: TestCoSimulation from former test_cosim_emitters.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.bit_true_cosim_support import _verilog_trace
from tests.cosim_emitters_support import (
    _COSIM_MODELS,
    _INPUT_CURRENT,
    _N_STEPS,
)
from tests.cosim_support import (
    _python_spike_count,
    _verilog_spike_count,
    _verilog_spike_count_q1616,
    HAS_IVERILOG,
)


def _baseline_count(model: str, steps: int, current: float) -> int:
    """Use the wider word required by the Izhikevich voltage equation."""
    count = _verilog_spike_count_q1616 if model == "izhikevich" else _verilog_spike_count
    return count(model, steps, current)


@pytest.mark.skipif(not HAS_IVERILOG, reason="Icarus Verilog not available")
class TestCoSimulation:
    """Python ↔ Verilog co-simulation: validate spike behaviour equivalence."""

    @pytest.mark.parametrize("model_name", _COSIM_MODELS)
    def test_both_produce_spikes(self, model_name: str) -> None:
        """Verify both implementations produce non-zero spike output."""
        py_spikes = _python_spike_count(model_name, _N_STEPS, _INPUT_CURRENT)
        vlog_spikes = _baseline_count(model_name, _N_STEPS, _INPUT_CURRENT)

        # Both should spike (model is being driven with sufficient current)
        assert py_spikes > 0, f"Python {model_name} produced 0 spikes"
        assert vlog_spikes > 0, f"Verilog {model_name} produced 0 spikes"

    @pytest.mark.parametrize("model_name", _COSIM_MODELS)
    def test_spike_count_accuracy(self, model_name: str) -> None:
        """Check the 200-step spike count at the documented operating point."""
        py_spikes = _python_spike_count(model_name, _N_STEPS, _INPUT_CURRENT)
        vlog_spikes = _baseline_count(model_name, _N_STEPS, _INPUT_CURRENT)

        assert py_spikes > 0, f"Python {model_name} must spike"
        assert vlog_spikes > 0, f"Verilog {model_name} must spike"

        gap = abs(py_spikes - vlog_spikes)
        gap_pct = gap / max(py_spikes, 1) * 100
        print(
            f"\n  Co-sim {model_name}: Python={py_spikes}, Verilog={vlog_spikes}, "
            f"gap={gap} ({gap_pct:.1f}%)"
        )

        assert gap == 0, (
            f"Spike count differs by {gap_pct:.1f}% "
            f"(model={model_name}, Python={py_spikes}, Verilog={vlog_spikes})"
        )

    @pytest.mark.parametrize("model_name", _COSIM_MODELS)
    def test_no_current_no_spikes(self, model_name: str) -> None:
        """Check spontaneous events at the same precision used for driven runs."""
        py_spikes = _python_spike_count(model_name, 50, 0.0)
        vlog_spikes = _baseline_count(model_name, 50, 0.0)

        assert py_spikes == 0, f"Python {model_name} spiked with zero current"
        assert vlog_spikes == 0, f"Verilog {model_name} spiked with zero current"

    def test_python_sim_is_deterministic(self) -> None:
        """Verify Python simulation is deterministic across runs."""
        a = _python_spike_count("lif", _N_STEPS, _INPUT_CURRENT)
        b = _python_spike_count("lif", _N_STEPS, _INPUT_CURRENT)
        assert a == b

    def test_verilog_sim_is_deterministic(self) -> None:
        """Verify Verilog simulation is deterministic across runs."""
        a = _verilog_spike_count("lif", _N_STEPS, _INPUT_CURRENT)
        b = _verilog_spike_count("lif", _N_STEPS, _INPUT_CURRENT)
        assert a == b


@pytest.mark.parametrize(
    ("profile", "fraction", "mode"),
    [
        ("lif", 8, "v2"),
        ("lapicque", 8, "v2"),
        ("sc_lapicque_lif", 8, "v2"),
        ("quadratic_if", 8, "v2"),
        ("izhikevich", 16, "v2"),
        ("resonate_fire", 8, "v2"),
        ("perfect_integrator", 8, "v2"),
        ("perfect_integrator", 16, "v2"),
        ("resonate_fire", 16, "v2"),
        ("lapicque", 8, "lut-v1"),
        ("resonate_fire", 8, "lut-v1"),
        ("resonate_fire", 16, "lut-v1"),
    ],
)
def test_guide_event_vectors(profile: str, fraction: int, mode: str, tmp_path: Path) -> None:
    """Reproduce each published count and event mismatch from independently reset runs."""
    guide = Path(__file__).resolve().parents[1] / "docs/guides/cosimulation_guide.md"
    lines = guide.read_text(encoding="utf-8").splitlines()
    currents = (0, 1, 5, 10, 20, 50)
    assert "| Schema | Format | " + " | ".join(f"I={i}" for i in currents) + " |" in lines
    label = f"Q{fraction}.{fraction}" + (" lut-v1" if mode == "lut-v1" else "")
    cells = [f"`{profile}`", label]
    for current in currents:
        model = UniversalNeuron.from_schema(profile)
        rows = _verilog_trace(
            model.to_equation_neuron(),
            "guide",
            current,
            200,
            2 * fraction,
            fraction,
            tmp_path,
            function_lowering=mode,
        )
        expected = [model.step(I=current) for _ in range(200)]
        observed = [int(row[0]) for row in rows]
        differences = sum(a != b for a, b in zip(expected, observed, strict=True))
        if (profile, fraction, mode) == ("resonate_fire", 16, "v2"):
            assert observed == expected
        cells.append(f"{sum(expected)}/{sum(observed)}/{differences}")
    assert "| " + " | ".join(cells) + " |" in lines


@pytest.mark.parametrize(
    ("profile", "current", "steps"),
    [
        ("escape_rate", 40, 64),
        ("fitzhugh_rinzel", 1, 512),
        ("glif", 40, 64),
        ("pernarowski", 1, 64),
        ("poisson", 100, 128),
    ],
)
def test_guide_lowering(profile: str, current: int, steps: int, tmp_path: Path) -> None:
    """Check the published Q16.16 differences and every v2 event position."""
    model = UniversalNeuron.from_schema(profile)
    expected = [model.step(I=current) for _ in range(steps)]
    cells = [f"`{profile}`", str(current), str(steps), str(sum(expected))]
    for mode in ("lut-v1", "v2"):
        neuron = UniversalNeuron.from_schema(profile).to_equation_neuron()
        rows = _verilog_trace(
            neuron, "guide", current, steps, 32, 16, tmp_path, function_lowering=mode
        )
        observed = [int(row[0]) for row in rows]
        if mode == "v2":
            assert observed == expected
        cells.append(str(sum(a != b for a, b in zip(expected, observed, strict=True))))
    guide = Path(__file__).resolve().parents[1] / "docs/guides/cosimulation_guide.md"
    assert "| " + " | ".join(cells) + " |" in guide.read_text(encoding="utf-8").splitlines()
