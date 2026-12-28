# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Discrete map time-step admission

"""Check when a map actually stores a time step in each hardware target."""

from __future__ import annotations

import pytest

from sc_neurocore.compiler.equation_compiler import compile_to_datapath, compile_to_verilog
from sc_neurocore.compiler.equation_ir_compiler import compile_to_ir
from sc_neurocore.compiler.hardware_numeric_contract import hardware_numeric_contract
from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.refusals import AuthoredRefusal
from tests.engine_requirement import require_engine

require_engine()


@pytest.mark.parametrize("dt", [0.001, 128.0])
@pytest.mark.parametrize("rng", [None, "lfsr16", "philox"])
def test_map_without_time_scale_uses_no_dt_word(dt: float, rng: str | None) -> None:
    """An unused step cannot prevent emission or change the discrete update."""

    def build(step: float) -> EquationNeuron:
        """Use a direct probability or omit the threshold entirely."""
        if rng is None:
            return EquationNeuron({"v": "v + I"}, method="map", dt=step)
        return EquationNeuron(
            {"v": "v + I"},
            method="map",
            dt=step,
            detection="poisson",
            probability_expression="0.5",
            threshold_rng=rng,
            rng_seed=7,
        )

    model, reference = build(dt), build(1.0)
    report = hardware_numeric_contract(model, QFormat.from_string("Q8.8"))
    assert report.representable
    assert all(item.kind != "time_step" for item in report.quantities)
    assert compile_to_verilog(model) == compile_to_verilog(reference)
    assert compile_to_datapath(model) == compile_to_datapath(reference)
    assert compile_to_ir(model).graph.emit_sv() == compile_to_ir(reference).graph.emit_sv()
    for language in ("c", "rust"):
        assert generate_bittrue_kernel_from_neuron(
            model, language=language
        ) == generate_bittrue_kernel_from_neuron(reference, language=language)


@pytest.mark.parametrize("rng", ["lfsr16", "philox"])
@pytest.mark.parametrize("dt", [0.001, 128.0])
def test_escape_rate_map_still_encodes_time_step(rng: str, dt: float) -> None:
    """The rate-to-probability conversion consumes dt even for a map."""
    model = EquationNeuron(
        {"v": "v + I"},
        method="map",
        dt=dt,
        detection="escape_rate",
        rate_expression="0.5 + v",
        threshold_rng=rng,
    )
    report = hardware_numeric_contract(model, QFormat.from_string("Q8.8"))
    assert any(item.kind == "time_step" and item.name == "dt" for item in report.blocking)
    for emit in (compile_to_verilog, compile_to_datapath, compile_to_ir):
        with pytest.raises(AuthoredRefusal, match=rf"time step dt={dt} .*signed Q8.8"):
            emit(model)
    for language in ("c", "rust"):
        with pytest.raises(AuthoredRefusal, match=rf"time step dt={dt} .*signed Q8.8"):
            generate_bittrue_kernel_from_neuron(model, language=language)


@pytest.mark.parametrize("rng", ["lfsr16", "philox"])
def test_valid_escape_rate_map_observes_dt(rng: str) -> None:
    """A valid time scale must survive lowering and affect the trial on every target."""

    def outputs(step: float) -> tuple[str, ...]:
        """Generate the five targets for a map driven by the same rate."""
        model = EquationNeuron(
            {"v": "v + I"},
            method="map",
            dt=step,
            detection="escape_rate",
            rate_expression="0.5 + v",
            threshold_rng=rng,
            rng_seed=7,
        )
        report = hardware_numeric_contract(model, QFormat.from_string("Q8.8"))
        assert report.representable
        assert [q.rtl_value for q in report.quantities if q.kind == "time_step"] == [step]
        return (
            compile_to_verilog(model),
            compile_to_datapath(model),
            compile_to_ir(model).graph.emit_sv(),
            generate_bittrue_kernel_from_neuron(model, language="c"),
            generate_bittrue_kernel_from_neuron(model, language="rust"),
        )

    for half, whole in zip(outputs(0.5), outputs(1.0), strict=True):
        assert half != whole
