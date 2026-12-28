# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio offers and compiles only formats a model fits

"""Studio offers a Q-format only where the model's RTL holds the model.

The catalogue models, their schemas and the compile resolution are the
production ones.
"""

from __future__ import annotations

import pytest

from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from sc_neurocore.studio.model_catalogue import get_model_detail
from sc_neurocore.studio.model_compile_configuration import resolve_model_compile_configuration
from sc_neurocore.studio.model_cosim import run_model_cosim
from sc_neurocore.studio.model_numeric_contracts import (
    STUDIO_Q_FORMATS,
    bit_true_mirrored,
    studio_numeric_contracts,
)


def test_every_candidate_format_has_a_contract_in_order() -> None:
    """Preserve Studio format ordering across the public numeric contracts."""
    contracts = studio_numeric_contracts(UniversalNeuron.from_schema("adex"))
    assert tuple(contracts) == STUDIO_Q_FORMATS == ("Q8.8", "Q16.16")
    assert [contract.q_format for contract in contracts.values()] == ["Q8.8", "Q16.16"]
    assert [contract.representable for contract in contracts.values()] == [False, True]


def test_a_model_no_candidate_can_hold_is_offered_no_format() -> None:
    """Its clip bound of 1e6 exceeds even Q16.16, which tops out below 32768."""
    detail = get_model_detail("SCClippedRationalRecoveryMapNeuron")
    assert detail is not None
    configuration = detail["compile_configuration"]
    assert (configuration["q_formats"], configuration["default_q_format"]) == ([], None)
    refusal = configuration["numeric_contracts"]["Q16.16"]["refusal"]
    assert "parameter clip_bound=1000000.0 becomes 16960.0" in refusal
    with pytest.raises(ValueError, match="Q16.16 cannot hold this neuron"):
        resolve_model_compile_configuration(
            {"model_name": "SCClippedRationalRecoveryMapNeuron", "q_format": "Q16.16"}
        )


def test_a_format_studio_does_not_compile_at_is_refused() -> None:
    """Reject a format outside the Studio compilation menu."""
    with pytest.raises(
        ValueError, match=r"Q4\.12 is not one Studio compiles at \(Q8\.8, Q16\.16\)"
    ):
        resolve_model_compile_configuration({"model_name": "AdExNeuron", "q_format": "Q4.12"})


def test_the_compile_refuses_a_format_that_would_wrap_the_model() -> None:
    """Refuse an AdEx capacitance that cannot be encoded in Q8.8."""
    with pytest.raises(ValueError, match="parameter C=200.0 becomes -56.0"):
        resolve_model_compile_configuration({"model_name": "AdExNeuron", "q_format": "Q8.8"})


def test_a_unit_factor_beyond_the_range_refuses_the_format() -> None:
    """Refuse Brunel-Wang at Q8.8, where the factor from pA to nA would turn negative."""
    with pytest.raises(ValueError, match="literal equation k1=1000.0 becomes -24.0"):
        resolve_model_compile_configuration({"model_name": "BrunelWangNeuron", "q_format": "Q8.8"})
    configuration = resolve_model_compile_configuration(
        {"model_name": "BrunelWangNeuron", "q_format": "Q16.16"}
    )
    assert configuration.numeric_contract.representable is True


def test_parameter_overrides_are_checked_not_the_defaults() -> None:
    """A slider value the format cannot hold refuses the compile at that value."""
    with pytest.raises(ValueError, match="parameter C=40000.0 becomes"):
        resolve_model_compile_configuration(
            {"model_name": "AdExNeuron", "q_format": "Q16.16", "params": {"C": 40000.0}}
        )


def test_the_compile_evidence_carries_the_contract_it_was_built_under() -> None:
    """Expose the evaluated capacitance and selected format in the public record."""
    configuration = resolve_model_compile_configuration(
        {"model_name": "AdExNeuron", "q_format": "Q16.16"}
    )
    evidence = configuration.to_public_dict()
    contract = evidence["numeric_contract"]
    assert isinstance(contract, dict)
    assert (contract["q_format"], contract["representable"]) == ("Q16.16", True)
    assert evidence["q_format"] == "Q16.16"
    assert contract == configuration.numeric_contract.to_public_dict()
    capacitance = next(q for q in contract["quantities"] if q["name"] == "C")
    assert (capacitance["rtl_value"], capacitance["status"]) == (200.0, "exact")


def test_co_simulation_is_offered_only_where_a_bit_true_kernel_mirrors_the_rtl() -> None:
    """Studio admits the Poisson Euler trial and retains its integrator boundary."""
    detail = get_model_detail("PoissonNeuron")
    assert detail is not None
    configuration = detail["compile_configuration"]
    assert configuration["q_formats"] == ["Q16.16"]
    assert configuration["cosim_integrators"] == ["euler"]
    schema = configuration["schema_name"]
    assert bit_true_mirrored(schema, "euler", "Q16.16") is True
    escape = get_model_detail("EscapeRateNeuron")
    assert escape is not None
    assert escape["compile_configuration"]["cosim_integrators"] == []
    assert bit_true_mirrored("adex", "euler", "Q16.16") is True


def test_event_only_poisson_replays_the_selected_seed_after_reset() -> None:
    """Verify both Studio schedules against compiled C, including the mid-run reset."""
    configuration = resolve_model_compile_configuration(
        {"model_name": "PoissonNeuron", "q_format": "Q16.16", "params": {"seed": 123}}
    )
    execution = run_model_cosim(configuration, current=500.0, n_steps=64)
    assert execution.report["bit_exact"] is True
    assert execution.reference_trace == execution.rtl_trace
    assert execution.stress_reference_trace == execution.stress_rtl_trace
    assert execution.stress_rtl_trace[32:48] == execution.rtl_trace[:16]
    assert {tuple(row) for row in execution.rtl_trace} == {(0,), (1,)}
    assert "RNG_SEED = 16'h007b" in execution.rtl_source


def test_a_derived_divisor_the_format_rounds_to_zero_refuses_the_format() -> None:
    """(1/tau_v - 1/tau_inh)**2 = 0.0025 is zero at Q8.8: the RTL would divide by zero."""
    detail = get_model_detail("AlphaNeuron")
    assert detail is not None
    configuration = detail["compile_configuration"]
    assert configuration["q_formats"] == ["Q16.16"]
    refusal = configuration["numeric_contracts"]["Q8.8"]["refusal"]
    assert "divisor equation v: (1.0 / tau_v - 1.0 / tau_inh)" in refusal
