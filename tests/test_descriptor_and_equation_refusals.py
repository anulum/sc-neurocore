# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Refusals of stochastic equations, model descriptors and reference traces

"""Stochastic equations, model descriptors and reference traces refuse what contradicts them."""

from __future__ import annotations

import math

import pytest

from sc_neurocore.neurons import descriptor_generator
from sc_neurocore.neurons._stochastic_threshold import (
    Lfsr16Threshold,
    lfsr16_advance,
    probability_to_lfsr16_threshold,
)
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.model_descriptor import (
    ModelDescriptorError,
    Reproducibility,
    parse_model_descriptor,
)
from tests.model_descriptor_support import _minimal_payload
from tests.model_catalogue_installation import catalogue_installation
from pathlib import Path


@pytest.mark.parametrize(
    ("operation", "match"),
    [
        (lambda: lfsr16_advance(True), "state"),
        (lambda: probability_to_lfsr16_threshold(math.nan), "probability"),
        (lambda: Lfsr16Threshold().restore(0), "state"),
    ],
)
def test_stochastic_threshold_rejects_invalid_direct_contracts(
    operation: object, match: str
) -> None:
    """Direct primitive calls reject invalid state and probability values."""
    with pytest.raises(ValueError, match=match):
        operation()  # type: ignore[operator]


@pytest.mark.parametrize(
    "overrides",
    [
        {"detection": "level", "rate_expression": "1.0"},
        {"detection": "level", "probability_expression": "0.5"},
        {
            "detection": "escape_rate",
            "rate_expression": "1.0",
            "probability_expression": "0.5",
        },
        {"detection": "poisson"},
        {"detection": "poisson", "probability_expression": "0.5", "rate_expression": "1.0"},
    ],
)
def test_equation_neuron_rejects_mismatched_stochastic_expressions(
    overrides: dict[str, object],
) -> None:
    """Detection modes accept only their own required stochastic expression."""
    with pytest.raises(ValueError):
        EquationNeuron(equations={"v": "0.0"}, state={"v": 0.0}, **overrides)


def test_equation_neuron_rejects_escape_detection_without_rate() -> None:
    """Escape-rate detection requires an explicit rate expression."""
    with pytest.raises(ValueError, match="requires rate_expression"):
        EquationNeuron(equations={"v": "0.0"}, detection="escape_rate")


def test_equation_neuron_rejects_nonpositive_stochastic_timestep() -> None:
    """Stochastic detection requires a finite positive integration timestep."""
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        EquationNeuron(
            equations={"v": "0.0"},
            detection="poisson",
            probability_expression="0.5",
            dt=0.0,
        )


def test_equation_neuron_rolls_back_state_when_integration_fails() -> None:
    """A stochastic neuron whose second sub-step leaves the number range keeps its state."""
    neuron = EquationNeuron(
        equations={"v": "v * v * v"},
        state={"v": 1.0e90},
        dt=1.0,
        substeps=2,
        detection="poisson",
        probability_expression="0.5",
    )
    with pytest.raises(ValueError, match="finite"):
        neuron.step()
    assert neuron.state == {"v": 1.0e90}


def test_equation_neuron_rejects_missing_stochastic_runtime() -> None:
    """A corrupted stochastic runtime fails before consuming probability."""
    neuron = EquationNeuron(
        equations={"v": "0.0"},
        detection="poisson",
        probability_expression="0.5",
    )
    neuron._stochastic_rng = None

    with pytest.raises(RuntimeError, match="runtime was not initialised"):
        neuron.step()


@pytest.mark.parametrize(
    ("detection", "expression", "dt", "match"),
    [
        ("escape_rate", "-1.0", 0.1, "escape rate"),
        ("escape_rate", "1e15", 2.0, "escape hazard"),
        ("poisson", "2.0", 0.1, "spike probability"),
    ],
)
def test_equation_neuron_rejects_invalid_stochastic_runtime_values(
    detection: str, expression: str, dt: float, match: str
) -> None:
    """Runtime rates, hazards, and probabilities remain finite and bounded."""
    keyword = "rate_expression" if detection == "escape_rate" else "probability_expression"
    neuron = EquationNeuron(
        equations={"v": "0.0"},
        detection=detection,
        dt=dt,
        **{keyword: expression},
    )
    if match == "escape hazard":
        neuron.dt = 1.0e308

    with pytest.raises(FloatingPointError, match=match):
        neuron.step()


def test_descriptor_helpers_fail_closed_on_uninspectable_classes() -> None:
    """Constructor and source-introspection failures never fabricate state."""

    class RequiresArgument:
        """A model that cannot be made without an argument."""

        def __init__(self, required: float) -> None:
            """Start at the given potential."""
            self.v = required

    assert descriptor_generator._instance_state_init(RequiresArgument, "v") is None
    assert descriptor_generator._is_mirror_field(int, "v") is False


def test_descriptor_generation_skips_curated_runtime_and_property_parameters(
    tmp_path: Path,
) -> None:
    """Curated parameters take precedence over inferred runtime state fields."""
    source = """
class SyntheticNeuron:
    @property
    def rng_state(self):
        return 7

    def step(self):
        self.v = 1.0
"""
    catalogue = catalogue_installation(tmp_path)
    catalogue.register("SyntheticNeuron", "synthetic", source)
    assert set(catalogue.descriptor("SyntheticNeuron")["answer"]["state"]) == {"rng_state"}
    schema = '[metadata]\nschema_version = 1\nname = "synthetic"\n[parameters]\nv = 1.0\nrng_state = 7.0\n'
    catalogue.file("model_schemas/synthetic.toml").write_text(schema, encoding="utf-8")
    assert catalogue.descriptor("SyntheticNeuron")["answer"]["state"] == {}


def test_descriptor_merge_preserves_curation_only_runtime_state() -> None:
    """A curated runtime-only state survives structural regeneration."""
    merged = descriptor_generator.merge_descriptor_payloads(
        {"state": {"v": {"init": -65.0, "unit": "mV"}}},
        {"metadata": {}, "parameters": {}, "state": {}},
    )

    assert merged["state"]["v"] == {"init": -65.0, "unit": "mV"}


def test_reproducibility_returns_variants_without_a_primary_digest() -> None:
    """The typed value object preserves variants for explicit diagnostics."""
    variants = ("b" * 64,)
    assert Reproducibility(golden_trace_sha256_variants=variants).golden_trace_digests == variants


def test_descriptor_parser_rejects_variants_without_primary_digest() -> None:
    """Parsed descriptors require a primary digest before measured variants."""
    payload = _minimal_payload()
    payload["reproducibility"] = {"golden_trace_sha256_variants": ["b" * 64]}

    with pytest.raises(ModelDescriptorError, match="require a primary digest"):
        parse_model_descriptor(payload)
