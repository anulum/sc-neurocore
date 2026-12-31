# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (generator) from former test_model_descriptor.py

"""The generator of declarative model descriptors."""

from __future__ import annotations

import py_compile
from pathlib import (
    Path,
)

import pytest

import sc_neurocore.neurons.models
from sc_neurocore.neurons.descriptor_generator import (
    generate_descriptor,
    generate_descriptor_payload,
)
from tests.model_catalogue_installation import catalogue_installation


def test_generate_descriptor_reads_real_fields_and_provenance() -> None:
    """The generator reads code fields and carries over curated provenance."""
    payload = generate_descriptor_payload("AdExNeuron")
    assert payload["metadata"]["class_name"] == "AdExNeuron"
    # ``b`` is the adaptation increment parameter, not a state variable.
    assert "b" in payload["parameters"]
    assert list(payload["state"]) == ["v", "w"]
    # Non-numeric Literal fields (integrator choice) are not numeric parameters.
    assert "integrator" not in payload["parameters"]
    # Provenance carried over from the curated v1 schema.
    assert payload["provenance"]["doi"] == "10.1152/jn.00686.2005"
    # Family/category are filled from the curated taxonomy.
    assert payload["metadata"]["family"] == "Integrate-and-Fire"
    assert payload["metadata"]["category"] == "integrate-and-fire"
    # Curation-only fields with no source are left empty, never fabricated.
    assert payload["metadata"]["intended_use"] == []
    assert all(p["unit"] == "" for p in payload["parameters"].values())


def test_generate_descriptor_handles_non_dataclass_model() -> None:
    """The generator introspects plain (non-dataclass) model constructors."""
    descriptor = generate_descriptor("HybridFisherPosnerLIFNeuron")
    param_names = {p.name for p in descriptor.parameters}
    assert "tau_m" in param_names
    assert descriptor.class_name == "HybridFisherPosnerLIFNeuron"


@pytest.mark.parametrize(
    "class_name",
    ["", "_HiddenNeuron", "../AdExNeuron", "models/AdExNeuron", "AdExNeuron.toml"],
)
def test_generator_rejects_non_public_class_names_before_registry_lookup(
    class_name: str,
) -> None:
    """Descriptor generation fails closed before accepting path-like class names."""
    with pytest.raises(ValueError, match="public Python identifier"):
        generate_descriptor_payload(class_name)


def test_generator_reports_unknown_public_model_as_registry_miss() -> None:
    """Valid public identifiers that are absent from the registry remain registry misses."""
    with pytest.raises(KeyError, match="NotRegisteredNeuron"):
        generate_descriptor_payload("NotRegisteredNeuron")


def test_generator_preserves_missing_v1_schema_fallback(tmp_path: Path) -> None:
    """A model with no curated v1 schema still yields an honest generated descriptor."""
    schemas = ["model_schemas/adex.toml", "model_schemas/adex.json"]
    payload = catalogue_installation(tmp_path, withheld=schemas).descriptor("AdExNeuron")["answer"]
    assert payload["metadata"]["class_name"] == "AdExNeuron"
    assert payload["provenance"] == {}
    assert generate_descriptor_payload("AdExNeuron")["provenance"] != {}


def test_generator_propagates_malformed_v1_schema(tmp_path: Path) -> None:
    """Malformed curated schemas must fail the corpus refresh instead of being hidden."""
    catalogue = catalogue_installation(tmp_path)
    catalogue.file("model_schemas/adex.toml").write_text("not = [toml", encoding="utf-8")
    assert catalogue.descriptor("AdExNeuron")["error"] == "TOMLDecodeError"


_PLAIN = '''
class SyntheticPlainNeuron:
    """A plain model whose constructor has more than numeric parameters."""

    def __init__(
        self, tau=1.0, *args, gain=2.0, _hidden=3.0, enabled=True, label="demo", **kwargs
    ):
        self.tau, self.gain, self.enabled, self.label = tau, gain, enabled, label
'''


def test_generator_filters_plain_constructor_fields_from_registry_module(tmp_path: Path) -> None:
    """Plain constructors keep numeric public defaults and skip non-parameters."""
    catalogue = catalogue_installation(tmp_path)
    catalogue.register("SyntheticPlainNeuron", "synthetic_plain", _PLAIN)
    payload = catalogue.descriptor("SyntheticPlainNeuron")["answer"]
    assert payload["parameters"] == {
        "tau": {"default": 1.0, "unit": "", "meaning": ""},
        "gain": {"default": 2.0, "unit": "", "meaning": ""},
    }
    assert payload["state"] == {}


def test_generator_keeps_empty_structure_when_plain_signature_is_unavailable(
    tmp_path: Path,
) -> None:
    """Uninspectable plain classes do not receive invented descriptor fields."""
    catalogue = catalogue_installation(tmp_path)
    source = 'class BadSignatureNeuron:\n    __signature__ = "not-a-signature"\n'
    catalogue.register("BadSignatureNeuron", "synthetic_bad_signature", source)
    payload = catalogue.descriptor("BadSignatureNeuron")["answer"]
    assert payload["parameters"] == {}
    assert payload["state"] == {}


def test_generator_treats_unavailable_source_as_no_dynamic_state(tmp_path: Path) -> None:
    """An installation that ships compiled modules alone leaves the state to the field names."""
    catalogue = catalogue_installation(tmp_path, withheld=["models/adex.py"])
    source = Path(sc_neurocore.neurons.models.__path__[0]) / "adex.py"
    py_compile.compile(str(source), str(catalogue.file("models/adex.pyc")), "<none>", doraise=True)
    payload = catalogue.descriptor("AdExNeuron")["answer"]
    assert list(payload["state"]) == ["v", "w"]
    assert "b" in payload["parameters"]


def test_generator_handles_source_without_class_definition(tmp_path: Path) -> None:
    """The recorded first line of a class may lead to something else, and then its names decide.

    Python reads the source of a class from this line since release 3.13. An earlier one searches for the class by its
    name and finds it; the descriptor is the same.
    """
    source = (
        "from dataclasses import dataclass\n\n\ndef helper():\n    return None\n\n\n"
        "@dataclass\nclass MisplacedNeuron:\n    v: float = -65.0\n    w: float = 0.0\n    b: float = 1.0\n\n"
        "    def step(self, current):\n        self.v += current\n        self.w += self.b\n\n\n"
        "MisplacedNeuron.__firstlineno__ = 4\n"
    )
    catalogue = catalogue_installation(tmp_path)
    catalogue.register("MisplacedNeuron", "synthetic_misplaced", source)
    payload = catalogue.descriptor("MisplacedNeuron")["answer"]
    assert list(payload["state"]) == ["v", "w"]
    assert "b" in payload["parameters"]


@pytest.mark.parametrize(
    ("class_name", "method", "dt"),
    [
        ("GLMNeuron", "map", 1.0),
        ("ParallelSpikingNeuron", "map", 1.0),
        ("TwoCompartmentLIFNeuron", "map", 1.0),
        ("SCResettingParallelSpikingNeuron", "map", 1.0),
        ("SCExponentialTwoCompartmentLIFNeuron", "map", 1.0),
        ("SCLeakyTwoCompartmentLIFNeuron", "euler", 1.0),
    ],
)
def test_schema_less_models_keep_declared_integration_contracts(
    class_name: str, method: str, dt: float
) -> None:
    """Schema-less models keep declared integration contracts."""
    payload = generate_descriptor_payload(class_name)
    assert payload["integration"] == {"dt": dt, "method": method}


def test_schema_less_compatibility_parameters_are_not_reclassified_as_state() -> None:
    """Schema-less compatibility parameters are not reclassified as state."""
    exponential = generate_descriptor_payload("SCExponentialTwoCompartmentLIFNeuron")
    leaky = generate_descriptor_payload("SCLeakyTwoCompartmentLIFNeuron")
    resetting = generate_descriptor_payload("SCResettingParallelSpikingNeuron")
    for payload in (exponential, leaky):
        assert "theta" in payload["parameters"]
        assert "dt" in payload["parameters"]
        assert "theta" not in payload["state"]
    assert "kernel_size" in resetting["parameters"]
    assert "kernel_size" not in resetting["state"]


@pytest.mark.parametrize(
    ("source_class", "compatibility_class", "source_parameters", "compatibility_parameters"),
    [
        (
            "LapicqueNeuron",
            "SCLapicqueLIFNeuron",
            {"v_threshold", "capacitance", "series_resistance", "polarization_resistance"},
            {"v_rest", "v_reset", "v_threshold", "tau", "resistance"},
        ),
        (
            "QuadraticIFNeuron",
            "SCSymmetricQuadraticIFNeuron",
            {"v_reset", "v_peak"},
            {"v_reset", "v_peak"},
        ),
    ],
)
def test_source_and_sc_compatibility_descriptors_keep_distinct_profiles(
    source_class: str,
    compatibility_class: str,
    source_parameters: set[str],
    compatibility_parameters: set[str],
) -> None:
    """Count-bearing source descriptors never inherit inactive SC profile fields."""
    source = generate_descriptor_payload(source_class)
    compatibility = generate_descriptor_payload(compatibility_class)

    assert set(source["parameters"]) == source_parameters
    assert set(compatibility["parameters"]) == compatibility_parameters


def test_quadratic_if_source_descriptor_uses_latham_numeric_profile() -> None:
    """The count-bearing QIF descriptor follows the named Latham source constructor."""
    source = generate_descriptor_payload("QuadraticIFNeuron")
    compatibility = generate_descriptor_payload("SCSymmetricQuadraticIFNeuron")

    assert source["parameters"]["v_reset"]["default"] == -3.0
    assert source["parameters"]["v_peak"]["default"] == pytest.approx(31.0 / 3.0)
    assert source["integration"] == {
        "dt": 0.05,
        "method": "exact_held_current_riccati_flow",
    }
    assert compatibility["integration"] == {
        "dt": 0.01,
        "method": "exact_held_current_riccati_flow",
    }


def test_theta_descriptor_uses_runtime_exact_flow_not_rtl_euler_method() -> None:
    """Keep production-software and fixed-point compiler contracts distinct."""
    payload = generate_descriptor_payload("ThetaNeuron")
    assert payload["integration"] == {
        "dt": 0.01,
        "method": "exact_held_drive_phase_flow",
    }
