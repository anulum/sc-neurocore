# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Wheel-only Studio model discovery, dispatch and replay

"""Exercise the Python-only wheel with real models and damaged packaged metadata."""

from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from importlib.util import find_spec
import os
from pathlib import Path

import pytest

from sc_neurocore.neurons.models.gated_lif import GatedLIFNeuron
from sc_neurocore.studio import model_catalogue as catalogue
from sc_neurocore.studio.experiment_spec import resolve_model_experiment, run_experiment
from sc_neurocore.studio.models import simulate_model
from sc_neurocore.studio.model_capabilities import model_capabilities
from sc_neurocore.studio.replay_notebook import model_citation
from sc_neurocore.studio.state_layout import declared_state
from sc_neurocore.studio.model_run_contract import ModelInputError

_PACKAGE = Path.cwd() / "installed/sc_neurocore"
_NEURONS = _PACKAGE / "neurons"


@pytest.fixture(autouse=True)
def require_wheel() -> None:
    """Never alter a checkout or an existing installation when running these cases."""
    assert os.environ.get("STUDIO_TEST_EXTRACTED_WHEEL") == str(_PACKAGE.parent)
    assert _PACKAGE.resolve() == _PACKAGE
    assert Path(catalogue.__file__).resolve() == _PACKAGE / "studio/model_catalogue.py"
    assert find_spec("sc_neurocore_engine") is None


def test_discrete_model_falls_back_with_its_original_clock() -> None:
    """Default dispatch must reach the real Python model if the optional bridge is absent."""
    reference = GatedLIFNeuron()
    events = [index for index in range(10) if reference.step(0.6)]
    assert 0 < len(events) < 10
    result = simulate_model("GatedLIFNeuron", current=0.6, duration=10.0)
    assert result["effective_inputs"]["backend"] == "python"
    assert result["spikes"] == events
    assert result["raw"]["spike_times_ms"] == [index + 1 for index in events]


def test_swapped_descriptor_cannot_supply_another_models_identity() -> None:
    """A valid descriptor for a different class must never drive catalogue controls."""
    folder = _NEURONS / "model_descriptors"
    path = folder / "HuberBraunNeuron.toml"
    original = path.read_bytes()
    try:
        path.write_bytes((folder / "AdExNeuron.toml").read_bytes())
        with pytest.raises(catalogue.ModelMetadataError, match="HuberBraunNeuron"):
            catalogue.get_model_detail("HuberBraunNeuron")
        with pytest.raises(ModelInputError, match="descriptor identity mismatch"):
            simulate_model("HuberBraunNeuron", {"seed": 0}, duration=1.0)
    finally:
        path.write_bytes(original)


@pytest.mark.parametrize("read", [model_capabilities, model_citation, declared_state])
def test_swapped_descriptor_cannot_supply_hardware_state_or_citations(
    read: Callable[[str], object],
) -> None:
    """Independent consumers must also refuse metadata belonging to a different model."""
    folder = _NEURONS / "model_descriptors"
    path = folder / "HuberBraunNeuron.toml"
    original = path.read_bytes()
    try:
        path.write_bytes((folder / "AdExNeuron.toml").read_bytes())
        with pytest.raises(ModelInputError, match="descriptor identity mismatch"):
            read("HuberBraunNeuron")
    finally:
        path.write_bytes(original)


def test_missing_and_unreadable_resources_have_distinct_outcomes() -> None:
    """A missing descriptor allows introspection but missing code and corrupt data fail."""
    folder = _NEURONS / "model_descriptors"
    broken = folder / "HuberBraunNeuron.toml"
    lost = folder / "StochasticIFNeuron.toml"
    absent = folder / "JansenRitUnit.toml"
    implementation = _NEURONS / "models/jansen_rit.py"
    originals = {p: p.read_bytes() for p in (broken, lost, absent, implementation)}
    try:
        broken.write_bytes(b"[metadata")
        with pytest.raises(catalogue.ModelMetadataError, match="descriptor.*HuberBraunNeuron"):
            catalogue.get_model_detail("HuberBraunNeuron")
        broken.write_bytes(originals[broken])
        absent.unlink()
        implementation.unlink()
        with pytest.raises(catalogue.ModelMetadataError, match="classify.*JansenRitUnit"):
            catalogue.get_model_detail("JansenRitUnit")
        lost.unlink()
        detail = catalogue.get_model_detail("StochasticIFNeuron")
        assert detail is not None and detail["dt"] == 1.0
        assert detail["clock"] == {"unit": "ms", "mode": "adjustable"}
        assert detail["parameter_kinds"]["seed"] == "int"
        result = run_experiment(
            resolve_model_experiment(
                {"name": detail["name"], "dt": detail["dt"], "seed": 0, "duration": 2.0}
            )
        )
        assert result["n_steps"] == 2
        assert result["experiment"]["randomness"]["seed"] == 0
    finally:
        for path, data in originals.items():
            path.write_bytes(data)


def test_packaged_integrators_require_a_list_and_keep_the_default() -> None:
    """An optional list may omit the default but a malformed list cannot enable compilation."""
    path = _NEURONS / "model_schemas/adex.toml"
    original = path.read_bytes()
    options = b'integrator_options = ["euler", "rk4", "rosenbrock"]'
    assert options in original
    try:
        path.write_bytes(original.replace(options, b'integrator_options = ["rk4", "rk4"]'))
        detail = catalogue.get_model_detail("AdExNeuron")
        assert detail is not None
        assert detail["readiness"]["verified"]["source"] == "sealed"
        assert detail["compile_configuration"]["integrators"] == ["euler", "rk4"]
        path.write_bytes(original.replace(options, b"integrator_options = 17"))
        malformed = catalogue.get_model_detail("AdExNeuron")
        assert malformed is not None and malformed["compile_configuration"] is None
        path.write_bytes(b"extensions = 17\n" + original.replace(b"[extensions]", b"[archived]"))
        invalid_table = catalogue.get_model_detail("AdExNeuron")
        assert invalid_table is not None and invalid_table["compile_configuration"] is None
    finally:
        path.write_bytes(original)


def test_json_only_installation_binds_the_actual_schema() -> None:
    """When TOML is absent the experiment must identify the JSON it actually loaded."""
    schema = _NEURONS / "model_schemas/adex.toml"
    original = schema.read_bytes()
    try:
        schema.unlink()
        spec = resolve_model_experiment({"name": "AdExNeuron", "duration": 1.0})
        assert (
            spec.public["model"]["schema_sha256"]
            == sha256(schema.with_suffix(".json").read_bytes()).hexdigest()
        )
    finally:
        schema.write_bytes(original)


def test_misfiled_module_is_visible_as_invalid_in_the_installed_catalogue() -> None:
    """Reject a descriptor with the right class name but a different implementation."""
    path = _NEURONS / "model_descriptors/HuberBraunNeuron.toml"
    original = path.read_bytes()
    try:
        path.write_bytes(original.replace(b'module = "huber_braun"', b'module = "adex"'))
        with pytest.raises(ModelInputError, match="descriptor identity mismatch"):
            resolve_model_experiment({"name": "HuberBraunNeuron", "seed": 0, "duration": 1.0})
        path.write_bytes(
            original.replace(b'module = "huber_braun"', b'module = "other.huber_braun"')
        )
        with pytest.raises(ModelInputError, match="descriptor identity mismatch"):
            simulate_model("HuberBraunNeuron", {"seed": 0}, duration=1.0)
        rows = {row["name"]: row for row in catalogue.list_models()}
        assert rows["HuberBraunNeuron"]["metadata_state"] == "invalid"
        assert rows["AdExNeuron"]["metadata_state"] != "invalid"
    finally:
        path.write_bytes(original)


def test_missing_generator_register_is_named_in_the_installed_run() -> None:
    """Expose a missing register in both the layout and receipt of the damaged wheel."""
    path = _NEURONS / "model_descriptors/PoissonNeuron.toml"
    original = path.read_bytes()
    healthy = simulate_model("PoissonNeuron", duration=2.0)
    assert healthy["state_layout"]["complete"] is True
    try:
        path.write_bytes(
            original + b'\n[state.recovery]\ninit = 0.0\nunit = "ms"\nmeaning = "recovery timer"\n'
        )
        result = simulate_model("PoissonNeuron", duration=2.0)
        layout = result["state_layout"]
        by_name = {item["name"]: item for item in layout["variables"]}
        assert layout["complete"] is False
        assert by_name["recovery"]["observable"] is False
        reason = "not an attribute of the model instance"
        assert by_name["recovery"]["reason"] == reason
        assert "recovery" not in result["states"]
        assert result["raw"]["states"] == healthy["raw"]["states"]
        assert {"name": "recovery", "reason": reason} in (
            result["effective_inputs"]["state_recording"]["excluded"]
        )
    finally:
        path.write_bytes(original)
