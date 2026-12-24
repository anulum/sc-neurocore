# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — model descriptor generator tests

"""Tests for the model descriptor corpus generator.

The generator renders every model's ``v2`` descriptor TOML. It must emit the SPDX
provenance header (so regenerated descriptors stay licence-compliant) and the committed
corpus must stay in sync with the model code.
"""

from __future__ import annotations

import inspect
from pathlib import Path
import shutil

import pytest

from sc_neurocore.neurons.model_catalogue import DESCRIPTOR_DIR
from tools import generate_model_descriptors as tool
from tools.header_year import FIRST_END_YEAR, dated_text, end_years, present_year

REPO = Path(__file__).resolve().parents[2]


def test_rendered_descriptor_carries_spdx_header() -> None:
    """Every rendered descriptor must begin with the seven-line SPDX provenance header."""
    rendered = tool.rendered_descriptor("HodgkinHuxleyNeuron")

    lines = rendered.splitlines()
    assert lines[0] == "# SPDX-License-Identifier: AGPL-3.0-or-later"
    assert lines[1] == "# Commercial license available"
    assert lines[6] == "# SC-NeuroCore — Source/config provenance header"
    assert lines[7] == ""  # blank line separates the header from the TOML body
    assert lines[8] == "[metadata]"


def test_committed_descriptor_corpus_is_in_sync(capsys: pytest.CaptureFixture[str]) -> None:
    """The committed descriptor corpus must match the generator output exactly."""
    assert tool.main(["--check"]) == 0
    count = len(tool.descriptor_identities())
    assert capsys.readouterr().out == f"descriptor corpus is in sync ({count} identities)\n"


def test_a_missing_and_a_changed_descriptor_are_named_and_written_anew(tmp_path: Path) -> None:
    """In a copy of the corpus, only the two files that differ from the code are written."""
    corpus = tmp_path / "model_descriptors"
    shutil.copytree(DESCRIPTOR_DIR, corpus)
    changed, missing = corpus / "HodgkinHuxleyNeuron.toml", corpus / "PoissonNeuron.toml"
    committed = {path: path.read_text(encoding="utf-8") for path in corpus.iterdir()}
    changed.write_text(committed[changed] + "\n# by hand\n", encoding="utf-8")
    missing.unlink()

    assert tool.check_corpus(corpus) == [
        "out-of-sync descriptor: HodgkinHuxleyNeuron",
        "missing descriptor: PoissonNeuron",
    ]
    before = present_year()
    assert tool.write_corpus(corpus) == 2
    for path, text in committed.items():
        written = path.read_text(encoding="utf-8")
        if path in (changed, missing):
            (year,) = end_years(written)
            assert before <= year <= present_year()
            text = dated_text(text, year)
        assert written == text, path.name


def test_compatibility_aliases_do_not_overwrite_canonical_descriptors() -> None:
    """The corpus writer visits each shared descriptor path exactly once."""
    assert "KilincBhattMapNeuron" not in tool.descriptor_identities()
    assert "SCAdaptiveThresholdMapNeuron" in tool.descriptor_identities()


def test_the_header_is_the_one_of_a_committed_descriptor() -> None:
    """The rendered header equals the committed one, apart from the year of the last change."""
    committed = (
        REPO / "src/sc_neurocore/neurons/model_descriptors/HodgkinHuxleyNeuron.toml"
    ).read_text(encoding="utf-8")
    header = tool.rendered_descriptor("HodgkinHuxleyNeuron").partition("\n\n")[0]
    assert dated_text(committed, FIRST_END_YEAR).startswith(header + "\n\n")


def test_map_descriptor_uses_schema_iteration_dt_without_public_dt_parameter() -> None:
    """A pure map inherits its unit iteration from the schema, not the ODE fallback."""
    from sc_neurocore.neurons.descriptor_generator import generate_descriptor
    from sc_neurocore.neurons.models.rulkov_map import RulkovMapNeuron

    descriptor = generate_descriptor("RulkovMapNeuron")

    assert "dt" not in inspect.signature(RulkovMapNeuron).parameters
    assert descriptor.dt == 1.0
    assert descriptor.integration_method == "map"


def test_schema_alias_and_event_only_integration_contracts_are_preserved() -> None:
    """Aliases and event-only schemas retain their authored integration semantics."""
    from sc_neurocore.neurons.descriptor_generator import generate_descriptor

    exp_if = generate_descriptor("ExpIFNeuron")
    mcculloch_pitts = generate_descriptor("McCullochPittsNeuron")
    poisson = generate_descriptor("PoissonNeuron")

    assert (exp_if.dt, exp_if.integration_method) == (0.02, "rk4")
    assert (mcculloch_pitts.dt, mcculloch_pitts.integration_method) == (1.0, "map")
    assert (poisson.dt, poisson.integration_method) == (1.0, "poisson_interval")


def test_hodgkin_huxley_descriptor_tracks_the_public_default_profile() -> None:
    """The separate RK4 compiler schema must not replace the Python runtime default."""
    from sc_neurocore.neurons.descriptor_generator import generate_descriptor
    from sc_neurocore.neurons.models.hodgkin_huxley import HodgkinHuxleyNeuron

    descriptor = generate_descriptor("HodgkinHuxleyNeuron")

    assert HodgkinHuxleyNeuron().integrator == "baseline_euler"
    assert descriptor.integration_method == "baseline_euler"


def test_dendritic_nmda_descriptor_names_its_runtime_integrator() -> None:
    """The descriptor names the RK4 path the class runs by default, as every backend lane does.

    The model has no v1 schema, so without its structural entry the generator wrote the
    generic ``euler`` default into the descriptor.
    """
    from sc_neurocore.neurons.descriptor_generator import generate_descriptor
    from sc_neurocore.neurons.models.dendritic_nmda import DendriticNMDANeuron

    descriptor = generate_descriptor("DendriticNMDANeuron")

    assert DendriticNMDANeuron().integrator == "rk4"
    assert descriptor.integration_method == "rk4"


#: The only classes whose descriptor may name another method than their
#: ``integrator`` default, with the method it names. AdEx's explicit Euler step is
#: ``baseline_euler`` in the class and ``euler`` in its v1 schema; the descriptor
#: keeps the schema's spelling because the AdEx benchmark record binds it. A new
#: structural method entry for a class with an ``integrator`` field must be added
#: here as well, or this test fails.
RUNTIME_INTEGRATOR_EXCEPTIONS = {"AdExNeuron": "euler"}


def test_every_descriptor_names_its_class_runtime_integrator() -> None:
    """A class that declares an integrator has that integrator's default as its descriptor's method.

    The expectation comes from the class and from this test's own exception table, not from
    the generator's structural entries, so a wrong method entry added there fails here.
    """
    import dataclasses

    from sc_neurocore.neurons import models
    from sc_neurocore.neurons.descriptor_generator import generate_descriptor

    checked: list[tuple[str, str, str]] = []
    for name in sorted(models.__all__):
        cls = getattr(models, name)
        if not dataclasses.is_dataclass(cls):
            continue
        fields = {field.name: field.default for field in dataclasses.fields(cls)}
        default = fields.get("integrator")
        if not isinstance(default, str):
            continue
        expected = RUNTIME_INTEGRATOR_EXCEPTIONS.get(name, default)
        checked.append((name, generate_descriptor(name).integration_method, expected))

    assert len(checked) == 21
    assert [entry for entry in checked if entry[1] != entry[2]] == []


def test_public_rng_state_properties_are_materialised() -> None:
    """Seeded stochastic descriptors expose replay state from their public property."""
    from sc_neurocore.neurons.descriptor_generator import generate_descriptor

    for model in ("EscapeRateNeuron", "PoissonNeuron"):
        state = {item.name: item.init for item in generate_descriptor(model).state}
        assert state["rng_state"] == 44257.0


def test_a_refresh_keeps_a_curated_case_that_sets_parameters() -> None:
    """A curated behaviour case keeps its ``[behaviour.parameters]`` through a corpus refresh.

    The Mihalas-Niebur cases set both current jumps, which the class leaves at 0, so that
    the jump terms act. A refresh regenerates the structural tables from the model code and
    merges the committed curation back. The cases must come out as committed, their
    parameters included, and the descriptor parser must read the same overrides from the
    refreshed text.
    """
    import tomllib

    from sc_neurocore.neurons.model_catalogue import load_descriptor_payload
    from sc_neurocore.neurons.model_descriptor import parse_model_descriptor

    committed = load_descriptor_payload("MihalasNieburNeuron")
    assert committed is not None
    with_parameters = [case for case in committed.get("behaviour", []) if case.get("parameters")]
    assert with_parameters, "the Mihalas-Niebur descriptor states no case that sets parameters"

    refreshed = tomllib.loads(tool.rendered_descriptor("MihalasNieburNeuron"))

    assert refreshed["behaviour"] == committed["behaviour"]
    read_back = parse_model_descriptor(refreshed).behaviour
    assert [dict(case.parameters) for case in read_back if case.parameters] == [
        case["parameters"] for case in with_parameters
    ]
