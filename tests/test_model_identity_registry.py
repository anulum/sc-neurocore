# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Identity registry contract: every class resolves unambiguously

"""Contract tests for the canonical model identity registry."""

from __future__ import annotations

import importlib
import re
from collections import Counter
from pathlib import Path

import pytest

from sc_neurocore.neurons import model_identity
from sc_neurocore.neurons.model_identity import (
    NETWORK_IDENTITIES,
    REQUIRED_BACKENDS,
    ModelIdentityError,
    catalogue_counts,
    identity_registry,
    iter_source_catalogue,
    public_fidelity_bindings,
    resolve_identity,
    schema_for_class,
)
from sc_neurocore.neurons.model_taxonomy import _COMPATIBILITY_ALIASES, classified_models
from sc_neurocore.neurons.models import _CLASS_TO_MODULE
from sc_neurocore.neurons.schema_module_aliases import class_for_schema, module_for_schema
from tests.model_catalogue_installation import CatalogueInstallation, catalogue_installation

_SCHEMA_DIR = Path(model_identity.__file__).resolve().parent / "model_schemas"
#: The descriptor that the cases change.
_ADEX = "model_descriptors/AdExNeuron.toml"
#: The line that opens the table of the public page.
_ROWS = "_PUBLIC_FIDELITY_ROWS: dict[str, tuple[str, PublicStatus]] = {"


def test_every_registered_class_and_alias_has_exactly_one_identity() -> None:
    """Tier 1: registry keys are the registered classes plus the import aliases."""
    registry = identity_registry()
    expected = set(_CLASS_TO_MODULE) | set(_COMPATIBILITY_ALIASES)
    assert set(registry) == expected
    assert all(record.class_name == name for name, record in registry.items())


def test_identity_kinds_follow_the_declared_rules() -> None:
    """SC classes are compatibility identities; aliases resolve; others count."""
    registry = identity_registry()
    for name, record in registry.items():
        if name in _COMPATIBILITY_ALIASES:
            assert record.kind == "api-alias"
            assert record.canonical_class == _COMPATIBILITY_ALIASES[name]
            assert not record.counts_in_source_catalogue
        elif name.startswith("SC"):
            assert record.kind == "sc-compatibility"
            assert record.source.doi == ""
            assert not record.counts_in_source_catalogue
        else:
            assert record.kind in {"source-literature", "project-original"}
            assert record.counts_in_source_catalogue
            assert record.canonical_class == name
        if record.kind == "source-literature":
            assert record.source.basis in {"doi", "url", "citation-unlocated"}
        if record.kind == "project-original":
            assert record.source.basis == "project-specification"


def test_source_catalogue_excludes_aliases_and_sc_identities() -> None:
    """The source count is the registry minus SC identities; aliases never count."""
    counts = catalogue_counts()
    sc_classes = [name for name in _CLASS_TO_MODULE if name.startswith("SC")]
    assert counts.registered == len(_CLASS_TO_MODULE)
    assert counts.sc_compatibility == len(sc_classes)
    assert counts.api_aliases == len(_COMPATIBILITY_ALIASES)
    assert counts.source_catalogue == len(_CLASS_TO_MODULE) - len(sc_classes)
    assert counts.source_catalogue == counts.source_literature + counts.project_original
    assert counts.remaining_source == counts.source_catalogue - counts.polyglot_complete_source
    assert {record.class_name for record in iter_source_catalogue()} == {
        name for name in _CLASS_TO_MODULE if not name.startswith("SC")
    }


def test_every_schema_stem_binds_to_exactly_one_class() -> None:
    """No schema profile is silently unowned or claimed twice."""
    registry = identity_registry()
    stems = {path.stem for path in _SCHEMA_DIR.iterdir() if path.suffix in {".toml", ".json"}}
    owners: dict[str, str] = {}
    for record in registry.values():
        for profile in record.schema_profiles:
            assert profile.stem not in owners, f"{profile.stem} bound twice"
            owners[profile.stem] = record.class_name
    assert set(owners) == stems
    assert catalogue_counts().schema_profiles == len(stems)


def test_alias_resolves_to_its_canonical_identity() -> None:
    """Historical import names resolve without becoming catalogue rows."""
    for alias, canonical in _COMPATIBILITY_ALIASES.items():
        assert resolve_identity(alias).class_name == canonical
        assert alias in identity_registry()[canonical].aliases
    with pytest.raises(ModelIdentityError):
        resolve_identity("NoSuchNeuronAnywhere")


def test_taxonomy_classifies_every_counted_and_sc_identity() -> None:
    """Every registered class carries a family; aliases inherit their target's."""
    registry = identity_registry()
    for name in _CLASS_TO_MODULE:
        assert registry[name].family, f"{name} has no taxonomy family"
    assert classified_models() == set(_CLASS_TO_MODULE)
    for alias, canonical in _COMPATIBILITY_ALIASES.items():
        assert registry[alias].family == registry[canonical].family


def test_public_bindings_name_registered_classes_and_unique_labels() -> None:
    """Public fidelity rows bind to registered classes with unique labels."""
    bindings = public_fidelity_bindings()
    labels = [label for label, _status in bindings.values()]
    assert len(labels) == len(set(labels))
    assert set(bindings) <= set(_CLASS_TO_MODULE)
    registry = identity_registry()
    for name, (label, status) in bindings.items():
        assert registry[name].public_label == label
        assert registry[name].public_status == status
    for name, record in registry.items():
        if name in bindings:
            continue
        if record.kind == "api-alias":
            assert record.public_status == "alias"
        elif record.kind == "sc-compatibility":
            assert record.public_status == "unlisted"
        else:
            assert record.public_status == "remaining"


def test_strict_promotion_carries_an_explicit_revalidation_status() -> None:
    """Every promoted identity is receipt-bound or explicitly not revalidated."""
    registry = identity_registry()
    counts = catalogue_counts()
    promoted = [r for r in registry.values() if r.public_status == "polyglot-complete"]
    assert promoted, "no promoted identities bound"
    for record in promoted:
        assert record.revalidation in {"receipt-bound", "not-revalidated"}
    promoted_source = [r for r in promoted if r.counts_in_source_catalogue]
    assert counts.polyglot_complete_source == len(promoted_source)
    assert counts.polyglot_complete_sc == len(promoted) - len(promoted_source)
    assert counts.receipt_bound_complete + counts.not_revalidated_complete == len(promoted_source)
    for record in registry.values():
        if record.public_status != "polyglot-complete":
            assert record.revalidation == "not-completed"


def test_missing_gates_are_explicit_rows_not_omissions() -> None:
    """Open evidence gates are named per identity; nothing is dropped silently."""
    registry = identity_registry()
    known = {
        "source-locator",
        "schema-dsl-profile",
        "descriptor",
        "independent-source-validation",
        "rtl-compile",
        "cosim",
        "synthesis",
        "timing",
        "formal-equivalence",
        "ppa",
    } | {f"backend:{name}" for name in REQUIRED_BACKENDS}
    for record in registry.values():
        assert set(record.missing_gates) <= known, record.class_name
        assert len(record.missing_gates) == len(set(record.missing_gates))
        if record.kind == "api-alias":
            assert record.missing_gates == ()
        else:
            assert "descriptor" not in record.missing_gates, (
                f"{record.class_name} lacks a descriptor"
            )


def test_missing_gates_follow_the_descriptor_claims(tmp_path: Path) -> None:
    """A claimed facet clears its gate, and a facet that the descriptor does not claim keeps it."""
    catalogue = catalogue_installation(tmp_path)
    committed = catalogue.identities()["answer"]["AdExNeuron"]["missing_gates"]
    assert committed == ["timing", "formal-equivalence", "ppa"]
    signed = "[silicon]\ntiming_closed = true\nformally_equivalent = true\nppa_signed = true\n"
    catalogue.replace(_ADEX, "[silicon]\n", signed)
    assert catalogue.identities()["answer"]["AdExNeuron"]["missing_gates"] == []


def test_a_descriptor_without_claims_misses_every_gate(tmp_path: Path) -> None:
    """A source that nobody can locate is the first of the gates that stay open."""
    catalogue = catalogue_installation(tmp_path)
    descriptor = catalogue.file(_ADEX)
    claims = descriptor.read_text(encoding="utf-8").partition("[backends.python]")[0]
    descriptor.write_text(claims, encoding="utf-8")
    catalogue.replace(_ADEX, 'doi = "10.1152/jn.00686.2005"\n', "")
    record = catalogue.identities()["answer"]["AdExNeuron"]
    assert record["kind"] == "source-literature"
    assert record["missing_gates"] == [
        "source-locator",
        *(f"backend:{name}" for name in REQUIRED_BACKENDS),
        "independent-source-validation",
        "rtl-compile",
        "cosim",
        "synthesis",
        "timing",
        "formal-equivalence",
        "ppa",
    ]


def test_network_identities_import_and_name_a_registered_cell() -> None:
    """Network-level identities exist in code and point at a registered cell."""
    assert NETWORK_IDENTITIES
    for network in NETWORK_IDENTITIES:
        module = importlib.import_module(network.module)
        assert hasattr(module, network.class_name)
        assert network.cell_identity in _CLASS_TO_MODULE
        assert network.kind == "sc-compatibility" or not network.class_name.startswith("SC")
    assert catalogue_counts().network_identities == len(NETWORK_IDENTITIES)


def _expect_refusal(catalogue: CatalogueInstallation, message: str) -> None:
    """Check that no registry is built and that the reason names what is wrong."""
    answer = catalogue.identities()
    assert answer.get("error") == "ModelIdentityError", answer
    assert re.search(message, answer["text"]), answer["text"]


def test_an_unchanged_installation_gives_the_registry_of_the_checkout(tmp_path: Path) -> None:
    """The refusals below come from the one change that each case makes."""
    names = catalogue_installation(tmp_path).identities()["answer"]
    assert set(names) == set(identity_registry())
    assert names["AdExNeuron"]["schemas"] == ["adex"]


def test_sc_identity_with_a_literature_doi_is_rejected(tmp_path: Path) -> None:
    """A count-neutral SC identity carrying a DOI is ambiguous and fails closed."""
    catalogue = catalogue_installation(tmp_path)
    descriptor = "model_descriptors/SCLapicqueLIFNeuron.toml"
    catalogue.replace(descriptor, 'doi = ""', 'doi = "10.1000/fake"')
    _expect_refusal(catalogue, "SCLapicqueLIFNeuron.*10.1000/fake")


def test_public_binding_to_an_unregistered_class_is_rejected(tmp_path: Path) -> None:
    """A page row bound to an unknown class is an error, not a dropped row."""
    catalogue = catalogue_installation(tmp_path)
    catalogue.enter("model_identity.py", _ROWS, '"GhostNeuron": ("Ghost", "remaining"),')
    _expect_refusal(catalogue, "GhostNeuron")


def test_unbound_schema_stem_is_rejected(tmp_path: Path) -> None:
    """A schema stem that joins no registered class fails instead of vanishing."""
    catalogue = catalogue_installation(tmp_path)
    catalogue.file("model_schemas/orphan_profile_stem.toml").touch()
    _expect_refusal(catalogue, "'orphan_profile_stem' joins no registered class")


def test_schema_for_class_separates_identities_sharing_a_module() -> None:
    """A retained SC identity never inherits the source profile of its module."""
    assert schema_for_class("LapicqueNeuron") == "lapicque"
    assert schema_for_class("SCLapicqueLIFNeuron") == "sc_lapicque_lif"
    assert schema_for_class("PerfectIntegratorNeuron") == "perfect_integrator"
    assert schema_for_class("SCInclusivePerfectIntegratorNeuron") == "sc_perfect_integrator"
    assert schema_for_class("KilincBhattMapNeuron") == schema_for_class(
        "SCAdaptiveThresholdMapNeuron"
    )
    with pytest.raises(ModelIdentityError):
        schema_for_class("NoSuchNeuronAnywhere")


def test_a_schema_stem_shared_by_several_classes_of_one_module_is_rejected(tmp_path: Path) -> None:
    """A module stem alone cannot say which of its classes a schema describes."""
    shared = sorted(
        module
        for module, classes in Counter(_CLASS_TO_MODULE.values()).items()
        if classes > 1 and class_for_schema(module) is None and module_for_schema(module) == module
    )
    assert shared, "the catalogue has modules holding more than one class"
    catalogue = catalogue_installation(tmp_path)
    schema = catalogue.file(f"model_schemas/{shared[0]}.toml")
    assert not schema.exists()
    schema.touch()
    _expect_refusal(catalogue, "joins more than one registered class")


def test_an_alias_table_entry_naming_an_unregistered_class_is_rejected(tmp_path: Path) -> None:
    """The table that joins a schema to a class is held to the registry as well."""
    catalogue = catalogue_installation(tmp_path)
    table = "SCHEMA_TO_CLASS: dict[str, str] = {"
    catalogue.enter("schema_module_aliases.py", table, '"ghost_profile": "GhostNeuron",')
    catalogue.file("model_schemas/ghost_profile.toml").touch()
    _expect_refusal(catalogue, "names unregistered class 'GhostNeuron'")


def test_a_missing_schema_directory_binds_no_profile(tmp_path: Path) -> None:
    """Without the schemas every model keeps its identity and none has a schema."""
    names = catalogue_installation(tmp_path, withheld=["model_schemas"]).identities()["answer"]
    assert set(names) == set(identity_registry())
    assert not any(record["schemas"] for record in names.values())


@pytest.mark.parametrize(
    ("provenance", "basis", "kind"),
    [
        ('url = "https://example.org/model"', "url", "source-literature"),
        ('paper_title = "A model of a neuron"', "citation-unlocated", "source-literature"),
        ('authors = "Smith, J."', "citation-unlocated", "source-literature"),
        (
            'authors = ["SC-NeuroCore contributors"]',
            "project-specification",
            "project-original",
        ),
    ],
)
def test_the_source_basis_follows_what_the_provenance_locates(
    tmp_path: Path, provenance: str, basis: str, kind: str
) -> None:
    """The descriptor's provenance decides how the source is located and whose the model is."""
    catalogue = catalogue_installation(tmp_path)
    before, _, after = catalogue.file(_ADEX).read_text(encoding="utf-8").partition("[provenance]")
    rest = after.partition("[state.v]")[2]
    changed = f"{before}[provenance]\n{provenance}\n\n[state.v]{rest}"
    catalogue.file(_ADEX).write_text(changed, encoding="utf-8")
    record = catalogue.identities()["answer"]["AdExNeuron"]
    assert (record["basis"], record["kind"]) == (basis, kind)


@pytest.mark.parametrize("damaged", [False, True])
def test_a_class_without_a_readable_descriptor_has_no_provenance_and_is_not_revalidated(
    tmp_path: Path, damaged: bool
) -> None:
    """An absent descriptor and a damaged one leave the model what its code says, and no more."""
    catalogue = catalogue_installation(tmp_path, withheld=() if damaged else [_ADEX])
    if damaged:
        catalogue.file(_ADEX).write_text("not = [toml", encoding="utf-8")
    assert identity_registry()["AdExNeuron"].revalidation == "receipt-bound"
    assert catalogue.identities()["answer"]["AdExNeuron"] == {
        "schemas": ["adex"],
        "kind": "project-original",
        "basis": "project-specification",
        "revalidation": "not-revalidated",
        "missing_gates": ["descriptor"],
    }


def test_one_public_label_bound_to_two_classes_is_rejected(tmp_path: Path) -> None:
    """A row of the public page belongs to one class."""
    rows = public_fidelity_bindings()
    class_name, (label, status) = next(iter(rows.items()))
    other = next(name for name in sorted(_CLASS_TO_MODULE) if name not in rows)
    catalogue = catalogue_installation(tmp_path)
    catalogue.enter("model_identity.py", _ROWS, f'"{other}": ("{label}", "{status}"),')
    _expect_refusal(catalogue, f"bound to both {other} and {class_name}")


@pytest.mark.parametrize(
    ("alias", "canonical", "message"),
    [
        ("GhostAlias", "GhostNeuron", "resolves to unregistered class 'GhostNeuron'"),
        ("AdExNeuron", "LapicqueNeuron", "is also a registered catalogue class"),
    ],
)
def test_an_alias_that_cannot_stand_for_one_class_is_rejected(
    tmp_path: Path, alias: str, canonical: str, message: str
) -> None:
    """An import alias names one registered class and is none itself."""
    catalogue = catalogue_installation(tmp_path)
    catalogue.enter("model_taxonomy.py", "_COMPATIBILITY_ALIASES = {", f'"{alias}": "{canonical}",')
    _expect_refusal(catalogue, message)
