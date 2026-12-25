# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused Studio model catalogue contracts

"""Focused descriptor-backed model catalogue contracts."""

from pathlib import Path

from sc_neurocore.neurons.model_catalogue import descriptor_snapshot, load_descriptor_payload
from tests.studio_linked_installation import run_in_installation
from tests.studio_model_descriptor_installation import installation_with_descriptors
from sc_neurocore.studio.models import _introspected_summary
from typing import cast
from sc_neurocore.studio.models import get_model_detail
from sc_neurocore.studio.models import list_models
from sc_neurocore.studio.models import model_facets
from .studio_model_catalogue_support import (
    _adex_summary,
)


def test_list_models_serves_declared_family_and_provenance() -> None:
    """The browse entry carries the curated family and citeable provenance."""
    summary = _adex_summary()
    assert summary["family"] == "Integrate-and-Fire"
    assert summary["category"] == "Integrate-and-Fire"
    assert summary["category_slug"] == "integrate-and-fire"
    assert summary["category_source"] == "declared"
    provenance = cast(dict[str, object], summary["provenance"])
    assert provenance["doi"] == "10.1152/jn.00686.2005"


def test_summary_exposes_completeness_tier_and_evidence_kind() -> None:
    """Kernel tiers and evidence kinds follow the descriptor curation."""
    by_name = {m["name"]: m for m in list_models()}
    adex = by_name["AdExNeuron"]
    # AdEx is engineering-verified (python+rust + golden trace) → kernel tier 3.
    assert adex["tier"] == 3
    assert adex["evidence_kind"] == "measured"
    expif = by_name["ExpIFNeuron"]
    assert expif["family"] == "Integrate-and-Fire"
    assert expif["integration_method"] == "rk4"
    assert expif["evidence_kind"] == "measured"
    fhn = by_name["FitzHughNagumoNeuron"]
    assert fhn["tier"] == 3
    assert fhn["evidence_kind"] == "measured"
    lapicque = by_name["LapicqueNeuron"]
    # Lapicque now carries python+rust backends with a golden trace → kernel tier 3.
    assert lapicque["tier"] == 3
    assert lapicque["evidence_kind"] == "measured"


def test_summary_exposes_dual_readiness_axes() -> None:
    """The catalogue list carries both the science (S0-S5) and silicon axes."""
    adex = _adex_summary()
    # The full science axis never sits below the legacy kernel tier.
    assert cast(int, adex["science_tier"]) >= cast(int, adex["tier"])
    assert adex["science_label"] == f"S{adex['science_tier']}"
    # S5: S3 kernel + dynamics_faithful + class-validated parity evidence.
    assert adex["science_tier"] == 5
    assert adex["science_label"] == "S5"
    # AdEx has schema→RTL cosim plus a checked coarse-synthesis report.
    assert adex["silicon_tier"] == 2
    assert adex["silicon_label"] == "H2"


def test_summary_exposes_studio_consumption_contract() -> None:
    """Every browse entry carries the descriptor facts required by Studio."""
    models = list_models()
    required = {
        "validation_metric",
        "integration_method",
        "terminal_silicon_tier",
        "terminal_reason",
    }
    assert all(required <= set(model) for model in models)

    adex = _adex_summary()
    assert adex["validation_metric"] == "parity"
    assert adex["integration_method"] == "euler"
    assert adex["terminal_silicon_tier"] == "H2"
    assert adex["terminal_reason"] == (
        "Q16.16 co-simulation, coarse synthesis, and bounded reset/event formal safety are "
        "complete; timing, PPA, board, device, physical silicon, and universal formal "
        "equivalence remain open."
    )


def test_introspected_summary_defaults_to_below_readiness() -> None:
    """A descriptor-less catalogue entry reports S0 and no silicon tier."""
    summary = _introspected_summary("AdExNeuron")
    assert summary["science_tier"] == 0
    assert summary["science_label"] == "S0"
    assert summary["silicon_tier"] is None
    assert summary["silicon_label"] == "none"
    assert summary["validation_metric"] == "none"
    assert summary["integration_method"] == "unknown"
    assert summary["terminal_silicon_tier"] == ""
    assert "Descriptor unavailable" in cast(str, summary["terminal_reason"])


def test_detail_readiness_block_is_auditable() -> None:
    """Model detail exposes the dual-axis readiness with its evidence facets."""
    detail = get_model_detail("AdExNeuron")
    assert detail is not None
    readiness = cast(dict[str, object], detail["readiness"])
    assert readiness["science_label"] == f"S{readiness['science_tier']}"
    assert readiness["science_tier"] == 5
    assert readiness["silicon_tier"] == 2
    assert readiness["silicon_label"] == "H2"
    # Perfect: S5 plus declared terminal H-tier (H2) is met via synth evidence.
    assert readiness["is_perfect"] is True
    validation = cast(dict[str, object], readiness["validation"])
    assert validation["metric"] == "parity"
    assert validation["dynamics_faithful"] is True
    silicon = cast(dict[str, object], readiness["silicon"])
    assert silicon["compiles"] is True
    assert silicon["cosim_validated"] is True
    assert silicon["clock_mhz"] is None


def test_no_model_falls_into_an_other_bucket() -> None:
    """Every model now declares a real family — the 'Other' bucket is gone."""
    categories = {str(m["category"]) for m in list_models()}
    assert "Other" not in categories
    assert all(m["category_source"] == "declared" for m in list_models())


def test_get_model_detail_serves_descriptor_parameters_and_dynamics() -> None:
    """Model detail serves the descriptor parameters and dynamics verbatim."""
    detail = get_model_detail("AdExNeuron")
    assert detail is not None
    param = detail["params"][0]
    assert set(param) >= {"name", "default", "unit", "range", "meaning"}
    assert "v" in detail["dynamics"]
    assert any(b["name"] == "python" for b in detail["backends"])
    assert detail["family"] == "Integrate-and-Fire"


def test_expif_detail_exposes_source_receipt_and_profile_split() -> None:
    """ExpIF detail exposes its source receipt and profile split."""
    detail = get_model_detail("ExpIFNeuron")
    assert detail is not None
    reproducibility = cast(dict[str, object], detail["reproducibility"])
    assert str(reproducibility["reference_config"]).endswith(
        "reference_receipts/expif_fourcaud_trocme_2003.json"
    )
    assert "source profile" in cast(dict[str, str], detail["dynamics"])["v"]


def test_lapicque_detail_exposes_source_receipt_and_no_reset_boundary() -> None:
    """Lapicque detail exposes its source receipt and no-reset boundary."""
    detail = get_model_detail("LapicqueNeuron")
    assert detail is not None
    reproducibility = cast(dict[str, object], detail["reproducibility"])
    assert str(reproducibility["reference_config"]).endswith(
        "reference_receipts/lapicque_1907.json"
    )
    dynamics = cast(dict[str, str], detail["dynamics"])
    assert "first candidate" in dynamics["excited"]
    assert "strength_duration" in dynamics
    assert detail["silicon_label"] == "H2"
    assert cast(dict[str, object], detail["readiness"])["terminal_silicon_tier"] == "H2"


def test_model_detail_exposes_measured_golden_trace_digest_variants() -> None:
    """Studio clients can verify every typed platform-compatible trace digest."""
    detail = get_model_detail("ChialvoMapNeuron")
    assert detail is not None
    reproducibility = cast(dict[str, object], detail["reproducibility"])
    assert reproducibility["golden_trace_sha256"] == (
        "ccd95d8035517d0684efbc35c60a1e0769954a77f54b77b3aecdf5d8d5352ff4"
    )
    assert reproducibility["golden_trace_sha256_variants"] == []


def test_model_facets_cover_the_whole_catalogue() -> None:
    """Facet counts partition the whole catalogue on every axis."""
    facets = model_facets()
    assert facets["total"] == len(list_models())
    assert sum(f["count"] for f in facets["families"]) == facets["total"]
    families = {f["family"] for f in facets["families"]}
    assert "Cerebellar" in families
    assert "Integrate-and-Fire" in families
    # The measured behaviour facet is present and ordered most-common first.
    behaviors = facets["behaviors"]
    assert all({"tag", "count"} <= set(entry) for entry in behaviors)
    counts = [entry["count"] for entry in behaviors]
    assert counts == sorted(counts, reverse=True)
    # Dual-axis discovery counts cover the whole catalogue exactly once each.
    science_tiers = cast(dict[str, int], facets["science_tiers"])
    silicon_tiers = cast(dict[str, int], facets["silicon_tiers"])
    assert sum(science_tiers.values()) == facets["total"]
    assert sum(silicon_tiers.values()) == facets["total"]
    assert all(label.startswith("S") for label in science_tiers)
    assert "none" in silicon_tiers or any(label.startswith("H") for label in silicon_tiers)


def test_introspected_fallback_flags_inferred_category() -> None:
    """A model without a descriptor falls back to an inferred category."""
    summary = _introspected_summary("AdExNeuron")
    assert summary["category_source"] == "inferred"
    assert summary["name"] == "AdExNeuron"
    assert summary["n_params"] >= 1


def test_summary_and_facets_expose_verified_tiers_next_to_declared() -> None:
    """Verified (receipt-bound) tiers never exceed the declared tiers."""
    models = list_models()
    for model in models:
        assert model["verified_science_label"] == f"S{model['verified_science_tier']}"
        assert cast(int, model["verified_science_tier"]) <= cast(int, model["science_tier"])
        verified_h = model["verified_silicon_tier"]
        declared_h = model["silicon_tier"]
        assert verified_h is None or (
            declared_h is not None and cast(int, verified_h) <= cast(int, declared_h)
        )
    lapicque = next(model for model in models if model["name"] == "LapicqueNeuron")
    assert lapicque["verified_science_label"] == "S5"
    assert lapicque["verified_silicon_label"] == "H1"
    adex = _adex_summary()
    assert adex["verified_science_label"] == "S3"
    assert adex["verified_silicon_label"] == "none"
    facets = model_facets()
    assert sum(facets["verified_science_tiers"].values()) == facets["total"]
    assert sum(facets["verified_silicon_tiers"].values()) == facets["total"]
    assert "H1" in facets["verified_silicon_tiers"]


def test_detail_verified_block_names_every_facet_status() -> None:
    """The detail readiness block carries per-facet verification with receipts."""
    detail = get_model_detail("LapicqueNeuron")
    assert detail is not None
    verified = cast(dict[str, object], cast(dict[str, object], detail["readiness"])["verified"])
    assert verified["science_label"] == "S5"
    assert verified["silicon_label"] == "H1"
    facets = {str(row["facet"]): row for row in cast(list[dict[str, object]], verified["facets"])}
    assert facets["cosim"]["status"] == "bound"
    assert str(facets["cosim"]["receipt"]).startswith("LapicqueNeuron__cosim__")
    assert facets["synthesis"]["status"] == "located"
    assert facets["ppa"]["status"] == "not-declared"
    assert facets["class_validated"]["declared"] is True


_BUILD = """
import json
import sys
from pathlib import Path

from sc_neurocore.studio.model_catalogue import get_model_detail, list_models, ModelMetadataError

descriptor = Path(sys.argv[1])
reads: list[str] = []

def observe(event: str, args: tuple[object, ...]) -> None:
    '''Count real descriptor reads in the isolated interpreter.'''
    if event == "open" and args[0] == str(descriptor) and args[1] == "r":
        reads.append(str(descriptor))

sys.addaudithook(observe)
row = next(item for item in list_models() if item["name"] == "AdExNeuron")
build_reads = len(reads)
descriptor.write_text("[metadata", encoding="utf-8")
try:
    get_model_detail("AdExNeuron")
except ModelMetadataError:
    print(json.dumps({"row": row, "reads": build_reads}))
else:
    raise AssertionError("A detail request reused the old descriptor")
"""


def test_catalogue_reads_descriptor_once_and_detail_detects_later_damage(tmp_path: Path) -> None:
    """A listed model keeps its clock and identity, and a fresh detail detects damage."""
    source, descriptor = installation_with_descriptors(tmp_path / "installation", "AdExNeuron")
    result = run_in_installation(source, _BUILD, str(descriptor))
    assert result["row"]["module"] == "adex"
    assert result["row"]["dt"] == 0.1
    assert result["reads"] == 1


def test_descriptor_readers_keep_independent_metadata() -> None:
    """One reader editing nested metadata cannot change another reader's model identity."""
    with descriptor_snapshot():
        first = load_descriptor_payload("AdExNeuron")
        assert first is not None
        first["metadata"]["module"] = "other"
        second = load_descriptor_payload("AdExNeuron")
        assert second is not None
        assert second["metadata"]["module"] == "adex"
