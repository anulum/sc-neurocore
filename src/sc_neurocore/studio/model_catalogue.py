# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio model catalogue metadata

"""Descriptor-driven model catalogue for Studio discovery UX."""

from __future__ import annotations

import hashlib
import logging
import threading
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

from sc_neurocore.neurons.descriptor_tiers import SILICON_RUNGS, completeness_tiers, is_perfect
from sc_neurocore.neurons.equation_builder import SUPPORTED_METHODS
from sc_neurocore.neurons.model_catalogue import descriptor_snapshot
from sc_neurocore.neurons.model_identity import identity_registry
from sc_neurocore.neurons.model_descriptor import (
    ModelDescriptor,
    descriptor_completeness_tier,
)
from sc_neurocore.neurons.model_profile import resolve_profile
from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.neurons.seed_domain import seed_domain
from sc_neurocore.neurons.universal_dsl import UniversalNeuron, load_schema
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.model_run_contract import (
    ModelInputError,
    ModelRunInputs,
    model_parameter_contracts,
    model_timestep_parameter,
    native_timestep_unit,
    resolve_model_run_inputs,
    validated_model_descriptor as load_descriptor,
    STUDIO_DEFAULT_DT_MS,
)
from sc_neurocore.studio.catalogue_readiness import ReceiptSnapshot, receipt_verified_detail
from sc_neurocore.studio.model_numeric_contracts import (
    bit_true_mirrored,
    studio_numeric_contracts,
)
from sc_neurocore.studio.readiness_seal import (
    SOURCE_RECEIPTS,
    build_seal,
    checkout_available,
    sealed_detail,
)
from sc_neurocore.studio.model_introspection import (
    _categorize,
    _classify_fields,
    _extract_dt,
    _fixed_step_attribute,
    _load_class,
)


def _evidence_kind(tier: int) -> str:
    """Map a completeness tier to the SCPN-Studio evidence modality."""
    if tier >= 3:
        return "measured"
    if tier == 2:
        return "curated"
    return ""


#: Per-entry metadata health. ``available`` is a declared descriptor;
#: ``unavailable`` is a real model whose descriptor is absent, described by code
#: introspection instead; ``invalid`` is a model whose metadata could not be
#: read at all. An ``invalid`` entry is still listed — a catalogue identity that
#: vanishes on a metadata fault reports a smaller success count rather than a
#: fault, and takes every list-scoped consumer's scope down with it.
METADATA_STATE_AVAILABLE = "available"
METADATA_STATE_UNAVAILABLE = "unavailable"
METADATA_STATE_INVALID = "invalid"

_models_cache: list[dict[str, Any]] | None = None
# One build at a time: a page opens the list, its facets and a query at once, and
# each would otherwise build the whole catalogue in parallel on a cold start.
_models_build_lock = threading.Lock()
logger = logging.getLogger(__name__)


class ModelMetadataError(RuntimeError):
    """Raised when Studio model metadata loading fails for a known model."""


def _identity_fields(name: str) -> dict[str, Any]:
    """Return one model's catalogue-identity classification.

    The corpus is not one population: of 185 registered identities, 133 come
    from published literature, 27 are project-original, 25 are SC-compatibility
    identities and one is an API alias. A browser that shows only a total
    invites a reader to count all of them as literature models, which the
    backlog names directly — "class aliases do not inflate literature count".

    Parameters
    ----------
    name : str
        Registered model identity.

    Returns
    -------
    dict[str, Any]
        ``identity_kind``, whether it ``counts_in_source_catalogue``, the
        ``public_label`` it is published under, and its ``aliases``. Empty
        values when the registry does not hold the name, which is stated rather
        than guessed.
    """
    identity = identity_registry().get(name)
    if identity is None:
        return _unknown_identity_fields()
    return {
        "identity_kind": identity.kind,
        "counts_in_source_catalogue": identity.counts_in_source_catalogue,
        "public_label": identity.public_label,
        "aliases": list(identity.aliases),
    }


def _provenance_summary(descriptor: ModelDescriptor) -> dict[str, Any] | None:
    """Return a path-free provenance summary, or ``None`` when uncited."""
    prov = descriptor.provenance
    if not (prov.authors or prov.year or prov.doi):
        return None
    return {
        "authors": list(prov.authors),
        "year": prov.year,
        "doi": prov.doi,
        "paper_title": prov.paper_title,
        "url": prov.url,
        "citeable": prov.is_citeable,
    }


def _default_run(name: str) -> ModelRunInputs | None:
    """Resolve the run that a request with no step and no overrides starts.

    A descriptor describes the model's source profile, which may differ from the
    constructor defaults a run uses (``LapicqueNeuron`` is described at the
    0.01 ms step of Lapicque's 1907 profile; its constructor keeps the 1 ms
    compatibility step). The catalogue's run-facing ``dt`` and parameter
    defaults come from this run, so a client that shows them and submits them
    runs exactly what it showed. ``None`` when the model admits no such run;
    the declared values then stand.
    """
    try:
        return resolve_model_run_inputs(name, None, None)
    except (ImportError, ModelInputError):
        return None


def _run_default(declared: Any, run_value: float | int | None) -> Any:
    """Return the value a default run uses, keeping the declared form when equal."""
    if run_value is None or run_value == declared:
        return declared
    return run_value


def _descriptor_summary(
    descriptor: ModelDescriptor, *, snapshot: ReceiptSnapshot | None = None
) -> dict[str, Any]:
    """Build a catalogue list entry from a declared descriptor.

    ``dt`` is the step of the default run; ``source_dt`` is the descriptor's.
    """
    run = _default_run(descriptor.class_name)
    tier = descriptor_completeness_tier(descriptor)
    tiers = completeness_tiers(descriptor)
    verified = _verified_summary(descriptor.class_name, snapshot=snapshot)
    return {
        "name": descriptor.class_name,
        "module": descriptor.module,
        **_identity_fields(descriptor.class_name),
        "metadata_state": METADATA_STATE_AVAILABLE,
        "metadata_error": None,
        "tier": tier,
        "evidence_kind": _evidence_kind(tier),
        "science_tier": tiers.science,
        "science_label": tiers.science_label,
        "silicon_tier": tiers.silicon,
        "silicon_label": tiers.silicon_label,
        **verified,
        # The same rule as the detail view's judgement, applied to the verified
        # tiers, so a browser can filter on proven readiness without fetching
        # every model's detail.
        "is_perfect_verified": _verified_perfect(
            verified["verified_science_tier"],
            verified["verified_silicon_tier"],
            descriptor.silicon.target_tier,
        ),
        "validation_metric": descriptor.validation.metric,
        "integration_method": descriptor.integration_method,
        "terminal_silicon_tier": descriptor.silicon.target_tier,
        "terminal_reason": descriptor.silicon.terminal_reason,
        # ``category`` carries the family display name so existing clients group
        # by the curated family; the fine slug is exposed separately.
        "category": descriptor.family,
        "category_slug": descriptor.category,
        "category_source": "declared",
        "family": descriptor.family,
        "maturity": descriptor.maturity,
        "biophysical_detail": descriptor.biophysical_detail,
        "n_state_vars": len(descriptor.state),
        "n_params": len(descriptor.parameters),
        "state_var_names": [s.name for s in descriptor.state],
        "dt": _run_default(descriptor.dt, None if run is None else run.dt),
        "source_dt": descriptor.dt,
        "description": descriptor.summary,
        "intended_use": list(descriptor.intended_use),
        "hardware_fit": list(descriptor.hardware_fit),
        "behavior_tags": list(descriptor.behavior_tags),
        "provenance": _provenance_summary(descriptor),
    }


def _descriptor_detail(descriptor: ModelDescriptor) -> dict[str, Any]:
    """Build a full catalogue detail view from a declared descriptor.

    Each parameter's ``default`` is the value of the default run and its
    ``source_default`` the descriptor's, as for ``dt`` and ``source_dt``.
    """
    snapshot = ReceiptSnapshot()
    detail = _descriptor_summary(descriptor, snapshot=snapshot)
    run = _default_run(descriptor.class_name)
    run_values = {} if run is None else run.effective_parameters()
    detail.update(
        {
            "docstring": descriptor.summary,
            "display_name": descriptor.display_name,
            "state_vars": [
                {"name": s.name, "default": s.init, "unit": s.unit, "meaning": s.meaning}
                for s in descriptor.state
            ],
            "params": [
                {
                    "name": p.name,
                    "default": _run_default(p.default, run_values.get(p.name)),
                    "source_default": p.default,
                    "unit": p.unit,
                    "range": list(p.value_range) if p.value_range else None,
                    "biological_range": (list(p.biological_range) if p.biological_range else None),
                    "meaning": p.meaning,
                }
                for p in descriptor.parameters
            ],
            "dynamics": dict(descriptor.dynamics),
            "backends": [
                {"name": b.name, "status": b.status, "parity": b.parity}
                for b in descriptor.backends
            ],
            "reproducibility": {
                "reference_config": descriptor.reproducibility.reference_config,
                "golden_trace_sha256": descriptor.reproducibility.golden_trace_sha256,
                "golden_trace_sha256_variants": list(
                    descriptor.reproducibility.golden_trace_sha256_variants
                ),
                "reproducible": descriptor.reproducibility.is_reproducible,
            },
            "readiness": _readiness_detail(descriptor, snapshot=snapshot),
            "documentation_slug": descriptor.documentation_slug,
            "compile_configuration": _compile_configuration(descriptor),
            "profile_contract": _profile_contract(descriptor),
            "macro_step": _macro_step(descriptor),
        }
    )
    return detail


def _macro_step(descriptor: ModelDescriptor) -> dict[str, float] | None:
    """Say how long one ``step()`` lasts when it is longer than one ``dt``.

    The Studio clocks a run by the macro step and accepts only the sub-step
    the profile times it at; a client that shows a free ``dt`` control for such
    a model offers a value the server will refuse.
    """
    from sc_neurocore.studio.model_run_contract import declared_macro_step

    declared = declared_macro_step(descriptor.class_name)
    if declared is None:
        return None
    sub_step_ms, step_ms = declared
    return {"sub_step_ms": sub_step_ms, "step_ms": step_ms}


def _canonical_schema(descriptor: ModelDescriptor) -> tuple[str, dict[str, Any]] | None:
    """Return the class's canonical schema stem and document, if one is bundled."""
    from sc_neurocore.neurons.model_identity import schema_for_class

    # Only the validated class can select its profile. Several registered
    # classes can share a module but require different numerical contracts.
    schema_name = schema_for_class(descriptor.class_name)
    try:
        return schema_name, load_schema(schema_name)
    except (FileNotFoundError, ValueError):
        return None


def _profile_contract(descriptor: ModelDescriptor) -> dict[str, Any] | None:
    """Return the canonical schema's resolved model profile, if one is bundled.

    The profile separates the scientific model from its numerical realisation
    and lowering profile (:mod:`sc_neurocore.neurons.model_profile`); Studio
    shows it next to the descriptor so a user sees which state is biological,
    which parameters are implementation choices, how sub-steps are meant and
    which methods may be selected without leaving the profile's family.
    """
    canonical = _canonical_schema(descriptor)
    if canonical is None:
        return None
    schema_name, schema = canonical
    return resolve_profile(schema, stem=schema_name).to_public_dict()


def _compile_configuration(descriptor: ModelDescriptor) -> dict[str, Any] | None:
    """Return the canonical schema-backed Studio compile choices, if available.

    Declared ``extensions.integrator_options`` are admitted only inside the
    profile's numerical family: a published map never offers an ODE integrator
    and an ODE never offers ``map``. A schema whose profile is contradictory or
    a descriptive record has no compile configuration.

    Q-formats are offered only where the neuron the Studio compiles by default
    is representable (see :mod:`sc_neurocore.studio.model_numeric_contracts`
    and :func:`_studio_default_neuron`), smallest word first, and the first is
    the default; ``numeric_contracts`` states what the RTL holds at every
    candidate format, including the refused ones and why. A neuron no
    candidate can hold has no default and no offered format.
    ``cosim_integrators`` keeps only integrators whose neuron a generated
    bit-true C kernel mirrors, since the co-simulation compares against it.
    """
    canonical = _canonical_schema(descriptor)
    if canonical is None:
        return None
    schema_name, schema = canonical
    profile = resolve_profile(schema, stem=schema_name)
    if profile.problems or not profile.is_executable:
        return None
    default_integrator = profile.numerical.method
    admissible = set(profile.numerical.admissible_methods)
    extensions = schema.get("extensions", {})
    if not isinstance(extensions, dict):
        return None
    declared = extensions.get("integrator_options", [default_integrator])
    if not isinstance(declared, list):
        return None
    integrators = [
        str(value)
        for value in declared
        if isinstance(value, str) and value in SUPPORTED_METHODS and value in admissible
    ]
    if default_integrator not in integrators:
        integrators.insert(0, default_integrator)
    contracts = studio_numeric_contracts(
        _studio_default_neuron(descriptor, schema_name, schema, default_integrator)
    )
    q_formats = [label for label, contract in contracts.items() if contract.representable]
    return {
        "schema_name": schema_name,
        "default_integrator": default_integrator,
        "integrators": list(dict.fromkeys(integrators)),
        "cosim_integrators": [
            integrator
            for integrator in dict.fromkeys(integrators)
            if integrator in profile.lowering.cosim_methods
            and q_formats
            and bit_true_mirrored(schema_name, integrator, q_formats[0])
        ],
        "default_q_format": q_formats[0] if q_formats else None,
        "q_formats": q_formats,
        "numeric_contracts": {
            label: contract.to_public_dict() for label, contract in contracts.items()
        },
    }


def _studio_default_neuron(
    descriptor: ModelDescriptor,
    schema_name: str,
    schema: dict[str, Any],
    integrator: str,
) -> UniversalNeuron:
    """Return the neuron the Studio compiles for a model at its defaults.

    The Studio sends the model's catalogue parameters at their defaults, at the
    model's own step. They are translated into the schema's names as the
    compile translates them, so the formats offered are judged on the neuron
    the reader would compile, not only on the schema's own defaults, which can
    differ. When that request is itself refused in words (a value the schema
    cannot take, or a name it does not know), the schema's own neuron stands
    in: it is what the reader compiles after following the refusal.

    Parameters
    ----------
    descriptor : ModelDescriptor
        The catalogue model.
    schema_name : str
        Its canonical schema.
    schema : dict[str, Any]
        The schema document.
    integrator : str
        The default integrator.

    Returns
    -------
    UniversalNeuron
        The neuron whose representability decides the offered formats.
    """
    from sc_neurocore.studio.model_compile_parameters import to_schema_parameters

    defaults = {
        parameter.name: float(parameter.default)
        for parameter in descriptor.parameters
        if isinstance(parameter.default, (int, float)) and not isinstance(parameter.default, bool)
    }
    try:
        translated = to_schema_parameters(
            descriptor.class_name, defaults, catalogue_defaults=defaults, schema=schema
        )
        if not set(translated.parameters) <= set(schema.get("parameters", {})):
            return UniversalNeuron.from_schema(schema_name)
        return UniversalNeuron.from_schema(
            schema_name,
            parameter_overrides=translated.parameters,
            dt_override=descriptor.dt,
            method_override=integrator,
            rng_seed_override=translated.rng_seed,
        )
    except AuthoredRefusal:
        return UniversalNeuron.from_schema(schema_name)


def _selected_profile(class_name: str) -> str | None:
    """Return the concrete profile Studio verifies a class under.

    Receipts are keyed by profile and a multi-profile identity receives no
    class-wide verified claim without a selection, so Studio selects the
    class's canonical schema profile (the one it compiles). A class without a
    bound schema profile is verified under its hand profile.
    """
    from sc_neurocore.neurons.model_identity import resolve_identity, schema_for_class

    identity = resolve_identity(class_name)
    stems = {profile.stem for profile in identity.schema_profiles}
    canonical = schema_for_class(class_name)
    return canonical if canonical in stems else None


def _verified_summary(
    class_name: str, *, snapshot: ReceiptSnapshot | None = None
) -> dict[str, Any]:
    """Return the verified (receipt-bound) tiers for a browse entry.

    The declared tiers above come from the descriptor's own flags; these come
    only from facet receipts, for the class's canonical profile, whose subjects
    still match the repository, so a browse entry always shows both what is
    claimed and what is proven.
    """
    detail = _verified_detail(class_name, snapshot=snapshot)
    return {
        "verified_science_tier": detail["science_tier"],
        "verified_science_label": detail["science_label"],
        "verified_silicon_tier": detail["silicon_tier"],
        "verified_silicon_label": detail["silicon_label"],
        "verified_profile": detail["profile"],
    }


def _verified_detail(class_name: str, *, snapshot: ReceiptSnapshot | None = None) -> dict[str, Any]:
    """Return the per-facet verification block, re-derived or sealed.

    A checkout re-derives it from the receipts on every read (``source``
    ``receipts``). An installation cannot, because receipt subjects such as the
    validator tests are not installed, so it serves the record sealed in the
    checkout the distribution was built from (``source`` ``sealed``).
    """
    from sc_neurocore.neurons.readiness import REPO_ROOT

    if checkout_available(REPO_ROOT):
        return {
            **_receipt_verified_detail(class_name, snapshot=snapshot),
            "source": SOURCE_RECEIPTS,
        }
    return sealed_detail(class_name)


def readiness_seal_payload() -> dict[str, Any]:
    """Return the verified-readiness seal of every registered catalogue model."""
    from sc_neurocore.neurons.model_identity import identity_registry

    registered = [name for name in MODEL_MODULES if name in identity_registry()]
    return build_seal(registered, partial(_receipt_verified_detail, snapshot=ReceiptSnapshot()))


def _receipt_verified_detail(
    class_name: str, *, snapshot: ReceiptSnapshot | None = None
) -> dict[str, Any]:
    """Return the per-facet verification block derived from the receipts now.

    The block names the profile the receipts were read for; a receipt of
    another profile of the same class never appears here.
    """
    return receipt_verified_detail(
        class_name, profile=_selected_profile(class_name), snapshot=snapshot
    )


def _verified_perfect(science: int, silicon: int | None, target: str | None) -> bool:
    """Return whether verified tiers meet S5 and the declared terminal silicon tier."""
    if science != 5 or silicon is None or target not in SILICON_RUNGS:
        return False
    return silicon >= SILICON_RUNGS.index(target)


def _readiness_detail(
    descriptor: ModelDescriptor, *, snapshot: ReceiptSnapshot | None = None
) -> dict[str, Any]:
    """Build the auditable dual-axis readiness view for a declared descriptor.

    Surfaces the declared science (S0-S5) and silicon (H0-H5) tiers together
    with the raw evidence facets that justify them, and next to them the
    verified tiers and per-facet statuses derived from facet receipts, so a
    reviewer can see exactly why a model sits where it does, whether it meets
    its declared deployability class, and how much of the claim is bound to an
    executed, still-fresh receipt.

    ``is_perfect`` is the declared judgement; ``is_perfect_verified`` applies
    the same rule to the verified tiers, and only it may be shown as perfect.
    """
    tiers = completeness_tiers(descriptor)
    verified = _verified_detail(descriptor.class_name, snapshot=snapshot)
    return {
        "science_tier": tiers.science,
        "science_label": tiers.science_label,
        "silicon_tier": tiers.silicon,
        "silicon_label": tiers.silicon_label,
        "verified": verified,
        "is_perfect": is_perfect(descriptor),
        "is_perfect_verified": _verified_perfect(
            verified["science_tier"], verified["silicon_tier"], descriptor.silicon.target_tier
        ),
        "terminal_silicon_tier": descriptor.silicon.target_tier,
        "terminal_reason": descriptor.silicon.terminal_reason,
        "validation": {
            "dynamics_faithful": descriptor.validation.dynamics_faithful,
            "metric": descriptor.validation.metric,
            "operating_point": descriptor.validation.operating_point,
            "tolerance": descriptor.validation.tolerance,
            "evidence": descriptor.validation.evidence,
        },
        "silicon": {
            "compiles": descriptor.silicon.compiles,
            "cosim_validated": descriptor.silicon.cosim_validated,
            "synthesised": descriptor.silicon.synthesised,
            "timing_closed": descriptor.silicon.timing_closed,
            "formally_equivalent": descriptor.silicon.formally_equivalent,
            "ppa_signed": descriptor.silicon.ppa_signed,
            "target_device": descriptor.silicon.target_device,
            "clock_mhz": descriptor.silicon.clock_mhz,
        },
    }


def _introspected_summary(name: str) -> dict[str, Any]:
    """Fallback catalogue entry for a model with no committed descriptor."""
    cls = _load_class(name)
    state_vars, params = _classify_fields(cls)
    return {
        "name": name,
        "module": MODEL_MODULES[name],
        **_identity_fields(name),
        "metadata_state": METADATA_STATE_UNAVAILABLE,
        "metadata_error": None,
        "tier": 0,
        "evidence_kind": "",
        "science_tier": 0,
        "science_label": "S0",
        "silicon_tier": None,
        "verified_science_tier": 0,
        "verified_science_label": "S0",
        "verified_silicon_tier": None,
        "verified_silicon_label": "none",
        "verified_profile": None,
        "is_perfect_verified": False,
        "silicon_label": "none",
        "validation_metric": "none",
        "integration_method": "unknown",
        "terminal_silicon_tier": "",
        "terminal_reason": "Descriptor unavailable; no terminal silicon target declared.",
        "category": _categorize(name),
        "category_slug": "",
        "category_source": "inferred",
        "family": _categorize(name),
        "maturity": "experimental",
        "biophysical_detail": "point",
        "n_state_vars": len(state_vars),
        "n_params": len(params),
        "state_var_names": [s["name"] for s in state_vars],
        "dt": _extract_dt(cls),
        # No descriptor, so no source profile is declared.
        "source_dt": None,
        "description": (cls.__doc__ or "").strip().split("\n")[0],
        "intended_use": [],
        "hardware_fit": [],
        "behavior_tags": [],
        "provenance": None,
    }


def _unknown_identity_fields() -> dict[str, Any]:
    """Return the identity fields of a row whose identity is not known, stated as empty."""
    return {
        "identity_kind": "",
        "counts_in_source_catalogue": False,
        "public_label": "",
        "aliases": [],
    }


def _unreadable_summary(name: str) -> dict[str, Any]:
    """Catalogue entry for a model whose metadata could not be read.

    Carries the same keys as a healthy entry so every consumer keeps working on
    a corpus with a fault in it, and states the fault rather than omitting the
    row. It reads nothing further: the fault that brought the row here may be
    one the identity registry meets too, and the row must still be built.

    Parameters
    ----------
    name : str
        The registered model identity.

    Returns
    -------
    dict[str, Any]
        A catalogue entry with ``metadata_state`` ``"invalid"``.
    """
    return {
        "name": name,
        "module": MODEL_MODULES[name],
        **_unknown_identity_fields(),
        "metadata_state": METADATA_STATE_INVALID,
        "metadata_error": "Model metadata unavailable",
        "tier": 0,
        "evidence_kind": "",
        "science_tier": 0,
        "science_label": "S0",
        "silicon_tier": None,
        "silicon_label": "none",
        "verified_science_tier": 0,
        "verified_science_label": "S0",
        "verified_silicon_tier": None,
        "verified_silicon_label": "none",
        "verified_profile": None,
        "is_perfect_verified": False,
        "validation_metric": "none",
        "integration_method": "unknown",
        "terminal_silicon_tier": "",
        "terminal_reason": "Model metadata could not be read; no terminal silicon target known.",
        "category": "unknown",
        "category_slug": "",
        "category_source": "unreadable",
        "family": "unknown",
        "maturity": "experimental",
        "biophysical_detail": "point",
        "n_state_vars": 0,
        "n_params": 0,
        "state_var_names": [],
        "dt": None,
        "source_dt": None,
        "description": "",
        "intended_use": [],
        "hardware_fit": [],
        "behavior_tags": [],
        "provenance": None,
    }


def corpus_revision(models: list[dict[str, Any]]) -> str:
    """Return a digest identifying the catalogue corpus and its health.

    Two clients holding the same revision hold the same identities in the same
    metadata states. The digest changes when a model is added or removed and
    when any entry's metadata state changes, so a client can tell a healthy
    corpus from a degraded one of the same size.

    Parameters
    ----------
    models : list[dict[str, Any]]
        Catalogue entries as :func:`list_models` returns them.

    Returns
    -------
    str
        A 16-character hexadecimal digest.
    """
    lines = sorted(
        f"{entry['name']}:{entry['module']}:{entry['metadata_state']}" for entry in models
    )
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return digest[:16]


def list_models() -> list[dict[str, Any]]:
    """Return declared metadata for every registered neuron model.

    Each entry is built from the model's committed descriptor (family, category,
    maturity, provenance, parameter and state counts). Models without a descriptor
    fall back to code introspection with an ``inferred`` category and
    ``metadata_state`` ``"unavailable"``.

    **Every registered model is returned.** A model whose metadata cannot be read
    is reported with ``metadata_state`` ``"invalid"`` and a ``metadata_error``,
    never dropped: an omitted row shows a smaller success count instead of a
    fault, and silently narrows every consumer that derives its scope from this
    list — the runtime-state conformance matrix among them.

    Results are cached after the first call. Concurrent first calls build the
    list once; the others wait for that build and return the same list.

    Returns
    -------
    list[dict[str, Any]]
        One entry per registered model, sorted by identity.
    """
    global _models_cache
    cached = _models_cache
    if cached is not None:
        return cached
    with _models_build_lock:
        if _models_cache is None:
            with descriptor_snapshot():
                _models_cache = _build_model_list()
        return _models_cache


def _build_model_list() -> list[dict[str, Any]]:
    result = []
    snapshot = ReceiptSnapshot()
    for name in sorted(MODEL_MODULES.keys()):
        try:
            descriptor = load_descriptor(name)
            entry = (
                _descriptor_summary(descriptor, snapshot=snapshot)
                if descriptor is not None
                else _introspected_summary(name)
            )
        except (TypeError, AttributeError, ValueError):
            logger.exception("Studio model metadata unavailable for %s", name)
            entry = _unreadable_summary(name)
        result.append(entry)
    return result


MAX_PLOT_SEED = 2**53 - 1


def _model_input_detail(name: str) -> dict[str, object]:
    """Keep declared metadata browsable when model-run admission is unavailable."""
    try:
        cls = _load_class(name)
        contracts = model_parameter_contracts(cls)
        timestep = model_timestep_parameter(name, contracts)
    except (ImportError, ModelInputError):
        logger.warning("Studio model input metadata unavailable for %s", name, exc_info=True)
        return {"parameter_kinds": None, "timestep_parameter": None, "seed_sweep": None}
    sweep = None
    seed = contracts.overridable.get("seed")
    if seed is not None:
        low, high = seed_domain(cls)
        low, high = max(low, -MAX_PLOT_SEED), min(high, MAX_PLOT_SEED)
        if low <= high:
            default = seed.default
            sweep = {
                "min": low,
                "max": high,
                "default": default if isinstance(default, int) and low <= default <= high else None,
            }
    return {
        "parameter_kinds": {
            key: field.kind for key, field in contracts.overridable.items() if key != "dt"
        },
        "timestep_parameter": timestep,
        "seed_sweep": sweep,
    }


def _with_clock(detail: dict[str, Any]) -> dict[str, Any]:
    """Expose editable constructor steps, fixed steps and display-only intervals."""
    if detail["parameter_kinds"] is None:
        return detail
    name = detail["name"]
    mode = "adjustable"
    if detail.get("macro_step") is not None:
        mode = "fixed"
    elif detail["timestep_parameter"] is None:
        fixed = _fixed_step_attribute(_load_class(name))
        detail["dt"] = fixed or STUDIO_DEFAULT_DT_MS
        mode = "display" if fixed is None else "fixed"
    detail["clock"] = {"unit": native_timestep_unit(name), "mode": mode}
    return detail


def get_model_detail(name: str) -> dict[str, Any] | None:
    """Return the full declared metadata view for a single model."""
    if name not in MODEL_MODULES:
        return None
    try:
        descriptor = load_descriptor(name)
    except Exception as exc:
        raise ModelMetadataError(f"Failed to load Studio model descriptor for '{name}'") from exc
    if descriptor is not None:
        return _with_clock({**_descriptor_detail(descriptor), **_model_input_detail(name)})
    try:
        cls = _load_class(name)
        state_vars, params = _classify_fields(cls)
        dt_val = _extract_dt(cls)
    except Exception as exc:
        raise ModelMetadataError(f"Failed to classify Studio model metadata for '{name}'") from exc
    return _with_clock(
        {
            **_introspected_summary(name),
            "docstring": (cls.__doc__ or "").strip().split("\n")[0],
            "state_vars": state_vars,
            "params": params,
            **_model_input_detail(name),
            "dt": dt_val,
        }
    )


def model_facets() -> dict[str, Any]:
    """Return the catalogue facet taxonomy, counts, and corpus health.

    Returns
    -------
    dict[str, Any]
        ``total`` registered identities, a ``corpus_revision`` digest, a
        ``metadata_states`` census, the ``invalid_models`` by name, and the
        family, maturity, behaviour and tier facets.
    """
    from collections import Counter

    models = list_models()
    family_counts: Counter[tuple[str, str]] = Counter()
    maturity_counts: Counter[str] = Counter()
    behavior_counts: Counter[str] = Counter()
    science_tier_counts: Counter[str] = Counter()
    silicon_tier_counts: Counter[str] = Counter()
    verified_science_counts: Counter[str] = Counter()
    verified_silicon_counts: Counter[str] = Counter()
    for model in models:
        family_counts[(str(model["family"]), str(model["category_slug"]))] += 1
        maturity_counts[str(model["maturity"])] += 1
        science_tier_counts[str(model.get("science_label", "S0"))] += 1
        silicon_tier_counts[str(model.get("silicon_label", "none"))] += 1
        verified_science_counts[str(model.get("verified_science_label", "S0"))] += 1
        verified_silicon_counts[str(model.get("verified_silicon_label", "none"))] += 1
        for tag in model.get("behavior_tags", []):
            behavior_counts[str(tag)] += 1
    families = [
        {"family": family, "category_slug": slug, "count": count}
        for (family, slug), count in sorted(family_counts.items())
    ]
    # Most-common behaviour first so the discovery UX leads with the richest filters.
    behaviors = [
        {"tag": tag, "count": count}
        for tag, count in sorted(behavior_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    metadata_states = {
        METADATA_STATE_AVAILABLE: 0,
        METADATA_STATE_UNAVAILABLE: 0,
        METADATA_STATE_INVALID: 0,
    }
    identity_kinds: Counter[str] = Counter()
    source_catalogue_total = 0
    for model in models:
        metadata_states[str(model["metadata_state"])] += 1
        identity_kinds[str(model.get("identity_kind", ""))] += 1
        if model.get("counts_in_source_catalogue"):
            source_catalogue_total += 1
    return {
        "total": len(models),
        # ``total`` counts every registered identity, so it does not move when a
        # descriptor breaks. The health census is what moves, and the offending
        # models are named rather than left to be inferred from a count.
        "corpus_revision": corpus_revision(models),
        "metadata_states": metadata_states,
        # `total` is every registered identity. It is not the number of models
        # from the literature, and a browser that shows only the total invites
        # exactly that reading: the corpus mixes published models, project
        # originals, SC-compatibility identities and one API alias.
        "identity_kinds": dict(sorted(identity_kinds.items())),
        "source_catalogue_total": source_catalogue_total,
        "invalid_models": sorted(
            str(model["name"])
            for model in models
            if model["metadata_state"] == METADATA_STATE_INVALID
        ),
        "families": families,
        "maturities": dict(sorted(maturity_counts.items())),
        "behaviors": behaviors,
        "science_tiers": dict(sorted(science_tier_counts.items())),
        "silicon_tiers": dict(sorted(silicon_tier_counts.items())),
        "verified_science_tiers": dict(sorted(verified_science_counts.items())),
        "verified_silicon_tiers": dict(sorted(verified_silicon_counts.items())),
    }


#: Where the per-model reference pages are looked for, in order. The packaged
#: location is tried first so an installed distribution serves its own copy; the
#: checkout's `docs/api/models` is the fallback a working tree resolves to.
#: Neither is assumed to exist — :func:`documentation_root` says which, if
#: either, is actually there.
_PACKAGED_DOCS_DIR = Path(__file__).resolve().parent / "model_docs"
_CHECKOUT_DOCS_DIR = Path(__file__).resolve().parents[3] / "docs" / "api" / "models"
_DOCS_DIR = _CHECKOUT_DOCS_DIR


class ModelDocumentationUnavailable(RuntimeError):
    """Raised when no reference-page directory is installed at all.

    Distinct from a model simply having no page: the first is a packaging
    state that applies to every model, the second is a fact about one. Reporting
    the first as the second blames the model for the distribution.
    """


def documentation_root() -> Path | None:
    """Return the directory holding the per-model reference pages, or ``None``.

    Returns
    -------
    Path | None
        The packaged directory when the distribution carries one, otherwise the
        checkout's ``docs/api/models`` when running from a working tree, and
        ``None`` when neither is present.
    """
    for candidate in (_PACKAGED_DOCS_DIR, _CHECKOUT_DOCS_DIR):
        if candidate.is_dir():
            return candidate
    return None


def model_documentation(name: str) -> dict[str, Any] | None:
    """Return the reference page that a model declares, or ``None``.

    The descriptor of a model names its page as ``documentation.slug``, such as
    ``models/adex`` for ``docs/api/models/adex.md`` in a checkout and
    ``sc_neurocore/studio/model_docs/adex.md`` in a distribution that packages
    the pages. The module of a model does not tell its page, because one module
    can define several models that each have a page of their own. A model whose
    descriptor names no page is looked up under the name of its module, which is
    what the descriptor generator writes.

    Parameters
    ----------
    name : str
        The registered model identity.

    Returns
    -------
    dict[str, Any] | None
        The page as ``name``, ``slug`` and ``markdown``, or ``None`` when the name is
        not registered or the declared page is not installed.

    Raises
    ------
    ModelDocumentationUnavailable
        When no reference-page directory is installed. Every model is then
        undocumented for the same reason, which is a fact about the
        distribution and not about any model.
    ModelMetadataError
        When the descriptor cannot be read, so the page it declares is not known.
    """
    if name not in MODEL_MODULES:
        return None
    root = documentation_root()
    if root is None:
        raise ModelDocumentationUnavailable(
            "no model reference pages are installed: this distribution packages "
            "none and no checkout was found beside it"
        )
    try:
        descriptor = load_descriptor(name)
    except ModelInputError as exc:
        raise ModelMetadataError(f"Failed to load Studio model descriptor for '{name}'") from exc
    declared = "" if descriptor is None else descriptor.documentation_slug
    slug = declared or f"models/{MODEL_MODULES[name]}"
    # Only the last part names a file, so no slug leads out of the directory of the pages.
    path = root / f"{PurePosixPath(slug).name}.md"
    if not path.is_file():
        return None
    return {"name": name, "slug": slug, "markdown": path.read_text(encoding="utf-8")}
