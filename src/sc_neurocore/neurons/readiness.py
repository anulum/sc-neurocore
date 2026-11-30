# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evidence-bound readiness: declared versus verified

"""Per-model readiness verification: declared metadata versus bound evidence.

:mod:`sc_neurocore.neurons.descriptor_tiers` scores the readiness a descriptor
*declares* (tier semantics v1: a boolean flag plus a non-empty evidence string
credits a rung). This module keeps that declared score unchanged and adds the
*verified* score next to it. A facet is verified only through a facet receipt
(:mod:`sc_neurocore.neurons.facet_receipts`) whose subjects still match the
repository; every other declared facet is reported by how far its evidence can
be followed:

``not-declared``
    the descriptor does not claim the facet;
``declared``
    claimed, but the evidence field names nothing that can be located (prose,
    an inline configuration, or no field for the facet);
``unavailable``
    claimed, and at least one named file or test node does not exist;
``located``
    every named file and test node exists, but no receipt records a run;
``bound``
    the newest receipt is creditable and every subject digest still matches;
``stale``
    the newest receipt was creditable when recorded, but a subject changed;
``invalid``
    the newest receipt cannot credit the facet (failed, skipped, unsealed,
    wrong class, wrong claim scope or missing required subjects).

Verified tiers climb only over ``bound`` facets that the descriptor also
declares, one rung at a time, so no receipt can credit a tier the descriptor
does not claim and no declaration can credit a tier without a receipt.
"""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from sc_neurocore.neurons.descriptor_tiers import science_tier, silicon_tier
from sc_neurocore.neurons.evidence_references import (
    EvidenceReference,
    parse_evidence_field,
    sha256_file,
    sha256_tree,
)
from sc_neurocore.neurons.facet_receipts import (
    FACET_BY_NAME,
    FACETS,
    RECEIPT_DIR,
    FacetReceipt,
    FacetSpec,
    Subject,
    SubjectKind,
    backend_lane,
    credit_problems,
    descriptor_contract_digest,
    descriptor_contract_digest_of,
    latest_receipts,
)
from sc_neurocore.neurons.model_catalogue import load_descriptor_payload
from sc_neurocore.neurons.model_descriptor import (
    BACKEND_LANES,
    ModelDescriptor,
    descriptor_completeness_tier,
    parse_model_descriptor,
)
from sc_neurocore.neurons.model_identity import identity_registry
from sc_neurocore.neurons.receipt_execution import evidence_selection_problems

REPO_ROOT = Path(__file__).resolve().parents[3]
FacetStatus = Literal[
    "not-declared", "declared", "unavailable", "located", "bound", "stale", "invalid"
]
FACET_STATUSES: tuple[FacetStatus, ...] = (
    "not-declared",
    "declared",
    "unavailable",
    "located",
    "bound",
    "stale",
    "invalid",
)

_COMPILER_TREE = "src/sc_neurocore/compiler"
_COMPILER_FILES = (
    "src/sc_neurocore/neurons/universal_dsl.py",
    "src/sc_neurocore/neurons/_stochastic_threshold.py",
    "src/sc_neurocore/neurons/equation_builder.py",
    "src/sc_neurocore/neurons/equation_evaluation.py",
    "src/sc_neurocore/neurons/equation_namespace.py",
    "src/sc_neurocore/neurons/equation_program.py",
    "src/sc_neurocore/neurons/equation_random.py",
    "src/sc_neurocore/neurons/equation_refusals.py",
    "src/sc_neurocore/neurons/equation_safety.py",
    "src/sc_neurocore/neurons/equation_units_runtime.py",
    "src/sc_neurocore/neurons/expression_derivative.py",
    "src/sc_neurocore/neurons/schema_validator.py",
    "src/sc_neurocore/neurons/schema_contracts.py",
)
# The tracked manifests, lock files, build configurations and tool pins that fix each lane's
# build. A change of one of them can change what a lane computes while its sources stay the
# same. A build reads the Cargo configurations from the directory it starts in upwards: the
# engine wheel, which the Rust lane loads, is built from ``bridge/`` (its ``pyproject.toml``
# names the manifest and the module) and reads the bridge's and the root configuration; the
# engine's own builds (benchmarks, fuzzing) start in ``engine/`` and read the engine's. The
# Rust list follows the engine wheel's exact-source cache key in the main workflow; of it,
# ``bridge/rayon_source_patch.toml`` records the vendored crate's origin for the source
# distribution and is read by no build. The safety crate is built in its own folder and,
# by the native-engine workflow, from the root with ``--manifest-path``; both builds read
# the root configuration.
LANE_BUILD_INPUTS: dict[str, tuple[str, ...]] = {
    "python": (),
    "rust": (
        ".cargo/config.toml",
        "Cargo.lock",
        "Cargo.toml",
        "bridge/.cargo/config.toml",
        "bridge/pyproject.toml",
        "bridge/rayon_source_patch.toml",
        "engine/.cargo/config.toml",
        "engine/Cargo.toml",
        "engine/rust-toolchain.toml",
        "requirements/maturin.txt",
    ),
    "rust_safety": (
        ".cargo/config.toml",
        "src/sc_neurocore/accel/rust/Cargo.lock",
        "src/sc_neurocore/accel/rust/Cargo.toml",
    ),
    "julia": ("src/sc_neurocore/juliapkg.json",),
    "go": ("src/sc_neurocore/accel/go/go.mod",),
    "mojo": ("src/sc_neurocore/accel/mojo/pixi.lock", "src/sc_neurocore/accel/mojo/pixi.toml"),
}
# Folders whose every tracked file goes into a lane's library: the engine's Python package,
# through which the Rust lane is imported, and the vendored rayon-core that the bridge's and
# the root Cargo configuration build in place of the registry copy. The engine wheel's
# exact-source cache key in the main workflow names both. Every file is a subject with its own
# digest (a tree-scoped subject digests Python files only).
LANE_BUILD_TREES: dict[str, tuple[str, ...]] = {
    "rust": ("bridge/sc_neurocore_engine", "bridge/vendor/rayon-core"),
}


class _IndexUnread(Exception):
    """The Git index of a checkout could not be read; the message says why."""


def _tracked_paths(repo_root: Path) -> frozenset[str] | None:
    """Return the paths in the Git index of ``repo_root``, ``None`` when it is no checkout.

    A root that holds a ``.git`` entry is a checkout.

    Raises
    ------
    _IndexUnread
        When Git is not on the path there, cannot start or does not finish, or
        cannot read the checkout.
    """
    if not (repo_root / ".git").exists():
        return None
    git = shutil.which("git")
    if git is None:
        raise _IndexUnread("Git is not on the path")
    try:
        completed = subprocess.run(
            [git, "-C", str(repo_root), "ls-files", "-z"],
            capture_output=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise _IndexUnread("Git did not answer") from error
    if completed.returncode != 0:
        raise _IndexUnread("Git could not read the checkout")
    return frozenset(
        item.decode("utf-8", errors="surrogateescape")
        for item in completed.stdout.split(b"\0")
        if item
    )


def _tracked_or_none_tracked(repo_root: Path) -> frozenset[str] | None:
    """Return the index of a checkout, ``None`` outside one, and nothing when it cannot be read."""
    try:
        return _tracked_paths(repo_root)
    except _IndexUnread:
        return frozenset()


def _normal_path(path: str) -> bool:
    """Whether ``path`` is written as a repository listing writes it."""
    return (
        bool(path)
        and path == path.strip()
        and "\\" not in path
        and not any(ord(character) < 32 for character in path)
        and all(part not in {"", ".", ".."} for part in path.split("/"))
    )


def _split_sources(
    sources: Iterable[str], repo_root: Path, tracked: frozenset[str] | None
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the accepted and the refused sources of one lane, each in the written order.

    In a Git checkout (``tracked`` is its index) a source is accepted when it is in
    the index, compared as written; elsewhere (``tracked`` is ``None``) when it is
    written in normal form. Either way the file must exist to be digested.
    """
    accepted: list[str] = []
    refused: list[str] = []
    for source in sources:
        known = source in tracked if tracked is not None else _normal_path(source)
        (accepted if known and (repo_root / source).is_file() else refused).append(source)
    return tuple(accepted), tuple(refused)


def lane_source_problems(sources: Iterable[str], repo_root: Path = REPO_ROOT) -> tuple[str, ...]:
    """Name every source of a lane that is not a tracked file spelled as Git spells it.

    Parameters
    ----------
    sources : iterable of str
        The sources a descriptor lists for one lane, as written.
    repo_root : Path
        Repository root. In a Git checkout a source must be in its index,
        compared as written; elsewhere it must be written in normal form. In both
        cases the file must exist.

    Returns
    -------
    tuple of str
        One problem per refused source, in the written order; empty when every
        source is accepted. Where a checkout's index cannot be read, every
        source is reported as unchecked, with the reason.
    """
    listed = tuple(sources)
    if not listed:
        return ()
    try:
        tracked = _tracked_paths(repo_root)
    except _IndexUnread as error:
        return tuple(
            f"source cannot be checked against the index ({error}): {source!r}" for source in listed
        )
    _accepted, refused = _split_sources(listed, repo_root, tracked)
    return tuple(f"source is not a tracked file: {source!r}" for source in refused)


def _vendored_files(tree: str, repo_root: Path, tracked: frozenset[str] | None) -> tuple[str, ...]:
    """Return the files of a vendored folder: in the index of a checkout, else on disk.

    Parameters
    ----------
    tree : str
        Repository-relative folder.
    repo_root : Path
        Repository root.
    tracked : frozenset of str or None
        The checkout's index (empty when it could not be read), or ``None``
        outside a checkout.

    Returns
    -------
    tuple of str
        Repository-relative file paths in sorted order; in a checkout whose index
        could not be read, none.
    """
    if tracked is not None:
        return tuple(sorted(path for path in tracked if path.startswith(tree + "/")))
    folder = repo_root / tree
    return tuple(
        sorted(
            path.relative_to(repo_root).as_posix() for path in folder.rglob("*") if path.is_file()
        )
    )


def _lane_sources(descriptor: ModelDescriptor, lane: str) -> tuple[str, ...]:
    """Return the sources a descriptor lists for ``lane``, empty when it has no such table."""
    return next((backend.sources for backend in descriptor.backends if backend.name == lane), ())


@dataclass(frozen=True, slots=True)
class FacetVerification:
    """Verification outcome of one facet for one model."""

    facet: str
    declared: bool
    status: FacetStatus
    evidence: tuple[EvidenceReference, ...]
    receipt: str
    changed_subjects: tuple[str, ...]
    problems: tuple[str, ...]

    def to_public_dict(self) -> dict[str, object]:
        """Return a JSON-compatible projection.

        The parsed evidence references are listed once per descriptor field on
        the owning :class:`ReadinessRecord`; here the facet names its field.
        """
        return {
            "facet": self.facet,
            "declared": self.declared,
            "status": self.status,
            "evidence_field": FACET_BY_NAME[self.facet].evidence_field,
            "receipt": self.receipt,
            "changed_subjects": list(self.changed_subjects),
            "problems": list(self.problems),
        }


@dataclass(frozen=True, slots=True)
class ReadinessRecord:
    """Declared and verified readiness of one registered class."""

    class_name: str
    kind: str
    has_descriptor: bool
    declared_science: int
    declared_silicon: int | None
    verified_science: int
    verified_silicon: int | None
    facets: tuple[FacetVerification, ...]
    profile: str | None = None

    @property
    def declared_science_label(self) -> str:
        """Declared science tier as ``S<n>``."""
        return f"S{self.declared_science}"

    @property
    def declared_silicon_label(self) -> str:
        """Declared silicon tier as ``H<n>`` or ``none``."""
        return "none" if self.declared_silicon is None else f"H{self.declared_silicon}"

    @property
    def verified_science_label(self) -> str:
        """Verified science tier as ``S<n>``."""
        return f"S{self.verified_science}"

    @property
    def verified_silicon_label(self) -> str:
        """Verified silicon tier as ``H<n>`` or ``none``."""
        return "none" if self.verified_silicon is None else f"H{self.verified_silicon}"

    def facet(self, name: str) -> FacetVerification:
        """Return the verification of one facet by name."""
        for verification in self.facets:
            if verification.facet == name:
                return verification
        raise KeyError(name)

    def to_public_dict(self) -> dict[str, object]:
        """Return a JSON-compatible projection with a stable field order."""
        return {
            "class_name": self.class_name,
            "profile": self.profile,
            "kind": self.kind,
            "has_descriptor": self.has_descriptor,
            "declared": {
                "science_tier": self.declared_science,
                "science_label": self.declared_science_label,
                "silicon_tier": self.declared_silicon,
                "silicon_label": self.declared_silicon_label,
            },
            "verified": {
                "science_tier": self.verified_science,
                "science_label": self.verified_science_label,
                "silicon_tier": self.verified_silicon,
                "silicon_label": self.verified_silicon_label,
            },
            "evidence": self.evidence_by_field(),
            "facets": [verification.to_public_dict() for verification in self.facets],
        }

    def evidence_by_field(self) -> dict[str, list[dict[str, str]]]:
        """Return the parsed references of every non-empty descriptor evidence field."""
        fields: dict[str, list[dict[str, str]]] = {}
        for verification in self.facets:
            field = FACET_BY_NAME[verification.facet].evidence_field
            if field and field not in fields and verification.evidence:
                fields[field] = [reference.to_public_dict() for reference in verification.evidence]
        return fields


def declared_facets(descriptor: ModelDescriptor) -> dict[str, bool]:
    """Return which facets a descriptor declares, under tier semantics v1.

    The predicates are exactly the anchors :mod:`descriptor_tiers` credits, so
    a declared facet here is a declared rung there.
    """
    validation = descriptor.validation
    silicon = descriptor.silicon
    declared: dict[str, bool] = {
        "dynamics_faithful": bool(descriptor.dynamics) and validation.dynamics_faithful,
        "class_validated": validation.is_class_validated,
        "rtl_compile": silicon.compiles,
        "cosim": silicon.cosim_validated and bool(silicon.cosim_evidence),
        "synthesis": silicon.synthesised and bool(silicon.synth_report),
        "timing": (
            silicon.timing_closed and bool(silicon.timing_report) and silicon.clock_mhz is not None
        ),
        "formal_equivalence": silicon.formally_equivalent and bool(silicon.equivalence_proof),
        "formal_safety": False,
        "ppa": silicon.ppa_signed and bool(silicon.ppa_report),
        "physical": False,
    }
    implemented = {
        backend.name for backend in descriptor.backends if backend.status == "implemented"
    }
    for lane in BACKEND_LANES:
        declared[f"backend:{lane}"] = lane in implemented
    return declared


def facet_evidence_field(descriptor: ModelDescriptor, spec: FacetSpec) -> str:
    """Return the raw evidence text the descriptor holds for ``spec``."""
    if spec.evidence_field == "validation.evidence":
        return descriptor.validation.evidence
    if spec.evidence_field.startswith("silicon."):
        return str(getattr(descriptor.silicon, spec.evidence_field.split(".", 1)[1]))
    if spec.evidence_field.startswith("backends."):
        lane = spec.evidence_field.split(".")[1]
        return next(
            (backend.evidence for backend in descriptor.backends if backend.name == lane), ""
        )
    return ""


def _tree_files(root: Path) -> tuple[Path, ...]:
    return tuple(sorted(path for path in root.rglob("*.py") if "__pycache__" not in path.parts))


def compiler_subjects(repo_root: Path = REPO_ROOT) -> tuple[Subject, ...]:
    """Return the compiler subjects shared by every generated-RTL receipt."""
    subjects: list[Subject] = []
    tree = repo_root / _COMPILER_TREE
    if tree.is_dir():
        subjects.append(
            Subject("compiler", _COMPILER_TREE, sha256_tree(_tree_files(tree), repo_root), "tree")
        )
    for relative in _COMPILER_FILES:
        path = repo_root / relative
        if path.is_file():
            subjects.append(Subject("compiler", relative, sha256_file(path)))
    return tuple(subjects)


def current_digest(subject: Subject, repo_root: Path = REPO_ROOT) -> str | None:
    """Recompute a subject's digest from the current repository, ``None`` if absent."""
    path = repo_root / subject.path
    if subject.scope == "tree":
        if not path.is_dir():
            return None
        return sha256_tree(_tree_files(path), repo_root)
    if not path.is_file():
        return None
    if subject.scope == "contract-sections":
        return descriptor_contract_digest_of(path)
    return sha256_file(path)


def derive_subjects(
    class_name: str,
    facet: str,
    *,
    repo_root: Path = REPO_ROOT,
    evidence_refs: Iterable[str] = (),
    extra_subjects: Iterable[Subject] = (),
) -> tuple[Subject, ...]:
    """Derive the current subjects a receipt for ``facet`` must cover.

    Parameters
    ----------
    class_name:
        Registered class the receipt is for.
    facet:
        Facet name.
    repo_root:
        Repository root.
    evidence_refs:
        Evidence references to take validator and report subjects from; the
        descriptor's own field for the facet is always included.
    extra_subjects:
        Subjects the caller adds: the committed RTL a formal or synthesis lane
        covers (the recorder resolves it through the formal inventory tool)
        or a native backend source the registry cannot derive.

    Returns
    -------
    tuple[Subject, ...]
        Subjects with digests of the current content, de-duplicated by
        ``(kind, path)`` and sorted.
        Prose and inline configurations do not produce subjects.
    """
    spec = next(item for item in FACETS if item.name == facet)
    identity = identity_registry()[class_name]
    local_descriptor = (
        repo_root / "src/sc_neurocore/neurons/model_descriptors" / f"{class_name}.toml"
    )
    payload = tomllib.loads(local_descriptor.read_text()) if local_descriptor.is_file() else None
    subjects: dict[tuple[str, str], Subject] = {}

    def add(subject: Subject) -> None:
        subjects.setdefault((subject.kind, subject.path), subject)

    def add_file(kind: SubjectKind, relative: str) -> None:
        path = repo_root / relative
        if path.is_file():
            add(Subject(kind, relative, sha256_file(path)))

    descriptor_file = local_descriptor.relative_to(repo_root).as_posix()
    if payload is not None:
        add(
            Subject(
                "descriptor-contract",
                descriptor_file,
                descriptor_contract_digest(payload),
                "contract-sections",
            )
        )
    add_file("model-module", f"src/sc_neurocore/neurons/models/{identity.module}.py")
    for profile in identity.schema_profiles:
        for suffix in (".toml", ".json"):
            add_file(
                "schema-profile", f"src/sc_neurocore/neurons/model_schemas/{profile.stem}{suffix}"
            )
    refs = list(evidence_refs)
    if payload is not None:
        descriptor = parse_model_descriptor(payload)
        refs.append(facet_evidence_field(descriptor, spec))
        reproducibility = descriptor.reproducibility
        for candidate in (reproducibility.reference_config, reproducibility.golden_citation):
            for reference in parse_evidence_field(candidate, repo_root):
                if reference.kind == "artifact-file" and reference.is_resolved:
                    add_file("source-reference", reference.path)
        for reference in parse_evidence_field(descriptor.validation.evidence, repo_root):
            if reference.kind == "artifact-file" and reference.is_resolved:
                add_file("source-reference", reference.path)
    for raw in refs:
        for reference in parse_evidence_field(raw, repo_root):
            if not reference.is_resolved:
                continue
            if reference.kind in {"test-node", "test-file"}:
                add_file("validator", reference.path)
            else:
                kind: SubjectKind = (
                    "report" if "report" in spec.required_subjects else "source-reference"
                )
                add_file(kind, reference.path)
    if "compiler" in spec.subjects:
        for subject in compiler_subjects(repo_root):
            add(subject)
    if spec.name.startswith("backend:") and "native-backend" in spec.subjects:
        lane = spec.name.split(":", 1)[1]
        for relative in LANE_BUILD_INPUTS[lane]:
            add_file("native-backend", relative)
        trees = LANE_BUILD_TREES.get(lane, ())
        sources = (
            _lane_sources(parse_model_descriptor(payload), lane) if payload is not None else ()
        )
        if trees or sources:
            # One listing of the index serves the lane's folders and its sources.
            tracked = _tracked_or_none_tracked(repo_root)
            for tree in trees:
                for relative in _vendored_files(tree, repo_root, tracked):
                    add_file("native-backend", relative)
            accepted, _refused = _split_sources(sources, repo_root, tracked)
            for relative in accepted:
                add_file("native-backend", relative)
    for relative in (
        "tools/facet_receipt.py",
        "tools/facet_receipt_runtime.py",
        "tools/facet_receipt_evidence.py",
        "src/sc_neurocore/neurons/receipt_execution.py",
        "src/sc_neurocore/neurons/facet_receipts.py",
        "src/sc_neurocore/neurons/readiness.py",
    ):
        add_file("validator", relative)
    for subject in extra_subjects:
        add(subject)
    return tuple(
        subject for _key, subject in sorted(subjects.items()) if subject.kind in spec.subjects
    )


#: The parity words a compiled lane's receipt can state as its claim scope.
PARITY_CLAIM_SCOPES = frozenset({"exact", "ulp-bounded", "approximate"})
#: The claim scope of the reference lane: it is compared with itself, so it has no parity.
REFERENCE_CLAIM_SCOPE = "reference"


def backend_claim_scope(descriptor: ModelDescriptor, lane: str) -> str:
    """Return the claim scope a receipt of ``lane`` states, as the descriptor gives it today.

    Parameters
    ----------
    descriptor : ModelDescriptor
        The model's descriptor.
    lane : str
        A backend lane.

    Returns
    -------
    str
        ``reference`` for the Python lane; for another lane its parity word when
        that is ``exact``, ``ulp-bounded`` or ``approximate``; empty when the lane
        has no table or its parity is ``n/a``, so that no receipt of it can be
        recorded or credited.
    """
    if lane == "python":
        return REFERENCE_CLAIM_SCOPE
    return next(
        (
            backend.parity
            for backend in descriptor.backends
            if backend.name == lane and backend.parity in PARITY_CLAIM_SCOPES
        ),
        "",
    )


def verify_receipt(
    receipt: FacetReceipt,
    *,
    class_name: str,
    repo_root: Path = REPO_ROOT,
) -> tuple[FacetStatus, tuple[str, ...], tuple[str, ...]]:
    """Judge one receipt against the current repository.

    A backend lane's receipt is invalid when the descriptor of today gives the
    lane no claim scope or another one than the receipt states
    (:func:`backend_claim_scope`).

    Returns
    -------
    tuple[FacetStatus, tuple[str, ...], tuple[str, ...]]
        ``(status, changed_subject_paths, problems)`` where status is
        ``invalid`` (cannot credit), ``stale`` (creditable but a subject
        changed or vanished) or ``bound``.
    """
    problems = credit_problems(receipt, class_name=class_name)
    if problems:
        return "invalid", (), problems
    identity = identity_registry().get(class_name)
    if identity is None:
        return "invalid", (), ("unregistered receipt identity",)
    profiles = {item.stem for item in identity.schema_profiles} or {"hand"}
    if receipt.profile not in profiles:
        return "invalid", (), (f"unknown model profile: {receipt.profile}",)
    descriptor_file = (
        repo_root / "src/sc_neurocore/neurons/model_descriptors" / f"{class_name}.toml"
    )
    if not descriptor_file.is_file():
        return "invalid", (), ("current model descriptor is missing",)
    descriptor = parse_model_descriptor(tomllib.loads(descriptor_file.read_text()))
    selection_errors = evidence_selection_problems(
        receipt.evidence_refs, facet_evidence_field(descriptor, FACET_BY_NAME[receipt.facet])
    )
    if selection_errors:
        return "invalid", (), selection_errors
    lane = backend_lane(receipt.facet)
    if lane:
        # The parity word lies outside the descriptor's contract digest, so a change of it
        # moves no subject; the claim scope carries it instead.
        word = backend_claim_scope(descriptor, lane)
        if not word:
            return "invalid", (), (f"the descriptor gives lane {lane} no parity word",)
        if receipt.claim_scope != word:
            return (
                "invalid",
                (),
                (
                    f"claim scope {receipt.claim_scope!r} is not {word!r}, "
                    f"the word the descriptor gives lane {lane} today",
                ),
            )
    expected = derive_subjects(
        class_name, receipt.facet, repo_root=repo_root, evidence_refs=receipt.evidence_refs
    )
    present = {(subject.kind, subject.path, subject.scope) for subject in receipt.subjects}
    omitted = tuple(
        f"missing current subject: {subject.kind}:{subject.path}"
        for subject in expected
        if (subject.kind, subject.path, subject.scope) not in present
    )
    if omitted:
        return "invalid", (), omitted
    changed: list[str] = []
    for subject in receipt.subjects:
        digest = current_digest(subject, repo_root)
        if digest is None:
            changed.append(f"{subject.kind}:{subject.path} (missing)")
        elif digest != subject.sha256:
            changed.append(f"{subject.kind}:{subject.path}")
    if changed:
        return "stale", tuple(changed), ()
    return "bound", (), ()


def _facet_verification(
    spec: FacetSpec,
    *,
    declared: bool,
    evidence: tuple[EvidenceReference, ...],
    receipt_entry: tuple[Path, FacetReceipt] | None,
    class_name: str,
    repo_root: Path,
    source_problems: tuple[str, ...] = (),
) -> FacetVerification:
    receipt_name = receipt_entry[0].name if receipt_entry is not None else ""
    if not declared:
        return FacetVerification(spec.name, False, "not-declared", evidence, receipt_name, (), ())
    if source_problems:
        # A lane that names a file no checkout can digest is the descriptor's error;
        # it is reported before any receipt is judged.
        return FacetVerification(
            spec.name, True, "unavailable", evidence, receipt_name, (), source_problems
        )
    if receipt_entry is not None:
        status, changed, problems = verify_receipt(
            receipt_entry[1], class_name=class_name, repo_root=repo_root
        )
        return FacetVerification(spec.name, True, status, evidence, receipt_name, changed, problems)
    locatable = [reference for reference in evidence if reference.is_locatable]
    if not locatable:
        return FacetVerification(spec.name, True, "declared", evidence, "", (), ())
    unresolved = tuple(
        f"{reference.resolution}: {reference.raw}"
        for reference in locatable
        if not reference.is_resolved
    )
    if unresolved:
        return FacetVerification(spec.name, True, "unavailable", evidence, "", (), unresolved)
    return FacetVerification(spec.name, True, "located", evidence, "", (), ())


def _verified_science(kernel: int, bound: Mapping[str, bool]) -> int:
    if kernel < 3:
        return kernel
    if not bound["dynamics_faithful"]:
        return 3
    if not bound["class_validated"]:
        return 4
    return 5


def _verified_silicon(descriptor: ModelDescriptor, bound: Mapping[str, bool]) -> int | None:
    """Score verified flags through the canonical silicon ladder.

    Parameters
    ----------
    descriptor : ModelDescriptor
        Original proof anchors; the descriptor remains unchanged.
    bound : Mapping[str, bool]
        Verified statuses. A true status already requires a declared facet
        and a valid, source-bound receipt.

    Returns
    -------
    int or None
        Highest contiguous tier supported by the verified facets.
    """
    silicon = replace(
        descriptor.silicon,
        compiles=bound["rtl_compile"] or bound["cosim"],
        cosim_validated=bound["cosim"],
        synthesised=bound["synthesis"],
        timing_closed=bound["timing"],
        formally_equivalent=bound["formal_equivalence"],
        ppa_signed=bound["ppa"],
    )
    return silicon_tier(replace(descriptor, silicon=silicon))


def verify_model(
    class_name: str,
    *,
    repo_root: Path = REPO_ROOT,
    receipts: Mapping[tuple[str, str, str], tuple[Path, FacetReceipt]] | None = None,
    profile: str | None = None,
) -> ReadinessRecord:
    """Verify every facet of one registered class.

    Parameters
    ----------
    class_name:
        Registered class name (aliases are resolved by the caller).
    repo_root:
        Repository root the evidence paths are relative to.
    receipts:
        Newest receipts per ``(class_name, facet, profile)``; read from
        :data:`~sc_neurocore.neurons.facet_receipts.RECEIPT_DIR` when omitted.
    profile:
        Exact schema profile. Without a selection, a multi-profile model cannot
        receive a class-wide verified claim from one profile's evidence.
    """
    if receipts is None:
        receipts = latest_receipts()
    identity = identity_registry()[class_name]
    profiles = {item.stem for item in identity.schema_profiles} or {"hand"}
    selected_profile = (
        profile if profile is not None else (next(iter(profiles)) if len(profiles) == 1 else None)
    )
    if profile is not None and profile not in profiles:
        raise ValueError(f"unknown profile {profile!r} for {class_name}")
    payload = load_descriptor_payload(class_name)
    # The canonical identity inventory requires a shipped descriptor for every
    # registered model. Keep this fail-closed guard for a damaged installation;
    # no public call can reach it with the published package contents.
    if payload is None:  # pragma: no cover - guarded by the descriptor inventory
        facets = tuple(
            FacetVerification(spec.name, False, "not-declared", (), "", (), ()) for spec in FACETS
        )
        return ReadinessRecord(class_name, identity.kind, False, 0, None, 0, None, facets)
    descriptor = parse_model_descriptor(payload)
    declared = declared_facets(descriptor)
    verifications: list[FacetVerification] = []
    for spec in FACETS:
        evidence = parse_evidence_field(facet_evidence_field(descriptor, spec), repo_root)
        verifications.append(
            _facet_verification(
                spec,
                declared=declared[spec.name],
                evidence=evidence,
                receipt_entry=receipts.get((class_name, spec.name, selected_profile))
                if selected_profile is not None
                else None,
                class_name=class_name,
                repo_root=repo_root,
                source_problems=lane_source_problems(
                    _lane_sources(descriptor, spec.name.split(":", 1)[1]), repo_root
                )
                if spec.name.startswith("backend:") and declared[spec.name]
                else (),
            )
        )
    bound = {item.facet: item.status == "bound" for item in verifications}
    return ReadinessRecord(
        class_name=class_name,
        profile=selected_profile,
        kind=identity.kind,
        has_descriptor=True,
        declared_science=science_tier(descriptor),
        declared_silicon=silicon_tier(descriptor),
        verified_science=_verified_science(descriptor_completeness_tier(descriptor), bound),
        verified_silicon=_verified_silicon(descriptor, bound),
        facets=tuple(verifications),
    )


def readiness_report(
    *,
    repo_root: Path = REPO_ROOT,
    receipt_dir: Path = RECEIPT_DIR,
) -> dict[str, ReadinessRecord]:
    """Verify every registered class (aliases excluded), keyed by class name."""
    receipts = latest_receipts(receipt_dir)
    return {
        name: verify_model(name, repo_root=repo_root, receipts=receipts)
        for name, identity in identity_registry().items()
        if identity.kind != "api-alias"
    }


def summarise(records: Iterable[ReadinessRecord]) -> dict[str, Any]:
    """Return count summaries of declared versus verified readiness."""
    records = tuple(records)
    facet_status: dict[str, dict[str, int]] = {spec.name: {} for spec in FACETS}
    declared_science: dict[str, int] = {}
    verified_science: dict[str, int] = {}
    declared_silicon: dict[str, int] = {}
    verified_silicon: dict[str, int] = {}
    for record in records:
        declared_science[record.declared_science_label] = (
            declared_science.get(record.declared_science_label, 0) + 1
        )
        verified_science[record.verified_science_label] = (
            verified_science.get(record.verified_science_label, 0) + 1
        )
        declared_silicon[record.declared_silicon_label] = (
            declared_silicon.get(record.declared_silicon_label, 0) + 1
        )
        verified_silicon[record.verified_silicon_label] = (
            verified_silicon.get(record.verified_silicon_label, 0) + 1
        )
        for verification in record.facets:
            bucket = facet_status[verification.facet]
            bucket[verification.status] = bucket.get(verification.status, 0) + 1
    return {
        "models": len(records),
        "declared_science_tiers": dict(sorted(declared_science.items())),
        "verified_science_tiers": dict(sorted(verified_science.items())),
        "declared_silicon_tiers": dict(sorted(declared_silicon.items())),
        "verified_silicon_tiers": dict(sorted(verified_silicon.items())),
        "facet_statuses": {
            name: dict(sorted(statuses.items())) for name, statuses in facet_status.items()
        },
    }


__all__ = [
    "FACET_STATUSES",
    "LANE_BUILD_INPUTS",
    "LANE_BUILD_TREES",
    "REPO_ROOT",
    "FacetStatus",
    "FacetVerification",
    "PARITY_CLAIM_SCOPES",
    "REFERENCE_CLAIM_SCOPE",
    "ReadinessRecord",
    "backend_claim_scope",
    "compiler_subjects",
    "current_digest",
    "declared_facets",
    "derive_subjects",
    "facet_evidence_field",
    "lane_source_problems",
    "readiness_report",
    "summarise",
    "verify_model",
    "verify_receipt",
]
