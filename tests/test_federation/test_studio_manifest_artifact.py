# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — studio schema-A manifest artifact drift guard

"""Drift guard + envelope shape checks for the emitted studio CapabilityManifest.

The committed ``docs/_generated/studio_manifest.json`` is the federation-gate envelope
the SCPN-STUDIO keeper reviews. These tests keep it in lock-step with
:func:`sc_neurocore.federation.manifest.build_manifest` plus the real architecture-map
generator and assert the envelope shape the Hub split gate requires. Guarded by
``pytest.importorskip`` so they skip cleanly without the optional ``federation`` extra.
"""

from __future__ import annotations

import json
import re
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from sc_neurocore import __version__ as SOURCE_VERSION

pytest.importorskip("scpn_studio_platform")

_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST = _ROOT / "docs" / "_generated" / "studio_manifest.json"


def test_committed_artifact_matches_the_producer() -> None:
    """Compare every byte of the committed file with the public renderer."""
    from tools.emit_studio_manifest import render

    assert _MANIFEST.read_bytes() == render().encode("utf-8")


def test_manifest_default_version_matches_source_package() -> None:
    """The manifest default version equals the source package version."""
    from sc_neurocore.federation import build_manifest

    from sc_neurocore.federation.manifest import STUDIO_VERSION

    assert STUDIO_VERSION == SOURCE_VERSION
    assert build_manifest().studio_version == SOURCE_VERSION


def test_manifest_and_optional_extra_admit_the_installed_platform() -> None:
    """The Hub and the package installer must admit the same Platform releases."""
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    (dependency,) = project["optional-dependencies"]["federation"]
    requirement = Requirement(dependency)
    assert requirement.name == "scpn-studio-platform"
    assert version(requirement.name) in requirement.specifier
    platform = json.loads(_MANIFEST.read_bytes())["schema_a"]["platform_sdk"]
    assert requirement.specifier == SpecifierSet(platform)
    profile = (_ROOT / "requirements" / "federation.in").read_text(encoding="utf-8")
    (profile_entry,) = (line for line in profile.splitlines() if line and not line.startswith("#"))
    assert Requirement(profile_entry) == requirement
    assert "0.11.2" not in requirement.specifier
    assert "0.11.3" in requirement.specifier
    assert "0.12.0" in requirement.specifier
    assert "0.13.0" not in requirement.specifier


def test_consumer_requires_explicit_support_for_the_emitted_era() -> None:
    """Exercise the default refusal and the Hub's complete opt-in import path."""
    from scpn_studio_platform.manifest.aggregate import aggregate_federation, load_manifest_envelope
    from scpn_studio_platform.manifest.federation import validate_studio_manifest

    envelope = json.loads(_MANIFEST.read_bytes())
    schema = envelope["schema_a"]
    verdict = validate_studio_manifest(schema)
    assert not verdict.admitted
    assert verdict.contract_era == "v2"
    assert any("contract_era v2" in reason for reason in verdict.rejections)
    with pytest.raises(ValueError, match="contract_era v2"):
        load_manifest_envelope(envelope)
    with pytest.raises(ValueError, match="contract_era v2"):
        aggregate_federation([envelope])

    eras = ("v2",)
    accepted = validate_studio_manifest(schema, supported_eras=eras)
    assert accepted.admitted
    assert not accepted.rejections
    loaded = load_manifest_envelope(envelope, supported_eras=eras)
    snapshot = aggregate_federation([loaded], supported_eras=eras)
    expected = json.loads(_MANIFEST.read_bytes())
    assert loaded == expected
    assert snapshot["studios"] == [expected]
    assert snapshot["evidence"] == []


def test_artifact_is_schema_a_envelope_well_formed() -> None:
    """The committed envelope carries the schema, verbs, evidence types and architecture map."""
    envelope = json.loads(_MANIFEST.read_bytes())
    assert set(envelope) == {"architecture_map", "schema_a"}
    payload = envelope["schema_a"]
    assert payload["studio"] == "sc-neurocore"
    assert payload["studio_version"] == SOURCE_VERSION
    assert payload["contract_era"] == "v2"
    assert payload["platform_sdk"] == ">=0.11.3,<0.13"
    assert payload["ui_module"] == {
        "remote_entry": "https://www.anulum.org/studios/sc-neurocore/remoteEntry.js",
        "exposes": ["./SnnStudioPanel"],
        "federation": "module-federation-2",
    }
    assert _DIGEST_RE.match(payload["content_digest"]), payload["content_digest"]
    verbs = [verb["verb"] if isinstance(verb, dict) else verb for verb in payload["verbs"]]
    assert len(verbs) == len(set(verbs)) == 8, "the SC-NeuroCore vertical advertises eight verbs"
    evidence_types = payload["evidence_types"]
    assert all(schema.endswith(".v1") for schema in evidence_types)
    assert len(evidence_types) == len(set(evidence_types)) == 7

    architecture_map = envelope["architecture_map"]
    assert architecture_map["version"] == "architecture-map.v2"
    assert {"backends", "capabilities", "interfaces", "cross_repo", "boundaries"} <= set(
        architecture_map
    )
    assert any(backend["name"] == "rust" for backend in architecture_map["backends"])
    assert any(interface["kind"] == "rest" for interface in architecture_map["interfaces"])
    assert any(edge["sibling"] == "SCPN-CONTROL" for edge in architecture_map["cross_repo"])
