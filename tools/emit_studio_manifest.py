#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — studio schema-A CapabilityManifest emitter

"""Emit (or check) the SC-NeuroCore studio federation envelope artifact.

This is the federation-gate artifact the SCPN-STUDIO keeper consumes — the schema-A
manifest carrying ``contract_era`` + ``evidence_types`` + ``verbs`` + ``content_digest``,
wrapped with the repository's real ``architecture-map.v2`` block for hub federation.

Requires the optional ``federation`` extra (``scpn-studio-platform``). ``--check`` fails
if the committed artifact is not, character for character, what the producer writes, so a
new verb, evidence schema or release version cannot leave a stale federation manifest behind.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Protocol, cast

from scpn_studio_platform.manifest import CapabilityManifest

from sc_neurocore.federation.manifest import build_manifest

_ARTIFACT = Path(__file__).resolve().parents[1] / "docs" / "_generated" / "studio_manifest.json"


class _CapabilityManifestModule(Protocol):
    """Typed subset loaded from ``tools/capability_manifest.py``."""

    def build_architecture_map(self, repo: Path) -> dict[str, Any]:
        """Build the checked architecture-map block for the repository."""


def _load_capability_manifest_module() -> _CapabilityManifestModule:
    """Load the repository capability-manifest helper without requiring ``tools`` as a package."""
    path = Path(__file__).resolve().with_name("capability_manifest.py")
    spec = importlib.util.spec_from_file_location("_sc_neurocore_capability_manifest", path)
    if spec is None or spec.loader is None:  # pragma: no cover - importlib contract guard.
        raise RuntimeError(f"cannot load capability manifest helper from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return cast(_CapabilityManifestModule, module)


def build_architecture_map_extension() -> dict[str, Any]:
    """Return the real architecture-map.v2 block used by the Studio federation envelope."""
    repo = Path(__file__).resolve().parents[1]
    return _load_capability_manifest_module().build_architecture_map(repo)


def render(*, manifest: CapabilityManifest | None = None) -> str:
    """Return the deterministic Studio federation envelope JSON.

    Parameters
    ----------
    manifest : CapabilityManifest | None, default=None
        Exact producer manifest to serialise, including a selected local UI
        contract. Omission uses the published default. No host overlay is applied.

    Returns
    -------
    str
        The schema-A :class:`~scpn_studio_platform.manifest.CapabilityManifest`
        and architecture-map block serialised as sorted-key JSON with a trailing
        newline.
    """
    payload = {
        "schema_a": (build_manifest() if manifest is None else manifest).to_dict(),
        "architecture_map": build_architecture_map_extension(),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write the artifact, or check a committed copy against the producer.

    Parameters
    ----------
    argv : list[str] | None, default=None
        Command-line arguments; ``sys.argv`` when omitted.

    Returns
    -------
    int
        ``0`` on success, ``1`` when ``--check`` finds a missing or stale artifact.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--artifact",
        type=Path,
        default=_ARTIFACT,
        help="Manifest file to write or check; the committed one by default.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if the committed artifact differs from the producer (no write).",
    )
    args = parser.parse_args(argv)

    artifact: Path = args.artifact
    rendered = render()
    if args.check:
        if not artifact.exists():
            print(f"{artifact} is missing; run `python tools/emit_studio_manifest.py`.")
            return 1
        # The version stamp is a constant of this source tree, so every host renders the
        # same text and nothing in it needs an exemption.
        if artifact.read_bytes() != rendered.encode("utf-8"):
            print(f"{artifact} is stale; run `python tools/emit_studio_manifest.py`.")
            return 1
        return 0

    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"wrote {artifact}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
