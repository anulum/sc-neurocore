# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The release profile of the Rust workspace

"""A panic in the released engine must reach Python as an exception."""

from __future__ import annotations

import tomllib
from pathlib import Path


def test_workspace_release_profile_unwinds_on_panic() -> None:
    """The workspace unwinds on a panic, and the engine declares no profile of its own."""
    project_root = Path(__file__).resolve().parents[1]
    manifest = tomllib.loads((project_root / "Cargo.toml").read_text(encoding="utf-8"))
    release = manifest["profile"]["release"]
    assert release["panic"] == "unwind"
    assert "overflow-checks" not in release

    engine = project_root / "engine" / "Cargo.toml"
    assert "profile" not in tomllib.loads(engine.read_text(encoding="utf-8"))
