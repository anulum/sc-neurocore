# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Test of the pinned Mojo in the reports of the batch benchmarks

"""Ask the checkout for the Mojo that it pins. The laid-out hosts of the other tests leave that environment out."""

from __future__ import annotations

from benchmarks._measured_lanes import runtime_environment
from tests.studio_linked_installation import REPOSITORY


def test_the_pinned_mojo_is_named_where_its_environment_is_installed() -> None:
    """A checkout without the environment is not asked, because the question would download it."""
    installed = (REPOSITORY / "src/sc_neurocore/accel/mojo/.pixi").is_dir()
    answer = str(runtime_environment(REPOSITORY, "alpha", [])["mojo_pixi"])
    assert answer.startswith("Mojo " if installed else "unavailable")
