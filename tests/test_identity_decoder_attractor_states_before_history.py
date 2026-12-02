# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for attractor extraction before any substrate history

"""Attractor extraction on a substrate that has not stepped yet."""

from __future__ import annotations

from sc_neurocore.identity.decoder import StateDecoder
from sc_neurocore.identity.substrate import IdentitySubstrate


def test_decoder_finds_no_attractor_before_any_history() -> None:
    """Before the substrate has stepped, there are fewer than three trains and so no attractor states."""
    decoder = StateDecoder(IdentitySubstrate(n_cortical=8))

    assert decoder.extract_attractor_states() == []
