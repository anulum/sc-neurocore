# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the factors for differences across a chip

"""State the factors for the delays of a chip, and refuse what cannot be one.

``test_variation_with_opensta.py`` applies them to a path.
"""

from __future__ import annotations

from dataclasses import astuple

import pytest

from sc_neurocore.asic_flow.asic_flow import OCVConfig


def test_the_conservative_factors_are_wider() -> None:
    """Leave more room on both sides of every delay than the default does."""
    early = slice(0, None, 2)
    late = slice(1, None, 2)
    wide, usual = astuple(OCVConfig.conservative()), astuple(OCVConfig())

    assert all(a < b < 1 for a, b in zip(wide[early], usual[early]))
    assert all(a > b > 1 for a, b in zip(wide[late], usual[late]))


def test_a_factor_is_written_as_it_was_stated() -> None:
    """Round nothing: a small difference would be lost."""
    fragment = OCVConfig(data_net_late=1.00049).generate_sdc_fragment()

    assert "set_timing_derate -late -data -net_delay 1.00049\n" in fragment


@pytest.mark.parametrize("early", [0.0, -0.9, float("nan"), 1.01])
@pytest.mark.parametrize("kind", ["data_cell", "data_net", "clock_cell", "clock_net"])
def test_a_factor_that_cannot_be_one_is_refused(kind: str, early: float) -> None:
    """Name the pair of factors that is wrong."""
    factors = OCVConfig(**{f"{kind}_early": early, f"{kind}_late": 1.0})

    with pytest.raises(ValueError, match=f"the factors of the {kind.replace('_', ' ')}s are"):
        factors.generate_sdc_fragment()


def test_a_factor_without_an_end_is_refused() -> None:
    """Refuse an infinite late factor."""
    with pytest.raises(ValueError, match="the factors of the clock nets are 0.97 and inf"):
        OCVConfig(clock_net_late=float("inf")).generate_sdc_fragment()


def test_equal_factors_are_allowed() -> None:
    """Accept a chip without differences."""
    assert OCVConfig(1, 1, 1, 1, 1, 1, 1, 1).generate_sdc_fragment().count("set_timing_derate") == 8
