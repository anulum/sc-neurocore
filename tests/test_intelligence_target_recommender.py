# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Compiler target recommender contracts

"""Contracts for compiler target recommendation and score filtering."""

import pytest

from sc_neurocore.compiler.intelligence import recommend_target

_COMPLEX_EQS = {"v": "a + b + c + d + e + f + g - h"}


def test_recommend_target_applies_frequency_floor() -> None:
    """A very high minimum frequency exercises the frequency-floor filter."""
    relaxed = recommend_target({"v": "x + 1"})
    constrained = recommend_target({"v": "x + 1"}, min_freq_mhz=1.0e9)

    assert len(constrained) <= len(relaxed)


def test_recommend_target_scores_complex_models() -> None:
    """A high-operation-count model yields non-negative scored recommendations."""
    recommendations = recommend_target(_COMPLEX_EQS)

    assert recommendations
    assert all(result.score >= 0 for result in recommendations)


@pytest.mark.parametrize("limit", [0.0, 500.0])
def test_recommend_target_refuses_a_power_limit(limit: float) -> None:
    """The profiles state no power, so a limit cannot be applied and is refused."""
    with pytest.raises(ValueError, match="hardware profiles state no power"):
        recommend_target({"v": "x + 1"}, max_power_mw=limit)


def test_recommend_target_keeps_each_limit_exactly() -> None:
    """A profile at the limit stays, one beyond it goes, and one without a stated clock stays."""
    from sc_neurocore.compiler.platforms import get_profile, list_profile_names

    profiles = {name: get_profile(name) for name in list_profile_names()}
    found = {
        result.profile_name
        for result in recommend_target(
            {"v": "x + 1"},
            min_freq_mhz=450,
            max_data_width=18,
            require_class="fpga",
            top_n=len(profiles),
        )
    }
    assert found == {
        name
        for name, profile in profiles.items()
        if profile.platform_class == "fpga"
        and profile.data_width <= 18
        and (profile.max_freq_mhz is None or profile.max_freq_mhz >= 450)
    }
    assert "artix7" in found
