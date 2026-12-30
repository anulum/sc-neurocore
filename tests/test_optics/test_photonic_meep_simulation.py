# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The Meep adapter measured against known answers

"""The Meep adapter runs the real Meep, and its shares agree with what is known."""

from __future__ import annotations

from typing import Any

import pytest

from sc_neurocore.optics import MeepAdapter, PhotonicTarget

pytest.importorskip("meep", reason="Meep comes from conda-forge; see tools/meep/pixi.toml")


def _ending_at(x: float, request: dict[str, Any]) -> dict[str, Any]:
    """Shorten the block of a request.

    Parameters
    ----------
    x : float
        Where the block ends; it still starts at the left side of the cell.
    request : dict[str, Any]
        A request whose block crosses the cell; it is changed.

    Returns
    -------
    dict[str, Any]
        The request.
    """
    left = -request["cell_size"][0] / 2
    block = request["geometry"][0]
    block["size"][0], block["center"][0] = x - left, (x + left) / 2
    return request


def test_a_waveguide_without_an_end_passes_all_light() -> None:
    """Nothing comes back from it, and the record says what was asked for."""
    request = MeepAdapter.build_waveguide_geometry(PhotonicTarget.silicon_photonics())
    record = MeepAdapter.run_simulation(request, run_time=20.0)
    assert record.pop("field_decay") < 1e-4
    assert record == {
        "transmission": pytest.approx(1.0, abs=1e-9),
        "reflection": pytest.approx(0.0, abs=1e-9),
        "run_time": 20.0,
        "mock": False,
        "wavelength_nm": 1310.0,
    }


@pytest.mark.parametrize("around", [1.45, 1.0, 2.0])
def test_the_end_of_a_wide_waveguide_reflects_as_fresnel_says(around: float) -> None:
    """Light in a guide of three micrometres meets its end almost as a plane wave does.

    For that wave the reflected share is the square of the difference of both indices over their
    sum: 2.5 % from an index of 2 into glass, 11 % into air, and nothing without a difference.
    The part of the light that runs at an angle to the guide reflects more, so this is the least.
    """
    request = MeepAdapter.build_waveguide_geometry(
        PhotonicTarget.lightmatter(), waveguide_width_um=3.0, substrate_index=around
    )
    request["geometry"][0]["material_index"] = 2.0
    if around == 1.0:
        del request["substrate_index"], request["wavelength_nm"]
    record = MeepAdapter.run_simulation(_ending_at(1.0, request))
    expected = ((2.0 - around) / (2.0 + around)) ** 2
    assert expected - 1e-9 <= record["reflection"] <= 1.25 * expected + 1e-9
    assert 0.8 < record["transmission"] + record["reflection"] <= 1.0 + 1e-9
    assert record["wavelength_nm"] == 1550.0


def test_the_end_of_a_narrow_waveguide_sends_light_sideways() -> None:
    """Silicon in glass reflects more than a plane wave, and part of the light leaves the way."""
    request = MeepAdapter.build_waveguide_geometry(PhotonicTarget.lightmatter())
    record = MeepAdapter.run_simulation(_ending_at(1.0, request))
    plane = ((3.48 - 1.45) / (3.48 + 1.45)) ** 2
    assert plane < record["reflection"] < 2 * plane
    assert 0.2 < record["transmission"] < 1.0 - record["reflection"] - 0.1


def test_a_waveguide_with_a_height_is_measured_as_well() -> None:
    """A cell with a third side runs in three dimensions, with the block's own height."""
    request = MeepAdapter.build_waveguide_geometry(PhotonicTarget.lightmatter(), length_um=6.0)
    request |= {"cell_size": [6.0, 3.0, 3.0], "pml_layers": 0.8, "resolution": 10}
    request["geometry"][0]["size"][2] = request["sources"][0]["size"][2] = 0.3
    record = MeepAdapter.run_simulation(_ending_at(0.5, request), run_time=20.0)
    assert 0.0 < record["reflection"] < 1.0 - record["transmission"] < 1.0


def test_light_that_never_arrives_is_no_result() -> None:
    """A run that ends before the pulse is through has nothing to compare."""
    request = MeepAdapter.build_waveguide_geometry(PhotonicTarget.lightmatter())
    request["sources"][0]["fwidth"] = 5.0 * request["sources"][0]["frequency"]
    with pytest.raises(RuntimeError, match="no light arrived at the far monitor"):
        MeepAdapter.run_simulation(request, run_time=0.01)
