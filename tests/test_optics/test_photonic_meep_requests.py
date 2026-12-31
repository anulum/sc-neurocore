# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What a Meep request must hold, without Meep

"""A request to Meep is described, checked and refused on a host with or without Meep."""

from __future__ import annotations

from collections.abc import Callable
import copy
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from sc_neurocore.optics import MeepAdapter, PhotonicTarget


def _request() -> dict[str, Any]:
    """Describe the usual waveguide.

    Returns
    -------
    dict[str, Any]
        A request that Meep can run.
    """
    return MeepAdapter.build_waveguide_geometry(PhotonicTarget.lightmatter())


@pytest.mark.parametrize(
    ("target", "core_index"),
    [
        (PhotonicTarget.lightmatter(), 3.48),
        (PhotonicTarget.silicon_photonics(), 3.48),
        (PhotonicTarget.two_d_waveguide(), 2.0),
    ],
    ids=["1550 nm", "1310 nm", "850 nm"],
)
def test_the_builder_leaves_the_light_a_way(target: PhotonicTarget, core_index: float) -> None:
    """A pulse starts in the waveguide between the absorbers, with cladding on either side."""
    request = MeepAdapter.build_waveguide_geometry(target, waveguide_width_um=0.4, length_um=8.0)
    (source,), (block,) = request["sources"], request["geometry"]
    assert request["cell_size"] == [8.0, 4.4, 0]
    assert request["pml_layers"] == 1.0
    assert source["type"] == "GaussianSource"
    assert source["frequency"] == pytest.approx(1000 / target.wavelength_nm)
    assert source["fwidth"] == pytest.approx(200 / target.wavelength_nm)
    assert (source["center"], source["size"]) == ([-2.5, 0, 0], [0, 0.4, 0])
    assert (block["center"], block["size"]) == ([0, 0, 0], [8.0, 0.4, "Infinity"])
    assert (block["material_index"], request["substrate_index"]) == (core_index, 1.45)
    assert (request["wavelength_nm"], request["modulation"]) == (
        target.wavelength_nm,
        target.modulation.value,
    )


@pytest.mark.parametrize(
    ("sizes", "reason"),
    [
        ({"waveguide_width_um": 0.0}, "waveguide_width_um must be strictly positive"),
        ({"length_um": -1.0}, "length_um must be strictly positive"),
        ({"length_um": 3.0}, "length_um must be greater than 3"),
        ({"substrate_index": 0.0}, "substrate_index must be strictly positive"),
        ({"substrate_index": 0.9}, "substrate_index must be at least one"),
    ],
)
def test_the_builder_refuses_what_no_waveguide_has(sizes: dict[str, float], reason: str) -> None:
    """Sizes without room for the light, and an index below vacuum, are named."""
    with pytest.raises(ValueError, match=reason):
        MeepAdapter.build_waveguide_geometry(PhotonicTarget.lightmatter(), **sizes)


def _set(*path: str | int) -> Callable[[dict[str, Any], object], None]:
    """Return a change of one value of a request.

    Parameters
    ----------
    *path : str | int
        Keys and indices that lead to the value.

    Returns
    -------
    Callable[[dict[str, Any], object], None]
        Writes a value there.
    """

    def change(request: dict[str, Any], value: object) -> None:
        holder: Any = request
        for step in path[:-1]:
            holder = holder[step]
        holder[path[-1]] = value

    return change


SOURCE, BLOCK = ("sources", 0), ("geometry", 0)


@pytest.mark.parametrize(
    ("change", "value", "reason"),
    [
        (_set("cell_size"), [1.0, 2.0], "exactly three coordinates"),
        (_set("cell_size"), [float("nan"), 2.0, 0.0], r"cell_size\[0\] must be finite"),
        (_set("cell_size"), [-1.0, 2.0, 0.0], r"cell_size\[0\] must be non-negative"),
        (_set("cell_size"), [0.0, 2.0, 0.0], "cell_size x and y"),
        (_set("cell_size"), [10.0, 2.0, 0.0], "pml_layers fill the cell"),
        (_set("cell_size"), [10.0, 4.5, 1.0], "pml_layers fill the cell"),
        (_set("resolution"), 0, "resolution must be a positive integer"),
        (_set("pml_layers"), 0.0, "pml_layers must be strictly positive"),
        (_set("pml_layers"), 5.0, "pml_layers fill the cell"),
        (_set("sources"), [], "exactly one source"),
        (_set("sources"), [{"type": "GaussianSource"}], "source dictionary is incomplete"),
        (_set(*SOURCE, "type"), "ContinuousSource", "shares of light need a pulse"),
        (_set(*SOURCE, "frequency"), 0.0, "source frequency must be strictly positive"),
        (_set(*SOURCE, "fwidth"), 0.0, "source fwidth must be strictly positive"),
        (_set(*SOURCE, "center"), [-4.0, 0, 0], "source must lie between the absorbing layers"),
        (_set(*SOURCE, "center"), [-3.5, 1.25, 0], "source must lie between the absorbing layers"),
        (_set("geometry"), [], "exactly one block"),
        (_set("geometry"), [{"type": "Block"}], "block dictionary is incomplete"),
        (_set(*BLOCK, "type"), "Sphere", "object type must be Block"),
        (_set(*BLOCK, "material_index"), 0.0, "material_index must be strictly positive"),
        (_set(*BLOCK, "size"), [1.0, -1.0, "Infinity"], r"block size\[1\] must be non-negative"),
        (_set(*BLOCK, "size"), [0.0, 1.0, "Infinity"], "block size x and y"),
        (_set(*BLOCK, "size"), [7.0, 0.5, "Infinity"], "block must lead from the absorber"),
        (_set(*BLOCK, "center"), [-8.5, 0, 0], "block must lead from the absorber"),
        (_set("wavelength_nm"), 0.0, "wavelength_nm must be strictly positive"),
        (_set("substrate_index"), 0.0, "substrate_index must be strictly positive"),
    ],
)
def test_a_request_that_cannot_be_measured_is_refused(
    change: Callable[[dict[str, Any], object], None], value: object, reason: str
) -> None:
    """The refusal names what is wrong, whether Meep is installed or not."""
    request = copy.deepcopy(_request())
    change(request, value)
    with pytest.raises(ValueError, match=reason):
        MeepAdapter.run_simulation(request)


def test_a_missing_part_is_named() -> None:
    """A request without its sources says so."""
    request = _request()
    del request["sources"]
    with pytest.raises(ValueError, match="missing required keys: sources"):
        MeepAdapter.run_simulation(request)


def test_values_of_the_wrong_kind_are_refused() -> None:
    """A target, a request and a coordinate have to be what they stand for."""
    unknown: Any = object()
    with pytest.raises(TypeError, match="target must be a PhotonicTarget"):
        MeepAdapter.build_waveguide_geometry(unknown)
    with pytest.raises(TypeError, match="geometry must be a dictionary"):
        MeepAdapter.run_simulation(unknown)
    with pytest.raises(TypeError, match=r"cell_size\[0\] must be numeric"):
        MeepAdapter.run_simulation(_request() | {"cell_size": [True, 2.0, 0.0]})
    with pytest.raises(ValueError, match="run_time must be strictly positive"):
        MeepAdapter.run_simulation(_request(), run_time=0.0)


@pytest.mark.skipif(MeepAdapter.is_available(), reason="Meep is installed here")
def test_without_meep_no_values_are_made_up() -> None:
    """A request that could run is refused on a host that cannot run it."""
    with pytest.raises(ImportError, match="Meep is not installed"):
        MeepAdapter.run_simulation(_request())


@pytest.mark.skipif(MeepAdapter.is_available(), reason="Meep is installed here")
def test_a_folder_that_only_bears_the_name_is_not_meep(tmp_path: Path) -> None:
    """A folder called ``meep`` on the import path is imported by Python and refused here."""
    (tmp_path / "meep").mkdir()
    program = (
        "import meep\n"
        "from sc_neurocore.optics import MeepAdapter, PhotonicTarget\n"
        "print(MeepAdapter.is_available(), list(meep.__path__))\n"
        "MeepAdapter.run_simulation(\n"
        "    MeepAdapter.build_waveguide_geometry(PhotonicTarget.lightmatter())\n"
        ")\n"
    )
    search = os.pathsep.join([str(tmp_path), *(entry for entry in sys.path if entry)])
    done = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "PYTHONPATH": search},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.stdout.startswith("False ") and str(tmp_path / "meep") in done.stdout, done.stderr
    assert done.returncode == 1
    assert "ImportError: Meep is not installed" in done.stderr
