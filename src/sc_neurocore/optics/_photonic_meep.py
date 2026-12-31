# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Meep photonic adapter

"""Translate photonic target contracts into optional Meep simulations."""

from __future__ import annotations

import math
from typing import Any, Dict, NamedTuple

from ._photonic_types import (
    PhotonicTarget,
    _require_positive,
)


#: Thickness of the absorbing layers that the builder asks for, in micrometres.
_ABSORBER_UM = 1.0
#: Way of the light between the builder's source and the absorber behind it, in micrometres.
_SOURCE_CLEARANCE_UM = 0.5
#: Cladding between the builder's waveguide and the absorbers beside it, in micrometres.
_CLADDING_UM = 1.0
#: Width of a pulse in frequency, as a share of its centre.
_PULSE_WIDTH = 0.2
#: Samples of the field at the output in one period of the light.
_SAMPLES_PER_PERIOD = 8


def _validate_vector(
    value: object,
    name: str,
    *,
    non_negative: bool = False,
    allow_infinity_z: bool = False,
) -> None:
    """Validate a three-coordinate serialisable Meep vector."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must contain exactly three coordinates")
    for index, coordinate in enumerate(value):
        if allow_infinity_z and index == 2 and coordinate == "Infinity":
            continue
        if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
            raise TypeError(f"{name}[{index}] must be numeric")
        if not math.isfinite(float(coordinate)):
            raise ValueError(f"{name}[{index}] must be finite")
        if non_negative and coordinate < 0:
            raise ValueError(f"{name}[{index}] must be non-negative")


def _validate_geometry(geometry: Dict[str, Any]) -> None:
    """Reject malformed Meep requests before importing or invoking Meep."""
    required = {"cell_size", "resolution", "sources", "geometry", "pml_layers"}
    missing = sorted(required.difference(geometry))
    if missing:
        raise ValueError(f"geometry is missing required keys: {', '.join(missing)}")

    _validate_vector(geometry["cell_size"], "cell_size", non_negative=True)
    cell_size = geometry["cell_size"]
    if cell_size[0] <= 0 or cell_size[1] <= 0:
        raise ValueError("cell_size x and y coordinates must be positive")
    resolution = geometry["resolution"]
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution <= 0:
        raise ValueError("resolution must be a positive integer")
    _require_positive(geometry["pml_layers"], "pml_layers")

    sources = geometry["sources"]
    if not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], dict):
        raise ValueError("sources must contain exactly one source dictionary")
    source = sources[0]
    required_source = {"type", "frequency", "center", "size"}
    if required_source.difference(source):
        raise ValueError("source dictionary is incomplete")
    if source["type"] != "GaussianSource":
        raise ValueError("source type must be GaussianSource; shares of light need a pulse")
    _require_positive(source["frequency"], "source frequency")
    _validate_vector(source["center"], "source center")
    _validate_vector(source["size"], "source size", non_negative=True)
    _require_positive(source.get("fwidth", 1.0), "source fwidth")

    objects = geometry["geometry"]
    if not isinstance(objects, list) or len(objects) != 1 or not isinstance(objects[0], dict):
        raise ValueError("geometry must contain exactly one block dictionary")
    block = objects[0]
    required_block = {"type", "material_index", "center", "size"}
    if required_block.difference(block):
        raise ValueError("block dictionary is incomplete")
    if block["type"] != "Block":
        raise ValueError("geometry object type must be Block")
    _require_positive(block["material_index"], "material_index")
    _validate_vector(block["center"], "block center")
    _validate_vector(block["size"], "block size", non_negative=True, allow_infinity_z=True)
    if block["size"][0] <= 0 or block["size"][1] <= 0:
        raise ValueError("block size x and y coordinates must be positive")
    if "wavelength_nm" in geometry:
        _require_positive(geometry["wavelength_nm"], "wavelength_nm")


def _validate_room(geometry: Dict[str, Any]) -> None:
    """Require a way for the light from the source to the far absorber, along the block.

    The light starts in the block, passes two monitors and ends in the absorber. A source inside
    an absorber, or absorbers that meet, leave nothing to measure.
    """
    index = geometry.get("substrate_index", 1.0)
    _require_positive(index, "substrate_index")
    inner = [side / 2 - geometry["pml_layers"] if side else 0.0 for side in geometry["cell_size"]]
    if min(inner[:2]) <= 0 or inner[2] < 0:
        raise ValueError("pml_layers fill the cell; the cell must be larger than two of them")
    source_x, source_y, _ = geometry["sources"][0]["center"]
    if abs(source_x) >= inner[0] or abs(source_y) >= inner[1]:
        raise ValueError("the source must lie between the absorbing layers")
    block = geometry["geometry"][0]
    near, far = (block["center"][0] + side * block["size"][0] / 2 for side in (-1, 1))
    if near > -inner[0] or far <= source_x:
        raise ValueError("the block must lead from the absorber behind the source past the source")


class _Passage(NamedTuple):
    """What one run of Meep leaves behind.

    Attributes
    ----------
    at_input : float
        Net flux to the right past the monitor behind the source.
    at_output : float
        Flux to the right past the monitor before the far absorber.
    input_fields : Any
        Fourier fields of the first monitor, which another run can subtract.
    field_left : float
        Largest intensity at the output in the last period of the light, as a share of the
        largest one in the run.
    """

    at_input: float
    at_output: float
    input_fields: Any
    field_left: float


def _source_of(mp: Any, spec: Dict[str, Any]) -> Any:
    """Build the light source of a request: a pulse from a line of current across the block."""
    frequency = spec["frequency"]
    return mp.Source(
        mp.GaussianSource(frequency, fwidth=spec.get("fwidth", _PULSE_WIDTH * frequency)),
        component=mp.Ez,
        center=mp.Vector3(*spec["center"]),
        size=mp.Vector3(*spec["size"]),
    )


def _pass_light(
    mp: Any, geometry: Dict[str, Any], run_time: float, incident: _Passage | None
) -> _Passage:
    """Send the light of a request along its block and measure it before and behind.

    Parameters
    ----------
    mp : Any
        The ``meep`` module.
    geometry : Dict[str, Any]
        A checked request.
    run_time : float
        Time to run after the end of the pulse, in units of Meep.
    incident : _Passage | None
        The run without an end of the block, whose light is subtracted at the input; ``None``
        makes that run.

    Returns
    -------
    _Passage
        The fluxes, the Fourier fields at the input and what is left of the field.
    """
    source, block = geometry["sources"][0], geometry["geometry"][0]
    cell, absorber = geometry["cell_size"], geometry["pml_layers"]
    height = mp.inf if block["size"][2] == "Infinity" or not cell[2] else block["size"][2]
    length = mp.inf if incident is None else block["size"][0]
    simulation = mp.Simulation(
        cell_size=mp.Vector3(*cell),
        resolution=geometry["resolution"],
        default_material=mp.Medium(index=geometry.get("substrate_index", 1.0)),
        sources=[_source_of(mp, source)],
        geometry=[
            mp.Block(
                size=mp.Vector3(length, block["size"][1], height),
                center=mp.Vector3(*block["center"]),
                material=mp.Medium(index=block["material_index"]),
            )
        ],
        boundary_layers=[mp.PML(absorber)],
    )
    start, end = source["center"][0], cell[0] / 2 - absorber
    near, far = (start + share * (end - start) for share in (0.1, 0.9))
    window = mp.Vector3(0, *(max(side - 2 * absorber, 0.0) for side in cell[1:]))
    before, behind = (
        simulation.add_flux(
            source["frequency"], 0, 1, mp.FluxRegion(center=mp.Vector3(place), size=window)
        )
        for place in (near, far)
    )
    if incident is not None:
        simulation.load_minus_flux_data(before, incident.input_fields)
    output = mp.Vector3(far, block["center"][1])
    intensities: list[float] = []

    def watch(running: Any) -> None:
        intensities.append(abs(running.get_field_point(mp.Ez, output)) ** 2)

    pause = 1 / (_SAMPLES_PER_PERIOD * source["frequency"])
    simulation.run(mp.at_every(pause, watch), until_after_sources=run_time)
    largest = max(intensities)
    return _Passage(
        at_input=float(mp.get_fluxes(before)[0]),
        at_output=float(mp.get_fluxes(behind)[0]),
        input_fields=simulation.get_flux_data(before),
        field_left=max(intensities[-_SAMPLES_PER_PERIOD:]) / largest if largest else 1.0,
    )


class MeepAdapter:
    """Build and execute Meep waveguide simulations when Meep is installed."""

    @staticmethod
    def is_available() -> bool:
        """Return whether the optional Meep dependency is importable.

        A folder on the import path that only bears the name is not Meep. Python imports it as an
        empty package.
        """
        try:
            import meep as meep_module
        except ImportError:
            return False
        return hasattr(meep_module, "Simulation")

    @staticmethod
    def build_waveguide_geometry(
        target: PhotonicTarget,
        waveguide_width_um: float = 0.5,
        length_um: float = 10.0,
        substrate_index: float = 1.45,
    ) -> Dict[str, Any]:
        """Describe a straight waveguide for :meth:`run_simulation`.

        The waveguide crosses the whole cell. A pulse starts in it, half a micrometre in front of
        the absorber behind it. A micrometre of the surrounding material and an absorber of
        one micrometre lie on either side.

        Parameters
        ----------
        target : PhotonicTarget
            Gives the wavelength, and the index of the core with it: 3.48 (silicon) above
            1,000 nm, 2.0 (silicon nitride) below.
        waveguide_width_um : float, default=0.5
            Width of the core.
        length_um : float, default=10.0
            Length of the cell, with an absorber of one micrometre at either end.
        substrate_index : float, default=1.45
            Refractive index of the material around the core.

        Returns
        -------
        Dict[str, Any]
            The request, made of plain values. Shorten its block to see what an end of the
            waveguide does.

        Raises
        ------
        TypeError
            ``target`` is no :class:`PhotonicTarget`.
        ValueError
            A size is not positive, the index is below one, or the length leaves the light no
            way between the source and the far absorber.
        """
        if not isinstance(target, PhotonicTarget):
            raise TypeError("target must be a PhotonicTarget")
        _require_positive(waveguide_width_um, "waveguide_width_um")
        _require_positive(length_um, "length_um")
        _require_positive(substrate_index, "substrate_index")
        if substrate_index < 1.0:
            raise ValueError("substrate_index must be at least one")
        shortest = 2 * _ABSORBER_UM + 2 * _SOURCE_CLEARANCE_UM
        if length_um <= shortest:
            raise ValueError(
                f"length_um must be greater than {shortest:g}, which the absorbers and the "
                f"source need, got {length_um}"
            )

        core_index = 3.48 if target.wavelength_nm > 1000 else 2.0
        frequency = 1000.0 / target.wavelength_nm
        source_x = -length_um / 2 + _ABSORBER_UM + _SOURCE_CLEARANCE_UM
        return {
            "cell_size": [length_um, waveguide_width_um + 2 * (_CLADDING_UM + _ABSORBER_UM), 0],
            "resolution": 20,
            "sources": [
                {
                    "type": "GaussianSource",
                    "frequency": frequency,
                    "fwidth": _PULSE_WIDTH * frequency,
                    "center": [source_x, 0, 0],
                    "size": [0, waveguide_width_um, 0],
                }
            ],
            "geometry": [
                {
                    "type": "Block",
                    "material_index": core_index,
                    "center": [0, 0, 0],
                    "size": [length_um, waveguide_width_um, "Infinity"],
                },
            ],
            "substrate_index": substrate_index,
            "pml_layers": _ABSORBER_UM,
            "wavelength_nm": target.wavelength_nm,
            "modulation": target.modulation.value,
        }

    @staticmethod
    def run_simulation(geometry: Dict[str, Any], run_time: float = 50.0) -> Dict[str, Any]:
        """Measure with Meep how much light passes a waveguide and how much comes back.

        Meep runs twice: first along the same block without an end, then along the block of the
        request. The light of the first run is what the second one is compared with, so a
        waveguide that crosses the whole cell passes everything and reflects nothing.

        A request that is incomplete, or that leaves the light no way to the far monitor, is
        refused with a :class:`ValueError` before Meep is looked for.

        Parameters
        ----------
        geometry : Dict[str, Any]
            A request in the form of :meth:`build_waveguide_geometry`. Its block starts in the
            absorber behind the source and may end anywhere behind it.
        run_time : float, default=50.0
            Time that Meep goes on after the end of the pulse, in the time that light needs for
            one micrometre in vacuum.

        Returns
        -------
        Dict[str, Any]
            ``transmission``, the light that passes the far monitor, and ``reflection``, the
            light that comes back to the monitor behind the source, each as a share of the light
            without an end of the block; what is missing from their sum left sideways.
            ``field_decay``, the largest intensity at the far monitor in the last period of the
            light as a share of the largest one in the run: unless it is close to zero, the
            pulse has not passed yet and the shares are not final. ``run_time`` and
            ``wavelength_nm`` repeat the request, and ``mock`` is always false.

        Raises
        ------
        ImportError
            Meep is not installed. No values are made up in its place.
        TypeError
            The request is no dictionary, or holds a value of the wrong kind.
        RuntimeError
            No light arrived at the far monitor.
        """
        _require_positive(run_time, "run_time")
        if not isinstance(geometry, dict):
            raise TypeError("geometry must be a dictionary")
        _validate_geometry(geometry)
        _validate_room(geometry)
        if not MeepAdapter.is_available():
            raise ImportError(
                "Meep is not installed; install Meep before requesting a photonic simulation"
            )

        import meep as mp

        whole = _pass_light(mp, geometry, run_time, None)
        if not min(whole.at_input, whole.at_output) > 0:
            raise RuntimeError("no light arrived at the far monitor; there is nothing to compare")
        ended = _pass_light(mp, geometry, run_time, whole)
        return {
            "transmission": ended.at_output / whole.at_output,
            "reflection": -ended.at_input / whole.at_input,
            "field_decay": ended.field_left,
            "run_time": run_time,
            "mock": False,
            "wavelength_nm": geometry.get("wavelength_nm", 1550.0),
        }


__all__ = ["MeepAdapter"]
