# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Photonic FDTD solvers

"""One- and two-dimensional finite-difference photonic reference solvers."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np
import numpy.typing as npt

from ._photonic_types import _require_finite, _require_non_negative, _require_positive


_EPS0 = 8.854e-12
_MU0 = 4.0 * math.pi * 1e-7
_IMPEDANCE_SQUARED = _MU0 / _EPS0
# Attenuation of the field on the way through a one-dimensional boundary and back.
_ABSORPTION_NEPER = 7.0


def _require_count(value: int, name: str, minimum: int = 0) -> None:
    """Reject a Boolean, non-integer, or undersized count."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _boundary_depth(
    cells: int, layers: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return how deep each electric and magnetic sample lies in a boundary, from 0 to 1."""
    places = np.arange(cells, dtype=np.float64)
    electric, magnetic = (
        np.maximum(0.0, layers - np.minimum(at, cells - 1 - at)) / layers
        for at in (places, places + 0.5)
    )
    return electric, magnetic


class FDTDSolver:
    """One-dimensional Yee-grid solver for waveguide co-simulation.

    The solver applies a quadratic-ramp multiplicative absorbing boundary at
    each end. It is a bounded reference implementation for pulse propagation,
    dispersion, and loss checks; use :class:`FDTD2DSolver` when split-field
    Berenger PML is required.
    """

    def __init__(
        self,
        grid_size: int = 1000,
        dx_um: float = 0.01,
        dt_factor: float = 0.5,
        refractive_index: float = 3.48,
        boundary_cells: int = 20,
    ):
        _require_count(grid_size, "grid_size", minimum=3)
        _require_count(boundary_cells, "boundary_cells", minimum=1)
        if boundary_cells > grid_size:
            raise ValueError("boundary_cells cannot exceed grid_size")
        _require_positive(dx_um, "dx_um")
        _require_positive(dt_factor, "dt_factor")
        _require_positive(refractive_index, "refractive_index")
        if dt_factor > min(1.0, refractive_index):
            raise ValueError(
                "dt_factor must not exceed the one-dimensional CFL limit of 1, nor refractive_index"
            )

        self.grid_size = grid_size
        self.dx = dx_um * 1e-6
        self.c0 = 3e8
        self.n = refractive_index
        self.v = self.c0 / self.n
        self.dt = dt_factor * self.dx / self.c0
        self.ez: npt.NDArray[np.float64] = np.zeros(grid_size, dtype=np.float64)
        self.hy: npt.NDArray[np.float64] = np.zeros(grid_size, dtype=np.float64)
        self._loss_per_metre = 0.0

        self.boundary_cells = boundary_cells
        # Both fields lose the same share at each place, which matches the impedance.
        depth = _boundary_depth(grid_size, boundary_cells)
        cells_per_step = self.v * self.dt / self.dx
        rate = 2.0 * _ABSORPTION_NEPER * cells_per_step / boundary_cells
        self._abc_taper: npt.NDArray[np.float64] = np.exp(-rate * depth[0] ** 3)
        self._abc_taper_h: npt.NDArray[np.float64] = np.exp(-rate * depth[1] ** 3)

    def set_loss(self, loss_db_per_cm: float) -> None:
        """Set non-negative propagation loss in decibels per centimetre."""
        _require_non_negative(loss_db_per_cm, "loss_db_per_cm")
        self._loss_per_metre = loss_db_per_cm * 100.0

    def inject_pulse(
        self,
        position: int,
        wavelength_nm: float = 1550.0,
        amplitude: float = 1.0,
        phase: float = 0.0,
    ) -> None:
        """Inject a Gaussian-envelope optical pulse at a grid position."""
        _require_count(position, "position")
        if position >= self.grid_size:
            raise ValueError(f"position {position} is outside a {self.grid_size}-cell grid")
        _require_positive(wavelength_nm, "wavelength_nm")
        _require_non_negative(amplitude, "amplitude")
        _require_finite(phase, "phase")

        sigma = 20
        cells = np.arange(
            max(0, position - 3 * sigma), min(self.grid_size, position + 3 * sigma + 1)
        )
        offset = cells - position
        wavenumber = 2.0 * math.pi * self.n * self.dx / (wavelength_nm * 1e-9)
        envelope = amplitude * np.exp(-0.5 * (offset / sigma) ** 2)
        self.ez[cells] += envelope * np.cos(wavenumber * offset + phase)

    def step(self, n_steps: int = 1) -> None:
        """Advance the simulation by ``n_steps`` timesteps."""
        _require_count(n_steps, "n_steps")
        coeff_e = self.dt / (self.dx * self.n**2 * _EPS0)
        coeff_h = self.dt / (self.dx * _MU0)

        # The way of the wave in one timestep, in metres, decides its loss.
        loss_factor = 10.0 ** (-self._loss_per_metre * self.v * self.dt / 20.0)

        for _ in range(n_steps):
            self.hy[:-1] += coeff_h * (self.ez[1:] - self.ez[:-1])
            self.ez[1:] += coeff_e * (self.hy[1:] - self.hy[:-1])
            self.ez *= loss_factor * self._abc_taper
            self.hy *= loss_factor * self._abc_taper_h

    def field_energy(self) -> float:
        """Return the energy of both fields in units of half a cell of vacuum at 1 V/m."""
        return float(np.sum((self.n * self.ez) ** 2) + _IMPEDANCE_SQUARED * np.sum(self.hy**2))

    def snapshot(self) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Return independent copies of the electric and magnetic fields."""
        return self.ez.copy(), self.hy.copy()


class FDTD2DSolver:
    """Two-dimensional TE Yee-grid solver with split-field Berenger PML."""

    def __init__(
        self,
        nx: int = 200,
        ny: int = 100,
        dx_um: float = 0.01,
        dy_um: float = 0.01,
        dt_factor: float = 0.5,
        pml_layers: int = 10,
    ):
        _require_count(nx, "nx", minimum=3)
        _require_count(ny, "ny", minimum=3)
        _require_count(pml_layers, "pml_layers", minimum=1)
        if pml_layers >= min(nx, ny):
            raise ValueError("pml_layers must be smaller than both grid dimensions")
        _require_positive(dx_um, "dx_um")
        _require_positive(dy_um, "dy_um")
        _require_positive(dt_factor, "dt_factor")
        if dt_factor > 1.0:
            raise ValueError("dt_factor must not exceed the two-dimensional CFL scale factor of 1")

        self.nx = nx
        self.ny = ny
        self.dx = dx_um * 1e-6
        self.dy = dy_um * 1e-6
        self.c0 = 3e8
        ds_min = min(self.dx, self.dy)
        self.dt = dt_factor * ds_min / (self.c0 * math.sqrt(2))
        self.pml_layers = pml_layers

        self.ezx: np.ndarray[Any, Any] = np.zeros((nx, ny), dtype=np.float64)
        self.ezy: np.ndarray[Any, Any] = np.zeros((nx, ny), dtype=np.float64)
        self.ez: np.ndarray[Any, Any] = np.zeros((nx, ny), dtype=np.float64)
        self.hx: np.ndarray[Any, Any] = np.zeros((nx, ny), dtype=np.float64)
        self.hy: np.ndarray[Any, Any] = np.zeros((nx, ny), dtype=np.float64)
        self.n_map: npt.NDArray[np.float64] = np.ones((nx, ny), dtype=np.float64)
        self.sigma_x: npt.NDArray[np.float64] = np.zeros((nx, ny), dtype=np.float64)
        self.sigma_y: npt.NDArray[np.float64] = np.zeros((nx, ny), dtype=np.float64)
        self._build_pml()

    def _build_pml(self) -> None:
        """Construct Berenger PML electric-conductivity profiles."""
        x_depth = _boundary_depth(self.nx, self.pml_layers)
        y_depth = _boundary_depth(self.ny, self.pml_layers)
        x_max = 5.0 / (120.0 * math.pi * self.dx)
        y_max = 5.0 / (120.0 * math.pi * self.dy)
        self.sigma_x[:] = x_max * x_depth[0][:, None] ** 3
        self.sigma_y[:] = y_max * y_depth[0][None, :] ** 3
        # The magnetic fields lie half a cell further on.
        self._sigma_x_h = x_max * x_depth[1][:, None] ** 3
        self._sigma_y_h = y_max * y_depth[1][None, :] ** 3

    def set_waveguide(
        self,
        y_center: int,
        width_cells: int,
        refractive_index: float = 3.48,
        x_start: int = 0,
        x_end: Optional[int] = None,
    ) -> None:
        """Define a horizontal waveguide stripe on the material map."""
        _require_count(y_center, "y_center")
        _require_count(width_cells, "width_cells", minimum=1)
        _require_count(x_start, "x_start")
        if not 0 <= y_center < self.ny:
            raise ValueError(f"y_center {y_center} is outside a {self.ny}-cell grid")
        if x_end is not None:
            _require_count(x_end, "x_end")
        _require_positive(refractive_index, "refractive_index")
        if refractive_index < 1.0:
            raise ValueError(f"Invalid refractive index: {refractive_index}. Must be >= 1.0.")

        effective_end = self.nx if x_end is None else x_end
        effective_start = max(0, min(self.nx, x_start))
        effective_end = max(0, min(self.nx, effective_end))
        if effective_start >= effective_end:
            raise ValueError("x_start must be smaller than x_end after grid clipping")
        y_lo = max(0, min(self.ny, y_center - width_cells // 2))
        y_hi = max(0, min(self.ny, y_lo + width_cells))
        self.n_map[effective_start:effective_end, y_lo:y_hi] = refractive_index

    def inject_source(
        self,
        x: int,
        y: int,
        wavelength_nm: float = 1550.0,
        amplitude: float = 1.0,
        sigma_cells: int = 10,
    ) -> None:
        """Inject a two-dimensional Gaussian electric-field source."""
        _require_count(x, "x")
        _require_count(y, "y")
        _require_count(sigma_cells, "sigma_cells", minimum=1)
        _require_positive(wavelength_nm, "wavelength_nm")
        _require_non_negative(amplitude, "amplitude")
        if not (0 <= x < self.nx) or not (0 <= y < self.ny):
            raise ValueError(f"Source injection ({x}, {y}) out of bounds [{self.nx}, {self.ny}]")

        reach = 3 * sigma_cells
        rows = np.arange(max(0, x - reach), min(self.nx, x + reach + 1))
        columns = np.arange(max(0, y - reach), min(self.ny, y + reach + 1))
        wavenumber = 2.0 * math.pi * self.n_map[x, y] * self.dx / (wavelength_nm * 1e-9)
        along = np.exp(-0.5 * ((rows - x) / sigma_cells) ** 2) * np.cos(wavenumber * (rows - x))
        across = np.exp(-0.5 * ((columns - y) / sigma_cells) ** 2)
        source = amplitude * np.outer(along, across)
        # Both parts of the split field carry half of it, or the next step would drop it.
        place = np.ix_(rows, columns)
        self.ezx[place] += 0.5 * source
        self.ezy[place] += 0.5 * source
        self.ez[place] += source

    def step(self, n_steps: int = 1) -> None:
        """Advance the TE simulation by ``n_steps`` timesteps."""
        _require_count(n_steps, "n_steps")
        if not np.all(np.isfinite(self.n_map)) or np.any(self.n_map <= 0):
            raise ValueError("Refractive index must be finite and > 0 in all cells.")

        # A rate of decay that is the same in every material keeps the layers matched.
        half = self.dt / (2.0 * _EPS0)
        loss_x, loss_y = self.sigma_x * half, self.sigma_y * half
        loss_x_h, loss_y_h = self._sigma_x_h * half, self._sigma_y_h * half
        per_eps = self.dt / (_EPS0 * self.n_map**2)
        cx_a = (1.0 - loss_x) / (1.0 + loss_x)
        cx_b = per_eps / ((1.0 + loss_x) * self.dx)
        cy_a = (1.0 - loss_y) / (1.0 + loss_y)
        cy_b = per_eps / ((1.0 + loss_y) * self.dy)
        shape = (self.nx, self.ny)
        chx_a = np.broadcast_to((1.0 - loss_y_h) / (1.0 + loss_y_h), shape)
        chx_b = np.broadcast_to(self.dt / (_MU0 * (1.0 + loss_y_h) * self.dy), shape)
        chy_a = np.broadcast_to((1.0 - loss_x_h) / (1.0 + loss_x_h), shape)
        chy_b = np.broadcast_to(self.dt / (_MU0 * (1.0 + loss_x_h) * self.dx), shape)

        for _ in range(n_steps):
            self.hx[:, :-1] = chx_a[:, :-1] * self.hx[:, :-1] - chx_b[:, :-1] * (
                self.ez[:, 1:] - self.ez[:, :-1]
            )
            self.hy[:-1, :] = chy_a[:-1, :] * self.hy[:-1, :] + chy_b[:-1, :] * (
                self.ez[1:, :] - self.ez[:-1, :]
            )
            self.ezx[1:, :] = cx_a[1:, :] * self.ezx[1:, :] + cx_b[1:, :] * (
                self.hy[1:, :] - self.hy[:-1, :]
            )
            self.ezy[:, 1:] = cy_a[:, 1:] * self.ezy[:, 1:] - cy_b[:, 1:] * (
                self.hx[:, 1:] - self.hx[:, :-1]
            )
            self.ez = self.ezx + self.ezy

    def field_energy(self) -> float:
        """Return the energy of all fields in units of half a cell of vacuum at 1 V/m."""
        electric = np.sum((self.n_map * self.ez) ** 2)
        return float(electric + _IMPEDANCE_SQUARED * (np.sum(self.hx**2) + np.sum(self.hy**2)))

    def field_at_point(self, x: int, y: int) -> float:
        """Return the electric field at one in-bounds grid point."""
        _require_count(x, "x")
        _require_count(y, "y")
        if x >= self.nx or y >= self.ny:
            raise ValueError(f"field point ({x}, {y}) out of bounds [{self.nx}, {self.ny}]")
        return float(self.ez[x, y])

    def cross_section(self, x: int) -> np.ndarray[Any, Any]:
        """Return an independent electric-field cross-section at ``x``."""
        _require_count(x, "x")
        if x >= self.nx:
            raise ValueError(f"cross-section index {x} out of bounds for nx={self.nx}")
        return self.ez[x, :].copy()

    def snapshot(self) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Return independent copies of all field components."""
        return self.ez.copy(), self.hx.copy(), self.hy.copy()


__all__ = ["FDTD2DSolver", "FDTDSolver"]
