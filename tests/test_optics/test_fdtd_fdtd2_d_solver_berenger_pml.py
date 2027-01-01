# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFDTD2DSolverBerengerPML from former test_fdtd.py

"""Focused suite: TestFDTD2DSolverBerengerPML from former test_fdtd.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.optics.photonic_emitter import (
    FDTD2DSolver,
)


class TestFDTD2DSolverBerengerPML:
    """Fields, absorbing layers and sources of the 2D FDTD solver."""

    @pytest.fixture
    def solver(self) -> FDTD2DSolver:
        """Return a 64 by 48 solver with eight absorbing layers."""
        return FDTD2DSolver(nx=64, ny=48, dx_um=0.02, dy_um=0.02, pml_layers=8)

    def test_initial_fields_zero(self, solver: FDTD2DSolver) -> None:
        """A new solver has zero fields and zero energy."""
        ez, hx, hy = solver.snapshot()
        assert np.all(ez == 0.0)
        assert np.all(hx == 0.0)
        assert np.all(hy == 0.0)
        assert solver.field_energy() == 0.0

    def test_pml_conductivity_profile_on_edges(self, solver: FDTD2DSolver) -> None:
        """The absorbing conductivity is set on the edges and zero in the middle."""
        # σx peaks at the nx=0 and nx=nx-1 edges; σy peaks at ny=0, ny-1.
        assert solver.sigma_x[0, solver.ny // 2] > 0.0
        assert solver.sigma_x[solver.nx - 1, solver.ny // 2] > 0.0
        # Interior is conductivity-free.
        assert solver.sigma_x[solver.nx // 2, solver.ny // 2] == 0.0
        assert solver.sigma_y[solver.nx // 2, solver.ny // 2] == 0.0

    def test_pml_profile_is_cubic_ramp(self, solver: FDTD2DSolver) -> None:
        """The absorbing conductivity falls from the edge inwards."""
        # Sample the σx profile and check the monotone cubic ramp.
        p = solver.pml_layers
        profile = [solver.sigma_x[i, solver.ny // 2] for i in range(p)]
        assert all(profile[i] >= profile[i + 1] for i in range(p - 1))

    def test_waveguide_sets_refractive_index(self, solver: FDTD2DSolver) -> None:
        """A waveguide sets its index inside and leaves the cladding at one."""
        solver.set_waveguide(y_center=24, width_cells=4, refractive_index=3.48)
        assert solver.n_map[solver.nx // 2, 24] == pytest.approx(3.48)
        assert solver.n_map[0, 0] == pytest.approx(1.0)

    def test_rejects_invalid_refractive_index(self, solver: FDTD2DSolver) -> None:
        """A refractive index below one is refused."""
        with pytest.raises(ValueError):
            solver.set_waveguide(y_center=24, width_cells=4, refractive_index=0.8)

    def test_rejects_source_out_of_bounds(self, solver: FDTD2DSolver) -> None:
        """A source outside the grid is refused."""
        with pytest.raises(ValueError):
            solver.inject_source(x=solver.nx, y=0)

    def test_rejects_nonpositive_wavelength(self, solver: FDTD2DSolver) -> None:
        """A zero source wavelength is refused."""
        with pytest.raises(ValueError):
            solver.inject_source(x=10, y=10, wavelength_nm=0.0)

    def test_step_rejects_zero_refractive_index(self, solver: FDTD2DSolver) -> None:
        """Stepping a grid with a zero index is refused."""
        # Corrupt the n_map after construction.
        solver.n_map[5, 5] = 0.0
        with pytest.raises(ValueError):
            solver.step(1)

    def test_injected_source_deposits_energy(self, solver: FDTD2DSolver) -> None:
        """An injected source puts finite energy into the grid."""
        solver.inject_source(x=32, y=24, wavelength_nm=1550.0, amplitude=1.0, sigma_cells=4)
        e0 = solver.field_energy()
        assert e0 > 0.0
        assert np.isfinite(e0)

    def test_a_source_keeps_its_energy(self) -> None:
        """The field of a source is still there after the first step and the wave goes on."""
        solver = FDTD2DSolver(nx=160, ny=160)
        solver.inject_source(80, 80, sigma_cells=6)
        energy = solver.field_energy()
        solver.step(1)
        assert solver.ez[80, 80] == pytest.approx(1.0, abs=0.02)
        assert solver.field_energy() == pytest.approx(energy, rel=0.01)
        solver.step(99)
        assert solver.field_energy() == pytest.approx(energy, rel=0.01)
        # The way of 35 cells, half a diagonal step at a time.
        front = np.argmax(np.abs(solver.ez[80:, 80]))
        assert front == pytest.approx(35, abs=4)

    def test_a_source_has_the_wavelength_of_its_waveguide(self) -> None:
        """Light of 1392 nm has 40 cells in silicon, along the waveguide."""
        solver = FDTD2DSolver(nx=160, ny=60)
        solver.set_waveguide(y_center=30, width_cells=12, refractive_index=3.48)
        solver.inject_source(80, 30, wavelength_nm=1392.0, sigma_cells=20)
        envelope = np.exp(-0.5 * (np.array([0, 10, 20]) / 20.0) ** 2)
        np.testing.assert_allclose(
            solver.ez[[80, 90, 100], 30], envelope * [1.0, 0.0, -1.0], atol=1e-12
        )
        assert solver.ez[80, 50] == pytest.approx(np.exp(-0.5))

    def test_two_sources_add_up(self) -> None:
        """A second source leaves the first one in its place, also in the next step."""
        both, first, second = (FDTD2DSolver(nx=60, ny=50) for _ in range(3))
        first.inject_source(25, 25, sigma_cells=4)
        second.inject_source(32, 25, sigma_cells=4)
        both.inject_source(25, 25, sigma_cells=4)
        both.inject_source(32, 25, sigma_cells=4)
        for solver in (both, first, second):
            solver.step(5)
        np.testing.assert_allclose(both.ez, first.ez + second.ez, atol=1e-14)

    @pytest.mark.parametrize(("index", "dy_um"), [(1.0, 0.01), (3.48, 0.01), (1.0, 0.03)])
    def test_the_layers_return_little_in_every_material(self, index: float, dy_um: float) -> None:
        """Less than a millionth of the energy comes back into the grid."""
        solver = FDTD2DSolver(nx=80, ny=80, dy_um=dy_um)
        free = FDTD2DSolver(nx=240, ny=240, dy_um=dy_um)
        for grid, centre in ((solver, 40), (free, 120)):
            grid.n_map[:] = index
            grid.inject_source(centre, centre, sigma_cells=6)
        sent = float(np.sum(solver.ez**2))
        steps = int(75 * index * dy_um / 0.01 * np.sqrt(2.0) / 0.5)
        solver.step(steps)
        free.step(steps)
        returned = (solver.ez - free.ez[80:160, 80:160])[12:68, 12:68]
        assert np.sum(returned**2) < 1e-6 * sent

    def test_step_preserves_finiteness_under_cfl(self, solver: FDTD2DSolver) -> None:
        """Two hundred steps keep every field finite."""
        solver.inject_source(x=32, y=24, wavelength_nm=1550.0, amplitude=1.0, sigma_cells=4)
        solver.step(200)
        ez, hx, hy = solver.snapshot()
        assert np.all(np.isfinite(ez))
        assert np.all(np.isfinite(hx))
        assert np.all(np.isfinite(hy))

    def test_pml_absorbs_outgoing_energy(self, solver: FDTD2DSolver) -> None:
        """The absorbing layers bring the energy below its peak."""
        # With a central source and a PML, after enough timesteps for the
        # pulse to reach the boundaries and exit, total energy must be
        # strictly less than the peak achieved mid-simulation.
        solver.inject_source(x=32, y=24, wavelength_nm=1550.0, amplitude=1.0, sigma_cells=6)
        peak = 0.0
        for _ in range(20):
            solver.step(5)
            peak = max(peak, solver.field_energy())
        for _ in range(100):
            solver.step(5)
        final_energy = solver.field_energy()
        assert final_energy < peak

    def test_cross_section_shape(self, solver: FDTD2DSolver) -> None:
        """A cross-section has one value per row."""
        solver.inject_source(x=32, y=24, wavelength_nm=1550.0, amplitude=1.0, sigma_cells=4)
        solver.step(10)
        cs = solver.cross_section(x=32)
        assert cs.shape == (solver.ny,)
