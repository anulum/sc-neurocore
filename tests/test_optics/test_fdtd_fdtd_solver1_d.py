# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFDTDSolver1D from former test_fdtd.py

"""Focused suite: TestFDTDSolver1D from former test_fdtd.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.optics.photonic_emitter import (
    FDTDSolver,
)


class TestFDTDSolver1D:
    """Fields, boundaries and loss of the 1D FDTD solver."""

    @pytest.fixture
    def solver(self) -> FDTDSolver:
        """Return a 256-cell solver in silicon."""
        return FDTDSolver(grid_size=256, dx_um=0.02, dt_factor=0.5, refractive_index=3.48)

    def test_initial_fields_are_zero(self, solver: FDTDSolver) -> None:
        """A new solver has zero fields and zero energy."""
        ez, hy = solver.snapshot()
        assert np.all(ez == 0.0)
        assert np.all(hy == 0.0)
        assert solver.field_energy() == 0.0

    def test_injected_pulse_deposits_energy(self, solver: FDTDSolver) -> None:
        """An injected pulse puts finite energy into the grid."""
        solver.inject_pulse(position=128, wavelength_nm=1550.0, amplitude=1.0)
        e0 = solver.field_energy()
        assert e0 > 0.0
        assert np.isfinite(e0)

    def test_step_preserves_finiteness(self, solver: FDTDSolver) -> None:
        """Two hundred steps keep every field finite."""
        solver.inject_pulse(position=128, wavelength_nm=1550.0, amplitude=1.0)
        solver.step(200)
        ez, hy = solver.snapshot()
        assert np.all(np.isfinite(ez))
        assert np.all(np.isfinite(hy))

    def test_a_pulse_has_the_wavelength_of_its_medium(self) -> None:
        """Light of 1392 nm is 400 nm long at an index of 3.48, which are 40 cells."""
        solver = FDTDSolver(grid_size=256, dx_um=0.01, refractive_index=3.48)
        solver.inject_pulse(position=128, wavelength_nm=1392.0)
        envelope = np.exp(-0.5 * (np.array([0, 10, 20, 40]) / 20.0) ** 2)
        np.testing.assert_allclose(
            solver.ez[[128, 138, 148, 168]], envelope * [1.0, 0.0, -1.0, 1.0], atol=1e-12
        )
        np.testing.assert_allclose(solver.ez[128:189], solver.ez[128:67:-1], atol=1e-12)

    def test_two_pulses_add_up(self) -> None:
        """A second pulse leaves the first one in its place."""
        both, first, second = (FDTDSolver(grid_size=300) for _ in range(3))
        first.inject_pulse(120)
        second.inject_pulse(160, phase=1.0)
        both.inject_pulse(120)
        both.inject_pulse(160, phase=1.0)
        np.testing.assert_allclose(both.ez, first.ez + second.ez, atol=1e-15)

    def test_a_pulse_keeps_its_energy_and_the_speed_of_light(self) -> None:
        """Two halves leave in both directions at c / n with all of the energy."""
        solver = FDTDSolver(grid_size=1000, dt_factor=0.5, refractive_index=2.5)
        solver.inject_pulse(position=500)
        energy = solver.field_energy()
        solver.step(1500)
        assert solver.field_energy() == pytest.approx(energy, rel=1e-3)
        peaks = [
            int(np.argmax(np.abs(solver.ez[:500]))),
            500 + int(np.argmax(np.abs(solver.ez[500:]))),
        ]
        assert peaks == pytest.approx([200, 800], abs=3)
        assert np.max(np.abs(solver.ez)) == pytest.approx(0.5, abs=0.02)

    @pytest.mark.parametrize(("steps", "dt_factor", "index"), [(900, 0.5, 2.5), (600, 1.0, 1.0)])
    def test_the_way_of_the_wave_decides_its_loss(
        self, steps: int, dt_factor: float, index: float
    ) -> None:
        """The energy falls by the given decibels per centimetre, in every medium."""
        energies = []
        for loss in (0.0, 20000.0):
            solver = FDTDSolver(grid_size=1600, dt_factor=dt_factor, refractive_index=index)
            solver.inject_pulse(800)
            solver.set_loss(loss)
            solver.step(steps)
            energies.append(solver.field_energy())
        way_cm = steps * dt_factor / index * 0.01e-4
        lost_db = -10.0 * np.log10(energies[1] / energies[0])
        assert lost_db == pytest.approx(20000.0 * way_cm, rel=1e-9)

    @pytest.mark.parametrize("wavelength", [850.0, 1310.0, 1550.0])
    @pytest.mark.parametrize("side", ["left", "right"])
    def test_the_boundary_returns_little_of_a_pulse(self, wavelength: float, side: str) -> None:
        """Less than 0.6 % of the amplitude, which are -45 dB, comes back from either end."""
        solver = FDTDSolver(grid_size=600)
        free = FDTDSolver(grid_size=2600)
        place = 200 if side == "left" else 399
        solver.inject_pulse(place, wavelength)
        free.inject_pulse(1000 + place, wavelength)
        steps = int(350 * 3.48 / 0.5)
        solver.step(steps)
        free.step(steps)
        returned = (solver.ez - free.ez[1000:1600])[50:550]
        assert np.max(np.abs(returned)) < 0.5 * 10 ** (-45 / 20)

    def test_a_boundary_over_the_whole_grid_absorbs_at_both_ends(self) -> None:
        """Overlapping boundaries take the stronger one at each place."""
        solver = FDTDSolver(grid_size=200, boundary_cells=200)
        solver.inject_pulse(100)
        energy = solver.field_energy()
        solver.step(3000)
        assert solver.field_energy() < 1e-3 * energy

    def test_a_step_longer_than_a_cell_is_refused(self) -> None:
        """The limit counts with the speed in the medium."""
        with pytest.raises(ValueError, match="CFL"):
            FDTDSolver(dt_factor=0.9, refractive_index=0.8)

    def test_loss_setter_monotonically_decreases_energy(self, solver: FDTDSolver) -> None:
        """A lossy medium lowers the field energy."""
        solver.inject_pulse(position=128, amplitude=1.0)
        e_start = solver.field_energy()
        solver.set_loss(loss_db_per_cm=100.0)  # very lossy
        solver.step(100)
        e_after = solver.field_energy()
        assert e_after < e_start
