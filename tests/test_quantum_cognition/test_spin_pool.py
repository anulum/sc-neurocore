# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the MPS spin pool


"""Inline tests for SpinPoolMPS."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.quantum_cognition.spin_pool import SpinCouplingTensor, SpinPoolMPS


class TestSpinPoolMPS:
    """Contract tests for the exact spin-pool MPS publication path."""

    def test_init_defaults(self) -> None:
        """Default construction creates an eight-site product-state pool."""
        pool = SpinPoolMPS(n_sites=8)
        assert pool.n_sites == 8
        assert pool.bond_dim == 16
        assert pool.get_status()["measurement_count"] == 0

    def test_entanglement_map_normalised(self) -> None:
        """Entanglement map should sum to 1 after init."""
        pool = SpinPoolMPS(n_sites=10)
        assert abs(np.sum(pool.entanglement_map) - 1.0) < 1e-10

    def test_measurement_updates_map(self) -> None:
        """Measurement at a site should shift entanglement towards that site."""
        pool = SpinPoolMPS(n_sites=8)
        initial = pool.entanglement_map.copy()
        pool.apply_measurement(3, 1.0)
        # Site 3 should have higher entanglement after measurement
        assert pool.entanglement_map[3] > initial[3]
        assert pool.get_status()["measurement_count"] == 1

    def test_normalisation_preserved(self) -> None:
        """Entanglement map should remain normalised after measurements."""
        pool = SpinPoolMPS(n_sites=16)
        for i in range(0, 16, 3):
            pool.apply_measurement(i, 1.0)
        assert abs(np.sum(pool.entanglement_map) - 1.0) < 1e-10

    def test_atp_efficiency_range(self) -> None:
        """ATP efficiency is a singlet probability in [0, 1]."""
        pool = SpinPoolMPS(n_sites=8)
        for i in range(8):
            eff = pool.get_local_atp_efficiency(i)
            assert 0.0 <= eff <= 1.0

    def test_invalid_site_index(self) -> None:
        """Measurement rejects negative and out-of-range spin-site indices."""
        pool = SpinPoolMPS(n_sites=4)
        with pytest.raises(IndexError):
            pool.apply_measurement(4, 1.0)
        with pytest.raises(IndexError):
            pool.apply_measurement(-1, 1.0)

    def test_negative_intensity(self) -> None:
        """Measurement intensity must be non-negative."""
        pool = SpinPoolMPS(n_sites=4)
        with pytest.raises(ValueError, match="intensity"):
            pool.apply_measurement(0, -0.5)

    def test_reset(self) -> None:
        """Reset restores the product state and clears measurement metadata."""
        pool = SpinPoolMPS(n_sites=4)
        pool.apply_measurement(0, 1.0)
        pool.apply_measurement(1, 1.0)
        pool.reset()
        assert pool.get_status()["measurement_count"] == 0
        assert abs(np.sum(pool.entanglement_map) - 1.0) < 1e-10

    def test_state_roundtrip(self) -> None:
        """get_state → set_state should preserve state."""
        pool = SpinPoolMPS(n_sites=8)
        pool.apply_measurement(2, 1.0)
        pool.apply_measurement(5, 0.5)
        state = pool.get_state()

        pool2 = SpinPoolMPS(n_sites=8)
        pool2.set_state(state)
        np.testing.assert_array_almost_equal(pool.entanglement_map, pool2.entanglement_map)
        assert pool2.get_status()["measurement_count"] == 2

    def test_scpn_payload(self) -> None:
        """SCPN payload exposes entanglement and ATP observable arrays."""
        pool = SpinPoolMPS(n_sites=4)
        payload = pool.to_scpn_payload()
        assert "quantum_cognition_spin_pool" in payload
        qc = payload["quantum_cognition_spin_pool"]
        assert qc["n_sites"] == 4
        assert len(qc["entanglement_map"]) == 4
        assert len(qc["atp_efficiencies"]) == 4

    def test_invalid_params(self) -> None:
        """Constructor rejects invalid site, bond, and update parameters."""
        with pytest.raises(ValueError):
            SpinPoolMPS(n_sites=0)
        with pytest.raises(ValueError):
            SpinPoolMPS(n_sites=4, bond_dim=0)
        with pytest.raises(ValueError):
            SpinPoolMPS(n_sites=4, correlation_length=0.0)
        with pytest.raises(ValueError):
            SpinPoolMPS(n_sites=4, update_rate=0.0)

    def test_singlet_statevector_roundtrip_preserves_atp_observable(self) -> None:
        """Singlet import/export preserves the ATP singlet observable."""
        pool = SpinPoolMPS(n_sites=2, bond_dim=2)
        singlet = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0)

        pool.set_statevector(singlet)

        restored = pool.to_statevector()
        assert abs(np.vdot(singlet, restored)) == pytest.approx(1.0)
        assert pool.get_local_atp_efficiency(0) == pytest.approx(1.0)
        assert pool.get_local_atp_efficiency(1) == pytest.approx(1.0)
        np.testing.assert_allclose(np.trace(pool.rho), 1.0)
        np.testing.assert_allclose(np.diag(pool.rho).real, [0.5, 0.5], atol=1e-12)

    def test_statevector_import_rejects_invalid_public_contracts(self) -> None:
        """Statevector import/export rejects invalid public contracts."""
        pool = SpinPoolMPS(n_sites=3, bond_dim=2)

        with pytest.raises(ValueError, match="statevector length"):
            pool.set_statevector(np.ones(4, dtype=np.complex128))
        with pytest.raises(ValueError, match="zero norm"):
            pool.set_statevector(np.zeros(8, dtype=np.complex128))
        with pytest.raises(ValueError, match="Exact statevector export limited"):
            pool.to_statevector(max_sites=2)

    def test_statevector_import_rejects_silent_bond_truncation(self) -> None:
        """Statevector import rejects states exceeding configured bond rank."""
        pool = SpinPoolMPS(n_sites=2, bond_dim=1)
        singlet = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0)

        with pytest.raises(ValueError, match="State requires bond dimension 2"):
            pool.set_statevector(singlet)

    def test_checkpoint_without_map_recomputes_quantum_diagnostics(self) -> None:
        """Checkpoint restore recomputes diagnostics when the map is absent."""
        source = SpinPoolMPS(n_sites=2, bond_dim=2)
        bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
        source.set_statevector(bell)
        checkpoint = source.get_state()
        checkpoint.pop("entanglement_map")

        restored = SpinPoolMPS(n_sites=2, bond_dim=2)
        restored.set_state(checkpoint)

        assert np.sum(restored.entanglement_map) == pytest.approx(1.0)
        np.testing.assert_allclose(restored.entanglement_map, [0.5, 0.5], atol=1e-12)

    @pytest.mark.parametrize("field", ["n_sites", "tensors", "entanglement_map"])
    def test_a_checkpoint_cannot_shorten_a_pair(self, field: str) -> None:
        """One field from a one-spin run must not overwrite any part of a working pair."""
        pool = SpinPoolMPS(n_sites=2)
        pool.set_statevector(np.array([0, 1, -1, 0], dtype=np.complex128) / np.sqrt(2))
        before = pool.get_state()
        candidate = SpinPoolMPS(n_sites=2).get_state()
        candidate[field] = SpinPoolMPS(n_sites=1).get_state()[field]

        with pytest.raises(ValueError, match="spin sites"):
            pool.set_state(candidate)
        assert pool.get_state() == before
        assert pool.get_local_atp_efficiency(1) == pytest.approx(1.0)

    @pytest.mark.parametrize("shape", [(1, 2), (1, 1, 1), (1, 2, 0), (1, 2, 2), (2, 2, 1)])
    def test_a_broken_bond_cannot_replace_a_site(self, shape: tuple[int, ...]) -> None:
        """Each site has two amplitudes and joins its neighbours along matching bonds."""
        pool = SpinPoolMPS(n_sites=2)
        before = pool.get_state()
        candidate = pool.get_state()
        candidate["tensors"][1] = np.ones(shape, dtype=np.complex128)

        with pytest.raises(ValueError, match="Tensor 1 must have shape|right bond of size 1"):
            pool.set_state(candidate)
        assert pool.get_state() == before

    def test_single_spin_checkpoint_preserves_a_local_measurement(self) -> None:
        """One-site preparations still round-trip without a singlet observable."""
        source = SpinPoolMPS(n_sites=1)
        source.set_statevector(np.array([0, 1], dtype=np.complex128))
        source.apply_measurement(0)
        restored = SpinPoolMPS(n_sites=1)
        restored.set_state(source.get_state())
        assert restored.get_state() == source.get_state()
        np.testing.assert_array_equal(restored.to_statevector(), [0, 1])

    def test_restoring_diagnostics_keeps_the_prepared_pair(self) -> None:
        """A record with no tensors can update the map without erasing a singlet."""
        observations = SpinPoolMPS(n_sites=2)
        observations.apply_measurement(1)
        record = observations.get_state()
        record.pop("tensors")
        pair = SpinPoolMPS(n_sites=2)
        pair.set_statevector(np.array([0, 1, -1, 0], dtype=np.complex128) / np.sqrt(2))
        pair.set_state(record)
        assert pair.get_status()["measurement_count"] == 1
        np.testing.assert_array_equal(pair.entanglement_map, observations.entanglement_map)
        assert pair.get_local_atp_efficiency(0) == pytest.approx(1.0)

    def test_corrupted_checkpoint_zero_norm_fails_on_statevector_export(self) -> None:
        """Corrupted zero-norm checkpoint tensors fail on exact export."""
        pool = SpinPoolMPS(n_sites=2)
        pool.set_state(
            {
                "tensors": [
                    [[[0.0], [0.0]]],
                    [[[0.0], [0.0]]],
                ],
            }
        )

        with pytest.raises(ValueError, match="MPS state has zero norm"):
            pool.to_statevector()

    def test_single_site_pool_rejects_two_site_atp_observable(self) -> None:
        """One spin can be measured, but neither it nor its payload can report a singlet."""
        pool = SpinPoolMPS(n_sites=1)
        state = np.array([0.0, 1.0], dtype=np.complex128)
        pool.set_statevector(state)

        with pytest.raises(IndexError, match="Two-site RDM requires two adjacent sites"):
            pool.get_local_atp_efficiency(0)
        with pytest.raises(IndexError, match="two adjacent sites"):
            pool.to_scpn_payload()
        with pytest.raises(IndexError, match="site_idx 1 out of range"):
            pool.get_local_atp_efficiency(1)

        np.testing.assert_array_equal(pool.to_statevector(), state)
        assert pool.get_status()["measurement_count"] == 0
        pool.apply_measurement(0)
        assert pool.get_status()["measurement_count"] == 1
        np.testing.assert_array_equal(pool.to_statevector(), state)

    def test_atp_observable_rejects_out_of_range_public_site(self) -> None:
        """ATP observable rejects public site indices outside the spin pool."""
        pool = SpinPoolMPS(n_sites=2)

        with pytest.raises(IndexError, match="site_idx 2 out of range"):
            pool.get_local_atp_efficiency(2)

    def test_exact_evolution_rejects_invalid_coupling_contracts(self) -> None:
        """Exact dense evolution rejects invalid time, size, and couplings."""
        pool = SpinPoolMPS(n_sites=3, bond_dim=2)
        tensor = np.eye(3, dtype=np.float64)

        with pytest.raises(ValueError, match="time_us"):
            pool.evolve_exact([], time_us=-1.0)
        with pytest.raises(ValueError, match="Exact dense Hamiltonian evolution limited"):
            pool.evolve_exact([], time_us=0.0, max_sites=2)
        with pytest.raises(IndexError, match="out of range"):
            pool.evolve_exact([SpinCouplingTensor(0, 3, tensor)], time_us=0.0)
        with pytest.raises(ValueError, match="shape"):
            pool.evolve_exact([SpinCouplingTensor(0, 1, np.eye(2))], time_us=0.0)

    def test_exact_evolution_preserves_norm_for_valid_public_coupling(self) -> None:
        """Exact dense evolution accepts a valid coupling tensor and stays unitary."""
        pool = SpinPoolMPS(n_sites=2, bond_dim=2)
        initial = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.complex128)
        coupling = SpinCouplingTensor(0, 1, np.diag([0.2, 0.1, -0.05]))
        pool.set_statevector(initial)

        pool.evolve_exact([coupling], time_us=0.25)

        evolved = pool.to_statevector()
        assert np.linalg.norm(evolved) == pytest.approx(1.0)
        assert np.all(np.isfinite(evolved))

    def test_status_and_repr_report_public_telemetry(self) -> None:
        """Status and repr expose stable telemetry fields for dashboards."""
        pool = SpinPoolMPS(n_sites=3, bond_dim=2)
        pool.apply_measurement(1)

        status = pool.get_status()
        text = repr(pool)

        assert status["n_sites"] == 3
        assert status["bond_dim"] == 2
        assert status["measurement_count"] == 1
        assert status["coherence_status"] == "stable"
        assert "SpinPoolMPS" in text
        assert "measurements=1" in text

    def test_internal_heisenberg_same_site_is_noop(self) -> None:
        """Internal same-site Heisenberg routing leaves the state unchanged."""
        pool = SpinPoolMPS(n_sites=3, bond_dim=4)
        initial = pool.to_statevector()

        pool._apply_heisenberg_between(1, 1, coupling=0.5)

        np.testing.assert_allclose(pool.to_statevector(), initial, atol=1e-12)

    def test_internal_tebd_gate_rejects_non_adjacent_sites(self) -> None:
        """Internal TEBD gate rejects non-adjacent site pairs explicitly."""
        pool = SpinPoolMPS(n_sites=3, bond_dim=4)

        with pytest.raises(ValueError, match="TEBD requires adjacent sites"):
            pool._apply_tebd_gate(0, 2, coupling=0.1)

    def test_internal_heisenberg_adjacent_gate_preserves_state_norm(self) -> None:
        """Internal adjacent Heisenberg routing preserves state norm."""
        pool = SpinPoolMPS(n_sites=2, bond_dim=4)
        initial = np.array([1.0, 1.0j, -0.25, 0.5], dtype=np.complex128)
        pool.set_statevector(initial)

        pool._apply_heisenberg_between(0, 1, coupling=0.3)

        evolved = pool.to_statevector()
        assert np.linalg.norm(evolved) == pytest.approx(1.0)
        assert np.all(np.isfinite(evolved))
        assert not np.allclose(evolved, initial / np.linalg.norm(initial))

    def test_internal_heisenberg_nonadjacent_swap_network_preserves_state_norm(self) -> None:
        """Internal non-adjacent Heisenberg routing preserves state norm."""
        pool = SpinPoolMPS(n_sites=3, bond_dim=4)
        initial = np.zeros(8, dtype=np.complex128)
        initial[1] = 1.0 / np.sqrt(2.0)
        initial[6] = 1.0j / np.sqrt(2.0)
        pool.set_statevector(initial)

        pool._apply_heisenberg_between(2, 0, coupling=0.25)

        evolved = pool.to_statevector()
        assert np.linalg.norm(evolved) == pytest.approx(1.0)
        assert np.all(np.isfinite(evolved))
        assert not np.allclose(evolved, initial)
