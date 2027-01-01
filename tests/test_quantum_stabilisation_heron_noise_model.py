# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHeronNoiseModel from former test_quantum_stabilisation.py

"""Focused suite: TestHeronNoiseModel from former test_quantum_stabilisation.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.quantum.noise_models import HeronR2NoiseModel, HeronR2NoiseParams


class TestHeronNoiseModel:
    """The Heron device noise model."""

    def test_default_params(self) -> None:
        """The default parameters match the Heron device."""
        p = HeronR2NoiseParams()
        assert p.cx_error == 0.005
        assert p.t1_us == 300.0

    def test_depolarizing_preserves_trace(self) -> None:
        """The depolarising channel preserves the trace."""
        model = HeronR2NoiseModel()
        kraus = model.depolarizing_channel(0.01)
        total = sum(K.conj().T @ K for K in kraus)
        np.testing.assert_allclose(total, np.eye(2), atol=1e-12)

    def test_amplitude_damping_kraus(self) -> None:
        """The amplitude-damping Kraus operators are complete."""
        model = HeronR2NoiseModel()
        kraus = model.amplitude_damping(0.1)
        total = sum(K.conj().T @ K for K in kraus)
        np.testing.assert_allclose(total, np.eye(2), atol=1e-12)

    def test_phase_damping_kraus(self) -> None:
        """The phase-damping Kraus operators are complete."""
        model = HeronR2NoiseModel()
        kraus = model.phase_damping(0.05)
        total = sum(K.conj().T @ K for K in kraus)
        np.testing.assert_allclose(total, np.eye(2), atol=1e-12)

    def test_noise_increases_error(self) -> None:
        """Noise lowers the purity of a pure state."""
        model = HeronR2NoiseModel()
        pure = np.array([[1, 0], [0, 0]], dtype=complex)
        noisy = model.apply_single_qubit_noise(pure)
        # Pure state: Tr(ρ²) = 1, mixed: < 1
        purity = np.real(np.trace(noisy @ noisy))
        assert purity < 1.0

    def test_gate_fidelities(self) -> None:
        """One- and two-qubit gate fidelities stay high."""
        model = HeronR2NoiseModel()
        assert model.gate_fidelity_1q() > 0.999
        assert model.gate_fidelity_2q() > 0.99

    def test_readout_noise_0(self) -> None:
        """Readout of state 0 gives mostly zeros."""
        model = HeronR2NoiseModel()
        results = [model.apply_readout_noise(0) for _ in range(1000)]
        assert 0 in results  # most should stay 0
        assert all(r in (0, 1) for r in results)

    def test_readout_noise_1(self) -> None:
        """Readout of state 1 gives some ones."""
        model = HeronR2NoiseModel()
        results = [model.apply_readout_noise(1) for _ in range(1000)]
        assert 1 in results
        assert all(r in (0, 1) for r in results)

    def test_a_waiting_qubit_keeps_the_shares_of_its_two_times(self) -> None:
        """The excited state decays with T1 and the phase with T2, also in two parts."""
        model = HeronR2NoiseModel(HeronR2NoiseParams(t1_us=300.0, t2_us=200.0))
        rho = np.array([[0.3, 0.4j], [-0.4j, 0.7]])

        def idle(state: np.ndarray, time_ns: float) -> np.ndarray:
            """Let the qubit wait."""
            kraus = model.thermal_relaxation(time_ns)
            return np.asarray(sum(k @ state @ k.conj().T for k in kraus))

        after = idle(rho, 50_000.0)
        excited, phase = 0.7 * np.exp(-50.0 / 300.0), 0.4j * np.exp(-50.0 / 200.0)
        np.testing.assert_allclose(after, [[1.0 - excited, phase], [-phase, excited]], atol=1e-12)
        np.testing.assert_allclose(idle(idle(rho, 20_000.0), 30_000.0), after, atol=1e-12)
        np.testing.assert_allclose(idle(rho, 0.0), rho, atol=1e-12)
        with pytest.raises(ValueError, match="0 or more"):
            model.thermal_relaxation(-1.0)

    @pytest.mark.parametrize("qubits", [1, 2])
    def test_the_coherence_limit_is_the_mean_error_of_waiting(self, qubits: int) -> None:
        """Random pure states lose the same on the average, as the process fidelity says."""
        times = HeronR2NoiseParams(
            t1_us=2.0, t2_us=1.5, gate_time_1q_ns=300.0, gate_time_2q_ns=500.0
        )
        model = HeronR2NoiseModel(times)
        kraus = model.thermal_relaxation({1: 300.0, 2: 500.0}[qubits])
        if qubits == 2:
            kraus = [np.kron(first, second) for first in kraus for second in kraus]
        rng = np.random.default_rng(5)
        states = rng.normal(size=(20_000, 2**qubits, 2)) @ np.array([1.0, 1.0j])
        states /= np.linalg.norm(states, axis=1, keepdims=True)
        overlaps = [np.einsum("ni,ij,nj->n", states.conj(), k, states) for k in kraus]
        fidelity = float(np.mean(np.sum(np.abs(overlaps) ** 2, axis=0)))
        assert model.coherence_limit(qubits) == pytest.approx(1.0 - fidelity, rel=0.02)

    def test_the_calibrated_errors_are_above_the_limit_of_the_times(self) -> None:
        """The calibration of 2024 is consistent: each gate loses more than waiting does."""
        model = HeronR2NoiseModel()
        assert 0.0 < model.coherence_limit(1) < model.params.single_qubit_error
        assert 0.0 < model.coherence_limit(2) < model.params.cx_error
        with pytest.raises(ValueError, match="one or two qubits"):
            model.coherence_limit(3)

    @pytest.mark.parametrize(
        "times",
        [
            {"t1_us": 0.0},
            {"t2_us": 0.0},
            {"t2_us": 601.0},
            {"t1_us": float("nan")},
            {"gate_time_1q_ns": -1.0},
            {"gate_time_2q_ns": -1.0},
        ],
    )
    def test_times_that_no_device_has_are_refused(self, times: dict[str, float]) -> None:
        """T2 is at most twice T1, and a gate does not end before it begins."""
        with pytest.raises(ValueError, match="have to be|has to be"):
            HeronR2NoiseParams(**times)
