# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neuromorphic control theory primitives

"""PID control, Kalman filter and linear-quadratic regulator.

The PID controller also gives its output as spikes of three neuron
populations. The Kalman filter and the regulator compute with ordinary
numbers. Their gains are matrices that a synaptic layer can take as weights;
no neuron is simulated here.

References
----------
R. K. Stagsted et al., "Towards neuromorphic control: A spiking neural network
based PID controller for UAV", Robotics: Science and Systems XVI, 2020,
https://doi.org/10.15607/RSS.2020.XVI.074
"""

from __future__ import annotations

from typing import Any

import numpy as np


class SpikingPID:
    """PID controller with a number or three spike populations as its output.

    ``step`` returns the output as a number, ``step_spike`` the size of its
    three parts as spikes. Both move the same state by one timestep.

    Parameters
    ----------
    Kp, Ki, Kd : float
        Gains of the proportional, integral and derivative part.
    n_neurons : int
        Neurons in each of the three populations.
    dt : float
        Timestep. The derivative part is zero unless it is positive.
    """

    def __init__(
        self,
        Kp: float = 1.0,
        Ki: float = 0.1,
        Kd: float = 0.01,
        n_neurons: int = 10,
        dt: float = 0.01,
    ):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.n_neurons = n_neurons
        self.dt = dt
        self._integral = 0.0
        self._prev_error = 0.0

    def _advance(self, error: float) -> tuple[float, float, float]:
        """Move the state by one timestep and return the P, I and D parts."""
        self._integral += error * self.dt
        derivative = (error - self._prev_error) / self.dt if self.dt > 0 else 0.0
        self._prev_error = error
        return self.Kp * error, self.Ki * self._integral, self.Kd * derivative

    def step(self, error: float) -> float:
        """Compute PID output for one timestep.

        Parameters
        ----------
        error : float
            Setpoint - measurement.

        Returns
        -------
        float
            Control output, the sum of the P, I and D parts.
        """
        proportional, integral, derivative = self._advance(error)
        return proportional + integral + derivative

    def step_spike(
        self, error: float, rng: np.random.RandomState | None = None
    ) -> np.ndarray[Any, Any]:
        """Compute the PID output for one timestep as spikes.

        Every neuron of a population fires with the same probability, a tenth
        of the absolute value of its part of the output and at most one. The
        spikes therefore carry the size of a part, not its sign.

        Parameters
        ----------
        error : float
            Setpoint - measurement.
        rng : np.random.RandomState | None, default=None
            Source of the random numbers. None starts one from seed 0 in every
            call, so that every call compares the rates with the same numbers.

        Returns
        -------
        np.ndarray[Any, Any]
            Zeros and ones of shape (3 * n_neurons,), first the P population,
            then I, then D.
        """
        if rng is None:
            rng = np.random.RandomState(0)
        rates = [min(abs(part) / 10, 1.0) for part in self._advance(error)]
        return np.concatenate(
            [(rng.random(self.n_neurons) < rate).astype(np.int8) for rate in rates]
        )

    def reset(self) -> None:
        """Forget the accumulated error and the last one; the gains stay."""
        self._integral = 0.0
        self._prev_error = 0.0


class SpikingKalmanFilter:
    """Linear Kalman filter for state estimation.

    The Kalman gain is computed anew in every update; it is a matrix that a
    synaptic layer could take as weights.

    Parameters
    ----------
    n_states : int
        State dimension.
    n_measurements : int
        Measurement dimension.
    A : ndarray
        State transition matrix.
    H : ndarray
        Observation matrix.
    Q : ndarray
        Process noise covariance.
    R : ndarray
        Measurement noise covariance.
    """

    def __init__(
        self,
        n_states: int,
        n_measurements: int,
        A: np.ndarray[Any, Any] | None = None,
        H: np.ndarray[Any, Any] | None = None,
        Q: np.ndarray[Any, Any] | None = None,
        R: np.ndarray[Any, Any] | None = None,
    ):
        self.n_states = n_states
        self.n_measurements = n_measurements
        self.A: np.ndarray[Any, Any] = A if A is not None else np.eye(n_states)
        self.H: np.ndarray[Any, Any] = H if H is not None else np.eye(n_measurements, n_states)
        self.Q: np.ndarray[Any, Any] = Q if Q is not None else np.eye(n_states) * 0.01
        self.R: np.ndarray[Any, Any] = R if R is not None else np.eye(n_measurements) * 0.1
        self.x: np.ndarray[Any, Any] = np.zeros(n_states)
        self.P: np.ndarray[Any, Any] = np.eye(n_states)

    def predict(self) -> np.ndarray[Any, Any]:
        """Predict step: x = A @ x, P = A @ P @ A^T + Q."""
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q
        estimate: np.ndarray[Any, Any] = self.x.copy()
        return estimate

    def update(self, z: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Update step with measurement z."""
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        innovation = z - self.H @ self.x
        self.x = self.x + K @ innovation
        self.P = (np.eye(self.n_states) - K @ self.H) @ self.P
        estimate: np.ndarray[Any, Any] = self.x.copy()
        return estimate

    def step(self, z: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Predict + update in one call."""
        self.predict()
        return self.update(z)

    def reset(self) -> None:
        """Return to a zero state estimate with the identity as its covariance."""
        self.x = np.zeros(self.n_states)
        self.P = np.eye(self.n_states)


class SpikingLQR:
    """Discrete-time linear-quadratic regulator.

    Computes the gain K from the system matrices (A, B, Q, R) once, by at most
    200 rounds of the Riccati recursion. Control law: u = -K @ x.

    Parameters
    ----------
    A : ndarray (n, n) — state transition
    B : ndarray (n, m) — control input
    Q : ndarray (n, n) — state cost
    R : ndarray (m, m) — control cost
    """

    def __init__(
        self,
        A: np.ndarray[Any, Any],
        B: np.ndarray[Any, Any],
        Q: np.ndarray[Any, Any] | None = None,
        R: np.ndarray[Any, Any] | None = None,
    ):
        n = A.shape[0]
        m = B.shape[1]
        self.A = A
        self.B = B
        self.Q = Q if Q is not None else np.eye(n)
        self.R = R if R is not None else np.eye(m)
        self.K = self._solve_dare()

    def _solve_dare(self, max_iter: int = 200) -> np.ndarray[Any, Any]:
        """Solve discrete algebraic Riccati equation iteratively."""
        P = self.Q.copy()
        for _ in range(max_iter):
            K = np.linalg.solve(
                self.R + self.B.T @ P @ self.B,
                self.B.T @ P @ self.A,
            )
            P_new = self.Q + self.A.T @ P @ (self.A - self.B @ K)
            if np.allclose(P, P_new, atol=1e-10):
                break
            P = P_new
        result: np.ndarray[Any, Any] = np.linalg.solve(
            self.R + self.B.T @ P @ self.B,
            self.B.T @ P @ self.A,
        )
        return result

    def control(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Compute optimal control: u = -K @ x."""
        result: np.ndarray[Any, Any] = -self.K @ x
        return result

    @property
    def gain_matrix(self) -> np.ndarray[Any, Any]:
        """A copy of the feedback gain K, of shape (m, n)."""
        return self.K.copy()
