# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Control and state estimation

"""PID control with spike output, a Kalman filter and a linear-quadratic regulator."""

from .controllers import SpikingPID, SpikingKalmanFilter, SpikingLQR

__all__ = ["SpikingPID", "SpikingKalmanFilter", "SpikingLQR"]
