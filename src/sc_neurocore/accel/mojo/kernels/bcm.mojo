# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — BCM synapse with a sliding modification threshold

from std.math import isfinite


struct BCMSynapse:
    """Rate-based BCM with the same parameters as the Python synapse."""

    var eta: Float64
    var tau_theta: Float64
    var theta_init: Float64
    var w_min: Float64
    var w_max: Float64
    var weight: Float64
    var theta_m: Float64

    def __init__(
        out self,
        eta: Float64 = 0.01,
        tau_theta: Float64 = 1000.0,
        theta_init: Float64 = 0.1,
        w_min: Float64 = 0.0,
        w_max: Float64 = 1.0,
        weight: Float64 = 0.5,
    ) raises:
        """Validate the learning parameters and initial state."""
        if not isfinite(eta) or eta < 0:
            raise Error("eta must be finite and non-negative")
        if not isfinite(tau_theta) or tau_theta <= 0:
            raise Error("tau_theta must be finite and positive")
        if not isfinite(theta_init) or theta_init < 0:
            raise Error("theta_init must be finite and non-negative")
        if not (isfinite(w_min) and isfinite(w_max) and isfinite(weight)):
            raise Error("weight and bounds must be finite")
        if w_min > w_max or weight < w_min or weight > w_max:
            raise Error("weight must be within ordered bounds")
        self.eta = eta
        self.tau_theta = tau_theta
        self.theta_init = theta_init
        self.w_min = w_min
        self.w_max = w_max
        self.weight = weight
        self.theta_m = theta_init

    def step(mut self, pre_rate: Float64, post_rate: Float64, dt: Float64 = 1.0) raises -> Float64:
        """Clip the learned weight before advancing the sliding threshold."""
        if not isfinite(pre_rate) or pre_rate < 0:
            raise Error("pre_rate must be finite and non-negative")
        if not isfinite(post_rate) or post_rate < 0:
            raise Error("post_rate must be finite and non-negative")
        if not isfinite(dt) or dt <= 0:
            raise Error("dt must be finite and positive")
        var dw = self.eta * post_rate * (post_rate - self.theta_m) * pre_rate * dt
        self.weight = max(self.w_min, min(self.w_max, self.weight + dw))
        self.theta_m += (post_rate * post_rate - self.theta_m) * dt / self.tau_theta
        return self.weight

    def reset(mut self):
        """Restore the initial threshold while retaining the learned weight."""
        self.theta_m = self.theta_init
