# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo batch of the SC stochastic rate adaptation
# Build: mojo build --emit shared-lib -o libsc_stochastic_rate_adaptation.so sc_stochastic_rate_adaptation_abi.mojo

from std.math import exp, expm1, isfinite
from std.memory import UnsafePointer


def _valid_configuration(
    a: Float64, f_max: Float64, beta: Float64, i_half: Float64, tau: Float64, delta: Float64, dt: Float64
) -> Bool:
    return (
        isfinite(a)
        and a >= 0.0
        and isfinite(f_max)
        and f_max > 0.0
        and isfinite(beta)
        and beta > 0.0
        and isfinite(i_half)
        and isfinite(tau)
        and tau > 0.0
        and isfinite(delta)
        and delta >= 0.0
        and isfinite(dt)
        and dt > 0.0
    )


@always_inline
def _valid_stage(a: Float64) -> Bool:
    return isfinite(a) and a >= 0.0


@always_inline
def _rate(a: Float64, current: Float64, f_max: Float64, beta: Float64, i_half: Float64) -> Float64:
    var z = beta * (current - a - i_half)
    if z >= 0.0:
        return f_max / (1.0 + exp(-z))
    var exp_z = exp(z)
    return f_max * exp_z / (1.0 + exp_z)


def _unusable(address: Int, *extents: Int) -> Bool:
    """Return whether no buffer with these extents can start at the address of a C caller.

    An extent is negative, the buffer exceeds the address range, or it has elements and its
    address is NULL. A buffer without elements needs no address.
    """
    var count = 1
    for extent in extents:
        if extent < 0 or (extent > 0 and count > Int.MAX // 8 // extent):
            return True
        count *= extent
    return address == 0 and count > 0


# The caller owns Float64 currents[steps], uniforms[steps] and adaptation[steps], Int64 events[steps] and one Float64
# for the final value; none of them overlaps another.
# Status 0 writes the complete result. 1 refuses a missing buffer or a negative count, 2 the configuration and 3 a
# current that is not finite or a uniform outside [0, 1), all before anything is written. 4 refuses a state within a
# step; the traces then hold the steps before it.
@export
def sc_sra_simulate_c(
    steps: Int,
    a_init: Float64,
    f_max: Float64,
    beta: Float64,
    i_half: Float64,
    tau: Float64,
    delta: Float64,
    dt: Float64,
    currents_addr: Int,
    uniforms_addr: Int,
    adaptation_addr: Int,
    events_addr: Int,
    a_final_addr: Int,
) -> Int:
    """Advance the adaptation through a trace of currents and draw one event for each uniform."""
    if (
        _unusable(currents_addr, steps)
        or _unusable(uniforms_addr, steps)
        or _unusable(adaptation_addr, steps)
        or _unusable(events_addr, steps)
        or _unusable(a_final_addr, 1)
    ):
        return 1
    if not _valid_configuration(a_init, f_max, beta, i_half, tau, delta, dt):
        return 2
    var currents = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=currents_addr)
    var uniforms = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=uniforms_addr)
    var adaptation = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=adaptation_addr)
    var events = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=events_addr)
    var a_final = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=a_final_addr)
    for index in range(steps):
        if not isfinite(currents[index]) or not (uniforms[index] >= 0.0 and uniforms[index] < 1.0):
            return 3
    var a = a_init
    for index in range(steps):
        var current = currents[index]
        var r1 = _rate(a, current, f_max, beta, i_half)
        var k1 = -a / tau + delta * r1
        var a2 = a + 0.5 * dt * k1
        var r2 = _rate(a2, current, f_max, beta, i_half)
        var k2 = -a2 / tau + delta * r2
        var a3 = a + 0.5 * dt * k2
        var r3 = _rate(a3, current, f_max, beta, i_half)
        var k3 = -a3 / tau + delta * r3
        var a4 = a + dt * k3
        var r4 = _rate(a4, current, f_max, beta, i_half)
        var k4 = -a4 / tau + delta * r4
        var next_a = a + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        var hazard = (r1 + 2.0 * r2 + 2.0 * r3 + r4) / 6.0 * dt / 1000.0
        if not (
            _valid_stage(a2)
            and _valid_stage(a3)
            and _valid_stage(a4)
            and _valid_stage(next_a)
            and isfinite(hazard)
        ):
            return 4
        a = next_a
        adaptation[index] = a
        events[index] = 1 if uniforms[index] < -expm1(-hazard) else 0
    a_final[0] = a
    return 0
