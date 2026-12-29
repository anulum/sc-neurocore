# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo batch of the Benda–Herz phase neuron
# Build: mojo build --emit shared-lib -o libbenda_herz.so benda_herz_abi.mojo

from std.math import isfinite, sqrt
from std.memory import UnsafePointer


def _valid_configuration(
    a: Float64, phase: Float64, gain: Float64, rheobase: Float64, slope: Float64, tau: Float64, dt: Float64
) -> Bool:
    return (
        isfinite(a)
        and a >= 0.0
        and phase >= 0.0
        and phase < 1.0
        and isfinite(gain)
        and gain > 0.0
        and isfinite(rheobase)
        and isfinite(slope)
        and slope >= 0.0
        and isfinite(tau)
        and tau > 0.0
        and isfinite(dt)
        and dt > 0.0
    )


@always_inline
def _valid_stage(stage: Float64, current: Float64) -> Bool:
    return isfinite(stage) and isfinite(current - _adaptation(stage))


@always_inline
def _adaptation(stage: Float64) -> Float64:
    """Return the adaptation of a stage: it is never negative, so a stage below zero counts as zero."""
    return 0.0 if stage < 0.0 else stage


@always_inline
def _rate(a: Float64, current: Float64, gain: Float64, rheobase: Float64) -> Float64:
    return gain * sqrt(max(current - a - rheobase, 0.0))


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


# The caller owns Float64 currents[steps], adaptation[steps] and phases[steps], Int64 events[steps] and one Float64
# for each final value; none of them overlaps another.
# Status 0 writes the complete result. 1 refuses a missing buffer or a negative count, 2 the configuration and 3 a
# current that is not finite, all before anything is written. 4 refuses a state within a step; the traces then hold
# the steps before it.
@export
def benda_herz_simulate_c(
    steps: Int,
    a_init: Float64,
    phase_init: Float64,
    gain: Float64,
    rheobase: Float64,
    slope: Float64,
    tau: Float64,
    dt: Float64,
    currents_addr: Int,
    adaptation_addr: Int,
    phases_addr: Int,
    events_addr: Int,
    a_final_addr: Int,
    phase_final_addr: Int,
) -> Int:
    """Advance the adaptation and the phase through a trace of currents."""
    if (
        _unusable(currents_addr, steps)
        or _unusable(adaptation_addr, steps)
        or _unusable(phases_addr, steps)
        or _unusable(events_addr, steps)
        or _unusable(a_final_addr, 1)
        or _unusable(phase_final_addr, 1)
    ):
        return 1
    if not _valid_configuration(a_init, phase_init, gain, rheobase, slope, tau, dt):
        return 2
    var currents = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=currents_addr)
    var adaptation = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=adaptation_addr)
    var phases = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=phases_addr)
    var events = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=events_addr)
    var a_final = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=a_final_addr)
    var phase_final = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=phase_final_addr)
    for index in range(steps):
        if not isfinite(currents[index]):
            return 3
    var a = a_init
    var phase = phase_init
    var scale = dt / 6.0
    for index in range(steps):
        var current = currents[index]
        var r1 = _rate(a, current, gain, rheobase)
        var k1 = (slope * r1 - a) / tau
        var s2 = a + 0.5 * dt * k1
        var a2 = _adaptation(s2)
        var r2 = _rate(a2, current, gain, rheobase)
        var k2 = (slope * r2 - a2) / tau
        var s3 = a + 0.5 * dt * k2
        var a3 = _adaptation(s3)
        var r3 = _rate(a3, current, gain, rheobase)
        var k3 = (slope * r3 - a3) / tau
        var s4 = a + dt * k3
        var a4 = _adaptation(s4)
        var r4 = _rate(a4, current, gain, rheobase)
        var k4 = (slope * r4 - a4) / tau
        var next_a = a + scale * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        var next_phase = phase + scale * (r1 / 1000.0 + 2.0 * (r2 / 1000.0) + 2.0 * (r3 / 1000.0) + r4 / 1000.0)
        # A rate that is not finite leaves the phase not finite: no rate is negative, so none cancels another.
        if not (
            _valid_stage(a, current)
            and _valid_stage(s2, current)
            and _valid_stage(s3, current)
            and _valid_stage(s4, current)
            and isfinite(next_a)
            and next_a >= 0.0
            and next_phase < 2.0
        ):
            return 4
        a = next_a
        phase = next_phase
        var event: Int64 = 0
        if phase >= 1.0:
            phase = 0.0
            event = 1
        adaptation[index] = a
        phases[index] = phase
        events[index] = event
    a_final[0] = a
    phase_final[0] = phase
    return 0
