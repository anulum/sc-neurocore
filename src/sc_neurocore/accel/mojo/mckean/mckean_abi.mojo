# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo batch of the McKean neuron
# Build: mojo build -I ../kernels --emit shared-lib --target-cpu x86-64-v3 -o libmckean.so mckean_abi.mojo

from mckean import mckean_next_v, mckean_next_w
from std.math import isfinite
from std.memory import UnsafePointer

comptime STATE_BOUND = 1.0e6


@always_inline
def _valid_state(value: Float64) -> Bool:
    return isfinite(value) and abs(value) <= STATE_BOUND


def _valid_configuration(
    v: Float64, w: Float64, a: Float64, decay: Float64, mu: Float64, b: Float64, dt: Float64
) -> Bool:
    return (
        _valid_state(v)
        and _valid_state(w)
        and isfinite(a)
        and a > 0.0
        and isfinite(decay)
        and decay > 0.0
        and isfinite(mu)
        and mu > decay * a
        and isfinite(b)
        and b > 0.0
        and dt > 0.0
        and dt <= 1.0
    )


# The caller owns Float64 currents[steps], voltages[steps] and recovery[steps], Int64 events[steps] and one Float64 for
# each final value; none of them overlaps another.
# Status 0 writes the complete result. 1 refuses a negative count, 2 the configuration and 3 a current that is not
# finite, all before anything is written. 4 refuses a state beyond its bound; the traces then hold the steps before it.
@export
def mckean_simulate_c(
    steps: Int,
    v_init: Float64,
    w_init: Float64,
    a: Float64,
    decay: Float64,
    mu: Float64,
    b: Float64,
    dt: Float64,
    currents_addr: Int,
    voltages_addr: Int,
    recovery_addr: Int,
    events_addr: Int,
    v_final_addr: Int,
    w_final_addr: Int,
) -> Int:
    """Advance the voltage and the recovery through a trace of currents."""
    if steps < 0:
        return 1
    if not _valid_configuration(v_init, w_init, a, decay, mu, b, dt):
        return 2
    var currents = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=currents_addr)
    var voltages = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=voltages_addr)
    var recovery = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=recovery_addr)
    var events = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=events_addr)
    var v_final = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=v_final_addr)
    var w_final = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=w_final_addr)
    for index in range(steps):
        if not isfinite(currents[index]):
            return 3
    var v = v_init
    var w = w_init
    for index in range(steps):
        var next_v = mckean_next_v(v, w, a, decay, mu, b, dt, currents[index])
        var next_w = mckean_next_w(v, w, a, decay, mu, b, dt, currents[index])
        if not (_valid_state(next_v) and _valid_state(next_w)):
            return 4
        events[index] = 1 if v < a and next_v >= a else 0
        v = next_v
        w = next_w
        voltages[index] = v
        recovery[index] = w
    v_final[0] = v
    w_final[0] = w
    return 0
