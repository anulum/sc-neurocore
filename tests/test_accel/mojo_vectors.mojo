# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native vectors for the packed kernels and BCM

from bcm import BCMSynapse
from kernels import Lfsr16, hdc_bind, popcount_slice, popcount_u32, scc_numerator, stdp_update


def new_synapse(
    eta: Float64 = 0.01,
    tau_theta: Float64 = 1000.0,
    theta_init: Float64 = 0.1,
    w_min: Float64 = 0.0,
    w_max: Float64 = 1.0,
    weight: Float64 = 0.5,
) -> String:
    """Return why a synapse with these values is refused."""
    try:
        _ = BCMSynapse(eta, tau_theta, theta_init, w_min, w_max, weight)
        return "accepted"
    except err:
        return String(err)


def one_step(pre: Float64 = 1.0, post: Float64 = 1.0, dt: Float64 = 1.0) raises -> String:
    """Return why a step is refused, and require that it left the synapse as it was."""
    var synapse = BCMSynapse()
    try:
        _ = synapse.step(pre, post, dt)
        return "accepted"
    except err:
        if synapse.weight != 0.5 or synapse.theta_m != 0.1:
            raise Error("a refused step changed the synapse")
        return String(err)


def main() raises:
    """Print each input alongside its native result for independent verification."""
    var a: List[UInt32] = [0, 0xFFFFFFFF, 0x80000001, 0x55555555, 0xDEADBEEF]
    var b: List[UInt32] = [0xFFFFFFFF, 0, 1, 0xAAAAAAAA, 0xF00FF00F]
    var w: List[UInt32] = [0, 0xFFFFFFFF, 0, 0x55555555, 0x12345678]
    var bind = hdc_bind(a, b)
    var updated = stdp_update(w, a, b, 0xF0F0F0F1, 0x0F0F0F0F)
    for i in range(len(a)):
        print("word", a[i], b[i], w[i], popcount_u32(a[i]), bind[i], updated[i])
    print("total", popcount_slice(a), scc_numerator(a, b), scc_numerator(a, a))
    var seeds: List[UInt16] = [0, 1, 0xACE1, 65535]
    for seed in seeds:
        var rng = Lfsr16(seed)
        var counts: List[Int] = [0, 1, 31, 32, 33, 65]
        for count in counts:
            var packed = rng.encode_into(32768, count)
            print("stream", seed, count, rng.reg, len(packed))
            for i in range(len(packed)):
                print("packed", packed[i])
    var synapse = BCMSynapse()
    var posts: List[Float64] = [0.05, 1.0, 1000.0, 1.0, 0.0, 0.5]
    for post in posts:
        var weight = synapse.step(2.0, post, 0.5)
        print("bcm", post, weight, synapse.theta_m)
    synapse.reset()
    print("reset", synapse.weight, synapse.theta_m)
    var inf = Float64.MAX * 2.0
    var nan = inf - inf
    print("limits", new_synapse(eta=0.0, theta_init=0.0, w_min=0.5, w_max=0.5))
    print("limits", one_step(pre=0.0, post=0.0))
    var unusable: List[Float64] = [-0.1, inf, nan]
    for value in unusable:
        print("eta", new_synapse(eta=value))
        print("tau_theta", new_synapse(tau_theta=value))
        print("theta_init", new_synapse(theta_init=value))
        print("pre_rate", one_step(pre=value))
        print("post_rate", one_step(post=value))
        print("dt", one_step(dt=value))
    print("tau_theta", new_synapse(tau_theta=0.0))
    print("dt", one_step(dt=0.0))
    print("finite", new_synapse(w_min=-inf))
    print("finite", new_synapse(w_max=inf))
    print("finite", new_synapse(weight=nan))
    print("ordered", new_synapse(w_min=0.6, w_max=0.4))
    print("ordered", new_synapse(weight=-0.1))
    print("ordered", new_synapse(weight=1.1))
