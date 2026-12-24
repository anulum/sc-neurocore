# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native vectors for the packed kernels and BCM

from bcm import BCMSynapse
from kernels import Lfsr16, hdc_bind, popcount_slice, popcount_u32, scc_numerator, stdp_update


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
    try:
        _ = synapse.step(1.0, 1.0, 0.0)
        raise Error("accepted zero timestep")
    except err:
        if String(err) != "dt must be finite and positive":
            raise err
    try:
        _ = BCMSynapse(tau_theta=0.0)
        raise Error("accepted zero time constant")
    except err:
        if String(err) != "tau_theta must be finite and positive":
            raise err
