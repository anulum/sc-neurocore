# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestV3FixedPoint from former test_brunel_translator.py

"""Focused suite: TestV3FixedPoint from former test_brunel_translator.py."""

from __future__ import annotations

from tests.brunel_translator_support import (
    BrunelParams,
    FixedPointLIFNeuron,
    translate_v3_fixed_point,
)


class TestV3FixedPoint:
    """V3: FixedPointLIFNeuron Q8.8."""

    def test_no_overflow_brunel_weights(self) -> None:
        """Max Brunel weight must not overflow Q8.8 signed range."""
        bp = BrunelParams(weight_exc=5.0, g_inh=5.0)
        params = translate_v3_fixed_point(bp)
        # Q8.8 signed range: -32768 to 32767
        assert -32768 <= params["j_exc_q"] <= 32767
        assert -32768 <= params["j_inh_q"] <= 32767
        assert -32768 <= params["v_threshold_q"] <= 32767

    def test_values_are_rounded_and_the_neuron_does_not_rest(self) -> None:
        """0.1 mV is 25.6 of 256, so 26 is nearer than 25; Brunel's neurons have no rest."""
        params = translate_v3_fixed_point(BrunelParams())
        assert (params["j_exc_q"], params["j_inh_q"], params["leak_k"]) == (26, 128, 1)
        assert params["refractory_period"] == 0

    def test_single_neuron_fires(self) -> None:
        """Q8.8 neuron should fire with sustained suprathreshold input."""
        bp = BrunelParams(v_threshold=20.0, v_reset=10.0, weight_exc=5.0)
        params = translate_v3_fixed_point(bp)
        n = FixedPointLIFNeuron(
            data_width=params["data_width"],
            fraction=params["fraction"],
            v_threshold=params["v_threshold_q"],
            v_reset=params["v_reset_q"],
            refractory_period=params["refractory_period"],
        )
        spikes = 0
        for _ in range(1000):
            # Drive with weight as current input
            spike, _ = n.step(
                leak_k=params["leak_k"],
                gain_k=params["gain_k"],
                I_t=params["j_exc_q"] * 10,  # 10 simultaneous inputs
            )
            spikes += spike
        assert spikes > 0, "Q8.8 neuron must fire with sustained input"
