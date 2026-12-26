# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stochastic dense layer

"""Run a stochastic dense layer on three inputs and print its firing rates."""

from __future__ import annotations

from sc_neurocore.layers.sc_dense_layer import SCDenseLayer


def demo(steps: int = 3000) -> SCDenseLayer:
    """Simulate five neurons with shared weights and print what they fired.

    Parameters
    ----------
    steps : int, default=3000
        Steps of one millisecond.

    Returns
    -------
    SCDenseLayer
        The layer with its recorded spike trains.
    """
    layer = SCDenseLayer(
        n_neurons=5,
        x_inputs=[0.02, 0.05, 0.08],
        weight_values=[0.3, 0.6, 0.9],
        x_min=0.0,
        x_max=0.1,
        w_min=0.0,
        w_max=1.0,
        length=4096,
        y_min=0.0,
        y_max=0.1,
        dt_ms=1.0,
        neuron_params={
            "v_rest": 0.0,
            "v_reset": 0.0,
            "v_threshold": 1.0,
            "tau_mem": 25.0,
            "noise_std": 0.03,
            "resistance": 1.0,
        },
        base_seed=42,
    )
    layer.run(steps)

    summary = layer.summary()
    print("Spike matrix shape:", layer.get_spike_trains().shape)
    print("Layer summary:")
    for neuron in summary["stats"]:
        print(
            f"  Neuron {neuron['neuron']}: "
            f"total_spikes={neuron['total_spikes']}, "
            f"firing_rate_hz={neuron['firing_rate_hz']:.2f}"
        )
    print(f"Average firing rate (Hz): {summary['avg_firing_rate_hz']:.2f}")
    return layer


if __name__ == "__main__":
    demo()
