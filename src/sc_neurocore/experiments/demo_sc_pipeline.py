# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bitstream current into one neuron

"""Drive one neuron with a bitstream current source and record its spikes.

Three inputs and their weights become bitstreams, the products of the streams become
a current, and the current drives a leaky integrate-and-fire neuron.
"""

from __future__ import annotations

from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron
from sc_neurocore.recorders.spike_recorder import BitstreamSpikeRecorder
from sc_neurocore.sources.bitstream_current_source import BitstreamCurrentSource


def pipeline_source() -> BitstreamCurrentSource:
    """Build the current source of the demonstration.

    Its mean current is about 0.065. With the time constant of 20 ms this holds the
    membrane near 1.3, above the threshold of 1, so the neuron fires.

    Returns
    -------
    BitstreamCurrentSource
        Source with three channels and 3,000 bits per stream.
    """
    return BitstreamCurrentSource(
        x_inputs=[0.03, 0.05, 0.08],
        x_min=0.0,
        x_max=0.1,
        weight_values=[0.4, 0.7, 0.2],
        w_min=0.0,
        w_max=1.0,
        length=3000,
        y_min=0.0,
        y_max=0.3,
        seed=123,
    )


def demo(steps: int = 2000) -> BitstreamSpikeRecorder:
    """Run source, neuron and recorder, and print the rate and the intervals.

    Parameters
    ----------
    steps : int, default=2000
        Steps of one millisecond.

    Returns
    -------
    BitstreamSpikeRecorder
        The recorder with the spike train.
    """
    source = pipeline_source()
    neuron = StochasticLIFNeuron(
        v_rest=0.0,
        v_reset=0.0,
        v_threshold=1.0,
        tau_mem=20.0,
        dt=1.0,
        noise_std=0.02,
        resistance=1.0,
        seed=999,
    )
    recorder = BitstreamSpikeRecorder(dt_ms=neuron.dt)
    for _ in range(steps):
        recorder.record(neuron.step(source.step()))

    counts, edges = recorder.isi_histogram(bins=10)
    print("Total spikes:", recorder.total_spikes())
    print(f"Firing rate (Hz): {recorder.firing_rate_hz():.2f}")
    print("ISI histogram counts:", counts)
    print("ISI bin edges (ms):", edges)
    return recorder


if __name__ == "__main__":
    demo()
