# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — L7 Symbolic Coupling

"""Drive one neuron with the six indices of the symbolic SCPN layer.

The layer L7 gives six numbers between 0 and 1. Each becomes the input of one channel
of a bitstream current source, and the current drives a leaky integrate-and-fire neuron.
"""

from __future__ import annotations

from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron
from sc_neurocore.recorders.spike_recorder import BitstreamSpikeRecorder
from sc_neurocore.scpn.layers.l7_symbolic import L7_StochasticParameters, L7_SymbolicLayer
from sc_neurocore.sources.bitstream_current_source import BitstreamCurrentSource
from sc_neurocore.utils.released_names import released_names

GLYPH_FEATURE_ORDER = [
    "phi_alignment",
    "fibonacci_alignment",
    "metatron_flow",
    "platonic_coherence",
    "e8_alignment",
    "symbolic_health",
]

GLYPH_WEIGHT_MAP = {
    "phi_alignment": 0.82,
    "fibonacci_alignment": 0.78,
    "metatron_flow": 0.95,
    "platonic_coherence": 0.74,
    "e8_alignment": 0.7,
    "symbolic_health": 0.65,
}

candidate: None
holon_sim: None
FEATURE_SCALE_MAP: dict[str, float]
_NO_SEARCH = "The module does not look for the simulations of another repository any more."
__getattr__ = released_names(
    __name__,
    {
        "candidate": (lambda: None, _NO_SEARCH),
        "holon_sim": (lambda: None, _NO_SEARCH),
        "FEATURE_SCALE_MAP": (
            lambda: dict.fromkeys(GLYPH_FEATURE_ORDER, 1.0),
            "Every index of the symbolic layer lies between 0 and 1 already.",
        ),
    },
)


def gather_symbolic_features(steps: int = 100, dt: float = 0.005, seed: int = 42) -> list[float]:
    """Run the layer and return its six indices.

    Parameters
    ----------
    steps : int, default=100
        Steps of the layer.
    dt : float, default=0.005
        Length of a step in seconds.
    seed : int, default=42
        Seed of the layer.

    Returns
    -------
    list[float]
        The indices after the last step, in the order of ``GLYPH_FEATURE_ORDER``.
    """
    layer = L7_SymbolicLayer(L7_StochasticParameters(bitstream_length=1, rng_seed=seed))
    for _ in range(steps):
        state = layer.step(dt)
    return [float(state[name]) for name in GLYPH_FEATURE_ORDER]


def glyph_source(features: list[float]) -> BitstreamCurrentSource:
    """Weight the six indices in a current source.

    Parameters
    ----------
    features : list[float]
        Indices in the order of ``GLYPH_FEATURE_ORDER``.

    Returns
    -------
    BitstreamCurrentSource
        Source whose mean current is 0.3 times the mean product of index and weight.
    """
    return BitstreamCurrentSource(
        x_inputs=features,
        x_min=0.0,
        x_max=1.0,
        weight_values=[GLYPH_WEIGHT_MAP[name] for name in GLYPH_FEATURE_ORDER],
        w_min=0.0,
        w_max=1.0,
        length=8192,
        y_min=0.0,
        y_max=0.3,
        seed=42,
    )


def run(steps: int = 2000) -> BitstreamSpikeRecorder:
    """Couple layer and neuron, and print the indices and the firing rate.

    Parameters
    ----------
    steps : int, default=2000
        Steps of the neuron, one millisecond each.

    Returns
    -------
    BitstreamSpikeRecorder
        The recorder with the spike train.
    """
    features = gather_symbolic_features()
    print("Indices of the symbolic layer:")
    for name, value in zip(GLYPH_FEATURE_ORDER, features, strict=True):
        print(f"  {name}: {value:.4f}")

    source = glyph_source(features)
    neuron = StochasticLIFNeuron(
        v_rest=0.0,
        v_reset=0.0,
        v_threshold=1.0,
        tau_mem=20.0,
        dt=1.0,
        noise_std=0.02,
        resistance=1.0,
        seed=1234,
    )
    recorder = BitstreamSpikeRecorder(dt_ms=neuron.dt)
    for _ in range(steps):
        recorder.record(neuron.step(source.step()))
    print(f"Mean current: {source.full_current_estimate():.4f}")
    print(f"Total spikes: {recorder.total_spikes()}")
    print(f"Firing rate (Hz): {recorder.firing_rate_hz():.2f}")
    return recorder


if __name__ == "__main__":
    run()
