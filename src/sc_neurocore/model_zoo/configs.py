# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Model zoo: ready spiking networks after published ones

"""Ready spiking networks after published ones.

Each function returns a :class:`~sc_neurocore.network.Network` with its
populations, projections, inputs and monitors. Run it with a step of 1 ms:
``network.run(1.0)`` is one second.

The structure follows the cited work. The sizes, weights and inputs are chosen
here, so that every population fires and none fires in every step; the rates are
not those of the source. No network is trained.
"""

from __future__ import annotations

from itertools import count
from typing import Any

from sc_neurocore.neurons import StochasticLIFNeuron
from sc_neurocore.neurons.models import (
    CompteWMNeuron,
    GolombFSNeuron,
    HindmarshRoseNeuron,
    HodgkinHuxleyNeuron,
    PospischilNeuron,
    WangBuzsakiNeuron,
)
from sc_neurocore.network import (
    Network,
    Population,
    Projection,
    SpikeMonitor,
    PoissonInput,
    ring_topology,
)
from sc_neurocore.network.cortical_column import BG_RATE, K_BG


def _drive_weight(drive: float, connections: float, rate_hz: float, tau_ms: float) -> float:
    """Return the weight that gives a leaky neuron a mean voltage of `drive` thresholds.

    `connections` inputs, each at `rate_hz`, bring a mean current of
    ``weight * connections * rate_hz / 1000`` in a step of 1 ms, and a neuron
    with the time constant `tau_ms` settles at `tau_ms` times that current.
    """
    return 1000.0 * drive / (connections * rate_hz * tau_ms)


_SUBSTEPS: dict[type[Any], int] = {
    CompteWMNeuron: 10,
    GolombFSNeuron: 10,
    PospischilNeuron: 10,
    WangBuzsakiNeuron: 2,
}
"""Steps of a model that make 1 ms, the step the networks are run at.

A step of the Hodgkin-Huxley and of the leaky integrate-and-fire neuron is 1 ms
already. The Hindmarsh-Rose model has no unit of time.
"""


def mnist_classifier(n_hidden: int = 128, input_rate_hz: float = 100.0) -> Network:
    """Build a feedforward network with 784 inputs and 10 outputs for images of digits.

    A layer of `n_hidden` neurons stands between the two. All inputs fire at the
    same rate; replace the input to show an image. All connections between two
    layers have the same weight, with which their mean current holds the next
    layer 20 % above its threshold when the inputs fire at 100 Hz.

    Learning in networks of this kind: Zenke & Ganguli, Neural Computation 30(6), 2018.

    Parameters
    ----------
    n_hidden : int, default=128
        Neurons of the layer in the middle.
    input_rate_hz : float, default=100.0
        Rate of each input, in spikes per second. The weights do not follow it.

    Returns
    -------
    Network
        Three populations with two projections, an input and spike monitors for
        the output and the middle layer.
    """
    seeds = count(43)
    lif_params = {
        "tau_mem": 10.0,
        "v_threshold": 1.0,
        "noise_std": 0.0,
        "v_rest": 0.0,
        "v_reset": 0.0,
    }
    inp = Population(StochasticLIFNeuron, 784, label="input", params=lif_params)
    hid = Population(StochasticLIFNeuron, n_hidden, label="hidden", params=lif_params)
    out = Population(StochasticLIFNeuron, 10, label="output", params=lif_params)

    w_ih = _drive_weight(1.2, 784 * 0.3, rate_hz=100.0, tau_ms=10.0)
    w_ho = _drive_weight(1.2, n_hidden * 0.5, rate_hz=50.0, tau_ms=10.0)
    p_ih = Projection(inp, hid, weight=w_ih, probability=0.3, seed=next(seeds))
    p_ho = Projection(hid, out, weight=w_ho, probability=0.5, seed=next(seeds))

    stim = PoissonInput(784, rate_hz=input_rate_hz, weight=2.0, seed=next(seeds))
    stim.target = inp
    mon_out = SpikeMonitor(out, label="output_spikes")
    mon_hid = SpikeMonitor(hid, label="hidden_spikes")

    return Network(inp, hid, out, p_ih, p_ho, stim, mon_out, mon_hid, seed=42)


def dvs_gesture_classifier(n_classes: int = 11, input_rate_hz: float = 100.0) -> Network:
    """Build a feedforward network with 256 inputs for the events of a camera.

    256 inputs stand for 16 x 16 fields of the sensor, 256 neurons lie between
    them and the output, one neuron for each gesture. All connections between
    two layers have the same weight, with which their mean current holds the next
    layer 20 % above its threshold when the inputs fire at 100 Hz.

    The gestures are those of Amir et al., CVPR 2017, who classify them with a
    convolutional network; this one is not theirs.

    Parameters
    ----------
    n_classes : int, default=11
        Neurons of the output, one for each gesture.
    input_rate_hz : float, default=100.0
        Rate of each input, in spikes per second. The weights do not follow it.

    Returns
    -------
    Network
        Three populations with two projections, an input and a spike monitor for
        the output.
    """
    seeds = count(43)
    lif_params = {
        "tau_mem": 10.0,
        "v_threshold": 1.0,
        "noise_std": 0.0,
        "v_rest": 0.0,
        "v_reset": 0.0,
    }
    n_input = 256
    inp = Population(StochasticLIFNeuron, n_input, label="dvs_input", params=lif_params)
    hid = Population(StochasticLIFNeuron, 256, label="dvs_hidden", params=lif_params)
    out = Population(StochasticLIFNeuron, n_classes, label="dvs_output", params=lif_params)

    w_ih = _drive_weight(1.2, n_input * 0.2, rate_hz=100.0, tau_ms=10.0)
    w_ho = _drive_weight(1.2, 256 * 0.4, rate_hz=50.0, tau_ms=10.0)
    p_ih = Projection(inp, hid, weight=w_ih, probability=0.2, seed=next(seeds))
    p_ho = Projection(hid, out, weight=w_ho, probability=0.4, seed=next(seeds))

    stim = PoissonInput(n_input, rate_hz=input_rate_hz, weight=2.0, seed=next(seeds))
    stim.target = inp
    mon = SpikeMonitor(out, label="gesture_spikes")

    return Network(inp, hid, out, p_ih, p_ho, stim, mon, seed=42)


def shd_speech_classifier(input_rate_hz: float = 50.0) -> Network:
    """Build a network with a recurrent layer for spoken digits.

    700 inputs, 256 recurrent neurons and 20 outputs, the numbers of channels and
    classes of the Spiking Heidelberg Digits. With inputs of 50 Hz the recurrent
    layer gets its threshold from them and about a fifth of it from itself; the
    output is held 20 % above its threshold.

    Reference: Cramer et al., IEEE TNNLS 33(7), 2022.

    Parameters
    ----------
    input_rate_hz : float, default=50.0
        Rate of each input, in spikes per second. The weights do not follow it.

    Returns
    -------
    Network
        Three populations with three projections, an input and spike monitors for
        the output and the recurrent layer.
    """
    seeds = count(43)
    lif_params = {
        "tau_mem": 10.0,
        "v_threshold": 1.0,
        "noise_std": 0.0,
        "v_rest": 0.0,
        "v_reset": 0.0,
    }
    rec_params = {
        "tau_mem": 20.0,
        "v_threshold": 1.0,
        "noise_std": 0.0,
        "v_rest": 0.0,
        "v_reset": 0.0,
    }
    inp = Population(StochasticLIFNeuron, 700, label="shd_input", params=lif_params)
    rec = Population(StochasticLIFNeuron, 256, label="shd_recurrent", params=rec_params)
    out = Population(StochasticLIFNeuron, 20, label="shd_output", params=rec_params)

    w_ir = _drive_weight(1.0, 700 * 0.15, rate_hz=50.0, tau_ms=20.0)
    w_rr = _drive_weight(0.2, 256 * 0.1, rate_hz=30.0, tau_ms=20.0)
    w_ro = _drive_weight(1.2, 256 * 0.3, rate_hz=30.0, tau_ms=20.0)
    p_ir = Projection(inp, rec, weight=w_ir, probability=0.15, seed=next(seeds))
    p_rr = Projection(rec, rec, weight=w_rr, probability=0.1, seed=next(seeds))
    p_ro = Projection(rec, out, weight=w_ro, probability=0.3, seed=next(seeds))

    stim = PoissonInput(700, rate_hz=input_rate_hz, weight=2.0, seed=next(seeds))
    stim.target = inp
    mon = SpikeMonitor(out, label="shd_output_spikes")
    mon_rec = SpikeMonitor(rec, label="shd_recurrent_spikes")

    return Network(inp, rec, out, p_ir, p_rr, p_ro, stim, mon, mon_rec, seed=42)


def brunel_balanced_network(
    n_exc: int = 800,
    n_inh: int = 200,
    g: float = 5.0,
    eta: float = 2.0,
) -> Network:
    """Build the sparse network of excitation and inhibition after Brunel (2000).

    Voltages are in units of the threshold: 20 mV are 1, the reset of 10 mV is
    0.5. The time constant is 20 ms, the rest after a spike two steps of 1 ms, and
    each pair of neurons is connected with probability 0.1. As in the paper a
    neuron has 1,000 external sources with the weight of an excitatory connection.
    The threshold rate is the one at which their mean current alone would hold a
    neuron at its threshold.

    The network is smaller than the one of the paper and a connection stronger
    (0.1 of the threshold, not 0.005), so its rates are not those of the paper.

    Reference: Brunel, J. Comput. Neurosci. 8(3), 2000, Sec. 2.

    Parameters
    ----------
    n_exc : int, default=800
        Excitatory neurons.
    n_inh : int, default=200
        Inhibitory neurons.
    g : float, default=5.0
        Size of an inhibitory weight relative to an excitatory one.
    eta : float, default=2.0
        Rate of the external sources relative to the threshold rate.

    Returns
    -------
    Network
        Two populations with four projections, an external input and a spike
        monitor for each population. Run it with a step of 1 ms.
    """
    seeds = count(43)
    threshold, tau_ms = 1.0, 20.0
    lif_params = {
        "tau_mem": tau_ms,
        "v_threshold": threshold,
        "v_reset": 0.5,
        "v_rest": 0.0,
        "noise_std": 0.0,
        "refractory_period": 2,
    }
    exc = Population(StochasticLIFNeuron, n_exc, label="exc", params=lif_params)
    inh = Population(StochasticLIFNeuron, n_inh, label="inh", params=lif_params)

    j_e = 0.1
    j_i = -g * j_e
    eps = 0.1

    p_ee = Projection(exc, exc, weight=j_e, probability=eps, delay=1.5, seed=next(seeds))
    p_ei = Projection(exc, inh, weight=j_e, probability=eps, delay=1.5, seed=next(seeds))
    p_ie = Projection(inh, exc, weight=j_i, probability=eps, delay=1.5, seed=next(seeds))
    p_ii = Projection(inh, inh, weight=j_i, probability=eps, delay=1.5, seed=next(seeds))

    sources = 1000
    threshold_rate_hz = threshold / (j_e * sources * tau_ms / 1000.0)
    rate_hz = eta * threshold_rate_hz
    stim_e = PoissonInput(n_exc, rate_hz=rate_hz, weight=j_e, seed=next(seeds), sources=sources)
    stim_e.target = exc
    stim_i = PoissonInput(n_inh, rate_hz=rate_hz, weight=j_e, seed=next(seeds), sources=sources)
    stim_i.target = inh

    mon_e = SpikeMonitor(exc, label="exc_spikes")
    mon_i = SpikeMonitor(inh, label="inh_spikes")

    return Network(exc, inh, p_ee, p_ei, p_ie, p_ii, stim_e, stim_i, mon_e, mon_i, seed=42)


def cortical_column(n_layers: int = 6) -> Network:
    """Build a small column of four layers after Potjans and Diesmann (2014).

    Every layer (L2/3, L4, L5, L6) has 50 regular-spiking excitatory and 10 or 15
    fast-spiking inhibitory neurons. As in the paper each neuron has 1,500 to
    2,900 background sources of 8 Hz. Their weight is chosen here: it gives a mean
    current of 2 to an excitatory and of 3 to an inhibitory neuron, in the unit
    of the models.

    The neurons, sizes and connections are not those of the paper.
    :class:`~sc_neurocore.network.cortical_column.CorticalColumn` has its
    connection probabilities, neurons and synapses, at any scale.

    Reference: Potjans & Diesmann, Cerebral Cortex 24(3), 2014.

    Parameters
    ----------
    n_layers : int, default=6
        Layers to build, counted from the surface; at least one and at most four.

    Returns
    -------
    Network
        Two populations for each layer, each with an input and a spike monitor.
    """
    seeds = count(43)
    layer_names = ["L23", "L4", "L5", "L6"]
    exc_sizes = [50, 50, 50, 50]
    inh_sizes = [15, 15, 10, 10]
    n_actual = min(len(layer_names), max(1, n_layers))
    exc_sizes = exc_sizes[:n_actual]
    inh_sizes = inh_sizes[:n_actual]
    layer_names = layer_names[:n_actual]

    populations = []
    monitors = []
    projections = []

    for i, name in enumerate(layer_names):
        e = Population(
            PospischilNeuron,
            exc_sizes[i],
            label=f"{name}_E",
            params={"g_m": 0.07},
            substeps=_SUBSTEPS[PospischilNeuron],
        )
        inh_pop = Population(
            GolombFSNeuron, inh_sizes[i], label=f"{name}_I", substeps=_SUBSTEPS[GolombFSNeuron]
        )
        populations.extend([e, inh_pop])
        monitors.append(SpikeMonitor(e, label=f"{name}_E_spikes"))
        monitors.append(SpikeMonitor(inh_pop, label=f"{name}_I_spikes"))

    # Intra-layer E->I, I->E, E->E
    for i in range(len(layer_names)):
        e_pop = populations[2 * i]
        i_pop = populations[2 * i + 1]
        projections.append(Projection(e_pop, i_pop, weight=2.0, probability=0.2, seed=next(seeds)))
        projections.append(Projection(i_pop, e_pop, weight=-3.0, probability=0.2, seed=next(seeds)))
        projections.append(Projection(e_pop, e_pop, weight=1.0, probability=0.1, seed=next(seeds)))

    # Inter-layer feedforward: L4->L23, L23->L5, L5->L6
    ff_map = [(1, 0), (0, 2), (2, 3)]
    for src_l, tgt_l in ff_map:
        if src_l < len(layer_names) and tgt_l < len(layer_names):
            projections.append(
                Projection(
                    populations[2 * src_l],
                    populations[2 * tgt_l],
                    weight=1.5,
                    probability=0.1,
                    seed=next(seeds),
                )
            )

    # Background: the sources of the paper at its rate, with the mean current that lets each kind of cell fire.
    stimuli = []
    for population in populations:
        layer, kind = population.label.split("_")
        sources = K_BG[f"{layer}{kind.lower()}"]
        mean_current = 2.0 if kind == "E" else 3.0
        weight = mean_current / (sources * BG_RATE / 1000.0)
        stim = PoissonInput(
            population.n, rate_hz=BG_RATE, weight=weight, seed=next(seeds), sources=sources
        )
        stim.target = population
        stimuli.append(stim)

    net = Network(seed=42)
    for obj in populations + projections + monitors + stimuli:
        net.add(obj)
    return net


def central_pattern_generator(n_oscillators: int = 4) -> Network:
    """Build pairs of half-centres that inhibit each other, as in models of walking.

    Each oscillator has a flexor and an extensor of five bursting Hindmarsh-Rose
    neurons with mutual inhibition; the flexors excite each other in a ring. The
    phases between them follow from the weights and are not set.

    The model has no unit of time: a step of the network is 0.1 of its time.

    Review of such generators: Ijspeert, Neural Networks 21(4), 2008.

    Parameters
    ----------
    n_oscillators : int, default=4
        Pairs of flexor and extensor.

    Returns
    -------
    Network
        Two populations for each oscillator, each with an input and a spike
        monitor.
    """
    seeds = count(43)
    pops = []
    mons = []
    stims = []
    for i in range(n_oscillators):
        flex = Population(
            HindmarshRoseNeuron, 5, label=f"cpg{i}_flex", params={"b": 3.0, "r": 0.005, "s": 4.0}
        )
        ext = Population(
            HindmarshRoseNeuron, 5, label=f"cpg{i}_ext", params={"b": 3.0, "r": 0.005, "s": 4.0}
        )
        pops.extend([flex, ext])
        mons.append(SpikeMonitor(flex, label=f"cpg{i}_flex_spikes"))
        mons.append(SpikeMonitor(ext, label=f"cpg{i}_ext_spikes"))

    projs = []
    for i in range(n_oscillators):
        flex = pops[2 * i]
        ext = pops[2 * i + 1]
        projs.append(Projection(flex, ext, weight=-2.0, probability=0.8, seed=next(seeds)))
        projs.append(Projection(ext, flex, weight=-2.0, probability=0.8, seed=next(seeds)))
        next_flex = pops[2 * ((i + 1) % n_oscillators)]
        projs.append(Projection(flex, next_flex, weight=1.0, probability=0.5, seed=next(seeds)))

    for i in range(n_oscillators):
        stim = PoissonInput(5, rate_hz=800.0, weight=5.0, seed=next(seeds))
        stim.target = pops[2 * i]
        stims.append(stim)
        stim_ext = PoissonInput(5, rate_hz=800.0, weight=5.0, seed=next(seeds))
        stim_ext.target = pops[2 * i + 1]
        stims.append(stim_ext)

    net = Network(seed=42)
    for obj in pops + projs + mons + stims:
        net.add(obj)
    return net


def decision_making_circuit(n_per_pool: int = 240) -> Network:
    """Build two excitatory pools that compete through common inhibition.

    The plan of the circuit is that of Wang (2002): two selective pools with
    strong connections within, a nonselective one, and inhibitory neurons that
    all of them excite. The neurons are Hodgkin-Huxley and Wang-Buzsaki neurons
    and the synapses act for one step. The slow excitation that holds a decision
    in the paper is missing, so both pools keep firing at similar rates.

    Reference: Wang, Neuron 36(5), 2002.

    Parameters
    ----------
    n_per_pool : int, default=240
        Neurons of each selective pool. The nonselective one has a sixth of them
        and at least 10, the inhibitory one a fourth and at least 15.

    Returns
    -------
    Network
        Four populations with nine projections, an input for each excitatory
        population and spike monitors for the two pools.
    """
    seeds = count(43)
    pool_a = Population(HodgkinHuxleyNeuron, n_per_pool, label="pool_A")
    pool_b = Population(HodgkinHuxleyNeuron, n_per_pool, label="pool_B")
    n_nonsel = max(10, n_per_pool // 6)
    nonsel = Population(HodgkinHuxleyNeuron, n_nonsel, label="nonselective")
    n_inh = max(15, n_per_pool // 4)
    inh = Population(
        WangBuzsakiNeuron, n_inh, label="inhibitory", substeps=_SUBSTEPS[WangBuzsakiNeuron]
    )

    # Wang 2002: potentiated recurrent within pool, cross-inhibition via I pool
    projs = [
        Projection(pool_a, pool_a, weight=3.0, probability=0.15, seed=next(seeds)),
        Projection(pool_b, pool_b, weight=3.0, probability=0.15, seed=next(seeds)),
        Projection(pool_a, inh, weight=0.2, probability=0.2, seed=next(seeds)),
        Projection(pool_b, inh, weight=0.2, probability=0.2, seed=next(seeds)),
        Projection(inh, pool_a, weight=-4.0, probability=0.3, seed=next(seeds)),
        Projection(inh, pool_b, weight=-4.0, probability=0.3, seed=next(seeds)),
        Projection(nonsel, pool_a, weight=1.0, probability=0.1, seed=next(seeds)),
        Projection(nonsel, pool_b, weight=1.0, probability=0.1, seed=next(seeds)),
        Projection(nonsel, inh, weight=1.0, probability=0.1, seed=next(seeds)),
    ]

    stim_a = PoissonInput(n_per_pool, rate_hz=800.0, weight=5.0, seed=next(seeds))
    stim_a.target = pool_a
    stim_b = PoissonInput(n_per_pool, rate_hz=800.0, weight=5.0, seed=next(seeds))
    stim_b.target = pool_b
    stim_ns = PoissonInput(n_nonsel, rate_hz=800.0, weight=5.0, seed=next(seeds))
    stim_ns.target = nonsel

    mon_a = SpikeMonitor(pool_a, label="pool_A_spikes")
    mon_b = SpikeMonitor(pool_b, label="pool_B_spikes")

    return Network(
        pool_a, pool_b, nonsel, inh, *projs, stim_a, stim_b, stim_ns, mon_a, mon_b, seed=42
    )


def working_memory_circuit(n_neurons: int = 500) -> Network:
    """Build a ring of excitatory neurons with inhibition, after models of memory.

    Excitatory neurons are connected with their neighbours on a ring and with
    inhibitory ones at random. Every excitatory neuron has the same input: there
    is no cue and no bump of activity. This network does not reproduce that of
    Compte et al. (2000), which :mod:`sc_neurocore.network.sc_compte_wm`
    approaches with 2,560 neurons.

    Parameters
    ----------
    n_neurons : int, default=500
        Neurons, four fifths of them excitatory.

    Returns
    -------
    Network
        Two populations with four projections, an input and two spike monitors.
    """
    seeds = count(43)
    n_exc = int(0.8 * n_neurons)
    n_inh = n_neurons - n_exc

    exc = Population(
        CompteWMNeuron,
        n_exc,
        label="wm_exc",
        params={"g_nmda": 0.165, "g_ampa": 0.005, "tau_nmda": 100.0, "mg": 1.0, "dt": 0.1},
        substeps=_SUBSTEPS[CompteWMNeuron],
    )
    inh = Population(
        WangBuzsakiNeuron, n_inh, label="wm_inh", substeps=_SUBSTEPS[WangBuzsakiNeuron]
    )

    exc_conn = ring_topology(n_exc, k=min(20, n_exc // 4), weight=0.2)
    p_ee = Projection(exc, exc, weight=0.2, topology=exc_conn)
    p_ei = Projection(exc, inh, weight=0.4, probability=0.3, seed=next(seeds))
    p_ie = Projection(inh, exc, weight=-0.1, probability=0.3, seed=next(seeds))
    p_ii = Projection(inh, inh, weight=-2.0, probability=0.2, seed=next(seeds))

    stim = PoissonInput(n_exc, rate_hz=800.0, weight=0.6, seed=next(seeds))
    stim.target = exc

    mon_e = SpikeMonitor(exc, label="wm_exc_spikes")
    mon_i = SpikeMonitor(inh, label="wm_inh_spikes")

    return Network(exc, inh, p_ee, p_ei, p_ie, p_ii, stim, mon_e, mon_i, seed=42)


def auditory_processing(n_channels: int = 32) -> Network:
    """Build a chain of three populations after the first stages of hearing.

    Neurons that stand for frequency channels excite a population that inhibits
    itself, and this one excites a population that integrates. The connections
    are random and do not follow the order of the channels.

    Parameters
    ----------
    n_channels : int, default=32
        Neurons of the first and of the second population; the third has half.

    Returns
    -------
    Network
        Three populations with three projections, an input and spike monitors for
        the first and the last population.
    """
    seeds = count(43)
    cochlear = Population(HodgkinHuxleyNeuron, n_channels, label="cochlear")
    onset = Population(
        WangBuzsakiNeuron, n_channels, label="onset", substeps=_SUBSTEPS[WangBuzsakiNeuron]
    )
    integr = Population(HodgkinHuxleyNeuron, max(1, n_channels // 2), label="integration")

    p_co = Projection(cochlear, onset, weight=3.0, probability=0.4, seed=next(seeds))
    p_oo = Projection(onset, onset, weight=-2.0, probability=0.2, seed=next(seeds))
    p_oi = Projection(onset, integr, weight=3.0, probability=0.3, seed=next(seeds))

    stim = PoissonInput(n_channels, rate_hz=800.0, weight=6.0, seed=next(seeds))
    stim.target = cochlear

    mon_c = SpikeMonitor(cochlear, label="cochlear_spikes")
    mon_i = SpikeMonitor(integr, label="integration_spikes")

    return Network(cochlear, onset, integr, p_co, p_oo, p_oi, stim, mon_c, mon_i, seed=42)


def visual_cortex_v1(n_orientation: int = 8, n_per_orientation: int = 50) -> Network:
    """Build populations of simple and complex cells, one pair for each orientation.

    The simple cells of an orientation excite its complex cells and inhibit the
    simple cells of the others, the closer in angle the stronger. Every
    orientation gets an input of the same rate: give them different rates to
    show an edge.

    References: Hubel & Wiesel, J. Physiol. 160, 1962; Carandini & Heeger,
    Nat. Rev. Neurosci. 13, 2012.

    Parameters
    ----------
    n_orientation : int, default=8
        Orientations between 0 and 180 degrees.
    n_per_orientation : int, default=50
        Simple cells of an orientation; it has half as many complex cells.

    Returns
    -------
    Network
        Two populations for each orientation with their spike monitors, and an
        input for each population of simple cells.
    """
    seeds = count(43)
    simple_pops = []
    complex_pops = []
    mons = []
    projs = []

    n_complex = max(1, n_per_orientation // 2)
    for i in range(n_orientation):
        deg = i * 180 // n_orientation
        s = Population(HodgkinHuxleyNeuron, n_per_orientation, label=f"simple_{deg}deg")
        c = Population(
            WangBuzsakiNeuron,
            n_complex,
            label=f"complex_{deg}deg",
            substeps=_SUBSTEPS[WangBuzsakiNeuron],
        )
        simple_pops.append(s)
        complex_pops.append(c)
        mons.append(SpikeMonitor(s, label=f"simple_{i}_spikes"))
        mons.append(SpikeMonitor(c, label=f"complex_{i}_spikes"))
        projs.append(Projection(s, c, weight=1.0, probability=0.5, seed=next(seeds)))

    for i in range(n_orientation):
        for j in range(n_orientation):
            if i == j:
                continue
            dist = min(abs(i - j), n_orientation - abs(i - j))
            w = -1.0 / (1.0 + dist)
            projs.append(
                Projection(
                    simple_pops[i], simple_pops[j], weight=w, probability=0.1, seed=next(seeds)
                )
            )

    stims = []
    for s in simple_pops:
        stim = PoissonInput(n_per_orientation, rate_hz=800.0, weight=6.0, seed=next(seeds))
        stim.target = s
        stims.append(stim)

    net = Network(seed=42)
    for obj in simple_pops + complex_pops + projs + mons + stims:
        net.add(obj)
    return net
