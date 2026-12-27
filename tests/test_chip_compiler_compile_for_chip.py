# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCompileForChip from former test_chip_compiler.py

"""Planning a network for a chip: where the neurons go and which limits are named."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from sc_neurocore.chip_compiler import (
    BUILTIN_CHIPS,
    ChipSpec,
    CompilationResult,
    compile_for_chip,
    CoreSpec,
)


class TestCompileForChip:
    """Compiling networks for a chip."""

    def test_small_network_loihi2(self) -> None:
        """A small network compiles for Loihi 2."""
        r = compile_for_chip([(64, 32), (32, 10)], target="loihi2")
        assert r.success
        assert r.total_cores_used >= 1
        assert r.total_neurons_mapped == 42

    def test_network_too_large(self) -> None:
        """A network too large for the chip fails."""
        # xylo has 1000 neurons max
        r = compile_for_chip([(1000, 2000)], target="xylo")
        assert not r.success
        assert any("neurons" in v.lower() for v in r.violations)

    def test_unsupported_neuron_type(self) -> None:
        """An unsupported neuron type fails."""
        r = compile_for_chip(
            [(64, 32)],
            neuron_types=["HodgkinHuxley"],
            target="speck",
        )
        assert not r.success
        assert any("not supported" in v for v in r.violations)

    def test_weight_quantization(self) -> None:
        """Weights are quantised to 8 bits."""
        weights = [np.random.default_rng(0).normal(size=(32, 64))]
        r = compile_for_chip([(64, 32)], weights=weights, target="loihi2")
        assert r.success
        assert len(r.quantized_weights) == 1
        assert r.weight_bits == 8

    def test_a_layer_is_cut_where_the_memory_for_weights_ends(self) -> None:
        """Loihi 2 stores 128 Ki weights in a core, so 1310 neurons of 100 inputs, not 8192."""
        r = compile_for_chip([(100, 3000)], target="loihi2")
        assert r.success, r.violations
        assert [m.n_neurons for m in r.core_mappings] == [1310, 1310, 380]
        assert [m.core_id for m in r.core_mappings] == [0, 1, 2]
        assert max(m.n_synapses for m in r.core_mappings) <= 128 * 1024

    def test_unknown_target(self) -> None:
        """An unknown chip fails."""
        r = compile_for_chip([(10, 5)], target="nonexistent_chip")
        assert not r.success
        assert any("Unknown" in v for v in r.violations)

    def test_analog_noise_warning(self) -> None:
        """An analogue chip warns about noise."""
        r = compile_for_chip([(64, 32)], target="brainscales2")
        assert any("noise" in w.lower() for w in r.warnings)

    def test_summary(self) -> None:
        """The summary names the chip and success."""
        r = compile_for_chip([(64, 32)], target="loihi2")
        s = r.summary()
        assert "loihi2" in s
        assert "SUCCESS" in s

    def test_custom_chip_spec(self) -> None:
        """A custom chip specification compiles."""
        custom = ChipSpec(
            name="custom_fpga",
            vendor="Custom",
            total_cores=4,
            core=CoreSpec(
                max_neurons=64,
                max_synapses_per_neuron=256,
                weight_bits=8,
                supported_neuron_types=["LIF"],
            ),
        )
        r = compile_for_chip([(32, 16)], target=custom)
        assert r.success
        assert r.chip == "custom_fpga"

    def test_fan_out_violation(self) -> None:
        """Too much fan-out fails."""
        r = compile_for_chip([(10, 10000)], target="xylo")
        assert "Layer 0: fan-out 10000 exceeds xylo max 1000" in r.violations

    def test_all_builtin_chips_compile(self) -> None:
        """Every built-in chip gives a compilation result."""
        for name in BUILTIN_CHIPS:
            r = compile_for_chip([(16, 8)], target=name)
            assert isinstance(r, CompilationResult)


def _chip(
    neurons: int = 10,
    *,
    cores: int = 4,
    inputs: int = 1000,
    synapses: int = 0,
    fan_out: int = 1000,
    delay: int = 0,
    rules: tuple[str, ...] = (),
    learns: bool = False,
) -> ChipSpec:
    """Describe a small chip whose limits a test can set."""
    return ChipSpec(
        name="small",
        vendor="Test",
        total_cores=cores,
        max_fan_out=fan_out,
        core=CoreSpec(
            max_neurons=neurons,
            max_synapses_per_neuron=inputs,
            weight_bits=8,
            supported_neuron_types=["LIF"],
            has_on_chip_learning=learns,
            learning_rules=list(rules),
            max_delay_steps=delay,
            max_synapses=synapses,
        ),
    )


def _places(result: CompilationResult) -> list[tuple[int, int, int, int]]:
    """Return core, layer, first neuron and end of every piece."""
    return [(m.core_id, m.layer_index, m.neuron_start, m.neuron_end) for m in result.core_mappings]


class TestPacking:
    """Which neurons share a core."""

    def test_small_layers_share_a_core(self) -> None:
        """A chip with one core takes a network of three layers."""
        r = compile_for_chip([(4, 5), (5, 3), (3, 2)], target=_chip(cores=1))
        assert r.success, r.violations
        assert r.total_cores_used == 1
        assert _places(r) == [(0, 0, 0, 5), (0, 1, 0, 3), (0, 2, 0, 2)]
        assert [m.n_synapses for m in r.core_mappings] == [20, 15, 6]

    def test_a_layer_begins_in_the_room_that_the_last_one_left(self) -> None:
        """The second layer fills the first core before it opens another."""
        r = compile_for_chip([(4, 7), (7, 15)], target=_chip())
        assert _places(r) == [(0, 0, 0, 7), (0, 1, 0, 3), (1, 1, 3, 13), (2, 1, 13, 15)]
        assert r.total_cores_used == 3

    @pytest.mark.parametrize("synapses", [0, 60, 200])
    def test_every_neuron_has_one_place_and_no_core_is_overfull(self, synapses: int) -> None:
        """For many shapes the pieces cover each layer once and keep to the limits."""
        rng = np.random.default_rng(synapses)
        for _ in range(50):
            sizes = [(int(a), int(b)) for a, b in rng.integers(1, 40, size=(3, 2))]
            chip = _chip(cores=100, synapses=synapses)
            sparse = [rng.random((n, m)) * (rng.random((n, m)) < 0.5) for m, n in sizes]
            for weights in (None, sparse):
                r = compile_for_chip(sizes, weights, target=chip)
                for layer, (inputs, neurons) in enumerate(sizes):
                    pieces = [m for m in r.core_mappings if m.layer_index == layer]
                    covered = [n for m in pieces for n in range(m.neuron_start, m.neuron_end)]
                    assert covered == list(range(neurons))
                    wanted = (
                        inputs * neurons if weights is None else np.count_nonzero(sparse[layer])
                    )
                    assert sum(m.n_synapses for m in pieces) == wanted
                held: Counter[int] = Counter()
                stored: Counter[int] = Counter()
                for m in r.core_mappings:
                    held[m.core_id] += m.n_neurons
                    stored[m.core_id] += m.n_synapses
                assert max(held.values()) <= 10
                assert not synapses or max(stored.values()) <= synapses
                assert sorted(held) == list(range(r.total_cores_used))

    def test_weights_of_zero_take_no_memory(self) -> None:
        """A pruned layer needs fewer cores than a dense one."""
        weights = np.ones((10, 20))
        weights[:, 5:] = 0.0
        chip = _chip(synapses=50)
        assert compile_for_chip([(20, 10)], [weights], target=chip).total_cores_used == 1
        assert compile_for_chip([(20, 10)], target=chip).total_cores_used == 5

    def test_a_neuron_that_no_core_can_store_is_named_and_placed(self) -> None:
        """Three neurons of 30 inputs do not fit into cores for 20 weights."""
        r = compile_for_chip([(30, 3)], target=_chip(synapses=20))
        assert r.violations == [
            "Layer 0: 30 inputs of one neuron exceed the 20 weights of a small core"
        ]
        assert _places(r) == [(0, 0, 0, 1), (1, 0, 1, 2), (2, 0, 2, 3)]

    def test_inputs_without_connections_need_only_neurons(self) -> None:
        """A layer without inputs is limited by the neurons of a core alone."""
        r = compile_for_chip([(0, 12)], target=_chip(synapses=5))
        assert _places(r) == [(0, 0, 0, 10), (1, 0, 10, 12)]

    def test_a_network_without_layers_uses_no_core(self) -> None:
        """Nothing to place is no violation."""
        r = compile_for_chip([], target=_chip())
        assert r.success
        assert r.total_cores_used == 0


class TestLimits:
    """Limits of a description that a network can break."""

    def test_inputs_of_a_neuron(self) -> None:
        """More inputs than a neuron takes are named; pruning brings the network back."""
        chip = _chip(inputs=16)
        assert compile_for_chip([(17, 4)], target=chip).violations == [
            "Layer 0: 17 inputs of one neuron exceed small max 16"
        ]
        weights = np.ones((4, 17))
        weights[:, 0] = 0.0
        assert compile_for_chip([(17, 4)], [weights], target=chip).success

    def test_connections_that_leave_an_input(self) -> None:
        """The fan-out counts the connections, not the neurons of the layer."""
        chip = _chip(fan_out=6)
        assert compile_for_chip([(3, 7)], target=chip).violations == [
            "Layer 0: fan-out 7 exceeds small max 6"
        ]
        weights = np.ones((7, 3))
        weights[0] = 0.0
        assert compile_for_chip([(3, 7)], [weights], target=chip).success

    def test_delays(self) -> None:
        """A longer delay than the chip has is named with its layer."""
        r = compile_for_chip([(3, 4), (4, 2)], target=_chip(delay=8), max_delays=[8, 9])
        assert r.violations == ["Layer 1: delay of 9 steps exceeds small max 8"]

    def test_learning_rules(self) -> None:
        """A layer may learn with a rule of the chip, or not at all."""
        chip = _chip(rules=("STDP",), learns=True)
        r = compile_for_chip([(3, 4), (4, 2)], target=chip, learning_rules=[None, "STDP"])
        assert r.success, r.violations
        r = compile_for_chip([(3, 4), (4, 2)], target=chip, learning_rules=["e-prop", None])
        assert r.violations == [
            "Layer 0: learning rule 'e-prop' not supported on small. Supported: ['STDP']"
        ]

    def test_a_chip_that_does_not_learn_has_no_rule(self) -> None:
        """Rules in the description count only when the core learns."""
        r = compile_for_chip([(3, 4)], target=_chip(rules=("STDP",)), learning_rules=["STDP"])
        assert r.violations == [
            "Layer 0: learning rule 'STDP' not supported on small. Supported: []"
        ]

    def test_lists_of_another_length_are_named(self) -> None:
        """One entry for each layer is expected."""
        r = compile_for_chip(
            [(3, 4), (4, 2)],
            [np.ones((4, 3))],
            neuron_types=["LIF"],
            target=_chip(),
            max_delays=[0],
            learning_rules=[],
        )
        assert r.violations == [
            "1 neuron types for 2 layers",
            "1 delays for 2 layers",
            "0 learning rules for 2 layers",
            "1 weight matrices for 2 layers",
        ]
        assert r.quantized_weights == []

    def test_a_matrix_the_wrong_way_round_is_named(self) -> None:
        """Weights stand as neurons by inputs."""
        r = compile_for_chip([(3, 4)], [np.ones((3, 4))], target=_chip())
        assert r.violations == [
            "Weights of layer 0 have the shape (3, 4), expected neurons by inputs, (4, 3)"
        ]

    def test_too_few_cores(self) -> None:
        """The cores are counted after the layers are packed."""
        r = compile_for_chip([(4, 41)], target=_chip())
        assert r.violations == [
            "Network has 41 neurons but small supports max 40 (4 cores x 10 neurons/core)",
            "Needs 5 cores but small has 4",
        ]
