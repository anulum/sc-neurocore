# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the bitstream sources of the stochastic-computing estimators

"""The sampled streams multiply to the right value with every source, seed and shape."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess
from typing import Any

import pytest

pytest.importorskip("torch")

import numpy as np
import numpy.typing as npt
import torch

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from sc_neurocore._native import core_engine_bridge
from sc_neurocore.hdl_gen import Lfsr16Emitter
from sc_neurocore.training._sc_streams import (
    PRODUCT_TOLERANCE,
    SCGenerator,
    SCRole,
    generated_lfsr_seeds_are_independent,
)
from sc_neurocore.training.sc_estimators import (
    DifferentiableSCConfig,
    SCEncoding,
    relaxed_sc_multiply,
    sample_sc_bitstreams,
    sampled_sc_multiply,
)

SIXTEEN = "x^16+x^14+x^13+x^11+1"
THIRTY_TWO = "x^32+x^22+x^2+x+1"
PERIOD = 2**16 - 1
ROW_STRIDE = 7_919

SOURCES = [
    pytest.param(
        DifferentiableSCConfig(16_384, generator="bernoulli", input_seed=31, weight_seed=47),
        0.05,
        id="bernoulli",
    ),
    pytest.param(DifferentiableSCConfig(4_096, generator="sobol"), 0.01, id="sobol"),
    pytest.param(
        DifferentiableSCConfig(4_096, generator="low_discrepancy"), 0.01, id="low_discrepancy"
    ),
    pytest.param(DifferentiableSCConfig(4_096, generator="halton"), 0.02, id="halton"),
    pytest.param(
        DifferentiableSCConfig(
            PERIOD, generator="lfsr", input_seed=101, weight_seed=211, lfsr_polynomial=SIXTEEN
        ),
        0.02,
        id="lfsr-16",
    ),
    pytest.param(
        DifferentiableSCConfig(
            PERIOD, generator="lfsr", input_seed=101, weight_seed=211, lfsr_polynomial=THIRTY_TWO
        ),
        0.04,
        id="lfsr-32",
    ),
]


def _register(state: int, degrees: tuple[int, ...]) -> int:
    """Advance a left-shifting register whose polynomial has terms of these degrees."""
    feedback = sum(state >> (degree - 1) & 1 for degree in degrees) % 2
    return (state << 1) % (1 << degrees[0]) + feedback


def _advance(state: int, steps: int, degrees: tuple[int, ...] = (16, 14, 13, 11)) -> int:
    """Advance a register by several steps."""
    for _ in range(steps):
        state = _register(state, degrees)
    return state


def _lfsr(
    input_seed: int, weight_seed: int, polynomial: str = SIXTEEN, length: int = PERIOD
) -> DifferentiableSCConfig:
    """Return a unipolar register configuration."""
    return DifferentiableSCConfig(
        length,
        encoding="unipolar",
        generator="lfsr",
        input_seed=input_seed,
        weight_seed=weight_seed,
        lfsr_polynomial=polynomial,
    )


@pytest.mark.parametrize("encoding", ["unipolar", "bipolar"])
@pytest.mark.parametrize("correlation", [0.0, 0.4, -0.4])
@pytest.mark.parametrize(("source", "tolerance"), SOURCES)
def test_the_sampled_product_approaches_the_relaxed_one(
    source: DifferentiableSCConfig, tolerance: float, correlation: float, encoding: SCEncoding
) -> None:
    """Every source gives the expected product and rates, with and without correlation."""
    config = replace(source, encoding=encoding, correlation=correlation)
    probabilities = torch.tensor([0.5, 0.25, 0.75, 0.9, 0.1])
    weights = torch.tensor([0.5, 0.5, 0.75, 0.3, 0.1])
    if encoding == "bipolar":
        probabilities, weights = probabilities * 2.0 - 1.0, weights * 2.0 - 1.0

    sampled = sampled_sc_multiply(probabilities, weights, config)

    relaxed = relaxed_sc_multiply(probabilities, weights, config).value
    assert torch.allclose(sampled.value, relaxed, rtol=0.0, atol=tolerance)
    assert torch.allclose(sampled.input_sample.decoded, probabilities, rtol=0.0, atol=tolerance)
    assert torch.allclose(sampled.weight_sample.decoded, weights, rtol=0.0, atol=tolerance)


@pytest.mark.parametrize("correlation", [-0.6, -0.2, 0.3, 0.7])
def test_the_streams_of_a_product_have_the_correlation_that_was_asked(correlation: float) -> None:
    """Within the reach of the two rates the measured Pearson correlation is the asked one."""
    config = DifferentiableSCConfig(8_192, encoding="unipolar", correlation=correlation)

    sampled = sampled_sc_multiply(torch.tensor([0.5, 0.45]), torch.tensor([0.5, 0.55]), config)

    for first, second in zip(sampled.input_sample.bits, sampled.weight_sample.bits, strict=True):
        measured = torch.corrcoef(torch.stack([first, second]))[0, 1]
        assert measured.item() == pytest.approx(correlation, abs=0.01)


@pytest.mark.parametrize(("source", "_tolerance"), SOURCES)
def test_a_correlation_out_of_reach_nests_or_separates_the_ones(
    source: DifferentiableSCConfig, _tolerance: float
) -> None:
    """At the limits the rarer ones lie inside the others, or the two never meet."""
    config = replace(source, encoding="unipolar", bitstream_length=4_096)
    values, weights = torch.tensor([0.8]), torch.tensor([0.15])

    together = sampled_sc_multiply(values, weights, replace(config, correlation=1.0))
    apart = sampled_sc_multiply(values, weights, replace(config, correlation=-1.0))

    assert torch.equal(together.product_bits, together.weight_sample.bits)
    assert together.weight_sample.bits.sum() > 0
    assert apart.product_bits.sum() == 0
    assert apart.weight_sample.bits.sum() > 0


@pytest.mark.parametrize(("source", "_tolerance"), SOURCES)
def test_products_of_broadcast_operands_equal_those_of_expanded_ones(
    source: DifferentiableSCConfig, _tolerance: float
) -> None:
    """Shapes that broadcast give one pair of streams for each product."""
    config = replace(source, encoding="unipolar", bitstream_length=512, correlation=0.25)
    values = torch.tensor([[0.2], [0.6], [0.9]])
    weights = torch.tensor([0.1, 0.5, 0.7, 1.0])

    broadcast = sampled_sc_multiply(values, weights, config)
    expanded = sampled_sc_multiply(values.expand(3, 4), weights.expand(3, 4), config)

    assert broadcast.value.shape == (3, 4)
    assert broadcast.input_sample.bits.shape == broadcast.weight_sample.bits.shape == (3, 4, 512)
    assert torch.equal(broadcast.product_bits, expanded.product_bits)


@settings(max_examples=60, deadline=None)
@given(
    first=st.floats(0.0, 1.0),
    second=st.floats(0.0, 1.0),
    input_seed=st.integers(-(2**40), 2**40),
    step=st.integers(1, 2**20),
)
def test_halton_products_hold_for_any_rates_and_seeds(
    first: float, second: float, input_seed: int, step: int
) -> None:
    """Two prime bases stay jointly uniform wherever the two roles begin."""
    config = DifferentiableSCConfig(
        4_096,
        encoding="unipolar",
        generator="halton",
        input_seed=input_seed,
        weight_seed=input_seed + step,
    )

    sampled = sampled_sc_multiply(torch.tensor([first]), torch.tensor([second]), config)

    assert sampled.value.item() == pytest.approx(first * second, abs=0.02)


@pytest.mark.parametrize(("role", "base", "seed"), [("input", 2, 7), ("weight", 3, 65_536 + 12)])
def test_halton_streams_compare_the_radical_inverse_of_their_role(
    role: SCRole, base: int, seed: int
) -> None:
    """The input reads base 2 and the weight base 3, as the SC-NIR export names them."""
    config = DifferentiableSCConfig(
        300, encoding="unipolar", generator="halton", input_seed=7, weight_seed=65_536 + 12
    )
    expected = []
    for index in range(seed % 65_536 + 1, seed % 65_536 + 301):
        inverse, scale = Fraction(0), Fraction(1)
        while index:
            index, digit = divmod(index, base)
            scale /= base
            inverse += digit * scale
        expected.append(float(inverse < Fraction(3, 8)))

    sample = sample_sc_bitstreams(torch.tensor([0.375]), config, role=role)

    assert sample.bits[0].tolist() == expected


@pytest.mark.parametrize(
    ("polynomial", "degrees", "seed"),
    [(SIXTEEN, (16, 14, 13, 11), 0xACE1), (THIRTY_TWO, (32, 22, 2, 1), 0xACE1_BEEF)],
)
def test_register_streams_compare_the_states_of_their_polynomial(
    polynomial: str, degrees: tuple[int, ...], seed: int
) -> None:
    """Each polynomial runs the register of its own width."""
    config = _lfsr(seed, seed + 5, polynomial, length=400)
    threshold = round(0.3 * (2 ** degrees[0] - 1))
    states = [seed]
    while len(states) < 400:
        states.append(_register(states[-1], degrees))

    sample = sample_sc_bitstreams(torch.tensor([0.3], dtype=torch.float64), config, role="input")

    assert sample.bits[0].tolist() == [float(state < threshold) for state in states]


REGISTERS = [
    pytest.param(SIXTEEN, (16, 14, 13, 11), id="16-bit"),
    pytest.param(THIRTY_TWO, (32, 22, 2, 1), id="32-bit"),
]


@pytest.mark.parametrize(("polynomial", "degrees"), REGISTERS)
def test_a_state_at_the_threshold_does_not_fire(polynomial: str, degrees: tuple[int, ...]) -> None:
    """The comparison is strict, as in the generated hardware."""
    seed, step = 0xACE1, 9
    state = _advance(seed, step, degrees)
    config = _lfsr(seed, seed + 5, polynomial, length=step + 1)

    fired = [
        sample_sc_bitstreams(
            torch.tensor([threshold / (2 ** degrees[0] - 1)], dtype=torch.float64),
            config,
            role="input",
        ).bits[0, step]
        for threshold in (state, state + 1)
    ]

    assert fired == [0.0, 1.0]


@pytest.mark.parametrize(("polynomial", "degrees"), REGISTERS)
def test_a_register_seed_of_zero_starts_at_one(polynomial: str, degrees: tuple[int, ...]) -> None:
    """A register that held zero would stay there, so zero stands for one."""
    values = torch.tensor([1e-3], dtype=torch.float64)

    zero, above, one = (
        sample_sc_bitstreams(values, _lfsr(seed, 90_001, polynomial, length=64), role="input").bits
        for seed in (0, 2 ** degrees[0], 1)
    )

    assert torch.equal(zero, one)
    assert torch.equal(above, one)
    assert 0.0 < one.mean() < 1.0


def test_sixteen_bit_streams_are_those_of_the_core_engine() -> None:
    """Every value gets the encoder's own bits, the seed moved on by the row stride."""
    config = _lfsr(0xACE1, 0xBEEF, length=192)

    sample = sample_sc_bitstreams(torch.tensor([0.25, 0.75]), config, role="input")

    for row, (seed, rate) in enumerate([(0xACE1, 0.25), ((0xACE1 + ROW_STRIDE) & 0xFFFF, 0.75)]):
        encoded = core_engine_bridge.lfsr_encode_bits(
            seed=seed, threshold=round(rate * 0xFFFF), bit_length=192
        )
        assert sample.bits[row].tolist() == encoded.tolist()


@pytest.mark.parametrize(
    ("input_seed", "weight_seed"),
    [
        pytest.param(0, 1, id="zero-starts-at-one"),
        pytest.param(5, 65_536 + 5, id="equal-in-sixteen-bits"),
        pytest.param(1, 2, id="one-step-ahead"),
        pytest.param(_advance(9, 3), 9, id="three-steps-behind"),
        pytest.param(77, _advance(77, 4_054), id="related-after-4054-steps"),
        pytest.param(77, _advance(77, 21_486), id="related-after-21486-steps"),
    ],
)
def test_register_seeds_whose_streams_depend_on_each_other_are_refused(
    input_seed: int, weight_seed: int
) -> None:
    """Two phases of one register that spoil a product are no pair of sources."""
    with pytest.raises(ValueError, match="streams depend on each other"):
        _lfsr(input_seed, weight_seed)


@pytest.mark.parametrize("steps", [0, 1, 31])
@pytest.mark.parametrize("ahead", [True, False])
def test_near_phases_of_the_long_register_are_refused(steps: int, ahead: bool) -> None:
    """Delays shorter than the 32-bit register share state bits, in either direction."""
    first = 0x1234_5678
    second = _advance(first, steps, (32, 22, 2, 1)) + (2**32 if steps == 0 else 0)
    pair = (first, second) if ahead else (second, first)

    with pytest.raises(ValueError, match="streams depend on each other"):
        _lfsr(*pair, THIRTY_TWO)

    apart = _advance(first, 32, (32, 22, 2, 1))
    assert _lfsr(first, apart, THIRTY_TWO).weight_seed == apart


@settings(max_examples=12, deadline=None)
@given(
    input_seed=st.integers(0, 2**20),
    weight_seed=st.integers(0, 2**20),
    first=st.floats(0.05, 0.95),
    second=st.floats(0.05, 0.95),
)
def test_every_accepted_pair_of_register_seeds_multiplies_correctly(
    input_seed: int, weight_seed: int, first: float, second: float
) -> None:
    """Over a full period the product of an accepted pair is right within a hundredth."""
    try:
        config = _lfsr(input_seed, weight_seed)
    except ValueError:
        assume(False)

    sampled = sampled_sc_multiply(torch.tensor([first]), torch.tensor([second]), config)

    assert sampled.value.item() == pytest.approx(first * second, abs=0.01)


def test_a_later_product_skips_seeds_whose_phases_depend_on_each_other() -> None:
    """The stride can meet a bad pair; that product takes the next good one."""
    input_seed = 1
    weight_seed = _advance(input_seed + ROW_STRIDE, 1) - ROW_STRIDE
    config = _lfsr(input_seed, weight_seed)
    with pytest.raises(ValueError, match="streams depend on each other"):
        _lfsr(input_seed + ROW_STRIDE, weight_seed + ROW_STRIDE)

    sampled = sampled_sc_multiply(torch.full((3,), 0.1), torch.full((3,), 0.1), config)
    alone = sample_sc_bitstreams(torch.full((3,), 0.1), config, role="weight")

    assert torch.allclose(sampled.value, torch.full((3,), 0.01), rtol=0.0, atol=0.004)
    assert torch.equal(alone.bits, sampled.weight_sample.bits)
    assert not torch.equal(alone.bits[1], alone.bits[2])


@pytest.mark.parametrize("generator", ["bernoulli", "sobol", "low_discrepancy"])
def test_seeds_that_start_a_generator_in_one_state_are_refused(generator: SCGenerator) -> None:
    """Seeds that differ only above the bits the generator reads are the same seed."""
    with pytest.raises(ValueError, match="same state"):
        DifferentiableSCConfig(64, generator=generator, input_seed=3, weight_seed=2**31 + 3)


@pytest.mark.parametrize(("source", "tolerance"), SOURCES)
def test_streams_of_one_operand_are_reproducible_and_keep_the_rates(
    source: DifferentiableSCConfig, tolerance: float
) -> None:
    """One operand sampled twice gives the same bits, and the two roles differ."""
    config = replace(source, encoding="unipolar")
    values = torch.tensor([[0.25, 0.5], [0.75, 0.6]])

    first = sample_sc_bitstreams(values, config, role="input")
    second = sample_sc_bitstreams(values, config, role="input")
    weight = sample_sc_bitstreams(values, config, role="weight")

    assert torch.equal(first.bits, second.bits)
    assert not torch.equal(first.bits, weight.bits)
    assert first.bits.shape == (2, 2, config.bitstream_length)
    assert set(torch.unique(first.bits).tolist()) == {0.0, 1.0}
    assert torch.allclose(first.decoded, values, rtol=0.0, atol=tolerance)
    assert torch.allclose(weight.decoded, values, rtol=0.0, atol=tolerance)
    assert (first.role, weight.role) == ("input", "weight")


@pytest.mark.parametrize("seed", ["input_seed", "weight_seed"])
@pytest.mark.parametrize(("source", "_tolerance"), SOURCES)
def test_either_seed_gives_other_streams(
    source: DifferentiableSCConfig, _tolerance: float, seed: str
) -> None:
    """Both seeds choose the streams of a product."""
    config = replace(source, encoding="unipolar", bitstream_length=1_024)
    values = torch.tensor([0.5, 0.3])

    first = sampled_sc_multiply(values, values, config)
    changed: dict[str, Any] = {seed: 5_003}
    other = sampled_sc_multiply(values, values, replace(config, **changed))

    assert not torch.equal(first.product_bits, other.product_bits)


@pytest.mark.parametrize(("source", "_tolerance"), SOURCES)
def test_a_rate_of_zero_never_fires(source: DifferentiableSCConfig, _tolerance: float) -> None:
    """Its product stays zero under a correlation, and the other stream keeps its rate."""
    config = replace(source, encoding="unipolar", bitstream_length=1_024, correlation=0.5)

    sampled = sampled_sc_multiply(torch.tensor([0.0, 0.4]), torch.tensor([0.4, 0.0]), config)

    assert sampled.input_sample.bits[0].sum() == 0
    assert sampled.weight_sample.bits[1].sum() == 0
    assert sampled.weight_sample.decoded[0].item() == pytest.approx(0.4, abs=0.05)
    assert sampled.value.tolist() == [0.0, 0.0]


@pytest.fixture(scope="module")
def generated_states(tmp_path_factory: pytest.TempPathFactory) -> npt.NDArray[np.int64]:
    """Run the generated register for one period and return its states."""
    if shutil.which("iverilog") is None or shutil.which("vvp") is None:
        pytest.skip("Icarus Verilog runs the generated register")
    directory = tmp_path_factory.mktemp("register")
    bench = [
        Lfsr16Emitter(module_name="register", seed=1).generate(),
        "module bench;",
        "  reg clk = 0, rst_n = 0; wire bit_out; wire [15:0] state;",
        "  register dut (.clk(clk), .rst_n(rst_n), .threshold(16'd0), .bit_out(bit_out),",
        "    .state(state));",
        "  always #1 clk = ~clk;",
        "  initial begin",
        "    @(negedge clk); rst_n = 1;",
        f'    repeat ({PERIOD}) begin $display("%0d", state); @(negedge clk); end',
        "    $finish(0);",
        "  end",
        "endmodule",
    ]
    (directory / "bench.sv").write_bytes("\n".join([*bench, ""]).encode())
    program = Path(directory, "bench.vvp")
    build = ["iverilog", "-g2012", "-s", "bench", "-o", str(program), str(directory / "bench.sv")]
    subprocess.run(build, check=True, capture_output=True)
    run = subprocess.run(["vvp", str(program)], check=True, capture_output=True, text=True)
    return np.array(run.stdout.split(), dtype=np.int64)


@pytest.mark.parametrize(
    ("weight_seed", "independent"),
    [(1, True), (211, True), (40_000, True), (592, False), (1_185, False), (64_145, False)],
)
def test_generated_seeds_are_judged_by_the_products_of_the_hardware(
    generated_states: npt.NDArray[np.int64], weight_seed: int, independent: bool
) -> None:
    """The software accepts each pair; only the simulated register shows which one fails."""
    seed = 0xACE1
    _lfsr(seed, weight_seed, SIXTEEN)
    assert len(set(generated_states.tolist())) == PERIOD
    first, second = (
        np.roll(generated_states, -int(np.flatnonzero(generated_states == start)[0]))
        for start in (seed, weight_seed)
    )
    rates = (0.05, 0.1, 0.25, 0.4, 0.5, 0.7, 0.9)

    error = max(
        abs(float(np.mean((first < p * 2**16) & (second < q * 2**16))) - p * q)
        for p in rates
        for q in rates
    )

    assert (error <= PRODUCT_TOLERANCE) is independent
    assert generated_lfsr_seeds_are_independent(seed, weight_seed) is independent
