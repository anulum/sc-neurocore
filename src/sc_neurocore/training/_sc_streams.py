# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bitstream sources of the stochastic-computing estimators

"""Sample the bitstreams of the stochastic-computing estimators.

Every product reads one pair of sources, one for the input and one for the weight. The
pair decides whether the product is right: two sources that move together multiply to
the wrong value, however long the streams are. Each generator therefore keeps its two
roles apart in its own way:

* ``bernoulli`` starts one pseudo-random generator per role;
* ``sobol`` and ``low_discrepancy`` read the two dimensions of one scrambled sequence;
* ``halton`` reads the radical inverse in base 2 for the input and in base 3 for the
  weight, the bases the SC-NIR export names;
* ``lfsr`` reads one shift register at two phases. Not every distance between two phases
  gives independent streams, see :func:`lfsr_phases_are_independent`. A cycle is one if
  the state is below the threshold, as in the generated hardware, so a stream of rate one
  misses one cycle of its period.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch

from sc_neurocore._native import core_engine_bridge

SCGenerator = Literal["bernoulli", "sobol", "halton", "lfsr", "low_discrepancy"]
SCRole = Literal["input", "weight"]

LFSR_TAP_MASKS: dict[str, int] = {
    "x^16+x^14+x^13+x^11+1": 0xB400,
    "x^32+x^22+x^2+x+1": 0x8020_0003,
}
"""Feedback taps of each supported polynomial; bit ``degree - 1`` selects ``x^degree``."""

PRODUCT_TOLERANCE = 2.0**-8
"""Largest error of a product over a full register period that two phases may cause."""

_HALTON_BASES: dict[SCRole, int] = {"input": 2, "weight": 3}
_TORCH_SEED_MASK = 0x7FFF_FFFF
_HALTON_OFFSET_MASK = 0xFFFF
_ROW_STRIDE = 7_919


def _lfsr_step(state: int, tap_mask: int) -> int:
    feedback = (state & tap_mask).bit_count() & 1
    return ((state << 1) & ((1 << tap_mask.bit_length()) - 1)) | feedback


def start_state(seed: int, generator: SCGenerator, polynomial: str | None) -> int:
    """Return the state a generator starts from when it is given a seed.

    Parameters
    ----------
    seed : int
        Seed as the caller wrote it.
    generator : SCGenerator
        Name of the generator.
    polynomial : str | None
        Feedback polynomial of an ``lfsr`` generator.

    Returns
    -------
    int
        The part of the seed the generator reads. A shift register never holds zero, so
        a seed that is zero in its width starts it at one.
    """
    if generator == "lfsr":
        width = LFSR_TAP_MASKS[str(polynomial)].bit_length()
        return (seed & ((1 << width) - 1)) or 1
    if generator == "halton":
        return seed & _HALTON_OFFSET_MASK
    return seed & _TORCH_SEED_MASK


@lru_cache(maxsize=2)
def _sixteen_bit_register(
    *, generated: bool = False
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Return the phase of each state and the phase distances that spoil a product."""
    tap_mask = LFSR_TAP_MASKS["x^16+x^14+x^13+x^11+1"]
    period = (1 << 16) - 1
    states = np.empty(period, dtype=np.int64)
    state = 1
    for step in range(period):
        states[step] = state
        state = _lfsr_step(state, tap_mask)
    if generated:
        bits = [((states >> bit) & 1) << (15 - bit) for bit in range(16)]
        states = np.bitwise_or.reduce(bits)
    phases = np.zeros(period + 1, dtype=np.int64)
    phases[states] = np.arange(period)
    levels = [
        (states < round(probability * period)).astype(np.float64)
        for probability in (0.05, 0.1, 0.25, 0.4, 0.5, 0.7, 0.9)
    ]
    spectra = [np.fft.rfft(level) for level in levels]
    error = np.zeros(period)
    for first, first_spectrum in zip(levels, spectra, strict=True):
        for second, second_spectrum in zip(levels, spectra, strict=True):
            products = np.fft.irfft(first_spectrum.conj() * second_spectrum, period) / period
            error = np.maximum(error, np.abs(products - first.mean() * second.mean()))
    return phases, error > PRODUCT_TOLERANCE


def lfsr_phases_are_independent(first: int, second: int, polynomial: str) -> bool:
    """Tell whether two states of one register start streams that multiply correctly.

    Two streams of one register are the same sequence, one of them delayed. A delay of a
    few steps leaves most of the state in place, and some long delays relate the leading
    bits of both states as well. For the 16-bit register the error of the product is
    known for every delay: it is computed once over the full period for thresholds from
    0.05 to 0.9, and a delay whose error passes :data:`PRODUCT_TOLERANCE` is refused.
    The period of the 32-bit register is too long for that; there the delays shorter
    than the register are refused, which are the ones that share state bits.

    Parameters
    ----------
    first : int
        State that the first stream starts from.
    second : int
        State that the second stream starts from.
    polynomial : str
        Feedback polynomial of the register.

    Returns
    -------
    bool
        ``True`` if the product of the two streams is right within the tolerance.
    """
    tap_mask = LFSR_TAP_MASKS[polynomial]
    width = tap_mask.bit_length()
    if width == 16:
        phases, dependent = _sixteen_bit_register()
        return not bool(dependent[(phases[second] - phases[first]) % dependent.size])
    ahead, behind = first, second
    for _ in range(width):
        if ahead == second or behind == first:
            return False
        ahead, behind = _lfsr_step(ahead, tap_mask), _lfsr_step(behind, tap_mask)
    return True


def generated_lfsr_seeds_are_independent(first: int, second: int) -> bool:
    """Tell whether two seeds of the generated register give streams that multiply correctly.

    The sixteen-bit register of the generated hardware shifts right, the one of the
    software shifts left. Both run through the same sequence of windows, the hardware
    with the bits of each state in reverse order. The threshold therefore weighs the bits
    the other way round, and other distances spoil a product than in the software.

    Parameters
    ----------
    first : int
        Seed of the first register, 16 bits and not zero.
    second : int
        Seed of the second register, 16 bits and not zero.

    Returns
    -------
    bool
        ``True`` if the product of the two streams is right within the tolerance.
    """
    phases, dependent = _sixteen_bit_register(generated=True)
    return not bool(dependent[(phases[second] - phases[first]) % dependent.size])


def paired_seeds(
    input_seed: int,
    weight_seed: int,
    generator: SCGenerator,
    polynomial: str | None,
    count: int,
) -> list[tuple[int, int]]:
    """Return the seeds of the input and weight sources of each product.

    Parameters
    ----------
    input_seed : int
        Seed of the input of the first product.
    weight_seed : int
        Seed of the weight of the first product.
    generator : SCGenerator
        Name of the generator.
    polynomial : str | None
        Feedback polynomial of an ``lfsr`` generator.
    count : int
        Number of products.

    Returns
    -------
    list[tuple[int, int]]
        One pair per product. The pairs follow each other at a fixed stride; with an
        ``lfsr`` generator a pair whose phases depend on each other is left out.
    """
    pairs: list[tuple[int, int]] = []
    offset = 0
    while len(pairs) < count:
        pair = (input_seed + offset, weight_seed + offset)
        offset += _ROW_STRIDE
        if generator != "lfsr" or lfsr_phases_are_independent(
            start_state(pair[0], generator, polynomial),
            start_state(pair[1], generator, polynomial),
            str(polynomial),
        ):
            pairs.append(pair)
    return pairs


def _lfsr_bits(probability: float, length: int, state: int, polynomial: str) -> torch.Tensor:
    tap_mask = LFSR_TAP_MASKS[polynomial]
    width = tap_mask.bit_length()
    threshold = round(probability * ((1 << width) - 1))
    if width == 16:
        native = core_engine_bridge.lfsr_encode_bits(
            seed=state, threshold=threshold, bit_length=length
        )
        return torch.as_tensor(native, dtype=torch.float32)
    bits: list[bool] = []
    for _ in range(length):
        bits.append(state < threshold)
        state = _lfsr_step(state, tap_mask)
    return torch.tensor(bits, dtype=torch.float32)


def _radical_inverses(first: int, length: int, base: int) -> torch.Tensor:
    index = np.arange(first, first + length, dtype=np.int64)
    inverse = np.zeros(length)
    scale = 1.0
    while index.any():
        scale /= base
        index, digit = np.divmod(index, base)
        inverse += digit * scale
    return torch.from_numpy(inverse)


def _source_points(length: int, state: int, generator: SCGenerator, role: SCRole) -> torch.Tensor:
    if generator == "bernoulli":
        source = torch.Generator(device="cpu").manual_seed(state)
        return torch.rand(length, generator=source, dtype=torch.float32)
    if generator == "halton":
        return _radical_inverses(state + 1, length, _HALTON_BASES[role])
    return torch.quasirandom.SobolEngine(1, scramble=True, seed=state).draw(length)[:, 0]


def sample_role(
    probability: float,
    length: int,
    seed: int,
    generator: SCGenerator,
    polynomial: str | None,
    role: SCRole,
) -> torch.Tensor:
    """Sample the bitstream of one value on its own.

    Parameters
    ----------
    probability : float
        Probability of a one.
    length : int
        Number of bits.
    seed : int
        Seed of the source.
    generator : SCGenerator
        Name of the generator.
    polynomial : str | None
        Feedback polynomial of an ``lfsr`` generator.
    role : SCRole
        One of "input", "weight".
        Operand the stream stands for.

    Returns
    -------
    torch.Tensor
        ``length`` zeros and ones of type ``float32`` on the CPU.
    """
    state = start_state(seed, generator, polynomial)
    if generator == "lfsr":
        return _lfsr_bits(probability, length, state, str(polynomial))
    return (_source_points(length, state, generator, role) < probability).to(torch.float32)


def sample_pair(
    input_probability: float,
    weight_probability: float,
    both_probability: float,
    length: int,
    seeds: tuple[int, int],
    generator: SCGenerator,
    polynomial: str | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample the two bitstreams of one product with a given joint probability.

    The input stream compares its source with the input probability. The weight stream
    compares its own source with the probability of a one *given the input bit*, so both
    streams keep their rates and are one together as often as asked.

    Parameters
    ----------
    input_probability : float
        Probability of a one in the stream of the input.
    weight_probability : float
        Probability of a one in the stream of the weight.
    both_probability : float
        Probability that both streams are one in the same cycle.
    length : int
        Number of bits.
    seeds : tuple[int, int]
        Seeds of the input and the weight source.
    generator : SCGenerator
        Name of the generator.
    polynomial : str | None
        Feedback polynomial of an ``lfsr`` generator.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Input and weight stream, zeros and ones of type ``float32`` on the CPU.
    """
    after_one = after_zero = weight_probability
    correlated = both_probability != input_probability * weight_probability
    if correlated and 0.0 < input_probability < 1.0:
        after_one = both_probability / input_probability
        after_zero = (weight_probability - both_probability) / (1.0 - input_probability)
    input_state, weight_state = (start_state(seed, generator, polynomial) for seed in seeds)
    if generator == "lfsr":
        register = str(polynomial)
        input_bits = _lfsr_bits(input_probability, length, input_state, register)
        weight_bits = _lfsr_bits(after_one, length, weight_state, register)
        if after_zero != after_one:
            otherwise = _lfsr_bits(after_zero, length, weight_state, register)
            weight_bits = torch.where(input_bits > 0.0, weight_bits, otherwise)
        return input_bits, weight_bits
    if generator in {"sobol", "low_discrepancy"}:
        joint = start_state(seeds[0] ^ (seeds[1] << 8), generator, polynomial)
        points = torch.quasirandom.SobolEngine(2, scramble=True, seed=joint).draw(length)
        input_points, weight_points = points[:, 0], points[:, 1]
    else:
        input_points = _source_points(length, input_state, generator, "input")
        weight_points = _source_points(length, weight_state, generator, "weight")
    input_ones = input_points < input_probability
    weight_ones = torch.where(input_ones, weight_points < after_one, weight_points < after_zero)
    return input_ones.to(torch.float32), weight_ones.to(torch.float32)
