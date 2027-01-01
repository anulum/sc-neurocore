# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of what a generated UVM bench sends

"""Read the limits out of the generated text and hold them against every possible word."""

from __future__ import annotations

import re
from itertools import groupby, product
from typing import Any

import pytest

from sc_neurocore.uvm_gen import RTLModule, StimulusConfig, UVMGenerator

WORDS = RTLModule.from_verilog_source(
    "module words(input wire clk, input wire rst_n, input wire go, input wire [5:0] a,"
    " input wire [3:0] m [0:2], output reg [5:0] y); endmodule"
)


def _accepted(text: str, width: int) -> set[str]:
    """Return the words that the generated constraints of the input ``a`` allow."""
    counts = re.search(r"\$countones\(a\) inside \{\[(\d+):(\d+)\]\};", text)
    assert counts is not None
    low, high = map(int, counts.groups())
    refused = [
        (int(last), int(first), bit)
        for last, first, bit in re.findall(r"a\[(\d+):(\d+)\] != '([01]);", text)
    ]
    accepted = set()
    for bits in product("01", repeat=width):
        word = "".join(bits)
        # Bit 0 is the last character of the written word
        windows = (
            word[::-1][first : last + 1] == bit * (last - first + 1) for last, first, bit in refused
        )
        if low <= word.count("1") <= high and not any(windows):
            accepted.add(word)
    return accepted


@pytest.mark.parametrize(
    ("density", "ones", "zeros"),
    [((0.0, 1.0), 2, 3), ((0.0, 1.0), 1, 1), ((0.3, 0.7), 32, 2), ((0.5, 1.0), 6, 1)],
)
def test_a_random_word_keeps_its_density_and_its_longest_runs(
    density: tuple[float, float], ones: int, zeros: int
) -> None:
    """The constraints allow the words inside all three limits, and no other."""
    stimulus = StimulusConfig(
        bitstream_density_range=density, max_consecutive_ones=ones, max_consecutive_zeros=zeros
    )
    text = UVMGenerator(stimulus=stimulus).generate(WORDS).transaction_sv
    longest = {"1": ones, "0": zeros}
    expected = {
        word
        for word in map("".join, product("01", repeat=6))
        if density[0] <= word.count("1") / 6 <= density[1]
        and all(len(list(run)) <= longest[bit] for bit, run in groupby(word))
    }
    assert expected
    assert _accepted(text, 6) == expected


def test_a_word_too_short_for_the_range_takes_the_nearest_number_of_ones() -> None:
    """Two bits cannot hold 30 to 40 percent of ones, so the word has one of them."""
    short = RTLModule.from_verilog_source(
        "module short(input wire clk, input wire [1:0] a); endmodule"
    )
    stimulus = StimulusConfig(bitstream_density_range=(0.3, 0.4))
    assert _accepted(UVMGenerator(stimulus=stimulus).generate(short).transaction_sv, 2) == {
        "01",
        "10",
    }


def test_limits_that_no_word_can_meet_are_refused() -> None:
    """Five ones of six bits leave one zero, and that parts them into runs of two or more."""
    stimulus = StimulusConfig(bitstream_density_range=(0.8, 0.9), max_consecutive_ones=2)
    with pytest.raises(ValueError, match="no word of 6 bits has 5 to 5 ones"):
        UVMGenerator(stimulus=stimulus).generate(WORDS)


def test_the_shift_register_starts_in_its_range_and_fills_every_input() -> None:
    """Each input bit is the next bit of the register, whose start value is drawn."""
    text = (
        UVMGenerator(stimulus=StimulusConfig(lfsr_seed_range=(7, 900))).generate(WORDS).sequence_sv
    )
    body = text[text.index("class words_lfsr_seq") :]
    assert "constraint c_seed { seed inside {[16'd7:16'd900]}; }" in body
    assert "lfsr = seed;" in body
    assert "txn.go = next_bit();" in body
    assert "for (int b = 0; b < 6; b++) txn.a[b] = next_bit();" in body
    assert re.search(
        r"foreach \(txn\.m\[i\]\)\n\s+for \(int b = 0; b < 4; b\+\+\) txn\.m\[i\]\[b\]", body
    )


def test_the_shift_register_visits_every_state_but_zero() -> None:
    """The feedback in the text has the longest period, so every start value is as good."""
    text = UVMGenerator().generate(WORDS).sequence_sv
    feedback = re.search(r"lfsr = \{lfsr\[14:0\], (.*)\};", text)
    assert feedback is not None
    taps = [int(tap) for tap in re.findall(r"lfsr\[(\d+)\]", feedback[1])]
    state, seen = 1, 0
    while not seen or state != 1:
        state = (state << 1 | sum(state >> tap for tap in taps) & 1) & 0xFFFF
        seen += 1
    assert seen == 65535


def test_the_corner_cases_send_zeros_and_then_ones() -> None:
    """Two transactions carry one level each to every input."""
    text = UVMGenerator().generate(WORDS).sequence_sv
    body = text[text.index("class words_corner_seq") : text.index("class words_lfsr_seq")]
    assert "bit level = 0;" in body
    assert "repeat (2) begin" in body
    assert "level = !level;" in body
    for line in ("txn.go = {1{level}};", "txn.a = {6{level}};", "txn.m = '{default: {4{level}}};"):
        assert line in body


def test_without_corner_cases_nothing_names_them() -> None:
    """Neither the sequence, its test nor the list of tests is generated."""
    bench = UVMGenerator(stimulus=StimulusConfig(enable_corner_cases=False)).generate(WORDS)
    assert not [name for name, text in bench.to_dict().items() if "corner" in text]


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"num_transactions": 0}, "num_transactions"),
        ({"bitstream_density_range": (0.9, 0.1)}, "bitstream_density_range"),
        ({"bitstream_density_range": (0.1, 1.5)}, "bitstream_density_range"),
        ({"lfsr_seed_range": (0, 5)}, "lfsr_seed_range"),
        ({"lfsr_seed_range": (1, 65536)}, "lfsr_seed_range"),
        ({"max_consecutive_ones": 0}, "max_consecutive_ones"),
        ({"max_consecutive_zeros": 0}, "max_consecutive_zeros"),
    ],
)
def test_a_value_without_a_stimulus_is_refused(values: dict[str, Any], message: str) -> None:
    """The refusal names the input, when it is made and when it is changed afterwards."""
    with pytest.raises(ValueError, match=message):
        StimulusConfig(**values)
    changed = StimulusConfig()
    for name, value in values.items():
        setattr(changed, name, value)
    with pytest.raises(ValueError, match=message):
        UVMGenerator(stimulus=changed).generate(WORDS)
