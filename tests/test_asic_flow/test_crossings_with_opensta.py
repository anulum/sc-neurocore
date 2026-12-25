# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Crossings between clocks, judged in OpenSTA
"""Small netlists with one crossing each, safe and unsafe, and what the check refuses."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    CDCCheckGenerator,
    DesignParams,
    PDKConfig,
    SignoffCheckResult,
)
from tests.test_asic_flow.cell_library import timed_library
from tools.host_limits import time_limit

pytestmark = pytest.mark.skipif(not shutil.which("sta"), reason="OpenSTA is not installed")

REPORT = "cdc_trial.txt"
LEFT_OUT = "left_out the clock of each input, copies of a bit that come over a third clock"


def _register(name: str, data: str, clock: str = "clk_b", reset: str = "rst_n") -> str:
    """Return a register whose output net has its name."""
    return f"dfrtp_1 r_{name} (.CLK({clock}), .D({data}), .RESET_B({reset}), .Q({name}));"


def _gate(name: str, first: str, second: str) -> str:
    """Return a gate whose output net has its name."""
    return f"and2_1 g_{name} (.A({first}), .B({second}), .X({name}));"


def _latch(
    name: str, data: str, *, open_while: str, clock: str = "clk_b", reset: str = "rst_n"
) -> str:
    """Return a latch that is open while its clock is high or low."""
    kind, gate = {"high": ("dlrtp_1", "GATE"), "low": ("dlrtn_1", "GATE_N")}[open_while]
    return f"{kind} r_{name} (.{gate}({clock}), .D({data}), .RESET_B({reset}), .Q({name}));"


def _switch(enable: str) -> str:
    """Return a cell that lets the second clock through to ``gated`` while it is enabled."""
    return f"dlclkp_1 g (.CLK(clk_b), .GATE({enable}), .GCLK(gated));"


#: A register of the first clock, and two that follow it in the second clock.
SOURCE = _register("source", "a", "clk_a")
OTHER = _register("other", "a", "clk_a")
FIRST = _register("first", "source")
SECOND = _register("second", "first")
PAIR = [SOURCE, FIRST, SECOND]
TIE = "conb_1 tie (.LO(low));"


def _run(
    folder: Path,
    cells: Sequence[str],
    clocks: Sequence[str] | None = ("clk_a", "clk_b"),
    *,
    gray_coded: Sequence[str] = (),
    held: Sequence[str] = (),
    independent: Sequence[str] = (),
) -> subprocess.CompletedProcess[str]:
    """Check a netlist of these cells beside the result of an older run."""
    ports = "clk_a, clk_b, clk_c, rst_n, a, b"
    netlist = [f"module trial ({ports}, q);", f"input {ports};", "output q;", *cells, "endmodule"]
    (folder / "synth_trial.v").write_text("\n".join(netlist) + "\n", encoding="utf-8")
    (folder / "timed.lib").write_text(timed_library(), encoding="utf-8")
    (folder / REPORT).write_text("registers 3\ncrossings 0\n", encoding="utf-8")
    script = CDCCheckGenerator.generate(
        DesignParams(top_module="trial", clock_name="clk_a"),
        None if clocks is None else list(clocks),
        PDKConfig(liberty_file=str(folder / "timed.lib")),
        gray_coded=gray_coded,
        held=held,
        independent=independent,
    )
    (folder / "cdc.tcl").write_text(script, encoding="utf-8")
    return subprocess.run(
        ["sta", "-exit", "cdc.tcl"],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=time_limit(300),
    )


def _judged(
    folder: Path, done: subprocess.CompletedProcess[str]
) -> tuple[SignoffCheckResult, list[str]]:
    """Return the verdict on the report and its lines behind the numbers."""
    report = (folder / REPORT).read_text(encoding="utf-8")
    verdict = CDCCheckGenerator.evaluate_report(report)
    assert done.returncode == (0 if verdict.passed else 1), done.stdout + done.stderr
    lines = report.splitlines()
    assert lines[-1] == LEFT_OUT
    return verdict, lines[6:-1]


def _refused(folder: Path, done: subprocess.CompletedProcess[str], reason: str) -> None:
    """Expect an error that gives the reason, and no result, not even an older one."""
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"error: {reason}" in done.stdout + done.stderr
    assert not (folder / REPORT).exists()


@pytest.mark.parametrize(
    "between",
    [
        [_register("first", "source")],
        ["buf_1 b0 (.A(source), .X(n0));", "inv_1 i0 (.A(n0), .X(n1));", _register("first", "n1")],
    ],
    ids=["wire", "buffer and inverter"],
)
def test_two_registers_make_a_crossing_safe(tmp_path: Path, between: list[str]) -> None:
    """Buffers and inverters pass a signal on without a glitch."""
    done = _run(tmp_path, [SOURCE, *between, SECOND])
    verdict, lines = _judged(tmp_path, done)
    assert verdict == SignoffCheckResult(
        "CDC",
        True,
        "registers=3 crossings=1 synchronised=1 held=0 unsafe=0 converging=0",
        0.0,
    )
    assert lines == []


NO_SECOND = "no second register follows it"
MANY = "more than one signal feeds it"


@pytest.mark.parametrize(
    ("cells", "source", "fault"),
    [
        ([SOURCE, FIRST, "buf_1 o (.A(first), .X(q));"], "source", NO_SECOND),
        ([*PAIR, _register("third", "first")], "source", NO_SECOND),
        ([*PAIR, "buf_1 o (.A(first), .X(q));"], "source", NO_SECOND),
        ([SOURCE, FIRST, _gate("n", "first", "a"), _register("second", "n")], "source", NO_SECOND),
        ([SOURCE, FIRST, _register("second", "low", reset="first"), TIE], "source", NO_SECOND),
        ([SOURCE, _gate("n", "source", "source"), _register("first", "n"), SECOND], "source",
         "logic lies before it"),
        ([SOURCE, _gate("n", "source", "b"), _register("first", "n"), SECOND], "source", MANY),
        ([SOURCE, _gate("n", "source", "second"), _register("first", "n"), SECOND], "source", MANY),
        ([SOURCE, OTHER, _gate("n", "source", "other"), _register("first", "n"), SECOND],
         "other,source", MANY),
    ],
    ids=[
        "one register",
        "two readers",
        "a reader outside",
        "logic behind it",
        "it clears a register",
        "a gate",
        "an input besides",
        "the same clock besides",
        "two sources",
    ],
)  # fmt: skip
def test_a_crossing_without_a_synchroniser_is_found(
    tmp_path: Path, cells: list[str], source: str, fault: str
) -> None:
    """The report names the register, where its signal comes from, and what is wrong."""
    verdict, lines = _judged(tmp_path, _run(tmp_path, cells))
    assert (verdict.passed, verdict.metric) == (False, 1.0)
    assert lines == [f"fault first from {source}: {fault}"]


def test_the_second_register_needs_the_same_clock(tmp_path: Path) -> None:
    """A signal that goes back at once crosses twice, and neither time safely."""
    cells = [SOURCE, FIRST, _register("second", "first", "clk_a")]
    verdict, lines = _judged(tmp_path, _run(tmp_path, cells))
    assert verdict.metric == 2.0
    assert sorted(lines) == [
        f"fault first from source: {NO_SECOND}",
        f"fault second from first: {NO_SECOND}",
    ]


def test_a_register_without_a_net_is_named_by_its_cell(tmp_path: Path) -> None:
    """The report has to say which register it means."""
    cells = [SOURCE, "dfrtp_1 r_first (.CLK(clk_b), .D(source), .RESET_B(rst_n));"]
    _, lines = _judged(tmp_path, _run(tmp_path, cells))
    assert lines == [f"fault r_first from source: {NO_SECOND}"]


@pytest.mark.parametrize(
    "cell",
    [_gate("open", "second", "b"), "diode_1 d (.DIODE(first));"],
    ids=["a gate that drives nothing", "an antenna diode"],
)
def test_a_cell_that_passes_nothing_on_is_no_reader(tmp_path: Path, cell: str) -> None:
    """The signal goes no further there."""
    verdict, lines = _judged(tmp_path, _run(tmp_path, [*PAIR, cell]))
    assert verdict.passed, verdict.details
    assert lines == []


class TestLatches:
    """A latch passes on what it reads until it closes."""

    OPEN = "it is a latch that can be open when the next register takes its value"

    def test_a_first_latch_may_close_half_a_cycle_before_the_register(self, tmp_path: Path) -> None:
        """Its value has that time to settle."""
        cells = [SOURCE, _latch("first", "source", open_while="high"), SECOND]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells))
        assert verdict.passed, verdict.details
        assert lines == []

    @pytest.mark.parametrize(
        ("pair", "fault"),
        [
            (
                [_latch("first", "source", open_while="low"), SECOND],
                OPEN,
            ),
            (
                [
                    _latch("first", "source", open_while="high"),
                    _gate("gated", "clk_b", "b"),
                    _register("second", "first", "gated"),
                ],
                OPEN,
            ),
            (
                [
                    _gate("gated", "clk_b", "b"),
                    _latch("first", "source", open_while="high", clock="gated"),
                    SECOND,
                ],
                OPEN,
            ),
            (
                [
                    FIRST,
                    _gate("gated", "clk_b", "b"),
                    _latch("second", "first", open_while="high", clock="gated"),
                ],
                "a latch follows it",
            ),
            ([FIRST, _latch("second", "first", open_while="high")], "a latch follows it"),
            ([FIRST, _latch("second", "first", open_while="low")], "a latch follows it"),
        ],
        ids=[
            "it closes with the register",
            "a gate may invert the clock of the register",
            "a gate may invert the clock of the latch",
            "second with a gate before its clock",
            "second and open at once",
            "second and open later",
        ],
    )
    def test_a_latch_that_settles_nothing_is_found(
        self, tmp_path: Path, pair: list[str], fault: str
    ) -> None:
        """Behind such a pair a hesitating value goes on into the design."""
        verdict, lines = _judged(tmp_path, _run(tmp_path, [SOURCE, *pair]))
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert lines == [f"fault first from source: {fault}"]

    @pytest.mark.parametrize(("open_while", "passed"), [("high", True), ("low", False)])
    def test_the_first_place_of_a_reset_chain(
        self, tmp_path: Path, open_while: str, passed: bool
    ) -> None:
        """The same holds for the end of a reset."""
        cells = [
            SOURCE,
            TIE,
            _latch("s0", "low", open_while=open_while, reset="source"),
            _register("s1", "s0", reset="source"),
        ]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells))
        assert verdict.passed is passed, verdict.details
        assert lines == (
            [] if passed else [f"fault {s} from source: {CLEARED}" for s in ("s0", "s1")]
        )


class TestLatchesAsSources:
    """An open latch passes on a glitch, and the other clock would sample it."""

    GATE = [SOURCE, OTHER, _gate("n", "source", "other")]
    GLITCH = "its source is a latch that can pass on a glitch"

    @staticmethod
    def _kept(data: str, name: str = "kept", **pins: str) -> str:
        """Return a latch of the first clock."""
        return _latch(name, data, clock="clk_a", **{"open_while": "high", **pins})

    @pytest.mark.parametrize(
        "cells",
        [
            [*GATE, _kept("n")],
            [*GATE, _kept("n", open_while="low")],
            [_gate("n", "a", "b"), _kept("n")],
            [SOURCE, _gate("n", "source", "source"), _kept("n")],
            [*GATE, _kept("n", "before"), _kept("before")],
            [*GATE, _kept("source", reset="n")],
            [
                *GATE,
                _gate("gated", "clk_a", "other"),
                _latch("kept", "n", open_while="high", clock="gated"),
            ],
        ],
        ids=[
            "a gate before it",
            "a gate before one that opens later",
            "a gate between inputs of the design",
            "a gate with one source",
            "a gate before the latch before it",
            "a gate before its reset",
            "a gate before one with a switched clock",
        ],
    )
    def test_a_gate_before_the_latch_is_found(self, tmp_path: Path, cells: list[str]) -> None:
        """A value may arrive after the latch has opened, in either half of the cycle."""
        cells = [*cells, _register("first", "kept"), SECOND]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells))
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert lines == [f"fault first from kept: {self.GLITCH}"]

    @pytest.mark.parametrize(
        "cells",
        [
            [SOURCE, _kept("source")],
            [_kept("a")],
            [SOURCE, "inv_1 i (.A(source), .X(n));", _kept("n")],
            [*GATE, _register("whole", "n", "clk_a"), _kept("whole")],
            [_kept("kept", "before"), _kept("before", open_while="low")],
            [
                *GATE,
                _kept("n", "enable", open_while="low"),
                _gate("gated", "clk_a", "enable"),
                _latch("kept", "source", open_while="high", clock="gated"),
            ],
        ],
        ids=[
            "a register",
            "an input of the design",
            "an inverter",
            "a register behind the gate",
            "two latches in a ring",
            "a latch whose clock is switched by a latch behind a gate",
        ],
    )
    def test_a_latch_that_reads_one_signal_is_a_source(
        self, tmp_path: Path, cells: list[str]
    ) -> None:
        """One change before the latch is one change behind it."""
        cells = [*cells, _register("first", "kept"), SECOND]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells))
        assert verdict.passed, verdict.details
        assert "crossings=1 synchronised=1" in verdict.details
        assert lines == []

    def test_the_same_holds_for_the_source_of_a_reset(self, tmp_path: Path) -> None:
        """A glitch would clear the registers in the middle of their work."""
        chain = [_register("s0", "low", reset="kept"), _register("s1", "s0", reset="kept")]
        cells = [*self.GATE, self._kept("n"), TIE, *chain]
        _, lines = _judged(tmp_path, _run(tmp_path, cells))
        assert lines == [f"fault {name} from kept: {self.GLITCH}" for name in ("s0", "s1")]
        _, lines = _judged(tmp_path, _run(tmp_path, [SOURCE, self._kept("source"), TIE, *chain]))
        assert lines == []


class TestSignalsThatMeet:
    """Two bits that cross on their own may arrive in different cycles."""

    BITS = [
        *(_register(name, "a", "clk_a") for name in ("low_bit", "high_bit")),
        *(_register(f"{name}_1", name) for name in ("low_bit", "high_bit")),
        *(_register(f"{name}_2", f"{name}_1") for name in ("low_bit", "high_bit")),
    ]
    MEET = _gate("n", "low_bit_2", "high_bit_2")

    @pytest.mark.parametrize(
        ("behind", "reader"),
        [
            ([MEET, _register("both", "n")], "r_both/D"),
            ([MEET, "buf_1 o (.A(n), .X(q));"], "q"),
            (
                [
                    _register("late", "low_bit_2"),
                    _gate("n", "late", "high_bit_2"),
                    _register("both", "n"),
                ],
                "r_both/D",
            ),
            (
                [
                    _register("enable", "b"),
                    _gate("n0", "low_bit_2", "enable"),
                    _gate("n1", "high_bit_2", "enable"),
                    _register("low", "n0"),
                    _register("high", "n1"),
                    _gate("n", "low", "high"),
                    _register("both", "n"),
                ],
                "r_both/D",
            ),
            (
                [
                    *(_register(f"low_{i}", "low_bit_2") for i in range(2)),
                    *(_register(f"high_{i}", "high_bit_2") for i in range(2)),
                    _gate("n", "low_0", "high_0"),
                    _register("both", "n"),
                ],
                "r_both/D",
            ),
            ([MEET, _register("both", "b", reset="n")], "r_both/RESET_B"),
            ([_register("both", "low_bit_2", reset="high_bit_2")], "r_both/RESET_B"),
            (
                [
                    _register("late", "b", reset="low_bit_2"),
                    _gate("n", "late", "high_bit_2"),
                    _register("both", "n"),
                ],
                "r_both/D",
            ),
            (
                [
                    MEET,
                    _register("late", "low_bit_2"),
                    _gate("m", "n", "late"),
                    _register("both", "m"),
                ],
                "r_both/D",
            ),
            ([MEET, _register("both", "n"), _register("next", "both")], "r_both/D"),
        ],
        ids=[
            "register",
            "output",
            "behind a third register",
            "behind registers with an enable",
            "behind registers with two readers",
            "at a reset",
            "at the reset and the data of a register",
            "behind a register that one of them clears",
            "in two cycles",
            "with a register behind the place",
        ],
    )
    def test_they_are_found(self, tmp_path: Path, behind: list[str], reader: str) -> None:
        """Each bit is synchronised, and still the value can be one that never existed."""
        verdict, lines = _judged(tmp_path, _run(tmp_path, [*self.BITS, *behind]))
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert "synchronised=2 held=0 unsafe=0 converging=1" in verdict.details
        assert lines == [f"meeting {reader} reads high_bit,low_bit"]

    def test_two_registers_that_read_each_other_are_both_named(self, tmp_path: Path) -> None:
        """Each has one of the bits at first, and one cycle later both."""
        cells = [_gate("n0", "low_bit_2", "right"), _gate("n1", "high_bit_2", "left")]
        cells += [_register("left", "n0"), _register("right", "n1")]
        verdict, lines = _judged(tmp_path, _run(tmp_path, [*self.BITS, *cells]))
        assert (verdict.passed, verdict.metric) == (False, 2.0)
        assert lines == [f"meeting r_{x}/D reads high_bit,low_bit" for x in ("left", "right")]

    @pytest.mark.parametrize(
        ("first", "place"),
        [
            ([_register("first", "source", reset="low_bit_2")], "r_first/RESET_B"),
            ([_switch("low_bit_2"), _register("first", "source", "gated")], "r_first/CLK"),
        ],
        ids=["cleared", "switched"],
    )
    def test_a_synchroniser_can_be_the_place(
        self, tmp_path: Path, first: list[str], place: str
    ) -> None:
        """What its first register holds depends on another synchronised bit."""
        done = _run(tmp_path, [*self.BITS, SOURCE, *first, SECOND])
        verdict, lines = _judged(tmp_path, done)
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert lines == [f"meeting {place} reads low_bit,source"]

    @pytest.mark.parametrize(
        ("stated", "expected"),
        [
            ({}, "meeting r_both/D reads high_1,low_1"),
            ({"gray_coded": ["*_1"]}, "stated gray_coded *_1 2"),
            ({"independent": ["low_1"]}, "stated independent low_1 1"),
        ],
        ids=["nothing stated", "one code", "independent"],
    )
    def test_signals_that_cross_back_come_from_the_clock_between(
        self, tmp_path: Path, stated: dict[str, list[str]], expected: str
    ) -> None:
        """They meet as signals of the clock from which they came last, with its statements."""
        cells = []
        for name in ("low", "high"):
            cells += [_register(name, "b"), _register(f"{name}_there", name, "clk_a")]
            cells += [_register(f"{name}_1", f"{name}_there", "clk_a")]
            cells += [_register(f"{name}_2", f"{name}_1"), _register(f"{name}_3", f"{name}_2")]
        cells += [_gate("n", "low_3", "high_3"), _register("both", "n")]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells, **stated))
        assert (verdict.passed, verdict.metric) == ((True, 0.0) if stated else (False, 1.0))
        assert lines == [expected]

    def test_a_copy_that_comes_over_a_third_clock_is_not_seen(self, tmp_path: Path) -> None:
        """The result names this limit: signals of different clocks share no cycle."""
        cells = [*PAIR, _register("direct_1", "source", "clk_c")]
        cells += [
            _register("direct_2", "direct_1", "clk_c"),
            _register("over_1", "second", "clk_c"),
        ]
        cells += [_register("over_2", "over_1", "clk_c"), _gate("n", "direct_2", "over_2")]
        cells += [_register("both", "n", "clk_c")]
        done = _run(tmp_path, cells, ("clk_a", "clk_b", "clk_c"))
        verdict, lines = _judged(tmp_path, done)
        assert (verdict.passed, verdict.metric, lines) == (True, 0.0, [])

    def test_the_readers_of_one_synchroniser_agree(self, tmp_path: Path) -> None:
        """They take the same value in the same cycle."""
        cells = [*PAIR, _register("left", "second"), _register("right", "second")]
        cells += [_gate("n", "left", "right"), _register("both", "n")]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells))
        assert verdict.passed, verdict.details
        assert lines == []

    def test_a_gray_code_may_meet(self, tmp_path: Path) -> None:
        """Only one bit changes at a time; the report repeats that this was stated."""
        done = _run(tmp_path, [*self.BITS, self.MEET, _register("both", "n")], gray_coded=["*_bit"])
        verdict, lines = _judged(tmp_path, done)
        assert verdict.passed, verdict.details
        assert lines == ["stated gray_coded *_bit 2"]

    @pytest.mark.parametrize("patterns", [["low*"], ["low*", "high*"]])
    def test_bits_of_different_codes_may_not_meet(
        self, tmp_path: Path, patterns: list[str]
    ) -> None:
        """A bit outside the code can change in the same cycle."""
        cells = [*self.BITS, self.MEET, _register("both", "n")]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells, gray_coded=patterns))
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert lines[0] == "meeting r_both/D reads high_bit,low_bit"

    @pytest.mark.parametrize(
        "stated", [{}, {"gray_coded": ["source"]}, {"independent": ["source"]}]
    )
    def test_one_bit_that_crosses_twice_may_not_meet_itself(
        self, tmp_path: Path, stated: dict[str, list[str]]
    ) -> None:
        """Its two copies can differ for one cycle, whatever is stated of it."""
        cells = [
            *PAIR,
            _register("again", "source"),
            _register("again_2", "again"),
            _gate("n", "second", "again_2"),
            _register("both", "n"),
        ]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells, **stated))
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert lines[0] == "meeting r_both/D reads source,source"

    @pytest.mark.parametrize("pattern", ["low_bit", "*_bit"])
    def test_an_independent_signal_may_meet_any_other(self, tmp_path: Path, pattern: str) -> None:
        """The design does not mind which comes first; the report repeats that this was stated."""
        cells = [*self.BITS, self.MEET, _register("both", "n")]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells, independent=[pattern]))
        assert verdict.passed, verdict.details
        number = 2 if pattern == "*_bit" else 1
        assert lines == [f"stated independent {pattern} {number}"]

    def test_the_others_have_to_agree_beside_an_independent_signal(self, tmp_path: Path) -> None:
        """The statement speaks for that signal alone."""
        cells = [*self.BITS, SOURCE, FIRST, SECOND, self.MEET, _gate("m", "n", "second")]
        done = _run(tmp_path, [*cells, _register("both", "m")], independent=["source"])
        verdict, lines = _judged(tmp_path, done)
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert lines[0] == "meeting r_both/D reads high_bit,low_bit,source"

    def test_signals_of_two_clocks_may_meet(self, tmp_path: Path) -> None:
        """They had no common cycle before the crossing either."""
        cells = [
            *PAIR,
            _register("far", "a", "clk_c"),
            _register("far_1", "far"),
            _register("far_2", "far_1"),
            _gate("n", "second", "far_2"),
            _register("both", "n"),
        ]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells, ["clk_a", "clk_b", "clk_c"]))
        assert verdict.passed, verdict.details
        assert "crossings=2 synchronised=2" in verdict.details
        assert lines == []


class TestSwitchedClocks:
    """A signal that switches a clock on or off has to belong to that clock."""

    FAR = _register("far", "b", "gated")
    GATE = _gate("gated", "clk_b", "source")

    @pytest.mark.parametrize(
        ("cells", "name"),
        [
            ([GATE, FAR], "far"),
            ([GATE, "dlrtp_1 l (.GATE(gated), .D(b), .RESET_B(rst_n), .Q(far));"], "far"),
            ([_switch("source"), FAR], "gated"),
            ([_gate("n", "source", "b"), _switch("n"), "buf_1 o (.A(gated), .X(q));"], "gated"),
        ],
        ids=["a gate", "a gate before a latch", "a cell for it", "a clock that leaves the design"],
    )
    def test_a_register_of_another_clock_may_not_switch_it(
        self, tmp_path: Path, cells: list[str], name: str
    ) -> None:
        """The clock could have a pulse that is too short for a register."""
        verdict, lines = _judged(tmp_path, _run(tmp_path, [SOURCE, *cells]))
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert "crossings=1 synchronised=0 held=0 unsafe=1" in verdict.details
        assert lines == [f"fault {name} from source: another clock switches its clock"]

    @pytest.mark.parametrize("gate", [_gate("gated", "clk_b", "second"), _switch("second")])
    def test_a_synchronised_signal_may_switch_it(self, tmp_path: Path, gate: str) -> None:
        """It changes with the clock that it switches."""
        verdict, lines = _judged(tmp_path, _run(tmp_path, [*PAIR, gate, self.FAR]))
        assert verdict.passed, verdict.details
        assert "crossings=1 synchronised=1" in verdict.details
        assert lines == []

    def test_one_register_is_no_synchroniser_for_it(self, tmp_path: Path) -> None:
        """The cell for it would read a value that has not settled."""
        verdict, lines = _judged(tmp_path, _run(tmp_path, [SOURCE, FIRST, _switch("first")]))
        assert verdict.metric == 1.0
        assert lines == [f"fault first from source: {NO_SECOND}"]

    def test_a_switch_may_be_held(self, tmp_path: Path) -> None:
        """A mode that is set before the clock runs changes nothing while it does."""
        done = _run(tmp_path, [SOURCE, _switch("source"), self.FAR], held=["source"])
        verdict, lines = _judged(tmp_path, done)
        assert verdict.passed, verdict.details
        assert "crossings=1 synchronised=0 held=1" in verdict.details
        assert lines == ["stated held source 1"]

    @pytest.mark.parametrize(
        ("cells", "place"),
        [
            ([TestSignalsThatMeet.MEET, _switch("n"), FAR], "g/GATE"),
            ([_switch("low_bit_2"), _register("far", "high_bit_2", "gated")], "r_far/CLK"),
            (
                [_switch("low_bit_2"), FAR, _gate("n", "far", "high_bit_2"), _register("x", "n")],
                "r_x/D",
            ),
        ],
        ids=["before the switch", "in the register behind it", "behind that register"],
    )
    def test_signals_can_meet_through_a_switched_clock(
        self, tmp_path: Path, cells: list[str], place: str
    ) -> None:
        """A register behind the switch keeps its value for as long as the signal says."""
        verdict, lines = _judged(tmp_path, _run(tmp_path, [*TestSignalsThatMeet.BITS, *cells]))
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert lines == [f"meeting {place} reads high_bit,low_bit"]


class TestHeldSignals:
    """A design may keep a value steady while the other clock reads it."""

    CELLS = [SOURCE, OTHER, _gate("n", "source", "other"), _register("first", "n")]

    def test_a_stated_value_needs_no_synchroniser(self, tmp_path: Path) -> None:
        """The report counts it apart and repeats the statement."""
        done = _run(tmp_path, self.CELLS, held=["*o*"])
        verdict, lines = _judged(tmp_path, done)
        assert verdict.passed, verdict.details
        assert "crossings=1 synchronised=0 held=1" in verdict.details
        assert lines == ["stated held *o* 1"]

    def test_every_source_has_to_be_held(self, tmp_path: Path) -> None:
        """One steady signal does not vouch for the other one."""
        cells = [*self.CELLS, _register("copy", "source")]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells, held=["source"]))
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert lines == [f"fault first from other,source: {MANY}", "stated held source 1"]

    def test_each_held_source_may_have_its_own_statement(self, tmp_path: Path) -> None:
        """One pattern that fits both names could fit a third one that is not held."""
        done = _run(tmp_path, self.CELLS, held=["source", "other"])
        verdict, lines = _judged(tmp_path, done)
        assert verdict.passed, verdict.details
        assert "crossings=1 synchronised=0 held=1" in verdict.details
        assert lines == ["stated held source 1", "stated held other 1"]

    def test_a_statement_that_an_earlier_one_covers_is_refused(self, tmp_path: Path) -> None:
        """The first pattern that fits counts, and the other one would change nothing."""
        done = _run(tmp_path, self.CELLS, held=["*o*", "source"])
        _refused(tmp_path, done, "source is stated as held, but no crossing uses it")

    @pytest.mark.parametrize(
        ("right", "independent", "expected"),
        [
            ("high_there", [], ["meeting r_both/D reads high,low", "stated held *_there 2"]),
            ("low_there", [], ["stated held *_there 2"]),
            ("high_there", ["low"], ["stated held *_there 2", "stated independent low 1"]),
        ],
        ids=["two signals", "one signal twice", "independent signals"],
    )
    def test_a_held_value_tells_of_the_signals_from_which_it_was_made(
        self, tmp_path: Path, right: str, independent: list[str], expected: list[str]
    ) -> None:
        """Bits that crossed before may differ by a cycle in it, however steady it is."""
        cells = [_register("left_copy", "low_there"), _register("right_copy", right)]
        for name in ("low", "high"):
            cells += [_register(name, "b"), _register(f"{name}_1", name, "clk_a")]
            cells += [_register(f"{name}_there", f"{name}_1", "clk_a")]
        cells += [_gate("n", "left_copy", "right_copy"), _register("both", "n")]
        done = _run(tmp_path, cells, held=["*_there"], independent=independent)
        verdict, lines = _judged(tmp_path, done)
        assert verdict.passed == (expected[0] == "stated held *_there 2")
        assert lines == expected

    BUS = [
        "wire [1:0] cnt;",
        *(f"dfrtp_1 c{i} (.CLK(clk_a), .D(a), .RESET_B(rst_n), .Q(cnt[{i}]));" for i in (0, 1)),
        *(_register(f"first_{i}", f"cnt[{i}]") for i in (0, 1)),
        *(_register(f"second_{i}", f"first_{i}") for i in (0, 1)),
        _gate("n", "second_0", "second_1"),
        _register("both", "n"),
    ]

    @pytest.mark.parametrize("pattern", ["cnt*", r"cnt\[*", r"cnt\[[01]\]", "cnt?[01]?"])
    def test_a_backslash_makes_a_bracket_part_of_the_name(
        self, tmp_path: Path, pattern: str
    ) -> None:
        """The bits of a bus have brackets in their names."""
        verdict, lines = _judged(tmp_path, _run(tmp_path, self.BUS, gray_coded=[pattern]))
        assert verdict.passed, verdict.details
        assert lines == [f"stated gray_coded {pattern} 2"]

    def test_a_bare_bracket_begins_a_set(self, tmp_path: Path) -> None:
        """Such a pattern fits another name than it seems to, so it must not pass unseen."""
        done = _run(tmp_path, self.BUS, gray_coded=["cnt[0]"])
        _refused(tmp_path, done, "cnt[0] is stated as gray_coded, but no crossing uses it")

    @pytest.mark.parametrize("kind", ["held", "gray_coded", "independent"])
    def test_a_statement_that_fits_nothing_is_refused(self, tmp_path: Path, kind: str) -> None:
        """A renamed register must not lose its statement unseen."""
        done = _run(tmp_path, PAIR, **{kind: ["memory*"]})
        _refused(tmp_path, done, f"memory* is stated as {kind}, but no crossing uses it")


CLEARED = "its reset is released by another clock"


class TestResets:
    """A reset may begin at any time, but its end has to fit the clock."""

    @pytest.mark.parametrize("length", [2, 3])
    def test_a_chain_that_a_constant_fills_is_safe(self, tmp_path: Path, length: int) -> None:
        """Its first register may hesitate, the later ones have settled."""
        cells = [SOURCE, TIE, _register("s0", "low", reset="source")]
        cells += [_register(f"s{i}", f"s{i - 1}", reset="source") for i in range(1, length)]
        cells += [_register("used", "b", reset=f"s{length - 1}")]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells))
        assert verdict.passed, verdict.details
        assert f"crossings={length} synchronised={length}" in verdict.details
        assert lines == []

    @pytest.mark.parametrize(
        ("cells", "faults"),
        [
            ([_register("used", "b", reset="source")], {"used": CLEARED}),
            ([TIE, _register("used", "low", reset="source")], {"used": CLEARED}),
            ([_register("used", "used", reset="source")], {"used": CLEARED}),
            (
                [TIE, _register("s0", "low", reset="source"), _register("s1", "s0")],
                {"s0": CLEARED},
            ),
            (
                [
                    TIE,
                    _gate("n", "source", "source"),
                    _register("s0", "low", reset="n"),
                    _register("s1", "s0", reset="n"),
                ],
                {"s0": "logic lies before its reset", "s1": "logic lies before its reset"},
            ),
            (
                [
                    TIE,
                    OTHER,
                    _register("s0", "low", reset="source"),
                    _register("s1", "s0", reset="other"),
                ],
                {"s0": CLEARED, "s1": CLEARED},
            ),
            (
                [
                    TIE,
                    _register("s0", "low", reset="source"),
                    _register("wait", "b"),
                    _gate("n", "s0", "wait"),
                    _register("s1", "n", reset="source"),
                ],
                {"s0": CLEARED, "s1": CLEARED},
            ),
        ],
        ids=[
            "used at once",
            "one register",
            "a register that keeps its value",
            "the second is not cleared",
            "a gate",
            "two resets",
            "another signal in the chain",
        ],
    )
    def test_any_other_reset_is_found(
        self, tmp_path: Path, cells: list[str], faults: dict[str, str]
    ) -> None:
        """The report says for each register what is wrong with its reset."""
        verdict, lines = _judged(tmp_path, _run(tmp_path, [SOURCE, *cells]))
        assert verdict.metric == len(faults)
        source = {"s1": "other"} if OTHER in cells else {}
        assert lines == [
            f"fault {name} from {source.get(name, 'source')}: {fault}"
            for name, fault in faults.items()
        ]

    CHAIN = [
        SOURCE,
        TIE,
        _register("s0", "low", reset="source"),
        _register("s1", "s0", reset="source"),
    ]
    BIT = [OTHER, _register("other_1", "other"), _register("other_2", "other_1")]

    def test_a_safe_reset_may_clear_many_registers(self, tmp_path: Path) -> None:
        """Both registers of the chain have the reset, and still it is one signal."""
        used = [_register(name, "b", reset="s1") for name in ("used", "more")]
        verdict, lines = _judged(tmp_path, _run(tmp_path, [*self.CHAIN, *used]))
        assert verdict.passed, verdict.details
        assert "crossings=2 synchronised=2" in verdict.details
        assert lines == []

    def test_the_end_of_a_reset_may_not_meet_a_bit(self, tmp_path: Path) -> None:
        """The reader can see the reset end one cycle before the bit changes, or after it."""
        cells = [*self.CHAIN, *self.BIT, _gate("n", "s1", "other_2"), _register("both", "n")]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells))
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert lines == ["meeting r_both/D reads other,source"]

    def test_a_reset_that_waits_for_a_bit_is_such_a_place(self, tmp_path: Path) -> None:
        """The registers behind it start in the cycle in which both have arrived."""
        cells = [*self.CHAIN, *self.BIT, _gate("n", "s1", "other_2")]
        verdict, lines = _judged(
            tmp_path, _run(tmp_path, [*cells, _register("used", "b", reset="n")])
        )
        assert (verdict.passed, verdict.metric) == (False, 1.0)
        assert lines == ["meeting r_used/RESET_B reads other,source"]

    def test_a_register_with_a_reset_may_read_a_bit(self, tmp_path: Path) -> None:
        """Nearly every register behind a synchroniser has the reset of its clock."""
        cells = [*self.CHAIN, *self.BIT, _register("used", "other_2", reset="s1")]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells))
        assert verdict.passed, verdict.details
        assert lines == []

    def test_no_statement_replaces_the_chain(self, tmp_path: Path) -> None:
        """A reset ends at some time, so it cannot be held."""
        done = _run(tmp_path, [SOURCE, _register("used", "b", reset="source")], held=["source"])
        _refused(tmp_path, done, "source is stated as held, but no crossing uses it")

    def test_a_register_that_a_reset_clears_may_meet_a_bit(self, tmp_path: Path) -> None:
        """Its value is one of its own clock and no copy of the reset."""
        cells = [*self.CHAIN, *self.BIT, _register("used", "b", reset="s1")]
        cells += [_gate("n", "used", "other_2"), _register("both", "n")]
        verdict, lines = _judged(tmp_path, _run(tmp_path, cells))
        assert verdict.passed, verdict.details
        assert lines == []


class TestRefusals:
    """A netlist that cannot be judged as a whole gets no result."""

    def test_an_unknown_clock(self, tmp_path: Path) -> None:
        """OpenSTA itself would make a clock without a port."""
        _refused(tmp_path, _run(tmp_path, PAIR, ["clk_a", "clk"]), "the design has no port clk")

    def test_a_register_with_an_unstated_clock(self, tmp_path: Path) -> None:
        """Its crossings would not be seen."""
        cells = [*PAIR, _register("far", "a", "clk_c")]
        _refused(tmp_path, _run(tmp_path, cells), "far has none of the stated clocks")

    def test_a_register_with_two_clocks(self, tmp_path: Path) -> None:
        """Which side of a crossing it is on depends on the gate."""
        cells = [*PAIR, _gate("clk_n", "clk_a", "clk_b"), _register("far", "a", "clk_n")]
        _refused(tmp_path, _run(tmp_path, cells), "far has the clocks clk_a and clk_b")

    def test_a_cell_that_the_library_does_not_hold(self, tmp_path: Path) -> None:
        """A crossing could end or begin inside it."""
        done = _run(tmp_path, [*PAIR, "memory m0 (.CLK(clk_a), .D(source), .Q(q));"])
        assert done.returncode == 1
        assert "module memory not found" in done.stdout + done.stderr
        assert not (tmp_path / REPORT).exists()

    @pytest.mark.parametrize(
        ("cell", "pin"),
        [
            ("unknown_1 u (.A(second), .X(n));", "u/A"),
            ("dfmtp_1 u (.CLK(clk_b), .D(b), .MODE(second), .Q(n));", "u/MODE"),
        ],
    )
    def test_a_cell_whose_library_entry_says_too_little(
        self, tmp_path: Path, cell: str, pin: str
    ) -> None:
        """The signal may go on behind it, and nobody could say where."""
        cells = [*PAIR, cell, _register("both", "n")]
        _refused(tmp_path, _run(tmp_path, cells), f"the library does not say what {pin} does")

    def test_a_design_without_a_register(self, tmp_path: Path) -> None:
        """Nothing was checked, so nothing is safe."""
        done = _run(tmp_path, ["buf_1 o (.A(a), .X(q));"])
        _refused(tmp_path, done, "the design has no register")

    def test_a_process_without_cells(self, tmp_path: Path) -> None:
        """The script says what it needs and ends with an error."""
        (tmp_path / "cdc.tcl").write_text(
            CDCCheckGenerator.generate(DesignParams()), encoding="utf-8"
        )
        done = subprocess.run(
            ["sta", "-exit", "cdc.tcl"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=time_limit(300),
        )
        _refused(tmp_path, done, "the check needs a process with a Liberty file")


def test_the_clock_of_the_design_is_taken_when_none_is_stated(tmp_path: Path) -> None:
    """A design with one clock has no crossing."""
    cells = [SOURCE, _register("next", "source", "clk_a")]
    verdict, lines = _judged(tmp_path, _run(tmp_path, cells, None))
    assert verdict.passed
    assert verdict.details.startswith("registers=2 crossings=0 ")
    assert lines == []
