# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the live parameter bank circuit

"""The generated live parameter bank behind AXI4-Lite and PCIe registers, simulated."""

from __future__ import annotations

import struct
import subprocess
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from sc_neurocore.compiler.live_control import MMIOUpdateSpec, ParameterBankSpec, TrapSpec
from sc_neurocore.hdl_gen.bus_interface import generate_live_parameter_bank
from tests.bus_rtl_support import LiveBank
from tests.neuron_rtl_support import needs_icarus

pytestmark = needs_icarus

_WEIGHTS, _BLOCKS, _FIXED = range(3)
_WIDE = 0xABC_1234_5678
_OVERFLOW, _UNDERFLOW, _CHECKSUM, _SELECTION, _READ_ONLY, _PARTIAL = (1 << n for n in range(6))
_FIRST_WORDS = 0x0102 << 80


def _spec(bus: str) -> MMIOUpdateSpec:
    """Return two narrow weights, a wide word and a bank that is read only."""
    return MMIOUpdateSpec(
        bus_protocol=bus,
        control_base_address_bytes=0x100,
        banks=(
            ParameterBankSpec(
                bank_name="weights",
                start_address_bytes=0x2000,
                parameter_count=2,
                parameter_names=("w0", "w1"),
                q_format="Q8.8",
            ),
            ParameterBankSpec(
                bank_name="blocks",
                start_address_bytes=0x3000,
                parameter_count=1,
                parameter_names=("b0",),
                precision_mode="bfp",
                bfp_exponent_bits=12,
                bfp_mantissa_bits=36,
            ),
            ParameterBankSpec(
                bank_name="fixed",
                start_address_bytes=0x4000,
                parameter_count=1,
                parameter_names=("f0",),
                q_format="Q8.8",
                reset_value=0x0102,
                writable=False,
            ),
        ),
        trap=TrapSpec(max_flags=2),
    )


class _Host:
    """The registers of a bank by name."""

    def __init__(self, bank: LiveBank, spec: MMIOUpdateSpec) -> None:
        self.bank = bank
        self._addresses = spec.control_register_addresses
        self._bits = spec.control_bits
        self._status = spec.status_bits

    def write(self, register: str, word: int) -> None:
        """Store a word in a register."""
        self.bank.write(self._addresses[register], word)

    def read(self, register: str) -> int:
        """Return the word of a register."""
        return self.bank.read(self._addresses[register])

    def control(self, *names: str) -> None:
        """Write the control register with the named bits."""
        self.write("control", sum(self._bits[name] for name in names))

    def acknowledged(self) -> set[str]:
        """Return the requests that the status register reports as carried out."""
        word = self.read("status")
        return {
            name
            for name in ("busy", "update_ack", "applied", "rollback_ack")
            if word & self._status[name]
        }

    def stage(self, bank: int, entry: int, word: int, checksum: int | None = None) -> None:
        """Select an entry and fill the data and checksum registers."""
        low, high = word & 0xFFFF_FFFF, word >> 32
        guard = zlib.crc32(struct.pack("<4I", bank, entry, low, high))
        self.write("bank_select", bank)
        self.write("entry_index", entry)
        self.write("write_data_lo", low)
        self.write("write_data_hi", high)
        self.write("write_checksum", guard if checksum is None else checksum)

    def update(self, bank: int, entry: int, word: int, checksum: int | None = None) -> None:
        """Stage a word and ask the bank to load it."""
        self.stage(bank, entry, word, checksum)
        self.control("update_valid")


@pytest.fixture(params=["axi4_lite", "pcie"])
def host(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[_Host]:
    """Return a simulated bank behind each of its two buses."""
    spec = _spec(cast(str, request.param))
    with LiveBank(tmp_path, spec) as bank:
        yield _Host(bank, spec)


def test_a_word_is_loaded_committed_and_read_again(host: _Host) -> None:
    """The datapath sees a word only after the commit, and each half of it is read back."""
    host.update(_BLOCKS, 0, _WIDE)
    seen = host.bank.seen
    assert (seen.shadow_loaded, seen.words, seen.refused) == (1, _FIRST_WORDS, 0)
    assert host.read("read_data_lo") == 0
    host.control("commit")
    seen = host.bank.seen
    assert (seen.shadow_loaded, seen.words, seen.traps) == (0, _FIRST_WORDS | _WIDE << 32, 0)
    assert (host.read("read_data_lo"), host.read("read_data_hi")) == (0x1234_5678, 0xABC)
    host.update(_WEIGHTS, 1, 0x8001)
    host.control("commit")
    assert host.bank.words == _FIRST_WORDS | _WIDE << 32 | 0x8001 << 16
    assert (host.read("read_data_lo"), host.read("read_data_hi")) == (0x8001, 0)
    assert (host.bank.traps, host.bank.pulses) == (0, {"update": 2, "apply": 2})


def test_a_commit_keeps_the_entry_that_was_loaded(host: _Host) -> None:
    """Another selection after the load neither moves the word nor changes its bank."""
    host.update(_WEIGHTS, 0, 0x1234)
    host.write("bank_select", _BLOCKS)
    host.write("entry_index", 1)
    host.control("commit")
    assert host.bank.words == _FIRST_WORDS | 0x1234
    host.control("commit")
    assert host.bank.pulses == {"update": 1, "apply": 1}


def test_a_rollback_forgets_the_loaded_word(host: _Host) -> None:
    """After a rollback there is nothing to commit, and the active word stays."""
    host.update(_WEIGHTS, 0, 5)
    host.control("commit")
    host.update(_WEIGHTS, 0, 9)
    host.control("rollback")
    assert host.bank.seen.shadow_loaded == 0
    host.control("commit")
    assert host.bank.words == _FIRST_WORDS | 5
    assert host.bank.pulses == {"update": 2, "apply": 1, "rollback": 1}


def test_a_request_is_acknowledged_until_the_next_one(host: _Host) -> None:
    """The status names the last request as long as the control register is not written."""
    assert host.acknowledged() == set()
    host.update(_WEIGHTS, 0, 5)
    assert host.acknowledged() == set()
    host.control("commit")
    assert host.acknowledged() == {"update_ack", "applied"}
    host.write("entry_index", 2)
    host.bank.transfer("s", 0, 0b0001)
    host.control("commit")
    host.bank.transfer("s", 0, 0b1111)
    assert host.read("read_data_lo") == 0
    assert host.acknowledged() == {"update_ack", "applied"}
    host.control("commit")
    assert host.acknowledged() == set()


def test_a_rollback_is_acknowledged_for_the_entry_that_was_loaded(host: _Host) -> None:
    """The selection of the moment counts only when nothing is loaded."""
    host.update(_WEIGHTS, 1, 5)
    host.write("bank_select", 3)
    host.control("rollback")
    assert host.acknowledged() == {"rollback_ack"}
    host.control("rollback")
    assert host.acknowledged() == set()
    host.write("bank_select", _BLOCKS)
    host.control("rollback")
    assert host.acknowledged() == {"rollback_ack"}
    host.update(_WEIGHTS, 1, 5, checksum=1)
    assert host.acknowledged() == set()


@pytest.mark.parametrize(
    ("word", "trap"), [(0x1_0000, _OVERFLOW), (0xFFFF_FFFF_0000_7FFF, _UNDERFLOW)]
)
def test_a_word_that_does_not_fit_is_trapped_when_it_is_asked_for(
    host: _Host, word: int, trap: int
) -> None:
    """Staging shows the misfit, the request latches it, and a clear lasts."""
    host.stage(_WEIGHTS, 0, word)
    shown = (int(trap == _OVERFLOW), int(trap == _UNDERFLOW))
    assert (host.bank.seen.overflow, host.bank.seen.underflow, host.bank.traps) == (*shown, 0)
    host.control("update_valid")
    seen = host.bank.seen
    assert (seen.traps, seen.shadow_loaded, seen.words) == (trap, 0, _FIRST_WORDS)
    host.write("trap_clear", (_OVERFLOW | _UNDERFLOW) ^ trap)
    assert host.bank.traps == trap
    host.write("trap_clear", trap)
    assert host.read("trap_status") == host.bank.traps == 0
    host.control("update_valid")
    assert host.bank.traps == trap


def test_a_negative_word_with_its_sign_fits(host: _Host) -> None:
    """A word may repeat its sign or fill its upper bits with zeros."""
    for word in (0xFFFF_FFFF_FFFF_8001, 0xFFFF):
        host.update(_WEIGHTS, 0, word)
        host.control("commit")
        assert (host.bank.words, host.bank.traps) == (_FIRST_WORDS | word & 0xFFFF, 0)


def test_selecting_another_bank_does_not_judge_the_former_word(host: _Host) -> None:
    """A wide word that is still staged is no attempt to write the narrow bank."""
    host.update(_BLOCKS, 0, _WIDE)
    host.control("commit")
    host.update(_WEIGHTS, 0, 7)
    assert (host.bank.traps, host.bank.seen.shadow_loaded) == (0, 1)


@pytest.mark.parametrize(
    ("bank", "entry", "checksum", "trap", "pulse"),
    [
        (_WEIGHTS, 0, 1, _CHECKSUM, "checksum_mismatch"),
        (_WEIGHTS, 2, None, _SELECTION, "invalid_selection"),
        (3, 0, None, _SELECTION, "invalid_selection"),
        (_FIXED, 0, None, _READ_ONLY, "read_only_bank"),
    ],
)
def test_a_refused_request_names_its_reason(
    host: _Host, bank: int, entry: int, checksum: int | None, trap: int, pulse: str
) -> None:
    """A stale checksum, an entry that is not there and a read-only bank load nothing."""
    host.update(bank, entry, 7, checksum)
    seen = host.bank.seen
    assert (seen.traps, seen.shadow_loaded, seen.words) == (trap, 0, _FIRST_WORDS)
    assert host.bank.pulses == {pulse: 1}
    host.control("commit")
    assert host.bank.words == _FIRST_WORDS


def test_a_partial_write_is_refused_before_it_changes_a_register(host: _Host) -> None:
    """Strobes that leave a byte out answer an error and latch their own trap."""
    host.write("write_data_lo", 0x1234)
    host.bank.transfer("s", 0, 0b0111)
    host.write("write_data_lo", 0xFFFF_EEEE)
    assert (host.bank.seen.refused, host.bank.traps) == (1, _PARTIAL)
    host.write("trap_clear", _PARTIAL)
    assert (host.bank.seen.refused, host.bank.traps) == (1, _PARTIAL)
    host.bank.transfer("s", 0, 0b1111)
    assert host.read("write_data_lo") == 0x1234
    assert host.bank.pulses == {"partial_write": 2}
    host.write("trap_clear", _CHECKSUM)
    assert host.bank.traps == _PARTIAL
    host.write("trap_clear", _PARTIAL)
    assert (host.bank.seen.refused, host.bank.traps) == (0, 0)


def test_a_partial_request_is_no_attempt_to_write_the_bank(host: _Host) -> None:
    """A refused control word leaves the range of the staged word unjudged."""
    host.stage(_WEIGHTS, 0, 0x1_0000)
    host.bank.transfer("s", 0, 0b0001)
    host.control("update_valid")
    assert host.bank.traps == _PARTIAL


@pytest.mark.parametrize("register", ["read_data_lo", "read_data_hi"])
def test_reading_an_entry_that_is_not_there_is_an_error(host: _Host, register: str) -> None:
    """The bus reports an error and the trap stays; a valid entry reads without one."""
    host.write("entry_index", 2)
    assert (host.read(register), host.bank.seen.refused) == (0, 1)
    assert (host.bank.traps, host.bank.pulses) == (_SELECTION, {"invalid_selection": 1})
    host.write("bank_select", _FIXED)
    host.write("entry_index", 0)
    assert host.read(register) == (0x0102 if register == "read_data_lo" else 0)
    assert host.bank.seen.refused == 0


def test_the_status_and_the_control_register_report_the_state(host: _Host) -> None:
    """The status shows a loaded word, a valid checksum and a latched trap."""
    names = _spec("pcie").status_bits
    host.update(_WEIGHTS, 0, 3)
    assert host.read("control") == _spec("pcie").control_bits["update_valid"]
    assert host.read("status") == (
        names["ready"] | names["shadow_loaded"] | names["checksum_valid"]
    )
    host.bank.raise_traps(_OVERFLOW)
    assert host.read("status") & names["trap_latched"]
    host.control("clear_trap")
    assert (host.bank.traps, host.bank.pulses["trap_clear"]) == (_OVERFLOW, 1)


def test_reports_of_the_datapath_stay_until_they_are_cleared(host: _Host) -> None:
    """Traps of the datapath gather, and a clear takes only the ones it names."""
    for trap in (_OVERFLOW, _UNDERFLOW, _PARTIAL):
        host.bank.raise_traps(trap)
    assert host.read("trap_status") == _OVERFLOW | _UNDERFLOW | _PARTIAL
    host.write("trap_clear", _UNDERFLOW)
    assert host.read("trap_status") == _OVERFLOW | _PARTIAL
    assert host.bank.pulses == {"trap_clear": 1}


@pytest.mark.parametrize("bus", ["axi4_lite", "pcie"])
def test_a_large_bank_and_a_word_of_64_bits_keep_every_bit(tmp_path: Path, bus: str) -> None:
    """The last entry of a block memory is reached, and a full word can never misfit."""
    spec = MMIOUpdateSpec(
        bus_protocol=bus,
        control_base_address_bytes=0x100,
        banks=(
            ParameterBankSpec(
                bank_name="phases",
                start_address_bytes=0x2000,
                parameter_count=128,
                parameter_names=("p",),
                q_format="Q16.16",
                reset_value=-1,
            ),
            ParameterBankSpec(
                bank_name="full",
                start_address_bytes=0x3000,
                parameter_count=2,
                parameter_names=("a", "b"),
                q_format="Q32.32",
            ),
        ),
    )
    with LiveBank(tmp_path, spec) as bank:
        host = _Host(bank, spec)
        start = (1 << 32 * 128) - 1
        for select, entry, word, place in (
            (0, 127, 0x8000_0001, 32 * 127),
            (1, 1, 0x8000_0000_0000_0001, 32 * 128 + 64),
            (1, 0, 0x7FFF_FFFF_FFFF_FFFF, 32 * 128),
        ):
            width = 32 if select == 0 else 64
            start = start & ~(((1 << width) - 1) << place) | word << place
            host.update(select, entry, word)
            host.control("commit")
            assert (bank.words, bank.traps, bank.seen.overflow, bank.seen.underflow) == (
                start,
                0,
                0,
                0,
            )
            assert host.read("read_data_lo") | host.read("read_data_hi") << 32 == word


@pytest.mark.parametrize("eager", [0, 1], ids=["waits", "ready"])
@pytest.mark.parametrize("order", [0, 1, 2], ids=["together", "address-first", "data-first"])
def test_axi_transfers_follow_the_handshake(tmp_path: Path, order: int, eager: int) -> None:
    """A host may take answers at once or late, and send address and data apart."""
    spec = _spec("axi4_lite")
    with LiveBank(tmp_path, spec) as bank:
        host = _Host(bank, spec)
        bank.transfer("e", 0, eager)
        bank.transfer("o", 0, order)
        for word in (_WIDE, 0x1234):
            host.update(_BLOCKS, 0, word)
            host.control("commit")
            assert (bank.words, bank.traps) == (_FIRST_WORDS | word << 32, 0)
            assert host.read("read_data_lo") == word & 0xFFFF_FFFF
        bank.transfer("s", 0, 0b0001)
        host.write("write_data_lo", 9)
        assert bank.seen.refused == 1
        bank.transfer("s", 0, 0b1111)
        assert (host.read("write_data_lo"), bank.seen.refused) == (0x1234, 0)
        assert bank.pulses == {"update": 2, "apply": 2, "partial_write": 1}


def test_a_refused_read_keeps_the_trap_of_a_write_at_the_same_clock_edge(tmp_path: Path) -> None:
    """The channels are independent: a partial write and a read of no entry leave both traps."""
    spec = _spec("axi4_lite")
    at = spec.control_register_addresses
    bench = f"""
module tb;
    reg clk = 1'b0, rst_n = 1'b0, write = 1'b0, read = 1'b0;
    reg [11:0] awaddr = 12'h{at["entry_index"]:X}, araddr = 12'h{at["read_data_lo"]:X};
    reg [31:0] wdata = 32'd7;
    reg [3:0] wstrb = 4'b1111;
    wire [{spec.effective_trap_width - 1}:0] traps;
    sc_live_parameter_bank dut (.S_AXI_ACLK(clk), .S_AXI_ARESETN(rst_n), .S_AXI_AWADDR(awaddr),
        .S_AXI_AWVALID(write), .S_AXI_WDATA(wdata), .S_AXI_WSTRB(wstrb), .S_AXI_WVALID(write),
        .S_AXI_BREADY(1'b1), .S_AXI_ARADDR(araddr), .S_AXI_ARVALID(read), .S_AXI_RREADY(1'b1),
        .trap_vector({spec.effective_trap_width}'d0), .trap_status_vector(traps));
    always #5 clk = ~clk;
    initial begin
        repeat (2) @(negedge clk);
        rst_n = 1'b1;
        write = 1'b1;
        @(negedge clk) write = 1'b0;
        repeat (2) @(negedge clk);
        wstrb = 4'b0001;
        write = 1'b1;
        read = 1'b1;
        @(negedge clk) write = 1'b0;
        read = 1'b0;
        repeat (2) @(negedge clk);
        $display("TRAPS %0d", traps);
        $finish(0);
    end
endmodule
"""
    source, simulation = tmp_path / "bank.sv", tmp_path / "bank.out"
    rtl = generate_live_parameter_bank(spec, addr_width=12)
    source.write_text(rtl + bench, encoding="utf-8")
    subprocess.run(
        ["iverilog", "-g2012", "-s", "tb", "-o", str(simulation), str(source)], check=True
    )
    ended = subprocess.run(
        ["vvp", "-n", str(simulation)], capture_output=True, text=True, check=True
    )
    assert f"TRAPS {_PARTIAL | _SELECTION}\n" in ended.stdout
