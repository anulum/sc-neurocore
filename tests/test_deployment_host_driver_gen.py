# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHostDriverGen from former test_deployment.py

"""Names, addresses and live parameters of the generated host drivers on simulated circuits."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from sc_neurocore.compiler.deployment import generate_host_driver
from sc_neurocore.compiler.live_control import MMIOUpdateSpec, ParameterBankSpec
from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations
from tests.bus_rtl_support import LiveBank, WrappedNeuron
from tests.driver_support import needs_cc, python_driver, run_c
from tests.neuron_rtl_support import needs_icarus

_UNSAFE = {"tau-m": 16, "P v thresh": 16}


def _model() -> EquationNeuron:
    """Return a neuron with two parameters behind registers."""
    return from_equations(
        "dv/dt = -v/tau + I",
        threshold="v > top",
        params={"tau": 4.0, "top": 1.0},
        init={"v": 0.0},
        dt=0.25,
    )


def _cell(directory: Path, base_address: int = 0x4000_0000) -> WrappedNeuron:
    """Simulate the neuron in the default format and at the default address of a driver."""
    model = _model()
    return WrappedNeuron(directory, model, model, ("tau", "top"), 16, 8, base_address=base_address)


@needs_icarus
def test_unsafe_names_give_a_python_driver_that_reaches_the_registers(tmp_path: Path) -> None:
    """A class, its setters and its constants take names that are no identifiers."""
    source = generate_host_driver("12 lif/core", _UNSAFE)
    with _cell(tmp_path) as cell:
        driver = python_driver(source, cell)
        assert type(driver).__name__ == "P12LifCoreDriver"
        driver.set_tau_m(1.25)
        driver.set_v_thresh(2.0)
        found = [cell.read(driver.BASE + offset) for offset in (driver.REG_TAU_M, 0x10)]
    assert (found, driver.REG_P_V_THRESH) == ([320, 512], 0x10)


@needs_icarus
@needs_cc
def test_unsafe_names_give_a_c_header_that_reaches_the_registers(tmp_path: Path) -> None:
    """Guard, macros and functions take names that are no identifiers; twice is once."""
    header = generate_host_driver("12 lif/core", _UNSAFE, language="c")
    body = [
        "SHOW(p_12_lif_core_set_tau_m(1.25));",
        "SHOW(p_12_lif_core_set_v_thresh(2.0));",
        "SHOW(mmio_read(P_12_LIF_CORE_BASE + REG_TAU_M));",
        "SHOW(mmio_read(P_12_LIF_CORE_BASE + REG_P_V_THRESH));",
    ]
    with _cell(tmp_path) as cell:
        assert run_c(tmp_path, cell, header + header, body) == [0, 0, 320, 512]


@needs_icarus
@needs_cc
def test_a_driver_reaches_only_the_peripheral_at_its_address(tmp_path: Path) -> None:
    """The chosen base address is the one of every transfer, in Python also by argument."""
    far = 0x8000_0000
    with _cell(tmp_path, far) as cell:
        python_driver(generate_host_driver("cell", {"tau": 16}), cell).set_tau(3.0)
        assert cell.read(far + 0x0C) == 0
        driver = python_driver(generate_host_driver("cell", {"tau": 16}, base_address=far), cell)
        driver.set_tau(1.5)
        assert cell.read(far + 0x0C) == 384
        type(driver)(cell.read, cell.write, base=far + 4).set_current(1.0)
        assert cell.read(far + 0x08) == 0
        header = generate_host_driver("cell", {"tau": 16}, language="c", base_address=far)
        assert run_c(tmp_path, cell, header, ["SHOW(cell_set_tau(2.5));"]) == [0]
        assert cell.read(far + 0x0C) == 640


@pytest.mark.parametrize(
    ("name", "params", "language", "reason"),
    [
        ("!!!", {"tau": 16}, "python", "module_name"),
        ("cell", {"tau-m": 16, "tau m": 16}, "c", "parameter identifier collision"),
        ("cell", {"P v": 16, "v": 16}, "python", "parameter identifier collision"),
        ("cell", {"tau": 16}, "rust", "Unsupported language: 'rust'"),
    ],
)
def test_names_without_an_identifier_of_their_own_are_refused(
    name: str, params: dict[str, int], language: str, reason: str
) -> None:
    """An empty name, two names for one register or setter and another language stop."""
    with pytest.raises(ValueError, match=reason):
        generate_host_driver(name, params, language=cast(Any, language))


def _live() -> MMIOUpdateSpec:
    """Return two narrow weights, a wide block word and a bank that is read only."""
    return MMIOUpdateSpec(
        bus_protocol="axi4_lite",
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
                writable=False,
            ),
        ),
    )


_BASE = 0x8000_0000
_WIDE = 0xABC_1234_5678
_FIRST_TRAP, _READ_ONLY_TRAP = 0x01, 0x10


@needs_icarus
def test_the_python_driver_commits_live_words_to_the_datapath(tmp_path: Path) -> None:
    """Each word is staged with its checksum, committed, applied and read again."""
    spec = _live()
    source = generate_host_driver("live", {}, base_address=_BASE, live_update_spec=spec)
    with LiveBank(tmp_path, spec, _BASE) as bank:
        driver = python_driver(source, bank)
        assert driver.verify_live_weights_w1_encoded(0x8001) is True
        assert driver.verify_live_blocks_b0_encoded(_WIDE) is True
        assert driver.verify_live_weights_w0_encoded(0x1234) is True
        assert bank.words == 0x1234 | 0x8001 << 16 | _WIDE << 32
        assert driver.read_live_weights_w1_encoded() == 0x8001
        assert driver.read_live_blocks_b0_encoded() == _WIDE
        assert driver.read_live_trap_status() == 0
        assert driver.read_live_status() & spec.status_bits["trap_latched"] == 0


@needs_icarus
def test_the_python_driver_refuses_words_and_masks_that_do_not_fit(tmp_path: Path) -> None:
    """A wrong word or mask stops before the first transfer."""
    spec = _live()
    source = generate_host_driver("live", {}, base_address=_BASE, live_update_spec=spec)
    with LiveBank(tmp_path, spec, _BASE) as bank:
        driver = python_driver(source, bank)
        for word in (-1, 1 << 16):
            with pytest.raises(ValueError, match="does not fit the live parameter width"):
                driver.update_live_weights_w0_encoded(word)
        for no_word in (True, 1.0):
            with pytest.raises(ValueError, match="encoded_word must be an integer"):
                driver.update_live_weights_w0_encoded(no_word)
        for mask in (-1, spec.trap_clear_mask + 1):
            with pytest.raises(ValueError, match="only live-control trap bits"):
                driver.clear_selected_live_traps(mask)
        with pytest.raises(ValueError, match="trap_mask must be an integer"):
            driver.clear_selected_live_traps(True)
        assert bank.report == []


@needs_icarus
def test_the_python_driver_reports_and_clears_the_traps_of_the_bank(tmp_path: Path) -> None:
    """A refused write and a report of the datapath stay latched until they are cleared."""
    spec = _live()
    source = generate_host_driver("live", {}, base_address=_BASE, live_update_spec=spec)
    with LiveBank(tmp_path, spec, _BASE) as bank:
        driver = python_driver(source, bank)
        with pytest.raises(RuntimeError, match="latched a hardware trap"):
            driver.update_live_fixed_f0_encoded(1)
        assert (bank.words, driver.read_live_trap_status()) == (0, _READ_ONLY_TRAP)
        bank.raise_traps(_FIRST_TRAP)
        assert driver.read_live_trap_status() == _FIRST_TRAP | _READ_ONLY_TRAP
        assert driver.read_live_status() & spec.status_bits["trap_latched"]
        driver.clear_selected_live_traps(_READ_ONLY_TRAP)
        assert driver.read_live_trap_status() == bank.traps == _FIRST_TRAP
        driver.clear_live_traps()
        assert driver.read_live_trap_status() == bank.traps == 0
        driver.update_live_weights_w0_encoded(7)


@needs_icarus
def test_a_rollback_drops_a_staged_word(tmp_path: Path) -> None:
    """A word that was staged but not committed never reaches the datapath."""
    spec = _live()
    source = generate_host_driver("live", {}, base_address=_BASE, live_update_spec=spec)
    registers, bits = spec.control_register_addresses, spec.control_bits
    with LiveBank(tmp_path, spec, _BASE) as bank:
        driver = python_driver(source, bank)
        driver.update_live_weights_w0_encoded(5)
        for name, word in (
            ("bank_select", 0),
            ("entry_index", 0),
            ("write_data_lo", 9),
            ("write_data_hi", 0),
            ("write_checksum", spec.update_checksum("weights", "w0", 9)),
            ("control", bits["update_valid"]),
        ):
            bank.write(_BASE + registers[name], word)
        assert driver.read_live_status() & spec.status_bits["shadow_loaded"]
        driver.rollback_live_shadow()
        assert driver.read_live_status() & spec.status_bits["shadow_loaded"] == 0
        bank.write(_BASE + registers["control"], bits["commit"])
        assert (bank.words, driver.read_live_weights_w0_encoded()) == (5, 5)


@needs_icarus
@needs_cc
def test_the_c_driver_commits_live_words_and_reports_traps(tmp_path: Path) -> None:
    """The C functions reach the same bank: 0 done, -1 no such word or trap, -2 a trap."""
    spec = _live()
    header = generate_host_driver(
        "live", {}, language="c", base_address=_BASE, live_update_spec=spec
    )
    body = [
        "SHOW(live_verify_live_weights_w1_encoded(0x8001ULL));",
        f"SHOW(live_verify_live_blocks_b0_encoded({_WIDE}ULL));",
        "SHOW(live_read_live_blocks_b0_encoded());",
        "SHOW(live_verify_live_weights_w0_encoded(0x1234ULL));",
        "SHOW(live_update_live_weights_w0_encoded(0x10000ULL));",
        "SHOW(live_read_trap_status());",
        "SHOW(live_update_live_fixed_f0_encoded(1));",
        "SHOW(live_verify_live_fixed_f0_encoded(1));",
        f"transfer('x', 0, {_FIRST_TRAP});",
        "SHOW(live_read_trap_status());",
        f"SHOW(live_clear_selected_traps({spec.trap_clear_mask + 1}));",
        f"SHOW(live_clear_selected_traps({_READ_ONLY_TRAP}));",
        "SHOW(live_read_trap_status());",
        "live_clear_traps();",
        "SHOW(live_read_trap_status());",
        "live_rollback_shadow();",
        f"SHOW(live_read_status() & {spec.status_bits['trap_latched']});",
    ]
    with LiveBank(tmp_path, spec, _BASE) as bank:
        shown = run_c(tmp_path, bank, header, body)
        assert bank.words == 0x1234 | 0x8001 << 16 | _WIDE << 32
    both = _FIRST_TRAP | _READ_ONLY_TRAP
    assert shown == [0, 0, _WIDE, 0, -1, 0, -2, -2, both, -1, 0, _FIRST_TRAP, 0, 0]


@pytest.mark.parametrize("language", ["python", "c"])
def test_a_driver_is_the_same_for_a_bank_behind_pcie(language: str) -> None:
    """The registers of a bank do not depend on the bus in front of them."""
    spec = _live()
    other = MMIOUpdateSpec(bus_protocol="pcie", control_base_address_bytes=0x100, banks=spec.banks)
    sources = {
        generate_host_driver("live", {}, language=cast(Any, language), live_update_spec=each)
        for each in (spec, other)
    }
    assert len(sources) == 1
