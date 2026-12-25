# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the options of the live parameter bank

"""Options that the generator of a live parameter bank takes and refuses."""

from __future__ import annotations

from typing import Any

import pytest

from sc_neurocore.compiler.live_control import MMIOUpdateSpec, ParameterBankSpec, TrapSpec
from sc_neurocore.hdl_gen.bus_interface import generate_live_parameter_bank


def _bank(name: str = "weights", count: int = 1) -> ParameterBankSpec:
    """Return a bank of 16-bit words."""
    return ParameterBankSpec(
        bank_name=name,
        start_address_bytes=0x2000,
        parameter_count=count,
        parameter_names=("w0",),
    )


def _spec(bus: str = "axi4_lite", **options: Any) -> MMIOUpdateSpec:
    """Return the contract of one small bank behind a bus."""
    return MMIOUpdateSpec(
        **{
            "bus_protocol": bus,
            "banks": (_bank(),),
            "control_base_address_bytes": 0x100,
            **options,
        }
    )


@pytest.mark.parametrize("bus", ["axi4_lite", "pcie"])
@pytest.mark.parametrize(("threshold", "style"), [(1024, "block"), (1025, "distributed")])
def test_a_bank_asks_for_block_memory_from_the_threshold_on(
    bus: str, threshold: int, style: str
) -> None:
    """The hint for the synthesis follows the size of a bank, for both of its copies."""
    source = generate_live_parameter_bank(
        _spec(bus, banks=(_bank(count=64),)), block_ram_threshold_bits=threshold
    )
    hints = [line.split('"')[1] for line in source.splitlines() if "ram_style" in line]
    assert hints == [style, style]


@pytest.mark.parametrize("bus", ["axi4_lite", "pcie"])
@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"module_name": "bad;endmodule"}, "module_name must be a valid SystemVerilog identifier"),
        ({"bus_data_width": 64}, "requires (a )?32-bit"),
        ({"addr_width": 0}, "addr_width must be between 8 and 64"),
        ({"addr_width": 7}, "addr_width must be between 8 and 64"),
        ({"addr_width": 65}, "addr_width must be between 8 and 64"),
        ({"block_ram_threshold_bits": 0}, "block_ram_threshold_bits must be positive"),
    ],
)
def test_an_option_without_a_circuit_is_refused(
    bus: str, options: dict[str, Any], reason: str
) -> None:
    """A wrong name, width or threshold stops the generator for both buses."""
    with pytest.raises(ValueError, match=reason):
        generate_live_parameter_bank(_spec(bus), **options)


@pytest.mark.parametrize("bus", ["axi4_lite", "pcie"])
@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"supports_partial_write": True}, "requires full-word writes"),
        ({"trap": TrapSpec(max_flags=33)}, "trap flag count must fit"),
        ({"banks": (_bank("w-0"),)}, "bank_name must be a valid SystemVerilog identifier"),
    ],
)
def test_a_contract_without_a_circuit_is_refused(
    bus: str, options: dict[str, Any], reason: str
) -> None:
    """A contract may hold what this circuit cannot do; the generator says so."""
    with pytest.raises(ValueError, match=reason):
        generate_live_parameter_bank(_spec(bus, **options))


def test_a_bus_without_a_circuit_is_refused() -> None:
    """Only the two buses of the contract have a circuit."""
    with pytest.raises(ValueError, match="Unsupported MMIO protocol"):
        _spec("wishbone")
