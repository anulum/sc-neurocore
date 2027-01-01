# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Historical bus-interface compatibility facade

"""Generate SoC bus wrappers and live-control parameter-bank RTL.

The historical :mod:`sc_neurocore.hdl_gen.bus_interface` module remains the
public boundary. Protocol-specific renderers live in bounded private modules so
legacy imports, signatures, qualified names, and generated source remain
stable.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from sc_neurocore.compiler.live_control import MMIOUpdateSpec

from ._bus_wrappers import (
    register_stride as _register_stride,
    render_axi_lite_wrapper as _render_axi_lite_wrapper,
    render_wishbone_wrapper as _render_wishbone_wrapper,
)
from ._live_parameter_bank import (
    render_axi_live_parameter_bank as _render_axi_live_parameter_bank,
)
from ._pcie_live_parameter_bank import (
    render_pcie_live_parameter_bank as _render_pcie_live_parameter_bank,
)


BusProtocol = Literal["axi_lite", "wishbone"]

__all__ = [
    "BusProtocol",
    "generate_bus_wrapper",
    "generate_live_parameter_bank",
    "generate_register_map",
]


def generate_bus_wrapper(
    inner_module: str,
    params: dict[str, int],
    *,
    bus: BusProtocol = "axi_lite",
    data_width: int = 16,
    addr_width: int = 8,
    bus_data_width: int = 32,
    base_address: int = 0,
    reset_values: Mapping[str, int] | None = None,
) -> str:
    """Generate a bus-attached wrapper around a compiled neuron module.

    The module must have the inputs ``clk``, ``rst``, ``en``, ``I_t`` and one per entry
    of ``params``, and the output ``spike_out``. The equation compiler writes them with
    ``control_ports=True``, and ``neuron_ports`` returns ``params`` and ``reset_values``
    for that module.

    Parameters
    ----------
    inner_module : str
        Name of the inner Verilog neuron module (for example, ``"sc_lif"``).
    params : dict[str, int]
        Mapping from Verilog parameter name to bit width.
    bus : BusProtocol, default="axi_lite"
        Bus protocol: ``"axi_lite"`` or ``"wishbone"``.
    data_width : int, default=16
        Neuron fixed-point data width.
    addr_width : int, default=8
        Address bus width.
    bus_data_width : int, default=32
        Bus register data width.
    base_address : int, default=0
        Reserved documentation address retained for API compatibility.
    reset_values : Mapping[str, int] | None, default=None
        Unsigned word by parameter name that the register holds after a bus reset. A
        parameter that is not named starts at zero, so software has to write it before
        it enables the neuron. The reset bit of the control register keeps them all.

    Returns
    -------
    str
        Complete SystemVerilog source for the bus wrapper module.

    Raises
    ------
    ValueError
        If a name, a width or a reset value does not fit the registers.
    """
    if bus == "axi_lite":
        return _render_axi_lite_wrapper(
            inner_module,
            params,
            data_width,
            addr_width,
            bus_data_width,
            reset_values,
        )
    if bus == "wishbone":
        return _render_wishbone_wrapper(
            inner_module,
            params,
            data_width,
            addr_width,
            bus_data_width,
            reset_values,
        )
    raise ValueError(f"Unsupported bus protocol: {bus!r}. Use 'axi_lite' or 'wishbone'.")


def generate_register_map(
    params: dict[str, int],
    *,
    base_address: int = 0,
    bus_data_width: int = 32,
) -> dict[str, int]:
    """Return the register map of the wrapper generated for the same bus width.

    Registers follow one another at the wrapper's register stride: 4 bytes on 8-, 16- and
    32-bit buses and 8 bytes on a 64-bit bus, where each register owns a whole bus word.

    Parameters
    ----------
    params : dict[str, int]
        Parameter names and their bit widths.
    base_address : int, default=0
        Starting byte address.
    bus_data_width : int, default=32
        The ``bus_data_width`` the wrapper was generated with: 8, 16, 32 or 64.

    Returns
    -------
    dict[str, int]
        Mapping from register name to byte address.

    Raises
    ------
    ValueError
        If ``bus_data_width`` is not a supported bus width.
    """
    stride = _register_stride(bus_data_width)
    names = ["CTRL", "I_T", "SPIKE_COUNT", *params]
    return {name: base_address + index * stride for index, name in enumerate(names)}


def generate_live_parameter_bank(
    spec: MMIOUpdateSpec,
    *,
    module_name: str = "sc_live_parameter_bank",
    addr_width: int | None = None,
    bus_data_width: int = 32,
    block_ram_threshold_bits: int = 1024,
) -> str:
    """Generate a live-parameter bank from an MMIO update spec.

    The emitted RTL stores each parameter bank in distributed RAM or BRAM and
    exposes the fixed live-control register map through either AXI4-Lite or a
    PCIe MMIO register-window adapter. The PCIe path models the endpoint
    adapter contract: upstream PCIe hard IP decodes posted writes and reads
    into the single-clock MMIO strobes exposed here.

    Parameters
    ----------
    spec : MMIOUpdateSpec
        Validated live-control register and parameter-bank contract.
    module_name : str, default="sc_live_parameter_bank"
        SystemVerilog module identifier.
    addr_width : int | None, default=None
        Optional address-width override.
    bus_data_width : int, default=32
        Bus data width. Maintained live-control paths require 32 bits.
    block_ram_threshold_bits : int, default=1024
        Minimum bank capacity that receives a block-RAM style hint.

    Returns
    -------
    str
        Complete SystemVerilog source for the selected live-control protocol.
    """
    if spec.bus_protocol == "pcie":
        return _render_pcie_live_parameter_bank(
            spec,
            module_name=module_name,
            addr_width=addr_width,
            bus_data_width=bus_data_width,
            block_ram_threshold_bits=block_ram_threshold_bits,
        )
    return _render_axi_live_parameter_bank(
        spec,
        module_name=module_name,
        addr_width=addr_width,
        bus_data_width=bus_data_width,
        block_ram_threshold_bits=block_ram_threshold_bits,
    )
