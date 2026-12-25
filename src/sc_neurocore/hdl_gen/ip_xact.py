# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — IP-XACT packaging for Vivado IP Integrator


"""Describe a neuron module or its bus wrapper as an IP-XACT component.

The ``component.xml`` lets Vivado IP Integrator show the circuit as a block. Put it in
one folder with the Verilog files that it names::

    from sc_neurocore.hdl_gen.bus_interface import generate_bus_wrapper
    from sc_neurocore.hdl_gen.ip_xact import generate_ip_xact

    params = {"P_V_REST": 16, "P_V_THRESH": 16}
    sources = {
        "sc_lif_axi_lite.v": generate_bus_wrapper("sc_lif", params, bus="axi_lite"),
        "component.xml": generate_ip_xact("sc_lif", params=params, bus="axi_lite"),
    }  # beside sc_lif.v, the neuron
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal
from xml.etree.ElementTree import Element, SubElement, tostring  # nosec B405

from sc_neurocore.compiler.equivalence_miter import MiterPort, parse_module_interface

from ._ident import equation_ident, sanitize_ident
from .bus_interface import generate_bus_wrapper, generate_register_map

parseString = importlib.import_module("defusedxml.minidom").parseString

_SPIRIT = "http://www.spiritconsortium.org/XMLSchema/SPIRIT/1685-2009"
_XILINX = "http://www.xilinx.com"
_WRAPPER_SUFFIX = {"axi_lite": "_axi_lite", "wishbone": "_wb"}
_VIEWS = ("synthesis", "simulation")
_LEAST_RANGE = 4096  # bytes that an AXI interconnect gives to a slave
FPGA_FAMILIES = (
    "artix7",
    "artixuplus",
    "kintex7",
    "kintexu",
    "kintexuplus",
    "spartan7",
    "virtex7",
    "virtexu",
    "virtexuplus",
    "zynq",
    "zynquplus",
)


@dataclass(frozen=True)
class _Interface:
    """Ports that an integrator connects as one bus, clock or reset."""

    name: str
    library: str
    kind: str
    ports: Mapping[str, str]
    parameters: Mapping[str, str] = field(default_factory=dict)
    memory_map: str | None = None


def generate_ip_xact(
    module_name: str,
    *,
    vendor: str = "anulum.li",
    library: str = "sc_neurocore",
    version: str = "1.0",
    data_width: int = 16,
    params: dict[str, int] | None = None,
    bus: Literal["axi_lite", "wishbone", "none"] = "none",
    state_vars: Iterable[str] | None = None,
    addr_width: int = 8,
    bus_data_width: int = 32,
    families: Iterable[str] = FPGA_FAMILIES,
) -> str:
    """Return the ``component.xml`` of a neuron module or of its bus wrapper.

    The component names the files ``<module_name>.v`` and, with a bus, the wrapper of
    :func:`~sc_neurocore.hdl_gen.bus_interface.generate_bus_wrapper` in
    ``<module_name>_axi_lite.v`` or ``<module_name>_wb.v``. The wrapper is then the top
    module, and its registers form a memory map.

    Parameters
    ----------
    module_name : str
        Neuron module compiled with ``control_ports=True``; also the name of the IP.
    vendor : str, default="anulum.li"
        Vendor in the identity under which the catalogue lists the IP.
    library : str, default="sc_neurocore"
        Library in that identity.
    version : str, default="1.0"
        Version in that identity.
    data_width : int, default=16
        Bit width of ``I_t`` and of the state outputs.
    params : dict[str, int] | None, default=None
        Bit width by parameter input of the neuron, as the bus wrapper takes them.
    bus : Literal["axi_lite", "wishbone", "none"], default="none"
        Wrapper to describe; ``"none"`` describes the neuron itself. Vivado has no
        Wishbone interface, so the ports of that bus stay single ports.
    state_vars : Iterable[str] | None, default=None
        State names, each an output ``<state>_out``; the single state ``v`` by default.
        A bus wrapper does not lead them out.
    addr_width : int, default=8
        Width of the bus address, as given to the wrapper.
    bus_data_width : int, default=32
        Width of a bus word, as given to the wrapper.
    families : Iterable[str], default=FPGA_FAMILIES
        Device families, by Vivado's names, for which Vivado offers the IP. It refuses
        the block for a part of any other family.

    Returns
    -------
    str
        IP-XACT 1685-2009 text.

    Raises
    ------
    ValueError
        If the bus is unknown, no family is named, or a name or width does not fit the
        module.
    """
    offered = list(families)
    if not offered:
        raise ValueError("name at least one device family, or no part can use the IP")
    module = sanitize_ident(module_name, context="module name")
    given = dict(params or {})
    registers: dict[str, int] = {}
    if bus == "none":
        top, sources = module, [module]
        ports = _neuron_ports(data_width, given, ("v",) if state_vars is None else state_vars)
        interfaces = [_clock("clk", "rst"), _reset("rst", "ACTIVE_HIGH")]
    elif bus in _WRAPPER_SUFFIX:
        top = module + _WRAPPER_SUFFIX[bus]
        sources = [module, top]
        wrapper = generate_bus_wrapper(
            module,
            given,
            bus=bus,
            data_width=data_width,
            addr_width=addr_width,
            bus_data_width=bus_data_width,
        )
        widths = {"ADDR_WIDTH": addr_width, "DATA_WIDTH": bus_data_width}
        ports = parse_module_interface(wrapper, top, params=widths)
        registers = generate_register_map(given, bus_data_width=bus_data_width)
        interfaces = (
            _axi_interfaces(ports, f"{module}_mmap")
            if bus == "axi_lite"
            else [_clock("wb_clk_i", "wb_rst_i"), _reset("wb_rst_i", "ACTIVE_HIGH")]
        )
    else:
        raise ValueError(f"unknown bus {bus!r}: use 'axi_lite', 'wishbone' or 'none'")

    component = Element("spirit:component", {"xmlns:spirit": _SPIRIT, "xmlns:xilinx": _XILINX})
    for tag, text in (
        ("vendor", vendor),
        ("library", library),
        ("name", module),
        ("version", version),
    ):
        _add(component, tag, text)
    _add_interfaces(component, interfaces)
    if registers:
        _add_memory_map(component, f"{module}_mmap", registers, addr_width, bus_data_width)
    _add_model(component, top, ports)
    _add_file_sets(component, sources)
    _add(component, "description", f"Neuron {module}, top module {top}")
    _add_name_of_instance(component, module)
    _add_families(component, offered)
    raw = tostring(component, encoding="unicode")
    pretty_xml: str = parseString(raw).toprettyxml(indent="  ")
    return pretty_xml


def _neuron_ports(
    data_width: int, params: Mapping[str, int], states: Iterable[str]
) -> list[MiterPort]:
    """Return the ports of a neuron module with control ports."""
    ports = [MiterPort(name, 1, False, "input") for name in ("clk", "rst", "en")]
    ports.append(MiterPort("I_t", data_width, True, "input"))
    for name, width in params.items():
        given = sanitize_ident(name, context="parameter name")
        ports.append(MiterPort(given, width, True, "input"))
    ports.append(MiterPort("spike_out", 1, False, "output"))
    for state in states:
        output = equation_ident(state, state=True) + "_out"
        ports.append(MiterPort(output, data_width, True, "output"))
    names = [port.name for port in ports]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"the component would declare a port twice: {repeated}")
    for port in ports:
        if type(port.width) is not int or port.width < 1:
            raise ValueError(
                f"width of {port.name!r} must be a positive integer, got {port.width!r}"
            )
    return ports


def _clock(port: str, reset: str, bus: str | None = None) -> _Interface:
    """Return the clock that drives the reset and the bus."""
    parameters = {"ASSOCIATED_RESET": reset}
    if bus is not None:
        parameters["ASSOCIATED_BUSIF"] = bus
    return _Interface(port, "signal", "clock", {"CLK": port}, parameters)


def _reset(port: str, polarity: str) -> _Interface:
    """Return the reset with the level that resets the circuit."""
    return _Interface(port, "signal", "reset", {"RST": port}, {"POLARITY": polarity})


def _axi_interfaces(ports: Iterable[MiterPort], memory_map: str) -> list[_Interface]:
    """Return the AXI4-Lite slave, its clock and its reset from the wrapper's ports."""
    prefix = "S_AXI_"
    clock, reset = f"{prefix}ACLK", f"{prefix}ARESETN"
    signals = {
        port.name.removeprefix(prefix): port.name
        for port in ports
        if port.name.startswith(prefix) and port.name not in (clock, reset)
    }
    return [
        _Interface("S_AXI", "interface", "aximm", signals, memory_map=memory_map),
        _clock(clock, reset, "S_AXI"),
        _reset(reset, "ACTIVE_LOW"),
    ]


def _add(parent: Element, tag: str, text: str | None = None, **attributes: str) -> Element:
    """Append a SPIRIT element with SPIRIT attributes."""
    names = {f"spirit:{name}": value for name, value in attributes.items()}
    element = SubElement(parent, f"spirit:{tag}", names)
    element.text = text
    return element


def _add_interfaces(component: Element, interfaces: Iterable[_Interface]) -> None:
    """Append the interfaces in the order of elements that the schema prescribes."""
    parent = _add(component, "busInterfaces")
    for interface in interfaces:
        element = _add(parent, "busInterface")
        _add(element, "name", interface.name)
        for tag, name in (
            ("busType", interface.kind),
            ("abstractionType", f"{interface.kind}_rtl"),
        ):
            _add(
                element,
                tag,
                vendor="xilinx.com",
                library=interface.library,
                name=name,
                version="1.0",
            )
        slave = _add(element, "slave")
        if interface.memory_map is not None:
            _add(slave, "memoryMapRef", memoryMapRef=interface.memory_map)
        maps = _add(element, "portMaps")
        for logical, physical in interface.ports.items():
            pair = _add(maps, "portMap")
            _add(_add(pair, "logicalPort"), "name", logical)
            _add(_add(pair, "physicalPort"), "name", physical)
        if interface.parameters:
            parameters = _add(element, "parameters")
            for name, value in interface.parameters.items():
                parameter = _add(parameters, "parameter")
                _add(parameter, "name", name)
                identity = f"BUSIFPARAM_VALUE.{interface.name}.{name}".upper()
                _add(parameter, "value", value, id=identity)


def _add_memory_map(
    component: Element, name: str, registers: Mapping[str, int], addr_width: int, width: int
) -> None:
    """Append the registers that the bus reaches."""
    memory = _add(_add(component, "memoryMaps"), "memoryMap")
    _add(memory, "name", name)
    block = _add(memory, "addressBlock")
    _add(block, "name", "registers")
    _add(block, "baseAddress", "0x0", format="bitString", bitStringLength="1")
    _add(block, "range", str(max(_LEAST_RANGE, 1 << addr_width)), format="long")
    _add(block, "width", str(width), format="long")
    _add(block, "usage", "register")
    for register, offset in registers.items():
        element = _add(block, "register")
        _add(element, "name", register)
        _add(element, "addressOffset", f"0x{offset:X}")
        _add(element, "size", str(width), format="long")
        _add(element, "access", "read-only" if register == "SPIKE_COUNT" else "read-write")


def _add_model(component: Element, top: str, ports: Iterable[MiterPort]) -> None:
    """Append the views of the top module and its ports."""
    model = _add(component, "model")
    views = _add(model, "views")
    for view in _VIEWS:
        element = _add(views, "view")
        _add(element, "name", f"xilinx_{view}")
        _add(element, "envIdentifier", f":vivado.xilinx.com:{view}")
        _add(element, "language", "verilog")
        _add(element, "modelName", top)
        _add(_add(element, "fileSetRef"), "localName", f"xilinx_{view}_view_fileset")
    parent = _add(model, "ports")
    for port in ports:
        element = _add(parent, "port")
        _add(element, "name", port.name)
        wire = _add(element, "wire")
        _add(wire, "direction", "in" if port.direction == "input" else "out")
        if port.width > 1:
            vector = _add(wire, "vector")
            _add(vector, "left", str(port.width - 1), format="long")
            _add(vector, "right", "0", format="long")


def _add_file_sets(component: Element, sources: Iterable[str]) -> None:
    """Append the Verilog files of both views."""
    parent = _add(component, "fileSets")
    files = [f"{source}.v" for source in sources]
    for view in _VIEWS:
        element = _add(parent, "fileSet")
        _add(element, "name", f"xilinx_{view}_view_fileset")
        for name in files:
            file = _add(element, "file")
            _add(file, "name", name)
            _add(file, "fileType", "verilogSource")


def _add_name_of_instance(component: Element, module: str) -> None:
    """Append the parameter without which Vivado drops the block from a saved design."""
    parameter = _add(_add(component, "parameters"), "parameter")
    _add(parameter, "name", "Component_Name")
    _add(parameter, "value", module, resolve="user", id="PARAM_VALUE.Component_Name")


def _add_families(component: Element, families: Iterable[str]) -> None:
    """Append the device families, which only an extension of Vivado can name."""
    extensions = _add(component, "vendorExtensions")
    parent = SubElement(SubElement(extensions, "xilinx:coreExtensions"), "xilinx:supportedFamilies")
    for family in families:
        SubElement(parent, "xilinx:family", {"xilinx:lifeCycle": "Pre-Production"}).text = family
