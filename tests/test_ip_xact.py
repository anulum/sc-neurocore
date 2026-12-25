# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the IP-XACT description of a neuron

"""Compare the IP-XACT component with the circuits and registers that it describes."""

from __future__ import annotations

import contextlib
import importlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element

import pytest

import sc_neurocore.hdl_gen as hdl_gen
from sc_neurocore.hdl_gen.bus_interface import (
    BusProtocol,
    generate_bus_wrapper,
    generate_register_map,
)
from sc_neurocore.hdl_gen.ip_xact import FPGA_FAMILIES, generate_ip_xact
from tests.wrapped_neuron_support import CompiledNeuron, adapting, leaky
from tools.host_limits import time_limit

_fromstring = importlib.import_module("defusedxml.ElementTree").fromstring
_SPACES = {
    "s": "http://www.spiritconsortium.org/XMLSchema/SPIRIT/1685-2009",
    "x": "http://www.xilinx.com",
}
_GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guides" / "soc_integration_guide.md"
_SUFFIX = {"axi_lite": "_axi_lite", "wishbone": "_wb"}

# The sequences of elements in the schema of IP-XACT 1685-2009, as far as they are used.
_ORDER = {
    "component": "vendor library name version busInterfaces memoryMaps model fileSets "
    "description parameters vendorExtensions",
    "busInterface": "name busType abstractionType slave portMaps parameters",
    "portMap": "logicalPort physicalPort",
    "memoryMap": "name addressBlock",
    "addressBlock": "name baseAddress range width usage register",
    "register": "name addressOffset size access",
    "model": "views ports",
    "view": "name envIdentifier language modelName fileSetRef",
    "port": "name wire",
    "wire": "direction vector",
    "vector": "left right",
    "fileSet": "name file",
    "file": "name fileType",
    "parameter": "name value",
}


def _parsed(module_name: str = "sc_lif", **options: Any) -> Element:
    """Return the root of the generated component."""
    root: Element = _fromstring(generate_ip_xact(module_name, **options))
    return root


def _texts(root: Element, path: str) -> list[str]:
    """Return the texts of the elements at a path without prefixes."""
    steps = "/".join(step if step in (".", "") else f"s:{step}" for step in path.split("/"))
    return [element.text or "" for element in root.findall(steps, _SPACES)]


def _ports(root: Element) -> dict[str, tuple[str, int]]:
    """Return direction and width of every port."""
    found = {}
    for port in root.findall("s:model/s:ports/s:port", _SPACES):
        (name,), (direction,) = _texts(port, "name"), _texts(port, "wire/direction")
        left = _texts(port, "wire/vector/left")
        assert _texts(port, "wire/vector/right") == ["0"] * len(left)
        found[name] = (direction, int(left[0]) + 1 if left else 1)
    return found


def _interfaces(root: Element) -> dict[str, tuple[str, dict[str, str], dict[str, str]]]:
    """Return kind, port map and parameters of every bus interface."""
    found = {}
    for interface in root.findall("s:busInterfaces/s:busInterface", _SPACES):
        kinds = [interface.find(f"s:{tag}", _SPACES) for tag in ("busType", "abstractionType")]
        kind, abstraction = (
            {name.split("}")[1]: value for name, value in element.items()}
            for element in kinds
            if element is not None
        )
        assert abstraction == {**kind, "name": f"{kind['name']}_rtl"}
        logical = _texts(interface, "portMaps/portMap/logicalPort/name")
        physical = _texts(interface, "portMaps/portMap/physicalPort/name")
        names = _texts(interface, "parameters/parameter/name")
        values = _texts(interface, "parameters/parameter/value")
        found[_texts(interface, "name")[0]] = (
            "{vendor}:{library}:{name}:{version}".format(**kind),
            dict(zip(logical, physical, strict=True)),
            dict(zip(names, values, strict=True)),
        )
    return found


def _package(directory: Path, neuron: CompiledNeuron, bus: str) -> tuple[Element, str]:
    """Write the circuits of a component and return it with the name of its top module."""
    widths = neuron.ports.parameter_widths
    (directory / f"{neuron.name}.v").write_text(neuron.verilog, encoding="utf-8")
    top = neuron.name
    if bus in _SUFFIX:
        top += _SUFFIX[bus]
        protocol: BusProtocol = "axi_lite" if bus == "axi_lite" else "wishbone"
        wrapper = generate_bus_wrapper(neuron.name, widths, bus=protocol)
        (directory / f"{top}.v").write_text(wrapper, encoding="utf-8")
    states = neuron.ports.states
    return _parsed(neuron.name, params=widths, bus=bus, state_vars=states), top


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys reads the ports of the circuit")
@pytest.mark.parametrize("bus", ["none", "axi_lite", "wishbone"])
@pytest.mark.parametrize("neuron", [leaky("E_L", "tau_m"), adapting()], ids=lambda n: n.name)
def test_the_ports_are_those_of_the_circuit(
    tmp_path: Path, neuron: CompiledNeuron, bus: str
) -> None:
    """Yosys builds the top module from the listed files and finds the described ports."""
    root, top = _package(tmp_path, neuron, bus)
    sources = _texts(root, "fileSets/fileSet/file/name")
    assert sorted(set(sources)) == sorted(path.name for path in tmp_path.glob("*.v"))
    assert _texts(root, "model/views/view/modelName") == [top, top]
    script = f"read_verilog {' '.join(sorted(set(sources)))}; hierarchy -check -top {top}; proc"
    subprocess.run(
        ["yosys", "-q", "-p", f"{script}; write_json ports.json"],
        cwd=tmp_path,
        check=True,
        timeout=time_limit(120),
    )
    modules = json.loads((tmp_path / "ports.json").read_text(encoding="utf-8"))["modules"]
    circuit = {
        name: (port["direction"].removesuffix("put"), len(port["bits"]))
        for name, port in modules[top]["ports"].items()
    }
    assert _ports(root) == circuit


@pytest.mark.parametrize("bus", ["none", "axi_lite", "wishbone"])
def test_the_elements_follow_the_schema(bus: str) -> None:
    """Every element has its children in the order that the schema prescribes."""
    root = _parsed(params={"P_E_L": 16}, bus=bus)
    checked = set()
    for element in root.iter():
        space, tag = element.tag[1:].split("}")
        if space == _SPACES["s"] and tag in _ORDER:
            order = _ORDER[tag].split()
            places = [order.index(child.tag.split("}")[1]) for child in element]
            assert places == sorted(places), tag
            checked.add(tag)
    assert checked >= {"component", "busInterface", "view", "port", "fileSet", "parameter"}
    assert ("register" in checked) == (bus != "none")


@pytest.mark.parametrize("bus", ["none", "axi_lite", "wishbone"])
def test_every_reference_names_something(bus: str) -> None:
    """Interfaces map ports of the module, and views and slaves name parts of the component."""
    root = _parsed(params={"P_E_L": 16}, bus=bus)
    ports, interfaces = _ports(root), _interfaces(root)
    for kind, mapped, parameters in interfaces.values():
        assert mapped and set(mapped.values()) <= set(ports), kind
        assert parameters.get("ASSOCIATED_RESET", "RST") in {"RST", *interfaces}
        assert parameters.get("ASSOCIATED_BUSIF", "S_AXI") in {"S_AXI", *interfaces}
    sets = _texts(root, "fileSets/fileSet/name")
    assert _texts(root, "model/views/view/fileSetRef/localName") == sets
    path = "s:busInterfaces/s:busInterface/s:slave/s:memoryMapRef"
    maps = [
        element.get(f"{{{_SPACES['s']}}}memoryMapRef") for element in root.findall(path, _SPACES)
    ]
    assert maps == (_texts(root, "memoryMaps/memoryMap/name") if bus == "axi_lite" else [])
    assert _texts(root, "model/views/view/envIdentifier") == [
        ":vivado.xilinx.com:synthesis",
        ":vivado.xilinx.com:simulation",
    ]
    assert set(_texts(root, "model/views/view/language")) == {"verilog"}
    assert set(_texts(root, "fileSets/fileSet/file/fileType")) == {"verilogSource"}


def test_the_neuron_has_a_clock_and_a_reset() -> None:
    """The reset of a neuron is active high and belongs to its clock."""
    assert _interfaces(_parsed()) == {
        "clk": (
            "xilinx.com:signal:clock:1.0",
            {"CLK": "clk"},
            {"ASSOCIATED_RESET": "rst"},
        ),
        "rst": (
            "xilinx.com:signal:reset:1.0",
            {"RST": "rst"},
            {"POLARITY": "ACTIVE_HIGH"},
        ),
    }


def test_the_axi_wrapper_is_one_slave() -> None:
    """All its AXI signals form one interface with the clock and the active-low reset."""
    interfaces = _interfaces(_parsed(bus="axi_lite"))
    channels = "AWADDR AWVALID AWREADY WDATA WSTRB WVALID WREADY BRESP BVALID BREADY "
    channels += "ARADDR ARVALID ARREADY RDATA RRESP RVALID RREADY"
    kind, mapped, parameters = interfaces.pop("S_AXI")
    assert (kind, parameters) == ("xilinx.com:interface:aximm:1.0", {})
    assert mapped == {name: f"S_AXI_{name}" for name in channels.split()}
    assert interfaces == {
        "S_AXI_ACLK": (
            "xilinx.com:signal:clock:1.0",
            {"CLK": "S_AXI_ACLK"},
            {"ASSOCIATED_RESET": "S_AXI_ARESETN", "ASSOCIATED_BUSIF": "S_AXI"},
        ),
        "S_AXI_ARESETN": (
            "xilinx.com:signal:reset:1.0",
            {"RST": "S_AXI_ARESETN"},
            {"POLARITY": "ACTIVE_LOW"},
        ),
    }


def test_the_wishbone_wrapper_keeps_single_ports() -> None:
    """Only its clock and its active-high reset are interfaces."""
    root = _parsed(bus="wishbone")
    assert {name: found[1:] for name, found in _interfaces(root).items()} == {
        "wb_clk_i": ({"CLK": "wb_clk_i"}, {"ASSOCIATED_RESET": "wb_rst_i"}),
        "wb_rst_i": ({"RST": "wb_rst_i"}, {"POLARITY": "ACTIVE_HIGH"}),
    }
    assert {"wb_adr_i", "wb_dat_o", "wb_ack_o"} <= set(_ports(root))


@pytest.mark.parametrize("bus", ["axi_lite", "wishbone"])
@pytest.mark.parametrize("width", [32, 64])
def test_the_memory_map_holds_the_registers(bus: str, width: int) -> None:
    """Names and offsets are those of the driver, and only the counter cannot be written."""
    params = {"P_E_L": 16, "P_TAU_M": 16}
    root = _parsed(params=params, bus=bus, bus_data_width=width)
    block = "memoryMaps/memoryMap/addressBlock"
    names = _texts(root, f"{block}/register/name")
    offsets = [int(text, 16) for text in _texts(root, f"{block}/register/addressOffset")]
    expected = generate_register_map(params, bus_data_width=width)
    assert dict(zip(names, offsets, strict=True)) == expected
    access = dict(zip(names, _texts(root, f"{block}/register/access"), strict=True))
    assert access.pop("SPIKE_COUNT") == "read-only"
    assert set(access.values()) == {"read-write"}
    assert {*_texts(root, f"{block}/register/size"), *_texts(root, f"{block}/width")} == {
        str(width)
    }
    assert _texts(root, f"{block}/baseAddress") == ["0x0"]


@pytest.mark.parametrize(("addr_width", "size"), [(8, 4096), (12, 4096), (16, 65536)])
def test_the_block_of_addresses_covers_the_bus(addr_width: int, size: int) -> None:
    """An interconnect gives a slave 4 KiB or, for a wider address, all of its range."""
    root = _parsed(bus="axi_lite", addr_width=addr_width)
    assert _texts(root, "memoryMaps/memoryMap/addressBlock/range") == [str(size)]
    assert _ports(root)["S_AXI_AWADDR"] == ("in", addr_width)


def test_a_wide_neuron_needs_a_wide_bus() -> None:
    """A neuron of 40 bits fits the wrapper of a 64-bit bus."""
    ports = _ports(_parsed(bus="axi_lite", data_width=40, bus_data_width=64))
    assert (ports["S_AXI_WDATA"], ports["S_AXI_WSTRB"]) == (("in", 64), ("in", 8))


def test_default_component_is_wellformed_and_carries_default_identity() -> None:
    """A bare call yields parseable XML with the documented default identity."""
    xml = generate_ip_xact("sc_lif")
    assert xml.startswith('<?xml version="1.0" ?>')
    root = _fromstring(xml)
    assert root.tag == f"{{{_SPACES['s']}}}component"
    identity = [_texts(root, field)[0] for field in ("vendor", "library", "name", "version")]
    assert identity == ["anulum.li", "sc_neurocore", "sc_lif", "1.0"]


@pytest.mark.parametrize("bus", ["none", "axi_lite"])
def test_custom_identity_is_reflected_verbatim(bus: str) -> None:
    """The IP keeps the name of the neuron when its wrapper is the top module."""
    root = _parsed(
        "sc_izhikevich", vendor="example.org", library="custom_lib", version="2.3", bus=bus
    )
    identity = [_texts(root, field)[0] for field in ("vendor", "library", "name", "version")]
    assert identity == ["example.org", "custom_lib", "sc_izhikevich", "2.3"]


@pytest.mark.parametrize("data_width", [1, 4, 8, 16, 24, 32])
def test_the_ports_of_a_neuron_follow_its_width(data_width: int) -> None:
    """The current and the state ``v`` have the width of the data, the others one bit."""
    assert _ports(_parsed(data_width=data_width)) == {
        "clk": ("in", 1),
        "rst": ("in", 1),
        "en": ("in", 1),
        "I_t": ("in", data_width),
        "spike_out": ("out", 1),
        "v_out": ("out", data_width),
    }


def test_a_port_of_one_bit_has_no_range() -> None:
    """A clock, an enable or a one-bit current is a scalar, not a vector of one bit."""
    root = _parsed(data_width=1)
    assert root.findall("s:model/s:ports/s:port/s:wire/s:vector", _SPACES) == []


def test_parameters_and_states_are_ports() -> None:
    """A parameter is an input of its own width, and every state leads out."""
    ports = _ports(_parsed(params={"P_E_L": 12, "P_TAU_M": 20}, state_vars=["v", "w"]))
    assert (ports["P_E_L"], ports["P_TAU_M"]) == (("in", 12), ("in", 20))
    assert (ports["v_out"], ports["w_out"]) == (("out", 16), ("out", 16))


def test_the_instance_has_a_name_of_its_own() -> None:
    """Vivado drops a block without this parameter when it saves the design."""
    root = _parsed()
    assert _texts(root, "parameters/parameter/name") == ["Component_Name"]
    (value,) = root.findall("s:parameters/s:parameter/s:value", _SPACES)
    attributes = {name.split("}")[1]: text for name, text in value.items()}
    assert attributes == {"resolve": "user", "id": "PARAM_VALUE.Component_Name"}
    assert value.text == "sc_lif"


def _families(root: Element) -> list[str]:
    """Return the device families for which the IP is offered."""
    found = root.findall(".//x:coreExtensions/x:supportedFamilies/x:family", _SPACES)
    return [element.text or "" for element in found]


def test_the_families_are_offered() -> None:
    """Vivado refuses the block for a part of a family that is not named."""
    assert _families(_parsed()) == list(FPGA_FAMILIES)
    assert {"artix7", "zynq", "zynquplus"} <= set(FPGA_FAMILIES)
    assert _families(_parsed(families=["versalaicore"])) == ["versalaicore"]


def test_no_parameters_equal_an_empty_map() -> None:
    """Both stand for a neuron without parameter inputs."""
    assert generate_ip_xact("sc_lif", params={}) == generate_ip_xact("sc_lif")


def test_generation_is_deterministic() -> None:
    """Identical arguments produce identical text."""
    params = {"A": 1, "B": 2}
    first, second = (
        generate_ip_xact("sc_lif", data_width=12, params=params, bus="axi_lite") for _ in range(2)
    )
    assert first == second


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"bus": "avalon"}, "unknown bus 'avalon'"),
        ({"data_width": 0}, "width of 'I_t' must be a positive integer, got 0"),
        ({"data_width": 8.0}, "width of 'I_t' must be a positive integer"),
        ({"params": {"P_E_L": 0}}, "width of 'P_E_L' must be a positive integer, got 0"),
        ({"params": {"en": 16}}, "declare a port twice: ['en']"),
        ({"state_vars": ["v", "v"]}, "declare a port twice: ['v_out']"),
        ({"params": {"P_E_L": 0}, "bus": "axi_lite"}, "P_E_L"),
        ({"bus": "axi_lite", "addr_width": 2}, "addr_width=2 cannot address 12"),
        ({"bus": "axi_lite", "data_width": 40}, "between 1 and bus_data_width (32)"),
        ({"families": []}, "at least one device family"),
    ],
)
def test_a_module_that_cannot_exist_is_refused(options: dict[str, Any], reason: str) -> None:
    """The message names the bus, the port or the width."""
    with pytest.raises(ValueError, match=re.escape(reason)):
        generate_ip_xact("sc_lif", **options)


def test_generate_ip_xact_is_exported_from_the_package() -> None:
    """The generator is exported at the ``hdl_gen`` package level, like its siblings."""
    assert "generate_ip_xact" in hdl_gen.__all__
    assert hdl_gen.generate_ip_xact is generate_ip_xact


def test_the_guide_writes_the_files_that_its_component_names(tmp_path: Path) -> None:
    """The folder of the guide is complete, and its ports are those of the guide's neuron."""
    text = _GUIDE.read_text(encoding="utf-8")
    names: dict[str, Any] = {}
    with contextlib.chdir(tmp_path):
        for heading in (
            "Bus Interface Generation",
            "IP-XACT Packaging (Vivado IP Integrator)",
        ):
            section = text.split(f"\n## {heading}\n")[1].split("\n## ")[0]
            for block in re.findall(r"^```python\n(.*?)^```$", section, re.M | re.S):
                exec(compile(block, "guide", "exec"), names)
    root = _fromstring((tmp_path / "ip" / "component.xml").read_text(encoding="utf-8"))
    for name in _texts(root, "fileSets/fileSet/file/name"):
        assert (tmp_path / "ip" / name).read_text(encoding="utf-8") == (tmp_path / name).read_text(
            encoding="utf-8"
        )
    (top,) = set(_texts(root, "model/views/view/modelName"))
    assert f"module {top}" in (tmp_path / "ip" / f"{top}.v").read_text(encoding="utf-8")
    registers = _texts(root, "memoryMaps/memoryMap/addressBlock/register/name")
    assert registers == list(names["rmap"])
