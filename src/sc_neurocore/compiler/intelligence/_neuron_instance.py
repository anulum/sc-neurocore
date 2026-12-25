# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neuron instance inside a generated wrapper

"""Name the ports of the neuron module that a wrapper instantiates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ...hdl_gen._ident import equation_ident, sanitize_ident

_FIXED_PORTS = ("clk", "rst", "en", "I_t", "spike_out")


@dataclass(frozen=True, slots=True)
class WrappedNeuron:
    """A module compiled with ``control_ports=True`` as a wrapper sees it.

    Attributes
    ----------
    module : str
        Name of the neuron module.
    data_width : int
        Bit width of ``I_t`` and of every state output.
    states : tuple[str, ...]
        State names, without ``_out``.
    params : Mapping[str, int]
        Bit width of every parameter input.
    """

    module: str
    data_width: int
    states: tuple[str, ...]
    params: Mapping[str, int]

    @property
    def word(self) -> str:
        """Return the type and range of a signed word of the neuron."""
        return f"signed [{self.data_width - 1}:0]"

    def inputs(self) -> list[str]:
        """Return the declarations of the current and the parameter inputs."""
        return [
            f"    input  wire {self.word} I_t,",
            *(
                f"    input  wire signed [{width - 1}:0] {name},"
                for name, width in self.params.items()
            ),
        ]

    def instance(
        self,
        name: str,
        *,
        clock: str,
        enable: str,
        current: str,
        suffix: str,
        param_suffix: str = "",
    ) -> list[str]:
        """Return the instance ``name`` and the wires that carry its outputs.

        Parameters
        ----------
        name : str
            Instance name.
        clock : str
            Signal of the wrapper that drives ``clk``.
        enable : str
            Signal that drives ``en``.
        current : str
            Signal that drives ``I_t``.
        suffix : str
            Ends the name of every wire, ``<state><suffix>`` and ``spike<suffix>``.
        param_suffix : str, default=""
            Ends the name of the signal behind every parameter input.

        Returns
        -------
        list[str]
            Lines of Verilog.
        """
        connections = [f".clk({clock})", ".rst(rst)", f".en({enable})", f".I_t({current})"]
        connections += [f".{name}({name}{param_suffix})" for name in self.params]
        connections += [f".{state}_out({state}{suffix})" for state in self.states]
        connections.append(f".spike_out(spike{suffix})")
        return [
            *(f"    wire {self.word} {state}{suffix};" for state in self.states),
            f"    wire spike{suffix};",
            f"    {self.module} {name} (",
            ",\n".join(f"        {connection}" for connection in connections),
            "    );",
        ]


def wrapped_neuron(
    module_name: str,
    data_width: int,
    state_vars: Iterable[str] | None,
    params: Mapping[str, int] | None,
    *,
    own: Iterable[str],
    suffixes: Iterable[str],
) -> WrappedNeuron:
    """Check the names and widths that a caller gives for a neuron module.

    Parameters
    ----------
    module_name : str
        Name of the neuron module.
    data_width : int
        Bit width of the current and the states.
    state_vars : Iterable[str] | None
        State names; ``None`` stands for the single state ``v``.
    params : Mapping[str, int] | None
        Bit width by parameter input.
    own : Iterable[str]
        Ports, signals and instances that the wrapper declares itself.
    suffixes : Iterable[str]
        Suffixes that it passes to :meth:`WrappedNeuron.instance`.

    Returns
    -------
    WrappedNeuron
        The names as Verilog identifiers.

    Raises
    ------
    ValueError
        If a width is not a positive integer, a name is no identifier, no state is
        given or a name would be declared twice.
    """
    given = dict(params or {})
    for name, width in (("data_width", data_width), *given.items()):
        if type(width) is not int or width < 1:
            raise ValueError(f"width of {name!r} must be a positive integer, got {width!r}")
    states = tuple(
        equation_ident(state, state=True)
        for state in (("v",) if state_vars is None else state_vars)
    )
    if not states:
        raise ValueError("a neuron module has at least one state")
    names = [sanitize_ident(name, context="parameter name") for name in given]
    declared = [*_FIXED_PORTS, *own, *names, *(f"{state}_out" for state in states)]
    declared += [f"{wire}{suffix}" for suffix in suffixes for wire in (*states, "spike")]
    repeated = sorted({name for name in declared if declared.count(name) > 1})
    if repeated:
        raise ValueError(f"the wrapper would declare a name twice: {repeated}")
    return WrappedNeuron(
        module=sanitize_ident(module_name, context="module name"),
        data_width=data_width,
        states=states,
        params=dict(zip(names, given.values(), strict=True)),
    )
