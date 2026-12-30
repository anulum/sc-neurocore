# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The fixed-point formats Studio offers a model

"""The fixed-point formats Studio compiles a catalogue model at.

Studio offers :data:`STUDIO_Q_FORMATS`, the word geometries every Studio stage
handles: the RTL compile, the generated bit-true C kernel (words up to 32 bits)
and the co-simulation harness. A format is offered for a model only when the
model's neuron is representable in it, as
:func:`~sc_neurocore.compiler.hardware_numeric_contract.hardware_numeric_contract`
decides; the compile refuses any other format.
"""

from __future__ import annotations

from typing import Final

from sc_neurocore.compiler.hardware_numeric_contract import (
    HardwareNumericContract,
    hardware_numeric_contract,
)
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.neurons.universal_dsl import UniversalNeuron

DEFAULT_FUNCTION_LOWERING: Final = "v2"
"""New catalogue circuits use function units unless the request selects tables."""

STUDIO_Q_FORMATS: tuple[str, ...] = ("Q8.8", "Q16.16")
"""The candidate formats, smallest word first."""


def studio_numeric_contracts(neuron: UniversalNeuron) -> dict[str, HardwareNumericContract]:
    """Return the hardware numeric contract of ``neuron`` at every candidate format.

    Parameters
    ----------
    neuron : UniversalNeuron
        The instantiated schema neuron Studio would compile.

    Returns
    -------
    dict[str, HardwareNumericContract]
        Contract with the default function units for each candidate in
        :data:`STUDIO_Q_FORMATS` order. Compilation checks the actual choice.
    """
    equation_neuron = neuron.to_equation_neuron()
    return {
        label: hardware_numeric_contract(
            equation_neuron, QFormat.from_string(label), function_lowering=DEFAULT_FUNCTION_LOWERING
        )
        for label in STUDIO_Q_FORMATS
    }


def bit_true_mirrored(schema_name: str, integrator: str, q_format: str) -> bool:
    """Return whether a generated bit-true C kernel mirrors the schema's RTL.

    Parameters
    ----------
    schema_name : str
        Schema name of the catalogue model.
    integrator : str
        Method to apply to the schema before checking for a C kernel.
    q_format : str
        Fixed-point layout to check, such as ``Q16.16``.

    Returns
    -------
    bool
        Whether the C kernel supports the arithmetic of this method and
        format with the default function units. This check runs no simulation.

    Raises
    ------
    ValueError
        The Q-format is malformed.
    """
    neuron = UniversalNeuron.from_schema(schema_name, method_override=integrator)
    contract = hardware_numeric_contract(
        neuron.to_equation_neuron(),
        QFormat.from_string(q_format),
        function_lowering=DEFAULT_FUNCTION_LOWERING,
    )
    return contract.arithmetic is not None


__all__ = [
    "DEFAULT_FUNCTION_LOWERING",
    "STUDIO_Q_FORMATS",
    "bit_true_mirrored",
    "studio_numeric_contracts",
]
