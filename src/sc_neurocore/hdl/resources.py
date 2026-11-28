# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed baseline HDL resources

"""Access to baseline HDL primitives shipped inside SC-NeuroCore wheels."""

from __future__ import annotations

from importlib.resources import files
import sys

if sys.version_info >= (3, 11):
    from importlib.resources.abc import Traversable
else:  # pragma: no cover - import path exercised only on Python < 3.11
    from importlib.abc import Traversable

BASELINE_PRIMITIVE_RTL: tuple[str, ...] = (
    "sc_bitstream_encoder.v",
    "sc_bitstream_synapse.v",
    "sc_dense_layer_core.v",
    "sc_dense_matrix_layer.v",
    "sc_dotproduct_to_current.v",
    "sc_firing_rate_bank.v",
    "sc_lif_neuron.v",
    "sc_dcls_layer_core.v",
    "sc_dcls_tent_kernel.v",
    "sc_dcls_axonal_delay.v",
    "sc_graph_forward.v",
    "sc_softmax_attention.v",
    "sc_kuramoto_step.v",
)
_BASELINE_PRIMITIVE_SET = frozenset(BASELINE_PRIMITIVE_RTL)


def list_baseline_primitive_rtl() -> tuple[str, ...]:
    """Return the static baseline Verilog primitives bundled with the wheel.

    Returns
    -------
    tuple of str
        Allowed resource names, including dense, delay and constant-vector kernel cores.
    """
    return BASELINE_PRIMITIVE_RTL


def baseline_primitive_path(name: str, *, ice40: bool = False) -> Traversable:
    """Return an importlib resource handle for a known baseline primitive.

    Parameters
    ----------
    name : str
        Filename from :func:`list_baseline_primitive_rtl`.
    ice40 : bool
        Select the iCE40 implementation of the Dense matrix primitive.

    Returns
    -------
    Traversable
        Existing resource within the installed package.

    Raises
    ------
    ValueError
        The name is not in the primitive catalogue.
    FileNotFoundError
        A catalogued primitive is absent from this installation.
    """
    if name not in _BASELINE_PRIMITIVE_SET:
        raise ValueError(f"Unknown baseline HDL primitive: {name!r}")
    directory = files("sc_neurocore.hdl.primitives")
    if ice40 and name == "sc_dense_matrix_layer.v":
        directory = directory.joinpath("ice40")
    resource = directory.joinpath(name)
    if not resource.is_file():
        raise FileNotFoundError(f"Missing packaged HDL primitive: {name}")
    return resource


def baseline_primitive_text(name: str, *, ice40: bool = False) -> str:
    """Read a known baseline primitive as UTF-8 text.

    Parameters
    ----------
    name : str
        Filename from :func:`list_baseline_primitive_rtl`.
    ice40 : bool
        Read the iCE40 implementation of the Dense matrix primitive.

    Returns
    -------
    str
        The complete synthesizable Verilog source.

    Raises
    ------
    ValueError
        The name is not in the primitive catalogue.
    FileNotFoundError
        The primitive is missing from this installation.
    """
    return baseline_primitive_path(name, ice40=ice40).read_text(encoding="utf-8")
