# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Generates SPICE netlists for Memristive Crossbars

"""Write SPICE netlists of memristive crossbars."""

from typing import Any
import logging
import numpy as np

logger = logging.getLogger(__name__)


class SpiceGenerator:
    """Generate SPICE netlists of memristive crossbars."""

    @staticmethod
    def generate_crossbar(weights: np.ndarray[Any, Any], filename: str) -> None:
        """Write the netlist of one crossbar.

        Every input source is at 0 V, so set the inputs and add an analysis before a simulation.

        Parameters
        ----------
        weights : np.ndarray[Any, Any]
            Matrix of rows and columns with values from 0 to 1, which become conductances from
            1 uS to 100 uS.
        filename : str
            Path of the netlist.

        Raises
        ------
        ValueError
            The weights are no matrix, or one of them is outside 0 to 1 or not a number. Outside
            that range a conductance would be none of a device, and below it even negative.
        """
        if weights.ndim != 2:
            raise ValueError(f"weights must be a matrix, got {weights.ndim} dimensions")
        if not np.all((weights >= 0) & (weights <= 1)):
            raise ValueError("every weight must lie between 0 and 1")
        rows, cols = weights.shape
        g_on = 100e-6  # 100 uS (10 kOhm)
        g_off = 1e-6  # 1 uS (1 MOhm)

        netlist = f"* Memristor Crossbar {rows}x{cols}\n"
        netlist += ".PARAM VDD=1.0\n\n"

        # Inputs
        for r in range(rows):
            netlist += f"Vin_{r} in_{r} 0 DC 0.0\n"

        # Memristors
        for r in range(rows):
            for c in range(cols):
                w = weights[r, c]
                g = g_off + w * (g_on - g_off)
                r_val = 1.0 / g
                netlist += f"R_{r}_{c} in_{r} out_{c} {r_val:.2f}\n"

        # Outputs (current sensing ideally, here just nodes)
        # Add load resistors
        for c in range(cols):
            netlist += f"Rload_{c} out_{c} 0 1k\n"

        netlist += "\n.END\n"

        with open(filename, "w", encoding="utf-8") as f:
            f.write(netlist)
        logger.info("SPICE Netlist saved to %s", filename)
