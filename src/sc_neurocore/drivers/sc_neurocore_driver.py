# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Driver of the PYNQ-Z2 overlay

"""Load the overlay of the PYNQ-Z2 board and write the parameters of its layers."""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class RealityHardwareError(ImportError):
    """Raised when physical hardware is required but missing."""

    pass


class SC_NeuroCore_Driver:
    """Drive the sc-neurocore FPGA overlay on PYNQ-Z2.

    This driver enforces 'Reality Checks'. It will NOT run on standard x86 CPUs
    unless explicitly in 'EMULATION' mode.

    Parameters
    ----------
    bitstream_path : str, default="sc_neurocore.bit"
        Path to the ``.bit`` file for HARDWARE mode.
    mode : str, default="HARDWARE"
        ``'HARDWARE'`` or ``'EMULATION'``.
    seed : int, default=42
        Per-instance RNG seed used by EMULATION ``run_step`` so
        successive calls are deterministic given the same seed.
        Two drivers built with the same seed produce identical
        output sequences.

    Raises
    ------
    ValueError
        If the mode is neither of the two.
    """

    def __init__(
        self,
        bitstream_path: str = "sc_neurocore.bit",
        mode: str = "HARDWARE",
        seed: int = 42,
    ) -> None:
        self.mode = mode
        self.overlay = None
        self.dma = None
        self.bitstream_path = bitstream_path
        self._rng = np.random.default_rng(seed)

        if self.mode == "HARDWARE":
            self._connect_to_fpga()
        elif self.mode == "EMULATION":
            logger.warning(
                "Running in EMULATION mode. Results may not reflect quantum stochasticity."
            )
        else:
            raise ValueError("Invalid mode. Use 'HARDWARE' or 'EMULATION'.")

    def _connect_to_fpga(self) -> None:
        """Load the overlay and turn every failure into one refusal.

        Raises
        ------
        RealityHardwareError
            If the library, the bitstream or the expected layer is missing.
        """
        try:
            self._load_overlay()
        except ImportError:
            logger.error("PYNQ library not found.")
            raise RealityHardwareError(
                "CRITICAL: PYNQ library missing. This code must run on a Xilinx Zynq SoC (PYNQ-Z2/Z1). "
                "If you are on x86, set mode='EMULATION'."
            )
        except (FileNotFoundError, OSError, RuntimeError) as e:
            logger.error(f"FPGA Connection Failed: {e}")
            raise RealityHardwareError(f"Hardware initialization failed: {e}")

    def _load_overlay(self) -> None:
        """Load the PYNQ libraries and flash the bitstream.

        Raises
        ------
        FileNotFoundError
            If the bitstream is neither at its path nor among the installed overlays.
        SCHardwareError
            If the bitstream does not contain the expected layer.
        """
        from pynq import Overlay, allocate  # type: ignore[import-not-found]  # noqa: F401

        if not os.path.exists(self.bitstream_path):
            # Look in standard install location if not local
            fallback_path = f"/usr/local/lib/pynq/overlays/sc_neurocore/{self.bitstream_path}"
            if os.path.exists(fallback_path):
                self.bitstream_path = fallback_path
            else:
                raise FileNotFoundError(f"Bitstream not found at {self.bitstream_path}")

        logger.info(f"Loading bitstream: {self.bitstream_path}")
        self.overlay = Overlay(self.bitstream_path)

        # Check for specific IP blocks to verify it's the right bitstream
        if not hasattr(self.overlay, "scpn_layer_1_0"):
            from sc_neurocore.exceptions import SCHardwareError

            raise SCHardwareError("Loaded bitstream does not contain SCPN Layer 1 IP.")

        logger.info("FPGA Overlay loaded successfully.")

    def write_layer_params(self, layer_id: int, params: dict[str, float]) -> None:
        """Write parameters to a specific layer's AXI-Lite registers.

        Parameters
        ----------
        layer_id : int
            Number of the layer in the overlay.
        params : dict[str, float]
            ``"gain"`` and ``"threshold"``; other names are ignored.

        Raises
        ------
        ValueError
            If the overlay has no such layer.
        """
        if self.mode == "EMULATION":
            logger.debug(f"Emulating write to Layer {layer_id}: {params}")
            return

        # Hardware implementation
        layer_ip = getattr(self.overlay, f"scpn_layer_{layer_id}_0", None)
        if not layer_ip:
            raise ValueError(f"Layer {layer_id} not found in hardware.")

        # Example register map (offset 0x10 = gain, 0x14 = threshold)
        if "gain" in params:
            layer_ip.write(0x10, int(params["gain"] * 65536))  # Fixed point
        if "threshold" in params:
            layer_ip.write(0x14, int(params["threshold"] * 65536))

    def run_step(self, input_vector: object) -> np.ndarray[Any, Any]:
        """Execute one integration step on the FPGA.

        EMULATION mode returns a 16-element pseudo-random vector from
        the per-instance RNG seeded in ``__init__``. Two drivers built
        with the same seed produce identical sequences. HARDWARE mode
        is not yet implemented (DMA transfer requires PYNQ overlay).

        Parameters
        ----------
        input_vector : object
            Input of the step. EMULATION mode ignores it.

        Returns
        -------
        np.ndarray[Any, Any]
            Sixteen numbers from 0 up to 1, without 1.

        Raises
        ------
        NotImplementedError
            In HARDWARE mode.
        """
        if self.mode == "EMULATION":
            # Deterministic mock — uses per-instance RNG, not global numpy.
            return self._rng.random(16)

        raise NotImplementedError(
            "HARDWARE DMA transfer requires PYNQ overlay. Use mode='EMULATION' for development."
        )


def connect(mode: str = "HARDWARE") -> SC_NeuroCore_Driver | None:
    """Create a driver and print whether it is ready.

    Parameters
    ----------
    mode : str, default="HARDWARE"
        Mode of the driver.

    Returns
    -------
    SC_NeuroCore_Driver | None
        The driver, or None after the reason why the hardware cannot be used. On a computer without
        the board this reason is the expected answer.
    """
    try:
        ready = SC_NeuroCore_Driver(mode=mode)
    except RealityHardwareError as error:
        print(f"No connection to the hardware.\nError: {error}")
        return None
    print(f"Driver ready in {mode} mode.")
    return ready


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    driver = connect()
