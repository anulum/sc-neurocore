# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Intel Lava / Loihi integration bridge

"""Intel Lava process of an integer layer for Loihi.

The two Lava classes, ``SCDenseProcess`` and ``PySCDenseModel``, exist only where
``HAS_LAVA`` is True. Intel's Lava (``lava-nc``) is archived and runs on CPython 3.10 only,
which is older than the oldest version this package installs on, so no supported
installation has them. They use the weights, the thresholds and the leak of a layer; a bias
and a subtractive reset are not part of them.

The conversion of layers and networks does not need Lava. It lives in
:mod:`sc_neurocore.integrations.loihi_conversion` and
:mod:`sc_neurocore.integrations.loihi_layer`, and its names can still be imported from
here. The vendor-neutral description of Loihi 2 in ``nir_bridge/silicon_mapping.py`` does
not depend on Lava either.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any

import numpy as np

from .loihi_conversion import SCtoLavaConverter, export_weights_loihi, loihi_threshold_from_sc
from .loihi_layer import LoihiNetworkConfig

# The names that every host has. The two Lava classes are not among them.
__all__ = [
    "HAS_LAVA",
    "LoihiNetworkConfig",
    "SCtoLavaConverter",
    "export_weights_loihi",
    "loihi_threshold_from_sc",
]

# One block for each module: a host without Lava still runs every import, and none of these
# lines is left out of the coverage measurement.
with suppress(ImportError):
    from lava.magma.core.process.process import AbstractProcess
with suppress(ImportError):
    from lava.magma.core.process.ports.ports import InPort, OutPort
with suppress(ImportError):
    from lava.magma.core.process.variable import Var
with suppress(ImportError):
    from lava.magma.core.model.py.model import PyLoihiProcessModel
with suppress(ImportError):
    from lava.magma.core.model.py.type import LavaPyType
with suppress(ImportError):
    from lava.magma.core.model.py.ports import PyInPort, PyOutPort
with suppress(ImportError):
    from lava.magma.core.resources import CPU
with suppress(ImportError):
    from lava.magma.core.decorator import implements, requires
with suppress(ImportError):
    from lava.magma.core.sync.protocols.loihi_protocol import LoihiProtocol

#: True where every name of Lava that the two classes use could be imported.
HAS_LAVA = globals().keys() >= {
    "AbstractProcess",
    "InPort",
    "OutPort",
    "Var",
    "PyLoihiProcessModel",
    "LavaPyType",
    "PyInPort",
    "PyOutPort",
    "CPU",
    "implements",
    "requires",
    "LoihiProtocol",
}

if HAS_LAVA:

    class SCDenseProcess(AbstractProcess):  # type: ignore[misc]
        """Lava Process wrapping an SC-NeuroCore dense layer."""

        def __init__(self, config: LoihiNetworkConfig):
            super().__init__()
            self.s_in = InPort(shape=(config.n_inputs,))
            self.s_out = OutPort(shape=(config.n_outputs,))
            self.weights = Var(shape=config.weights.shape, init=config.weights)
            self.v = Var(shape=(config.n_outputs,), init=np.zeros(config.n_outputs))
            self.threshold = Var(shape=(config.n_outputs,), init=config.thresholds)
            self.decay = Var(shape=(1,), init=config.decay)

    @implements(proc=SCDenseProcess, protocol=LoihiProtocol)
    @requires(CPU)
    class PySCDenseModel(PyLoihiProcessModel):  # type: ignore[misc]
        # Behaviour of SCDenseProcess in the simulation on the CPU.
        s_in: PyInPort = LavaPyType(PyInPort.VEC_DENSE, int)
        s_out: PyOutPort = LavaPyType(PyOutPort.VEC_DENSE, int)
        weights: np.ndarray[Any, Any] = LavaPyType(np.ndarray, int)
        v: np.ndarray[Any, Any] = LavaPyType(np.ndarray, int)
        threshold: np.ndarray[Any, Any] = LavaPyType(np.ndarray, int)
        decay: np.ndarray[Any, Any] = LavaPyType(np.ndarray, int)

        def run_spk(self) -> None:
            """Receive the spikes of a step, advance the membranes and send the spikes."""
            spikes_in = self.s_in.recv()
            current = self.weights @ spikes_in
            self.v[:] = (self.v * self.decay[0]) // 256 + current
            spikes_out = (self.v >= self.threshold).astype(int)
            self.v[spikes_out == 1] = 0
            self.s_out.send(spikes_out)
