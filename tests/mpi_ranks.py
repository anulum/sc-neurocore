# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — programs that the tests of the MPI backend start

"""Programs that the tests of the MPI backend start in processes of their own."""

from __future__ import annotations

#: Asks for the MPI backend and the driver in one process and prints what they say.
RUN_ON_MPI = """
import json
import warnings
with warnings.catch_warnings(record=True) as told:
    warnings.simplefilter("always")
    from sc_neurocore.accel.mpi_driver import MPIDriver
from sc_neurocore.network import HAS_MPI, Network, Population
found = {
    "has_mpi": HAS_MPI,
    "driver_ranks": MPIDriver().size,
    "driver_warning": [str(item.message) for item in told if "mpi4py" in str(item.message)],
}
try:
    Network(Population("LapicqueNeuron", 2)).run(0.005, backend="mpi")
except RuntimeError as error:
    found |= {"error": str(error), "cause": type(error.__cause__).__name__}
print(json.dumps(found))
"""
