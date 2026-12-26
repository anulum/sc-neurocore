# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — arrays that the tests of the MPI driver share out on every rank

"""Arrays that the tests of the MPI driver share out on every rank.

``mpirun -n RANKS python driver_ranks.py CASE FOLDER`` scatters an array from
rank 0, gathers the parts again and writes what each rank got to
``FOLDER/rank_<rank>.json``.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np

from sc_neurocore.accel.mpi_driver import MPIDriver

DRIVER = MPIDriver()

ARRAYS: dict[str, Callable[[], np.ndarray[Any, Any]]] = {
    "ten": lambda: np.arange(10),
    "three": lambda: np.arange(3, dtype=np.int16),
    "rows": lambda: np.arange(42.0).reshape(7, 3, 2),
    "columns-first": lambda: np.asfortranarray(np.arange(12).reshape(4, 3)),
    "every-second": lambda: np.arange(18)[::2],
    "bits": lambda: np.arange(9) % 2 == 0,
    "half": lambda: np.linspace(0.0, 1.0, 9, dtype=np.float16),
    "days": lambda: np.arange("2026-01-01", "2026-01-08", dtype="datetime64[D]"),
    "records": lambda: np.array([(i, i / 2) for i in range(5)], dtype=[("n", "i2"), ("x", "f8")]),
    "empty": lambda: np.empty((0, 4), dtype=np.uint8),
    "no-columns": lambda: np.empty((5, 0)),
}


class OnADevice:
    """Values that lie in the memory of a device, like an array of CuPy."""

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray[Any, Any]:
        """Refuse to be read by NumPy, as CuPy does."""
        raise TypeError("implicit conversion to a NumPy array is not allowed")


def described(array: np.ndarray[Any, Any]) -> dict[str, Any]:
    """Return the type, the shape and the values of an array."""
    return {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "values": [str(value) for value in array.reshape(-1)],
    }


def there_and_back(name: str) -> dict[str, Any]:
    """Share an array out from rank 0 and collect it there again."""
    whole = ARRAYS[name]()
    part = DRIVER.scatter_workload(whole if DRIVER.rank == 0 else None)
    return {
        "whole": described(whole),
        "part": described(part),
        "back": described(DRIVER.gather_results(part)),
    }


def refused(call: Callable[[], object]) -> list[str]:
    """Return the type and the text of the error of a call that every rank makes."""
    try:
        call()
    except Exception as error:
        return [type(error).__name__, str(error)]
    return []


def on_the_last(this: Any, others: Any) -> Any:
    """Return one value on the last rank and another one on the others."""
    return this if DRIVER.rank == DRIVER.size - 1 else others


def waited() -> list[float]:
    """Return when this rank reached the barrier and when it left it."""
    time.sleep(0.2 * DRIVER.rank)
    reached = time.time()
    DRIVER.barrier()
    return [reached, time.time()]


CASES: dict[str, Callable[[], Any]] = {
    "nothing-to-share": lambda: refused(lambda: DRIVER.scatter_workload(None)),
    "objects-to-share": lambda: refused(lambda: DRIVER.scatter_workload(np.array([{}, {}]))),
    "objects-to-collect": lambda: refused(
        lambda: DRIVER.gather_results(on_the_last(np.array([{}, {}]), np.arange(2)))
    ),
    "device-to-share": lambda: refused(lambda: DRIVER.scatter_workload(cast("Any", OnADevice()))),
    "device-to-collect": lambda: refused(
        lambda: DRIVER.gather_results(on_the_last(OnADevice(), np.arange(2)))
    ),
    "other-type": lambda: refused(
        lambda: DRIVER.gather_results(on_the_last(np.arange(2.0), np.arange(2)))
    ),
    "other-shape": lambda: refused(
        lambda: DRIVER.gather_results(on_the_last(np.ones((2, 2)), np.ones((2, 3))))
    ),
    "barrier": waited,
}


if __name__ == "__main__":
    case, folder = sys.argv[1:]
    record = CASES[case]() if case in CASES else there_and_back(case)
    (Path(folder) / f"rank_{DRIVER.rank}.json").write_text(json.dumps(record))
