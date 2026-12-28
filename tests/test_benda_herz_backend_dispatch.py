# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Lanes of the Benda-Herz model against its Python form

"""Compare every lane of the Benda-Herz model with its Python form."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.accel.benda_herz import PARITY_ATOL, backend_available, simulate_benda_herz

DRIVE = np.tile(np.array([0.0, 1.0, 4.0, 9.0]), 64)
#: A drive that rises from zero. A stage of its first steps is below zero.
RISING = 1.0e-6 * np.arange(4000, dtype=np.float64) ** 2


def test_python_reference_receipt() -> None:
    """The reference run ends with these events and this state."""
    result = simulate_benda_herz(np.tile(DRIVE, 2), backend="python")
    assert int(np.asarray(result["events"]).sum()) == 3
    assert result["a_final"] == pytest.approx(2.6220722275910986, abs=1e-14)
    assert result["phase_final"] == pytest.approx(0.38422886217335506, abs=1e-14)


@pytest.mark.parametrize("backend", ["rust", "julia", "go", "mojo"])
@pytest.mark.parametrize("drive", [DRIVE, RISING], ids=["strong", "rising"])
def test_native_backend_matches_python(drive: npt.NDArray[np.float64], backend: str) -> None:
    """Every lane gives the events of the Python model and its state within the stated bound."""
    if not backend_available(backend):
        pytest.skip(f"{backend} unavailable")
    expected = simulate_benda_herz(drive, backend="python")
    actual = simulate_benda_herz(drive, backend=backend)
    for name in ("adaptation", "phases"):
        np.testing.assert_allclose(
            np.asarray(actual[name], dtype=np.float64),
            np.asarray(expected[name], dtype=np.float64),
            rtol=0,
            atol=PARITY_ATOL[backend],
        )
    np.testing.assert_array_equal(np.asarray(actual["events"]), np.asarray(expected["events"]))


def test_unknown_backend_fails() -> None:
    """A name that is no lane is refused."""
    with pytest.raises(ValueError, match="unknown"):
        simulate_benda_herz([1.0], backend="cuda")
