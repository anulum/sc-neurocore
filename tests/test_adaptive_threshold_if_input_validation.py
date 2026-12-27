# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — input and choice of a backend of the adaptive-threshold batch
"""The adaptive-threshold batch checks its input and the name of the backend before it computes."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from sc_neurocore.accel import adaptive_threshold_if as backends
from tests.adaptive_threshold_if_accel_dispatch_support import _PARAMETERS


def test_input_shape_and_finiteness_are_fail_closed() -> None:
    """A table and a value that is not finite are refused."""
    with pytest.raises(ValueError, match="one-dimensional"):
        backends.simulate_adaptive_threshold_if(*_PARAMETERS, np.zeros((2, 2)), backend="python")
    with pytest.raises(ValueError, match="finite"):
        backends.simulate_adaptive_threshold_if(*_PARAMETERS, [1.5, np.nan], backend="python")


def test_a_drive_beyond_the_step_limit_is_refused_before_it_is_copied() -> None:
    """One value stands for all steps here; a copy of them would take 16 GiB."""
    too_long = np.broadcast_to(np.asarray([1.0]), ((1 << 31),))
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="signed-32-bit step limit"):
            backends.simulate_adaptive_threshold_if(*_PARAMETERS, too_long, backend="python")
        assert tracemalloc.get_traced_memory()[1] < 1_000_000
    finally:
        tracemalloc.stop()


def test_python_is_always_available_and_an_unknown_name_never() -> None:
    """Every host has the Python lane."""
    assert backends.backend_available("python")
    assert not backends.backend_available("unknown")


def test_an_unknown_backend_is_refused() -> None:
    """The name is refused before anything is computed."""
    with pytest.raises(ValueError, match="unknown adaptive-threshold backend"):
        backends.simulate_adaptive_threshold_if(*_PARAMETERS, [1.5], backend="fortran")
