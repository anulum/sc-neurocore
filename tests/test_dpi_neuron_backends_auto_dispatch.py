# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (auto_dispatch) from former test_dpi_neuron_backends.py

"""The Rust lane of the DPI neuron takes every setting."""

from __future__ import annotations

import numpy as np
from tests.dpi_neuron_backends_support import (
    _assert_state_parity,
    _configured,
)


def test_rust_accepts_non_default_contract_through_complete_batch() -> None:
    """Remove the former factory-only production-engine boundary."""
    rust = _configured()
    python = _configured()
    rust_packet = rust.simulate_complete(400, 5.0, backend="rust")
    python_packet = python.simulate_complete(400, 5.0, backend="python")
    for actual, expected in zip(rust_packet[:3], python_packet[:3], strict=True):
        _assert_state_parity(actual, expected)
    np.testing.assert_array_equal(rust_packet[3], python_packet[3])
