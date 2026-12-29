# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Physical-twin validation tests

"""Mode, timeout, noise, and divergence-threshold validation contracts."""

import pytest

from sc_neurocore.drivers.physical_twin import PhysicalTwinBridge


def test_rejects_unknown_mode() -> None:
    """Only the emulation and the TCP mode exist."""
    with pytest.raises(ValueError, match="'EMULATION' or 'TCP'"):
        PhysicalTwinBridge(mode="BOGUS")


def test_rejects_non_positive_timeout() -> None:
    """A time limit of zero is refused."""
    with pytest.raises(ValueError, match="timeout_s must be positive"):
        PhysicalTwinBridge(timeout_s=0.0)  # expires: zero is refused


def test_rejects_negative_noise_sigma() -> None:
    """Noise cannot have a negative width."""
    with pytest.raises(ValueError, match="noise_sigma must be non-negative"):
        PhysicalTwinBridge(noise_sigma=-0.1)


def test_rejects_non_positive_divergence_threshold() -> None:
    """A threshold of zero would call every sample divergent and is refused."""
    with pytest.raises(ValueError, match="divergence_threshold must be positive"):
        PhysicalTwinBridge(divergence_threshold=0.0)
