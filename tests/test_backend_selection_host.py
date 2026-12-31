# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the name that dispatch gives the running host

"""Dispatch names the running host by the one rule that the benchmark records follow."""

from __future__ import annotations

from sc_neurocore import _host_identity
from sc_neurocore.accel.backend_selection import current_cpu


def test_the_current_cpu_is_the_model_of_the_running_host() -> None:
    """The name is never empty; a host without a model line gives the name of its platform."""
    assert current_cpu() == _host_identity.cpu_model() != ""
