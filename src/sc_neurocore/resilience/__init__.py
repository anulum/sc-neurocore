# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hardware fault resilience testing

"""Damage the weights of a network and measure how much of its accuracy is left."""

from .fault_suite import (
    FaultModel,
    FaultResilienceSuite,
    FaultResult,
    FaultType,
    ResilienceReport,
)

__all__ = [
    "FaultModel",
    "FaultResilienceSuite",
    "FaultResult",
    "FaultType",
    "ResilienceReport",
]
