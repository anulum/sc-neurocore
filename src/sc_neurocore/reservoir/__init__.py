# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spiking reservoir near its critical weight

"""Spiking reservoir (liquid state machine) with recurrent weights near their critical value."""

from .auto_reservoir import AutoCriticalReservoir, ReservoirMetrics

__all__ = ["AutoCriticalReservoir", "ReservoirMetrics"]
