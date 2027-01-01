# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Automated SNN Architecture Doctor

"""Diagnose a network: coding efficiency, hardware fit, spike health and what to change."""

from .diagnose import diagnose, Diagnosis, DiagnosticReport

__all__ = ["diagnose", "Diagnosis", "DiagnosticReport"]
