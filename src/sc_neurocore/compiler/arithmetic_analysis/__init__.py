# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Arithmetic diagnostics for compiled equation neurons

"""Diagnose signed code loss during one compiled neuron transition."""

from __future__ import annotations

from .api import analyse_arithmetic, analyse_ir_arithmetic
from .report import ArithmeticAnalysis, ArithmeticLoss

__all__ = ["ArithmeticAnalysis", "ArithmeticLoss", "analyse_arithmetic", "analyse_ir_arithmetic"]
