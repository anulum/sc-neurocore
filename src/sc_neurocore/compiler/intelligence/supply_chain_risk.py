# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Supply chain risk scorer

"""Supply chain risk assessment for hardware profiles."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SupplyChainRisk:
    """Supply chain risk assessment for a hardware profile.

    Attributes
    ----------
    profile_name : str
        Assessed profile.
    risk_score : float
        Risk score 0-100 (higher = riskier).
    risk_factors : list[str]
        Individual risk factor descriptions.
    alternatives : list[str]
        Suggested alternative profiles.
    export_control : str
        ``"check required"`` for radiation-hardened and superconducting parts, which export rules
        commonly name, else ``"not assessed"``. It is no legal classification.
    """

    profile_name: str
    risk_score: float
    risk_factors: list[str]
    alternatives: list[str]
    export_control: str


# Geography risk mapping
_GEO_RISK: dict[str, float] = {
    "TSMC": 35,
    "MediaTek": 30,  # Taiwan concentration
    "Samsung": 20,
    "SK Hynix": 20,  # South Korea
    "NIST": 5,
    "Northrop Grumman": 5,  # US defence
    "Intel": 10,
    "AMD": 10,
    "Qualcomm": 10,
    "Xilinx": 10,
    "Lattice": 10,
    "Microchip": 10,
    "Research": 50,  # Research-only, no commercial supply
    "FinalSpark": 60,
    "Cortical Labs": 60,  # Pre-commercial
    "Stanford": 60,  # Academic
    "Tachyum": 45,  # Pre-production
}

# Words by which the notes of a profile name a part for use under radiation
_RADIATION_MARKS = ("rad-hard", "radiation", "space-grade")


def score_supply_chain_risk(
    profile_name: str,
) -> SupplyChainRisk:
    """Score the supply risk of a hardware profile from built-in assumptions.

    Parameters
    ----------
    profile_name : str
        Name of the hardware profile.

    Returns
    -------
    SupplyChainRisk
        The score from 0 to 100, its reasons and up to three profiles of the same class.
    """
    from ..platforms import get_profile

    p = get_profile(profile_name)
    score = 0.0
    factors = []

    # Geographic risk
    geo = _GEO_RISK.get(p.vendor, 15)
    score += geo
    if geo >= 30:
        factors.append(f"Geographic concentration: {p.vendor}")

    # Sole-source risk
    if p.platform_class in ("biological", "wetware", "superconducting", "electrochemical"):
        score += 20
        factors.append("Emerging tech, limited vendors")

    # Export control
    export = "not assessed"
    if p.platform_class == "space_qualified" or any(
        mark in p.notes.lower() for mark in _RADIATION_MARKS
    ):
        export = "check required"
        score += 15
        factors.append("Radiation-hardened part: export licence may be needed")
    elif p.platform_class == "superconducting":
        export = "check required"
        score += 10
        factors.append("Superconducting technology: export licence may be needed")

    if not factors:
        factors.append("Standard commercial supply")

    # Alternatives
    from ..platforms import list_profile_names

    alts = [
        n
        for n in list_profile_names()
        if n != profile_name and get_profile(n).platform_class == p.platform_class
    ][:3]

    return SupplyChainRisk(
        profile_name=profile_name,
        risk_score=min(100, round(score, 1)),
        risk_factors=factors,
        alternatives=alts,
        export_control=export,
    )
