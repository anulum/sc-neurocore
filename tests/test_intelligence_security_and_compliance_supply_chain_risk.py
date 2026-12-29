# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSupplyChainRisk from former test_intelligence_security_and_compliance.py

"""Focused suite: TestSupplyChainRisk from former test_intelligence_security_and_compliance.py."""

from __future__ import annotations

from pathlib import Path

import pytest


class TestSupplyChainRisk:
    """Assessing supply-chain risk."""

    def test_low_risk(self) -> None:
        """A common target is low risk, and its export class is not assessed."""
        from sc_neurocore.compiler.intelligence import (
            score_supply_chain_risk,
        )

        r = score_supply_chain_risk("artix7")
        assert r.risk_score < 50
        assert r.export_control == "not assessed"

    def test_high_risk_biological(self) -> None:
        """A biological target is high risk as emerging tech."""
        from sc_neurocore.compiler.intelligence import (
            score_supply_chain_risk,
        )

        r = score_supply_chain_risk("finalspark_neuroplatform")
        assert r.risk_score >= 50
        assert "Emerging tech" in " ".join(r.risk_factors)

    def test_alternatives_exist(self) -> None:
        """Alternatives are suggested."""
        from sc_neurocore.compiler.intelligence import (
            score_supply_chain_risk,
        )

        r = score_supply_chain_risk("artix7")
        assert len(r.alternatives) > 0

    @pytest.mark.parametrize(
        "name",
        [
            "bae_rad750",
            "bae_rad750_sq",
            "cobham_ut700",
            "frontgrade_leon5",
            "kintex_us_rt",
            "nanoxplore",
            "polarfire",
            "seakr_sbc",
            "trenz_zynq_space",
            "versal_xqrvc1902",
            "vorago_va10820",
        ],
    )
    def test_a_radiation_hardened_part_asks_for_an_export_check(self, name: str) -> None:
        """The platform class that lists the part makes no difference."""
        from sc_neurocore.compiler.intelligence import score_supply_chain_risk

        r = score_supply_chain_risk(name)
        assert r.export_control == "check required"
        assert "Radiation-hardened" in " ".join(r.risk_factors)

    def test_a_space_part_without_notes_asks_for_an_export_check(self, tmp_path: Path) -> None:
        """The class alone is enough for a profile that a reader adds."""
        from sc_neurocore.compiler.intelligence import (
            load_profiles_from_toml,
            score_supply_chain_risk,
        )

        source = tmp_path / "space.toml"
        source.write_text(
            '[[profile]]\nname = "supply_risk_space_part"\nvendor = "Example"\nfamily = "S1"\n'
            'platform_class = "space_qualified"\ndata_width = 16\nfraction = 8\n',
            encoding="utf-8",
        )
        (name,) = load_profiles_from_toml(str(source))
        assert score_supply_chain_risk(name).export_control == "check required"

    def test_export_controlled_superconducting(self) -> None:
        """A superconducting platform is flagged export-controlled emerging tech."""
        from sc_neurocore.compiler.intelligence import score_supply_chain_risk

        r = score_supply_chain_risk("josephson_jj")
        assert r.export_control == "check required"
        assert "superconducting" in " ".join(r.risk_factors).lower()
