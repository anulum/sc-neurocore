# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestOpenSourcePDKResolver from former test_pdk.py

"""Focused suite: TestOpenSourcePDKResolver from former test_pdk.py."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    DesignParams,
    OpenSourcePDKResolver,
    PDKConfig,
    PDKResolution,
    PDKType,
    ResolvedPDKFiles,
    SignoffGenerator,
)


class TestOpenSourcePDKResolver:
    """Resolving open-source PDK files on disk."""

    def test_resolves_sky130_manifest(self) -> None:
        """The SKY130 manifest resolves its liberty and DRC deck."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        resolution = OpenSourcePDKResolver.resolve(pdk, pdk_root="/opt/pdk")
        assert isinstance(resolution, PDKResolution)
        assert isinstance(resolution.files, ResolvedPDKFiles)
        assert resolution.pdk.liberty_file.startswith("/opt/pdk/sky130A")
        assert resolution.files.drc_deck.endswith("/sky130A_mr.drc")

    def test_resolves_gf180_manifest(self) -> None:
        """The GF180 manifest resolves its tech LEF and comparison deck."""
        pdk = PDKConfig.from_pdk_type(PDKType.GF180MCU)
        resolution = OpenSourcePDKResolver.resolve(pdk, pdk_root="/opt/pdk")
        assert resolution.pdk.tech_lef.endswith(".tlef")
        assert resolution.files.lvs_setup.endswith("/lvs/gf180mcu.lvs")

    @pytest.mark.parametrize("process", [PDKType.SKY130, PDKType.GF180MCU])
    def test_names_the_rule_deck_that_the_masks_are_checked_with(self, process: PDKType) -> None:
        """The manifest and the script of the check point to one file."""
        files = OpenSourcePDKResolver.resolve(PDKConfig.from_pdk_type(process), "/opt/pdk").files
        assert files.drc_deck in SignoffGenerator.generate_drc_script(
            PDKConfig.from_pdk_type(process).with_pdk_root("/opt/pdk"), DesignParams()
        )

    @pytest.mark.parametrize("process", [PDKType.SKY130, PDKType.GF180MCU])
    def test_names_the_deck_that_the_circuits_are_compared_with(self, process: PDKType) -> None:
        """The manifest and the script of the comparison point to one file."""
        files = OpenSourcePDKResolver.resolve(PDKConfig.from_pdk_type(process), "/opt/pdk").files
        script = SignoffGenerator.generate_lvs_script(
            PDKConfig.from_pdk_type(process).with_pdk_root("/opt/pdk"), DesignParams()
        )
        assert files.lvs_setup in script
        assert "$PDK_ROOT/" not in script

    @pytest.mark.parametrize("process", [PDKType.SKY130, PDKType.GF180MCU])
    def test_an_installed_process_is_usable_for_signoff(self, process: PDKType) -> None:
        """Every file of the manifest exists in a process as open_pdks installs it."""
        pdk = PDKConfig.from_pdk_type(process)
        root = os.environ.get("PDK_ROOT", "")
        if not Path(pdk.with_pdk_root(root).liberty_file).is_file():
            pytest.skip(f"PDK_ROOT holds no files of {process.value}")
        resolution = OpenSourcePDKResolver.resolve(pdk, root, require_existing=True)
        assert (resolution.missing_required, resolution.missing_optional) == ((), ())
        assert resolution.usable_for_signoff

    def test_reports_missing_required_files(self) -> None:
        """A missing liberty file makes synthesis unusable."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        resolution = OpenSourcePDKResolver.resolve(
            pdk, pdk_root="/definitely/missing/pdk", require_existing=True
        )
        assert not resolution.usable_for_synthesis
        assert "liberty_file" in resolution.missing_required

    def test_accepts_minimal_existing_synthesis_files(self, tmp_path: Path) -> None:
        """The three synthesis files suffice for synthesis, not signoff."""
        root = tmp_path / "pdk"
        paths = [
            root / "sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib",
            root / "sky130A/libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef",
            root / "sky130A/libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef",
        ]
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("test-pdk-file\n", encoding="utf-8")

        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        resolution = OpenSourcePDKResolver.resolve(pdk, pdk_root=str(root), require_existing=True)
        assert resolution.usable_for_synthesis
        assert not resolution.usable_for_signoff

    def test_vendor_process_resolves_without_open_source_signoff_decks(self) -> None:
        """Commercial file inputs remain intact and gain no invented deck paths."""
        pdk = PDKConfig(
            pdk_type=PDKType.TSMC28,
            liberty_file="lib/tsmc28.lib",
            lef_file="lef/tsmc28.lef",
            tech_lef="lef/tsmc28.tech.lef",
        )

        resolution = OpenSourcePDKResolver.resolve(pdk)

        assert resolution.files.required_paths() == {
            "liberty_file": "lib/tsmc28.lib",
            "lef_file": "lef/tsmc28.lef",
            "tech_lef": "lef/tsmc28.tech.lef",
        }
        assert resolution.files.optional_paths() == {
            "setup_tcl": "",
            "drc_deck": "",
            "lvs_setup": "",
        }
