# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — cli mapping tests

"""Exercise cli mapping behaviour through the public CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.cli_test_support import run_cli
from tests.nir_file_support import write_graph


class TestMapNirCommand:
    """Tests for `sc-neurocore map-nir ...`."""

    def test_map_nir_requires_model(self, capsys: pytest.CaptureFixture[str]) -> None:
        """A missing model returns an actionable usage error."""
        assert run_cli("map-nir") == 1
        assert "requires a NIR model file" in capsys.readouterr().out

    def test_map_nir_rejects_non_nir_extension(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Only a NIR file is read."""
        rc = run_cli(
            "map-nir",
            str(tmp_path / "model.pt"),
            "--output",
            str(tmp_path / "out"),
            "--hardware-targets",
            "loihi2",
        )

        assert rc == 1
        assert "supports .nir files only" in capsys.readouterr().out

    def test_map_nir_writes_the_report_of_a_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The command reads a real NIR file and reports on each named target."""
        nir_path = write_graph(tmp_path / "model.nir")
        rc = run_cli(
            "map-nir",
            str(nir_path),
            "--output",
            str(tmp_path / "mapping"),
            "--hardware-targets",
            "loihi2,akida",
            "--dt",
            "0.5",
            "--T",
            "2048",
        )
        assert rc == 0
        report = json.loads(
            (tmp_path / "mapping" / "nir_silicon_mapping_report.json").read_text(encoding="utf-8")
        )
        assert [target["target_id"] for target in report["targets"]] == ["loihi2", "akida"]
        summary = report["targets"][0]["summary"]
        assert summary["estimated_synapses"] == 4
        assert summary["selected_bitstream_length"] == 2048
        assert "NIR silicon mapping report generated" in capsys.readouterr().out

    def test_map_nir_rejects_empty_target_list(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A list of commas names no target."""
        model = tmp_path / "model.nir"
        model.write_bytes(b"")
        rc = run_cli("map-nir", str(model), "--hardware-targets", ",")
        assert rc == 1
        assert "at least one target" in capsys.readouterr().out

    def test_map_nir_names_the_fault_of_a_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A file that is no NIR file ends with one and leaves no report."""
        model = tmp_path / "model.nir"
        model.write_bytes(b"")
        assert run_cli("map-nir", str(model), "--output", str(tmp_path / "mapping")) == 1
        assert capsys.readouterr().out == f"Error: Failed to read NIR file {model}\n"
        assert not (tmp_path / "mapping").exists()
