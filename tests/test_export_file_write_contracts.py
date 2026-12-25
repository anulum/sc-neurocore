# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for export file-write contracts

"""An exporter that cannot write its file says so."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.export.onnx_exporter import SCOnnxExporter
from sc_neurocore.hdl_gen.verilog_generator import VerilogGenerator
from sc_neurocore.layers import VectorizedSCLayer


def test_onnx_exporter_propagates_write_errors(tmp_path: Path) -> None:
    """The name of the graph belongs to a folder."""
    (tmp_path / "model.json").mkdir()
    with pytest.raises(IsADirectoryError):
        SCOnnxExporter.export([VectorizedSCLayer(4, 2, length=8)], str(tmp_path / "model.json"))


def test_verilog_generator_propagates_write_errors(tmp_path: Path) -> None:
    """The name of the module belongs to a folder."""
    (tmp_path / "output.v").mkdir()
    with pytest.raises(IsADirectoryError):
        VerilogGenerator(module_name="test_mod").save_to_file(str(tmp_path / "output.v"))
