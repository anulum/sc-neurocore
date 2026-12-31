# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestConversionPackageFacade from former test_conversion_ann_snn.py

"""Focused suite: TestConversionPackageFacade from former test_conversion_ann_snn.py."""

from __future__ import annotations

from pathlib import Path
import pytest
from tests.conversion_ann_snn_support import (
    ConvertedSNN,
    QCFSActivation,
    replace_relu_with_qcfs,
)
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter


class TestConversionPackageFacade:
    """The lazy public facade of the conversion package."""

    def test_lazy_facade_resolves_public_exports(self) -> None:
        """The facade resolves each public export lazily."""
        import sc_neurocore.conversion as conversion
        from sc_neurocore.conversion.ann_to_snn import convert

        assert conversion.__getattr__("convert") is convert
        assert conversion.__getattr__("ConvertedSNN") is ConvertedSNN
        assert conversion.__getattr__("QCFSActivation") is QCFSActivation
        assert conversion.__getattr__("replace_relu_with_qcfs") is replace_relu_with_qcfs

    def test_lazy_facade_rejects_unknown_export(self) -> None:
        """The facade rejects an unknown export."""
        import sc_neurocore.conversion as conversion

        with pytest.raises(AttributeError, match="not_exported"):
            conversion.__getattr__("not_exported")

    def test_lazy_facade_reports_qcfs_import_failure(self, tmp_path: Path) -> None:
        """Where PyTorch is not installed, the activation is refused with its requirement."""
        python = reduced_interpreter(tmp_path / "plain", withheld=["torch"])
        script = """
import json
import sc_neurocore.conversion as conversion
try:
    conversion.QCFSActivation
except ImportError as error:
    print(json.dumps({"refused": str(error)}))
"""
        refused = run_in_reduced_interpreter(python, script)["refused"]
        assert "QCFSActivation requires PyTorch" in refused
