# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestConvert from former test_conversion_ann_snn.py

"""Focused suite: TestConvert from former test_conversion_ann_snn.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.conversion_ann_snn_support import (
    nn,
    torch,
)
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter


class TestConvert:
    """Converting a trained ANN into a rate-coded SNN."""

    def test_convert_simple_model(self) -> None:
        """A small ReLU network converts with the requested time steps."""
        from sc_neurocore.conversion.ann_to_snn import convert

        model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
        snn = convert(model, T=8)
        assert snn.n_layers == 2
        assert snn.T == 8

    def test_convert_with_calibration(self) -> None:
        """Conversion with calibration data keeps the layer count."""
        from sc_neurocore.conversion.ann_to_snn import convert

        model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
        cal_data = torch.randn(10, 4)
        snn = convert(model, calibration_data=cal_data, T=16)
        assert snn.n_layers == 2

    def test_convert_no_linear_raises(self) -> None:
        """A model without Linear layers is rejected."""
        from sc_neurocore.conversion.ann_to_snn import convert

        model = nn.Sequential(nn.ReLU())
        with pytest.raises(ValueError, match="No Linear"):
            convert(model)

    def test_without_pytorch_each_entry_asks_for_it(self, tmp_path: Path) -> None:
        """The package loads, a network runs, and the three entries that need PyTorch refuse.

        Parameters
        ----------
        tmp_path : Path
            Folder of the test, for an interpreter in which PyTorch is not installed.
        """
        python = reduced_interpreter(tmp_path / "plain", withheld=["torch"])
        answer = run_in_reduced_interpreter(
            python,
            "import json\n"
            "from sc_neurocore import conversion\n"
            "refusals = []\n"
            "for name in ('convert', 'replace_relu_with_qcfs', 'QCFSActivation'):\n"
            "    try:\n"
            "        getattr(conversion, name)(object())\n"
            "    except ImportError as error:\n"
            "        refusals.append(str(error))\n"
            "network = conversion.ConvertedSNN([[[1.0]]], [None], [1.0], T=2)\n"
            "print(json.dumps({'refusals': refusals, 'counts': network.run([1.0]).tolist()}))",
        )
        assert answer["refusals"] == [
            "PyTorch required for ANN-to-SNN conversion",
            "PyTorch required for ANN-to-SNN conversion",
            "QCFSActivation requires PyTorch: pip install sc-neurocore[torch]",
        ]
        assert answer["counts"] == [2.0]

    def test_round_trip_accuracy(self) -> None:
        """The converted network classifies every sample."""
        from sc_neurocore.conversion.ann_to_snn import convert

        model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
        model.eval()
        snn = convert(model, T=64)

        x = np.random.default_rng(18).random((20, 4)) * 0.5
        snn_preds = snn.classify(x)
        # Not expecting perfect match, just that conversion runs
        assert isinstance(snn_preds, np.ndarray)
        assert snn_preds.shape == (20,)
