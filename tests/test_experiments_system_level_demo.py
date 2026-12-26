# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tools around a layer

"""The five tools give what their definitions give, and the files can be read."""

from __future__ import annotations

import json
from contextlib import chdir
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.experiments.system_level_demo import main, run_system_demo


def test_the_demonstration_returns_what_it_prints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pack the bits, count the energy and read the files here once more."""
    np.random.seed(6)
    result = run_system_demo(tmp_path)
    assert 0 < result.bits.sum() < 1024
    np.testing.assert_array_equal(
        result.packed, np.packbits(result.bits, bitorder="little").view("<u8")
    )
    operations = 10 * 5 * 256
    assert result.energy == pytest.approx(operations * 0.1e-15 + (operations + 2560) * 5e-15)
    assert (result.activation, result.response) == (1.0, 10.0)

    (node,) = json.loads(result.schema.read_text(encoding="utf-8"))["nodes"]
    weights = np.load(tmp_path / node["attributes"]["weights_file"])
    assert weights.shape == (5, 10)
    assert not np.all(weights[0] == 1.0)
    assert '"neurons": 5' in result.page.read_text(encoding="utf-8")

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("[1] Packed 1024 bits into 16 words ")
    assert lines[1:] == [
        f"[2] Energy of a forward pass, estimated from counts: {result.energy * 1e12:.2f} pJ",
        "[3] Exported network_schema.json",
        "[4] Watermark: activation 1.00, response of the layer 10.00",
        "[5] Drawn in network_viz.html",
    ]


def test_the_program_creates_its_folder(tmp_path: Path) -> None:
    """All files are in the folder that the option names."""
    main(["--output", str(tmp_path / "new" / "folder")])
    assert sorted(path.name for path in (tmp_path / "new" / "folder").iterdir()) == [
        "network_schema.json",
        "network_schema.json_layer_0_weights.npy",
        "network_viz.html",
    ]


def test_the_files_go_to_the_current_folder_by_default(tmp_path: Path) -> None:
    """A call without a folder works as it did before the option."""
    with chdir(tmp_path):
        result = run_system_demo()
        assert (tmp_path / "network_schema.json").samefile(result.schema)
        assert (tmp_path / "network_viz.html").samefile(result.page)
