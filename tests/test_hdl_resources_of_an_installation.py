# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — HDL primitives that an installation has lost

"""An installation without one of its Verilog primitives names the file that is missing."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.studio_linked_installation import linked_installation, run_in_installation

READ = """
import json, sys
from sc_neurocore.hdl.resources import baseline_primitive_text, list_baseline_primitive_rtl
name, ice40 = sys.argv[1], sys.argv[2] == "ice40"
try:
    baseline_primitive_text(name, ice40=ice40)
    refusal = None
except FileNotFoundError as error:
    refusal = str(error)
kept = [other for other in list_baseline_primitive_rtl() if other != name]
print(json.dumps({
    "refusal": refusal,
    "without a module": [other for other in kept if "module " not in baseline_primitive_text(other)],
    "common": "module " in baseline_primitive_text(name) if ice40 else None,
}))
"""


@pytest.mark.parametrize(
    ("missing", "target", "common"),
    [
        ("sc_bitstream_encoder.v", "any", None),
        ("sc_dense_matrix_layer.v", "ice40", True),
    ],
)
def test_a_lost_primitive_is_named_and_the_others_are_read(
    tmp_path: Path, missing: str, target: str, common: bool | None
) -> None:
    """The refusal concerns the lost file only, for the iCE40 form of a primitive as well.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for the installation.
    missing : str
        The primitive whose file is not there.
    target : str
        ``ice40`` where only the form for that family is lost, else ``any``.
    common : bool | None
        Whether the common form is still read; None where that form is the lost one.
    """
    folder = "hdl/primitives/ice40" if target == "ice40" else "hdl/primitives"
    installation = linked_installation(
        tmp_path, real_files=["hdl/resources.py"], withheld=[f"{folder}/{missing}"]
    )
    assert run_in_installation(installation, READ, missing, target) == {
        "refusal": f"Missing packaged HDL primitive: {missing}",
        "without a module": [],
        "common": common,
    }
