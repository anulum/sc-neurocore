# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Projects stored by a Studio server of version 4.2.0

"""Lay out the project folder that a real Studio server 4.2.0 left behind.

The server ran with accounts. ``alice`` saved ``study`` twice, commented on its first revision and
deleted ``thrown-away``; ``bob`` saved ``bobwork``. The file ``flat.json`` of a still older version
became the project ``flat`` when the list was read. None of them records an owner.
"""

from __future__ import annotations

import json
from pathlib import Path

STORED = Path(__file__).parent / "fixtures" / "studio_projects_4_2_0.json"
#: The token of the project in the trash.
TRASHED = "thrown-away.1798712724699-861f269c70bc417a9dfe9950365e8017"


def lay_out(root: Path) -> dict[str, str]:
    """Write the stored files below ``root``.

    Parameters
    ----------
    root : Path
        The project folder, which is created.

    Returns
    -------
    dict[str, str]
        The text of each file by its place.
    """
    files: dict[str, str] = json.loads(STORED.read_text(encoding="utf-8"))
    for place, text in files.items():
        path = root / place
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return files
