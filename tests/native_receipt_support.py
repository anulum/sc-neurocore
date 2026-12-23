# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Receipts of native audit commands for tests

"""Read what an audit recorded about a command that it ran."""

from __future__ import annotations

import json
from pathlib import Path

from tools.host_limits import CEILING_SECONDS
from tools.security_scan.locked_native_process import REFERENCE_SECONDS


def native_receipt(packet: Path) -> dict[str, object]:
    """Read the receipt of a command and take the time limit out of it.

    The limit follows the load of the host, so no test can name its value. It is held to the
    reference and the ceiling here instead.

    Parameters
    ----------
    packet : Path
        The folder that the command's evidence was written to.

    Returns
    -------
    dict[str, object]
        Every other field of ``receipt.json``.
    """
    receipt = json.loads((packet / "receipt.json").read_bytes())
    assert isinstance(receipt, dict)
    assert REFERENCE_SECONDS <= receipt.pop("limit_seconds") <= CEILING_SECONDS
    return receipt
