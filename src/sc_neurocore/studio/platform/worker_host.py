# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Runtime requirements shared by Studio and its workers

"""Check the execution host without importing platform-specific worker modules."""

import os


def require_worker_host() -> None:
    """Refuse Studio execution before creating state on a non-POSIX host."""
    if os.name != "posix":
        raise RuntimeError("Studio workers require POSIX resource limits and process groups.")
