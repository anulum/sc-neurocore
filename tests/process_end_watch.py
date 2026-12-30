# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Report of a test process that does not end after its last test

"""Show where a test process waits when it does not end after its last test.

Python joins every thread that is no daemon before it ends, and then calls what was registered with
``atexit``. A thread that a test left waiting keeps the process there for good: all tests have passed, and
the job shows nothing until its own time limit. This plugin starts a clock when pytest has finished. A
process that is still there when it runs out writes the stack of each thread and ends with status 1.

A wait after that point, in the end of the interpreter itself or in a native library, is not covered.
"""

from __future__ import annotations

import faulthandler
import os
import sys

import pytest

from tools.host_limits import time_limit

#: Seconds that a test process may take to end, in place of the limit that follows the host.
LIMIT_VARIABLE = "SC_NEUROCORE_PROCESS_END_LIMIT"


@pytest.hookimpl(trylast=True)
def pytest_unconfigure() -> None:
    """Start the clock when pytest has given back the standard streams."""
    limit = os.environ.get(LIMIT_VARIABLE)
    faulthandler.dump_traceback_later(
        float(limit) if limit else time_limit(600), exit=True, file=sys.__stderr__
    )
