# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Module-level tests from former test_criterion_to_bencher.py

"""Module-level tests from former test_criterion_to_bencher.py."""

from __future__ import annotations

import subprocess
import sys

from criterion_to_bencher_support import _CONVERTER

from tools.host_limits import time_limit


def test_main_reads_stdin() -> None:
    """The command converts what it reads to one line per benchmark."""
    done = subprocess.run(
        [sys.executable, str(_CONVERTER.__file__)],
        input="b  time:   [1.0 µs 2.0 µs 3.0 µs]",
        capture_output=True,
        encoding="utf-8",
        timeout=time_limit(60),
        check=False,
    )
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout.strip() == "test b ... bench: 2000 ns/iter (+/- 0)"
