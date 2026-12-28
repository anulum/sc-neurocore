# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestRunnerErrors from former test_equivalence_check.py

"""Error reporting from a real sequential equivalence proof."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler.equivalence_check import prove_equivalence
from tests.equivalence_check_support import _TINY_DUT, _TINY_PORTS, _TINY_REF
from tests.toolchain_support import require_executable


class TestRunnerErrors:
    """Failures after the miter and its inputs have been written."""

    def test_timeout_raises_runtime_error(self, tmp_path: Path) -> None:
        """Expose the subprocess deadline as the cause of the proof failure."""
        with pytest.raises(RuntimeError, match="equiv_miter.sby.*timed out") as failure:
            prove_equivalence(
                _TINY_DUT,
                _TINY_REF,
                _TINY_PORTS,
                dut_top="tiny_dut",
                ref_top="tiny_ref",
                timeout_s=1e-6,  # expires: interrupt the proof before solver startup
                workdir=tmp_path,
            )
        cause = failure.value.__cause__
        assert isinstance(cause, subprocess.TimeoutExpired)
        launcher = Path(require_executable("sby")).absolute()
        assert cause.cmd == [str(launcher), "-f", "equiv_miter.sby"]
        assert cause.timeout == 1e-6
        assert (tmp_path / "equiv_miter.sby").is_file()
