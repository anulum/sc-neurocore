# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — names of an earlier release that a module still serves

"""A name without a use can still be imported, and the import says so."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from sc_neurocore.utils.released_names import released_names
from tools.host_limits import time_limit

_MODULE = """
from sc_neurocore.utils.released_names import released_names

present = 1
former: list[int]
__getattr__ = released_names(__name__, {"former": (lambda: [present], "Use present.")})
"""


def test_a_former_name_gives_its_value_and_the_reason() -> None:
    """The value is made at each access; a name that no release had is none."""
    serve = released_names("package.module", {"former": (list, "Use present.")})
    with pytest.warns(DeprecationWarning) as told:
        first, second = serve("former"), serve("former")
    assert first == second == []
    assert first is not second
    assert [str(entry.message) for entry in told] == [
        "package.module.former is deprecated and will be removed in the next major release. "
        "Use present."
    ] * 2
    with pytest.raises(AttributeError, match="^module 'package.module' has no attribute 'other'$"):
        serve("other")


def test_the_warning_points_to_the_line_of_the_import(tmp_path: Path) -> None:
    """A program that imports the name runs on and reads which of its lines needs a change."""
    (tmp_path / "library.py").write_text(_MODULE, encoding="utf-8")
    program = tmp_path / "program.py"
    program.write_text("import library\n\nfrom library import former\n\nprint(former)\n")
    run = subprocess.run(
        [sys.executable, "-W", "always::DeprecationWarning:__main__", str(program)],
        capture_output=True,
        text=True,
        timeout=time_limit(120),
        check=False,
    )
    assert (run.returncode, run.stdout) == (0, "[1]\n"), run.stderr
    assert f"{program}:3: DeprecationWarning: library.former is deprecated" in run.stderr
