# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One tutorial in one interpreter session

"""Run the examples of one tutorial in this process and compare what they print.

``python -m tests.tutorial_session_support PAGE FOLDER`` ends with 0 when every example of PAGE runs,
in order and in FOLDER, and prints the output that the page states below it. A TOML file that the page
shows with its name in the first line lies in FOLDER, as if the reader had saved it. The test starts
the module as a process of its own, because an example may set what a process can set only once, such
as the number of threads of the Rust engine. An example that shows how another simulator says the same
is passed over where that simulator is not installed.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import sys
from pathlib import Path

#: An example and, below it, the output it states.
EXAMPLE = re.compile(r"^```python\n(.*?)^```\n(?:\n```text\n(.*?)^```\n)?", re.M | re.S)
#: Other simulators that a page compares with; few readers have them all.
COMPARED = ("brian2", "snntorch", "spikingjelly")
#: A TOML file that the reader saves under the name in its first line.
SAVED_FILE = re.compile(r"^```toml\n(# (\w+\.toml)\n.*?)^```\n", re.M | re.S)


def shows_an_absent_simulator(example: str) -> bool:
    """Tell whether an example imports another simulator that is not installed.

    Parameters
    ----------
    example : str
        Source of the example.

    Returns
    -------
    bool
        True when one of :data:`COMPARED` is imported and cannot be found.
    """
    imported = set(re.findall(r"^(?:import|from) (\w+)", example, re.M))
    return any(name in imported and importlib.util.find_spec(name) is None for name in COMPARED)


def run_examples(page: Path) -> str | None:
    """Save the files of a page and run its examples in order with the names of the earlier ones.

    Parameters
    ----------
    page : Path
        The tutorial.

    Returns
    -------
    str | None
        Where the output differs from the page, what the page states and what was printed; None when
        every example prints what the page states.
    """
    text = page.read_text(encoding="utf-8")
    for content, name in SAVED_FILE.findall(text):
        Path(name).write_text(content, encoding="utf-8")
    names: dict[str, object] = {"__name__": "__main__"}
    for match in EXAMPLE.finditer(text):
        if shows_an_absent_simulator(match[1]):
            continue
        line = text.count("\n", 0, match.start()) + 2
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile("\n" * (line - 1) + match[1], page.name, "exec"), names)
        if match[2] is not None and printed.getvalue() != match[2]:
            return f"{page.name}:{line}\nstated:\n{match[2]}printed:\n{printed.getvalue()}"
    return None


def main(page: str, folder: str) -> int:
    """Run a page in a folder and say where it prints something else than it states.

    Parameters
    ----------
    page : str
        Path of the tutorial.
    folder : str
        Existing folder in which the examples run.

    Returns
    -------
    int
        0 when the page prints what it states, else 1.
    """
    path = Path(page).resolve()
    sys.path.append(str(Path(folder).resolve()))
    with contextlib.chdir(folder):
        difference = run_examples(path)
    if difference is None:
        return 0
    print(difference)
    return 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
