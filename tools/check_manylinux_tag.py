# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A native wheel's manylinux tag claims no older glibc than its symbols need

"""Refuse a Linux wheel whose platform tag promises more than auditwheel measures.

``auditwheel show --json`` reads the shared objects of a wheel and reports the most permissive
manylinux tag they are consistent with. A wheel tagged ``manylinux_2_X`` promises to run on glibc
2.X; the promise holds only when X is at least the glibc minor auditwheel measured. A wheel that
links a library outside the manylinux policy, uses an unsupported instruction-set extension or is
only consistent with a plain ``linux_*`` tag is refused too.

Usage: ``python tools/check_manylinux_tag.py WHEEL [WHEEL ...]``
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

RunCommand = Callable[..., subprocess.CompletedProcess[str]]

MANYLINUX = re.compile(r"^manylinux_(\d+)_(\d+)_(\w+)$")


def platform_tags(wheel: str) -> list[str]:
    """Return the platform tags of a wheel file name.

    Parameters
    ----------
    wheel : str
        The wheel file name or path.

    Returns
    -------
    list[str]
        The dot-separated platform tags of the last name field.
    """
    return Path(wheel).name.removesuffix(".whl").split("-")[-1].split(".")


def problems(wheel: str, audit: dict[str, Any]) -> list[str]:
    """Return why a wheel's tag or contents break the manylinux policy auditwheel measured.

    Parameters
    ----------
    wheel : str
        The wheel file name or path.
    audit : dict[str, Any]
        The ``auditwheel show --json`` report of the wheel.

    Returns
    -------
    list[str]
        One message per problem; empty when the wheel keeps its promise.
    """
    found = []
    measured = MANYLINUX.match(str(audit.get("overall_tag", "")))
    if audit.get("pure"):
        found.append("auditwheel reads it as a pure-Python wheel")
    if measured is None:
        found.append(f"only consistent with {audit.get('overall_tag')!r}, not with a manylinux tag")
    if audit.get("unsupported_isa"):
        found.append("uses an instruction-set extension the manylinux policy does not allow")
    if audit.get("external_libs"):
        found.append(
            f"links libraries outside the manylinux policy: {sorted(audit['external_libs'])}"
        )
    for tag in platform_tags(wheel):
        claimed = MANYLINUX.match(tag)
        if claimed is None:
            found.append(f"platform tag {tag!r} is not a manylinux tag")
        elif measured is not None:
            claimed_glibc = (int(claimed.group(1)), int(claimed.group(2)))
            needed_glibc = (int(measured.group(1)), int(measured.group(2)))
            if claimed_glibc < needed_glibc or claimed.group(3) != measured.group(3):
                found.append(f"tag {tag} promises less than the measured {audit['overall_tag']}")
    return found


def main(argv: Sequence[str] | None = None, run: RunCommand = subprocess.run) -> int:
    """Audit each wheel.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Wheel paths; ``sys.argv[1:]`` when omitted.
    run : RunCommand, default=subprocess.run
        Runs ``auditwheel``.

    Returns
    -------
    int
        0 when every wheel keeps its manylinux promise, 1 otherwise, 2 without a wheel.
    """
    wheels = list(sys.argv[1:] if argv is None else argv)
    if not wheels:
        print("usage: python tools/check_manylinux_tag.py WHEEL [WHEEL ...]", file=sys.stderr)
        return 2
    failed = False
    for wheel in wheels:
        shown = run(
            ["auditwheel", "show", "--json", wheel], check=True, capture_output=True, text=True
        )
        audit = json.loads(shown.stdout)
        found = problems(wheel, audit)
        print(
            f"{Path(wheel).name}: measured {audit.get('overall_tag')}"
            + ("" if found else ", tag kept")
        )
        for problem in found:
            print(f"  {problem}", file=sys.stderr)
        failed = failed or bool(found)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
