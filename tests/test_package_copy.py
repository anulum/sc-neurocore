# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What a copy of the package source carries

"""A copy of the package holds what Git holds and nothing a developer built beside it."""

import subprocess
from pathlib import Path

from tests.package_copy import copy_package
from tools.host_limits import time_limit


def test_a_copy_leaves_ignored_build_environments_behind(tmp_path: Path) -> None:
    """Tracked and new source files arrive; an ignored environment and library do not."""
    checkout = tmp_path / "checkout"
    package = checkout / "src" / "sc_neurocore"
    contents = {
        "__init__.py": "tracked",
        "accel/mojo/kernel.mojo": "tracked",
        "accel/mojo/new_kernel.mojo": "new and not ignored",
        "accel/mojo/.pixi/lib/python3.15/runtime.py": "ignored",
        "accel/go/libkernel.so": "ignored",
    }
    for name, content in contents.items():
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        (package / name).write_text(content)
    (checkout / ".gitignore").write_text(".pixi/\n*.so\n")
    tracked = [str(package / name) for name, content in contents.items() if content == "tracked"]
    subprocess.run(["git", "init", "--quiet", str(checkout)], check=True, timeout=time_limit(30))
    subprocess.run(
        ["git", "-C", str(checkout), "add", *tracked], check=True, timeout=time_limit(30)
    )

    copy = copy_package(tmp_path / "installed" / "sc_neurocore", checkout)

    arrived = {
        str(path.relative_to(copy)): path.read_text() for path in copy.rglob("*") if path.is_file()
    }
    assert arrived == {name: content for name, content in contents.items() if content != "ignored"}
