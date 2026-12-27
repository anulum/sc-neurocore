# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — DPI optional native-library loading contracts

"""The engine extension of the DPI model is found from a source checkout."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
import sysconfig

from tools.host_limits import time_limit


def test_checkout_bridge_discovers_maturin_compiled_extensions(tmp_path: Path) -> None:
    """Load each compiled extension when a source checkout shadows its package."""
    repository = Path(__file__).resolve().parents[1]
    source_package = repository / "bridge" / "sc_neurocore_engine"
    checkout_package = tmp_path / "sc_neurocore_engine"
    shutil.copytree(
        source_package,
        checkout_package,
        ignore=shutil.ignore_patterns("*.so", "*.pyd", "__pycache__"),
    )

    extension_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    assert isinstance(extension_suffix, str) and extension_suffix
    purelib = Path(sysconfig.get_path("purelib"))
    compiled_extensions = sorted(
        {
            *source_package.glob(f"sc_neurocore_engine*{extension_suffix}"),
            *(purelib / "sc_neurocore_engine").glob(f"sc_neurocore_engine*{extension_suffix}"),
        }
    )
    assert compiled_extensions, "maturin-compiled engine extension is required"

    script = (
        "import importlib, pathlib, sys; "
        "package = importlib.import_module('sc_neurocore_engine'); "
        "extension = importlib.import_module('sc_neurocore_engine.sc_neurocore_engine'); "
        "expected = pathlib.Path(sys.argv[1]).resolve(); "
        "actual = pathlib.Path(extension.__file__).resolve(); "
        "assert actual == expected, (actual, expected); "
        "assert package.DPINeuron is extension.DPINeuron; "
        "assert package.dpi_neuron_simulate_complete is "
        "extension.dpi_neuron_simulate_complete"
    )
    # ``python -S`` disables the site module (so purelib / usersite are not
    # auto-appended). Dependencies such as NumPy often live only in the user
    # site on developer workstations; purelib alone is insufficient.
    dependency_roots = [str(purelib)]
    user_site = site.getusersitepackages()
    if user_site and user_site not in dependency_roots:
        dependency_roots.append(user_site)

    for extension in compiled_extensions:
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            (str(tmp_path), str(extension.parent.parent), *dependency_roots)
        )
        completed = subprocess.run(
            [sys.executable, "-S", "-c", script, str(extension)],
            cwd=tmp_path,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=time_limit(30),
        )
        assert completed.returncode == 0, (
            f"checkout bridge failed for {extension}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
