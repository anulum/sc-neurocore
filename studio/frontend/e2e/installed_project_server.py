# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Desktop backend lifecycle for installed project recovery

"""Keep one installed Studio backend alive while its browser owns the input pipe."""

from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

from sc_neurocore.studio.desktop.runtime import DesktopBackend


def main() -> None:
    """Admit a desktop process and wait for its browser to finish before checking cleanup."""
    root = Path(sys.argv[1]).resolve()
    env = dict(os.environ)
    env.pop("SC_NEUROCORE_STUDIO_PROJECT_ROOT", None)
    for key in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME"):
        directory = root / key
        directory.mkdir(parents=True, exist_ok=True)
        env[key] = str(directory)
    # Read the host policy without exposing the source tree to the installed interpreter.
    policy = Path(__file__).resolve().parents[3] / "tools" / "host_limits.py"
    time_limit = runpy.run_path(str(policy))["time_limit"]
    backend = DesktopBackend(env)
    try:
        instance = backend.start(timeout_seconds=time_limit(60))
        print(
            json.dumps(
                {
                    "pid": instance.pid,
                    "origin": instance.origin,
                    "projectRoot": str(instance.project_root),
                    "ui": instance.ui_sha256,
                }
            ),
            flush=True,
        )
        sys.stdin.read()
    finally:
        report = backend.close()
    assert report is not None and report.reaped and report.returncode == 0, report


if __name__ == "__main__":
    main()
