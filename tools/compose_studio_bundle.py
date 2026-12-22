# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Complete desktop bundle from an assembled runtime

"""Add the bootstrap and the icon to an assembled runtime and seal the complete bundle."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from sc_neurocore.studio.desktop.bundle import BundleManifest, create_bundle_manifest

_PACKAGE = Path("lib/python3.14/site-packages/sc_neurocore/studio/desktop")
_ENGINE_LOCALES = Path("lib/python3.14/site-packages/PySide6/Qt/resources/locales")


def compose_bundle(
    runtime: Path, assembly: Path, output: Path, *, version: str, compatibility_key: str
) -> BundleManifest:
    """Copy one assembled runtime into a new bundle directory and seal it.

    The bootstrap and the icon come from the package installed in that runtime, so the
    bundle never mixes them with another source revision. The bundle also holds the empty
    directory that Qt WebEngine creates beside its resources when it shows the first page.
    Created later, it would be a change of the sealed content, and the installer refuses to
    replace, roll back or remove a changed version.

    Parameters
    ----------
    runtime : pathlib.Path
        Standalone interpreter prefix that holds the complete installed closure. It is
        read only.
    assembly : pathlib.Path
        The ``result.json`` that the wheel assembly wrote for this runtime.
    output : pathlib.Path
        New bundle directory outside the runtime.
    version : str
        Distribution version of the bundle.
    compatibility_key : str
        Data-contract digest that the caller declares. Composing a bundle does not
        qualify it.

    Returns
    -------
    BundleManifest
        Sealed content inventory, also written to ``bundle.json``.

    Raises
    ------
    ValueError
        The receipt does not record a completed assembly of this runtime, or the output
        lies inside the runtime.
    DesktopStartRefused
        The metadata or the composed payload is refused by the bundle contract. It is a
        ``ValueError`` too.
    OSError
        Reading the runtime or writing the bundle fails; an existing output is one case, and
        a runtime that already has the web engine's directory another.
    """
    runtime = runtime.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(runtime):
        raise ValueError("The bundle must be written outside the assembled runtime.")
    receipt: object = json.loads(assembly.read_bytes())
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema_version") != "studio.desktop.runtime-assembly.v2"
        or receipt.get("state") != "installed"
        or receipt.get("runtime") != str(runtime)
    ):
        raise ValueError("The receipt does not record a completed assembly of this runtime.")
    output.mkdir()
    shutil.copytree(runtime, output / "runtime", symlinks=True)
    (output / "runtime" / _ENGINE_LOCALES).mkdir()
    icons = output / "share/icons"
    icons.mkdir(parents=True)
    shutil.copyfile(runtime / _PACKAGE / "icon.svg", icons / "snn-studio.svg")
    bootstrap = output / "install.sh"
    shutil.copyfile(runtime / _PACKAGE / "install.sh", bootstrap)
    bootstrap.chmod(0o755)
    return create_bundle_manifest(output, version=version, compatibility_key=compatibility_key)


def main() -> int:
    """Compose one bundle through the public tools command.

    Returns
    -------
    int
        Zero after a sealed bundle; one after a refused input or a filesystem failure,
        which can leave an unsealed output directory for inspection. Parser errors retain
        argparse's normal status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--assembly", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--compatibility-key", required=True)
    args = parser.parse_args()
    try:
        manifest = compose_bundle(
            args.runtime,
            args.assembly,
            args.output,
            version=args.version,
            compatibility_key=args.compatibility_key,
        )
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"Sealed SNN Studio {manifest.version} ({manifest.build_id}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
