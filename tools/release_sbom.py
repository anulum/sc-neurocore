# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Package URLs of our own packages in the release SBOM

"""Give our own packages their package URL in the SBOM of a release.

The release SBOM is read from the environment in which the release wheels were accepted. Those
wheels come from local files, and ``cyclonedx-py`` writes no package URL for a package installed
from a file. A reader could then not match the two packages the release is about with an advisory.

The file is completed in place. It is refused when one of our packages is missing or has another
version than the release, or when any other library has no package URL.

Run it as ``python -m tools.release_sbom`` from the repository root.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import re
import sys

#: Our distributions in the installed environment, by normalised name.
OWN_PACKAGES = ("sc-neurocore", "sc-neurocore-engine")


class SbomError(Exception):
    """The SBOM does not describe the release."""


def complete_sbom(document: object, version: str) -> dict[str, object]:
    """Return the SBOM with a package URL on each of our packages.

    Parameters
    ----------
    document : object
        The decoded CycloneDX document that ``cyclonedx-py environment`` wrote.
    version : str
        The released version.

    Returns
    -------
    dict[str, object]
        The same document. Only missing package URLs are added.

    Raises
    ------
    SbomError
        If the document has no components, one of our packages is absent or has another version,
        or another library has no package URL.
    """
    components = document.get("components") if isinstance(document, dict) else None
    if not isinstance(document, dict) or not isinstance(components, list):
        raise SbomError("the SBOM must be a CycloneDX document with components")
    missing = set(OWN_PACKAGES)
    for component in components:
        if not isinstance(component, dict) or component.get("type") != "library":
            continue
        name = re.sub(r"[-_.]+", "-", str(component.get("name"))).lower()
        if name in OWN_PACKAGES:
            if component.get("version") != version:
                raise SbomError(f"{name} is {component.get('version')}, not {version}")
            component.setdefault("purl", f"pkg:pypi/{name}@{version}")
            missing.discard(name)
        elif not component.get("purl"):
            raise SbomError(f"{name} has no package URL")
    if missing:
        raise SbomError(f"the environment does not contain {', '.join(sorted(missing))}")
    return document


def main(argv: Sequence[str] | None = None) -> int:
    """Complete the SBOM named on the command line.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command arguments; ``None`` takes those of the process.

    Returns
    -------
    int
        0 when the file was completed, 1 when it was refused and left as it was.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--version", required=True)
    parser.add_argument("sbom", type=Path)
    args = parser.parse_args(argv)
    path: Path = args.sbom
    try:
        document = complete_sbom(json.loads(path.read_text("utf-8")), args.version)
    except (OSError, ValueError, SbomError) as error:
        print(f"release SBOM refused: {error}", file=sys.stderr)
        return 1
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"{path.name}: package URLs of {', '.join(OWN_PACKAGES)} are present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
