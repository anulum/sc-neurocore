# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — crates.io release status of the engine crate

"""Report whether the engine crate version in a Cargo manifest is already on crates.io.

The publish workflow uploads the crate only when this reports ``unpublished``,
and a dispatch without publishing runs the same query, so the registry path is
proven before a tag needs it. With ``--packages`` a published version counts only
when its checksum is that of the crate which ``cargo package`` wrote there: cargo
packs the same sources into the same bytes, so another checksum means that
crates.io holds other sources under this version. crates.io refuses clients that
do not identify themselves, so every query names this project and its contact URL.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import sys
import tomllib
import urllib.error
import urllib.request

CRATES_API = "https://crates.io/api/v1/crates"
USER_AGENT = "sc-neurocore-release (+https://github.com/anulum/sc-neurocore)"
_BODY_LIMIT = 4096


def crate_identity(manifest: Path) -> tuple[str, str]:
    """Read the literal package name and version from a Cargo manifest.

    Parameters
    ----------
    manifest : Path
        Cargo.toml of the crate to publish.

    Returns
    -------
    tuple[str, str]
        Package name and version.

    Raises
    ------
    ValueError
        The manifest has no package table or no literal name and version, for
        example a version inherited from a workspace.
    """
    package = tomllib.loads(manifest.read_text(encoding="utf-8")).get("package")
    name = package.get("name") if isinstance(package, dict) else None
    version = package.get("version") if isinstance(package, dict) else None
    if not isinstance(name, str) or not name or not isinstance(version, str) or not version:
        raise ValueError(f"{manifest} names no literal package name and version.")
    return name, version


def release_record(
    name: str, version: str, api: str = CRATES_API, timeout: float = 30.0
) -> bytes | None:
    """Ask the registry for its record of one crate version.

    Parameters
    ----------
    name : str
        Crate name.
    version : str
        Exact crate version.
    api : str, default=CRATES_API
        Base address of the crates API.
    timeout : float, default=30.0
        Seconds to wait for the connection and each read before failing.

    Returns
    -------
    bytes | None
        The body of the answer with HTTP 200, or None with HTTP 404.

    Raises
    ------
    RuntimeError
        The registry answered with any other status; the message keeps the
        status and the start of the response body.
    OSError
        The registry could not be reached.
    """
    request = urllib.request.Request(f"{api}/{name}/{version}", headers={"User-Agent": USER_AGENT})
    try:
        # The address is the fixed crates API or an explicit test or mirror base.
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            status = response.status
            record: bytes = response.read()
    except urllib.error.HTTPError as error:
        with error:
            if error.code == 404:
                return None
            body = error.read(_BODY_LIMIT).decode("utf-8", "replace")
        raise RuntimeError(f"crates.io answered HTTP {error.code} for {name} {version}: {body}")
    if status != 200:
        raise RuntimeError(f"crates.io answered HTTP {status} for {name} {version}.")
    return record


def release_status(name: str, version: str, api: str = CRATES_API, timeout: float = 30.0) -> str:
    """Ask the registry whether one crate version exists.

    Parameters
    ----------
    name : str
        Crate name.
    version : str
        Exact crate version.
    api : str, default=CRATES_API
        Base address of the crates API.
    timeout : float, default=30.0
        Seconds to wait for the connection and each read before failing.

    Returns
    -------
    str
        ``published`` for HTTP 200 and ``unpublished`` for HTTP 404.

    Notes
    -----
    Any other answer raises RuntimeError and an unreachable registry OSError, both
    from `release_record`.
    """
    return "unpublished" if release_record(name, version, api, timeout) is None else "published"


def check_same_crate(crate: Path, record: bytes) -> None:
    """Refuse a packaged crate whose bytes are not the ones that crates.io holds.

    Parameters
    ----------
    crate : Path
        File that ``cargo package`` wrote for this version.
    record : bytes
        Record of the version, as crates.io answered it.

    Raises
    ------
    RuntimeError
        The record names no checksum, or the checksum of another file.
    """
    version = json.loads(record).get("version")
    published = version.get("checksum") if isinstance(version, dict) else None
    if not isinstance(published, str):
        raise RuntimeError("the record of crates.io names no checksum.")
    built = hashlib.sha256(crate.read_bytes()).hexdigest()
    if built != published:
        raise RuntimeError(
            f"crates.io holds {published} for {crate.name}, and this source gives {built}. "
            "Do not reuse the version; publish the next one."
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Print the release status of the crate a manifest describes.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; the process arguments by default.

    Returns
    -------
    int
        Zero after printing ``published`` or ``unpublished``; one after a
        manifest or registry failure or a crate that differs from the published
        one, which is reported on standard error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--api", default=CRATES_API)
    parser.add_argument("--packages", type=Path, help="directory that cargo package wrote to")
    args = parser.parse_args(argv)
    try:
        name, version = crate_identity(args.manifest)
        record = release_record(name, version, args.api)
        if record is not None and args.packages is not None:
            check_same_crate(args.packages / f"{name}-{version}.crate", record)
    except (OSError, RuntimeError, ValueError, tomllib.TOMLDecodeError) as error:
        print(f"crates.io release status unavailable: {error}", file=sys.stderr)
        return 1
    status = "unpublished" if record is None else "published"
    print(status)
    print(f"{name} {version} is {status} on crates.io.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
