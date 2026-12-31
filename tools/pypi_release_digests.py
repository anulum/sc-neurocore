# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Comparison of built distributions with the files on PyPI

"""Refuse built distributions that differ from the files PyPI holds under their names.

The publish workflow lets the upload skip a file that PyPI already holds, so that a run
can be repeated after another channel failed. A rebuilt file with other bytes would be
skipped as well, and the release would keep a file that this run neither built nor
tested. Every build job therefore compares its files with the index first. PyPI never
accepts a second file under a used name, so the answer stays true until the upload.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import hashlib
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

SIMPLE_INDEX = "https://pypi.org/simple"
USER_AGENT = "sc-neurocore-release (+https://github.com/anulum/sc-neurocore)"
_JSON_FORM = "application/vnd.pypi.simple.v1+json"
_CONNECTIONS: Mapping[str, type[HTTPConnection]] = {
    "https": HTTPSConnection,
    "http": HTTPConnection,
}


def built_distributions(folder: Path) -> list[Path]:
    """List the wheels and source archives of one output folder.

    Parameters
    ----------
    folder : Path
        Folder that the build wrote.

    Returns
    -------
    list[Path]
        Every ``.whl`` and ``.tar.gz`` file, ordered by name.

    Raises
    ------
    ValueError
        The folder holds no distribution, so there is nothing to compare.
    """
    files = sorted(path for form in ("*.whl", "*.tar.gz") for path in folder.glob(form))
    if not files:
        raise ValueError(f"{folder} holds no wheel and no source archive.")
    return files


def project_of(distribution: Path) -> str:
    """Return the normalised project name at the start of a distribution's file name.

    Parameters
    ----------
    distribution : Path
        Wheel or source archive.

    Returns
    -------
    str
        Name as the simple index spells it, for example ``sc-neurocore-engine``.
    """
    return re.sub(r"[-_.]+", "-", distribution.name.split("-", 1)[0]).lower()


def published_digests(
    project: str, index: str = SIMPLE_INDEX, timeout: float = 30.0
) -> dict[str, str]:
    """Ask the index for the SHA-256 digest of every file of one project.

    Parameters
    ----------
    project : str
        Normalised project name.
    index : str, default=SIMPLE_INDEX
        Base address of a simple index that answers in JSON, over HTTPS or HTTP.
    timeout : float, default=30.0
        Seconds to wait for the connection and each read before failing.

    Returns
    -------
    dict[str, str]
        File name and digest; empty for a project that the index does not know.

    Raises
    ------
    ValueError
        The address has another scheme than HTTPS or HTTP, or the answer is no JSON.
    RuntimeError
        The index answered with an error, or named a file without a SHA-256 digest.

    Notes
    -----
    ``OSError`` passes through when the index cannot be reached, and
    ``http.client.HTTPException`` when its answer is no complete HTTP answer. A
    redirect is an error like every status but 200 and 404.
    """
    address = urlsplit(index)
    if address.scheme not in _CONNECTIONS:
        raise ValueError(f"{index} is no HTTPS or HTTP address.")
    connection = _CONNECTIONS[address.scheme](address.netloc, timeout=timeout)
    try:
        connection.request(
            "GET",
            f"{address.path}/{project}/",
            headers={"Accept": _JSON_FORM, "User-Agent": USER_AGENT},
        )
        response = connection.getresponse()
        if response.status == 404:
            return {}
        if response.status != 200:
            raise RuntimeError(f"The index answered HTTP {response.status} for {project}.")
        answer = json.load(response)
    finally:
        connection.close()
    try:
        return {entry["filename"]: entry["hashes"]["sha256"] for entry in answer["files"]}
    except (KeyError, TypeError):
        raise RuntimeError(
            f"The index gave no SHA-256 digest for every file of {project}."
        ) from None


def differing_files(distributions: Sequence[Path], published: Mapping[str, str]) -> list[str]:
    """Name each built file that the index holds with other bytes.

    Parameters
    ----------
    distributions : Sequence[Path]
        Built wheels and source archives.
    published : Mapping[str, str]
        File names of the index with their SHA-256 digests.

    Returns
    -------
    list[str]
        One line for each differing file, with both digests.
    """
    lines = []
    for path in distributions:
        built = hashlib.sha256(path.read_bytes()).hexdigest()
        held = published.get(path.name, built)
        if held != built:
            lines.append(f"{path.name}: built {built}, PyPI holds {held}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Compare the distributions of a folder with the files on PyPI.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; the process arguments by default.

    Returns
    -------
    int
        Zero when each file is new or equal to the one PyPI holds. One when a file
        differs, when there is nothing to compare, or when the index did not answer;
        the reason goes to standard error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index", default=SIMPLE_INDEX)
    args = parser.parse_args(argv)
    try:
        files = built_distributions(args.folder)
        published: dict[str, str] = {}
        for project in sorted({project_of(path) for path in files}):
            published |= published_digests(project, args.index)
        differing = differing_files(files, published)
    except (HTTPException, OSError, RuntimeError, ValueError) as error:
        print(f"The built files were not compared with PyPI: {error}", file=sys.stderr)
        return 1
    for line in differing:
        print(line, file=sys.stderr)
    if differing:
        print(
            "This version is on PyPI with other bytes. Re-run only the failed jobs, which "
            "keep their files, or publish a new version.",
            file=sys.stderr,
        )
        return 1
    held = sum(path.name in published for path in files)
    print(f"{len(files)} built files compared: {held} equal on PyPI, {len(files) - held} new.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
