# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Register of withdrawn native sources

"""Name the native sources whose removal the project owner has decided.

The documentation checks of Go and Rust hold every later commit to the source files of an
earlier one, so that nobody repays undocumented items by deleting them. A file in
``tools/withdrawn_sources.toml`` may be gone.
"""

from __future__ import annotations

import tomllib
from datetime import date
from pathlib import Path, PurePosixPath

#: The register, relative to the repository.
REGISTER = "tools/withdrawn_sources.toml"
_FIELDS = {"path", "decided", "reason"}


class WithdrawnSourceError(ValueError):
    """The register is damaged or names a source that is still there."""


def withdrawn_sources(root: Path, suffix: str) -> frozenset[str]:
    """Return the withdrawn sources of one language.

    Parameters
    ----------
    root : Path
        The repository. One without a register has withdrawn nothing.
    suffix : str
        File name suffix of the language, for example ``.go``.

    Returns
    -------
    frozenset[str]
        Paths below ``root`` with forward slashes.

    Raises
    ------
    WithdrawnSourceError
        If an entry is incomplete, stands twice, does not name a plain path or names a file
        that exists.
    """
    register = root / REGISTER
    if not register.is_file():
        return frozenset()
    try:
        document = tomllib.loads(register.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise WithdrawnSourceError(f"{REGISTER} cannot be read: {exc}") from exc
    entries = document.get("source")
    if set(document) != {"source"} or not isinstance(entries, list):
        raise WithdrawnSourceError(f"{REGISTER} holds [[source]] entries and nothing else.")
    paths: set[str] = set()
    for entry in entries:
        path = _checked_path(entry)
        if path in paths:
            raise WithdrawnSourceError(f"{REGISTER} names {path} twice.")
        if (root / path).exists() or (root / path).is_symlink():
            raise WithdrawnSourceError(f"{REGISTER} names {path}, which is still there.")
        paths.add(path)
    return frozenset(path for path in paths if path.endswith(suffix))


def _checked_path(entry: object) -> str:
    """Return the path of a complete entry."""
    if not isinstance(entry, dict) or set(entry) != _FIELDS:
        raise WithdrawnSourceError(f"An entry of {REGISTER} needs path, decided and reason.")
    path, decided, reason = (entry[name] for name in ("path", "decided", "reason"))
    if not (isinstance(path, str) and isinstance(decided, str) and isinstance(reason, str)):
        raise WithdrawnSourceError(f"The fields of an entry of {REGISTER} are texts.")
    plain = PurePosixPath(path)
    if plain.is_absolute() or ".." in plain.parts or str(plain) != path or not plain.suffix:
        raise WithdrawnSourceError(f"{REGISTER} needs the plain path of a file, not {path!r}.")
    try:
        date.fromisoformat(decided)
    except ValueError as exc:
        raise WithdrawnSourceError(f"{path} has no date of the decision: {decided!r}.") from exc
    if not reason.strip():
        raise WithdrawnSourceError(f"{path} has no reason.")
    return path


__all__ = ["REGISTER", "WithdrawnSourceError", "withdrawn_sources"]
