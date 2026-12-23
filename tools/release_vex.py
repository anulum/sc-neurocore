# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The VEX document of a release

"""Write the VEX document of a release from its SBOMs and the reviewed analyses.

A release carries a CycloneDX 1.6 VEX document beside its SBOMs. It says, for every known
vulnerability of a component that an SBOM lists, whether the release is affected. An empty list
means that OSV knew no vulnerability of any listed component when the release was built.

Every component with a package URL is looked up in OSV, with the client and the evidence files of
``tools.security_scan``. The document is refused, and the release stops, when

- an SBOM has no serial number, or a library in it has no versioned package URL;
- OSV does not answer for every component;
- a reported vulnerability has no analysis in ``security/vex_analyses.json``, or more than one;
- an analysis matches no reported vulnerability, so that none outlives its reason;
- an analysis has a state that a release may not ship with, a ``not_affected`` analysis names no
  CycloneDX justification, or its detail is empty.

Run it as ``python -m tools.release_vex`` from the repository root.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
import json
from pathlib import Path
import re
import sys
from typing import Any
import uuid

from tools.security_scan.locked_dependency_reports import audit_osv_queries

#: States of the CycloneDX analysis with which a release may ship.
SHIPPABLE_STATES = frozenset(
    {"not_affected", "false_positive", "resolved", "resolved_with_pedigree"}
)
#: Justifications CycloneDX 1.6 admits for ``not_affected``.
JUSTIFICATIONS = frozenset(
    {
        "code_not_present",
        "code_not_reachable",
        "requires_configuration",
        "requires_dependency",
        "requires_environment",
        "protected_by_compiler",
        "protected_at_runtime",
        "protected_at_perimeter",
        "protected_by_mitigating_control",
    }
)
#: Queries OSV accepts in one batch.
BATCH = 1000
_SERIAL = re.compile(r"urn:uuid:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_PURL = re.compile(r"(pkg:[^@?#]+)@([^@?#]+)(?:\?[^#]*)?(?:#.*)?")
_FIELDS = {"id", "component", "state", "justification", "detail"}

#: Looks up package queries in OSV and keeps the evidence in a new directory.
Audit = Callable[[tuple[dict[str, Any], ...], Path], Mapping[str, Any]]


class VexError(Exception):
    """An input cannot be used, or the release cannot be described truthfully."""


@dataclass(frozen=True)
class Analysis:
    """One reviewed analysis of a vulnerability in one component.

    Attributes
    ----------
    vulnerability : str
        The OSV identifier.
    component : str
        The package URL of the component without its version.
    state : str
        The CycloneDX analysis state.
    justification : str | None
        The CycloneDX justification; ``not_affected`` needs one.
    detail : str
        Why the state holds for this release.
    """

    vulnerability: str
    component: str
    state: str
    justification: str | None
    detail: str


@dataclass(frozen=True)
class Component:
    """One component of an SBOM that OSV is asked about.

    Attributes
    ----------
    link : str
        BOM-Link of the component in its SBOM.
    package : str
        The package URL without version, qualifiers and subpath.
    version : str
        The version as the package URL writes it.
    """

    link: str
    package: str
    version: str


def read_json(path: Path) -> object:
    """Return the JSON document of a file.

    Parameters
    ----------
    path : Path
        File to read.

    Returns
    -------
    object
        The decoded document.

    Raises
    ------
    VexError
        If the file cannot be read or holds no JSON.
    """
    try:
        document: object = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as error:
        raise VexError(f"cannot read {path.name}: {error}") from error
    return document


def _moment(text: str) -> datetime:
    """Read an ISO 8601 time and refuse one without a time zone."""
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        raise VexError(f"the timestamp {text} has no time zone")
    return moment


def _analysis(entry: object) -> Analysis:
    """Read one entry of the analyses file."""
    if not isinstance(entry, dict) or set(entry) - _FIELDS:
        raise VexError(f"an analysis has only the fields {', '.join(sorted(_FIELDS))}")
    values = [entry.get(key) for key in ("id", "component", "state", "detail")]
    if not all(isinstance(value, str) and value.strip() for value in values):
        raise VexError("an analysis needs an id, a component, a state and a detail")
    identifier, component, state, detail = (str(value).strip() for value in values)
    justification = entry.get("justification")
    if state not in SHIPPABLE_STATES:
        raise VexError(f"{identifier}: a release cannot ship in the state {state!r}")
    if state == "not_affected" and justification not in JUSTIFICATIONS:
        raise VexError(f"{identifier}: not_affected needs a CycloneDX justification")
    if state != "not_affected" and justification is not None:
        raise VexError(f"{identifier}: only not_affected takes a justification")
    return Analysis(identifier, component, state, justification, detail)


def read_analyses(document: object) -> list[Analysis]:
    """Return the reviewed analyses of the repository.

    Parameters
    ----------
    document : object
        The decoded ``security/vex_analyses.json``.

    Returns
    -------
    list[Analysis]
        The analyses in file order.

    Raises
    ------
    VexError
        If the document is not ``{"analyses": [...]}``, or an analysis is malformed or not one a
        release may ship with.
    """
    entries = document.get("analyses") if isinstance(document, dict) else None
    if not isinstance(entries, list):
        raise VexError('the analyses file must be {"analyses": [...]}')
    return [_analysis(entry) for entry in entries]


def read_components(sbom: object) -> tuple[str, list[Component]]:
    """Return the BOM-Link of an SBOM and its components with a package URL.

    Parameters
    ----------
    sbom : object
        A decoded CycloneDX JSON document.

    Returns
    -------
    tuple[str, list[Component]]
        ``urn:cdx:<serial>/<version>`` and the components in document order. Entries without a
        package URL that are not libraries, such as the scanned lock file, are left out.

    Raises
    ------
    VexError
        If the SBOM has no serial number, version or component list, or a library in it has no
        reference or no versioned package URL.
    """
    if not isinstance(sbom, dict):
        raise VexError("an SBOM must be a CycloneDX JSON document")
    serial, version, entries = (sbom.get(key) for key in ("serialNumber", "version", "components"))
    if (
        not isinstance(serial, str)
        or _SERIAL.fullmatch(serial) is None
        or type(version) is not int
        or not isinstance(entries, list)
    ):
        raise VexError("an SBOM needs a serial number, a version and components")
    link = f"urn:cdx:{serial.removeprefix('urn:uuid:')}/{version}"
    components = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise VexError("an SBOM component must be an object")
        if "purl" not in entry and entry.get("type") != "library":
            continue
        purl, reference = _PURL.fullmatch(str(entry.get("purl"))), entry.get("bom-ref")
        if purl is None or not isinstance(reference, str):
            raise VexError(
                f"component {entry.get('name')!r} needs a reference and a versioned purl"
            )
        components.append(Component(f"{link}#{reference}", purl[1], purl[2]))
    return link, components


def find_vulnerabilities(
    components: Sequence[Component], evidence: Path, audit: Audit = audit_osv_queries
) -> list[tuple[Component, str]]:
    """Ask OSV for the known vulnerabilities of components.

    Parameters
    ----------
    components : Sequence[Component]
        Components to look up.
    evidence : Path
        New directory for the requests, the raw answers and their receipts.
    audit : Audit, default=audit_osv_queries
        The OSV client.

    Returns
    -------
    list[tuple[Component, str]]
        Each component with the OSV identifier of one of its vulnerabilities, without repetition.
    """
    found: list[tuple[Component, str]] = []
    evidence.mkdir(parents=True)
    for start in range(0, len(components), BATCH):
        batch = components[start : start + BATCH]
        queries = tuple({"package": {"purl": f"{c.package}@{c.version}"}} for c in batch)
        report = audit(queries, evidence / f"batch-{start // BATCH + 1}")
        for component, records in zip(batch, report["results"], strict=True):
            found += [(component, name) for name in sorted({record["id"] for record in records})]
    return found


def write_statements(
    found: Sequence[tuple[Component, str]], analyses: Sequence[Analysis]
) -> list[dict[str, object]]:
    """Return one VEX statement for each reported vulnerability of a package.

    Parameters
    ----------
    found : Sequence[tuple[Component, str]]
        Components with their vulnerabilities, from :func:`find_vulnerabilities`.
    analyses : Sequence[Analysis]
        The reviewed analyses.

    Returns
    -------
    list[dict[str, object]]
        CycloneDX vulnerability objects, ordered by package and identifier. Components of one
        package share a statement.

    Raises
    ------
    VexError
        If a vulnerability does not have exactly one analysis, or an analysis matches none.
    """
    affected: dict[tuple[str, str], list[str]] = {}
    for component, identifier in found:
        affected.setdefault((component.package, identifier), []).append(component.link)
    statements: list[dict[str, object]] = []
    for (package, identifier), links in sorted(affected.items()):
        matching = [a for a in analyses if (a.component, a.vulnerability) == (package, identifier)]
        if len(matching) != 1:
            raise VexError(f"{identifier} in {package} needs exactly one reviewed analysis")
        analysis = {"state": matching[0].state, "detail": matching[0].detail}
        if matching[0].justification is not None:
            analysis["justification"] = matching[0].justification
        statements.append(
            {
                "bom-ref": f"{identifier}@{package}",
                "id": identifier,
                "source": {"name": "OSV", "url": f"https://osv.dev/vulnerability/{identifier}"},
                "affects": [{"ref": link} for link in sorted(set(links))],
                "analysis": analysis,
            }
        )
    stale = [a.vulnerability for a in analyses if (a.component, a.vulnerability) not in affected]
    if stale:
        raise VexError(f"analyses match no reported vulnerability: {', '.join(stale)}")
    return statements


def build_document(
    version: str,
    links: Sequence[str],
    audited: int,
    statements: Sequence[Mapping[str, object]],
    moment: datetime,
) -> dict[str, object]:
    """Return the CycloneDX document that holds the statements.

    Parameters
    ----------
    version : str
        The released version.
    links : Sequence[str]
        BOM-Links of the SBOMs the statements refer to.
    audited : int
        Number of components looked up.
    statements : Sequence[Mapping[str, object]]
        The VEX statements.
    moment : datetime
        Time of the release commit, with a time zone.

    Returns
    -------
    dict[str, object]
        The document. Its serial number follows from the released version alone.
    """
    purl = f"pkg:pypi/sc-neurocore@{version}"
    properties = [{"name": "sc-neurocore:vex:sbom", "value": link} for link in links]
    properties.append({"name": "sc-neurocore:vex:audited-components", "value": str(audited)})
    return {
        "$schema": "http://cyclonedx.org/schema/bom-1.6.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "serialNumber": f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, purl + '#vex')}",
        "version": 1,
        "metadata": {
            "timestamp": moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "component": {
                "bom-ref": purl,
                "type": "library",
                "name": "sc-neurocore",
                "version": version,
                "purl": purl,
            },
            "properties": properties,
        },
        "vulnerabilities": list(statements),
    }


def main(argv: Sequence[str] | None = None, audit: Audit = audit_osv_queries) -> int:
    """Write the VEX document named on the command line.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command arguments; ``None`` takes those of the process.
    audit : Audit, default=audit_osv_queries
        The OSV client.

    Returns
    -------
    int
        0 when the document was written, 1 when the release was refused.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--sbom", type=Path, action="append", required=True)
    parser.add_argument("--analyses", type=Path, default=Path("security/vex_analyses.json"))
    parser.add_argument("--version", required=True)
    parser.add_argument("--timestamp", required=True, help="ISO 8601 time with a zone")
    parser.add_argument("--evidence", type=Path, required=True, help="new directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        moment = _moment(args.timestamp)
        analyses = read_analyses(read_json(args.analyses))
        links, components = [], []
        for path in args.sbom:
            link, listed = read_components(read_json(path))
            links.append(link)
            components += listed
        statements = write_statements(
            find_vulnerabilities(components, args.evidence, audit), analyses
        )
    except (OSError, ValueError, VexError) as error:
        print(f"release VEX refused: {error}", file=sys.stderr)
        return 1
    document = build_document(args.version, links, len(components), statements, moment)
    args.output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"{args.output.name}: {len(components)} components, {len(statements)} statements")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
