# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Description of the benchmark evidence as an RO-Crate

"""Describe the committed benchmark evidence as one research object.

``benchmarks/results`` holds the records behind the published benchmark claims.
``ro-crate-metadata.json`` in that folder makes it an RO-Crate 1.2
(https://w3id.org/ro/crate/1.2): somebody who receives the folder, without the
repository, learns from one file who published it and under which licence, which
files belong to it with their sizes and digests, and which benchmark script
wrote which record at what time.

Only what a record states about itself is taken over. A record without a time
gets none, and one that binds no benchmark script gets no run. Whether a record
still describes the sources of today is not said here but by
:mod:`tools.benchmark_coverage_census`.

The licence files beside the records (``*.license``) are left out: they repeat
the licence of the whole folder.

Usage::

    python tools/benchmark_evidence_crate.py --write
    python tools/benchmark_evidence_crate.py --check

A new record is described once Git tracks it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tools.benchmark_evidence_gate import tracked_files
from tools.json_sidecar import write_and_date_sidecar

CRATE_DIR = "benchmarks/results"
"""The folder that is the crate."""

METADATA = "ro-crate-metadata.json"
"""The file name that the RO-Crate specification asks for."""

SPECIFICATION = "https://w3id.org/ro/crate/1.2"
"""The version of the specification that the crate follows."""

MEDIA_TYPES = {
    ".json": "application/json",
    ".md": "text/markdown",
    ".toml": "application/toml",
}
"""The registered media types of the formats in the folder; everything else is plain text."""

PUBLISHER, CONTACT = "https://www.anulum.li", "mailto:protoscience@anulum.li"
"""The organisation that publishes the evidence, and the address for questions about it."""

PYTHON, PYTHON_VERSION = "https://www.python.org/", "3.14"
"""The language of the benchmark scripts, with the oldest version that the package supports."""

TIME_FIELDS = ("timestamp_utc", "generated_at", "date_utc", "timestamp", "date")
"""The fields in which a record states its time, the most exact ones first."""

DESCRIPTION = (
    "The records behind the published benchmark claims of SC-NeuroCore: measurements of its "
    "models, kernels, compilers and hardware designs, with the formal proof records and the logs "
    "kept beside them. Most records name the digests of the sources they were measured on, the "
    "host and the limits of what they show; read those before citing a number."
)
"""What the folder is, for a reader who has nothing but the folder."""


def record_time(record: object) -> str | None:
    """Return the time that a record states for itself.

    Parameters
    ----------
    record : object
        The parsed content of a JSON file.

    Returns
    -------
    str | None
        The first time field in ISO 8601 form, to the day or finer as recorded. None when the
        record has no such field or none that is a time.
    """
    return _time(record, ("recorded_at_utc", "finished_utc", *TIME_FIELDS))


def _time(record: object, fields: Sequence[str]) -> str | None:
    """Read the first valid timestamp among fields with the requested meaning."""
    if not isinstance(record, dict):
        return None
    for field in fields:
        value = record.get(field)
        if isinstance(value, str):
            try:
                datetime.fromisoformat(value)
            except ValueError:
                continue
            return value.replace(" ", "T")
    return None


def _codec_runners(record: Mapping[str, object]) -> list[str] | None:
    """Select the measured commands of a codec profile from its source digests."""
    profile = record.get("profile")
    installed = "tools/installed_codec_acceptance.py"
    runners: tuple[str, ...]
    if profile == "raster-examples":
        runners = ("examples/codec_benchmark_suite.py",)
    elif profile == "waveform-example":
        runners = ("examples/demo_waveform_codec.py",)
    elif profile == "waveform-container-quality":
        runners = ("benchmarks/bench_waveform_container.py",)
    elif profile == "waveform-recordings":
        runners = (
            "benchmarks/bench_codec_cli.py",
            "benchmarks/bench_codec_file_workflows.py",
            installed,
        )
    elif profile in ("python", "native", "legacy"):
        runners = (installed,)
    else:
        return None
    hashes = record.get("source_hashes")
    return [path for path in runners if path in hashes] if isinstance(hashes, dict) else []


def measuring_scripts(record: object) -> list[str]:
    """Return the benchmark scripts whose digests a record holds.

    Parameters
    ----------
    record : object
        The parsed content of a JSON file, or a part of it.

    Returns
    -------
    list[str]
        Sorted benchmark paths. For a recognised codec report, count the
        commands it ran and omit other scripts recorded as dependencies.
    """

    def found(part: object) -> Iterator[str]:
        """Walk through the tables of the record at any depth."""
        if isinstance(part, dict):
            for key, value in part.items():
                path = PurePosixPath(key)
                if path.parent == PurePosixPath("benchmarks") and path.suffix == ".py":
                    yield key
                yield from found(value)
        elif isinstance(part, list):
            for value in part:
                yield from found(value)

    if isinstance(record, dict) and record.get("schema") == 1:
        runners = _codec_runners(record)
        if runners is not None:
            return sorted(runners)
    return sorted(set(found(record)))


def _file_entity(name: str, content: bytes, record: object) -> dict[str, Any]:
    """Describe one file of the folder."""
    entity: dict[str, Any] = {
        "@id": quote(name),
        "@type": "File",
        "name": name,
        "contentSize": str(len(content)),
        "encodingFormat": MEDIA_TYPES.get(PurePosixPath(name).suffix, "text/plain"),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    if isinstance(record, dict) and isinstance(record.get("benchmark"), str):
        entity["description"] = f"Record of the benchmark {record['benchmark']}"
    elif (parts := PurePosixPath(name).parts)[0] == "formal" and len(parts) > 2:
        entity["description"] = f"Part of the formal proof record of {parts[1]}"
    if time := record_time(record):
        entity["dateCreated"] = time
    return entity


def _run_entity(name: str, record: object, scripts: Mapping[str, str]) -> dict[str, Any]:
    """Describe the run that wrote a record: its scripts, its command and when it was."""
    instruments = [{"@id": address} for address in scripts.values()]
    entity: dict[str, Any] = {
        "@id": f"#run-{quote(name)}",
        "@type": "CreateAction",
        "name": f"Benchmark run that wrote {name}",
        "instrument": instruments if len(instruments) > 1 else instruments[0],
        "result": {"@id": quote(name)},
    }
    if isinstance(record, dict) and isinstance(record.get("command"), str):
        entity["description"] = record["command"]
    if start := _time(record, ("started_utc",)):
        entity["startTime"] = start
    if end := _time(record, ("finished_utc", *TIME_FIELDS)):
        entity["endTime"] = end
    return entity


def build_crate(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Describe the evidence folder of a repository.

    Parameters
    ----------
    repo_root : Path, default=REPO_ROOT
        The top of the repository; ``CITATION.cff`` there names author, licence and address.

    Returns
    -------
    dict[str, Any]
        The JSON-LD document. It depends on the tracked files only, so that two runs agree.

    Raises
    ------
    ValueError
        When no file of the folder is tracked, or no record states a time.
    """
    citation = yaml.safe_load((repo_root / "CITATION.cff").read_text(encoding="utf-8"))
    author, repository = citation["authors"][0], citation["repository-code"]
    source = repository.replace("https://github.com/", "https://raw.githubusercontent.com/")
    licence = f"https://spdx.org/licenses/{citation['license']}"
    prefix = f"{CRATE_DIR}/"
    names = sorted(
        path.removeprefix(prefix)
        for path in tracked_files(repo_root, CRATE_DIR) or ()
        if path != prefix + METADATA and not path.endswith(".license")
    )
    files: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    instruments: dict[str, str] = {}
    for name in names:
        content = (repo_root / CRATE_DIR / name).read_bytes()
        record = json.loads(content) if name.endswith(".json") else None
        files.append(_file_entity(name, content, record))
        if scripts := {path: f"{source}/main/{path}" for path in measuring_scripts(record)}:
            runs.append(_run_entity(name, record, scripts))
            instruments |= scripts
    days = [entity["dateCreated"][:10] for entity in files if "dateCreated" in entity]
    if not days:
        raise ValueError(f"{CRATE_DIR} holds no tracked record that states its time")
    programs = [
        {
            "@id": address,
            "@type": ["File", "SoftwareSourceCode"],
            "name": path,
            "description": "Benchmark script as it is on the main branch today; "
            "the record holds the digest of the version that wrote it",
            "encodingFormat": "text/x-python",
            "programmingLanguage": {"@id": PYTHON},
        }
        for path, address in sorted(instruments.items())
    ]
    graph: list[dict[str, Any]] = [
        {
            "@id": METADATA,
            "@type": "CreativeWork",
            "about": {"@id": "./"},
            "conformsTo": {"@id": SPECIFICATION},
        },
        {
            "@id": "./",
            "@type": "Dataset",
            "name": "SC-NeuroCore benchmark evidence",
            "description": DESCRIPTION,
            "author": {"@id": author["orcid"]},
            "datePublished": max(days),
            "isPartOf": {"@id": repository},
            "license": {"@id": licence},
            "publisher": {"@id": PUBLISHER},
            "hasPart": [{"@id": entity["@id"]} for entity in (*files, *programs)],
            "mentions": [{"@id": entity["@id"]} for entity in runs],
        },
        {
            "@id": author["orcid"],
            "@type": "Person",
            "name": f"{author['given-names']} {author['family-names']}",
            "affiliation": {"@id": PUBLISHER},
        },
        {
            "@id": PUBLISHER,
            "@type": "Organization",
            "name": "ANULUM",
            "url": PUBLISHER,
            "contactPoint": {"@id": CONTACT},
        },
        {
            "@id": CONTACT,
            "@type": "ContactPoint",
            "name": "Questions about the evidence",
            "contactType": "customer support",
            "email": CONTACT.removeprefix("mailto:"),
        },
        {
            "@id": licence,
            "@type": "CreativeWork",
            "name": citation["license"],
            "description": "The licence of every file in this folder.",
        },
        {
            "@id": repository,
            "@type": "SoftwareApplication",
            "name": citation["title"],
            "version": str(citation["version"]),
            "url": repository,
            "identifier": f"https://doi.org/{citation['doi']}",
        },
    ]
    language = {
        "@id": PYTHON,
        "@type": "ComputerLanguage",
        "name": "Python",
        "version": PYTHON_VERSION,
        "url": PYTHON,
    }
    return {
        "@context": f"{SPECIFICATION}/context",
        "@graph": [*graph, language, *files, *programs, *runs],
    }


def encode(crate: Mapping[str, Any]) -> str:
    """Write the document as text, the same one every time.

    Parameters
    ----------
    crate : Mapping[str, Any]
        The document of :func:`build_crate`.

    Returns
    -------
    str
        Indented JSON that ends with a line break.
    """
    return json.dumps(crate, ensure_ascii=False, indent=2) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write or check the description from the command line.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 on success, 1 when ``--check`` finds the file absent or out of date.
    """
    parser = argparse.ArgumentParser(description="Describe the benchmark evidence as an RO-Crate.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write the description")
    mode.add_argument("--check", action="store_true", help="fail when it is out of date")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="top of the repository")
    arguments = parser.parse_args(argv)
    path = arguments.root / CRATE_DIR / METADATA
    text = encode(build_crate(arguments.root))
    if arguments.write:
        write_and_date_sidecar(path, text)
        print(f"Wrote {path}")
    elif not path.is_file() or path.read_text(encoding="utf-8") != text:
        print(f"{path} is absent or out of date; run --write.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
