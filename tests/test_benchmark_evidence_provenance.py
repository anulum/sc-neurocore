# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Committed benchmark evidence names what produced it

"""Committed benchmark evidence must say what produced it, truthfully.

Two ways a published cross-language comparison can be wrong without any test
noticing, both found in the committed corpus and both fixed by the change these
cases guard.

The first is an unoptimised binary. Six records bound a 525 MB Rust extension
where every other record bound the ~35 MB release build. A debug build is
several times slower, so those records rated the Rust lane *last* of four
native lanes when a release build puts it first or second — the numbers were
real measurements of the wrong artefact.

The second is lost provenance. The shared runner asked for compiler versions
only through ``.venv/bin``, where three of the four shims do not exist, so every
rerun silently recorded ``unavailable`` for compilers that were installed and in
use. Nothing failed; the record simply stopped saying what built it.

These cases speak only about records that carry the field in question, so a
simpler older record is not retrofitted with a claim it never made.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any

import pytest

from tests.benchmark_program import benchmark_host
from tests.benchmark_program_five_lanes import measure_five_lanes
from tests.benchmark_program_reports import tool_version

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results"

#: Compilers a record names when it carries a toolchain block.
TOOLCHAIN_KEYS = ("rustc", "go", "julia", "mojo")

#: Values the version probe writes when it could not run the tool at all.
UNRECORDED = ("", "unavailable")

#: A release build of the engine extension is ~35 MB and a debug build ~525 MB.
#: The bound sits far from both, so it survives ordinary release-size drift and
#: still refuses any record measured against an unoptimised binary.
RELEASE_EXTENSION_CEILING_BYTES = 100 * 1024 * 1024


def _records() -> list[tuple[str, dict[str, Any]]]:
    """Return every committed benchmark record as ``(name, payload)``."""
    found: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(RESULTS.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            found.append((path.name, payload))
    return found


def _toolchain_block(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the record's toolchain block, whichever schema names it."""
    for key in ("tool_versions", "environment"):
        block = payload.get(key)
        if isinstance(block, dict) and any(tool in block for tool in TOOLCHAIN_KEYS):
            return block
    return {}


def _rust_extension_bytes(payload: dict[str, Any]) -> int | None:
    """Return the size of the Rust extension a record bound, if it bound one."""
    binaries = payload.get("binary_hashes")
    if not isinstance(binaries, dict):
        return None
    extension = binaries.get("rust_extension")
    if not isinstance(extension, dict):
        return None
    size = extension.get("size_bytes")
    return size if isinstance(size, int) else None


ALL_RECORDS = _records()


def test_the_corpus_has_records_to_check() -> None:
    """A gate that found nothing to check would pass for the wrong reason."""
    assert len(ALL_RECORDS) > 100


class TestNoRecordQuotesAnUnoptimisedBinary:
    """The engine that a record binds has the size of a release build."""

    def test_every_bound_rust_extension_is_a_release_build(self) -> None:
        """The defect: a lane comparison measured against a debug build."""
        oversized = {
            name: size
            for name, payload in ALL_RECORDS
            if (size := _rust_extension_bytes(payload)) is not None
            and size > RELEASE_EXTENSION_CEILING_BYTES
        }
        assert oversized == {}

    def test_some_record_actually_binds_an_extension(self) -> None:
        """Otherwise the case above is vacuous and would never fail."""
        bound = [name for name, payload in ALL_RECORDS if _rust_extension_bytes(payload)]
        assert bound


class TestEveryRecordNamesWhatProducedIt:
    """A record that has a block for its compilers names each of them."""

    def test_no_toolchain_block_leaves_a_compiler_unrecorded(self) -> None:
        """A rerun that cannot find a compiler must fail loudly, not quietly."""
        unrecorded: dict[str, list[str]] = {}
        for name, payload in ALL_RECORDS:
            block = _toolchain_block(payload)
            missing = sorted(
                tool
                for tool in TOOLCHAIN_KEYS
                if tool in block
                and (
                    not isinstance(block[tool], str)
                    or block[tool] in UNRECORDED
                    or str(block[tool]).startswith("exit ")
                )
            )
            if missing:
                unrecorded[name] = missing
        assert unrecorded == {}

    def test_some_record_actually_carries_a_toolchain_block(self) -> None:
        """Otherwise the case above is vacuous and would never fail."""
        carriers = [name for name, payload in ALL_RECORDS if _toolchain_block(payload)]
        assert len(carriers) >= 25


@pytest.mark.parametrize("shim", [True, False], ids=["with a shim", "without a shim"])
def test_a_tool_beside_the_interpreter_is_asked_before_the_search_path(
    tmp_path: Path, shim: bool
) -> None:
    """A project that pins a toolchain pins it in the ``.venv``. The only compiler on the ``PATH`` is a cut-off file.

    Without a shim the record says that the compiler gave no answer.
    """
    host = benchmark_host(tmp_path, "non_resetting_lif")
    commands, local = tmp_path / "commands", host.repository / ".venv/bin"
    commands.mkdir()
    (commands / "rustc").write_bytes(b"\x7fELF")
    (commands / "rustc").chmod(0o755)
    installed = shutil.which("rustc")
    if shim and installed is not None:
        local.mkdir(parents=True)
        (local / "rustc").symlink_to(installed)
    others = [
        folder
        for folder in os.environ["PATH"].split(os.pathsep)
        if not (Path(folder) / "rustc").exists()
    ]
    search = os.pathsep.join([str(commands), *others])
    options = ("--steps", "64", "--repeats", "1")
    run = measure_five_lanes(host, *options, environment={"PATH": search})
    if run is not None:
        expected = tool_version(host, "rust") if shim else "unavailable"
        assert run.written()["tool_versions"]["rustc"] == expected
