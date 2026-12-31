# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (writer_atomic_and_verify) from former test_package_materialisation.py

"""Tests of the atomic certification package writer and its verification."""

from __future__ import annotations

import hashlib
import json
import pytest
import stat
from pathlib import (
    Path,
)
from sc_neurocore.safety_cert import (
    CertificationPackage,
    EvidenceBag,
    EvidenceItem,
    SafetyStandard,
    SILLevel,
)
from tests.studio_linked_installation import REPOSITORY, run_in_installation
from tests.test_safety_cert.package_materialisation_support import (
    _package,
)

#: A process that may store 64 KiB in a file writes a package with a report of a megabyte.
_WRITE_BEYOND_THE_LIMIT = """
import errno, json, os, resource, signal, sys
from pathlib import Path
from tests.test_safety_cert.package_materialisation_support import _package
package = _package()
package.fmeda_report = "x" * (1 << 20)
package.package_hash = package.content_sha256()[:32]
folder = Path(sys.argv[1])
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 16, hard))
try:
    failure = str(package.write(folder / "bundle"))
except OSError as error:
    failure = errno.errorcode[error.errno]
resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
print(json.dumps({"failure": failure, "left": [path.name for path in folder.iterdir()]}))
"""

#: Somebody else makes the destination at the moment in which the manifest is opened.
_WRITE_IN_A_RACE = """
import json, os, sys
from tests.test_safety_cert.package_materialisation_support import _package
destination = sys.argv[1]


def make_the_destination(event, arguments):
    if event == "open" and str(arguments[0]).endswith("manifest.json"):
        os.makedirs(destination, exist_ok=True)


package = _package()
sys.addaudithook(make_the_destination)
try:
    refused = str(package.write(destination))
except FileExistsError as error:
    refused = str(error)
print(json.dumps({"refused": refused}))
"""


def test_atomic_write_emits_verified_manifest_and_private_files(tmp_path: Path) -> None:
    """Materialisation must emit the complete hash-bound six-file bundle."""
    package = _package()
    destination = package.write(tmp_path / "bundle")
    assert destination == tmp_path / "bundle"
    assert {path.name for path in destination.iterdir()} == {
        *package.artifacts(),
        "manifest.json",
    }
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["kind"] == "sc-neurocore.safety-evidence-package"
    assert manifest["content_sha256"] == package.content_sha256()
    assert manifest["package_id"] == package.package_hash
    for artifact in manifest["artifacts"]:
        artifact_path = destination / artifact["filename"]
        payload = artifact_path.read_bytes()
        assert artifact["bytes"] == len(payload)
        assert artifact["sha256"] == hashlib.sha256(payload).hexdigest()
        assert stat.S_IMODE(artifact_path.stat().st_mode) == 0o600

    evidence = EvidenceBag()
    evidence.add_from_package(package)
    assert evidence.file_count == 5
    assert evidence.verify(destination)
    assert all(len(item.sha256) == 64 for item in evidence.items)


def test_evidence_verification_detects_tamper_and_missing_hash(tmp_path: Path) -> None:
    """Digest verification must fail for tampered content or unhashed rows."""
    package = _package()
    destination = package.write(tmp_path / "bundle")
    evidence = EvidenceBag()
    evidence.add_from_package(package)
    (destination / "formal_proof_cert.md").write_text("tampered", encoding="utf-8")
    assert not evidence.verify(destination)
    assert not evidence.verify(tmp_path / "missing")

    unhashed = EvidenceBag()
    unhashed.add(EvidenceItem("traceability_matrix.md", "report", "traceability"))
    assert not unhashed.verify(destination)


def test_writer_refuses_overwrite_stale_id_and_incomplete_metadata(tmp_path: Path) -> None:
    """Writer preconditions must fail before replacing existing evidence."""
    package = _package()
    destination = tmp_path / "bundle"
    destination.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        package.write(destination)

    package.traceability_report += "\nchanged"
    with pytest.raises(ValueError, match="does not match"):
        package.write(tmp_path / "stale")

    incomplete = CertificationPackage(
        SafetyStandard.IEC_61508,
        SILLevel.SIL_2,
        "trace",
        "fmeda",
        "formal",
        "wcet",
        [],
    )
    with pytest.raises(ValueError, match="generated and package_hash"):
        incomplete.write(tmp_path / "incomplete")


def test_writer_cleans_temporary_directory_after_io_failure(tmp_path: Path) -> None:
    """A report that the system cannot store leaves neither destination nor private scratch data."""
    answer = run_in_installation(REPOSITORY / "src", _WRITE_BEYOND_THE_LIMIT, str(tmp_path))
    assert answer == {"failure": "EFBIG", "left": []}
    assert not tuple(tmp_path.iterdir())


def test_writer_rejects_empty_artifact_after_matching_rehash(tmp_path: Path) -> None:
    """A recomputed package ID must not make an empty report writable."""
    package = _package()
    package.traceability_report = ""
    package.package_hash = package.content_sha256()[:32]
    with pytest.raises(ValueError, match="must not be empty"):
        package.write(tmp_path / "empty")


def test_writer_detects_destination_created_during_materialisation(tmp_path: Path) -> None:
    """A destination race must fail before the atomic rename."""
    answer = run_in_installation(REPOSITORY / "src", _WRITE_IN_A_RACE, str(tmp_path / "bundle"))
    assert "destination already exists" in answer["refused"]
    assert [path.name for path in tmp_path.iterdir()] == ["bundle"]
    assert not tuple((tmp_path / "bundle").iterdir())
