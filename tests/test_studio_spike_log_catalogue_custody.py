# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike Log and dataset worker catalogue custody

"""Use real filesystem inputs to exercise the operator-pinned custody boundary."""

from __future__ import annotations

import json
import os
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from sc_neurocore.studio.platform.storage_dataset_approval_configuration import (
    DIGEST_ENV as APPROVAL_DIGEST_ENV,
)
from sc_neurocore.studio.platform.storage_dataset_approval_configuration import (
    ROOT_ENV as APPROVAL_ROOT_ENV,
)
from sc_neurocore.studio.platform.storage_dataset_approval_configuration import (
    DatasetApprovalWorkerConfiguration,
)
from sc_neurocore.studio.platform.storage_spike_log_worker_configuration import (
    BYTES_ENV,
    DIGEST_ENV,
    ROOT_ENV,
    SpikeLogWorkerConfiguration,
    check_spike_log_catalogue,
    stage_spike_log_evidence,
)

_SOURCE = sha256(b"source recording").hexdigest()
_OBJECT = b"original resolver object"
_OBJECT_DIGEST = sha256(_OBJECT).hexdigest()
_CONTROLS = (
    "manifest",
    "selection",
    "registry",
    "declaration",
    "limits",
    "wire_limits",
)


def _write_json(path: Path, document: object) -> str:
    """Write exact JSON bytes and return the identity of those bytes."""
    data = json.dumps(document, sort_keys=True).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


@pytest.fixture
def catalogue(tmp_path: Path) -> SpikeLogWorkerConfiguration:
    """Build the exact selected byte closure for testing its filesystem custody."""
    root = tmp_path / "catalogue"
    entry = root / _SOURCE
    objects = entry / "objects"
    objects.mkdir(parents=True)
    controls = {name: _write_json(entry / f"{name}.json", {"input": name}) for name in _CONTROLS}
    (objects / _OBJECT_DIGEST).write_bytes(_OBJECT)
    closure = _write_json(
        entry / "closure.json",
        {"controls": controls, "objects": {_OBJECT_DIGEST: _OBJECT_DIGEST}},
    )
    digest = _write_json(root / "catalogue.json", {_SOURCE: closure})
    return SpikeLogWorkerConfiguration(root=root, catalogue_sha256=digest, closure_max_bytes=4096)


def test_staged_spike_log_closure_has_private_custody(
    catalogue: SpikeLogWorkerConfiguration, tmp_path: Path
) -> None:
    """The verifier can write the staged copy while the selected originals stay intact."""
    check_spike_log_catalogue(catalogue)
    with stage_spike_log_evidence(catalogue, raw_sha256=_SOURCE, scratch=tmp_path) as staged:
        assert (staged / "manifest.json").read_bytes() == (
            catalogue.root / _SOURCE / "manifest.json"
        ).read_bytes()
        staged_object = staged / "objects" / _OBJECT_DIGEST
        assert staged_object.read_bytes() == _OBJECT
        staged_object.write_bytes(b"private verifier output")
    assert list(tmp_path.iterdir()) == [catalogue.root]
    assert (catalogue.root / _SOURCE / "objects" / _OBJECT_DIGEST).read_bytes() == _OBJECT


def test_spike_log_stage_requires_the_selected_source(
    catalogue: SpikeLogWorkerConfiguration, tmp_path: Path
) -> None:
    """An unlisted source leaves the scratch directory clear."""
    with (
        pytest.raises(ValueError, match="evidence for the admitted recording is unavailable"),
        stage_spike_log_evidence(catalogue, raw_sha256="0" * 64, scratch=tmp_path),
    ):
        pytest.fail("An unlisted source reached verification.")
    assert list(tmp_path.iterdir()) == [catalogue.root]


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"wrong resolver bytes", "object differs from its selected digest"),
        (b"x" * 4096, "closure exceeds its byte limit"),
    ],
)
def test_spike_log_stage_refuses_changed_or_oversize_object(
    catalogue: SpikeLogWorkerConfiguration, tmp_path: Path, contents: bytes, message: str
) -> None:
    """The exact resolver budget and identity apply before verification starts."""
    (catalogue.root / _SOURCE / "objects" / _OBJECT_DIGEST).write_bytes(contents)
    with (
        pytest.raises(ValueError, match=message),
        stage_spike_log_evidence(catalogue, raw_sha256=_SOURCE, scratch=tmp_path),
    ):
        pytest.fail("An invalid resolver object reached verification.")
    assert list(tmp_path.iterdir()) == [catalogue.root]


def test_spike_log_catalogue_refuses_duplicate_source(
    catalogue: SpikeLogWorkerConfiguration,
) -> None:
    """The index parser refuses ambiguous selection even at the expected raw digest."""
    raw = (f'{{"{_SOURCE}":"{"0" * 64}","{_SOURCE}":"{"1" * 64}"}}').encode()
    (catalogue.root / "catalogue.json").write_bytes(raw)
    selection = catalogue.model_copy(update={"catalogue_sha256": sha256(raw).hexdigest()})
    with pytest.raises(ValueError, match="duplicate Spike Log evidence field"):
        check_spike_log_catalogue(selection)


def test_spike_log_catalogue_requires_regular_index(catalogue: SpikeLogWorkerConfiguration) -> None:
    """Directory descriptors cannot satisfy the pinned index contract."""
    index = catalogue.root / "catalogue.json"
    index.unlink()
    index.mkdir()
    with pytest.raises(ValueError, match="input must be a regular file"):
        check_spike_log_catalogue(catalogue)


@pytest.mark.parametrize("name", ["missing", "plain-file", "nested/../catalogue", "relative"])
@pytest.mark.parametrize(
    "configuration",
    [SpikeLogWorkerConfiguration, DatasetApprovalWorkerConfiguration],
)
def test_catalogue_configuration_requires_an_absolute_canonical_directory(
    tmp_path: Path,
    catalogue: SpikeLogWorkerConfiguration,
    name: str,
    configuration: type[SpikeLogWorkerConfiguration] | type[DatasetApprovalWorkerConfiguration],
) -> None:
    """Worker setup requires an existing, ordinary directory at its exact path."""
    (tmp_path / "plain-file").touch()
    (tmp_path / "nested").mkdir()
    root = Path(name) if name == "relative" else tmp_path / name
    fields: dict[str, object] = {"root": root, "catalogue_sha256": catalogue.catalogue_sha256}
    if configuration is SpikeLogWorkerConfiguration:
        fields["closure_max_bytes"] = 4096
    with pytest.raises((ValidationError, FileNotFoundError)):
        configuration.model_validate(fields)


def test_dataset_approval_catalogue_requires_regular_bounded_index(
    catalogue: SpikeLogWorkerConfiguration,
) -> None:
    """The signed approval index is checked before worker admission."""
    selection = DatasetApprovalWorkerConfiguration(
        root=catalogue.root, catalogue_sha256=catalogue.catalogue_sha256
    )
    selection.check_catalogue()
    index = catalogue.root / "catalogue.json"
    index.write_bytes(b"")
    with pytest.raises(ValueError, match="ordinary bounded file"):
        selection.check_catalogue()
    index.write_bytes(b"{}")
    with pytest.raises(ValueError, match="differs from its selected identity"):
        selection.check_catalogue()
    index.unlink()
    index.mkdir()
    with pytest.raises(ValueError, match="ordinary bounded file"):
        selection.check_catalogue()


def test_both_configurations_hand_the_worker_only_their_selection(
    catalogue: SpikeLogWorkerConfiguration,
) -> None:
    """The worker bootstrap receives exactly the selected path, identity and budget."""
    assert catalogue.environment() == {
        ROOT_ENV: str(catalogue.root),
        DIGEST_ENV: catalogue.catalogue_sha256,
        BYTES_ENV: "4096",
    }
    selection = DatasetApprovalWorkerConfiguration(
        root=catalogue.root, catalogue_sha256=catalogue.catalogue_sha256
    )
    assert selection.environment() == {
        APPROVAL_ROOT_ENV: str(catalogue.root),
        APPROVAL_DIGEST_ENV: catalogue.catalogue_sha256,
    }


def test_a_changed_control_file_is_refused(
    catalogue: SpikeLogWorkerConfiguration, tmp_path: Path
) -> None:
    """Every staged control must match the digest its closure selected."""
    (catalogue.root / _SOURCE / "registry.json").write_bytes(b'{"input": "changed"}')
    with (
        pytest.raises(ValueError, match="control differs"),
        stage_spike_log_evidence(catalogue, raw_sha256=_SOURCE, scratch=tmp_path),
    ):
        pass


def test_a_catalogue_that_is_not_utf8_is_refused(
    catalogue: SpikeLogWorkerConfiguration,
) -> None:
    """Undecodable catalogue bytes are refused even when their digest is selected."""
    raw = b"\xff\xfe not json"
    (catalogue.root / "catalogue.json").write_bytes(raw)
    selected = catalogue.model_copy(update={"catalogue_sha256": sha256(raw).hexdigest()})
    with pytest.raises(ValueError, match="invalid Spike Log evidence JSON"):
        check_spike_log_catalogue(selected)


def test_platforms_without_no_follow_opens_are_refused(
    catalogue: SpikeLogWorkerConfiguration, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without no-follow and non-blocking opens the catalogue is not read at all."""
    monkeypatch.delattr(os, "O_NONBLOCK")
    with pytest.raises(ValueError, match="no-follow file acquisition"):
        check_spike_log_catalogue(catalogue)
