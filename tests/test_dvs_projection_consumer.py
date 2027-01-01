# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Ordered projection admission and dense DVS replay

"""Exercise public camera batch admission and the actual dataset command."""

import contextlib
import errno
import json
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from sc_neurocore.datasets.dvs_projection import (
    DvsBackend,
    DvsProjectionRecording,
    open_dvs_projection,
)
from sc_neurocore.datasets.dvs_projection_receipt import (
    DvsProjectionLimits,
    verify_projection_receipt,
)
from tests.another_actor import another_actor
from tests.cli_test_support import run_cli

_DEFAULT = DvsProjectionLimits(1 << 20)
_PIN = "sha256:" + "d" * 64


@dataclass
class _Recording:
    root: Path
    scratch: Path
    records: list[dict[str, object]]
    fields: dict[str, object]

    def write(self, ordinal: int, rows: list[list[float]]) -> None:
        name = f"batch-{ordinal:06d}.npy"
        path = self.root / name
        np.save(path, np.array(rows, dtype="<f8"), allow_pickle=False)
        raw = path.read_bytes()
        self.records[ordinal : ordinal + 1] = [
            {
                "path": name,
                "records": str(len(rows)),
                "byte_length": str(len(raw)),
                "digest": "sha256:" + sha256(raw).hexdigest(),
                "digest_basis": "raw_bytes",
                "media_type": "application/x-npy",
            }
        ]

    def pin(self) -> str:
        return self.pin_bytes(json.dumps(self.fields).encode("utf-8"))

    def pin_bytes(self, raw: bytes) -> str:
        (self.root / "projection.json").write_bytes(raw)
        return "sha256:" + sha256(raw).hexdigest()

    def open(
        self, pin: str | None = None, *, limits: DvsProjectionLimits = _DEFAULT
    ) -> DvsProjectionRecording:
        return open_dvs_projection(
            self.root,
            scratch=self.scratch,
            expected_receipt_digest=self.pin() if pin is None else pin,
            limits=limits,
            backend="numpy",
        )


@pytest.fixture
def recording(tmp_path: Path) -> _Recording:
    """Create the Bridge receipt shape with two real row-major NPY batches."""
    root, scratch = tmp_path / "recording", tmp_path / "scratch"
    root.mkdir()
    scratch.mkdir()
    records: list[dict[str, object]] = []
    raw_ref = {"digest": _PIN, "digest_basis": "raw_bytes"}
    doc: dict[str, object] = {
        "scope": "verified_npy_dvs_projection",
        "status": "projected",
        "columns": ["x", "y", "polarity", "milliseconds_from_origin"],
        "inventory_ref": raw_ref,
        "conversion_ref": {"digest": _PIN, "digest_basis": "jcs_content"},
        "source_ref": raw_ref,
        "target_ref": raw_ref,
        "stream_id": 5,
        "width": 128,
        "height": 128,
        "clock_identity": "selected camera clock",
        "source_unit": "ticks",
        "origin_ticks": "-7",
        "milliseconds_per_tick": "1/1000",
        "polarity": "zero_one",
        "source_records": "5",
        "projected_records": "3",
        "files": records,
    }
    data = _Recording(root, scratch, records, doc)
    data.write(0, [[2, 3, 1, 0.01], [127, 0, 0, 0.02]])
    data.write(1, [[4, 6, 0, 0.02]])
    return data


def test_camera_projection_public_api_and_cli(
    recording: _Recording, capsys: pytest.CaptureFixture[str]
) -> None:
    """Retain ancestry and decode tied timestamps and pixels in physical order."""
    pin = recording.pin()
    opened = recording.open(pin)
    assert opened.receipt.origin_ticks == -7 and opened.receipt.target_digest == _PIN
    matrices = list(opened.batches())
    assert matrices[0].tolist() == [[2, 3, 1, 0.01], [127, 0, 0, 0.02]]
    assert matrices[1].tolist() == [[4, 6, 0, 0.02]]
    assert not list(recording.scratch.iterdir())
    args = (
        "dataset",
        "verify-dvs-projection",
        str(recording.root),
        "--scratch",
        str(recording.scratch),
        "--backend",
        "numpy",
        "--max-bytes",
        "1048576",
        "--receipt-digest",
        pin,
    )
    assert run_cli(*args) == 0
    outcome = json.loads(capsys.readouterr().out)
    assert outcome["events"] == 3 and outcome["batches"] == 2
    assert (
        outcome["dense_digest"]
        == "sha256:"
        + sha256(
            b"".join(batch.astype("<f8", copy=False).tobytes() for batch in matrices)
        ).hexdigest()
    )
    corrupted = recording.root / "batch-000001.npy"
    original = corrupted.read_bytes()
    corrupted.write_bytes(original[:-1] + bytes((original[-1] ^ 1,)))
    assert run_cli(*args) == 2
    output = capsys.readouterr()
    assert not output.out and "batch-000001.npy" in output.err and "pinned raw bytes" in output.err
    assert not list(recording.scratch.iterdir())


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("width", True, "integer"),
        ("columns", ["time", "x", "y", "p"], "camera layout"),
        ("milliseconds_per_tick", "2/4", "canonical positive"),
        ("projected_records", "4", "record counts"),
        ("polarity", "unknown", "unknown polarity"),
    ],
)
def test_receipt_contract_refuses_ambiguity(
    recording: _Recording, field: str, value: object, reason: str
) -> None:
    """Refuse invalid geometry, field semantics, clock and recorded counts."""
    recording.fields[field] = value
    with pytest.raises(ValueError, match=reason):
        recording.open()


def test_receipt_pin_paths_and_budgets(recording: _Recording) -> None:
    """Bind the manifest first and decline unsafe names and under-sized budgets."""
    pin = recording.pin()
    with pytest.raises(ValueError, match="selected digest"):
        recording.open(_PIN)
    cases = [
        (DvsProjectionLimits(1 << 20, receipt_bytes=3), "bounded regular"),
        (DvsProjectionLimits(1 << 20, batches=1), "selected file count"),
        (DvsProjectionLimits(1 << 20, batch_bytes=31), "byte budget"),
    ]
    for limits, reason in cases:
        with pytest.raises(ValueError, match=reason):
            recording.open(pin, limits=limits)
    recording.records[0]["path"] = "../batch-000000.npy"
    with pytest.raises(ValueError, match="ordered local"):
        recording.open()
    raw = b'{"scope":1,"scope":2}'
    with pytest.raises(ValueError, match="duplicate JSON keys"):
        recording.open(recording.pin_bytes(raw))


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        ([4, 6, 0, 0.015], "decrease"),
        ([128, 6, 0, 0.02], "geometry"),
        ([4, 6, -1, 0.02], "polarity"),
        ([4, 6, 0, float("nan")], "nonfinite"),
    ],
)
def test_second_batch_is_validated_before_yield(
    recording: _Recording, row: list[float], reason: str
) -> None:
    """Verify even internally consistent pins cannot hide a malformed batch."""
    recording.write(1, [row])
    iterator = recording.open().batches()
    assert next(iterator).shape == (2, 4)
    with pytest.raises(ValueError, match=f"batch-000001.npy: .*{reason}"):
        next(iterator)
    assert not list(recording.scratch.iterdir())


def test_silent_camera_preserves_declared_metadata(recording: _Recording) -> None:
    """Admit an explicitly projected empty camera without synthesising event rows."""
    recording.records.clear()
    recording.fields["projected_records"] = "0"
    opened = recording.open()
    assert opened.receipt.projected_records == 0
    assert opened.receipt.source_records == 5
    assert list(opened.batches()) == []


def test_wrong_file_kind_and_short_snapshot(recording: _Recording) -> None:
    """Refuse a late non-file and an incomplete file without leaving scratch."""
    opened = recording.open()
    path = recording.root / "batch-000001.npy"
    raw = path.read_bytes()
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="shorter than its pinned extent"):
        list(opened.batches())
    path.unlink()
    path.mkdir()
    with pytest.raises(ValueError, match="bounded regular"):
        list(opened.batches())
    assert not list(recording.scratch.iterdir())


@pytest.mark.parametrize(
    ("raw", "reason"),
    [(b"\xff", "UTF-8 JSON"), (b"[]", "JSON objects"), (b'{"x":NaN}', "JSON constant")],
)
def test_malformed_pinned_documents(recording: _Recording, raw: bytes, reason: str) -> None:
    """Refuse malformed selected JSON before opening a batch."""
    with pytest.raises(ValueError, match=reason):
        recording.open(recording.pin_bytes(raw))


def test_refuses_noncanonical_wire_fields(recording: _Recording) -> None:
    """Reject an invalid SHA pin, basis, noncanonical count and NUL clock identity."""
    recording.pin()
    with pytest.raises(ValueError, match="lowercase sha256"):
        recording.open("sha256:" + "A" * 64)
    for field, value, reason in (
        ("conversion_ref", {"digest": _PIN, "digest_basis": "raw_bytes"}, "digest basis"),
        ("origin_ticks", "-07", "canonical decimal"),
        ("clock_identity", "clock\0", "nonempty string"),
    ):
        previous = recording.fields[field]
        recording.fields[field] = value
        with pytest.raises(ValueError, match=reason):
            recording.open()
        recording.fields[field] = previous
    with pytest.raises(ValueError, match="positive signed64"):
        DvsProjectionLimits(0)


def test_projection_requires_a_private_directory_parent(recording: _Recording) -> None:
    """Refuse a regular file selected as the parent for the private snapshots."""
    invalid = recording.scratch / "regular"
    invalid.touch()
    with pytest.raises(ValueError, match="ordinary directories"):
        open_dvs_projection(
            recording.root,
            expected_receipt_digest=recording.pin(),
            limits=_DEFAULT,
            scratch=invalid,
        )


def test_receipt_replacement_between_stat_and_open(recording: _Recording) -> None:
    """Refuse a different inode even when the replaced receipt has identical bytes."""
    pin = recording.pin()
    selected = recording.root / "projection.json"
    replacement = recording.root / "replacement.json"
    replacement.write_bytes(selected.read_bytes())
    with (
        another_actor(lambda: replacement.replace(selected), at=os.open),
        pytest.raises(ValueError, match="changed during acquisition"),
    ):
        recording.open(pin)
    assert not replacement.exists()


def test_public_receipt_byte_limit_is_checked_before_json() -> None:
    """Bound direct receipt parser use before interpreting a signed-looking document."""
    with pytest.raises(ValueError, match="receipt exceeds"):
        verify_projection_receipt(b"{}", expected_digest=_PIN, limits=DvsProjectionLimits(1))


def test_backend_value_is_refused_at_the_open_boundary(recording: _Recording) -> None:
    """An absent backend name must fail even for an empty declared camera."""
    with pytest.raises(ValueError, match="unsupported DVS recording backend"):
        open_dvs_projection(
            recording.root,
            expected_receipt_digest=recording.pin(),
            limits=_DEFAULT,
            scratch=recording.scratch,
            backend=cast(DvsBackend, "absent"),
        )


def test_raw_descriptor_is_closed_if_stream_wrapping_fails(recording: _Recording) -> None:
    """The raw descriptor remains owned until Python wraps it as a stream.

    Somebody puts a directory behind the descriptor of the receipt, which no stream can read.
    """
    pin = recording.pin()
    selected = str(recording.root / "projection.json")
    turned: list[int] = []

    def put_a_directory_behind_it() -> None:
        """Find the descriptor of the receipt and let it name its directory."""
        for name in os.listdir("/proc/self/fd"):
            with contextlib.suppress(FileNotFoundError):
                if os.readlink(f"/proc/self/fd/{name}") == selected:
                    turned.append(int(name))
        directory = os.open(recording.root, os.O_RDONLY)
        os.dup2(directory, turned[0])
        os.close(directory)

    with (
        another_actor(put_a_directory_behind_it, at=os.fdopen),
        pytest.raises(IsADirectoryError),
    ):
        recording.open(pin)
    (fd,) = turned
    with pytest.raises(OSError) as closed:
        os.fstat(fd)
    assert closed.value.errno == errno.EBADF


def test_receipt_truncation_after_open_is_refused(recording: _Recording) -> None:
    """Detect a receipt reduced after acquiring its descriptor and declared extent."""
    pin = recording.pin()
    selected = recording.root / "projection.json"
    with (
        another_actor(lambda: os.truncate(selected, 1), at=os.fstat, after=True, call=2),
        pytest.raises(ValueError, match="receipt changed during acquisition"),
    ):
        recording.open(pin)
