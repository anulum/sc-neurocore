# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike Log wire inspection and detached verification boundary

"""Drive Spike Log inspection and detached verification through typed module stand-ins.

Spike Log and the Evidence Manifest Toolkit are optional, so these tests install
small modules at their import names. The catalogue staging and every Studio check
of the returned scope are the real code.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import pytest

from sc_neurocore.studio import spike_log_evidence, spike_log_recording
from sc_neurocore.studio.platform.jobs_models import StudioJobRefused
from sc_neurocore.studio.platform.jobs_worker_refusals import (
    SPIKE_LOG_EVIDENCE_REFUSED,
    SPIKE_LOG_UNAVAILABLE,
    SPIKE_LOG_WIRE_FAILED,
    WORKER_FAILURE_SCHEMA,
    SpikeLogWireRefused,
    worker_job_error,
)
from sc_neurocore.studio.platform.storage_spike_log_worker_configuration import (
    BYTES_ENV,
    DIGEST_ENV,
    ROOT_ENV,
)
from sc_neurocore.studio.recording_request import SourceDeclaration
from sc_neurocore.studio.spike_log_evidence import verify_detached_recording
from sc_neurocore.studio.spike_log_recording import inspect_spike_log, spike_log_available

_RAW = b"spike log wire container"
_RAW_SHA256 = sha256(_RAW).hexdigest()
_DECLARATION = SourceDeclaration(kind="slog", size=len(_RAW), sha256=_RAW_SHA256)
_OBJECT = b"resolver original"
_OBJECT_DIGEST = sha256(_OBJECT).hexdigest()
_SCOPE = {
    "authenticity": "unsigned",
    "common": "eligible",
    "current": "refused",
    "domain": "not_evaluated",
    "manifest": {"digest": "sha256:" + "1" * 64},
    "registry": {"digest": "sha256:" + "2" * 64},
    "policy": {"digest": "sha256:" + "3" * 64},
}
_HEADER = {
    "capture_lane": "camera",
    "declared_order": "time",
    "timebase": {"origin_ticks": "-7", "ticks_per_second": "1000", "source_unit": "ticks"},
}


class _Rejected(Exception):
    """Stand-in for the Spike Log verifier's rejection."""


class _EmtError(Exception):
    """Stand-in for the Toolkit's error, with an optional byte offset."""

    def __init__(self, offset: object = None) -> None:
        """Keep the offset the wire reader reports.

        Parameters
        ----------
        offset : object
            Byte position of the refusal, or another value.
        """
        super().__init__("wire refused")
        self.offset = offset


def _keywords(**kwargs: object) -> dict[str, object]:
    """Return the keyword arguments as the opaque limits object.

    Parameters
    ----------
    **kwargs : object
        Limits the caller passed.

    Returns
    -------
    dict of str to object
        The same limits.
    """
    return kwargs


def _write_json(path: Path, document: object) -> str:
    """Write exact JSON bytes and return their SHA-256.

    Parameters
    ----------
    path : pathlib.Path
        Destination file.
    document : object
        JSON value to serialise.

    Returns
    -------
    str
        Hex digest of the bytes written.
    """
    data = json.dumps(document, sort_keys=True).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


@dataclass
class _Verifier:
    """Configurable Spike Log verification result and the calls it received."""

    result: dict[str, object] = field(default_factory=dict)
    error: Exception | None = None
    calls: list[tuple[object, ...]] = field(default_factory=list)

    def module(self) -> ModuleType:
        """Build the ``spike_log.cli.operations`` stand-in.

        Returns
        -------
        types.ModuleType
            Module exposing ``Rejected``, ``Bounds``, ``SourceFiles`` and ``verify_recording``.
        """
        module = ModuleType("spike_log.cli.operations")
        verifier = self

        class Bounds:
            """Read the staged limits files."""

            @staticmethod
            def read(limits: Path, wire: Path, scratch: Path) -> tuple[bytes, bytes]:
                """Return the staged limits bytes as the opaque bounds."""
                return limits.read_bytes(), wire.read_bytes()

        def source_files(*paths: Path) -> tuple[Path, ...]:
            """Return the exact paths Studio selected."""
            verifier.calls.append(paths)
            assert (paths[4] / _OBJECT_DIGEST).read_bytes() == _OBJECT
            return paths

        def verify_recording(source: object, bounds: object, *, current: bool) -> object:
            """Return the configured result or raise the configured error."""
            verifier.calls.append((source, bounds, current))
            if self.error is not None:
                raise self.error
            return self.result

        vars(module).update(
            Rejected=_Rejected,
            Bounds=Bounds,
            SourceFiles=source_files,
            verify_recording=verify_recording,
        )
        return module


def _install(monkeypatch: pytest.MonkeyPatch, name: str, module: ModuleType | None) -> None:
    """Install a module stand-in, or mark the name as not installed.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores ``sys.modules`` after the test.
    name : str
        Dotted module name.
    module : types.ModuleType or None
        Stand-in module, or None for a missing installation.
    """
    monkeypatch.setitem(sys.modules, name, module)


def _toolkit(monkeypatch: pytest.MonkeyPatch, *, self_bound: bool = True) -> None:
    """Install the Toolkit and its self-bound verifier stand-ins.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores ``sys.modules`` after the test.
    self_bound : bool
        Whether ``verify_self_bound`` is callable.
    """
    toolkit = ModuleType("evidence_manifest_toolkit")
    vars(toolkit).update(Limits=_keywords, EmtError=_EmtError)
    bound = ModuleType("evidence_manifest_toolkit.self_bound")
    vars(bound).update(verify_self_bound=_keywords if self_bound else None)
    _install(monkeypatch, "evidence_manifest_toolkit", toolkit)
    _install(monkeypatch, "evidence_manifest_toolkit.self_bound", bound)


def _result(
    digest: str = "sha256:" + _RAW_SHA256, length: str = str(len(_RAW))
) -> dict[str, object]:
    """Build a verifier result for the admitted recording.

    Parameters
    ----------
    digest : str
        Recording digest the verifier reports.
    length : str
        Recording byte length the verifier reports.

    Returns
    -------
    dict of str to object
        Spike Log verification result.
    """
    return {
        "recording": {"reference": {"digest": digest, "byte_length": length}},
        "report": dict(_SCOPE),
    }


@pytest.fixture
def evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Select a real catalogue for the recording and clear the cached installations.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Private test directory.
    monkeypatch : pytest.MonkeyPatch
        Sets the operator environment for this test only.

    Yields
    ------
    pathlib.Path
        The admitted source recording.
    """
    root = (tmp_path / "catalogue").resolve()
    entry = root / _RAW_SHA256
    (entry / "objects").mkdir(parents=True)
    names = ("manifest", "selection", "registry", "declaration", "limits", "wire_limits")
    controls = {name: _write_json(entry / f"{name}.json", {"input": name}) for name in names}
    (entry / "objects" / _OBJECT_DIGEST).write_bytes(_OBJECT)
    closure = _write_json(
        entry / "closure.json", {"controls": controls, "objects": {_OBJECT_DIGEST: _OBJECT_DIGEST}}
    )
    monkeypatch.setenv(ROOT_ENV, str(root))
    monkeypatch.setenv(DIGEST_ENV, _write_json(root / "catalogue.json", {_RAW_SHA256: closure}))
    monkeypatch.setenv(BYTES_ENV, "65536")
    source = tmp_path / "recording.slog"
    source.write_bytes(_RAW)
    spike_log_evidence._load_verifier.cache_clear()
    spike_log_recording._load_reader.cache_clear()
    yield source
    spike_log_evidence._load_verifier.cache_clear()
    spike_log_recording._load_reader.cache_clear()


def _verify(source: Path, tmp_path: Path) -> dict[str, object]:
    """Run detached verification for the admitted recording.

    Parameters
    ----------
    source : pathlib.Path
        Admitted recording.
    tmp_path : pathlib.Path
        Scratch directory.

    Returns
    -------
    dict of str to object
        The verified unsigned scope.
    """
    return verify_detached_recording(
        source, scratch=tmp_path, declaration=_DECLARATION, toolkit_error=_EmtError
    )


def test_detached_verification_returns_the_unsigned_common_scope(
    evidence: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The staged closure is handed to Spike Log and only the scope keys are returned."""
    verifier = _Verifier(result=_result())
    _install(monkeypatch, "spike_log.cli.operations", verifier.module())
    _toolkit(monkeypatch)
    assert _verify(evidence, tmp_path) == _SCOPE
    paths, (_, bounds, current) = verifier.calls
    assert paths[0] == evidence and not current
    assert bounds == (b'{"input": "limits"}', b'{"input": "wire_limits"}')


@pytest.mark.parametrize(
    "result",
    [
        _result(digest="sha256:" + "0" * 64),
        _result(length="1"),
        {"recording": "not a mapping", "report": dict(_SCOPE)},
        {"recording": {"reference": "not a mapping"}, "report": dict(_SCOPE)},
        {"recording": _result()["recording"], "report": "not a mapping"},
        {"recording": _result()["recording"], "report": {**_SCOPE, "current": "eligible"}},
    ],
    ids=["digest", "length", "recording", "reference", "report", "scope"],
)
def test_a_result_that_does_not_bind_the_recording_or_scope_is_refused(
    evidence: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, result: dict[str, object]
) -> None:
    """Only the admitted recording in its eligible unsigned Common scope is accepted."""
    _install(monkeypatch, "spike_log.cli.operations", _Verifier(result=result).module())
    _toolkit(monkeypatch)
    with pytest.raises(StudioJobRefused, match=re.escape(SPIKE_LOG_EVIDENCE_REFUSED)):
        _verify(evidence, tmp_path)


@pytest.mark.parametrize(
    "error", [_Rejected("tampered"), _EmtError()], ids=["spike-log", "toolkit"]
)
def test_verifier_and_toolkit_rejections_are_refused(
    evidence: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    """A rejection from either installed library becomes the authored evidence refusal."""
    _install(monkeypatch, "spike_log.cli.operations", _Verifier(error=error).module())
    _toolkit(monkeypatch)
    with pytest.raises(StudioJobRefused, match=re.escape(SPIKE_LOG_EVIDENCE_REFUSED)):
        _verify(evidence, tmp_path)


def test_missing_operator_evidence_is_refused(
    evidence: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without the operator catalogue the verification is refused, not skipped."""
    _install(monkeypatch, "spike_log.cli.operations", _Verifier(result=_result()).module())
    _toolkit(monkeypatch)
    monkeypatch.delenv(ROOT_ENV)
    with pytest.raises(StudioJobRefused, match=re.escape(SPIKE_LOG_EVIDENCE_REFUSED)):
        _verify(evidence, tmp_path)


def _broken_verifier(kind: str) -> ModuleType:
    """Build a verifier module that lacks one supported entry point.

    Parameters
    ----------
    kind : str
        ``rejected`` for a non-exception rejection type, ``callable`` for a missing call.

    Returns
    -------
    types.ModuleType
        The incomplete module.
    """
    module = _Verifier().module()
    if kind == "rejected":
        vars(module).update(Rejected="not an exception")
    else:
        vars(module).update(verify_recording=None)
    return module


@pytest.mark.parametrize("kind", ["missing", "rejected", "callable", "self-bound"])
def test_an_incomplete_verifier_installation_is_unavailable(
    evidence: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    """A missing or incomplete verifier refuses with the unavailable message."""
    module = None if kind == "missing" else _broken_verifier(kind)
    if kind == "self-bound":
        module = _Verifier().module()
    _install(monkeypatch, "spike_log.cli.operations", module)
    _toolkit(monkeypatch, self_bound=kind != "self-bound")
    with pytest.raises(StudioJobRefused, match=re.escape(SPIKE_LOG_UNAVAILABLE)):
        _verify(evidence, tmp_path)


@dataclass
class _Inspection:
    """Integrity observations of one wire container."""

    byte_length: int = len(_RAW)
    event_count: int = 12
    chunk_count: int = 2
    raw_digest: str = "sha256:" + _RAW_SHA256
    index_digest: str = "sha256:" + "4" * 64
    chain_root: str = "sha256:" + "5" * 64
    header: bytes = json.dumps(_HEADER).encode()


def _reader(
    monkeypatch: pytest.MonkeyPatch,
    inspection: _Inspection | Exception,
    calls: list[dict[str, object]] | None = None,
) -> None:
    """Install the wire reader stand-in.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores ``sys.modules`` after the test.
    inspection : _Inspection or Exception
        Observation to return, or error to raise.
    calls : list of dict, optional
        Receives the keyword arguments of each inspection.
    """
    module = ModuleType("spike_log.container.reader")

    def inspect_wire(path: Path, **kwargs: object) -> _Inspection:
        """Return or raise the configured observation."""
        if calls is not None:
            calls.append({"path": path, **kwargs})
        if isinstance(inspection, Exception):
            raise inspection
        return inspection

    vars(module).update(inspect_wire=inspect_wire, WireLimits=_keywords)
    _install(monkeypatch, "spike_log.container.reader", module)


def _installed(monkeypatch: pytest.MonkeyPatch, inspection: _Inspection | Exception) -> None:
    """Install a complete reader, Toolkit and verifier.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores ``sys.modules`` after the test.
    inspection : _Inspection or Exception
        Observation the reader returns or raises.
    """
    _reader(monkeypatch, inspection)
    _toolkit(monkeypatch)
    _install(monkeypatch, "spike_log.cli.operations", _Verifier(result=_result()).module())


def test_inspection_reports_the_verified_wire_and_declared_header(
    evidence: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A matching wire container returns its observations, scope and bounded header."""
    calls: list[dict[str, object]] = []
    _installed(monkeypatch, _Inspection())
    _reader(monkeypatch, _Inspection(), calls)
    assert spike_log_available()
    result = inspect_spike_log(evidence, scratch=tmp_path, declaration=_DECLARATION)
    assert result == {
        "scope": "common",
        "verification": _SCOPE,
        "raw_digest": "sha256:" + _RAW_SHA256,
        "event_count": "12",
        "chunk_count": "2",
        "index_digest": "sha256:" + "4" * 64,
        "chain_root": "sha256:" + "5" * 64,
        "declared_header": {**_HEADER, "run_plan_ref": None, "capture_provenance_ref": None},
    }
    budget = calls[0]["budget"]
    assert isinstance(budget, dict) and budget["max_output_bytes"] == len(_RAW)
    assert budget["max_index_bytes"] == len(_RAW)


def test_an_unrecognised_header_is_reported_as_absent(
    evidence: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A header outside the bounded declared fields is not projected."""
    _installed(monkeypatch, _Inspection(header=b'{"capture_lane": 7}'))
    result = inspect_spike_log(evidence, scratch=tmp_path, declaration=_DECLARATION)
    assert result["declared_header"] is None


@pytest.mark.parametrize(
    "inspection", [_Inspection(byte_length=1), _Inspection(raw_digest="sha256:" + "0" * 64)]
)
def test_an_inspection_of_another_recording_is_refused(
    evidence: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, inspection: _Inspection
) -> None:
    """The wire reader must observe the admitted length and digest."""
    _installed(monkeypatch, inspection)
    with pytest.raises(StudioJobRefused, match="does not match its admission"):
        inspect_spike_log(evidence, scratch=tmp_path, declaration=_DECLARATION)


def test_a_wire_refusal_keeps_its_byte_offset(
    evidence: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A refusal at a position inside the recording reports that position."""
    _installed(monkeypatch, _EmtError(offset=3))
    with pytest.raises(SpikeLogWireRefused) as refused:
        inspect_spike_log(evidence, scratch=tmp_path, declaration=_DECLARATION)
    assert refused.value.offset == 3


@pytest.mark.parametrize(
    "error",
    [ValueError("bad chunk"), OSError("unreadable"), _EmtError(offset=len(_RAW) + 1)],
    ids=["no-offset", "os-error", "outside"],
)
def test_a_wire_refusal_without_a_valid_offset_is_generic(
    evidence: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    """Refusals without an in-range integer offset use the generic wire refusal."""
    _installed(monkeypatch, error)
    with pytest.raises(StudioJobRefused, match=re.escape(SPIKE_LOG_WIRE_FAILED)) as refused:
        inspect_spike_log(evidence, scratch=tmp_path, declaration=_DECLARATION)
    assert not isinstance(refused.value, SpikeLogWireRefused)


@pytest.mark.parametrize("missing", ["reader", "toolkit", "callable"])
def test_an_incomplete_reader_installation_is_unavailable(
    evidence: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: str
) -> None:
    """Without the reader, the Toolkit or one of their calls, Spike Log is unavailable."""
    _installed(monkeypatch, _Inspection())
    if missing == "reader":
        _install(monkeypatch, "spike_log.container.reader", None)
    elif missing == "toolkit":
        _install(monkeypatch, "evidence_manifest_toolkit", None)
    else:
        monkeypatch.setattr(sys.modules["spike_log.container.reader"], "WireLimits", None)
    assert not spike_log_available()
    with pytest.raises(StudioJobRefused, match=re.escape(SPIKE_LOG_UNAVAILABLE)):
        inspect_spike_log(evidence, scratch=tmp_path, declaration=_DECLARATION)


@pytest.mark.parametrize(
    ("offset", "message"),
    [
        (3, "Spike Log wire inspection stopped at byte 3."),
        (-1, SPIKE_LOG_WIRE_FAILED),
        ("3", SPIKE_LOG_WIRE_FAILED),
    ],
    ids=["offset", "negative", "text"],
)
def test_a_worker_wire_refusal_names_only_a_bounded_integer_offset(
    offset: object, message: str
) -> None:
    """The public message carries the reported offset only when it is a valid integer."""
    error = worker_job_error(
        {
            "failure_schema": WORKER_FAILURE_SCHEMA,
            "refusal_code": "spike_log_wire",
            "wire_byte_offset": offset,
        },
        diagnostic="native reader stopped",
    )
    assert error.public_message == message
