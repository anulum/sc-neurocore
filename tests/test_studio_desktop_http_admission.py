# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Desktop HTTP admission through real transport faults

"""Exercise real HTTP refusal, elapsed admission deadlines and late cancellation.

The owner and the backend are real processes. Where the owner must meet a wrong, slow or late answer, the
backend is suspended after it has served its real answers, and another process answers on the listening
socket that the owner reserved.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

from sc_neurocore.studio.desktop.runtime import DesktopBackend, DesktopInstance
from tests.studio_desktop_owner_support import (
    BackendProcess,
    DesktopOwner,
    accept_request,
    backend_of,
    exchange,
    in_swap,
    suspended,
    wait_until,
)
from tests.test_studio_desktop_runtime import _environment, _request, _started
from tools.host_limits import time_limit

_HEALTH = "/api/health"
_INTERFACE = "/studios/sc-neurocore/"


@pytest.fixture
def admitted_profile(tmp_path: Path) -> tuple[dict[str, str], DesktopInstance, bytes]:
    """Retain an origin admitted by the actual backend before transport faults.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Private home and XDG directories for real startup and recovery.

    Returns
    -------
    tuple[dict[str, str], DesktopInstance, bytes]
        Process environment, actual admitted identity and retained configuration.
    """
    env = _environment(tmp_path)
    backend = DesktopBackend(env)
    try:
        instance = _started(backend)
        configuration = (backend.paths.config / "desktop.json").read_bytes()
    finally:
        report = backend.close()
        assert report is not None and report.reaped and report.returncode == 0
    return env, instance, configuration


@dataclass(frozen=True, slots=True)
class _Interposed:
    """An owner about to meet answers that do not come from its backend.

    Attributes
    ----------
    owner : DesktopOwner
        Suspended owner, before its first request.
    backend : BackendProcess
        Suspended backend, whose readiness record the owner has not read yet.
    listener : socket.socket
        The listening socket the owner reserved.
    answers : dict of str to bytes
        What the backend answered on each path while it still ran.
    """

    owner: DesktopOwner
    backend: BackendProcess
    listener: socket.socket
    answers: dict[str, bytes]


@contextmanager
def _interposed(
    env: dict[str, str], origin: str, *, timeout_seconds: float | None = None
) -> Iterator[_Interposed]:
    """Bring an owner to its first request while its backend stands still.

    Parameters
    ----------
    env : dict of str to str
        Admitted profile the owner starts again.
    origin : str
        Retained address of that profile.
    timeout_seconds : float or None
        Readiness deadline of the owner, one that fits the host by default.

    Yields
    ------
    _Interposed
        Both processes, their socket and the real answers.
    """
    with DesktopOwner(env, timeout_seconds=timeout_seconds) as owner:
        backend = owner.backend()
        record = Path(f"/proc/{backend.pid}/fd/{backend.descriptor('--ready-fd')}")
        pipe = os.readlink(record)

        def written() -> bool:
            """Tell whether the backend has written its record and closed the pipe."""
            try:
                return os.readlink(record) != pipe
            except FileNotFoundError:
                return True

        with owner.listener(backend) as listener:
            owner.suspend(owner.pid)
            assert not written(), "The backend was ready before its owner stood still."
            wait_until(written, "the backend wrote its record")
            answers = {path: exchange(origin, path) for path in (_HEALTH, _INTERFACE)}
            assert all(answer.startswith(b"HTTP/1.1 200 ") for answer in answers.values())
            owner.suspend(backend.pid)
            yield _Interposed(owner, backend, listener, answers)


def _with_body(answer: bytes, body: bytes) -> bytes:
    """Exchange the body of a real answer and state its length truthfully.

    Parameters
    ----------
    answer : bytes
        Complete answer of the backend.
    body : bytes
        Body to send instead.

    Returns
    -------
    bytes
        A well-formed answer with the other body.
    """
    status = answer.split(b"\r\n", 1)[0]
    return status + b"\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(body) + body


def _body(answer: bytes) -> bytes:
    """Return the body of a complete answer.

    Parameters
    ----------
    answer : bytes
        Status line, headers and body.

    Returns
    -------
    bytes
        Everything after the headers.
    """
    return answer.partition(b"\r\n\r\n")[2]


@pytest.mark.parametrize(
    "fault,message",
    [
        ("none", None),
        ("health-json", "The Studio backend HTTP admission failed."),
        ("health-status", "The Studio backend did not report healthy startup."),
        ("http-status", "The Studio backend HTTP admission failed."),
        (
            "ui-digest",
            "The served Studio interface does not match this installation.",
        ),
    ],
)
def test_a_corrupted_answer_refuses_the_real_application_and_retains_its_origin(
    admitted_profile: tuple[dict[str, str], DesktopInstance, bytes],
    fault: str,
    message: str | None,
) -> None:
    """Answer the owner with what its backend served, unchanged or corrupted.

    Parameters
    ----------
    admitted_profile : tuple[dict[str, str], DesktopInstance, bytes]
        Successfully admitted real profile, without a running backend.
    fault : str
        Forward unchanged, or corrupt health JSON/status, HTTP status or served UI bytes.
    message : str or None
        Expected public refusal, or successful admission for the control case.
    """
    env, first, original = admitted_profile
    with _interposed(env, first.origin) as scene:
        answers = scene.answers
        assert json.loads(_body(answers[_HEALTH])) == {"status": "ok"}
        interface = _body(answers[_INTERFACE])
        assert hashlib.sha256(interface).hexdigest() == first.ui_sha256
        if fault == "health-json":
            answers[_HEALTH] = _with_body(answers[_HEALTH], b"{")
        elif fault == "health-status":
            answers[_HEALTH] = _with_body(answers[_HEALTH], b'{"status":"warming"}')
        elif fault == "http-status":
            answers[_HEALTH] = answers[_HEALTH].replace(b" 200 ", b" 503 ", 1)
        elif fault == "ui-digest":
            answers[_INTERFACE] = _with_body(answers[_INTERFACE], interface + b"\n")
        expected = [_HEALTH, _INTERFACE] if fault in {"none", "ui-digest"} else [_HEALTH]
        scene.owner.resume(scene.owner.pid)
        for path in expected:
            connection, asked = accept_request(scene.listener)
            with connection:
                assert asked == path
                connection.sendall(answers[path])
        scene.owner.resume(scene.backend.pid)
        outcome = scene.owner.outcome()
    if message is None:
        assert (outcome["origin"], outcome["ui_sha256"]) == (first.origin, first.ui_sha256)
    else:
        assert outcome["refused"] == message
    assert (outcome["reaped"], outcome["returncode"]) == (True, 0)
    resumed = DesktopBackend(env)
    assert (resumed.paths.config / "desktop.json").read_bytes() == original
    try:
        recovered = _started(resumed)
        assert recovered.origin == first.origin
        assert _request(recovered.origin, "/api/health") == {"status": "ok"}
        assert (resumed.paths.config / "desktop.json").read_bytes() == original
    finally:
        collected = resumed.close()
        assert collected is not None and collected.reaped and collected.returncode == 0


def test_a_deadline_that_passes_before_the_first_request_collects_the_real_backend(
    admitted_profile: tuple[dict[str, str], DesktopInstance, bytes],
) -> None:
    """Suspend the owner between the backend's record and its first request.

    Parameters
    ----------
    admitted_profile : tuple[dict[str, str], DesktopInstance, bytes]
        Actual successfully retained origin and configuration.
    """
    env, first, original = admitted_profile
    seconds = time_limit(5)
    with DesktopOwner(env, timeout_seconds=seconds, suspend=True) as owner:
        backend = owner.backend()
        wait_until(lambda: suspended(owner.pid), "the owner suspended itself")
        assert _request(first.origin, _HEALTH) == {"status": "ok"}
        time.sleep(seconds + 0.5)
        assert backend_of(owner.pid) == backend
        owner.resume(owner.pid)
        outcome = owner.outcome()
    assert outcome == {
        "refused": "The Studio backend did not become ready: it did nothing for "
        f"{seconds:g} seconds. The desktop log tells how far it came.",
        "reaped": True,
        "returncode": 0,
    }
    assert (DesktopBackend(env).paths.config / "desktop.json").read_bytes() == original


def test_a_deadline_that_passes_during_a_slow_health_answer_collects_the_real_backend(
    admitted_profile: tuple[dict[str, str], DesktopInstance, bytes],
) -> None:
    """Send the real health answer byte by byte, so that it ends after the deadline.

    Every pause is far below the time limit of one read, so only the deadline of the whole start can
    refuse. The interface is not asked for any more.

    The backend stands still until then, for a minute and more on a busy host. A host short of memory
    moves it to swap meanwhile, and it may then need longer to end than its owner waits. The owner ends
    it by force in that case, which is as good a collection.

    Parameters
    ----------
    admitted_profile : tuple[dict[str, str], DesktopInstance, bytes]
        Actual successfully retained origin and configuration.
    """
    env, first, original = admitted_profile
    seconds = time_limit(30, ceiling=90)
    with _interposed(env, first.origin, timeout_seconds=seconds) as scene:
        owner, answer = scene.owner, scene.answers[_HEALTH]
        owner.resume(owner.pid)
        connection, asked = accept_request(scene.listener)
        assert asked == _HEALTH
        pause = (seconds + 1.0) / len(answer)
        assert 0.0 < pause < 1.0
        with connection:
            for position in range(len(answer)):
                time.sleep(pause)
                connection.sendall(answer[position : position + 1])
        ends = {0, -signal.SIGKILL} if in_swap(scene.backend.pid) else {0}
        owner.resume(scene.backend.pid)
        outcome = owner.outcome()
        scene.listener.settimeout(0.0)  # expires: looks once
        with pytest.raises(BlockingIOError):
            scene.listener.accept()
    assert outcome.pop("returncode") in ends
    assert outcome == {
        "refused": "The Studio backend did not become ready: it did nothing for "
        f"{seconds:g} seconds. The desktop log tells how far it came.",
        "reaped": True,
    }
    assert (DesktopBackend(env).paths.config / "desktop.json").read_bytes() == original


def test_a_request_without_an_answer_is_asked_again(
    admitted_profile: tuple[dict[str, str], DesktopInstance, bytes],
) -> None:
    """Leave the first question unanswered for as long as the owner waits for it.

    Parameters
    ----------
    admitted_profile : tuple[dict[str, str], DesktopInstance, bytes]
        Real profile whose start must succeed in spite of the lost question.
    """
    env, first, original = admitted_profile
    with _interposed(env, first.origin) as scene:
        scene.owner.resume(scene.owner.pid)
        unanswered, asked = accept_request(scene.listener)
        with unanswered:
            assert asked == _HEALTH
            assert unanswered.recv(1) == b""
        for path in (_HEALTH, _INTERFACE):
            connection, asked = accept_request(scene.listener)
            with connection:
                assert asked == path
                connection.sendall(scene.answers[path])
        scene.owner.resume(scene.backend.pid)
        outcome = scene.owner.outcome()
    assert (outcome["origin"], outcome["ui_sha256"]) == (first.origin, first.ui_sha256)
    assert (DesktopBackend(env).paths.config / "desktop.json").read_bytes() == original


def test_cancellation_during_the_last_answer_keeps_the_previous_origin(
    admitted_profile: tuple[dict[str, str], DesktopInstance, bytes],
) -> None:
    """Cancel through the public owner while it waits for the interface.

    The owner then receives the correct interface, and still does not start.

    Parameters
    ----------
    admitted_profile : tuple[dict[str, str], DesktopInstance, bytes]
        Real profile whose previously admitted configuration must survive cancellation.
    """
    env, first, original = admitted_profile
    with _interposed(env, first.origin) as scene:
        owner = scene.owner
        owner.resume(owner.pid)
        for path in (_HEALTH, _INTERFACE):
            connection, asked = accept_request(scene.listener)
            with connection:
                assert asked == path
                if path == _INTERFACE:
                    owner.cancel()
                connection.sendall(scene.answers[path])
        owner.resume(scene.backend.pid)
        outcome = owner.outcome()
    assert outcome == {
        "refused": "Studio startup was cancelled.",
        "reaped": True,
        "returncode": 0,
    }
    assert (DesktopBackend(env).paths.config / "desktop.json").read_bytes() == original
