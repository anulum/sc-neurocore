# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Managed worker startup custody

"""Real subprocess registration must precede even task module import."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.jobs_ledger import DEFAULT_BUSY_TIMEOUT_MS, StudioJobLedger
from sc_neurocore.studio.platform.jobs_process_protocol import _process_worker_environment
from sc_neurocore.studio.platform.jobs_shared_admission import SharedJobAdmission
from sc_neurocore.studio.platform.jobs_reaper import reap_process_group
from sc_neurocore.studio.platform.jobs_worker_registration import (
    REGISTRATION_GRANT_SECONDS,
    await_worker_registration,
    start_worker_registration,
)
from tests.studio_worker_guard_support import end_ready_guard
from tools.host_limits import time_limit

#: The longest a worker subprocess of these tests may take to start, wait for its grant, write
#: its evidence and exit. The wait grows with the time that the host took for the start. The
#: tests assert what the worker did, not how fast, so the budget only stops a hung worker.
WORKER_PROCESS_BUDGET_S = time_limit(150)

#: How long another writer holds the ledger while a worker waits for its grant: longer than the
#: three seconds a worker used to wait, shorter than the busy timeout of the registration commit.
HELD_LOCK_SECONDS = 4.0


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "no-worker-db",
        "grant-eof",
        "grant-malformed",
        "grant-partial",
        "grant-trailing",
        "grant-silent",
        "registration-behind-held-lock",
        "missing",
        "wrong-supervisor",
        "cancelling",
        "duplicate",
        "no-session",
        "early-guard-exit",
        "partial-limits",
    ],
)
def test_managed_worker_registers_before_task_import(tmp_path: Path, case: str) -> None:
    """Invalid custody produces failure evidence without importing or running the task."""
    root = tmp_path / "jobs"
    ledger = StudioJobLedger(root=root)
    controller = SharedJobAdmission(ledger, max_concurrent=1, max_queued=0)
    job_id = "sj_0000000000000001"
    controller.admit(
        job_id=job_id,
        kind="analysis",
        actor="owner",
        workspace="default",
        request_id=None,
        idempotency_key=None,
        experiment_sha256=None,
        admission=None,
        execution_model="process",
    )
    ledger.transition(job_id, "running")
    supervisor = ledger.supervisor
    if case == "cancelling":
        ledger.transition(job_id, "cancelling")
    elif case == "wrong-supervisor":
        supervisor = "unknown-host:1:unknown"
    with ledger.transaction() as connection:
        if case == "missing":
            connection.execute("DELETE FROM admission_reservations WHERE job_id=?", (job_id,))
        if case == "duplicate":
            connection.execute(
                "INSERT INTO job_workers VALUES(?,?,?,?,?)",
                (job_id, ledger.supervisor, "preserved-identity", "preserved-boot", 1),
            )
    before = ledger.record(job_id)
    work_dir = root / job_id
    work_dir.mkdir()
    payload, result = work_dir / "payload.json", work_dir / "result.json"
    payload.write_text("{}")
    module = tmp_path / "registration_probe.py"
    module.write_text(
        "from pathlib import Path\n"
        "Path(__file__).with_suffix('.imported').write_text('imported')\n"
        "def run(context,payload):\n"
        "    Path(__file__).with_suffix('.executed').write_text('executed')\n"
        "    return {'actual_execution': True}\n"
    )
    environment = _process_worker_environment()
    environment["PYTHONPATH"] = str(tmp_path) + os.pathsep + environment["PYTHONPATH"]
    entrypoint = ["-m", "sc_neurocore.studio.platform.process_worker"]
    grant_wait = tmp_path / "grant-wait"
    if case == "no-worker-db":
        # The real entry point runs unchanged; an audit hook only records any
        # database connection the worker opens and reports it on stderr.
        entrypoint = [
            "-c",
            "import sys\n"
            "opened = []\n"
            "sys.addaudithook(lambda event, args: opened.append(event)"
            " if event == 'sqlite3.connect' else None)\n"
            "from sc_neurocore.studio.platform.process_worker import main\n"
            "code = main()\n"
            "print(f'sqlite3.connect events: {len(opened)}', file=sys.stderr)\n"
            "raise SystemExit(code)\n",
        ]
    elif case in {"grant-silent", "registration-behind-held-lock"}:
        # The real entry point runs unchanged; a profile hook only marks the moment
        # at which the worker begins to wait for its grant, and says whether the
        # worker had asked by then how long its own start took.
        entrypoint = [
            "-c",
            "import sys\n"
            "from pathlib import Path\n"
            "from sc_neurocore.studio.platform import jobs_worker_registration as registration\n"
            "from sc_neurocore.studio.platform import worker_host\n"
            "from sc_neurocore.studio.platform.process_worker import main\n"
            "marker = Path(sys.argv.pop(1))\n"
            "wait = registration.await_worker_registration.__code__\n"
            "measure = worker_host.worker_start_allowance.__code__\n"
            "measured = []\n"
            "def observe(frame, event, argument):\n"
            "    if event == 'call' and frame.f_code is measure:\n"
            "        measured.append('start measured')\n"
            "    if event == 'call' and frame.f_code is wait:\n"
            "        sys.setprofile(None)\n"
            "        measured.append(str(frame.f_locals['allowance'] >= 3.0))\n"
            "        marker.write_text(' '.join(measured))\n"
            "sys.setprofile(observe)\n"
            "raise SystemExit(main())\n",
            str(grant_wait),
        ]
    child: subprocess.Popen[bytes] | None = None
    try:
        child = subprocess.Popen(
            [
                sys.executable,
                *entrypoint,
                "--task",
                "registration_probe:run",
                "--payload",
                str(payload),
                "--result",
                str(result),
                "--work-dir",
                str(work_dir),
                "--max-artifact-bytes",
                "1024",
                "--supervisor",
                supervisor,
                *(["--max-data-bytes", "67108864"] if case == "partial-limits" else []),
            ],
            env=environment,
            start_new_session=case != "no-session",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.PIPE,
        )
        if case.startswith("grant-"):
            assert child.stdin is not None
            if case == "grant-silent":
                deadline = time.monotonic() + WORKER_PROCESS_BUDGET_S
                while not grant_wait.is_file():
                    assert child.poll() is None, "Worker exited before waiting for its grant"
                    assert time.monotonic() < deadline, "Worker did not start its grant wait"
                    time.sleep(0.01)
                child.wait(timeout=WORKER_PROCESS_BUDGET_S)
            elif case != "grant-eof":
                token = {"grant-partial": b"rea", "grant-trailing": b"ready\nx"}.get(case, b"bad")
                child.stdin.write(token)
                child.stdin.flush()
            child.stdin.close()
        elif case == "registration-behind-held-lock":
            # Another writer holds the ledger from before registration until the worker has
            # waited longer than its former three-second grant; the commit then proceeds.
            blocker = sqlite3.connect(ledger.path, isolation_level=None)
            try:
                blocker.execute("BEGIN IMMEDIATE")
                registration = start_worker_registration(ledger, job_id, child, supervisor)
                deadline = time.monotonic() + WORKER_PROCESS_BUDGET_S
                while not grant_wait.is_file():
                    assert child.poll() is None, "Worker exited before waiting for its grant"
                    assert time.monotonic() < deadline, "Worker did not start its grant wait"
                    time.sleep(0.01)
                time.sleep(HELD_LOCK_SECONDS)
                assert registration.is_alive(), "Registration committed through a held lock"
                assert child.poll() is None, "Worker gave up while its registration waited"
            finally:
                if blocker.in_transaction:
                    blocker.execute("ROLLBACK")
                blocker.close()
            registration.join(timeout=WORKER_PROCESS_BUDGET_S)
            assert not registration.is_alive()
        else:
            registration = start_worker_registration(ledger, job_id, child, supervisor)
            if case == "early-guard-exit":
                end_ready_guard(child.pid)
            registration.join(timeout=WORKER_PROCESS_BUDGET_S)
            assert not registration.is_alive()
        # The registration sender owns stdin and has already closed it.
        child.stdin = None
        _, stderr = child.communicate(timeout=WORKER_PROCESS_BUDGET_S)
        valid = case in {"valid", "no-worker-db", "registration-behind-held-lock"}
        assert child.returncode == (0 if valid else 1), stderr
        if case == "no-worker-db":
            assert b"sqlite3.connect events: 0" in stderr
        if case in {"grant-silent", "registration-behind-held-lock"}:
            # A measure taken after the wait would count the wait as the host's slowness.
            assert grant_wait.read_text() == "start measured True"
        evidence = json.loads(result.read_text())
        assert evidence["status"] == ("completed" if valid else "failed")
        # Only a start that took too long is told to the caller as a busy host.
        assert evidence["refusal_code"] == ("host_too_busy" if case == "grant-silent" else None)
        if case == "grant-silent":
            assert evidence["error"] == "Worker registration timed out."
        if case in {"early-guard-exit", "partial-limits"}:
            # The result file is private custody and keeps the fault's own text.
            assert evidence["error"] == (
                "Worker lifetime guard exited before task startup."
                if case == "early-guard-exit"
                else "Studio worker resource limits must be supplied together."
            )
        assert module.with_suffix(".imported").exists() is valid
        assert module.with_suffix(".executed").exists() is valid
        rows = ledger.connection().execute("SELECT * FROM job_workers").fetchall()
        if valid or case in {"early-guard-exit", "partial-limits"}:
            assert len(rows) == 1 and rows[0]["supervisor"] == ledger.supervisor
            assert evidence["result"] == ({"actual_execution": True} if valid else {})
        elif case == "duplicate":
            assert len(rows) == 1 and rows[0]["worker_identity"] == "preserved-identity"
        else:
            assert rows == []
        assert ledger.record(job_id) == before
    finally:
        try:
            if child is not None:
                if case != "no-session":
                    assert reap_process_group(child, owned_group_id=child.pid).reaped
                else:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=time_limit(300))
                if child.stdout is not None:
                    child.stdout.close()
                if child.stderr is not None:
                    child.stderr.close()
        finally:
            ledger.close()


@pytest.mark.parametrize(
    "fragments,accepted",
    [((b"rea", b"dy\n"), True), ((b"rea",), False), ((b"ready\nx",), False), ((), False)],
)
def test_registration_pipe_requires_complete_grant_and_eof(
    fragments: tuple[bytes, ...], accepted: bool
) -> None:
    """Accept a fragmented grant only after EOF; refuse truncation and trailing bytes.

    A closed channel is how a refusing or dead parent answers: every refusal here must end the
    wait within four seconds, far inside the registration grant deadline.
    """
    reader, writer = os.pipe()
    finished = threading.Event()
    failures: list[BaseException] = []

    def receive() -> None:
        try:
            await_worker_registration(reader)
        except BaseException as exc:
            failures.append(exc)
        finally:
            os.close(reader)
            finished.set()

    receiver = threading.Thread(target=receive)
    receiver.start()
    writer_open = True
    try:
        for fragment in fragments:
            os.write(writer, fragment)
            if accepted:
                started = finished.wait(0.05)  # expires: a wrong start would come at once
                assert not started, "A grant without EOF authorised execution"
        os.close(writer)
        writer_open = False
        assert finished.wait(time_limit(300))
        assert (not failures) is accepted
        if failures:
            assert isinstance(failures[0], RuntimeError)
            assert str(failures[0]) == "Worker registration was not confirmed."
    finally:
        if writer_open:
            os.close(writer)
        receiver.join(timeout=time_limit(300))
        assert not receiver.is_alive()


def test_registration_without_private_pipe_preserves_ledger(tmp_path: Path) -> None:
    """Refuse an actual process lacking the private grant channel before database writes."""
    ledger = StudioJobLedger(root=tmp_path / "jobs")
    child = subprocess.Popen([sys.executable, "-c", "pass"], stdin=subprocess.DEVNULL)
    try:
        before = ledger.connection().total_changes
        with pytest.raises(ValueError, match="private registration pipe"):
            start_worker_registration(ledger, "sj_0000000000000001", child, ledger.supervisor)
        assert ledger.connection().total_changes == before
        assert ledger.connection().execute("SELECT COUNT(*) FROM job_workers").fetchone()[0] == 0
        # The child only has to exit; under coverage its interpreter start-up alone can
        # take longer than a few seconds, so the wait is not a timing contract.
        assert child.wait(timeout=time_limit(300)) == 0
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=time_limit(300))
        ledger.close()


def test_registration_silent_pipe_times_out_without_closing_callers_descriptor() -> None:
    """A connected but silent sender holds registration for its grant deadline and no longer."""
    reader, writer = os.pipe()
    try:
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="Worker registration timed out"):
            await_worker_registration(reader)
        # In process there is no interpreter or coverage start-up to absorb, so the deadline
        # itself is held: the wait gives up at the grant deadline and not long after it.
        elapsed = time.monotonic() - started
        assert REGISTRATION_GRANT_SECONDS - 0.1 <= elapsed < REGISTRATION_GRANT_SECONDS + 2.0
        assert os.fstat(reader).st_ino == os.fstat(writer).st_ino
    finally:
        os.close(reader)
        os.close(writer)


def test_a_slow_host_gives_the_parent_more_time_for_the_grant() -> None:
    """A grant that comes after the least wait still admits a worker that started slowly."""
    reader, writer = os.pipe()

    def grant() -> None:
        time.sleep(REGISTRATION_GRANT_SECONDS + 1.0)
        os.write(writer, b"ready\n")
        os.close(writer)

    parent = threading.Thread(target=grant)
    parent.start()
    try:
        started = time.monotonic()
        await_worker_registration(reader, allowance=time_limit(60))
        assert time.monotonic() - started >= REGISTRATION_GRANT_SECONDS
    finally:
        parent.join()
        os.close(reader)


def test_grant_wait_outlasts_the_ledger_lock_wait_of_the_registration_commit() -> None:
    """A worker waits longer for its grant than its parent may wait for the ledger lock."""
    busy_seconds = DEFAULT_BUSY_TIMEOUT_MS / 1000
    assert busy_seconds + 5.0 == REGISTRATION_GRANT_SECONDS
    assert 3.0 < HELD_LOCK_SECONDS < busy_seconds < REGISTRATION_GRANT_SECONDS
