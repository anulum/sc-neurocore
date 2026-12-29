# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Community benchmark contribution tests

"""Tests for the opt-in, privacy-controlled benchmark contribution path."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio import benchmark_contribution as bc
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.benchmark_databank import BenchmarkDatabankCapacityError
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.bootstrap import bootstrap_studio_admin_identity


@pytest.fixture
def databank(tmp_path: Path) -> Path:
    """Return a test-owned location for contribution persistence."""
    return tmp_path / "contributions.jsonl"


@pytest.fixture
def client(databank: Path) -> TestClient:
    """Provide the actual Studio API, configured to keep its databank in this test's directory."""
    return TestClient(
        create_app(StudioRuntimeSettings(benchmark_databank_path=str(databank))),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    )


def _small_run() -> dict[str, object]:
    return bc.run_local_benchmark(n_channels=64, n_taps=16, repeats=3)


def test_safe_environment_omits_machine_identifiers() -> None:
    """Collect the allowed hardware facts without machine-identifying fields."""
    env = bc.safe_environment()
    assert set(env) <= bc.ALLOWED_ENVIRONMENT_KEYS
    assert "cpu" in env and "os" in env
    assert bc._find_forbidden(env) is None


def test_local_run_produces_a_valid_bit_exact_submission() -> None:
    """Retain backend parity and declared schema in the local benchmark submission."""
    submission = _small_run()
    assert submission["schema_version"] == bc.SUBMISSION_SCHEMA_VERSION
    assert submission["hardware_measurement_claimed"] is False
    backends = submission["backends"]
    assert isinstance(backends, list) and backends
    assert all(b["bit_exact"] for b in backends)
    parity = submission["parity"]
    assert isinstance(parity, dict)
    assert parity["bit_exact_all"] is True
    assert bc.validate_submission(submission) == []


def test_validation_rejects_bad_schema_and_identifying_keys() -> None:
    """Reject unsupported submission schemas, identifying fields and invalid handles."""
    good = _small_run()
    assert bc.validate_submission({"schema_version": "wrong"})  # non-empty errors
    leaky = dict(good)
    environment = good["environment"]
    assert isinstance(environment, dict)
    leaky["environment"] = {**environment, "hostname": "my-box"}
    errors = bc.validate_submission(leaky)
    assert any("machine-identifying" in e or "disallowed" in e for e in errors)
    bad_handle = dict(good)
    bad_handle["contributor"] = {"handle": "x" * 99}
    assert any("handle" in e for e in bc.validate_submission(bad_handle))


def test_store_and_leaderboard_roundtrip(databank: Path) -> None:
    """Retain contributed handles and order the stored benchmark leaderboard."""
    assert bc.load_databank(path=databank) == []
    bc.store_contribution(_small_run(), handle="ada", path=databank)
    bc.store_contribution(_small_run(), handle="grace", path=databank)
    assert databank.is_file()
    rows = bc.load_databank(path=databank)
    assert len(rows) == 2
    board = bc.databank_leaderboard(path=databank)
    assert board["count"] == 2
    assert board["entries"][0]["speedup"] >= board["entries"][1]["speedup"]
    assert {e["handle"] for e in board["entries"]} == {"ada", "grace"}


def test_a_databank_without_a_contribution_has_an_empty_leaderboard(tmp_path: Path) -> None:
    """Before the first contribution the file does not exist, and asking does not create it.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, without a databank.
    """
    path = tmp_path / "databank" / "contributions.jsonl"
    assert bc.databank_leaderboard(path=path) == {"count": 0, "entries": []}
    assert not path.parent.exists()


def test_the_leaderboard_ranks_every_stored_result_before_it_cuts_its_page(
    client: TestClient, databank: Path
) -> None:
    """The best result leads although it arrived last; equal ones keep the order of arrival."""
    run = _small_run()
    backends = run["backends"]
    assert isinstance(backends, list)
    del backends[1:]  # another measured backend may be faster than every stated speed-up
    for handle, speedup in (("slow", 2), ("first", 5), ("second", 5.0), ("best", 9.5)):
        stated = json.loads(_with_speedup(run, str(speedup)))["submission"]
        bc.store_contribution(stated, handle=handle, path=databank)

    def handles(page: str) -> list[str]:
        """Return who stands on one page, whose count agrees with it."""
        board = client.get(f"/api/benchmarks/databank?{page}").json()
        assert board["count"] == len(board["entries"])
        return [entry["handle"] for entry in board["entries"]]

    assert handles("limit=1") == ["best"]
    assert handles("limit=2&offset=1") == ["first", "second"]
    assert handles("limit=2&offset=3") == ["slow"]
    assert handles("offset=4") == []
    stored = [row["contributor"]["handle"] for row in bc.load_databank(path=databank)]
    assert stored == ["slow", "first", "second", "best"]


def test_a_submission_that_is_not_an_object_is_refused_whole() -> None:
    """Refuse a submission that is not a JSON object with one authored reason and no field checks."""
    payloads: tuple[object, ...] = ([], "submission", 7, None)
    for payload in payloads:
        assert bc.validate_submission(payload) == ["submission must be an object"]


def test_the_leaderboard_skips_a_stored_row_without_a_measured_backend(databank: Path) -> None:
    """Rank only stored rows that measured a backend; a row without one is left out.

    A databank row whose run measured no backend has no fastest backend to rank, so
    the leaderboard skips it instead of inventing a speed-up; the row itself stays in
    the databank page.
    """
    bc.store_contribution(_small_run(), handle="ada", path=databank)
    empty_row = {
        "schema_version": bc.SUBMISSION_SCHEMA_VERSION,
        "backends": [],
        "contributor": {"handle": "empty"},
    }
    with databank.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(empty_row) + "\n")

    assert len(bc.load_databank(path=databank)) == 2
    board = bc.databank_leaderboard(path=databank)
    assert board["count"] == 1
    assert [entry["handle"] for entry in board["entries"]] == ["ada"]


def _with_speedup(run: dict[str, object], speedup: str) -> bytes:
    """Return the request of a contribution whose fastest backend states ``speedup``."""
    stated = json.loads(json.dumps(run))
    stated["backends"][0]["speedup_over_python"] = "SPEEDUP"
    request = json.dumps({"submission": stated, "handle": "mallory"})
    return request.replace('"SPEEDUP"', speedup).encode()


NOT_A_NUMBER = "speedup_over_python must be a number"
NOT_JSON = "submission must hold JSON values with finite numbers and valid text"
NO_NAME = "each backend needs a name and median_call_ms"
WORKLOAD = {"n_channels": 64, "n_taps": 16}
#: Deeper than the encoder of an answer goes, and less than a kilobyte.
NESTED = json.loads("[" * 300 + "1" + "]" * 300)
HALF_A_PAIR = "\ud800"


@pytest.mark.parametrize(
    ("speedup", "reason"),
    [
        ('"fast"', NOT_A_NUMBER),
        ("null", NOT_A_NUMBER),
        ("true", NOT_A_NUMBER),
        ("[9]", NOT_A_NUMBER),
        ("NaN", NOT_JSON),
        ("Infinity", NOT_JSON),
    ],
)
def test_a_speedup_that_cannot_be_ranked_is_refused(
    client: TestClient, databank: Path, speedup: str, reason: str
) -> None:
    """One such value would take the leaderboard away from everybody; the store stays as it was."""
    run = _small_run()
    bc.store_contribution(run, handle="ada", path=databank)
    before = databank.read_bytes()
    answer = client.post(
        "/api/benchmarks/contribute",
        content=_with_speedup(run, speedup),
        headers={"content-type": "application/json"},
    )
    assert answer.status_code == 400, answer.text
    assert reason in answer.json()["detail"]
    assert databank.read_bytes() == before


def test_a_backend_may_leave_its_speedup_out(client: TestClient) -> None:
    """The field is optional, as before; such a backend ranks with a speed-up of zero."""
    run = json.loads(json.dumps(_small_run()))
    del run["backends"][1:]
    del run["backends"][0]["speedup_over_python"]
    sent = client.post("/api/benchmarks/contribute", json={"submission": run, "handle": "ada"})
    assert sent.status_code == 200, sent.text
    (entry,) = client.get("/api/benchmarks/databank").json()["entries"]
    assert entry["speedup"] == 0.0


def test_a_value_that_json_cannot_carry_is_refused() -> None:
    """A caller in Python gets the same refusal instead of an error from the encoder."""
    run = _small_run()
    run["parity"] = {16}
    assert bc.validate_submission(run) == [NOT_JSON]


@pytest.mark.parametrize("speedup", ['"fast"', "null", "NaN"])
def test_a_stored_row_that_cannot_be_ranked_is_left_out(
    client: TestClient, databank: Path, speedup: str
) -> None:
    """A row that an older release stored does not take the leaderboard away."""
    run = _small_run()
    bc.store_contribution(run, handle="ada", path=databank)
    older = json.loads(_with_speedup(run, speedup))["submission"]
    with databank.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(older) + "\n")
    board = client.get("/api/benchmarks/databank")
    assert board.status_code == 200, board.text
    assert [entry["handle"] for entry in board.json()["entries"]] == ["ada"]


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("workload", {**WORKLOAD, "x": NESTED}, "workload may hold numbers only"),
        ("workload", {**WORKLOAD, "x": True}, "workload may hold numbers only"),
        ("workload", {**WORKLOAD, HALF_A_PAIR: 1}, NOT_JSON),
        ("environment", {"cpu": NESTED}, "environment.cpu must be text"),
        ("environment", {"cpu": HALF_A_PAIR}, NOT_JSON),
        ("backends", [{"backend": NESTED, "median_call_ms": 1}], NO_NAME),
        ("backends", [{"backend": HALF_A_PAIR, "median_call_ms": 1}], NOT_JSON),
        ("backends", [{"median_call_ms": 1}], NO_NAME),
        ("backends", [{"backend": "python"}], NO_NAME),
    ],
)
def test_a_contribution_that_no_answer_can_carry_stays_off_the_leaderboard(
    client: TestClient, databank: Path, field: str, value: object, reason: str
) -> None:
    """It is refused now, and a row that an older release stored does not end the answers."""
    run = _small_run()
    bc.store_contribution(run, handle="ada", path=databank)
    before = databank.read_bytes()
    odd = json.dumps({**run, field: value})
    answer = client.post(
        "/api/benchmarks/contribute",
        content=f'{{"submission": {odd}, "handle": "mallory"}}'.encode(),
        headers={"content-type": "application/json"},
    )
    assert (answer.status_code, answer.json()) == (400, {"detail": reason})
    assert databank.read_bytes() == before
    databank.write_bytes(before + odd.encode() + b"\n")
    board = client.get("/api/benchmarks/databank")
    assert board.status_code == 200, board.text
    assert [entry["handle"] for entry in board.json()["entries"]] == ["ada"]


def test_a_last_line_without_its_line_feed_keeps_its_own_line(databank: Path) -> None:
    """An editor may drop the last line feed; the next result does not join that line."""
    bc.store_contribution(_small_run(), handle="ada", path=databank)
    databank.write_bytes(databank.read_bytes().removesuffix(b"\n"))
    bc.store_contribution(_small_run(), handle="grace", path=databank)
    rows = bc.load_databank(path=databank)
    assert [row["contributor"]["handle"] for row in rows] == ["ada", "grace"]


@pytest.mark.parametrize("complete", [True, False])
def test_the_byte_budget_counts_a_missing_line_feed(databank: Path, complete: bool) -> None:
    """A store takes a result that fills it to the last byte and refuses one byte more."""
    run = _small_run()
    bc.store_contribution(run, handle="ada", path=databank)
    one = databank.read_bytes()
    before = one if complete else one.removesuffix(b"\n")
    databank.write_bytes(before)
    with pytest.raises(BenchmarkDatabankCapacityError, match="benchmark_databank_full"):
        bc.store_contribution(run, handle="ada", path=databank, max_bytes=2 * len(one) - 1)
    assert databank.read_bytes() == before
    bc.store_contribution(run, handle="ada", path=databank, max_bytes=2 * len(one))
    assert databank.read_bytes() == 2 * one


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no limit of a file's size")
@pytest.mark.parametrize("earlier", [True, False])
def test_a_result_that_the_disk_cuts_off_is_taken_back(
    client: TestClient, databank: Path, earlier: bool
) -> None:
    """The kernel ends the write half way; the answer is an error and the next result is whole."""
    from tests.resource_limits_support import LOCK_JOURNAL_BYTES, file_size_limit

    run = _small_run()
    bc.store_contribution(run, handle="ada", path=databank)
    assert databank.stat().st_size > LOCK_JOURNAL_BYTES + 100
    if not earlier:
        databank.unlink()
    before = databank.read_bytes() if earlier else b""
    request = {"submission": run, "handle": "grace"}
    with file_size_limit(len(before) + LOCK_JOURNAL_BYTES):
        failed = client.post("/api/benchmarks/contribute", json=request)
    assert (failed.status_code, failed.json()) == (500, {"detail": "Internal error"})
    assert databank.read_bytes() == before
    assert client.post("/api/benchmarks/contribute", json=request).status_code == 200
    entries = client.get("/api/benchmarks/databank").json()["entries"]
    assert [entry["handle"] for entry in entries] == (["ada", "grace"] if earlier else ["grace"])


def test_store_refuses_an_identifying_submission(databank: Path) -> None:
    """Refuse an identifying payload before creating any databank file."""
    leaky = _small_run()
    environment = leaky["environment"]
    assert isinstance(environment, dict)
    environment["machine_id"] = "abc123"
    with pytest.raises(ValueError, match="machine-identifying"):
        bc.store_contribution(leaky, handle="x", path=databank)
    assert not databank.is_file()  # nothing was written


def test_api_schema_endpoint_advertises_consent_and_privacy(client: TestClient) -> None:
    """Publish the opt-in consent statement and forbidden contribution fields."""
    body = client.get("/api/benchmarks/schema").json()
    assert body["schema_version"] == bc.SUBMISSION_SCHEMA_VERSION
    assert "hostname" in body["forbidden_keys"]
    assert "opt-in" in body["consent"]


def test_api_contribute_and_databank(client: TestClient, databank: Path) -> None:
    """Persist an accepted HTTP contribution and refuse an identifying follow-up."""
    run = client.post(
        "/api/benchmarks/run", json={"n_channels": 64, "n_taps": 16, "repeats": 3}
    ).json()
    ok = client.post("/api/benchmarks/contribute", json={"submission": run, "handle": "an"})
    assert ok.status_code == 200, ok.text
    assert client.get("/api/benchmarks/databank").json()["count"] == 1

    leaky = dict(run)
    leaky["environment"] = {**run["environment"], "ip": "10.0.0.1"}
    rejected = client.post("/api/benchmarks/contribute", json={"submission": leaky, "handle": ""})
    assert rejected.status_code == 400


@pytest.mark.parametrize("budget", ["records", "bytes", "record-size"])
def test_lab_contribution_requires_identity_and_preserves_capped_store(
    tmp_path: Path, budget: str
) -> None:
    """Real lab HTTP contributions enforce authentication, both caps and page bounds."""
    bootstrap = bootstrap_studio_admin_identity(tmp_path / "identities.json")
    submission = _small_run()
    record_bytes = len((json.dumps(submission, separators=(",", ":")) + "\n").encode())
    max_bytes = record_bytes * 2 - 1 if budget == "bytes" else 16 * 1024 * 1024
    if budget == "record-size":
        max_bytes = record_bytes - 1
    path = tmp_path / "contributions.jsonl"
    app = create_app(
        StudioRuntimeSettings(
            deployment_profile="production",
            enforce_route_policies=True,
            allow_header_principal=False,
            identity_file_path=str(tmp_path / "identities.json"),
            audit_log_path=str(tmp_path / "audit.jsonl"),
            job_root_path=str(tmp_path / "jobs"),
            benchmark_databank_path=str(path),
            benchmark_max_bytes=max_bytes,
            benchmark_max_records=1 if budget == "records" else 10,
        )
    )
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as client:
        assert (
            client.post("/api/benchmarks/contribute", json={"submission": submission}).status_code
            == 401
        )
        assert not path.exists()
        client.headers["authorization"] = f"Bearer {bootstrap.bearer_token}"
        first = client.post("/api/benchmarks/contribute", json={"submission": submission})
        if budget == "record-size":
            assert first.status_code == 413
            assert first.json() == {"detail": "benchmark_record_too_large"}
            assert not path.exists()
            return
        assert first.status_code == 200
        before = path.read_bytes()
        second = client.post("/api/benchmarks/contribute", json={"submission": submission})
        assert second.status_code == 507
        assert second.json() == {"detail": "benchmark_databank_full"}
        assert path.read_bytes() == before
        assert client.get("/api/benchmarks/databank?limit=1").json()["count"] == 1
        assert client.get("/api/benchmarks/databank?limit=1&offset=1").json()["count"] == 0
        assert client.get("/api/benchmarks/databank?limit=1001").status_code == 422


@pytest.mark.parametrize("limit,offset", [(0, 0), (1001, 0), (1, -1), (1, 10001)])
def test_public_databank_refuses_invalid_page_bounds(
    tmp_path: Path, limit: int, offset: int
) -> None:
    """Reject unsupported pages without changing the persisted contributions."""
    path = tmp_path / "databank.jsonl"
    path.write_text("{}\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="page is outside the supported bounds"):
        bc.load_databank(path=path, limit=limit, offset=offset)
    assert path.read_bytes() == before


@pytest.mark.parametrize("max_bytes,max_records", [(0, 1), (1024, 0)])
def test_public_databank_requires_positive_store_budgets(
    tmp_path: Path, max_bytes: int, max_records: int
) -> None:
    """Refuse an invalid read budget before parsing existing contributions."""
    path = tmp_path / "databank.jsonl"
    path.write_text("{}\n")
    with pytest.raises(ValueError, match="budgets must be positive"):
        bc.load_databank(path=path, max_bytes=max_bytes, max_records=max_records)
    assert path.read_text() == "{}\n"


@pytest.mark.parametrize("shape", ["bytes", "record", "records", "non-object"])
def test_existing_databank_is_refused_when_it_exceeds_its_contract(
    tmp_path: Path, shape: str
) -> None:
    """Keep oversized or malformed durable input unchanged when a read is refused."""
    path = tmp_path / "databank.jsonl"
    content = {
        "bytes": b"{}\n{}\n",
        "record": b"x" * (1024 * 1024 + 1),
        "records": b"\n{}\n{}\n",
        "non-object": b"[]\n",
    }[shape]
    path.write_bytes(content)
    with pytest.raises(ValueError):
        bc.load_databank(
            path=path,
            max_bytes=3 if shape == "bytes" else 2 * 1024 * 1024,
            max_records=1 if shape == "records" else 10,
        )
    assert path.read_bytes() == content
