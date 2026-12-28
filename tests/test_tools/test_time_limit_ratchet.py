# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Published-base checks for test time limits

"""Exercise the command against real repository changes in both test languages."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tools.host_limits import time_limit

TOOL = Path(__file__).resolve().parents[2] / "tools/time_limit_ratchet.py"


def git(root: Path, *args: str) -> None:
    """Make a local repository independent of the user's commit identity."""
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        check=True,
        timeout=time_limit(30),
    )


def run(root: Path, code: int, base: str = "HEAD") -> str:
    """Run the public command and check its process status."""
    result = subprocess.run(
        [sys.executable, str(TOOL), "--root", str(root), "--base", base],
        capture_output=True,
        text=True,
        timeout=time_limit(120),
        check=False,
    )
    assert result.returncode == code, result.stdout + result.stderr
    return result.stdout


def test_changes_and_moves(tmp_path: Path) -> None:
    """Preserve old limits on moves and catch changes on either side of a binding."""
    git(tmp_path, "init", "-q")
    path = tmp_path / "test_old name.py"
    source = "LIMIT = 30\nthread.join(LIMIT)\n"
    path.write_text(source, encoding="utf-8")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "published")
    new = tmp_path / "test_new.py"
    git(tmp_path, "mv", path.name, new.name)
    assert "0 unscaled" in run(tmp_path, 0)
    git(tmp_path, "commit", "-qm", "move")
    new.write_text(
        source.replace("30", "2 * (10 + 5)") + "future.result(timeout=LIMIT)\n", encoding="utf-8"
    )
    assert "test_new.py:1:" in run(tmp_path, 1)
    new.write_text(source + "future.result(timeout=LIMIT)\n", encoding="utf-8")
    assert "test_new.py:3:" in run(tmp_path, 1)
    run(tmp_path, 2, "missing-base")


def test_new_tests_and_fixes(tmp_path: Path) -> None:
    """Report raw deadlines but allow scaled waits, cadence and explained expiry."""
    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "-qm", "published", "--allow-empty")
    py = tmp_path / "test_job.py"
    (tmp_path / "client.py").write_text("request(timeout=1)\n", encoding="utf-8")
    py.write_text(
        """@pytest.mark.timeout(10)
def test_job():
    subprocess.run(cmd, timeout=30)
    event.wait(2)
    deadline = time.monotonic() + 20
    future.result(timeout=2)  # expires:
    thread.join(0.1)  # expires: exercise cancellation
    time.sleep(0.05)
    poll(job, timeout_s=30)
    manager.wait(job, timeout_seconds=20)
    script = '''
event.wait(30)
'''
def _wait_running(*, seconds=10): pass
""",
        encoding="utf-8",
    )
    git(tmp_path, "add", ".")
    report = run(tmp_path, 1)
    assert "9 unscaled limits, 1 explained expiries" in report, report
    for row in (1, 3, 4, 5, 6, 9, 10, 12, 14):
        assert f"test_job.py:{row}:" in report
    py.write_text("event.wait(time_limit(2))\ntime.sleep(1)\n", encoding="utf-8")
    assert "0 unscaled" in run(tmp_path, 0)


def test_a_limit_is_followed_to_the_place_that_sets_it(tmp_path: Path) -> None:
    """A limit in a variable of the function or behind a condition is a limit as well."""
    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "-qm", "published", "--allow-empty")
    (tmp_path / "test_names.py").write_text(
        """limit = 5
def test_job(slow):
    seconds = 1800 if slow else 120
    subprocess.run(cmd, timeout=seconds)
    allowed: float = 7
    async def inner():
        event.wait(allowed)
    event.wait(time_limit(3) if slow else 9)
    scaled = time_limit(1800 if slow else 120)
    subprocess.run(cmd, timeout=scaled)
def wait_for_job(limit):
    event.wait(limit)
def test_other():
    event.wait(seconds)
    event.wait(limit)
""",
        encoding="utf-8",
    )
    git(tmp_path, "add", ".")
    report = run(tmp_path, 1)
    assert "4 unscaled limits, 0 explained expiries" in report, report
    for row in (1, 3, 5, 8):
        assert f"test_names.py:{row}:" in report


@pytest.mark.skipif(
    not (TOOL.parents[1] / "studio/frontend/node_modules/typescript/lib/typescript.js").is_file(),
    reason="Page tests require the locked TypeScript installation in studio/frontend",
)
def test_page_deadlines(tmp_path: Path) -> None:
    """Check page limits and refusal of invalid TypeScript on the hosted test job."""
    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "-qm", "published", "--allow-empty")
    page = tmp_path / "job.test.tsx"
    page.write_text(
        """const LIMIT = 2 * 1_000;
it("runs", () => {}, LIMIT);
test("job", async () => {},
  4000);
describe("set", {timeout: 1}, () => {});
vi.waitFor(() => ready, { interval: 20, timeout: 40 });
expect.poll(() => value, {timeout: 1});
page.setDefaultTimeout(300);
page.goto(url, {timeout: 2}); // expires: simulate interruption
test.setTimeout(45_000);
const deadline = Date.now() + 20;
beforeAll(start, 3_000);
afterEach(async () => {
  await stop();
}, 500);
afterAll(stop);
""",
        encoding="utf-8",
    )
    git(tmp_path, "add", ".")
    report = run(tmp_path, 1)
    assert "10 unscaled limits, 1 explained" in report
    for row in (1, 4, 5, 6, 7, 8, 10, 11, 12, 15):
        assert f"job.test.tsx:{row}:" in report
    page.write_text(
        """const LIMIT = hostTime(20);
test("timeout: 3", () => {}, LIMIT);
setTimeout(settle, 20);
await page.waitForTimeout(50);
vi.waitFor(() => value, {interval: 10, timeout: hostTime(40)});
beforeEach(start, hostTime(3_000));
""",
        encoding="utf-8",
    )
    assert "0 unscaled" in run(tmp_path, 0)
    page.write_text("test(;", encoding="utf-8")
    run(tmp_path, 2)
