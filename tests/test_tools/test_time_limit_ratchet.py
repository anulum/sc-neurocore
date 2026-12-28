# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Published-base checks for test time limits

"""Exercise the command against real repository changes in both test languages."""

from __future__ import annotations

import re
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


def write(root: Path, source: str, name: str = "test_job.py") -> Path:
    """Stage a test and put its numbers in only here, so that this file holds no fixed limit."""
    path = root / name
    path.write_text(source.replace("LIMIT", "30"), encoding="utf-8")
    git(root, "add", ".")
    return path


def test_changes_and_moves(tmp_path: Path) -> None:
    """Preserve old limits on moves and catch changes on either side of a binding."""
    git(tmp_path, "init", "-q")
    path = write(tmp_path, "SECONDS = LIMIT\nthread.join(SECONDS)\n", "test_old name.py")
    source = path.read_text(encoding="utf-8")
    git(tmp_path, "commit", "-qm", "published")
    new = tmp_path / "test_new.py"
    git(tmp_path, "mv", path.name, new.name)
    assert "0 unscaled" in run(tmp_path, 0)
    git(tmp_path, "commit", "-qm", "move")
    new.write_text(
        source.replace("30", "2 * (10 + 5)") + "future.result(timeout=SECONDS)\n", encoding="utf-8"
    )
    assert "test_new.py:1:" in run(tmp_path, 1)
    new.write_text(source + "future.result(timeout=SECONDS)\n", encoding="utf-8")
    assert "test_new.py:3:" in run(tmp_path, 1)
    run(tmp_path, 2, "missing-base")


def test_new_tests_and_fixes(tmp_path: Path) -> None:
    """Report raw deadlines but allow scaled waits, cadence and explained expiry."""
    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "-qm", "published", "--allow-empty")
    write(tmp_path, "request(timeout=LIMIT)\n", "client.py")
    py = write(
        tmp_path,
        """@pytest.mark.timeout(LIMIT)
def test_job():
    subprocess.run(cmd, timeout=LIMIT)
    event.wait(LIMIT)
    deadline = time.monotonic() + LIMIT
    future.result(timeout=LIMIT)  # expires:
    thread.join(LIMIT)  # expires: exercise cancellation
    time.sleep(0.05)
    poll(job, timeout_s=LIMIT)
    manager.wait(job, timeout_seconds=LIMIT)
    script = '''
event.wait(LIMIT)
'''
def _wait_running(*, seconds=LIMIT): pass
""",
    )
    report = run(tmp_path, 1)
    assert "9 unscaled limits, 1 explained expiries" in report, report
    for row in (1, 3, 4, 5, 6, 9, 10, 12, 14):
        assert f"test_job.py:{row}:" in report
    py.write_text("event.wait(time_limit(2))\ntime.sleep(1)\n", encoding="utf-8")
    assert "0 unscaled" in run(tmp_path, 0)


@pytest.fixture
def published(tmp_path: Path) -> Path:
    """Give a repository whose published revision holds no test yet."""
    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "-qm", "published", "--allow-empty")
    return tmp_path


def rows(report: str, ending: str = "use time_limit() for this test limit") -> list[int]:
    """List the lines of the test that a report names with one of its two sentences."""
    return [
        int(row) for row in re.findall(rf"^test_job\.py:(\d+): {re.escape(ending)}$", report, re.M)
    ]


def test_limits_by_name_and_position(published: Path) -> None:
    """Read every name that ends in a timeout, and the seconds after the job of a wait."""
    write(
        published,
        """app = Settings(job_default_timeout_seconds=LIMIT)
bridge = Bridge(timeout_sec=LIMIT)
sink = Sink(lock_timeout_ms=LIMIT)
sink = Sink(lock_timeout_s=LIMIT)
result = tool.measure(case, put_timeout=LIMIT)
manager.wait(job.job_id, LIMIT)
done, late = concurrent.futures.wait(jobs, LIMIT)
peer.settimeout(LIMIT)
def _client(root, job_timeout_seconds=LIMIT): pass
async def _run(command, *, timeout=LIMIT): pass
def _wait_running(job, seconds=LIMIT): pass
report = Report(timeout_count=LIMIT, timeouts=LIMIT, untimeout=LIMIT)
cell.wait(clocks=LIMIT)
def _grid(points, seconds=LIMIT, *, name): pass
manager.wait(job.job_id, time_limit(LIMIT))
manager.wait(job.job_id)
subprocess.run(command, **options)
""",
    )
    assert rows(run(published, 1)) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]


def test_limits_through_constants_and_clocks(published: Path) -> None:
    """Follow annotated constants, signs and elapsed time, also in a file with a quoted name."""
    path = write(
        published,
        """PATIENCE: float = LIMIT
first, second = LIMIT, LIMIT
thread.join(PATIENCE)
thread.join(second)
thread.join(-LIMIT)
assert time.monotonic() - started < LIMIT
assert ended - started < LIMIT
factory()(timeout=LIMIT)
""",
    )
    assert rows(run(published, 1)) == [1, 5, 6, 8]
    git(published, "commit", "-qm", "old limits")
    git(published, "rm", "-q", "-f", path.name)
    write(published, "thread.join(LIMIT)\n", 'test_"quoted".py')
    assert run(published, 1).startswith('test_"quoted".py:1: ')


PROGRAMS = r'''CHILD = """\
import threading
threading.Event().wait(LIMIT)
"""
run("import threading; threading.Event().wait(LIMIT)")
run(r"import re; print('\n'); worker.join(LIMIT)")
run(
    "import threading\n"
    "event = threading.Event()\n"
    "print('éé', event.wait("
    "LIMIT"
    "))\n"
    "event.set()\n"
)
run(f"""
    names = {", ".join(f"{name}" for name in names)!r:>{width}}
    worker.join(LIMIT)
    worker.join({time_limit(LIMIT)})
""")
run(textwrap.dedent("""
    event.wait(\
LIMIT)
"""))
run(
    "import subprocess\n"
    "subprocess.run(['python', '-c', "
    "'event.wait(LIMIT); '\n"
    " 'event.wait(LIMIT)'])\n"
)
run("import threading\r"
    "worker.join(LIMIT)\r\n"
    "event.wait(LIMIT)")
run(f"{setup}; "
    f"{ready}\nworker.join(LIMIT)")
'''


def test_programs_in_strings(published: Path) -> None:
    """Find a limit on its own line, however the string that holds the program is written."""
    write(published, PROGRAMS)
    report = run(published, 1)
    assert rows(report) == [3, 5, 6, 11, 17, 22, 27, 28, 31, 32, 34]
    assert "11 unscaled limits, 0 explained expiries, 0 programs not read" in report


def test_a_changed_line_beside_an_old_limit_of_a_program(published: Path) -> None:
    """Refuse only the changed line, although one line of the program spans several of the file."""
    path = write(published, PROGRAMS)
    git(published, "commit", "-qm", "old limits")
    source = path.read_text(encoding="utf-8")
    for old, new in (
        ("print('éé', event", "print('éé',  event"),
        ("['python', '-c', ", "['python',  '-c', "),
        ("    event.wait(\\", "    event.wait( \\"),
        ('    "))\\n"', '    " ))\\n"'),
    ):
        assert source.count(old) == 1
        source = source.replace(old, new)
    path.write_text(source, encoding="utf-8")
    assert rows(run(published, 0)) == []
    path.write_text(source.replace("wait(30)'])", "wait(31)'])"), encoding="utf-8")
    assert rows(run(published, 1)) == [28]


def test_a_program_that_cannot_be_read_is_named(published: Path) -> None:
    """Name a changed string with an import that is no program, or that cannot be traced."""
    unread = "a program in this string could not be read"
    path = write(
        published,
        r'''run("""
import {module}
worker.join(LIMIT)
""".format(module=module))
run(f"import threading; {label=}; worker.join(LIMIT)")
run("from {package}.core import check; check(".format(package=package))
run("import json; print('\ud800')")
run("import subprocess; subprocess.run(['python', '-c', 'from json import loads; loads('])")
run("Import json (see above")
run("import {module}".format(module=module))
run(f"print({label=})")
''',
    )
    report = run(published, 0)
    assert rows(report, unread) == [1, 5, 6, 7, 8]
    assert "0 unscaled limits, 0 explained expiries, 5 programs not read" in report
    git(published, "commit", "-qm", "old programs")
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert "0 programs not read" in run(published, 0)


def test_explanations_in_and_beside_a_program(published: Path) -> None:
    """Accept a reason in the program or after its string, but none for another limit there."""
    write(
        published,
        '''CHILD = """
event.wait(LIMIT)  # expires: nobody sets the event
"""
run("event.wait(LIMIT)")  # expires: nobody sets the event
run("event.wait(LIMIT)  # expires: nobody sets the event", timeout=LIMIT)
''',
    )
    report = run(published, 1)
    assert rows(report) == [5]
    assert "1 unscaled limits, 2 explained expiries" in report


def test_a_limit_is_followed_to_the_place_that_sets_it(published: Path) -> None:
    """A limit in a variable of the function or behind a condition is a limit as well."""
    write(
        published,
        """limit = LIMIT
def test_job(slow):
    seconds = LIMIT if slow else LIMIT
    subprocess.run(cmd, timeout=seconds)
    allowed: float = LIMIT
    async def inner():
        event.wait(allowed)
    event.wait(time_limit(LIMIT) if slow else LIMIT)
    scaled = time_limit(LIMIT if slow else LIMIT)
    subprocess.run(cmd, timeout=scaled)
def wait_for_job(limit):
    event.wait(limit)
def test_other():
    event.wait(seconds)
    event.wait(limit)
hidden = LIMIT
def wait_for_peer(hidden):
    event.wait(hidden)
""",
    )
    report = run(published, 1)
    assert rows(report) == [1, 3, 5, 8]
    assert "4 unscaled limits, 0 explained expiries" in report


needs_typescript = pytest.mark.skipif(
    not (TOOL.parents[1] / "studio/frontend/node_modules/typescript/lib/typescript.js").is_file(),
    reason="Page tests require the locked TypeScript installation in studio/frontend",
)


@needs_typescript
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


@needs_typescript
def test_page_hooks(published: Path) -> None:
    """Read the limit of a hook, which stands after its function or in the options of the runner."""
    page = published / "job.test.ts"
    page.write_text(
        """beforeAll(async () => { await start(); }, 65_000);
afterAll(async () => {
  await stop();
}, 5_000);
beforeEach(reset, 1_000);
test.afterEach(reset, 1_000);
vi.setConfig({ hookTimeout: 10_000 });
beforeAll(start, hostTime(65_000));
afterEach(reset);
hereafterAll(names, 3);
beforeAllOf(names, 3);
""",
        encoding="utf-8",
    )
    git(published, "add", ".")
    report = run(published, 1)
    assert re.findall(r"^job\.test\.ts:(\d+): use hostTime", report, re.M) == [
        "1",
        "4",
        "5",
        "6",
        "7",
    ]
