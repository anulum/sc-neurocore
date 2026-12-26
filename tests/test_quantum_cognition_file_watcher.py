# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — watcher of a content collection
"""Hold the file watcher to seeing every change, with native events and with polling.

The files are real and each test waits for the chunks of a change, never for a
number of seconds. That something is not reported is asked of a second file,
changed later, whose chunks are awaited.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.quantum_cognition.content_indexer import ContentChunk, index_gotm_repo
from sc_neurocore.quantum_cognition.fs_watcher import HAS_WATCHDOG, GOTMWatcher
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[1]
_NATIVE = pytest.param(
    False,
    id="native",
    marks=pytest.mark.skipif(not HAS_WATCHDOG, reason="watchdog is not installed"),
)
_BOTH = pytest.mark.parametrize("polling", [_NATIVE, pytest.param(True, id="polling")])

Watching = Callable[..., GOTMWatcher]


@pytest.fixture
def watching(tmp_path: Path) -> Iterator[Watching]:
    """Start watchers of the test's folder and stop them at the end."""
    started: list[GOTMWatcher] = []

    def start(polling: bool, debounce_s: float = 0.0) -> GOTMWatcher:
        watcher = GOTMWatcher(
            tmp_path, "pages", debounce_s=debounce_s, poll_interval_s=0.05, use_polling=polling
        )
        started.append(watcher)
        watcher.start()
        return watcher

    yield start
    for watcher in started:
        watcher.stop()


def _read_until(
    watcher: GOTMWatcher, enough: Callable[[list[ContentChunk]], bool]
) -> list[ContentChunk]:
    """Collect chunks until they are enough; fail when the time of the host is over."""
    limit = time.monotonic() + time_limit(20)
    chunks: list[ContentChunk] = []
    while not enough(chunks):
        assert time.monotonic() < limit, [(c.file_path, c.summary) for c in chunks]
        chunks += watcher.get_chunks()
        time.sleep(0.01)
    return chunks


def _wait_for(condition: Callable[[], bool]) -> None:
    """Return when the condition holds; fail when the time of the host is over."""
    limit = time.monotonic() + time_limit(20)
    while not condition():
        assert time.monotonic() < limit
        time.sleep(0.01)


def _has(text: str) -> Callable[[list[ContentChunk]], bool]:
    """Return the condition that a chunk with exactly this text has come."""
    return lambda chunks: any(chunk.text == text for chunk in chunks)


@_BOTH
def test_a_new_and_a_changed_file_are_indexed(
    polling: bool, watching: Watching, tmp_path: Path
) -> None:
    """What lay there before is not reported; what comes or changes later is."""
    old, changed = tmp_path / "old.md", tmp_path / "changed.md"
    old.write_text("lay there", encoding="utf-8")
    changed.write_text("first text", encoding="utf-8")
    watcher = watching(polling)
    changed.write_text("second text, longer", encoding="utf-8")
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "new.md").write_text("new page", encoding="utf-8")
    chunks = _read_until(watcher, lambda c: _has("second text, longer")(c) and _has("new page")(c))
    new = next(chunk for chunk in chunks if chunk.text == "new page")
    assert (new.repo_name, new.content_type) == ("pages", "markdown")
    assert new.file_path == os.path.join("folder", "new.md")
    assert "old.md" not in {chunk.file_path for chunk in chunks}


@_BOTH
def test_a_change_within_the_debounce_time_is_indexed_after_it(
    polling: bool, watching: Watching, tmp_path: Path
) -> None:
    """The second version comes, and not before the time between two readings."""
    page = tmp_path / "page.md"
    watcher = watching(polling, debounce_s=1.0)
    begun = time.monotonic()
    page.write_text("first text", encoding="utf-8")
    _read_until(watcher, _has("first text"))
    page.write_text("second text, longer", encoding="utf-8")
    _read_until(watcher, _has("second text, longer"))
    assert time.monotonic() - begun >= 1.0  # expires: the time between two readings


@_BOTH
def test_a_long_debounce_time_does_not_hold_the_first_version(
    polling: bool, watching: Watching, tmp_path: Path
) -> None:
    """The first reading waits for nothing, also on a host that has just been started."""
    watcher = watching(polling, debounce_s=1e9)
    (tmp_path / "page.tmp").write_text("first text", encoding="utf-8")
    os.replace(tmp_path / "page.tmp", tmp_path / "page.md")
    _read_until(watcher, _has("first text"))


@_BOTH
def test_a_file_moved_into_place_is_indexed(
    polling: bool, watching: Watching, tmp_path: Path
) -> None:
    """Editors write beside the file and rename; a file with an older date counts as well."""
    page, aside = tmp_path / "page.md", tmp_path / "page.tmp"
    page.write_text("first text", encoding="utf-8")
    watcher = watching(polling)
    aside.write_text("moved text", encoding="utf-8")
    os.utime(aside, (1_000_000_000, 1_000_000_000))
    os.replace(aside, page)
    _read_until(watcher, _has("moved text"))
    aside.write_text("other text", encoding="utf-8")  # the same length and the same date
    os.utime(aside, (1_000_000_000, 1_000_000_000))
    os.replace(aside, page)
    _read_until(watcher, _has("other text"))


@_BOTH
def test_the_watcher_and_the_index_see_the_same_files(
    polling: bool, watching: Watching, tmp_path: Path
) -> None:
    """Hidden, build and package folders and foreign or empty files are left out by both."""
    names = (".hidden", "node_modules", "build", "__pycache__", "x.egg-info", "pages")
    for name in names:
        (tmp_path / name).mkdir()
    watcher = watching(polling)
    for name in names:
        (tmp_path / name / "page.md").write_text(f"page in {name}", encoding="utf-8")
    (tmp_path / "picture.png").write_bytes(b"picture")
    (tmp_path / "folder.md").mkdir()
    (tmp_path / "empty.md").touch()
    (tmp_path / "last.md").write_text("last page", encoding="utf-8")
    chunks = _read_until(watcher, lambda c: _has("last page")(c) and _has("page in pages")(c))
    (tmp_path / "after.md").write_text("page after them", encoding="utf-8")
    chunks += _read_until(watcher, _has("page after them"))
    seen = {chunk.file_path for chunk in chunks}
    assert seen == {chunk.file_path for chunk in index_gotm_repo(tmp_path)}
    assert seen == {os.path.join("pages", "page.md"), "last.md", "after.md"}


@_BOTH
def test_a_folder_behind_a_link_is_watched(polling: bool, tmp_path: Path) -> None:
    """The paths of the chunks start at the folder, whichever way leads to it."""
    folder, link = tmp_path / "folder", tmp_path / "link"
    folder.mkdir()
    link.symlink_to(folder, target_is_directory=True)
    watcher = GOTMWatcher(link, debounce_s=0.0, poll_interval_s=0.05, use_polling=polling)
    watcher.start()
    try:
        (folder / "page.md").write_text("page", encoding="utf-8")
        assert {chunk.file_path for chunk in _read_until(watcher, _has("page"))} == {"page.md"}
    finally:
        watcher.stop()


def test_polling_passes_over_a_link_to_nothing(watching: Watching, tmp_path: Path) -> None:
    """A dangling link is no file; it is indexed when its target appears."""
    (tmp_path / "link.md").symlink_to(tmp_path / "target.txt")
    watcher = watching(True)
    (tmp_path / "page.md").write_text("page", encoding="utf-8")
    _read_until(watcher, _has("page"))
    (tmp_path / "target.txt").write_text("the target", encoding="utf-8")
    _read_until(watcher, _has("the target"))


def test_a_file_that_is_gone_when_its_time_comes_is_passed_over(
    watching: Watching, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A file changed and then deleted within the debounce time leaves the watcher running."""
    page = tmp_path / "page.md"
    watcher = watching(True, debounce_s=1.0)
    page.write_text("first text", encoding="utf-8")
    _read_until(watcher, _has("first text"))
    caplog.set_level(logging.DEBUG)
    page.write_text("second text, longer", encoding="utf-8")
    _wait_for(lambda: f"Noted a change of {page}" in caplog.text)
    page.unlink()
    time.sleep(1.0)  # its time is over now, whenever it was read first
    (tmp_path / "last.md").write_text("last page", encoding="utf-8")
    _read_until(watcher, _has("last page"))


@_BOTH
def test_a_slow_reader_loses_nothing(
    polling: bool, watching: Watching, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """More chunks than the queue holds wait for the reader, also over a stop and a start."""
    texts = [f"The description of function number {number}." for number in range(1100)]
    source = "\n\n".join(f'"""{text}"""' for text in texts)
    caplog.set_level(logging.WARNING)
    watcher = watching(polling)
    (tmp_path / "module.py").write_text(source, encoding="utf-8")
    _wait_for(lambda: "Chunk queue full, waiting for the reader" in caplog.text)
    time.sleep(0.5)  # longer than one wait for the reader: it is told once
    assert caplog.text.count("Chunk queue full") == 1

    watcher.stop()
    assert not watcher.is_running
    assert len(watcher.get_chunks(max_items=2000)) == 1000
    watcher.start()
    read = _read_until(watcher, lambda c: {chunk.text for chunk in c} >= set(texts))
    assert {chunk.file_path for chunk in read} == {"module.py"}


def test_a_stop_among_many_files_leaves_the_rest_for_the_next_start(
    watching: Watching, tmp_path: Path
) -> None:
    """One thread reads after the next start, and every file comes."""
    watcher = watching(True)
    names = {os.path.join("pages", f"page{number}.md") for number in range(1200)}
    (tmp_path / ".pages").mkdir()
    for name in names:
        (tmp_path / f".{name}").write_text(f"The text of {name}.", encoding="utf-8")
    (tmp_path / ".pages").rename(tmp_path / "pages")
    chunks = _read_until(watcher, bool)  # the queue holds fewer than there are files
    watcher.stop()
    assert not watcher.is_running
    watcher.start()
    chunks += _read_until(watcher, lambda c: {one.file_path for one in (*chunks, *c)} == names)
    assert [thread.name for thread in threading.enumerate()].count("gotm-watcher") == 1
    assert len(chunks) == len(names)


def test_starting_twice_and_stopping_twice(
    watching: Watching, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The second start is told and changes nothing; a stop without a start is no fault."""
    watcher = watching(True)
    assert watcher.is_running
    assert repr(watcher) == f"GOTMWatcher(path={tmp_path}, backend=polling, status=running)"
    watcher.start()
    assert "Watcher already running" in caplog.text
    watcher.stop()
    watcher.stop()
    assert repr(watcher).endswith("status=stopped)")


@pytest.mark.parametrize(
    ("debounce_s", "poll_interval_s", "answer"),
    [
        (-1.0, 1.0, "debounce_s must be finite and >= 0, got -1.0"),
        (float("nan"), 1.0, "debounce_s must be finite and >= 0, got nan"),
        (0.0, 0.0, "poll_interval_s must be finite and > 0, got 0.0"),
        (0.0, float("inf"), "poll_interval_s must be finite and > 0, got inf"),
    ],
)
def test_times_that_cannot_be_kept_are_refused(
    debounce_s: float, poll_interval_s: float, answer: str, tmp_path: Path
) -> None:
    """The refusal comes at once and not from a thread that ended."""
    with pytest.raises(ValueError, match="must be finite") as refusal:
        GOTMWatcher(tmp_path, debounce_s=debounce_s, poll_interval_s=poll_interval_s)
    assert str(refusal.value) == answer


def test_a_path_that_is_no_folder_is_refused(tmp_path: Path) -> None:
    """A missing folder and a file are both named."""
    page = tmp_path / "page.md"
    for _ in range(2):
        with pytest.raises(FileNotFoundError, match="Watch path not found: .*page.md"):
            GOTMWatcher(page)
        page.write_text("a file", encoding="utf-8")


_WATCH_ONE_PAGE = """
import json, os, sys, time
from pathlib import Path
from sc_neurocore.quantum_cognition import fs_watcher

folder, seconds, case = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
told = []
fs_watcher.logger.addFilter(lambda record: told.append(record.getMessage()) or True)
watcher = fs_watcher.GOTMWatcher(folder, debounce_s=0.0, poll_interval_s=0.05, use_polling=False)
if case == "no descriptor left":
    import resource
    before = resource.getrlimit(resource.RLIMIT_NOFILE)
    free = os.open(os.devnull, os.O_RDONLY)
    os.close(free)
    resource.setrlimit(resource.RLIMIT_NOFILE, (free, before[1]))
watcher.start()
if case == "no descriptor left":
    resource.setrlimit(resource.RLIMIT_NOFILE, before)
(folder / "page.md").write_text("page")
limit, chunks = time.monotonic() + seconds, []
while not chunks and time.monotonic() < limit:
    chunks = watcher.get_chunks()
    time.sleep(0.01)
shown = repr(watcher)
watcher.stop()
print(json.dumps({"native": fs_watcher.HAS_WATCHDOG, "shown": shown, "told": told,
                  "texts": [chunk.text for chunk in chunks]}))
"""

_SHORT_OF_MEMORY = """
import json, os, resource, sys, threading, time
from pathlib import Path
from sc_neurocore.quantum_cognition import fs_watcher

folder, seconds = Path(sys.argv[1]), float(sys.argv[2])
failed = threading.Event()
def heard(record):
    if record.getMessage().startswith("Error indexing"):
        failed.set()
    return True
fs_watcher.logger.addFilter(heard)
(folder / "large.tmp").write_bytes(b"word " * 50_000)
aside, large = str(folder / "large.tmp"), str(folder / "large.md")
watcher = fs_watcher.GOTMWatcher(folder, debounce_s=0.0, poll_interval_s=0.05, use_polling=True)
watcher.start()
before = resource.getrlimit(resource.RLIMIT_AS)
pages = int(Path("/proc/self/statm").read_text().split()[0])
resource.setrlimit(resource.RLIMIT_AS, (pages * resource.getpagesize(), before[1]))
taken = []
try:
    while True:
        taken.append(bytearray(200_000))
except MemoryError:
    pass
os.rename(aside, large)
short = failed.wait(seconds)
resource.setrlimit(resource.RLIMIT_AS, before)
taken.clear()
(folder / "page.md").write_text("page")
limit, texts = time.monotonic() + seconds, []
while "page" not in texts and time.monotonic() < limit:
    texts += [chunk.text for chunk in watcher.get_chunks()]
    time.sleep(0.01)
watcher.stop()
print(json.dumps({"short": short, "texts": texts}))
"""


def _pages(tmp_path: Path) -> Path:
    """Make the folder that a child process watches."""
    folder = tmp_path / "pages"
    folder.mkdir()
    return folder


def _child(script: str, *arguments: str, **settings: str) -> dict[str, Any]:
    """Run a script in a fresh interpreter and return its last JSON line."""
    path = os.pathsep.join([str(_ROOT / "src"), os.environ.get("PYTHONPATH", "")])
    ended = subprocess.run(
        [sys.executable, "-c", script, *arguments],
        env={**os.environ, "PYTHONPATH": path, **settings},
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(120),
    )
    assert ended.returncode == 0, ended.stderr
    answer: dict[str, Any] = json.loads(ended.stdout.strip().splitlines()[-1])
    return answer


def test_without_the_package_the_watcher_polls_and_says_so(tmp_path: Path) -> None:
    """Asked for native events, an installation without them names what it does instead."""
    python = reduced_interpreter(tmp_path / "python", withheld=["watchdog"])
    arguments = (str(_pages(tmp_path)), str(time_limit(20)), "")
    seen = run_in_reduced_interpreter(python, _WATCH_ONE_PAGE, *arguments)
    assert seen["native"] is False
    assert "watchdog not installed, falling back to polling" in seen["told"]
    assert "backend=polling" in seen["shown"]
    assert seen["texts"] == ["page"]


@pytest.mark.skipif(not HAS_WATCHDOG, reason="watchdog is not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="the limit reaches the events of Linux")
def test_where_the_system_refuses_native_events_the_watcher_polls(tmp_path: Path) -> None:
    """A user has a limited number of event queues; past it the watcher still works."""
    arguments = (str(_pages(tmp_path)), str(time_limit(20)), "no descriptor left")
    seen = _child(_WATCH_ONE_PAGE, *arguments)
    assert seen["native"] is True
    refusals = [text for text in seen["told"] if text.startswith("No native file events")]
    assert len(refusals) == 1
    assert "backend=polling" in seen["shown"]
    assert seen["texts"] == ["page"]


@pytest.mark.skipif(not HAS_WATCHDOG, reason="watchdog is not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="other systems report a missing folder later")
def test_a_folder_that_is_away_at_the_start_is_polled_until_it_is_back(tmp_path: Path) -> None:
    """The refused events leave no thread behind, and the next start asks for them again."""
    folder = _pages(tmp_path)
    watcher = GOTMWatcher(folder, debounce_s=0.0, poll_interval_s=0.05, use_polling=False)
    folder.rmdir()
    before = set(threading.enumerate())
    watcher.start()
    try:
        added = [thread.name for thread in threading.enumerate() if thread not in before]
        assert added == ["gotm-watcher"]
        folder.mkdir()
        (folder / "page.md").write_text("page", encoding="utf-8")
        _read_until(watcher, _has("page"))
        assert "backend=polling" in repr(watcher)
        watcher.stop()
        watcher.start()
        assert "backend=watchdog" in repr(watcher)
    finally:
        watcher.stop()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux keeps to the limit of address space")
def test_a_file_that_does_not_fit_in_memory_leaves_the_watcher_running(tmp_path: Path) -> None:
    """The file is named, the thread goes on, and the next file is indexed."""
    arguments = (str(_pages(tmp_path)), str(time_limit(20)))
    seen = _child(_SHORT_OF_MEMORY, *arguments, MALLOC_ARENA_MAX="1")
    assert seen == {"short": True, "texts": ["page"]}
