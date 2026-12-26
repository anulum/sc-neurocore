# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — GOTM filesystem watcher

"""Filesystem watcher for automatic GOTM content ingestion.

Monitors a directory tree for new or modified files, indexes each of them and
keeps the chunks for a reader, for example a :class:`GOTMBrain`.

Two backends are supported:
    1. **watchdog** (preferred): native file events, low latency.
    2. **Polling fallback**: a walk over the tree at a configurable
       interval.  Used where ``watchdog`` is not installed or the system
       refuses native events, and on request for NTFS/CIFS mounts where
       they may not work reliably.

Both see the files that :func:`~.content_indexer.index_gotm_repo` reads. A
change that comes too early after the last reading of its file, or while the
reader is behind, is indexed later. Behind a symbolic link to a file only the walk
sees a change, because native events name the file that was changed.

Thread-safe: the watcher runs in a background daemon thread and
pushes chunks to the reader via a ``queue.Queue``.
"""

from __future__ import annotations

import logging
import math
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any

from .content_indexer import _EXTENSION_WEIGHTS, ContentChunk, _should_skip_dir, index_file

logger = logging.getLogger(__name__)

# Try importing watchdog for native FS events
try:
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    HAS_WATCHDOG = True
except ImportError:
    HAS_WATCHDOG = False

#: How long a delivery waits for the reader before it looks whether the watcher is stopped.
_DELIVERY_WAIT_S = 0.2


class GOTMWatcher:
    """Watch the GOTM collection for new/modified files.

    Parameters
    ----------
    watch_path : str | Path
        Root directory to monitor.
    repo_name : str, default="GOTM"
        Repository name for content chunks.
    debounce_s : float, default=5.0
        Minimum seconds between re-processing the same file. A change within
        that time is indexed when it is over.
    poll_interval_s : float, default=10.0
        Polling interval when using the fallback backend.
    use_polling : bool | None, default=None
        Force polling mode.  ``None`` = auto-detect (use watchdog if
        available, poll otherwise).

    Raises
    ------
    FileNotFoundError
        ``watch_path`` is no directory.
    ValueError
        ``debounce_s`` is negative, ``poll_interval_s`` is not above zero, or one
        of them is not finite.
    """

    def __init__(
        self,
        watch_path: str | Path,
        repo_name: str = "GOTM",
        debounce_s: float = 5.0,
        poll_interval_s: float = 10.0,
        use_polling: bool | None = None,
    ) -> None:
        self.watch_path = Path(watch_path)
        if not self.watch_path.is_dir():
            raise FileNotFoundError(f"Watch path not found: {self.watch_path}")
        if not (math.isfinite(debounce_s) and debounce_s >= 0):
            raise ValueError(f"debounce_s must be finite and >= 0, got {debounce_s}")
        if not (math.isfinite(poll_interval_s) and poll_interval_s > 0):
            raise ValueError(f"poll_interval_s must be finite and > 0, got {poll_interval_s}")

        self.repo_name = repo_name
        self.debounce_s = debounce_s
        self.poll_interval_s = poll_interval_s

        # Native events name files below the real path, so the walk and the index use it too
        self._root = self.watch_path.resolve()

        # Decide backend
        if use_polling is False and not HAS_WATCHDOG:
            logger.error("watchdog not installed, falling back to polling")
        self._native = not use_polling and HAS_WATCHDOG
        self._use_polling = not self._native
        self._observer: Any = None

        # Queue for discovered chunks
        self._chunk_queue: queue.Queue[ContentChunk] = queue.Queue(maxsize=1000)

        # Changed files: path → earliest time to index it; path → time of the last indexing
        self._due: dict[str, float] = {}
        self._last_seen: dict[str, float] = {}
        self._lock = threading.Lock()

        # What the last walk of the polling backend found: path → (mtime, ctime, size)
        self._tree: dict[str, tuple[int, int, int]] = {}

        # Thread state
        self._stop_event = threading.Event()
        self._work = threading.Event()
        self._thread: threading.Thread | None = None

        logger.info(
            "GOTMWatcher: path=%s, backend=%s, debounce=%.1fs",
            self.watch_path,
            self._backend,
            self.debounce_s,
        )

    @property
    def _backend(self) -> str:
        """Name of the backend in use."""
        return "polling" if self._use_polling else "watchdog"

    def start(self) -> None:
        """Start the watcher in a background daemon thread.

        Every change after this returns is seen. The polling backend walks the
        tree once before that, to know which files are old.
        """
        if self._thread is not None and self._thread.is_alive():
            logger.warning("Watcher already running")
            return

        # Its own event: a thread that outlived the wait of stop() still sees that it is stopped
        self._stop_event = threading.Event()
        self._use_polling = not self._native
        if self._native:
            self._start_observer()
        if self._use_polling:
            self._tree = self._walk()
        self._thread = threading.Thread(
            target=self._run, args=(self._stop_event,), name="gotm-watcher", daemon=True
        )
        self._thread.start()
        logger.info("GOTMWatcher started")

    def stop(self) -> None:
        """Stop the watcher gracefully."""
        self._stop_event.set()
        self._work.set()
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=5.0)
            self._observer = None
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None
        logger.info("GOTMWatcher stopped")

    def get_chunks(self, max_items: int = 50) -> list[ContentChunk]:
        """Drain the chunk queue (non-blocking).

        Parameters
        ----------
        max_items : int, default=50
            Maximum chunks to return per call.

        Returns
        -------
        list[ContentChunk]
            Newly indexed chunks since last call.
        """
        chunks: list[ContentChunk] = []
        for _ in range(max_items):
            try:
                chunks.append(self._chunk_queue.get_nowait())
            except queue.Empty:
                break
        return chunks

    @property
    def is_running(self) -> bool:
        """Whether the watcher thread is active."""
        return self._thread is not None and self._thread.is_alive()

    def _start_observer(self) -> None:
        """Subscribe to native file events, or choose polling where the system refuses them."""
        watcher = self

        class _Handler(FileSystemEventHandler):
            def on_created(self, event: Any) -> None:
                watcher._note(os.fsdecode(event.src_path))

            def on_modified(self, event: Any) -> None:
                watcher._note(os.fsdecode(event.src_path))

            def on_moved(self, event: Any) -> None:
                watcher._note(os.fsdecode(event.dest_path))

        observer = Observer()
        try:
            observer.schedule(_Handler(), str(self._root), recursive=True)
            observer.start()
        except OSError as exc:
            logger.warning("No native file events, falling back to polling: %s", exc.strerror)
            observer.stop()
            self._use_polling = True
        else:
            self._observer = observer

    def _note(self, file_path: str) -> None:
        """Remember a changed file until its debounce time is over."""
        path = Path(file_path)
        if path.suffix.lower() not in _EXTENSION_WEIGHTS:
            return
        if any(map(_should_skip_dir, path.relative_to(self._root).parts[:-1])):
            return
        with self._lock:
            last = self._last_seen.get(file_path)
            due = 0.0 if last is None else last + self.debounce_s
            if file_path not in self._due:
                self._due[file_path] = due
                logger.debug("Noted a change of %s", file_path)
        self._work.set()

    def _take_due(self) -> list[str]:
        """Take the files whose debounce time is over off the list."""
        now = time.monotonic()
        with self._lock:
            ready = [path for path, due in self._due.items() if due <= now]
            for path in ready:
                del self._due[path]
            self._last_seen = {
                path: last for path, last in self._last_seen.items() if now - last < self.debounce_s
            }
            # Before the reading: a change during it is a change after it
            self._last_seen.update(dict.fromkeys(ready, now))
        return ready

    def _process_file(self, file_path: Path, stopped: threading.Event) -> None:
        """Index a single file and enqueue its chunks."""
        if stopped.is_set():
            self._note(str(file_path))
            return
        if not file_path.is_file():
            return

        try:
            chunks = index_file(file_path, self.repo_name, self._root)
        except Exception as exc:
            logger.warning("Error indexing %s: %s", file_path, exc)
            return
        if chunks:
            logger.debug("Indexed %d chunks from %s", len(chunks), file_path)
        for chunk in chunks:
            if not self._deliver(chunk, stopped):
                # Stopped in between: the next start indexes the whole file
                self._note(str(file_path))
                return

    def _deliver(self, chunk: ContentChunk, stopped: threading.Event) -> bool:
        """Enqueue a chunk, waiting for the reader; ``False`` when the watcher is stopped."""
        told = False
        while not stopped.is_set():
            try:
                self._chunk_queue.put(chunk, timeout=_DELIVERY_WAIT_S)
                return True
            except queue.Full:
                if not told:
                    logger.warning("Chunk queue full, waiting for the reader")
                told = True
        return False

    def _run(self, stopped: threading.Event) -> None:
        """Index the changed files as they fall due, until the watcher is stopped."""
        next_walk = time.monotonic() + self.poll_interval_s
        while True:
            self._work.clear()
            if stopped.is_set():
                return
            if self._use_polling and time.monotonic() >= next_walk:
                self._note_changes()
                next_walk = time.monotonic() + self.poll_interval_s
            for path in self._take_due():
                self._process_file(Path(path), stopped)
            self._work.wait(self._pause(next_walk))

    def _pause(self, next_walk: float) -> float | None:
        """Return the seconds until the next known work, ``None`` when there is none."""
        with self._lock:
            times = list(self._due.values())
        if self._use_polling:
            times.append(next_walk)
        return max(0.0, min(times) - time.monotonic()) if times else None

    def _walk(self) -> dict[str, tuple[int, int, int]]:
        """Return the times of change and the size of every file that can be indexed.

        A file that another one replaces with its date and size differs in the time
        that the system itself keeps.
        """
        tree: dict[str, tuple[int, int, int]] = {}
        for dirpath, dirnames, filenames in os.walk(self._root):
            dirnames[:] = [name for name in dirnames if not _should_skip_dir(name)]
            for fname in filenames:
                if os.path.splitext(fname)[1].lower() not in _EXTENSION_WEIGHTS:
                    continue
                fpath = os.path.join(dirpath, fname)
                try:
                    info = os.stat(fpath)
                except OSError:
                    continue
                tree[fpath] = (info.st_mtime_ns, info.st_ctime_ns, info.st_size)
        return tree

    def _note_changes(self) -> None:
        """Compare the tree with the walk before and note every other or new file."""
        before, self._tree = self._tree, self._walk()
        for path, mark in self._tree.items():
            if before.get(path) != mark:
                self._note(path)

    def __repr__(self) -> str:
        """Return the watched path, the backend and whether the watcher runs."""
        status = "running" if self.is_running else "stopped"
        return f"GOTMWatcher(path={self.watch_path}, backend={self._backend}, status={status})"


__all__ = ["GOTMWatcher", "HAS_WATCHDOG"]
