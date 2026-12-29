# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Worker processes that end while the launcher observes them

"""A process that ends while its tree is observed is never tracked under a stale number.

Each case runs the real tree code on real processes in a harness interpreter. An audit hook
there only observes the interpreter's own ``open`` and ``os.listdir`` events: when the tree is
about to read one named process file, the chosen process is killed and reaped before the read.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
from tools.host_limits import time_limit

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="process trees need Linux /proc")

_REPOSITORY = Path(__file__).resolve().parents[1]

_HARNESS = """
import json, os, signal, sys, time
from sc_neurocore.studio.platform.storage_worker_tree import become_child_subreaper
from tests.studio_storage_tree_support import finish, leader, reported, tree_for

ends, at = sys.argv[1:3]
become_child_subreaper()
child = leader(
    "signal.signal(signal.SIGCHLD, signal.SIG_IGN)\\n"  # the leader's ended children are reaped
    "pids = []\\n"
    f"for _ in range({2 if ends == 'sibling' else 1}):\\n"
    "    pids.append(os.fork())\\n"
    "    if pids[-1] == 0:\\n"
    "        time.sleep(60); os._exit(0)\\n"
    "print(json.dumps(pids), flush=True)\\n"
    "time.sleep(60)\\n"
)
pids = reported(child)
tree = tree_for(child)
moments = {
    "tasks": [f"/proc/{child.pid}/task"],
    "children": [f"/proc/{child.pid}/task/{child.pid}/children"],
    "stat": [f"/proc/{pid}/stat" for pid in pids],
}[at]
ended = []


def end_process(event, arguments):
    if ended or event not in ("open", "os.listdir") or arguments[0] not in moments:
        return
    read = pids[moments.index(arguments[0])] if at == "stat" else pids[0]
    victim = {"leader": child.pid, "itself": read, "sibling": sum(pids) - read}[ends]
    ended.append(victim)
    os.kill(victim, signal.SIGKILL)
    if victim == child.pid:
        child.wait()
    while os.path.exists(f"/proc/{victim}"):
        time.sleep(0.005)


descriptors = len(os.listdir("/proc/self/fd"))
sys.addaudithook(end_process)
tree.observe()
owned = [pid for pid in pids if tree.owns(pid)]
leaked = len(os.listdir("/proc/self/fd")) - descriptors - len(owned)
live = sorted(member.pid for member in tree.live())
expected = sorted({child.pid, *owned} - set(ended))
finish(child, tree)
for pid in set(pids) - set(owned) - set(ended):
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
print(json.dumps({"ended": len(ended), "owned": len(owned), "stale": ended[0] in owned,
                  "leaked": leaked, "live": live == expected}))
"""


@pytest.mark.parametrize(
    ("ends", "at", "owned"),
    [
        pytest.param("leader", "tasks", 0, id="leader-before-its-threads-are-listed"),
        pytest.param("leader", "children", 0, id="leader-before-its-children-are-read"),
        pytest.param("sibling", "stat", 1, id="child-before-its-descriptor-is-opened"),
        pytest.param("itself", "stat", 0, id="child-before-its-parent-is-confirmed"),
        pytest.param("leader", "stat", 0, id="leader-before-its-child-is-confirmed"),
    ],
)
def test_a_process_that_ends_while_observed_is_not_tracked(ends: str, at: str, owned: int) -> None:
    """Only a process confirmed as a live leader's child joins the tree, and no descriptor stays."""
    result = subprocess.run(
        [sys.executable, "-c", _HARNESS, ends, at],
        cwd=_REPOSITORY,
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "ended": 1,
        "owned": owned,
        "stale": False,
        "leaked": 0,
        "live": True,
    }
