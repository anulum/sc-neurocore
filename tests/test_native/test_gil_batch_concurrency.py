# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Owned-input batch execution and Python concurrency

"""Observe real Python progress while installed Rust batch kernels compute."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tests.engine_requirement import installed_engine_origins, require_engine
from tools.host_limits import time_limit

require_engine()

PROBE = r"""
import hashlib, importlib, json, pathlib, sys, threading, time
import numpy as np
import sc_neurocore_engine as engine
case, mode, expected_origins = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
for name, expected in expected_origins.items():
    module = importlib.import_module(name)
    path = pathlib.Path(module.__file__).resolve()
    assert str(path) == expected['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected['sha256']
engine.set_num_threads(4)

def digest(value):
    if isinstance(value, dict):
        return {k:digest(v) for k,v in sorted(value.items())}
    if isinstance(value, tuple):
        return [digest(v) for v in value]
    if isinstance(value, list) and value and isinstance(value[0], np.ndarray):
        return [digest(v) for v in value]
    array = np.asarray(value)
    return {'shape':list(array.shape),'dtype':str(array.dtype),
            'sha256':hashlib.sha256(array.tobytes()).hexdigest()}

mutable = None
reference = None
if case == 'constant':
    operation = lambda: engine.batch_lif_run(40_000_000, 0, 256, 3)
elif case == 'varying':
    mutable = np.full(20_000_000, 3, dtype=np.int16)
    operation = lambda: engine.batch_lif_run_varying(0, 256, mutable)
    if mode == 'snapshot':
        reference = digest(engine.batch_lif_run(len(mutable), 0, 256, 3))
        # Initialise the NumPy borrow API before arming the writer. Its first
        # call can release the GIL before the varying-input snapshot is taken.
        engine.batch_lif_run_varying(0, 256, mutable[:1])
elif case == 'encode':
    mutable = np.full(8192, .3, dtype=np.float64)
    operation = lambda: engine.batch_encode_numpy(mutable,length=262144,seed=91)
    if mode == 'snapshot': reference = digest(operation())
elif case == 'dense_batch':
    layer = engine.DenseLayer(128,256,8192,seed=11)
    mutable = np.full((512,128), .3, dtype=np.float64)
    operation = lambda: layer.forward_batch_numpy(mutable,seed=91)
    if mode == 'snapshot': reference = digest(operation())
elif case == 'runner':
    runner = engine.NetworkRunner()
    runner.add_population('HodgkinHuxley',64)
    operation = lambda: runner.run(10000)
elif case == 'simulate':
    mutable = np.full(2_000_000, 1., dtype=np.float64)
    operation = lambda: engine.py_batch_simulate('HodgkinHuxley',len(mutable),mutable)
    if mode == 'snapshot': reference = digest(operation())
else: raise AssertionError(case)
ready, go, stop = threading.Event(), threading.Event(), threading.Event()
ticks = []
mutation_times = []
receiver_refused = []
def heartbeat():
    ready.set()
    go.wait()
    if mode == 'snapshot' and not stop.is_set():
        mutable.fill(0)
        mutation_times.append(time.monotonic())
    if mode == 'receiver' and not stop.is_set():
        try:
            if case == 'runner': runner.add_population('Lapicque',1)
            else: layer.set_weights([[.5]*128 for _ in range(256)])
        except RuntimeError:
            receiver_refused.append(True)
    while not stop.is_set():
        ticks.append(time.monotonic())
        time.sleep(.001)
worker = threading.Thread(target=heartbeat)
worker.start(); ready.wait()
old_interval = sys.getswitchinterval()
sys.setswitchinterval(100.)
try:
    start = time.monotonic(); go.set()
    output = operation()
    finish = time.monotonic()
finally:
    stop.set(); go.set(); sys.setswitchinterval(old_interval); worker.join(10)
assert not worker.is_alive()
elapsed = finish-start
inside = [t-start for t in ticks if start+elapsed*.2 < t < finish-elapsed*.2]
points = [start] + [t for t in ticks if start <= t <= finish] + [finish]
max_gap = max(b-a for a,b in zip(points,points[1:]))
observed = digest(output)
print(json.dumps({'case':case,'mode':mode,'elapsed':elapsed,'interior_ticks':len(inside),
                 'max_gap':max_gap,'tick_offsets':inside,
                 'mutated':any(start < timestamp < finish for timestamp in mutation_times),
                 'snapshot_parity':None if reference is None else observed==reference,
                 'receiver_refused':bool(receiver_refused),
                 'result':observed,'origins':expected_origins}))
"""


def _observe(case: str, mode: str, tmp_path: Path) -> dict[str, object]:
    """Run the probe in an isolated interpreter and return what it observed."""
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [sys.executable, "-I", "-c", PROBE, case, mode, json.dumps(installed_engine_origins())],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=time_limit(300),
        check=False,
    )
    (tmp_path / "consumer.stdout").write_text(completed.stdout)
    (tmp_path / "consumer.stderr").write_text(completed.stderr)
    assert completed.returncode == 0, completed.stderr
    result: dict[str, object] = json.loads(completed.stdout)
    (tmp_path / "observation.json").write_text(json.dumps(result, indent=2))
    return result


@pytest.mark.parametrize("case", ["constant", "encode", "dense_batch", "runner", "simulate"])
def test_python_heartbeat_runs_during_rust_compute(case: str, tmp_path: Path) -> None:
    """Python makes repeated interior progress instead of waiting for a native batch to finish."""
    observation = _observe(case, "heartbeat", tmp_path)
    elapsed = float(str(observation["elapsed"]))
    assert elapsed >= 0.05, observation
    assert int(str(observation["interior_ticks"])) >= 3, observation
    assert float(str(observation["max_gap"])) < max(0.05, elapsed * 0.5), observation


@pytest.mark.parametrize("case", ["varying", "encode", "dense_batch", "simulate"])
def test_detached_compute_uses_an_owned_input_snapshot(case: str, tmp_path: Path) -> None:
    """The original buffer changes during the call and output matches the pre-detach snapshot."""
    observation = _observe(case, "snapshot", tmp_path)
    assert observation["mutated"] is True, observation
    assert observation["snapshot_parity"] is True, observation


@pytest.mark.parametrize("case", ["dense_batch", "runner"])
def test_receiver_borrows_remain_exclusive_during_detached_work(case: str, tmp_path: Path) -> None:
    """PyO3 rejects concurrent layer or runner mutation while native receiver borrows are active."""
    observation = _observe(case, "receiver", tmp_path)
    assert observation["receiver_refused"] is True, observation
