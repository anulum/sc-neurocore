# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed Granger and spectral causality contracts

"""The Granger causality and the directed spectral measures of the installed engine.

One test runs in an interpreter of its own, because it limits the memory of the process. It compares
the results with the formulas written out. The others compare them with the Python functions.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import installed_engine_origins, require_engine

engine = require_engine()


@pytest.mark.parametrize("operation", ["pairwise", "conditional", "spectral", "pdc", "dtf"])
@pytest.mark.parametrize("pool", ["cold", "warm"])
def test_causality_inputs_fit_branches_and_resource_recovery(operation: str, pool: str) -> None:
    """Every measure has its written-out value, refuses bad input and survives a lack of memory.

    Parameters
    ----------
    operation : str
        Pairwise, conditional or spectral Granger causality, partial directed coherence or directed
        transfer function.
    pool : str
        Whether the worker threads exist (``warm``) or not (``cold``) when memory runs out.
    """
    program = """
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Callable, cast
import numpy as np
from numpy.typing import NDArray
import sc_neurocore_engine as engine
import sc_neurocore_engine.sc_neurocore_engine as native
origins = cast(dict[str, dict[str, str]], json.loads(sys.argv[1]))
for module in (engine, native):
    path = Path(cast(str, module.__file__)).resolve()
    assert path.is_relative_to(Path(sys.prefix).resolve())
    assert str(path) == origins[module.__name__]['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == origins[module.__name__]['sha256']
operation, pool = sys.argv[2:]
names = {'pairwise': 'py_pairwise_granger_causality',
         'conditional': 'py_conditional_granger_causality',
         'spectral': 'py_spectral_granger_causality',
         'pdc': 'py_partial_directed_coherence', 'dtf': 'py_directed_transfer_function'}
function = cast(Callable[..., object], getattr(native, names[operation]))
rng = np.random.default_rng(42)
source = rng.integers(0, 2, 505, dtype=np.int32)
target = np.roll(source, 5) + rng.integers(0, 2, 505, dtype=np.int32)
condition = rng.integers(0, 3, 505, dtype=np.int32)
arrays = (source, target, condition)
for array in arrays:
    array.setflags(write=False)
snapshots = [array.tobytes() for array in arrays]
parallel = operation in ('spectral', 'pdc', 'dtf')
arguments: list[object] = [[source, target, condition], 5, 2, 7] if parallel else (
    [source, target, condition, 5, 2] if operation == 'conditional' else [source, target, 5, 2])
def refuse(args: list[object], kind: type[Exception], text: str) -> None:
    try:
        function(*args)
    except kind as caught:
        assert str(caught) == text
    else:
        raise AssertionError('invalid causality input accepted')
engine.set_num_threads(0)
if parallel:
    refuse([[], 5, 2, 7], ValueError, 'trains must contain at least one spike train')
    for index in range(3):
        bad = list(arrays)
        bad[index] = arrays[index][::2]
        refuse([bad, 5, 2, 7], ValueError, 'trains must be contiguous')
    refuse([list(arrays), 0, 2, 7], ValueError, 'bin_size must be a positive integer')
    refuse([list(arrays), 5, 0, 7], ValueError, 'order must be a positive integer')
    refuse([list(arrays), 5, 2, 0], ValueError, 'n_freqs must be a positive integer')
    for uneven in ([source, target[:-5], condition], [source[:-5], target, condition]):
        refuse([uneven, 5, 2, 7], ValueError, 'all trains must have the same number of bins')
    refuse([list(arrays), 5, 2, sys.maxsize], MemoryError, 'requested matrix is too large')
    refuse([list(arrays), 5, sys.maxsize, 7], MemoryError, 'requested matrix is too large')
    fallback = cast(tuple[NDArray[np.float64], int, int],
                    function([source[:3], target[:0]], 5, 2, 7))
    expected_fallback = np.zeros((2, 2, 7))
    if operation != 'spectral':
        expected_fallback[0, 0] = expected_fallback[1, 1] = 1.
    np.testing.assert_array_equal(fallback[0].reshape(2, 2, 7), expected_fallback)
else:
    n_inputs = 3 if operation == 'conditional' else 2
    for index, name in enumerate(('source', 'target', 'condition')[:n_inputs]):
        bad = list(arguments)
        bad[index] = arrays[index][::2]
        refuse(bad, ValueError, f'{name} must be contiguous')
    refuse([*arrays[:n_inputs], 0, 2], ValueError, 'bin_size must be a positive integer')
    refuse([*arrays[:n_inputs], 5, 0], ValueError, 'order must be a positive integer')
    assert function(*arrays[:n_inputs], 5, sys.maxsize) == 0.0
    assert function(*[array[:3] for array in arrays[:n_inputs]], 5, 2) == 0.0
engine.set_num_threads(0)
if pool == 'warm':
    engine.set_num_threads(1)
pressure = sys.platform == 'linux'
error: MemoryError | None = None
if pressure:
    import resource
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    virtual = int(next(line.split()[1]
                       for line in Path('/proc/self/status').read_text().splitlines()
                       if line.startswith('VmSize:'))) * 1024
    previous = resource.getrlimit(resource.RLIMIT_AS)
    limit = virtual + 1024**2
    assert previous[1] == resource.RLIM_INFINITY or limit <= previous[1]
    resource.setrlimit(resource.RLIMIT_AS, (limit, previous[1]))
    try:
        if parallel and pool == 'cold':
            refuse([list(arrays), 5, 2, 1], MemoryError,
                   'parallel execution resources cannot be allocated')
        function(*arguments)
    except MemoryError as caught:
        error = caught
    finally:
        resource.setrlimit(resource.RLIMIT_AS, previous)
    assert (error is not None) == (parallel and pool == 'cold')
    if error is not None:
        assert str(error) == 'parallel execution resources cannot be allocated'
    if pool == 'cold':
        engine.set_num_threads(1)
actual = function(*arguments)
binned = np.array([array.reshape(101, 5).sum(axis=1) for array in arrays], dtype=np.float64)
def fit(channels: list[int], targets: list[int]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Counts without their mean; a row holds 1 and the two bins before of every channel.
    centred = binned - binned.mean(axis=1, keepdims=True)
    design = np.array([[1.0] + [centred[ch, time-lag] for lag in (1, 2) for ch in channels]
                       for time in range(2, 101)])
    response = centred[targets, 2:].T
    weights = np.linalg.lstsq(design, response, rcond=None)[0]
    residual = response - design @ weights
    return weights[1:], residual.T @ residual
def spectrum(channels: list[int], cycles: float) -> tuple[NDArray[np.complex128], ...]:
    # A(f) = 1 - sum_k A_k exp(-2 pi i f k), its inverse H(f) and the covariance of the noise.
    weights, errors = fit(channels, channels)
    size = len(channels)
    matrix = np.eye(size, dtype=np.complex128)
    for lag in (1, 2):
        matrix -= weights[(lag-1)*size:lag*size].T * np.exp(-2j * np.pi * cycles * lag)
    return matrix, np.linalg.inv(matrix), errors / 99
if parallel:
    expected = np.zeros((3, 3, 7))
    for index, cycles in enumerate(np.linspace(0.0, 0.5, 7)):
        matrix, transfer, _ = spectrum([0, 1, 2], cycles)
        if operation == 'pdc':
            expected[:, :, index] = np.abs(matrix) / np.linalg.norm(matrix, axis=0)
        elif operation == 'dtf':
            expected[:, :, index] = np.abs(transfer) / np.linalg.norm(
                transfer, axis=1)[:, None]
        else:
            for i in range(3):
                for j in range(3):
                    if i != j:
                        _, h, noise = spectrum([i, j], cycles)
                        power = (h @ noise @ h.conj().T)[0, 0].real
                        free = (noise[1, 1] - noise[0, 1]**2 / noise[0, 0]).real
                        expected[i, j, index] = math.log(
                            power / (power - free * abs(h[0, 1])**2))
    values, d, n_freqs = cast(tuple[NDArray[np.float64], int, int], actual)
    assert values.dtype == np.float64 and values.shape == (63,) and (d, n_freqs) == (3, 7)
    np.testing.assert_allclose(values.reshape(3, 3, 7), expected, rtol=1e-8, atol=1e-10)
    # Four more steps do not fill another bin.
    longer = [source, np.concatenate((target, [0, 1, 0, 1])).astype(np.int32), condition]
    extended = cast(tuple[NDArray[np.float64], int, int], function(longer, 5, 2, 7))
    np.testing.assert_array_equal(extended[0], values)
else:
    known = [1, 2] if operation == 'conditional' else [1]
    expected_scalar = math.log(fit(known, [1])[1].item() / fit([*known, 0], [1])[1].item())
    assert math.isclose(cast(float, actual), expected_scalar, rel_tol=1e-8, abs_tol=1e-10)
assert snapshots == [array.tobytes() for array in arrays]
assert all(not array.flags.writeable for array in arrays)
print(json.dumps({'operation': operation, 'pool': pool, 'pressure': pressure,
                  'worker_refused': error is not None, 'all_inputs_unchanged': True}))
"""
    process = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            program,
            json.dumps(installed_engine_origins()),
            operation,
            pool,
        ],
        cwd=os.environ.get("TMPDIR", os.getcwd()),
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "RAYON_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(process.stdout)
    assert report["operation"] == operation and report["pool"] == pool
    assert report["all_inputs_unchanged"]
    assert report["worker_refused"] == (
        report["pressure"] and pool == "cold" and operation in ("spectral", "pdc", "dtf")
    )


def _population(seed: int, steps: int = 3000) -> list[np.ndarray[Any, Any]]:
    """Draw three trains, each with some spikes of the one before it ten steps later."""
    rng = np.random.default_rng(seed)
    trains = (rng.random((3, steps)) < 0.1).astype(np.int32)
    for source, target in ((0, 1), (1, 2)):
        trains[target, 10:] += trains[source, :-10] * (rng.random(steps - 10) < 0.5)
    return list(trains)


@pytest.mark.parametrize("order", [1, 3, 5])
@pytest.mark.parametrize("bin_size", [1, 7, 10])
def test_causality_has_the_values_of_python(order: int, bin_size: int) -> None:
    """All five measures agree with the Python functions on random trains with a chain in them."""
    trains = _population(100 * order + bin_size)
    first, second, third = trains
    pairwise = spike_stats.pairwise_granger_causality(first, third, bin_size, order)
    assert engine.py_pairwise_granger_causality(first, third, bin_size, order) == pytest.approx(
        pairwise, rel=1e-6, abs=1e-10
    )
    conditional = spike_stats.conditional_granger_causality(first, third, second, bin_size, order)
    got = engine.py_conditional_granger_causality(first, third, second, bin_size, order)
    assert got == pytest.approx(conditional, rel=1e-6, abs=1e-10)
    for name in (
        "spectral_granger_causality",
        "partial_directed_coherence",
        "directed_transfer_function",
    ):
        python = getattr(spike_stats, name)(trains, bin_size, order, 9)
        values, neurons, n_freqs = getattr(engine, f"py_{name}")(trains, bin_size, order, 9)
        assert (neurons, n_freqs) == (3, 9)
        np.testing.assert_allclose(values.reshape(3, 3, 9), python, rtol=1e-6, atol=1e-9)


def test_a_mean_alone_is_no_cause() -> None:
    """Independent trains with a high rate have a causality of about the order over the bins.

    Counts that keep their mean would predict each other: at frequency 0 the value was above 2.
    """
    rng = np.random.default_rng(17)
    trains = [(rng.random(20_000) < 0.5).astype(np.int32) for _ in range(2)]
    assert engine.py_pairwise_granger_causality(trains[0], trains[1]) < 0.02
    values, _, _ = engine.py_spectral_granger_causality(trains)
    assert values.max() < 0.1


@pytest.mark.parametrize("order", [4, 5])
def test_causality_needs_more_bins_than_coefficients(order: int) -> None:
    """Sixteen bins carry two trains of order 4, which have nine coefficients, and not of order 5."""
    source, target, _ = _population(23, 160)
    result = engine.py_pairwise_granger_causality(source, target, 10, order)
    assert (result > 0.0) == (order == 4)
    assert result == pytest.approx(
        spike_stats.pairwise_granger_causality(source, target, 10, order), rel=1e-6
    )


@pytest.mark.parametrize("scale", [1, 1_000, 1_000_000])
def test_a_train_is_no_cause_of_itself(scale: int) -> None:
    """A copy of the target adds nothing to its past, however large the counts are.

    The Python function is not asked: with large counts its equations are singular.
    """
    rng = np.random.default_rng(31)
    train = (scale * rng.integers(0, 5, 5_000)).astype(np.int32)
    train[1:] += train[:-1] // 2
    assert engine.py_pairwise_granger_causality(train, train, 1, 5) == pytest.approx(0.0, abs=1e-9)
    values, _, _ = engine.py_spectral_granger_causality([train, train], 1, 5, 9)
    assert np.isfinite(values).all()


def test_input_that_python_refuses_is_refused_with_its_message() -> None:
    """Numbers below one, no train and trains with different numbers of bins raise the same error."""
    trains = _population(29, 200)
    uneven = [trains[0], trains[1][:150]]
    calls: list[tuple[str, tuple[Any, ...]]] = [
        ("pairwise_granger_causality", (*trains[:2], 0, 2)),
        ("pairwise_granger_causality", (*trains[:2], 5, 0)),
        ("conditional_granger_causality", (*trains, 0, 2)),
        ("conditional_granger_causality", (*trains, 5, 0)),
    ]
    for name in (
        "spectral_granger_causality",
        "partial_directed_coherence",
        "directed_transfer_function",
    ):
        calls += [(name, (trains, *numbers)) for numbers in ((0, 2, 9), (5, 0, 9), (5, 2, 0))]
        calls += [(name, ([],)), (name, (uneven,)), (name, (uneven[::-1],))]
    for name, arguments in calls:
        with pytest.raises(ValueError) as python:
            getattr(spike_stats, name)(*arguments)
        with pytest.raises(ValueError) as got:
            getattr(engine, f"py_{name}")(*arguments)
        assert str(got.value) == str(python.value)
