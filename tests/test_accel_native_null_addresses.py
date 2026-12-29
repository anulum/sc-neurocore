# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — NULL addresses and impossible sizes at the C functions of the libraries

"""Call the exported functions of the Go and Mojo libraries as a foreign caller would.

The Python bindings always pass whole arrays. Here every address of a valid call is NULL
in turn, and every size is negative or beyond the address range in turn. Each function
returns its refusal and leaves every buffer as it was.
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.accel.mojo.isa_baseline import pin_isa
from tests.benchmark_program import compiler_works
from tools.host_limits import time_limit

ACCEL = Path(__file__).resolve().parents[1] / "src/sc_neurocore/accel"
Array = npt.NDArray[Any]
Open = Callable[["Entry"], ctypes.CDLL]
C_INT, C_INT64, C_UINT64, C_DOUBLE = ctypes.c_int, ctypes.c_int64, ctypes.c_uint64, ctypes.c_double


class Size(int):
    """An extent of the buffers in a call; a plain integer is another kind of argument."""


class Extent(Size):
    """An extent that the function takes with 64 bits."""


@dataclass(frozen=True)
class Entry:
    """One exported function with a call that it accepts."""

    source: str
    symbol: str
    result: type[ctypes._SimpleCData[Any]]
    refusal: float
    arguments: Callable[[], list[Any]]
    language: str = "go"
    wide: bool = False
    """Whether the function takes every size with 64 bits."""

    @property
    def label(self) -> str:
        """Name the function in the report."""
        return f"{self.language}-{self.symbol}"


def reals(*values: float) -> Array:
    """Return an array of doubles."""
    return np.array(values, dtype=np.float64)


def marked(count: int, kind: npt.DTypeLike = np.float64) -> Array:
    """Return an output buffer that is filled with a mark."""
    return np.full(count, 7, dtype=kind)


def adc_arguments() -> list[Any]:
    """Return two windows of two samples each."""
    samples = np.array([1, 2, 3, 4], dtype=np.int64)
    outputs = [marked(2, np.int32), marked(2, np.int32), marked(2, np.uint8)]
    return [Extent(2), 12, 8, 8, Extent(2), 1, 256, samples, *outputs]


def amari_arguments() -> list[Any]:
    """Return two steps of a field with five sites."""
    scalars = [9.0, 1.6, 2.1, 0.8, 0.9, 0.6, 0.4]
    start = reals(-0.2, 0.1, 0.3, -0.1, 0.05)
    return [Size(2), Size(5), *scalars, start, np.zeros(10), marked(10), marked(2), marked(5)]


def brunel_wang_arguments() -> list[Any]:
    """Return two steps of one neuron."""
    scalars = [-52.0, 0.0, -69.0, -56.0, -51.0, 19.0, 0.15, 2.1, 0.11, 0.33, 1.3]
    scalars += [1.0, 2.0, -72.0, 0.6, 1.1, 0.09]
    gates = [np.zeros(2) for _ in range(4)]
    traces = [marked(2), marked(2), marked(2, np.int64)]
    return [Size(2), *scalars, *gates, *traces, marked(1), marked(1)]


def compte_wm_arguments() -> list[Any]:
    """Return two steps of one neuron."""
    scalars = [-52.0, 0.2, 0.1, 0.3, 0.4, 0.0, 0.026, 0.0032, 0.0004, 0.0014, -69.0, 1.0]
    scalars += [-71.0, 0.6, 1.1, 2.1, 95.0, 1.9, 9.0, 0.6, -51.0, -59.0, 0.15, 0.1]
    events = [np.zeros(2, dtype=np.int64) for _ in range(3)]
    traces = [*(marked(2) for _ in range(6)), marked(2, np.int64)]
    return [Size(2), *scalars, np.zeros(2), *events, *traces, *(marked(1) for _ in range(6))]


def jansen_rit_arguments() -> list[Any]:
    """Return two steps of one column."""
    scalars = [0.0] * 6 + [3.25, 22.0, 100.0, 50.0, 135.0, 2.5, 6.0, 0.56, 0.0001]
    traces = [marked(2) for _ in range(7)]
    return [Size(2), *scalars, np.full(2, 120.0), *traces, *(marked(1) for _ in range(6))]


def wong_wang_arguments() -> list[Any]:
    """Return two steps of two competing populations."""
    scalars = [0.1, 0.1, 0.0, 0.0, 0.1, 0.002, 0.641, 0.2609, 0.0497, 0.3255, 0.02, 0.0001]
    inputs = [np.zeros(2), np.zeros(2), np.zeros(4)]
    return [
        Size(2),
        *scalars,
        *inputs,
        *(marked(2) for _ in range(6)),
        *(marked(1) for _ in "1234"),
    ]


def mixed_dense_arguments() -> list[Any]:
    """Return one batch row through a layer with two inputs and three outputs."""
    weights, inputs = np.ones(6, dtype=np.int16), np.ones(2, dtype=np.int32)
    outputs = [marked(3, np.int32), marked(3, np.uint8), marked(3, np.uint8)]
    return [Extent(3), Extent(2), Extent(1), weights, inputs, *outputs]


def cortical_column_arguments() -> list[Any]:
    """Return two identity blocks with two rows; the addresses of their arrays stand in arrays."""
    offsets = np.array([0, 1, 2], dtype=np.int32)
    columns = np.array([0, 1], dtype=np.int32)
    values, spikes = np.ones(2), np.ones(2)
    tables = [
        np.full(2, part.ctypes.data, np.uint64) for part in (offsets, columns, values, spikes)
    ]
    KEPT.extend((offsets, columns, values, spikes))
    return [Size(2), Size(2), *tables, np.full(2, 2, dtype=np.int32), marked(2)]


def gamma_arguments() -> list[Any]:
    """Return one step of two excitatory cells and one inhibitory cell."""
    excitatory = [*(np.zeros(2) for _ in range(6)), marked(2, np.uint8)]
    inhibitory = [*(np.zeros(1) for _ in range(6)), marked(1, np.uint8)]
    scalars = [-67.0, 0.0, -80.0, 0.1, 1.0, -52.0, -60.0, 2.0, 2.0, 10.0, 0.1, 0.1, 0.05]
    counts = [marked(1, np.uint32), marked(1, np.uint32)]
    return [Size(2), Size(1), *excitatory, *inhibitory, *scalars, *counts]


def gpfa_arguments() -> list[Any]:
    """Return one iteration for two neurons, three bins and one latent."""
    inputs = [reals(1.0, 2.0, 1.5, 0.5, 1.0, 0.7), np.ones(2), np.ones(2), np.ones(2), np.ones(1)]
    outputs = [marked(3), marked(6), marked(2)]
    return [*inputs, Size(2), Size(3), Size(1), Size(1), 1e-6, *outputs]


def kalman_arguments() -> list[Any]:
    """Return two steps of a filter with one state, one observation and one control."""
    inputs = [reals(1.0, 2.0), np.zeros(2), *(np.ones(1) for _ in range(8))]
    return [*inputs, Size(2), Size(1), Size(1), Size(1), *(marked(2) for _ in "1234"), marked(1)]


def partition_arguments() -> list[Any]:
    """Return two joined vertices in two parts."""
    graph = [np.array([0, 1, 2], dtype=np.int64), np.array([1, 0], dtype=np.int32), np.zeros(2)]
    parts = [np.array([0, 1], dtype=np.int32), np.array([0, 1], dtype=np.int32)]
    offsets = np.array([0, 1, 2], dtype=np.int64)
    return [*graph, np.ones(2), *parts, offsets, Extent(2), Extent(2), Size(2), 1, 0.0]


def signals(channels: int, samples: int) -> Array:
    """Return centred rows that no linear map joins."""
    rows = np.sin(np.outer(np.arange(1, channels + 1) ** 2, np.arange(samples)) + 0.5)
    centred: Array = rows - rows.mean(axis=1, keepdims=True)
    return centred.reshape(-1)


def fault_arguments() -> list[Any]:
    """Return a stream of 64 bits with a fault in every one of them."""
    return [np.ones(64, dtype=np.uint8), Extent(64), 1.0, 5, marked(1, np.uint64)]


def rk4_arguments(traces: int) -> list[Any]:
    """Return two samples without current."""
    return [Extent(2), 0.1, np.zeros(2), *(marked(2) for _ in range(traces)), marked(2, np.uint64)]


def quality_arguments() -> list[Any]:
    """Return four spikes of a cluster and four others with two features."""
    return [signals(2, 4), Size(4), signals(2, 4) + 3.0, Size(4), Size(2)]


def map_arguments(*scalars: float, extra: int) -> list[Any]:
    """Return two steps of a one-neuron recurrence with its trace."""
    return [*scalars, Size(2), 0.0, marked(2 + extra)]


KEPT: list[Array] = []
"""Arrays that only addresses in other arrays lead to."""

CAZELLES = [0.1, 0.0, 0.0, 0.4, 0.6, 0.7, 1.0, 0.0, 1.5, -0.9, 1.4, 1.05, -1.25, 1.5, -1.0]
FAULTS = "fault_injection/fault.go"
DIMENSIONS = "dimensionality/dimensionality.go"
RK4 = "rk4_neurons/rk4_neurons.go"
QUALITY = "sorting_quality/sorting_quality.go"
STOPPED = -(1 << 63)
MOST = (1 << 64) - 1

GO_ENTRIES = (
    Entry("adc_to_spike/adc_to_spike.go", "adc_to_spike_windows_c", C_INT64, 1, adc_arguments),
    Entry("amari_field/amari_field.go", "amari_field_simulate_c", C_INT, 1, amari_arguments),
    Entry("brunel_wang/brunel_wang.go", "brunel_wang_simulate_c", C_INT, 1, brunel_wang_arguments),
    Entry("compte_wm/compte_wm.go", "compte_wm_simulate_c", C_INT, 1, compte_wm_arguments),
    Entry("jansen_rit/jansen_rit.go", "jansen_rit_simulate_c", C_INT, 1, jansen_rit_arguments),
    Entry("wong_wang/wong_wang.go", "wong_wang_simulate_c", C_INT, 1, wong_wang_arguments),
    Entry(
        "mixed_dense/mixed_dense.go",
        "mixed_dense_forward_batch_q88_q1616_c",
        C_INT64,
        1,
        mixed_dense_arguments,
    ),
    Entry(
        "cortical_column/cortical_column.go",
        "py_parallel_csr_multi_spmv_add_c",
        C_INT,
        1,
        cortical_column_arguments,
    ),
    Entry("gamma_oscillation/gamma_oscillation.go", "py_ping_step_c", C_INT, 1, gamma_arguments),
    Entry("gpfa/gpfa.go", "gpfa_em_c", C_INT, 1, gpfa_arguments),
    Entry("lgssm/lgssm.go", "kalman_filter_c", C_INT, 1, kalman_arguments),
    Entry(
        DIMENSIONS,
        "pca_from_matrix_c",
        C_INT,
        1,
        lambda: [signals(2, 5), Size(2), Size(5), Size(1), marked(5), marked(1)],
    ),
    Entry(
        DIMENSIONS,
        "demixed_from_array_c",
        C_INT,
        1,
        lambda: [signals(2, 10), Size(2), Size(2), Size(5), Size(1), marked(10), marked(1)],
    ),
    Entry(
        DIMENSIONS,
        "factor_analysis_c",
        C_INT,
        1,
        lambda: [signals(3, 8), Size(3), Size(8), Size(1), marked(3), marked(3), 2],
    ),
    *(
        Entry(FAULTS, f"inject_{kind}_c", C_INT, 1, fault_arguments)
        for kind in ("bitflip", "stuck_at_0", "stuck_at_1", "dropout", "gaussian")
    ),
    Entry(
        "neurons/cazelles_map/cazelles_map.go",
        "cazelles_map_simulate_c",
        C_INT64,
        -1,
        lambda: [*CAZELLES, 2, Size(2), 0.0, marked(3)],
    ),
    Entry(
        "neurons/fitzhugh_nagumo/fitzhugh_nagumo.go",
        "fitzhugh_nagumo_simulate_c",
        C_INT64,
        -1,
        lambda: map_arguments(-1.0, -0.5, 0.7, 0.8, 0.08, 0.1, 1.0, extra=2),
    ),
    Entry(
        "neurons/mckean/mckean.go",
        "sc_triangular_mckean_simulate_c",
        C_INT64,
        -1,
        lambda: map_arguments(0.0, 0.0, 0.25, 0.01, 0.5, 0.1, 0.5, extra=2),
    ),
    Entry(
        "neurons/sc_clipped_logistic_bursting_map/sc_clipped_logistic_bursting_map.go",
        "sc_clipped_logistic_bursting_map_simulate_c",
        C_INT64,
        -1,
        lambda: map_arguments(0.1, 0.0, 3.8, 0.01, 0.5, 0.9, extra=2),
    ),
    Entry("partition/partition.go", "kl_refine_c", C_UINT64, MOST, partition_arguments),
    Entry(
        "phi/phi.go", "phi_star_c", C_DOUBLE, math.nan, lambda: [signals(2, 9), Size(2), Size(9), 1]
    ),
    Entry(RK4, "simulate_izhikevich_rk4_c", C_INT64, STOPPED, lambda: rk4_arguments(2)),
    Entry(RK4, "simulate_adex_rk4_c", C_INT64, STOPPED, lambda: rk4_arguments(2)),
    Entry(RK4, "simulate_hodgkin_huxley_rk4_c", C_INT64, STOPPED, lambda: rk4_arguments(4)),
    Entry(QUALITY, "isolation_distance_c", C_DOUBLE, math.nan, quality_arguments),
    Entry(QUALITY, "l_ratio_c", C_DOUBLE, math.nan, quality_arguments),
    Entry(
        "topology/topology.go",
        "ollivier_ricci_curvature_c",
        C_DOUBLE,
        math.nan,
        lambda: [reals(0, 1, 1, 1, 0, 1, 1, 1, 0), Size(3), 0, 1],
    ),
)

MOJO_SOURCES = {
    "py_parallel_csr_multi_spmv_add_c": "kernels/cortical_column.mojo",
    "py_ping_step_c": "kernels/gamma_oscillation.mojo",
    "gpfa_em_c": "kernels/gpfa.mojo",
    "kalman_filter_c": "world_model/lgssm.mojo",
    "pca_from_matrix_c": "kernels/dimensionality.mojo",
    "demixed_from_array_c": "kernels/dimensionality.mojo",
    "factor_analysis_c": "kernels/dimensionality.mojo",
    "cazelles_map_simulate_c": "neurons/cazelles_map.mojo",
    "fitzhugh_nagumo_simulate_c": "neurons/fitzhugh_nagumo.mojo",
    "sc_triangular_mckean_simulate_c": "neurons/sc_triangular_mckean.mojo",
    "sc_clipped_logistic_bursting_map_simulate_c": "neurons/sc_clipped_logistic_bursting_map.mojo",
    "phi_star_c": "kernels/phi_estimation.mojo",
    "isolation_distance_c": "kernels/sorting_quality.mojo",
    "l_ratio_c": "kernels/sorting_quality.mojo",
    "ollivier_ricci_curvature_c": "math/topology.mojo",
}
"""Where a Mojo source does not stand in the folder and under the name of the Go source."""


def mojo_entry(entry: Entry) -> Entry:
    """Return the same call of the Mojo library, with the four differences of its interface."""
    source = MOJO_SOURCES.get(entry.symbol, entry.source.replace(".go", ".mojo"))
    changed = replace(entry, language="mojo", source=source, wide=True)
    if entry.symbol == "py_ping_step_c":
        return replace(changed, symbol="py_ping_step", result=C_INT64)
    if entry.source == FAULTS:
        return replace(
            changed, result=C_UINT64, refusal=MOST, arguments=lambda: entry.arguments()[:-1]
        )
    if entry.symbol in ("phi_star_c", "isolation_distance_c", "l_ratio_c"):
        return replace(
            changed,
            result=C_INT64,
            refusal=1,
            arguments=lambda: [*entry.arguments(), marked(1)],
        )
    if entry.symbol in ("py_parallel_csr_multi_spmv_add_c", "kl_refine_c"):
        return replace(changed, wide=False)
    return replace(changed, result=C_INT64) if entry.result is C_INT else changed


def batch(source: str, symbol: str, scalars: list[float], traces: str, finals: int) -> Entry:
    """Return two steps of a Mojo recurrence whose Go counterpart is tested with its model.

    ``traces`` names the kind of each array with one value for each step: ``f`` for doubles
    and ``i`` for the events.
    """
    kinds: dict[str, npt.DTypeLike] = {"f": np.float64, "i": np.int64}

    def arguments() -> list[Any]:
        columns = [np.zeros(2, dtype=kinds[traces[0]]), *(marked(2, kinds[k]) for k in traces[1:])]
        return [Size(2), *scalars, *columns, *(marked(1) for _ in range(finals))]

    return Entry(source, symbol, C_INT64, 1, arguments, "mojo", True)


def trace(source: str, symbol: str, scalars: list[float], extra: int) -> Entry:
    """Return two steps of a Mojo recurrence that writes one trace."""
    return Entry(
        source, symbol, C_INT64, -1, lambda: map_arguments(*scalars, extra=extra), "mojo", True
    )


FARDET = [-61.0, 0.32, 100.0, 9.0, -62.5, -58.5, -40.0, -62.0, -59.0, -62.0]
FARDET += [1.0, 0.5, 0.18, 0.01, 200.0, 0.1]
MIHALAS = [-0.07, -0.05, 0.0, 0.0, -0.07, -0.07, -0.06, -0.05, 0.05, 0.005]
MIHALAS += [0.01, 0.2, 0.02, 0.0, 1.0, 0.0, 0.0, 0.1]
SCALED = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 10.0, 100.0]
SCALED += [10.0, 200.0, 0.0, 0.0, 0.0, 0.0, 1.0]

MOJO_ENTRIES = (
    batch(
        "benda_herz/benda_herz_abi.mojo",
        "benda_herz_simulate_c",
        [0.0, 0.0, 60.0, 0.0, 0.1, 100.0, 0.1],
        "fffi",
        2,
    ),
    batch("energy_lif/energy_lif_abi.mojo", "energy_lif_simulate_c", FARDET, "fffi", 2),
    batch(
        "mckean/mckean_abi.mojo",
        "mckean_simulate_c",
        [0.0, 0.0, 0.25, 1.0, 1.0, 0.01, 0.1],
        "fffi",
        2,
    ),
    batch(
        "non_resetting_lif/non_resetting_lif.mojo",
        "non_resetting_lif_simulate_c",
        [0.0, 0.0, 0.0, 19.0, 5.0, 50.0, 37.0, 50.0, 2.0, 0.001],
        "ffffi",
        3,
    ),
    batch(
        "sc_sigma_delta_accumulator/sc_sigma_delta_accumulator.mojo",
        "sc_sigma_delta_accumulator_simulate_c",
        [0.0, 1.0],
        "ffi",
        1,
    ),
    batch(
        "sc_stochastic_rate_adaptation/sc_stochastic_rate_adaptation_abi.mojo",
        "sc_sra_simulate_c",
        [0.0, 200.0, 0.1, 5.0, 100.0, 0.5, 1.0],
        "fffi",
        1,
    ),
    batch(
        "sigma_delta/sigma_delta.mojo",
        "sigma_delta_simulate_c",
        [0.0, 0.0, 1.0, 10.0, 0.1],
        "fffi",
        2,
    ),
    trace(
        "neurons/hindmarsh_rose.mojo",
        "hindmarsh_rose_simulate_c",
        [-1.6, -10.0, 2.0, 3.0, 0.001, 4.0, -1.6, 0.1, 1.0],
        3,
    ),
    trace("neurons/mihalas_niebur.mojo", "mihalas_niebur_simulate_c", MIHALAS, 4),
    trace(
        "neurons/sc_scaled_reset_adaptive_if.mojo",
        "sc_scaled_reset_adaptive_if_simulate_c",
        SCALED,
        4,
    ),
)

ENTRIES = (*GO_ENTRIES, *map(mojo_entry, GO_ENTRIES), *MOJO_ENTRIES)


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> Open:
    """Return a function that builds the library of a source file once.

    On a host whose compiler is absent or cannot run on its processor the test is skipped, except
    where the hosted runs require the language.
    """
    built: dict[tuple[str, str], ctypes.CDLL] = {}
    compiles = {
        language: os.environ.get(f"SC_NEUROCORE_REQUIRE_{language.upper()}") == "1"
        or compiler_works(language)
        for language in ("go", "mojo")
    }

    def build(entry: Entry) -> ctypes.CDLL:
        if not compiles[entry.language]:
            pytest.skip(f"the {entry.language} command is not installed or cannot run here")
        key = (entry.language, entry.source)
        if key not in built:
            target = tmp_path_factory.mktemp("native-null") / "library.so"
            source = ACCEL / entry.language / entry.source
            commands = {
                "go": ["go", "build", "-buildmode=c-shared", "-o", str(target), source.name],
                "mojo": pin_isa(
                    ["mojo", "build", "-I", "../kernels", "--emit", "shared-lib"]
                    + ["-o", str(target), source.name]
                ),
            }
            subprocess.run(
                commands[entry.language],
                cwd=source.parent,
                env=dict(os.environ),
                capture_output=True,
                check=True,
                timeout=time_limit(600),
            )
            built[key] = ctypes.CDLL(str(target))
        return built[key]

    return build


def call(opened: ctypes.CDLL, entry: Entry, arguments: list[Any]) -> float:
    """Call the function with addresses for arrays, NULL for None and C numbers for the rest."""
    passed: list[Any] = []
    for argument in arguments:
        if argument is None or isinstance(argument, np.ndarray):
            address = None if argument is None else argument.ctypes.data
            passed.append(ctypes.c_void_p(address))
        else:
            passed.append(C_DOUBLE(argument) if isinstance(argument, float) else C_INT64(argument))
    function = getattr(opened, entry.symbol)
    function.restype = entry.result
    result: float = function(*passed)
    return result


def assert_refused(opened: ctypes.CDLL, entry: Entry, arguments: list[Any], place: int) -> None:
    """Require the refusal of a call and the same content of all its buffers."""
    before = [part.copy() if isinstance(part, np.ndarray) else None for part in arguments]
    result = call(opened, entry, arguments)
    refused = math.isnan(result) if math.isnan(entry.refusal) else result == entry.refusal
    assert refused, f"argument {place} gave {result}"
    for part, former in zip(arguments, before, strict=True):
        if former is not None:
            np.testing.assert_array_equal(part, former)


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda entry: entry.label)
def test_a_whole_call_is_accepted(library: Open, entry: Entry) -> None:
    """Prove that the call of the other cases is refused for its one changed argument."""
    result = call(library(entry), entry, entry.arguments())
    assert not math.isnan(result)
    assert result != entry.refusal


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda entry: entry.label)
def test_each_null_address_is_refused(library: Open, entry: Entry) -> None:
    """Replace every address in turn."""
    places = [i for i, part in enumerate(entry.arguments()) if isinstance(part, np.ndarray)]
    assert places
    for place in places:
        arguments = entry.arguments()
        arguments[place] = None
        assert_refused(library(entry), entry, arguments, place)


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda entry: entry.label)
def test_each_impossible_size_is_refused(library: Open, entry: Entry) -> None:
    """Replace every size in turn by -1, and one with 64 bits also by 2 to the power of 62."""
    places = [i for i, part in enumerate(entry.arguments()) if isinstance(part, Size)]
    assert places
    for place in places:
        wide = entry.wide or isinstance(entry.arguments()[place], Extent)
        for size in (-1, 1 << 62) if wide else (-1,):
            arguments = entry.arguments()
            arguments[place] = size
            assert_refused(library(entry), entry, arguments, place)


def entry_of(language: str, symbol: str) -> Entry:
    """Return the call of one exported function."""
    return next(entry for entry in ENTRIES if entry.label == f"{language}-{symbol}")


@pytest.mark.parametrize("language", ["go", "mojo"])
@pytest.mark.parametrize("table", range(2, 6))
def test_a_null_address_inside_a_table_is_refused(library: Open, language: str, table: int) -> None:
    """Refuse a block of the stacked matrices of which one array has no address."""
    entry = entry_of(language, "py_parallel_csr_multi_spmv_add_c")
    arguments = entry.arguments()
    arguments[table][1] = 0
    assert_refused(library(entry), entry, arguments, table)


@pytest.mark.parametrize("language", ["go", "mojo"])
@pytest.mark.parametrize(("source", "target"), [(-1, 1), (0, -1), (3, 1), (0, 3), (3, 3)])
def test_a_node_outside_the_graph_is_refused(
    library: Open, language: str, source: int, target: int
) -> None:
    """Refuse a curvature between nodes that the matrix does not hold."""
    entry = entry_of(language, "ollivier_ricci_curvature_c")
    arguments = entry.arguments()
    arguments[2:] = [source, target]
    assert_refused(library(entry), entry, arguments, 2)


@pytest.mark.parametrize("language", ["go", "mojo"])
@pytest.mark.parametrize(
    ("symbol", "place", "value"),
    [
        ("phi_star_c", 3, -1),
        ("phi_star_c", 3, -(1 << 31)),
        ("adc_to_spike_windows_c", 1, 63),
        ("adc_to_spike_windows_c", 2, 25),
        ("adc_to_spike_windows_c", 2, (1 << 63) - 1),
        ("adc_to_spike_windows_c", 3, 25),
        ("adc_to_spike_windows_c", 3, (1 << 63) - 1),
        ("adc_to_spike_windows_c", 3, -1),
        ("adc_to_spike_windows_c", 3, -9),
    ],
)
def test_a_number_out_of_its_range_is_refused(
    library: Open, language: str, symbol: str, place: int, value: int
) -> None:
    """Refuse a negative lag and the converter formats that Python refuses, too."""
    entry = entry_of(language, symbol)
    arguments = entry.arguments()
    arguments[place] = value
    assert_refused(library(entry), entry, arguments, place)


@pytest.mark.parametrize("language", ["go", "mojo"])
def test_a_count_that_needs_more_bits_is_refused(library: Open, language: str) -> None:
    """Refuse the threshold of one step with codes of 32 bits; two steps are enough."""
    entry = entry_of(language, "adc_to_spike_windows_c")
    arguments = entry.arguments()
    arguments[3], arguments[6] = 24, 1
    assert_refused(library(entry), entry, arguments, 6)
    arguments[6] = 2
    assert call(library(entry), entry, arguments) == 0


@pytest.mark.parametrize(
    ("language", "lag"), [("go", 5), ("go", (1 << 31) - 1), ("mojo", 5), ("mojo", 1 << 62)]
)
def test_a_lag_beyond_half_the_recording_gives_zero(library: Open, language: str, lag: int) -> None:
    """Answer 0 for every lag that leaves too few pairs of states, however large it is."""
    entry = entry_of(language, "phi_star_c")
    arguments = entry.arguments()
    arguments[3] = lag
    result = call(library(entry), entry, arguments)
    assert result == 0.0
    assert language == "go" or arguments[-1][0] == 0.0


@pytest.mark.parametrize("language", ["go", "mojo"])
@pytest.mark.parametrize(
    ("fault", "value"), [("bitflip", 0), ("stuck_at_0", 0), ("stuck_at_1", 1), ("dropout", 0)]
)
def test_a_certain_fault_reaches_every_bit(
    library: Open, language: str, fault: str, value: int
) -> None:
    """Change a stream of ones with the rate 1 and count the bits that differ afterwards."""
    entry = entry_of(language, f"inject_{fault}_c")
    arguments = entry.arguments()
    result = call(library(entry), entry, arguments)
    changed = arguments[-1][0] if language == "go" else result
    np.testing.assert_array_equal(arguments[0], np.full(64, value, dtype=np.uint8))
    assert changed == 64 * (1 - value)


@pytest.mark.parametrize("language", ["go", "mojo"])
@pytest.mark.parametrize(
    ("symbol", "sizes", "result"),
    [
        ("brunel_wang_simulate_c", {0: 0}, 0),
        ("jansen_rit_simulate_c", {0: 0}, 0),
        ("inject_bitflip_c", {1: 0}, 0),
        ("simulate_izhikevich_rk4_c", {0: 0}, 0),
        ("phi_star_c", {1: 0}, 0.0),
    ],
)
def test_an_empty_buffer_needs_no_address(
    library: Open, language: str, symbol: str, sizes: dict[int, int], result: float
) -> None:
    """Accept NULL for a buffer without elements; single results keep their address."""
    entry = entry_of(language, symbol)
    arguments: list[Any] = [
        None if isinstance(part, np.ndarray) and part.size > 1 else part
        for part in entry.arguments()
    ]
    for place, size in sizes.items():
        arguments[place] = size
    assert call(library(entry), entry, arguments) == result
