# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Core-engine C-ABI parity and safety regression tests

"""End-to-end C-ABI, fallback parity, and memory-safety witnesses for core_engine_bridge."""

from __future__ import annotations

import ctypes as ct
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from sc_neurocore._native import core_engine_bridge as ceb


def _repo_root() -> Path:
    """Return the repository root containing ``crates/core_engine``."""
    return Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def compiled_core_engine_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a real compiled ``libcore_engine.so`` built into a temporary target dir."""
    if ceb._LIB_PATH.exists():
        return ceb._LIB_PATH
    cargo = shutil.which("cargo")
    manifest = _repo_root() / "crates" / "core_engine" / "Cargo.toml"
    if cargo is None or not manifest.exists():
        pytest.fail("neither prebuilt libcore_engine.so nor cargo toolchain is available")
    target_dir = tmp_path_factory.mktemp("core_engine_target")
    completed = subprocess.run(
        [
            cargo,
            "build",
            "--offline",
            "--manifest-path",
            str(manifest),
            "--target-dir",
            str(target_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(f"cargo build --offline failed:\n{completed.stdout}\n{completed.stderr}")
    so_path = target_dir / "debug" / "libcore_engine.so"
    if not so_path.exists():
        dylib_candidates = list((target_dir / "debug").glob("libcore_engine.*"))
        pytest.fail(f"compiled shared library missing; found: {dylib_candidates}")
    return so_path


@pytest.fixture(autouse=True)
def _restore_bridge_globals() -> object:
    """Restore module-level bridge state after every test."""
    old_has = ceb._HAS_CORE_ENGINE
    old_lib = ceb._lib
    try:
        yield
    finally:
        ceb._HAS_CORE_ENGINE = old_has
        ceb._lib = old_lib


def test_scalar_python_fallbacks_mask_to_native_bit_widths() -> None:
    """Match u32/u64 Rust truncation semantics in every scalar Python fallback."""
    ceb._HAS_CORE_ENGINE = False
    ceb._lib = None

    # Precedence regression: `(sel & a) | (~sel & b) & 0xFFFFFFFF` failed to mask `sel & a`.
    assert ceb.sc_mux(0x1_0000_0001, 0x0, 0x1_0000_0001) == 0x0000_0001
    assert ceb.sc_mux(0xFFFF_FFFF_FFFF_0000, 0x1_0000_00FF, 0x1_0000_FF00) == 0x0000_00FF
    assert ceb.sc_multiply(0x1_0000_0003, 0x1_0000_0005) == 0x0000_0001
    assert ceb.sc_popcount(0x1_0000_0003) == 2
    assert ceb.sc_popcount64((1 << 64) | 0b1011) == 3
    assert ceb.sc_popcount_packed([]) == 0
    assert ceb.sc_popcount_packed([(1 << 64) | 0b11, 0b101]) == 4
    with pytest.raises(ValueError, match="bit_length must be positive"):
        ceb.sc_scc_packed([1], [1], bit_length=True)


def test_load_library_handles_missing_and_corrupt_files(tmp_path: Path) -> None:
    """Return None cleanly when the shared library is missing or invalid."""
    assert ceb._load_library(tmp_path / "does_not_exist.so") is None
    corrupt = tmp_path / "corrupt.so"
    corrupt.write_bytes(b"not an elf binary")
    assert ceb._load_library(corrupt) is None


def test_sc_popcount_packed_np_works_without_native_library() -> None:
    """Execute NumPy packed popcount cleanly when the native library is absent."""
    ceb._HAS_CORE_ENGINE = False
    ceb._lib = None

    arr = np.array([0xF0F0_F0F0_F0F0_F0F0, 0xAAAA_AAAA_AAAA_AAAA], dtype=np.uint64)
    assert ceb.sc_popcount_packed_np(arr) == 64
    assert ceb.sc_popcount_packed_np(np.array([], dtype=np.uint64)) == 0


@pytest.mark.parametrize("dtype", [np.float64, np.bool_])
def test_packed_words_of_another_kind_are_refused(dtype: type[np.generic]) -> None:
    """A number that is cut to an integer has no bits of a stream; signed words keep theirs."""
    words, wrong = np.array([-1, 3], dtype=np.int64), np.ones(2, dtype=dtype)
    assert ceb.sc_popcount_packed_np(words) == 66
    with pytest.raises(TypeError, match="^(data|a|b|x|y) must be integers, got "):
        ceb.sc_popcount_packed_np(wrong)
    for packed in (ceb.sc_scc_packed_np, ceb.sc_cordiv_packed_np):
        with pytest.raises(TypeError, match="^(data|a|b|x|y) must be integers, got "):
            packed(words, wrong)
        with pytest.raises(TypeError, match="^(data|a|b|x|y) must be integers, got "):
            packed(wrong, words)


def test_sc_scc_packed_np_handles_2d_and_preserves_caller_buffer() -> None:
    """Support multi-dimensional NumPy inputs and mask trailing bits without mutating input."""
    ceb._HAS_CORE_ENGINE = False
    ceb._lib = None

    grid = np.array(
        [
            [0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555],
            [0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555],
        ],
        dtype=np.uint64,
    )
    assert ceb.sc_scc_packed_np(grid, grid) == pytest.approx(1.0)

    dirty = np.array([0xFFFF_FFFF_FFFF_FF0F], dtype=np.uint64)
    assert ceb.sc_scc_packed_np(dirty, dirty, bit_length=8) == pytest.approx(1.0)
    assert int(dirty[0]) == 0xFFFF_FFFF_FFFF_FF0F


def test_sc_cordiv_packed_python_fallback_matches_contract_table() -> None:
    """Follow the exact 8-state CORDIV truth table in pure-Python list and NumPy fallbacks."""
    ceb._HAS_CORE_ENGINE = False
    ceb._lib = None

    # Bits LSB-first:
    # x = [0, 0, 1, 0, 1, 1, 0, 1] -> 0b10110100 = 0xB4
    # y = [0, 1, 0, 0, 1, 0, 1, 1] -> 0b11010010 = 0xD2
    # expected = [0, 0, 1, 1, 1, 1, 0, 1] -> 0b10111100 = 0xBC
    assert ceb.sc_cordiv_packed([0xFFFF_FFFF_FFFF_FFB4], [0xFFFF_FFFF_FFFF_FFD2], bit_length=8) == [
        0xBC
    ]
    np_out = ceb.sc_cordiv_packed_np(
        np.array([0xFFFF_FFFF_FFFF_FFB4], dtype=np.uint64),
        np.array([0xFFFF_FFFF_FFFF_FFD2], dtype=np.uint64),
        bit_length=8,
    )
    assert np_out.dtype == np.uint64
    assert np_out.tolist() == [0xBC]
    assert ceb.sc_cordiv_packed([], []) == []
    assert (
        ceb.sc_cordiv_packed_np(np.array([], dtype=np.uint64), np.array([], dtype=np.uint64)).size
        == 0
    )


def test_real_compiled_core_engine_cdylib_abi_parity_and_ffi_safety(
    compiled_core_engine_path: Path,
) -> None:
    """Verify exact 6-arg sc_cordiv_packed ABI, full Python/Rust parity, and FFI safety guards."""
    bound = ceb._load_library(compiled_core_engine_path)
    assert bound is not None
    ceb._lib = bound
    ceb._HAS_CORE_ENGINE = True

    # 1. Verify exact 6-argument C-ABI binding on sc_cordiv_packed (preventing 4-vs-6 segfault).
    assert len(bound.sc_cordiv_packed.argtypes) == 6
    assert bound.sc_cordiv_packed.argtypes == [
        ct.POINTER(ct.c_uint64),
        ct.POINTER(ct.c_uint64),
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.POINTER(ct.c_uint64)),
        ct.POINTER(ct.c_size_t),
    ]

    # 2. Native CORDIV contract table & multi-word >64-bit parity with pure Python fallback.
    x_words = [0xFFFF_FFFF_FFFF_FFB4]
    y_words = [0xFFFF_FFFF_FFFF_FFD2]
    native_div = ceb.sc_cordiv_packed(x_words, y_words, bit_length=8)
    native_div_np = ceb.sc_cordiv_packed_np(
        np.array(x_words, dtype=np.uint64),
        np.array(y_words, dtype=np.uint64),
        bit_length=8,
    )
    assert native_div == [0xBC]
    assert native_div_np.tolist() == [0xBC]

    # Multi-word non-multiple-of-64 stream parity between native Rust and Python fallback.
    x_multi = ceb.lfsr_encode_packed(seed=0xACE1, threshold=19660, bit_length=137)
    y_multi = ceb.lfsr_encode_packed(seed=0xACE1, threshold=39321, bit_length=137)
    native_multi = ceb.sc_cordiv_packed_np(x_multi, y_multi, bit_length=137)
    native_scc = ceb.sc_scc_packed_np(x_multi, y_multi, bit_length=137)
    native_pop = ceb.sc_popcount_packed_np(native_multi)

    ceb._HAS_CORE_ENGINE = False
    py_multi = ceb.sc_cordiv_packed_np(x_multi, y_multi, bit_length=137)
    py_scc = ceb.sc_scc_packed_np(x_multi, y_multi, bit_length=137)
    py_pop = ceb.sc_popcount_packed_np(py_multi)
    py_lfsr = ceb.lfsr_encode_packed(seed=0xACE1, threshold=19660, bit_length=137)

    assert np.array_equal(native_multi, py_multi)
    assert np.array_equal(x_multi, py_lfsr)
    assert native_scc == pytest.approx(py_scc, abs=1e-12)
    assert native_pop == py_pop

    # 3. Direct C-FFI defensive safety guards against null pointers, zero seed, and OOB bit_length.
    assert bound.lfsr_create(ct.c_uint16(0)) is None

    one_word = (ct.c_uint64 * 1)(0xFFFF_FFFF_FFFF_FF0F)
    # Raw C caller with unmasked trailing bits gets exact masked SCC=1.0.
    assert bound.sc_scc_packed(one_word, one_word, ct.c_size_t(1), ct.c_size_t(8)) == pytest.approx(
        1.0
    )
    # Out-of-bounds bit_length returns NaN instead of panicking across FFI.
    assert math.isnan(bound.sc_scc_packed(one_word, one_word, ct.c_size_t(1), ct.c_size_t(128)))

    # Out-of-bounds bit_length in sc_cordiv_packed leaves out_ptr null and out_words 0.
    out_ptr = ct.POINTER(ct.c_uint64)()
    out_words = ct.c_size_t(99)
    bound.sc_cordiv_packed(
        one_word,
        one_word,
        ct.c_size_t(1),
        ct.c_size_t(128),
        ct.byref(out_ptr),
        ct.byref(out_words),
    )
    assert not out_ptr
    assert out_words.value == 0

    # Null output pointers and zero counts do not crash or trigger UB.
    bound.sc_and_packed(None, None, None, ct.c_size_t(0))
    bound.sc_mux_packed(None, None, None, None, ct.c_size_t(0))
    assert bound.sc_popcount_packed(None, ct.c_size_t(0)) == 0
    bound.bitstream_free(None, ct.c_size_t(0))

    # Native CORDIV helper rejects invalid native (null, 0) return cleanly.
    ceb._HAS_CORE_ENGINE = True
    with pytest.raises(RuntimeError, match="invalid native bitstream result"):
        ceb._native_cordiv_packed_np(
            np.array([0xB4], dtype=np.uint64),
            np.array([0xD2], dtype=np.uint64),
            bit_length=128,
        )

    # Excess words beyond bit_length are truncated and trailing bits masked cleanly.
    assert ceb.sc_cordiv_packed(
        [0xFFFF_FFFF_FFFF_FFB4, 0xFFFF], [0xFFD2, 0xFFFF], bit_length=8
    ) == [0xBC]
    assert ceb.sc_scc_packed(
        [0xFFFF_FFFF_FFFF_FF0F, 0xFFFF], [0xFF0F, 0xFFFF], bit_length=8
    ) == pytest.approx(1.0)
