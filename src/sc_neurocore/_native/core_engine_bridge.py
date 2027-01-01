# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Python ctypes bridge for core_engine Rust C-FFI

"""C-FFI bridge to Rust ``libcore_engine.so`` for SC arithmetic hot paths.

Provides:
- sc_multiply, sc_mux, sc_popcount, sc_popcount64
- sc_and_packed, sc_mux_packed, sc_popcount_packed, sc_popcount_packed_np
- sc_scc_packed, sc_scc_packed_np, sc_cordiv_packed, sc_cordiv_packed_np
- lfsr_create, lfsr_step, lfsr_encode, lfsr_destroy
"""

from __future__ import annotations

import ctypes as _ct
import pathlib as _pl
from operator import index as _index
from typing import Any

from sc_neurocore._bit_correlation import correlation_from_counts
from sc_neurocore._packed_words import as_packed_words

_U32_MASK = 0xFFFF_FFFF
_U64_MASK = 0xFFFF_FFFF_FFFF_FFFF
#: What a function without a value answers when the system refused the memory for its result.
_STATUS_UNAVAILABLE = 3
_LIB_PATH = _pl.Path(__file__).parent / "libcore_engine.so"
_HAS_CORE_ENGINE = False
_lib: _ct.CDLL | None = None


def _get_lib() -> _ct.CDLL:
    """Return the loaded Rust core-engine library or raise if absent."""
    if _lib is None:
        raise RuntimeError(
            "libcore_engine.so is not loaded. Build the `core_engine` crate "
            "or ensure the .so is present next to this module."
        )
    return _lib


def _expect_done(name: str, status: int | None) -> None:
    """Raise unless the engine did the work of ``name``; an older engine answers ``None``."""
    if not status:
        return
    if status == _STATUS_UNAVAILABLE:
        raise MemoryError(f"no memory for the result of {name}")
    raise ValueError(f"libcore_engine refused the arguments of {name}")


def _bind_library(lib: _ct.CDLL) -> _ct.CDLL:
    """Configure exact C-ABI argtypes and restypes on a loaded ``libcore_engine``."""
    # An engine without a version of its interface answers nothing where the newer one has a status.
    status = _ct.c_uint32 if hasattr(lib, "core_engine_abi_version") else None

    # --- scalar ops ---
    lib.sc_multiply.argtypes = [_ct.c_uint32, _ct.c_uint32]
    lib.sc_multiply.restype = _ct.c_uint32

    lib.sc_mux.argtypes = [_ct.c_uint32, _ct.c_uint32, _ct.c_uint32]
    lib.sc_mux.restype = _ct.c_uint32

    lib.sc_popcount.argtypes = [_ct.c_uint32]
    lib.sc_popcount.restype = _ct.c_uint32

    lib.sc_popcount64.argtypes = [_ct.c_uint64]
    lib.sc_popcount64.restype = _ct.c_uint32

    lib.sc_saturating_sub.argtypes = [_ct.c_uint32, _ct.c_uint32]
    lib.sc_saturating_sub.restype = _ct.c_uint32

    # --- packed SIMD ops ---
    lib.sc_and_packed.argtypes = [
        _ct.POINTER(_ct.c_uint64),
        _ct.POINTER(_ct.c_uint64),
        _ct.POINTER(_ct.c_uint64),
        _ct.c_size_t,
    ]
    lib.sc_and_packed.restype = status

    lib.sc_mux_packed.argtypes = [
        _ct.POINTER(_ct.c_uint64),
        _ct.POINTER(_ct.c_uint64),
        _ct.POINTER(_ct.c_uint64),
        _ct.POINTER(_ct.c_uint64),
        _ct.c_size_t,
    ]
    lib.sc_mux_packed.restype = status

    lib.sc_popcount_packed.argtypes = [_ct.POINTER(_ct.c_uint64), _ct.c_size_t]
    lib.sc_popcount_packed.restype = _ct.c_uint64

    lib.sc_scc_packed.argtypes = [
        _ct.POINTER(_ct.c_uint64),
        _ct.POINTER(_ct.c_uint64),
        _ct.c_size_t,
        _ct.c_size_t,
    ]
    lib.sc_scc_packed.restype = _ct.c_double

    lib.sc_cordiv_packed.argtypes = [
        _ct.POINTER(_ct.c_uint64),
        _ct.POINTER(_ct.c_uint64),
        _ct.c_size_t,
        _ct.c_size_t,
        _ct.POINTER(_ct.POINTER(_ct.c_uint64)),
        _ct.POINTER(_ct.c_size_t),
    ]
    lib.sc_cordiv_packed.restype = status

    # --- LFSR ---
    lib.lfsr_create.argtypes = [_ct.c_uint16]
    lib.lfsr_create.restype = _ct.c_void_p

    lib.lfsr_step.argtypes = [_ct.c_void_p]
    lib.lfsr_step.restype = _ct.c_uint16

    lib.lfsr_encode.argtypes = [
        _ct.c_void_p,
        _ct.c_uint16,
        _ct.c_size_t,
        _ct.POINTER(_ct.POINTER(_ct.c_uint64)),
        _ct.POINTER(_ct.c_size_t),
    ]
    lib.lfsr_encode.restype = status

    lib.lfsr_destroy.argtypes = [_ct.c_void_p]
    lib.lfsr_destroy.restype = status

    lib.bitstream_free.argtypes = [_ct.POINTER(_ct.c_uint64), _ct.c_size_t]
    lib.bitstream_free.restype = status
    return lib


def _load_library(path: _pl.Path) -> _ct.CDLL | None:
    """Load and bind ``libcore_engine.so`` from ``path``, or return ``None``."""
    if not path.exists():
        return None
    try:
        return _bind_library(_ct.CDLL(str(path)))
    except OSError:
        return None


_lib = _load_library(_LIB_PATH)
_HAS_CORE_ENGINE = _lib is not None


def is_available() -> bool:
    """Return True if the Rust core engine is loaded."""
    return _HAS_CORE_ENGINE


def sc_multiply(a: int, b: int) -> int:
    """SC multiply: AND of two u32 bitstreams."""
    if not _HAS_CORE_ENGINE:
        return (a & b) & _U32_MASK
    return int(_get_lib().sc_multiply(_ct.c_uint32(a), _ct.c_uint32(b)))


def sc_mux(a: int, b: int, sel: int) -> int:
    """SC MUX: ((sel & a) | (~sel & b)) truncated to u32."""
    if not _HAS_CORE_ENGINE:
        return ((sel & a) | (~sel & b)) & _U32_MASK
    return int(_get_lib().sc_mux(_ct.c_uint32(a), _ct.c_uint32(b), _ct.c_uint32(sel)))


def sc_popcount(a: int) -> int:
    """Return the population count of a u32."""
    if not _HAS_CORE_ENGINE:
        return (a & _U32_MASK).bit_count()
    return int(_get_lib().sc_popcount(_ct.c_uint32(a)))


def sc_popcount64(a: int) -> int:
    """Return the population count of a u64."""
    if not _HAS_CORE_ENGINE:
        return (a & _U64_MASK).bit_count()
    return int(_get_lib().sc_popcount64(_ct.c_uint64(a)))


def sc_popcount_packed(data: list[int]) -> int:
    """Popcount of packed u64 array (from Python list)."""
    words = [_index(word) & _U64_MASK for word in data]
    n = len(words)
    if n == 0:
        return 0
    if not _HAS_CORE_ENGINE:
        return sum(word.bit_count() for word in words)
    arr = (_ct.c_uint64 * n)(*words)
    return int(_get_lib().sc_popcount_packed(arr, _ct.c_size_t(n)))


def sc_popcount_packed_np(data: Any) -> int:
    """Popcount of packed u64 numpy array (zero-copy when native is loaded)."""
    import numpy as np

    arr = as_packed_words(data, "data").ravel()
    if arr.size == 0:
        return 0
    if not _HAS_CORE_ENGINE:
        return int(np.bitwise_count(arr).sum())
    ptr = arr.ctypes.data_as(_ct.POINTER(_ct.c_uint64))
    return int(_get_lib().sc_popcount_packed(ptr, _ct.c_size_t(arr.size)))


def sc_scc_packed(a: list[int], b: list[int], *, bit_length: int | None = None) -> float:
    """Stochastic cross-correlation of packed u64 arrays (from Python list)."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    logical_bits = _logical_bit_length(n, bit_length)
    masked_a = _mask_trailing_words(a[:n], logical_bits)
    masked_b = _mask_trailing_words(b[:n], logical_bits)
    used_words = len(masked_a)
    if not _HAS_CORE_ENGINE:
        return _python_scc_packed(masked_a, masked_b, bit_length=logical_bits)
    arr_a = (_ct.c_uint64 * used_words)(*masked_a)
    arr_b = (_ct.c_uint64 * used_words)(*masked_b)
    return float(
        _get_lib().sc_scc_packed(
            arr_a,
            arr_b,
            _ct.c_size_t(used_words),
            _ct.c_size_t(logical_bits),
        )
    )


def sc_scc_packed_np(a: Any, b: Any, *, bit_length: int | None = None) -> float:
    """Stochastic cross-correlation of packed u64 numpy arrays (zero-copy when aligned)."""
    arr_a = as_packed_words(a, "a").ravel()
    arr_b = as_packed_words(b, "b").ravel()
    n = min(arr_a.size, arr_b.size)
    if n == 0:
        return 0.0
    logical_bits = _logical_bit_length(n, bit_length)
    masked_a = _mask_trailing_words_np(arr_a[:n], logical_bits)
    masked_b = _mask_trailing_words_np(arr_b[:n], logical_bits)
    if not _HAS_CORE_ENGINE:
        return _python_scc_packed_np(masked_a, masked_b, bit_length=logical_bits)
    ptr_a = masked_a.ctypes.data_as(_ct.POINTER(_ct.c_uint64))
    ptr_b = masked_b.ctypes.data_as(_ct.POINTER(_ct.c_uint64))
    return float(
        _get_lib().sc_scc_packed(
            ptr_a,
            ptr_b,
            _ct.c_size_t(masked_a.size),
            _ct.c_size_t(logical_bits),
        )
    )


def sc_cordiv_packed(
    x: list[int],
    y: list[int],
    *,
    bit_length: int | None = None,
) -> list[int]:
    """CORDIV stochastic division of packed u64 arrays (from Python list)."""
    n = min(len(x), len(y))
    if n == 0:
        return []
    logical_bits = _logical_bit_length(n, bit_length)
    masked_x = _mask_trailing_words(x[:n], logical_bits)
    masked_y = _mask_trailing_words(y[:n], logical_bits)
    if not _HAS_CORE_ENGINE:
        return _python_cordiv_packed(masked_x, masked_y, bit_length=logical_bits)
    import numpy as np

    result = _native_cordiv_packed_np(
        np.asarray(masked_x, dtype=np.uint64),
        np.asarray(masked_y, dtype=np.uint64),
        bit_length=logical_bits,
    )
    return [int(word) for word in result.tolist()]


def sc_cordiv_packed_np(
    x: Any,
    y: Any,
    *,
    bit_length: int | None = None,
) -> Any:
    """CORDIV stochastic division of packed u64 numpy arrays."""
    import numpy as np

    arr_x = as_packed_words(x, "x").ravel()
    arr_y = as_packed_words(y, "y").ravel()
    n = min(arr_x.size, arr_y.size)
    if n == 0:
        return np.zeros(0, dtype=np.uint64)
    logical_bits = _logical_bit_length(n, bit_length)
    masked_x = _mask_trailing_words_np(arr_x[:n], logical_bits)
    masked_y = _mask_trailing_words_np(arr_y[:n], logical_bits)
    if not _HAS_CORE_ENGINE:
        words = _python_cordiv_packed(
            [int(word) for word in masked_x.tolist()],
            [int(word) for word in masked_y.tolist()],
            bit_length=logical_bits,
        )
        return np.asarray(words, dtype=np.uint64)
    return _native_cordiv_packed_np(masked_x, masked_y, bit_length=logical_bits)


def lfsr_encode_packed(*, seed: int, threshold: int, bit_length: int) -> Any:
    """Encode an LFSR-16 stochastic bitstream as packed little-endian u64 words."""
    import numpy as np

    _validate_lfsr_contract(seed=seed, threshold=threshold, bit_length=bit_length)
    if not _HAS_CORE_ENGINE:
        return np.asarray(
            _python_lfsr_encode_packed(seed=seed, threshold=threshold, bit_length=bit_length),
            dtype=np.uint64,
        )

    lib = _get_lib()
    handle = lib.lfsr_create(_ct.c_uint16(seed & 0xFFFF))
    if not handle:
        raise RuntimeError("lfsr_create returned a null handle")
    out_ptr = _ct.POINTER(_ct.c_uint64)()
    out_words = _ct.c_size_t(0)
    try:
        status = lib.lfsr_encode(
            handle,
            _ct.c_uint16(threshold),
            _ct.c_size_t(bit_length),
            _ct.byref(out_ptr),
            _ct.byref(out_words),
        )
        _expect_done("lfsr_encode", status)
        word_count = int(out_words.value)
        if word_count != (bit_length + 63) // 64:
            raise RuntimeError("lfsr_encode returned an unexpected word count")
        if not out_ptr:
            raise RuntimeError("lfsr_encode returned a null bitstream pointer")
        data = np.ctypeslib.as_array(out_ptr, shape=(word_count,)).copy()
    finally:
        if out_ptr:
            lib.bitstream_free(out_ptr, _ct.c_size_t(int(out_words.value)))
        lib.lfsr_destroy(handle)
    return _mask_trailing_words_np(data, bit_length)


def lfsr_encode_bits(*, seed: int, threshold: int, bit_length: int) -> Any:
    """Encode an LFSR-16 stochastic bitstream as a uint8 0/1 numpy array."""
    import numpy as np

    packed = lfsr_encode_packed(seed=seed, threshold=threshold, bit_length=bit_length)
    bits = np.zeros(bit_length, dtype=np.uint8)
    for index in range(bit_length):
        bits[index] = (int(packed[index // 64]) >> (index % 64)) & 1
    return bits


def _native_cordiv_packed_np(x: Any, y: Any, *, bit_length: int) -> Any:
    """Invoke the 6-argument native ``sc_cordiv_packed`` symbol and free its buffer."""
    import numpy as np

    lib = _get_lib()
    expected_words = (bit_length + 63) // 64
    out_ptr = _ct.POINTER(_ct.c_uint64)()
    out_words = _ct.c_size_t(0)
    ptr_x = x.ctypes.data_as(_ct.POINTER(_ct.c_uint64))
    ptr_y = y.ctypes.data_as(_ct.POINTER(_ct.c_uint64))
    try:
        status = lib.sc_cordiv_packed(
            ptr_x,
            ptr_y,
            _ct.c_size_t(x.size),
            _ct.c_size_t(bit_length),
            _ct.byref(out_ptr),
            _ct.byref(out_words),
        )
        _expect_done("sc_cordiv_packed", status)
        word_count = int(out_words.value)
        if not out_ptr or word_count != expected_words:
            raise RuntimeError("sc_cordiv_packed returned an invalid native bitstream result")
        data = np.ctypeslib.as_array(out_ptr, shape=(word_count,)).copy()
    finally:
        lib.bitstream_free(out_ptr, _ct.c_size_t(int(out_words.value)))
    return _mask_trailing_words_np(data, bit_length)


def _logical_bit_length(word_count: int, bit_length: int | None) -> int:
    if bit_length is None:
        return word_count * 64
    if not isinstance(bit_length, int) or isinstance(bit_length, bool) or bit_length <= 0:
        raise ValueError("bit_length must be positive")
    if bit_length > word_count * 64:
        raise ValueError("bit_length exceeds packed word capacity")
    return bit_length


def _mask_trailing_words(words: list[int], bit_length: int) -> list[int]:
    # Named invariant (owner rule 2026-12-21): each public caller answers for an empty stream itself.
    if len(words) == 0:  # pragma: no cover - named invariant
        return []
    required_words = (bit_length + 63) // 64
    masked = [_index(word) & _U64_MASK for word in words[:required_words]]
    trailing = bit_length % 64
    if trailing:
        masked[-1] &= (1 << trailing) - 1
    return masked


def _mask_trailing_words_np(words: Any, bit_length: int) -> Any:
    import numpy as np

    required_words = (bit_length + 63) // 64
    sliced = words[:required_words]
    trailing = bit_length % 64
    if trailing == 0:
        return sliced
    mask = (1 << trailing) - 1
    if (int(sliced[-1]) & (~mask & _U64_MASK)) == 0:
        return sliced
    copied = np.array(sliced, dtype=np.uint64, copy=True)
    copied[-1] = np.uint64(int(copied[-1]) & mask)
    return copied


def _validate_lfsr_contract(*, seed: int, threshold: int, bit_length: int) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool) or not 1 <= seed <= 0xFFFF:
        raise ValueError("seed must be a non-zero uint16")
    if (
        not isinstance(threshold, int)
        or isinstance(threshold, bool)
        or not 0 <= threshold <= 0xFFFF
    ):
        raise ValueError("threshold must fit uint16")
    if not isinstance(bit_length, int) or isinstance(bit_length, bool) or bit_length <= 0:
        raise ValueError("bit_length must be a positive integer")


def _python_lfsr_encode_packed(*, seed: int, threshold: int, bit_length: int) -> list[int]:
    words = [0 for _ in range((bit_length + 63) // 64)]
    state = seed & 0xFFFF
    for index in range(bit_length):
        if state < threshold:
            words[index // 64] |= 1 << (index % 64)
        feedback = ((state >> 15) ^ (state >> 13) ^ (state >> 12) ^ (state >> 10)) & 1
        state = ((state << 1) & 0xFFFF) | feedback
        # Named invariant (owner rule 2026-12-21): from a seed of 1 to 65535 the register never holds 0.
        if state == 0:  # pragma: no cover - named invariant
            state = 1
    return words


def _python_cordiv_packed(x: list[int], y: list[int], *, bit_length: int) -> list[int]:
    words = [0 for _ in range((bit_length + 63) // 64)]
    prev_out = 0
    for index in range(bit_length):
        word_idx = index // 64
        bit_shift = index % 64
        x_bit = (x[word_idx] >> bit_shift) & 1
        y_bit = (y[word_idx] >> bit_shift) & 1
        if x_bit == 1:
            out_bit = 1
        elif y_bit == 1:
            out_bit = 0
        else:
            out_bit = prev_out
        prev_out = out_bit
        if out_bit == 1:
            words[word_idx] |= 1 << bit_shift
    return words


def _python_scc_packed(a: list[int], b: list[int], *, bit_length: int) -> float:
    a_count = sum(word.bit_count() for word in a)
    b_count = sum(word.bit_count() for word in b)
    and_count = sum((left & right).bit_count() for left, right in zip(a, b, strict=True))
    return correlation_from_counts(a_count, b_count, and_count, bit_length)


def _python_scc_packed_np(a: Any, b: Any, *, bit_length: int) -> float:
    import numpy as np

    a_count = int(np.bitwise_count(a).sum())
    b_count = int(np.bitwise_count(b).sum())
    and_count = int(np.bitwise_count(np.bitwise_and(a, b)).sum())
    return correlation_from_counts(a_count, b_count, and_count, bit_length)
