# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDVSLoader from former test_sensors_dvs.py

"""Focused suite: TestDVSLoader from former test_sensors_dvs.py."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from sc_neurocore.sensors import (
    DVSLoader,
)
from tests.sensors_dvs_support import (
    _make_events,
)


class TestDVSLoader:
    """Loading event-camera recordings."""

    def test_n_pixels(self) -> None:
        """The pixel count is width times height."""
        loader = DVSLoader(width=8, height=6)
        assert loader.n_pixels == 48

    def test_default_dims(self) -> None:
        """The default sensor is 346 by 260."""
        loader = DVSLoader()
        assert loader.width == 346
        assert loader.height == 260

    def test_from_numpy_structured(self) -> None:
        """A structured event array passes through unchanged."""
        loader = DVSLoader(width=8, height=6)
        events = _make_events()
        result = loader.from_numpy(events)
        assert result is events  # passthrough for structured

    def test_from_numpy_2d_array(self) -> None:
        """A plain 2-D array becomes a structured event array."""
        loader = DVSLoader(width=8, height=6)
        raw = np.array(
            [
                [3, 2, 1000, 1],
                [5, 4, 2000, 0],
                [1, 0, 3000, 1],
            ],
            dtype=np.float64,
        )
        result = loader.from_numpy(raw)
        assert result.dtype.names is not None
        assert result["x"][0] == 3
        assert result["y"][1] == 4
        assert result["p"][2] == 1

    def test_from_numpy_invalid(self) -> None:
        """An array that cannot be structured is rejected."""
        loader = DVSLoader()
        with pytest.raises(ValueError, match="must be structured"):
            loader.from_numpy(np.array([1, 2, 3]))

    def test_from_tonic_import_error(self) -> None:
        """Without tonic the loader asks for it to be installed."""
        loader = DVSLoader()
        with pytest.raises(ImportError, match="pip install tonic"):
            loader.from_tonic("nmnist")

    @pytest.mark.parametrize(
        ("name", "value", "dtype", "field"),
        [
            ("x", -0.5, np.float64, "int32"),
            ("x", 1.7, np.float64, "int32"),
            ("x", np.nan, np.float64, "int32"),
            ("x", 2**32 + 1, np.int64, "int32"),
            ("y", np.inf, np.float64, "int32"),
            ("t", np.nan, np.float64, "int64"),
            ("t", 9.3e18, np.float64, "int64"),
            ("t", 1000.5, np.float64, "int64"),
            ("t", 2**64 - 1, np.uint64, "int64"),
            ("p", 0.5, np.float64, "int8"),
            ("p", 255, np.int64, "int8"),
        ],
    )
    def test_from_numpy_refuses_a_value_that_would_change(
        self, name: str, value: float, dtype: npt.DTypeLike, field: str
    ) -> None:
        """The refusal names the event, the column and the value."""
        raw = np.array([[3, 2, 1000, 1], [5, 4, 2000, 0]], dtype=dtype)
        raw[1, "xytp".index(name)] = value
        with pytest.raises(ValueError, match=rf"event 1 has {name}=.*, which {field} cannot hold"):
            DVSLoader().from_numpy(raw)

    @pytest.mark.parametrize(
        ("name", "lowest", "highest", "outside"),
        [
            ("x", -(2.0**31), 2.0**31 - 1, (-(2.0**31) - 1, 2.0**31)),
            ("y", -(2.0**31), 2.0**31 - 1, (-(2.0**31) - 1, 2.0**31)),
            ("t", -(2.0**63), 2.0**63 - 1024, (-(2.0**63) - 2048, 2.0**63)),
            ("p", -128.0, 127.0, (-129.0, 128.0)),
        ],
    )
    def test_from_numpy_takes_the_whole_range_of_a_field(
        self, name: str, lowest: float, highest: float, outside: tuple[float, float]
    ) -> None:
        """The first and the last value of the type are kept, their neighbours refused."""
        raw = np.zeros((2, 4))
        raw[:, "xytp".index(name)] = lowest, highest
        assert DVSLoader().from_numpy(raw)[name].tolist() == [int(lowest), int(highest)]
        for value in outside:
            with pytest.raises(ValueError, match=f"event 0 has {name}="):
                DVSLoader().from_numpy(np.where(raw == lowest, value, raw))

    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.longdouble])
    def test_from_numpy_reads_whole_numbers_from_any_float(self, dtype: npt.DTypeLike) -> None:
        """Whole numbers pass without a warning in each float type, a fraction in none."""
        raw = np.array([[3, 2, 1000, 1], [5, 4, 2000, -1]], dtype=dtype)
        assert DVSLoader().from_numpy(raw).tolist() == [(3, 2, 1000, 1), (5, 4, 2000, -1)]
        with pytest.raises(ValueError, match=r"event 0 has x=1\.5"):
            DVSLoader().from_numpy(raw / 2)
