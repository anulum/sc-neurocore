# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Owned-input batch execution and Python concurrency

"""Compare installed batch outputs and refusal contracts across GIL-release changes."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.engine_requirement import require_engine

engine = require_engine()


def _digest(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _digest(item) for key, item in sorted(value.items())}
    if isinstance(value, tuple):
        return [_digest(item) for item in value]
    if isinstance(value, list) and value and isinstance(value[0], np.ndarray):
        return [_digest(item) for item in value]
    array = np.asarray(value)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
    }


def test_default_feature_batch_outputs_match_pinned_baseline(tmp_path: Path) -> None:
    """Every changed public computation keeps seeded output bits, shapes and dtypes."""
    currents = np.array([3, -2, 5, 200, 0, 1], dtype=np.int16)
    noise = np.array([0, 2, -1, 3, 0, 1], dtype=np.int16)
    layer = engine.DenseLayer(3, 4, 131, seed=31)
    probabilities = np.array([0.2, 0.5, 0.9], dtype=np.float64)
    packed = engine.batch_encode_numpy(probabilities, length=131, seed=42)
    runner = engine.NetworkRunner()
    index = runner.add_population("Lapicque", 3)
    runner_step = runner.step_population(index, probabilities)
    outputs = {
        "constant": engine.batch_lif_run(17, 0, 256, 3),
        "multi": engine.batch_lif_run_multi(3, 17, 0, 256, currents[:3]),
        "varying": engine.batch_lif_run_varying(0, 256, currents, noise),
        "encoded": packed,
        "dense": layer.forward(probabilities.tolist(), seed=42),
        "dense_fast": layer.forward_fast(probabilities.tolist(), seed=42),
        "dense_numpy": layer.forward_numpy(probabilities, seed=42),
        "dense_batch": layer.forward_batch_numpy(np.stack([probabilities, probabilities]), seed=42),
        "dense_packed_list": layer.forward_prepacked(packed.tolist()),
        "dense_packed_numpy": layer.forward_prepacked(packed),
        "unchanged_zero_copy": layer.forward_prepacked_numpy(packed),
        "runner_step": runner_step,
        "runner_run": runner.run(17),
        "simulate": engine.py_batch_simulate("Lapicque", 17, np.full(17, 0.2)),
    }
    observation = _digest(outputs)
    (tmp_path / "parity.json").write_text(json.dumps(observation, indent=2, sort_keys=True))
    assert observation == {
        "constant": [
            {
                "dtype": "int32",
                "sha256": "1751ac12e70e15b4f76c16775cd329ae55973b612521dab2de828a5cdb6c8ab3",
                "shape": [17],
            },
            {
                "dtype": "int16",
                "sha256": "5cdf77e57331aa60a04b9e18863d18a0cb56736b8644cc544cb94a21956c06e8",
                "shape": [17],
            },
        ],
        "dense": {
            "dtype": "float64",
            "sha256": "71a539c3735f5ccae2adc942d1f17b59116d164f6f37f781828f6503d2716514",
            "shape": [4],
        },
        "dense_batch": {
            "dtype": "float64",
            "sha256": "820a3996c18dc161a67bb1e878df215b5373b2191b4b623b0b0399226bb908b5",
            "shape": [2, 4],
        },
        "dense_fast": {
            "dtype": "float64",
            "sha256": "609a696592db5627e548a24e14737d7aea6999a3610b3baeeb7a10ccadca162a",
            "shape": [4],
        },
        "dense_numpy": {
            "dtype": "float64",
            "sha256": "609a696592db5627e548a24e14737d7aea6999a3610b3baeeb7a10ccadca162a",
            "shape": [4],
        },
        "dense_packed_list": {
            "dtype": "float64",
            "sha256": "609a696592db5627e548a24e14737d7aea6999a3610b3baeeb7a10ccadca162a",
            "shape": [4],
        },
        "dense_packed_numpy": {
            "dtype": "float64",
            "sha256": "609a696592db5627e548a24e14737d7aea6999a3610b3baeeb7a10ccadca162a",
            "shape": [4],
        },
        "encoded": {
            "dtype": "uint64",
            "sha256": "7afcb2847c8f9e30abd26cc35f3079086bac608ae595498cbaf16e423a77ddc3",
            "shape": [3, 3],
        },
        "multi": [
            {
                "dtype": "int32",
                "sha256": "c0c74543cc9dcc7f0ddc24eaced85c278aa3e357d3cb319977a8140d26268d06",
                "shape": [3, 17],
            },
            {
                "dtype": "int16",
                "sha256": "f6587055de38ff8998fe7c576050f01eb327ed40471f32712c1d42f68c99a813",
                "shape": [3, 17],
            },
        ],
        "runner_run": {
            "spike_counts": {
                "dtype": "uint64",
                "sha256": "af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc",
                "shape": [1],
            },
            "spike_data": [
                {
                    "dtype": "uint64",
                    "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                    "shape": [0],
                }
            ],
            "voltages": [
                {
                    "dtype": "float64",
                    "sha256": "62b9cf4aebc67e914c955a615c84f494b3c6d56cb40b88fa362fcf89556cacbe",
                    "shape": [3],
                }
            ],
        },
        "runner_step": {
            "spikes": {
                "dtype": "uint8",
                "sha256": "709e80c88487a2411e1ee4dfb9f22a861492d20c4765150c0c794abd70f8147c",
                "shape": [3],
            },
            "voltages": {
                "dtype": "float64",
                "sha256": "04f834cca9156d3238922d1e802aea5090091b7e3504e89920c41ef299c3d2a6",
                "shape": [3],
            },
        },
        "simulate": {
            "n_steps": {
                "dtype": "int64",
                "sha256": "35e3a6176b50da27fcb868bf840f0e76290bd9bf55c40545e67bac66353d0674",
                "shape": [],
            },
            "spikes": {
                "dtype": "uint64",
                "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                "shape": [0],
            },
            "voltages": {
                "dtype": "float64",
                "sha256": "2089b13bd2de7663ea1c59f8f3ebc7bf8934e6559484789d03c9e9839da645c8",
                "shape": [17],
            },
        },
        "unchanged_zero_copy": {
            "dtype": "float64",
            "sha256": "609a696592db5627e548a24e14737d7aea6999a3610b3baeeb7a10ccadca162a",
            "shape": [4],
        },
        "varying": [
            {
                "dtype": "int32",
                "sha256": "9d908ecfb6b256def8b49a7c504e6c889c4b0e41fe6ce3e01863dd7b61a20aa0",
                "shape": [6],
            },
            {
                "dtype": "int16",
                "sha256": "48ee6b8661d535d41a79b884759a80e508b9c3e10304fc5cf06310fd223c2db0",
                "shape": [6],
            },
        ],
    }


@pytest.mark.parametrize(
    "kind", ["fixed", "varying", "encoding", "dense", "batch", "runner", "simulate"]
)
def test_existing_strided_input_refusals_remain(kind: str) -> None:
    """Contiguity refusals remain under the GIL before any native state mutation."""
    call: Callable[[], Any]
    i16 = np.arange(8, dtype=np.int16)[::2]
    f64 = np.arange(8, dtype=np.float64)[::2]
    if kind == "fixed":
        call = partial(engine.batch_lif_run_multi, 4, 3, 0, 256, i16)
    elif kind == "varying":
        call = partial(engine.batch_lif_run_varying, 0, 256, i16)
    elif kind == "encoding":
        call = partial(engine.batch_encode_numpy, f64)
    elif kind == "dense":
        layer = engine.DenseLayer(4, 2, 64)
        call = partial(layer.forward_numpy, f64)
    elif kind == "batch":
        layer = engine.DenseLayer(4, 2, 64)
        call = partial(layer.forward_batch_numpy, np.zeros((2, 8))[:, ::2])
    elif kind == "runner":
        runner = engine.NetworkRunner()
        index = runner.add_population("Lapicque", 4)
        call = partial(runner.step_population, index, f64)
    else:
        call = partial(engine.py_batch_simulate, "Lapicque", 3, f64)
    refusal = TypeError if kind in ("runner", "simulate") else ValueError
    with pytest.raises(refusal):
        call()
