# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stochastic doctor input validation in installations with and without the native core

"""Hold the stochastic doctor to bitstreams of zeros and ones with and without its native core.

Values other than 0 and 1 used to be counted by value on the Python path and by set bits in the native
core, divided by zero in the Python SCC and indexed past the histogram; a float or out-of-range integer
was truncated or wrapped to a byte first. An empty layer produced NaN fields and NaN tokens in its JSON.
Every public entry point now checks its input before choosing a backend. One program asks all of them in
two installations of the package, one without the extension and one with it.
"""

from __future__ import annotations

import math
import sysconfig
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.stochastic_doctor.diagnostics import BitstreamAuditReport
from tests.engine_requirement import require_engine
from tests.studio_linked_installation import linked_installation, run_in_installation

SOURCE = Path(__file__).resolve().parents[2] / "src"
CORE = "sc_neurocore.stochastic_doctor.stochastic_doctor_core"
NOT_BINARY = ["two", "255", "half", "minus one", "256", "nan", "text", "complex"]

PROGRAM = """
import json
import math
from importlib.util import find_spec
import numpy as np
from sc_neurocore.stochastic_doctor import diagnostics

def ask(call, *arguments, **options):
    try:
        value = call(*arguments, **options)
    except ValueError as error:
        return f"refused: {error}"
    if isinstance(value, diagnostics.BitstreamAuditReport):
        return json.loads(value.to_json())
    return value.tolist() if isinstance(value, np.ndarray) else value

rest = [0, 1, 1, 0, 0, 1, 0]
binary = np.array([1, *rest], dtype=np.uint8)
other = np.array([1, 1, 0, 1, 0, 1, 1, 0], dtype=np.uint8)
layer = np.stack([binary, other])
view = np.array([1, 9, 0, 9, 1, 9, 1, 9], dtype=np.uint8)[::2]
not_binary = {
    "two": np.array([2, *rest], dtype=np.uint8),
    "255": np.array([255, *rest], dtype=np.uint8),
    "half": np.array([0.5, *rest]),
    "minus one": np.array([-1, *rest]),
    "256": np.array([256, *rest]),
    "nan": np.array([math.nan, *rest]),
    "text": np.array(["1", *map(str, rest)]),
    "complex": np.array([1 + 0j, *rest]),
}
doctor = diagnostics.StochasticDoctor()
print(json.dumps({
    "core": find_spec("sc_neurocore.stochastic_doctor.stochastic_doctor_core") is not None,
    "values": {
        name: [
            ask(diagnostics.compute_scc, stream, binary),
            ask(diagnostics.compute_scc, binary, stream),
            ask(doctor.estimate_precision, stream),
            ask(doctor.compute_histogram, stream, word_size=4),
        ]
        for name, stream in not_binary.items()
    },
    "empty": ask(diagnostics.compute_scc, binary[:0], binary[:0]),
    "unequal": ask(diagnostics.compute_scc, binary, binary[:4]),
    "matrix": ask(diagnostics.compute_scc, layer, layer),
    "word sizes": [
        ask(doctor.compute_histogram, binary, word_size=size) for size in (0, -4, True, 2.0)
    ],
    "layers": [
        ask(doctor.audit_layer, "refused", streams)
        for streams in (layer[:0], layer[:, :0], binary)
    ],
    "view": ask(diagnostics.compute_scc, view, view.copy()),
    "accepted": {
        "scc": [
            ask(diagnostics.compute_scc, binary, other),
            ask(diagnostics.compute_scc, binary.astype(bool), other.tolist()),
            ask(diagnostics.compute_scc, binary.astype(np.int64), other.astype(float)),
        ],
        "precision": [
            ask(doctor.estimate_precision, stream)
            for stream in (binary, binary.astype(bool), binary.tolist(), binary.astype(np.int64))
        ],
        "no bits": ask(doctor.estimate_precision, binary[:0]),
        "histogram": [
            ask(doctor.compute_histogram, stream, word_size=size)
            for stream, size in ((binary, 4), (binary.astype(bool), np.int64(4)), (binary, 5))
        ],
        "layer": [
            ask(doctor.audit_layer, "order", streams)
            for streams in (layer, np.asfortranarray(layer), layer.T.copy().T, layer.tolist())
        ],
    },
}))
"""


@pytest.fixture(scope="module", params=["python", "native"])
def answers(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """Return the answers of an installation without the native core, then of one with it.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Names the installation.
    tmp_path_factory : pytest.TempPathFactory
        Makes the folder of the installation without the extension.

    Returns
    -------
    dict[str, Any]
        What the program printed.
    """
    if request.param == "native":
        require_engine(CORE)
        native = run_in_installation(SOURCE, PROGRAM)
        assert native["core"] is True
        return native
    extension = f"stochastic_doctor/stochastic_doctor_core{sysconfig.get_config_var('EXT_SUFFIX')}"
    root = tmp_path_factory.mktemp("without_the_native_core")
    plain = run_in_installation(
        linked_installation(root, real_files=[], withheld=[extension]), PROGRAM
    )
    assert plain["core"] is False
    return plain


@pytest.mark.parametrize("name", NOT_BINARY)
def test_every_entry_point_refuses_values_other_than_zero_and_one(
    answers: dict[str, Any], name: str
) -> None:
    """SCC on either side, the precision estimate and the histogram refuse the same streams.

    Parameters
    ----------
    answers : dict[str, Any]
        What the program printed in this installation.
    name : str
        The first value of the stream; the others are zeros and ones.
    """
    first, second, precision, histogram = answers["values"][name]
    assert first.startswith("refused: a must hold only 0 and 1")
    assert second.startswith("refused: b must hold only 0 and 1")
    assert precision == histogram
    assert precision.startswith("refused: bitstream must hold only 0 and 1")


def test_scc_refuses_empty_unequal_and_matrix_streams(answers: dict[str, Any]) -> None:
    """SCC needs two one-dimensional, non-empty streams of the same length."""
    assert answers["empty"] == "refused: SCC needs non-empty bitstreams"
    assert answers["unequal"] == "refused: a and b must have the same length, got 8 and 4"
    assert answers["matrix"] == "refused: a must be a one-dimensional bitstream, got shape (2, 8)"


def test_the_histogram_word_size_is_a_positive_integer(answers: dict[str, Any]) -> None:
    """A zero, negative, boolean or float word size is refused."""
    assert answers["word sizes"] == [
        f"refused: word_size must be a positive integer, got {size}"
        for size in ("0", "-4", "True", "2.0")
    ]


def test_a_layer_needs_a_neuron_and_a_bit(answers: dict[str, Any]) -> None:
    """A layer audit needs a (neurons, bits) array with at least one neuron and one bit."""
    assert answers["layers"] == [
        "refused: bitstreams must hold at least one neuron and one bit",
        "refused: bitstreams must hold at least one neuron and one bit",
        "refused: bitstreams must have shape (num_neurons, stream_length), got (8,)",
    ]


def test_only_the_native_core_asks_for_contiguous_streams(answers: dict[str, Any]) -> None:
    """A view with gaps is refused for its layout by the native core and read by Python."""
    if answers["core"]:
        assert answers["view"].startswith("refused: ")
        assert "C-contiguous" in answers["view"]
    else:
        assert answers["view"] == 1.0


def test_binary_streams_of_any_type_and_order_give_one_answer(answers: dict[str, Any]) -> None:
    """Booleans, lists, int64 and float zeros and ones and every memory order are read alike."""
    accepted = answers["accepted"]
    assert accepted["scc"] == [pytest.approx(1 / 3)] * 3
    assert accepted["precision"] == [[0.5, 0.5 * 0.5 / 8]] * 4
    assert accepted["no bits"] == [0.0, 0.0]
    assert accepted["histogram"] == [[0, 1, 0, 1, 0], [0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 0]]
    audited, *same = accepted["layer"]
    assert same == [audited] * 3
    assert (audited["num_neurons"], audited["stream_length"]) == (2, 8)
    assert audited["mean_precision"] == pytest.approx((4 / 8 + 5 / 8) / 2)
    assert (audited["status"], audited["max_correlation"]) == ("WARNING", pytest.approx(1 / 3))


def test_report_json_never_carries_nan_tokens() -> None:
    """A report holding a NaN cannot be serialised: JSON per RFC 8259 has no NaN."""
    report = BitstreamAuditReport(layer="x", stream_length=8, num_neurons=1)
    report.mean_precision = math.nan
    with pytest.raises(ValueError, match="JSON"):
        report.to_json()
