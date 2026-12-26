# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the ScDoctor pure-Python fallback paths

"""Hold the length control and the Hamming(7,4) code to one behaviour in both installations.

One program runs twice: in this source tree, which uses the native core where that is built, and in
an installation that has no native core at all. The rules are checked on the second answer, and the
first must be the same.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.studio_linked_installation import linked_installation, run_in_installation

SOURCE = Path(__file__).resolve().parents[2] / "src"

LONGEST = 2**32 - 1

PROGRAM = """
import json
from importlib.util import find_spec
from sc_neurocore.debug.sc_doctor import ScDoctor

def adapted(length, corrected, *correlations):
    doctor = ScDoctor(length)
    doctor.error_correction_enabled = corrected
    for correlation in correlations:
        doctor.adapt(correlation)
    return [doctor.current_bitstream_length, doctor.error_correction_enabled]

def refusal(length):
    try:
        ScDoctor(length)
    except ValueError as error:
        return str(error)

plain, corrected = ScDoctor(), ScDoctor()
corrected.error_correction_enabled = True
words = [*range(16), 16, 2**40 + 5, -1]
print(json.dumps({
    "package": find_spec("sc_neurocore.stochastic_doctor") is not None,
    "answers": {
        "doubled": adapted(2048, False, 0.2),
        "short": adapted(512, False, 0.2),
        "kept": adapted(512, True, 0.05, 0.1, 0.15),
        "halved": adapted(512, True, 0.01),
        "between": [adapted(length, True, 0.01) for length in (300, 511, 513, 100)],
        "floor": adapted(256, True, 0.01),
        "undefined": adapted(512, True, float("nan")),
        "endless": adapted(256, False, *[0.2] * 40),
        "refused": [refusal(length) for length in (-1, 2**32)],
        "through": [[plain.encode_ecc(word), plain.decode_ecc(word)] for word in words],
        "codes": [corrected.encode_ecc(word) for word in words],
        "repaired": [
            [corrected.decode_ecc(corrected.encode_ecc(word) ^ flip) for flip in (0, *map((1).__lshift__, range(7)))]
            for word in range(16)
        ],
        "wide": [corrected.decode_ecc(code) for code in (-1, 2**40 + 127)],
    },
}))
"""


@pytest.fixture(scope="module")
def answers(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Return what the program says where the native core is not installed.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Source of a folder for the installation.

    Returns
    -------
    dict[str, Any]
        One entry for each rule.
    """
    source = linked_installation(
        tmp_path_factory.mktemp("doctor"), real_files=[], withheld=["stochastic_doctor"]
    )
    answer = run_in_installation(source, PROGRAM)
    assert answer["package"] is False
    found: dict[str, Any] = answer["answers"]
    return found


def test_the_length_follows_the_correlation(answers: dict[str, Any]) -> None:
    """It doubles above 0.15, halves below 0.05 down to 256, and stays between the two.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers without the native core.
    """
    assert answers["doubled"] == [4096, True]
    assert answers["short"] == [1024, False]
    assert answers["kept"] == answers["undefined"] == [512, True]
    assert answers["halved"] == [256, False]
    assert answers["floor"] == [256, True]
    # A length that is no power of two ends at the floor too; one below it is left alone.
    assert answers["between"] == [[256, False]] * 3 + [[100, True]]


def test_the_length_ends_at_the_largest_word(answers: dict[str, Any]) -> None:
    """Forty doublings end at the largest 32-bit number, and no longer start is accepted.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers without the native core.
    """
    assert answers["endless"] == [LONGEST, True]
    assert answers["refused"] == [f"initial_length must be from 0 to {LONGEST}"] * 2


def test_without_correction_the_low_four_bits_pass(answers: dict[str, Any]) -> None:
    """Both directions leave the four bits as they are and drop the rest.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers without the native core.
    """
    assert answers["through"] == [[bits, bits] for bits in [*range(16), 0, 5, 15]]


def test_every_single_bit_error_is_repaired(answers: dict[str, Any]) -> None:
    """Sixteen words have sixteen codes three bits apart, and each survives any flipped bit.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers without the native core.
    """
    codes = answers["codes"][:16]
    assert min((a ^ b).bit_count() for a in codes for b in codes if a != b) == 3
    assert len(set(codes)) == 16
    assert answers["repaired"] == [[word] * 8 for word in range(16)]
    assert answers["codes"][16:] == [codes[0], codes[5], codes[15]]
    assert answers["wide"] == [15, 15]


def test_this_source_tree_gives_the_same_answers(answers: dict[str, Any]) -> None:
    """Where the native core is built, its answers are those of Python.

    Parameters
    ----------
    answers : dict[str, Any]
        Answers without the native core.
    """
    assert run_in_installation(SOURCE, PROGRAM)["answers"] == answers
