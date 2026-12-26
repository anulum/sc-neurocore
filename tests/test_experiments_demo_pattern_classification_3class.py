# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Demonstration with three patterns

"""The strong pattern is always found, and the output reports every mistake."""

from __future__ import annotations

import pytest

from sc_neurocore.experiments.demo_pattern_classification_3class import PATTERNS, WEIGHTS, demo


def test_the_confusion_matrix_reports_every_presentation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Only the last two patterns, whose currents differ by four per cent, get mixed up."""
    drive = [sum(x * w for x, w in zip(p, WEIGHTS, strict=True)) for p in PATTERNS]
    assert drive[2] / drive[1] == pytest.approx(1.04, abs=0.005)

    result = demo(n_train=3, n_test=4)

    confusion = result.confusion
    assert confusion.sum(axis=1).tolist() == [4, 4, 4]
    assert confusion[0].tolist() == [4, 0, 0]
    assert confusion[1:, 0].tolist() == [0, 0]
    assert result.accuracy == pytest.approx(confusion.trace() / 12)
    out = capsys.readouterr().out
    assert f"Test accuracy with three classes: {result.accuracy * 100:.1f}%\n" in out
    assert out.endswith(f"{confusion}\n")
