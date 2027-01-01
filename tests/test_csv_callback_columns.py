# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the columns of a training log

"""The file of a training log holds every metric, also one that not every step has."""

from __future__ import annotations

import csv
from pathlib import Path

from sc_neurocore.learning.callbacks import CSVCallback


def test_a_metric_of_some_steps_has_its_own_column(tmp_path: Path) -> None:
    """A validation metric appears with the second step and is missing in the third."""
    path = tmp_path / "metrics.csv"
    log = CSVCallback(path=str(path))
    log.log({"loss": 0.5}, step=0)
    log.log({"loss": 0.25, "val_loss": 0.75}, step=1)
    log.log({"val_loss": 0.125}, step=2)
    log.close()

    assert path.read_text(encoding="utf-8") == (
        "step,loss,val_loss\n0,0.5,\n1,0.25,0.75\n2,,0.125\n"
    )


def test_a_name_with_a_comma_stays_one_column(tmp_path: Path) -> None:
    """The reader gets back the names that were logged."""
    path = tmp_path / "metrics.csv"
    log = CSVCallback(path=str(path))
    log.log({'rate, "layer 1"': 0.5}, step=3)
    log.close()

    with path.open(encoding="utf-8", newline="") as file:
        assert list(csv.DictReader(file)) == [{"step": "3", 'rate, "layer 1"': "0.5"}]
