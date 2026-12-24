# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that the model cards describe the tracked weight files

"""Every tracked weight file has a model card that names its digest and its recorded results."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CARDS = ROOT / "docs" / "model_cards"
#: File types that hold the weights of a network.
WEIGHTS = {".ckpt", ".h5", ".keras", ".npz", ".onnx", ".pt", ".pth", ".safetensors", ".tflite"}
ROW = re.compile(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", re.M)


def _card_names() -> list[str]:
    """Return the names of the pages that describe a model."""
    return sorted(page.name for page in CARDS.glob("*.md") if page.name != "index.md")


def _tracked_weight_files() -> list[str]:
    """Return the weight files of the repository, without the recorded files of the tests."""
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return sorted(
        name
        for name in listed.stdout.split("\0")
        if Path(name).suffix.lower() in WEIGHTS and not name.startswith("tests/")
    )


def test_each_tracked_weight_file_is_in_exactly_one_card() -> None:
    """A new weight file needs a card, and a card names no file that is gone."""
    described = [path for name in _card_names() for path, _ in ROW.findall(_text(name))]
    assert sorted(described) == _tracked_weight_files()


@pytest.mark.parametrize("name", _card_names())
def test_a_card_states_the_digest_of_each_file(name: str) -> None:
    """The digest in the card is the one of the file, so a replaced file needs a new card."""
    rows = ROW.findall(_text(name))
    assert rows
    for path, digest in rows:
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


@pytest.mark.parametrize("name", _card_names())
def test_a_card_has_every_section_and_is_in_the_index(name: str) -> None:
    """Model, training, results, limits and licence are never left out."""
    headings = re.findall(r"^## (.+)$", _text(name), re.M)
    assert [heading for heading in headings if heading != "Use"] == [
        "Model",
        "Training",
        "Measured Results",
        "Limits",
        "Licence and Data",
    ]
    assert f"]({name})" in _text("index.md")


def test_the_digit_card_states_the_recorded_accuracy() -> None:
    """The accuracy of the longer training is the one in its record."""
    record = json.loads(
        (ROOT / "benchmarks/results/mnist_conv_accuracy_reproducibility.json").read_text("utf-8")
    )
    accuracy = record["result"]["best_test_accuracy_percent"]
    assert f"| Accuracy stated at training | 98.91 % | {accuracy:.2f} % |" in _text("mnist_conv.md")


def test_the_speech_card_states_the_recorded_results() -> None:
    """Each figure of the speech networks is the one in the record of its training run."""
    runs = ROOT / "results/vertex/director_ai_tim_20260506"
    records = [
        json.loads((runs / f"dcls_max_standard_lif_seed{seed}/config.json").read_text("utf-8"))
        for seed in (2, 4)
    ]
    card = _text("shd_delays.md")
    for label, field in (
        ("Validation accuracy of `best_rounded.safetensors`", "best_val_acc"),
        ("Test accuracy of `best_rounded.safetensors`", "best_fpga_deployable_after_round"),
        ("Test accuracy of `last.safetensors`", "last_test_at_sig_final_after_round"),
    ):
        first, second = (record[field] for record in records)
        assert f"| {label} | {first:.2f} % | {second:.2f} % |" in card


def _text(name: str) -> str:
    """Return the text of a page of the model cards."""
    return (CARDS / name).read_text(encoding="utf-8")
