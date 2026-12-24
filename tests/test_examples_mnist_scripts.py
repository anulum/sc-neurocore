# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Runs of the MNIST scripts on a small data set

"""The MNIST tool and examples run to their last line.

The data set is written in the format of MNIST: 64 training and 100 test images, a bright
bar whose place says the digit.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def workplace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the data set where the scripts look for it."""
    folder = tmp_path_factory.mktemp("mnist")
    raw = folder / "data" / "MNIST" / "raw"
    raw.mkdir(parents=True)
    generator = np.random.default_rng(9)
    for part, count in (("train", 64), ("t10k", 100)):
        labels = np.arange(count, dtype=np.uint8) % 10
        images = generator.integers(0, 60, size=(count, 28, 28), dtype=np.uint8)
        for image, label in zip(images, labels, strict=True):
            image[4:24, 2 * label + 3 : 2 * label + 6] = 255
        sizes = np.array([count, 28, 28], dtype=">u4").tobytes()
        (raw / f"{part}-images-idx3-ubyte").write_bytes(b"\0\0\x08\x03" + sizes + images.tobytes())
        (raw / f"{part}-labels-idx1-ubyte").write_bytes(
            b"\0\0\x08\x01" + sizes[:4] + labels.tobytes()
        )
    return folder


def _run(folder: Path, script: str, *arguments: str) -> str:
    """Run a script of the repository in ``folder`` and return what it prints."""
    path = os.pathsep.join([str(ROOT / "src"), *filter(None, [os.environ.get("PYTHONPATH")])])
    completed = subprocess.run(
        [sys.executable, str(ROOT / script), *arguments],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    return completed.stdout


def test_the_example_reads_what_the_training_tool_saved(workplace: Path) -> None:
    """A checkpoint of the tool passes the checks of the example and classifies images."""
    output = workplace / "weights" / "conv_spiking_net_mnist.safetensors"
    printed = _run(
        workplace,
        "tools/train_pretrained_mnist.py",
        *("--epochs", "1", "--timesteps", "3", "--batch-size", "32", "--output", str(output)),
    )
    assert "SC export: 4 weight matrices" in printed

    saved = load_file(output)
    shapes = [(32, 25), (64, 800), (128, 1024), (10, 128)]
    assert [tuple(saved[f"sc_weights.{i}"].shape) for i in range(4)] == shapes

    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    printed = _run(
        workplace,
        "examples/12_load_pretrained_model.py",
        *("--weights-dir", str(output.parent), "--checkpoint-sha256", digest),
    )
    assert "Inference on 100 test images" in printed
    for number, shape in enumerate(shapes):
        assert f"SC weight {number}: shape={shape}, range=[0.000, 1.000]" in printed


def test_a_wrong_output_name_is_refused_before_the_training(tmp_path: Path) -> None:
    """The folder holds no data set, so the refusal comes before anything is read or trained."""
    path = os.pathsep.join([str(ROOT / "src"), *filter(None, [os.environ.get("PYTHONPATH")])])
    completed = subprocess.run(
        [
            *(sys.executable, str(ROOT / "tools/train_pretrained_mnist.py")),
            *("--output", "build/mnist/conv_spiking_net_mnist.pt"),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        check=False,
    )
    assert completed.returncode == 2
    assert completed.stderr.endswith("error: --output must end in .safetensors\n")
    assert completed.stdout == ""
    assert list(tmp_path.iterdir()) == []


def test_the_shipped_checkpoint_is_exported(workplace: Path) -> None:
    """The example runs with the checkpoint and the digest that the repository holds."""
    matrix = json.loads((ROOT / "security/model_data_license_matrix.json").read_bytes())
    (digest,) = [
        entry["provenance"]["sha256"]
        for entry in matrix["entries"]
        if entry["entry_id"] == "model_weights/conv-spiking-net-mnist"
    ]

    printed = _run(workplace, "examples/12_load_pretrained_model.py", "--checkpoint-sha256", digest)

    assert "Loaded ConvSpikingNet (test accuracy: 98.9%)" in printed
    assert "SC weight 3: shape=(10, 128), range=[0.000, 1.000]" in printed


@pytest.mark.parametrize(
    ("script", "line"),
    [
        ("examples/mnist_surrogate/train.py", "Layer 0: (128, 784)"),
        ("examples/train_mnist.py", "SC weight export: 3 layers"),
    ],
)
def test_a_training_example_ends_with_the_export(workplace: Path, script: str, line: str) -> None:
    """The example trains for one epoch and prints the exported layers."""
    assert line in _run(workplace, script, "--epochs", "1", "--timesteps", "3")
