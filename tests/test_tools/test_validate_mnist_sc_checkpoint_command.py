# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The command that compares a network with its stochastic readout

"""Start the MNIST checkpoint validator on a small network and two images."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

pytest.importorskip("torch")

import torch

from sc_neurocore.security.tensor_archive import save_tensor_checkpoint
from sc_neurocore.training.snn_modules import ConvSpikingNet
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = "conv_spiking_net_best.safetensors"


@pytest.fixture
def workplace(tmp_path: Path) -> Path:
    """Return a folder with an untrained network and one image under two labels."""
    torch.manual_seed(5)
    save_tensor_checkpoint(ConvSpikingNet(n_output=10).state_dict(), tmp_path / DEFAULT)
    raw = tmp_path / "data/MNIST/raw"
    raw.mkdir(parents=True)
    image = bytes(range(0, 256, 4)) * 12 + bytes(16)
    (raw / "t10k-images-idx3-ubyte").write_bytes(struct.pack(">IIII", 2051, 2, 28, 28) + image * 2)
    (raw / "t10k-labels-idx1-ubyte").write_bytes(struct.pack(">II", 2049, 2) + bytes([3, 4]))
    return tmp_path


@pytest.mark.parametrize(("least_accuracy", "code"), [("0", 0), ("1", 1)])
def test_the_command_reads_the_released_checkpoint_name(
    workplace: Path, least_accuracy: str, code: int
) -> None:
    """Without ``--checkpoint`` the released file is read, and the code tells what it reached."""
    digest = hashlib.sha256((workplace / DEFAULT).read_bytes()).hexdigest()
    paths = [str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH", "")]
    settings = {
        "--checkpoint-sha256": digest,
        "--dataset-loader": "idx",
        "--samples": "2",
        "--timesteps": "1",
        "--bitstream-length": "64",
        "--min-sc-accuracy": least_accuracy,
        "--min-agreement": "0",
        "--output-json": "out/result.json",
    }
    result = subprocess.run(
        [sys.executable, "-m", "tools.validate_mnist_sc_checkpoint"]
        + [part for setting in settings.items() for part in setting],
        cwd=workplace,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert result.returncode == code, result.stderr
    printed = json.loads(result.stdout)
    assert printed == json.loads((workplace / "out/result.json").read_bytes())
    assert printed["checkpoint"] == DEFAULT
    assert printed["passed"] is (code == 0)
    # one image under two labels: at most one of the two can be named rightly
    assert printed["sc_final_readout_accuracy"] in {0.0, 0.5}
