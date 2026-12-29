# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The SHD cosimulation commands and bundles that do not fit
"""The three SHD cosimulation commands simulate a whole bundle or refuse it.

Every command runs as its own process on real ``.npz`` files, on the integer network of the
repository and, for the accepted bundle, on the core in Icarus Verilog.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import numpy.typing as npt
import pytest

from tools import shd_int_reference as ref
from tools.host_limits import time_limit
from tools.shd_recording_bundle import load_recording_bundle

ROOT = Path(__file__).resolve().parents[2]
NETWORK = ROOT / "hdl" / "fixtures" / "shd_int_network.json"
COMMANDS = ("cosim_shd_event_core", "cosim_shd_event_axi", "cosim_shd_int_core")

Arrays = dict[str, npt.NDArray[np.generic]]


def _bundle() -> Arrays:
    """Return six time steps that make two recordings of four and two steps."""
    frames = np.random.default_rng(5).integers(0, 2, (6, ref.N_INPUT))
    return {
        "frames": frames,
        "lengths": np.array([4, 2]),
        "labels": np.array([0, 1]),
    }


def _write(path: Path, arrays: Arrays) -> Path:
    """Write the arrays as an ``.npz`` file and return its path."""
    np.savez(path, allow_pickle=False, **arrays)
    return path


def _run(command: str, bundle: Path) -> subprocess.CompletedProcess[str]:
    """Run one command on the network of the repository and the bundle."""
    limit = time_limit(600)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            f"tools.{command}",
            str(NETWORK),
            str(bundle),
            "--timeout-seconds",
            str(limit),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=3 * limit,
    )


@pytest.mark.parametrize("command", COMMANDS)
def test_a_whole_bundle_is_simulated(command: str, tmp_path: Path) -> None:
    """Every recording runs on the core and gives the answer of the reference."""
    arrays = _bundle()
    net = ref.IntNetwork.from_json(NETWORK.read_text(encoding="utf-8"))
    parts = (arrays["frames"][:4], arrays["frames"][4:])
    arrays["labels"] = np.array([int(np.argmax(ref.run(net, part))) for part in parts])
    done = _run(command, _write(tmp_path / "whole.npz", arrays))
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["samples"] == 2
    assert report["accumulator_mismatches"] == 0
    assert report["rtl_correct"] == 2


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize(
    ("lengths", "sum_of_lengths"),
    [([4, 3], 7), ([4, 1], 5)],
    ids=["time-steps-missing", "time-steps-left-over"],
)
def test_lengths_that_do_not_fit_the_frames_are_refused(
    command: str, lengths: list[int], sum_of_lengths: int, tmp_path: Path
) -> None:
    """A bundle that is cut short, or has steps left over, ends with status 2 and a reason."""
    bundle = _write(tmp_path / "wrong.npz", {**_bundle(), "lengths": np.array(lengths)})
    done = _run(command, bundle)
    assert done.returncode == 2
    assert done.stdout == ""
    assert (
        f"{bundle}: the lengths add up to {sum_of_lengths} time steps, frames holds 6"
        in done.stderr
    )


def test_recordings_keep_their_order_and_values(tmp_path: Path) -> None:
    """The reader returns every time step once, split at the lengths."""
    arrays = _bundle()
    recordings, labels = load_recording_bundle(_write(tmp_path / "whole.npz", arrays))
    assert [recording.shape for recording in recordings] == [(4, 140), (2, 140)]
    np.testing.assert_array_equal(np.concatenate(recordings), arrays["frames"])
    assert labels.tolist() == [0, 1]


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"frames": np.zeros((6, 139), dtype=np.int64)}, r"got int64 \(6, 139\)"),
        ({"frames": np.zeros(6, dtype=np.int64)}, r"got int64 \(6,\)"),
        ({"frames": np.full((6, 140), 0.5)}, r"whole numbers of shape \(time steps, 140\)"),
        ({"lengths": np.array([4.0, 2.0])}, "lengths must be a list of whole numbers"),
        ({"labels": np.array([[0, 1]])}, r"labels must be a list .* got int64 \(1, 2\)"),
        ({"labels": np.array([0])}, "2 lengths do not fit 1 labels"),
        (
            {
                "frames": np.zeros((0, 140), dtype=np.int64),
                "lengths": np.zeros(0, dtype=np.int64),
                "labels": np.zeros(0, dtype=np.int64),
            },
            "the bundle holds no recording",
        ),
        ({"lengths": np.array([6, 0])}, r"recording 1 has length 0, outside 1\.\.1024"),
        ({"lengths": np.array([7, -1])}, "recording 1 has length -1"),
        ({"lengths": np.array([1025, 2])}, "recording 0 has length 1025"),
    ],
)
def test_arrays_of_another_kind_or_shape_are_refused(
    changed: Arrays, reason: str, tmp_path: Path
) -> None:
    """Every array has to be what the bundle promises, and the message says which is not."""
    bundle = _write(tmp_path / "wrong.npz", {**_bundle(), **changed})
    with pytest.raises(ValueError, match=reason):
        load_recording_bundle(bundle)


def test_a_file_without_the_three_arrays_is_refused(tmp_path: Path) -> None:
    """A bundle without an array, or a file with a single one, is named as such."""
    arrays = _bundle()
    del arrays["labels"], arrays["lengths"]
    with pytest.raises(ValueError, match="part.npz has no array named lengths, labels"):
        load_recording_bundle(_write(tmp_path / "part.npz", arrays))
    np.save(tmp_path / "single.npy", arrays["frames"])
    with pytest.raises(ValueError, match="single.npy holds one array"):
        load_recording_bundle(tmp_path / "single.npy")


@pytest.mark.parametrize(
    "damage", ["empty", "cut short", "changed", "changed inside a compression"]
)
def test_a_damaged_file_is_refused_like_every_other_bundle(damage: str, tmp_path: Path) -> None:
    """A download that broke off, or a byte that changed, gives a reason and no traceback."""
    bundle = tmp_path / "damaged.npz"
    arrays = _bundle()
    if damage == "changed inside a compression":
        np.savez_compressed(bundle, allow_pickle=False, **arrays)
    else:
        _write(bundle, arrays)
    data = bytearray(bundle.read_bytes())
    if damage == "empty":
        data.clear()
    elif damage == "cut short":
        del data[len(data) // 2 :]
    else:
        # Byte 200 lies inside the first entry of the archive.
        data[200] ^= 0xFF
    bundle.write_bytes(data)
    with pytest.raises(ValueError, match="^damaged.npz is damaged: "):
        load_recording_bundle(bundle)


def test_the_command_names_a_damaged_file(tmp_path: Path) -> None:
    """The command ends like for every refused bundle, with status 2."""
    bundle = _write(tmp_path / "broken.npz", _bundle())
    bundle.write_bytes(bundle.read_bytes()[:100])
    ended = _run(COMMANDS[0], bundle)
    assert ended.returncode == 2
    assert "broken.npz is damaged" in ended.stderr
    assert "Traceback" not in ended.stderr
