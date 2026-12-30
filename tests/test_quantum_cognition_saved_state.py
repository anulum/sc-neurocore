# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — saved state of the learning brain
"""Hold a saved brain to being whole, and a restored one to being the same.

The state file is the only copy of what a brain has learned. A write that ends
early has to leave the file before it, and a restored brain has to hold every
value the file has.
"""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.quantum_cognition.content_indexer import ContentChunk
from sc_neurocore.quantum_cognition.gotm_brain import GOTMBrain
from sc_neurocore.quantum_cognition.spin_pool import SpinCouplingTensor
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[1]
_SAVE_UNDER_A_LIMIT = (
    "import resource, sys\n"
    "from sc_neurocore.quantum_cognition.gotm_brain import GOTMBrain\n"
    "brain = GOTMBrain(n_neurons=8)\n"
    "limits = resource.getrlimit(resource.RLIMIT_FSIZE)\n"
    "resource.setrlimit(resource.RLIMIT_FSIZE, (512, limits[1]))\n"
    "try:\n"
    "    brain.save_state(sys.argv[1])\n"
    "except OSError as refusal:\n"
    "    print(refusal.errno)\n"
    "finally:\n"
    # The child still has to write its coverage data at exit.
    "    resource.setrlimit(resource.RLIMIT_FSIZE, limits)\n"
)


def _taught(steps: int = 40) -> GOTMBrain:
    """Return a brain that has fired and whose spin pool has left the product state."""
    brain = GOTMBrain(n_neurons=8, seed=3)
    one_axis = np.diag([0.7, 0.0, 0.0])
    couplings = [SpinCouplingTensor(0, 1, one_axis), SpinCouplingTensor(3, 4, one_axis)]
    brain.pool.evolve_exact(couplings, 0.4)
    vectors = np.random.default_rng(5).random((steps, 8))
    for index, vector in enumerate(vectors):
        brain.learn_step(ContentChunk("R", "a.md", index, f"page {index}", "markdown", 1.2), vector)
    return brain


def test_a_write_that_ends_early_leaves_the_state_before_it(tmp_path: Path) -> None:
    """A full device costs the newest cycle, not everything learned until then."""
    pytest.importorskip("resource", reason="the limit of a file is a facility of POSIX systems")
    state_file = tmp_path / "state.json"
    _taught().save_state(str(state_file))
    before = state_file.read_bytes()

    written = subprocess.run(
        [sys.executable, "-c", _SAVE_UNDER_A_LIMIT, str(state_file)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(_ROOT / "src"), str(_ROOT)])},
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(60),
    )

    assert written.stdout.strip() == str(errno.EFBIG), written.stdout
    assert state_file.read_bytes() == before
    assert [path.name for path in tmp_path.iterdir()] == ["state.json"]


def test_a_state_behind_a_link_is_written_where_the_link_points(tmp_path: Path) -> None:
    """Saving keeps the link and replaces the file it names."""
    target = tmp_path / "store" / "state.json"
    target.parent.mkdir()
    target.write_text("{}", encoding="utf-8")
    link = tmp_path / "state.json"
    link.symlink_to(target)

    _taught().save_state(str(link))

    assert link.is_symlink()
    assert json.loads(target.read_text(encoding="utf-8"))["total_steps"] == 40


def test_a_restored_brain_is_the_saved_one(tmp_path: Path) -> None:
    """Neurons, spin pool and history come back, and the next save writes the same file."""
    brain = _taught()
    brain.save_state(str(tmp_path / "first.json"))
    restored = GOTMBrain(n_neurons=8, seed=3)
    restored.load_state(str(tmp_path / "first.json"))

    assert brain.get_learning_state()["total_spikes"] > 0
    assert restored.get_history() == brain.get_history()
    assert [neuron.get_state() for neuron in restored.neurons] == [
        neuron.get_state() for neuron in brain.neurons
    ]
    for kept, saved in zip(restored.pool.tensors, brain.pool.tensors, strict=True):
        np.testing.assert_array_equal(kept, saved)
    restored.save_state(str(tmp_path / "second.json"))
    assert (tmp_path / "second.json").read_bytes() == (tmp_path / "first.json").read_bytes()


@pytest.mark.skipif(os.name != "posix", reason="permission bits are a facility of POSIX systems")
@pytest.mark.parametrize("mode", [0o600, 0o664])
def test_a_saved_file_keeps_its_permissions(mode: int, tmp_path: Path) -> None:
    """A file that others may not read stays closed to them, and a shared one stays shared."""
    state_file = tmp_path / "state.json"
    state_file.write_text("{}", encoding="utf-8")
    state_file.chmod(mode)
    _taught().save_state(str(state_file))
    assert stat.S_IMODE(state_file.stat().st_mode) == mode
    assert json.loads(state_file.read_text(encoding="utf-8"))["total_steps"] == 40


@pytest.mark.parametrize(
    ("part", "value", "refusal"),
    [
        ("neuron_states", [{}] * 3, "3 neurons, brain has 8"),
        ("neuron_states", [{"Vm": "high"}] * 8, "could not convert string to float"),
        ("generator_state", {"bit_generator": "MT19937"}, "PCG64"),
        ("history", [{"step": 1}], "directive"),
        ("total_steps", None, "NoneType"),
        ("pool_state", {"tensors": ["cut"]}, "complex"),
    ],
    ids=["few neurons", "a neuron", "the generator", "the history", "the steps", "the pool"],
)
def test_a_state_with_a_faulty_part_is_refused_and_changes_nothing(
    part: str, value: object, refusal: str, tmp_path: Path
) -> None:
    """The brain that was asked to load it writes the same file as before."""
    state_file, before, after = (tmp_path / f"{name}.json" for name in ("state", "old", "new"))
    _taught().save_state(str(state_file))
    state = json.loads(state_file.read_text(encoding="utf-8"))
    state_file.write_text(json.dumps(state | {part: value}), encoding="utf-8")
    brain = _taught(steps=7)
    brain.save_state(str(before))

    with pytest.raises((ValueError, TypeError, LookupError), match=refusal):
        brain.load_state(str(state_file))

    brain.save_state(str(after))
    assert after.read_bytes() == before.read_bytes()
