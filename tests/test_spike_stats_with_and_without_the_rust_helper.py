# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the spike statistics with and without their Rust helper

"""The spike statistics give the same values with the Rust helper and without it.

The helper ``spike_stats_core`` is built from its crate and laid beside the modules of an
installation, as a build of the package has it. ``SC_NEUROCORE_NO_RUST`` keeps a process of the
same installation from loading it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

import pytest

from tests.studio_linked_installation import linked_installation, run_in_installation
from tools.host_limits import time_limit

CRATE = Path(__file__).resolve().parents[1] / "crates/spike_stats_core"
PACKAGE = "analysis/spike_stats"
HELPER = f"spike_stats_core{sysconfig.get_config_var('EXT_SUFFIX')}"

PROGRAM = """
import json, sys
import numpy as np
from sc_neurocore.analysis.spike_stats import (
    approximate_entropy, event_synchronization, hunter_milton_similarity, kozachenko_leonenko_mi,
    lempel_ziv_complexity, multi_neuron_victor_purpura, permutation_entropy, sample_entropy,
    spike_distance, spike_sync, spike_train_entropy, van_rossum_distance, victor_purpura_distance,
)
rng = np.random.default_rng(23)
train, other = (rng.random((2, 400)) < 0.35).astype(np.int8)
x = rng.normal(size=200)
first, second, third = (np.sort(rng.random(size)) for size in (12, 17, 9))
values = {
    "approximate entropy": approximate_entropy(train),
    "Lempel-Ziv complexity": lempel_ziv_complexity(train),
    "permutation entropy": permutation_entropy(train),
    "sample entropy": sample_entropy(train),
    "sample entropy without a longer match": sample_entropy(np.array([0, 0, 1, 0, 0, 0])),
    "word entropy": spike_train_entropy(train, bin_size=2, word_length=5),
    "neighbour estimate": kozachenko_leonenko_mi(x, x + rng.normal(size=200)),
    "neighbour estimate of counts": kozachenko_leonenko_mi(train[:200], train[200:] + train[:200]),
    "event synchronisation": event_synchronization(train, other),
    "van Rossum": van_rossum_distance(train, other),
    "Victor-Purpura": victor_purpura_distance(first, second, 20.0),
    "SPIKE-distance": spike_distance(first, second),
    "SPIKE synchronisation": spike_sync(first, second),
    "Hunter-Milton": hunter_milton_similarity(first, second),
}
pairs = multi_neuron_victor_purpura([first, second, third], 20.0)
values |= {f"Victor-Purpura of {i} and {j}": float(pairs[i, j]) for i in range(3) for j in range(3)}
helper = "sc_neurocore.analysis.spike_stats.spike_stats_core"
print(json.dumps({"loaded": helper in sys.modules, "values": values}))
"""


@pytest.fixture(scope="module")
def installation(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the helper and lay out an installation that has it.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Maker of folders for the module.

    Returns
    -------
    Path
        The folder to import the package from.
    """
    if shutil.which("cargo") is None or not sys.platform.startswith("linux"):
        pytest.skip("the helper is built with cargo, and the test knows the library name of Linux")
    target = tmp_path_factory.mktemp("target")
    build = subprocess.run(
        ["cargo", "build", "--release", "--locked", "--target-dir", str(target)],
        cwd=CRATE,
        env={**os.environ, "PYO3_PYTHON": sys.executable},
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
        check=False,
    )
    assert build.returncode == 0, build.stderr
    source = linked_installation(
        tmp_path_factory.mktemp("installed"),
        real_files=[f"{PACKAGE}/__init__.py"],
        withheld=[f"{PACKAGE}/{HELPER}"],
    )
    built = target / "release" / "libspike_stats_core.so"
    shutil.copy2(built, source / "sc_neurocore" / PACKAGE / HELPER)
    return source


def _answer(installation: Path, no_rust: str) -> dict[str, Any]:
    """Run the program in a process of its own.

    Parameters
    ----------
    installation : Path
        The folder to import the package from.
    no_rust : str
        Value of ``SC_NEUROCORE_NO_RUST``.

    Returns
    -------
    dict[str, Any]
        Whether the process holds the helper, and the values.
    """
    environment = {"SC_NEUROCORE_NO_RUST": no_rust}
    return run_in_installation(installation, PROGRAM, environment=environment)


def test_the_rust_helper_changes_no_value(installation: Path) -> None:
    """Every measure that the helper takes over agrees to twelve digits with the Python code.

    Parameters
    ----------
    installation : Path
        The folder to import the package from.
    """
    with_helper, without = _answer(installation, ""), _answer(installation, "1")
    assert (with_helper["loaded"], without["loaded"]) == (True, False)
    assert len(without["values"]) == 23
    assert with_helper["values"] == pytest.approx(without["values"], rel=1e-12)
