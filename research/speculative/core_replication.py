# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Copy of the library with a start script

"""A copy of the library in a folder of its own, with a script that starts from it."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import sc_neurocore

logger = logging.getLogger(__name__)

START_SCRIPT = """\
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sc_neurocore
from core_replication import VonNeumannProbe

p = VonNeumannProbe(probe_id={probe_id})
print(f"Probe {{p.probe_id}} runs with {{Path(sc_neurocore.__file__).parent}}")
"""


@dataclass
class VonNeumannProbe:
    """Copy the library and this module into another folder.

    Parameters
    ----------
    probe_id : int
        Number of the probe. The script in the copy starts the next one.
    """

    probe_id: int

    def replicate(self, destination_dir: str) -> None:
        """Write a copy that runs without the original.

        The folder gets the package ``sc_neurocore`` as it is imported here, this module and the
        script ``launch_probe.py``. Hidden folders and the results of builds are left out. Nothing
        is started.

        Parameters
        ----------
        destination_dir : str
            The working directory or a folder below it. It is made if it does not exist.

        Raises
        ------
        ValueError
            If the folder is outside the working directory or inside the library itself.
        FileExistsError
            If the folder already holds a package ``sc_neurocore``.
        OSError
            If the copy cannot be written.
        """
        destination = Path(destination_dir).resolve()
        if not destination.is_relative_to(Path.cwd().resolve()):
            raise ValueError("Destination must be within or below the current working directory.")
        source = Path(sc_neurocore.__file__).resolve().parent
        if destination.is_relative_to(source):
            raise ValueError("Destination must be outside the library that is copied.")

        logger.info("Probe %d: Replicating to %s...", self.probe_id, destination)
        try:
            shutil.copytree(
                source,
                destination / "sc_neurocore",
                ignore=shutil.ignore_patterns(".*", "__pycache__", "target"),
            )
            shutil.copyfile(__file__, destination / "core_replication.py")
            script = START_SCRIPT.format(probe_id=self.probe_id + 1)
            (destination / "launch_probe.py").write_text(script, encoding="utf-8")
        except OSError as exc:
            logger.error("Probe %d: Failed to copy to %s: %s", self.probe_id, destination, exc)
            raise
        logger.info("Probe %d: Success. New generation ready.", self.probe_id)
