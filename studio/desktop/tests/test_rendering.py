# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the choice between OpenGL and the processor for drawing

"""Ask real Qt processes which drawing they use on displays with and without OpenGL."""

from __future__ import annotations

import subprocess
import sys

import pytest

from sc_neurocore.studio.desktop.runtime import DesktopBackend
from tools.host_limits import time_limit

_PROGRAM = """
import logging
from PySide6.QtQuick import QQuickWindow
from PySide6.QtWidgets import QApplication
from sc_neurocore.studio.desktop.rendering import choose_rendering

logging.basicConfig(format="logged: %(message)s")
application = QApplication([])
choose_rendering()
print(QQuickWindow.sceneGraphBackend() or QQuickWindow.graphicsApi().name)
"""


@pytest.mark.parametrize(
    ("settings", "drawing", "logged"),
    [
        ({}, "OpenGL", 0),
        ({"QT_XCB_GL_INTEGRATION": "none"}, "software", 1),
        ({"QT_XCB_GL_INTEGRATION": "none", "QSG_RHI_BACKEND": "vulkan"}, "Vulkan", 0),
    ],
    ids=["with-opengl", "without-opengl", "another-interface-selected"],
)
def test_the_processor_draws_only_where_opengl_is_needed_and_missing(
    desktop_backend: DesktopBackend, settings: dict[str, str], drawing: str, logged: int
) -> None:
    """The display decides, and a drawing without OpenGL that was asked for stays.

    Parameters
    ----------
    desktop_backend : DesktopBackend
        Owner of the private environment in which the process runs.
    settings : dict[str, str]
        Qt's own settings for the display and the drawing.
    drawing : str
        Drawing that Qt Quick uses for the first window after the choice.
    logged : int
        How often the choice of the processor is written to the log.
    """
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _PROGRAM],
        env={**desktop_backend.environ, **settings},
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [drawing]
    message = "logged: The display offers no OpenGL. The processor draws the Studio window."
    assert result.stderr.splitlines().count(message) == logged
