# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Drawing of the desktop window on displays without OpenGL

"""Choose how Qt draws the Studio interface on the display that the application opened."""

from __future__ import annotations

import logging

from PySide6.QtGui import QOffscreenSurface, QOpenGLContext
from PySide6.QtQuick import QQuickWindow, QSGRendererInterface

_LOGGER = logging.getLogger(__name__)


def choose_rendering() -> None:
    """Let the processor draw the interface when Qt would need an OpenGL context it cannot get.

    The browser view draws through Qt Quick, which uses OpenGL on Linux and leaves the whole
    window black where the display has none, for example over a remote connection. Its software
    drawing needs no graphics interface. The choice counts for the whole application, so call
    this once, after the ``QApplication`` exists and before the first window. A drawing that
    does not use OpenGL, such as one selected with ``QSG_RHI_BACKEND``, stays as it is.
    """
    if QQuickWindow.graphicsApi() != QSGRendererInterface.GraphicsApi.OpenGL:
        return
    context = QOpenGLContext()
    surface = QOffscreenSurface()
    surface.create()
    if context.create() and context.makeCurrent(surface):
        context.doneCurrent()
        return
    QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.Software)
    _LOGGER.warning("The display offers no OpenGL. The processor draws the Studio window.")
