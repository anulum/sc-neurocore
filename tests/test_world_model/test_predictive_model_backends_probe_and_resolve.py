# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (probe_and_resolve) from former test_predictive_model_backends.py

"""The automatic choice of a Kalman-filter backend when there is none at all."""

from __future__ import annotations

import pytest
from sc_neurocore.world_model import (
    _lgssm_backends as backends,
)


def test_auto_resolution_fails_closed_if_even_python_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic resolution fails closed when no backend is available."""
    monkeypatch.setattr(
        backends,
        "probe_backend",
        lambda _backend: (False, "missing"),
    )
    with pytest.raises(RuntimeError, match="no executable LGSSM backend"):
        backends.resolve_backend("auto")
