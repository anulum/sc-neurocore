# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the engine lane of the resonate-and-fire model without an engine

"""The lane of the compiled engine is refused where the engine is absent."""

from __future__ import annotations

import pytest

from sc_neurocore.accel import resonate_and_fire as backends


def test_native_runner_rechecks_rust_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    """The choice of the runner repeats the check of the availability."""
    monkeypatch.setattr(backends, "_engine_simulate", None)
    with pytest.raises(RuntimeError, match="Rust resonate-and-fire backend is unavailable"):
        backends._native_runner("rust")
