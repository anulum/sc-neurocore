# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Choice of the backend of the stochastic forward pass

"""Choose the backend of the stochastic forward pass, with and without the engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sc_neurocore.accel import (
    available_backends,
    backend as backend_mod,
    get_backend,
    sc_forward,
)
from sc_neurocore.accel.backend import (
    NumpyBackend,
    RustBackend,
)
from tests.engine_requirement import require_engine
from tests.sc_forward_support import (
    _pack_weights,
)
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

_WITHOUT_THE_ENGINE = """
import json, sys
import numpy as np
from sc_neurocore.accel import available_backends, get_backend, sc_forward
packed, rates = json.loads(sys.argv[1])
try:
    refusal = get_backend("rust").name
except RuntimeError as error:
    refusal = str(error)
result = sc_forward(np.array(packed, dtype=np.uint64), np.array(rates), length=512)
print(json.dumps({
    "chosen": get_backend().name,
    "status": available_backends(),
    "refusal": refusal,
    "result": result.tolist(),
}))
"""


class TestBackendSelector:
    """NEU-SCPN.1 — get_backend / available_backends."""

    def test_auto_returns_known_backend(self) -> None:
        """The automatic choice is a known backend."""
        assert get_backend().name in backend_mod.PRIORITY

    def test_explicit_numpy(self) -> None:
        """Asking for NumPy gives the NumPy backend."""
        assert get_backend("numpy").name == "numpy"

    def test_unknown_name_rejected(self) -> None:
        """An unknown backend name is rejected."""
        with pytest.raises(ValueError, match="unknown backend"):
            get_backend("cuda")

    def test_unavailable_backend_raises(self) -> None:
        """A backend that is not available is reported."""
        # mojo is never implemented for this surface -> probe returns None.
        with pytest.raises(RuntimeError, match="not available"):
            get_backend("mojo")

    def test_available_backends_reports_numpy(self) -> None:
        """The availability report covers every backend and has NumPy."""
        status = available_backends()
        assert status["numpy"] is True
        assert set(status) == set(backend_mod.PRIORITY)

    def test_backend_instance_passed_through(self) -> None:
        """A backend instance is used as given."""
        packed = _pack_weights(np.array([[0.5]]), 256, seed=1)
        out = sc_forward(packed, np.array([0.5]), length=256, backend=NumpyBackend())
        assert out.shape == (1,)

    def test_an_installation_without_the_engine_uses_numpy(self, tmp_path: Path) -> None:
        """Where the engine is not installed, NumPy is chosen, reported and gives the same numbers."""
        weights = np.array([[0.25, 0.75], [0.5, 1.0]])
        rates = [0.5, 0.125]
        packed = _pack_weights(weights, 512, seed=3)
        python = reduced_interpreter(tmp_path / "plain", withheld=["sc-neurocore-engine"])
        plain = run_in_reduced_interpreter(
            python, _WITHOUT_THE_ENGINE, json.dumps([packed.tolist(), rates])
        )
        assert plain["chosen"] == "numpy"
        assert plain["status"] == {name: name == "numpy" for name in backend_mod.PRIORITY}
        assert plain["refusal"] == "backend 'rust' is not available in this environment"
        require_engine()
        assert get_backend().name == "rust"
        native = sc_forward(packed, np.array(rates), length=512, backend=RustBackend())
        assert plain["result"] == native.tolist()
