# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the JAX backend, the dense layer and the holonomic adapters without JAX

"""The JAX backend, the dense layer and the holonomic adapters without JAX.

An interpreter that sees every installed package but JAX runs the questions, so the
answers are the ones of a plain installation, also where JAX is installed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

#: Calls each function of the backend and builds the layer; prints what each one says.
USE_THE_BACKEND = """
import json
import numpy as np
from sc_neurocore.accel import jax_backend
from sc_neurocore.layers import JaxSCDenseLayer
functions = [name for name in jax_backend.__all__ if name.startswith("jax_")]
def told(call):
    try:
        call()
    except Exception as error:
        return [type(error).__name__, str(error)]
values = np.arange(3)
print(json.dumps({
    "has_jax": jax_backend.HAS_JAX,
    "kept": jax_backend.to_jax(values) is values and jax_backend.jnp is np,
    "host": jax_backend.to_host([1, 2]).tolist(),
    "paths": list(jax_backend.JAX_SURROGATE_PATHS),
    "functions": {name: told(getattr(jax_backend, name)) for name in functions if name != "jax_pack_bitstream"},
    "pack": told(lambda: jax_backend.jax_pack_bitstream(values)),
    "layer": told(lambda: JaxSCDenseLayer(n_neurons=2, n_inputs=2)),
}))
"""

#: Steps every holonomic adapter twice with the NumPy numbers of the same seed.
STEP_THE_ADAPTERS = """
import json
import numpy as np
from sc_neurocore.adapters.holonomic import _jax_compat, create_adapter
key = _jax_compat.make_rng(42)
first, second = _jax_compat.split_rng(key)
def after(layer):
    adapter = create_adapter(layer)
    return [np.asarray(adapter.step_jax(0.01)).tolist() for _ in range(2)]
print(json.dumps({
    "has_jax": _jax_compat.HAS_JAX,
    "keys": [key.tolist(), first.tolist(), second.tolist()],
    "uniform": _jax_compat.uniform(second, (4,), minval=2.0, maxval=3.0).tolist(),
    "normal": _jax_compat.normal(second, (4,)).tolist(),
    "unchanged": _jax_compat.maybe_jit(after) is after,
    "alike": [after(layer) == after(layer) for layer in range(1, 17)],
}))
"""


@pytest.fixture(scope="module")
def without_jax(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an interpreter with the installed packages except JAX."""
    root = tmp_path_factory.mktemp("without-jax") / "environment"
    return reduced_interpreter(root, withheld=["jax", "jaxlib"])


def test_the_backend_loads_and_every_function_names_what_is_missing(without_jax: Path) -> None:
    """Arrays pass through as NumPy arrays; what needs JAX refuses."""
    said = run_in_reduced_interpreter(without_jax, USE_THE_BACKEND)
    assert said["has_jax"] is False
    assert said["kept"] is True
    assert said["host"] == [1, 2]
    assert said["paths"] == ["custom_vjp", "legacy_stop_gradient"]
    missing = ["ImportError", "JAX is not installed. Install with: pip install sc-neurocore[jax]"]
    assert said["functions"] == dict.fromkeys(
        (
            "jax_vec_and",
            "jax_popcount",
            "jax_vec_mac",
            "jax_lif_step",
            "jax_forward_pass",
            "jax_surrogate_loss",
            "jax_surrogate_gradient_step",
        ),
        missing,
    )
    assert said["pack"] == ["SCDependencyError", "JAX is not available."]
    assert said["layer"] == ["SCDependencyError", "JAX is required for JaxSCDenseLayer."]


def test_the_holonomic_adapters_step_with_numpy(without_jax: Path) -> None:
    """The keys follow from the seed, so two adapters give the same steps."""
    said = run_in_reduced_interpreter(without_jax, STEP_THE_ADAPTERS)
    assert said["has_jax"] is False
    assert said["keys"] == [[0, 42], [0, 43], [0, 44]]
    assert len(set(said["uniform"])) == 4
    assert all(2.0 <= value < 3.0 for value in said["uniform"])
    assert len(set(said["normal"])) == 4
    assert said["unchanged"] is True
    assert said["alike"] == [True] * 16
