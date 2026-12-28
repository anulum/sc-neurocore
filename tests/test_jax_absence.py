# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the JAX backend, the dense layer and the holonomic adapters without JAX

"""The JAX backend, the dense layer and the holonomic adapters without JAX.

An interpreter that sees every installed package but JAX runs the questions, so the
answers are the ones of a plain installation, also where JAX is installed. A second
one has JAX, but JAX refuses to load.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.util import find_spec
from pathlib import Path
from typing import Any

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
        return [type(error).__name__, str(error), type(error.__cause__).__name__]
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


#: Asks for the JAX variant of the Brunel network; the folder of the benchmarks is the argument.
RUN_THE_BENCHMARK_VARIANT = """
import json, sys
sys.path.insert(0, sys.argv[1])
import snn_comparison
result = snn_comparison.run_v15_jax(snn_comparison.BrunelParams(n_exc=8, n_inh=2, sim_ms=1.0))
print(json.dumps({"status": result.status, "reason": result.reason}))
"""
BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"

#: Imports JAX alone and prints what that raises.
IMPORT_JAX = """
import json
try:
    import jax.numpy
except Exception as error:
    print(json.dumps({"raised": type(error).__name__}))
"""

#: The functions that take arrays of JAX and are replaced where there is no JAX.
FUNCTIONS = (
    "jax_vec_and",
    "jax_popcount",
    "jax_vec_mac",
    "jax_lif_step",
    "jax_forward_pass",
    "jax_surrogate_loss",
    "jax_surrogate_gradient_step",
)


@pytest.fixture(scope="module")
def without_jax(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an interpreter with the installed packages except JAX."""
    root = tmp_path_factory.mktemp("without-jax") / "environment"
    return reduced_interpreter(root, withheld=["jax", "jaxlib"])


@dataclass(frozen=True)
class BrokenJax:
    """An installed JAX that does not load.

    Attributes
    ----------
    environment : dict[str, str]
        Setting with which its import fails.
    raised : str
        Class of the error that the import raises.
    """

    environment: dict[str, str]
    raised: str

    def run(self, script: str, *arguments: str) -> dict[str, Any]:
        """Run *script* with this interpreter and return what it printed."""
        return run_in_reduced_interpreter(
            Path(sys.executable), script, *arguments, environment=self.environment
        )


@pytest.fixture(scope="module")
def broken_jax() -> BrokenJax:
    """Return the installed JAX with a setting that it does not accept."""
    if find_spec("jax") is None:
        pytest.skip("JAX is not installed")
    environment = {"JAX_ENABLE_X64": "neither"}
    raised = BrokenJax(environment, "").run(IMPORT_JAX)["raised"]
    assert raised not in ("ImportError", "ModuleNotFoundError")
    return BrokenJax(environment, raised)


def test_the_backend_loads_and_every_function_names_what_is_missing(without_jax: Path) -> None:
    """Arrays pass through as NumPy arrays; what needs JAX refuses."""
    said = run_in_reduced_interpreter(without_jax, USE_THE_BACKEND)
    assert said["has_jax"] is False
    assert said["kept"] is True
    assert said["host"] == [1, 2]
    assert said["paths"] == ["custom_vjp", "legacy_stop_gradient"]
    missing = "JAX is not installed. Install with: pip install sc-neurocore[jax]"
    cause = "ModuleNotFoundError"
    assert said["functions"] == dict.fromkeys(FUNCTIONS, ["ImportError", missing, cause])
    assert said["pack"] == ["SCDependencyError", f"jax_pack_bitstream needs JAX. {missing}", cause]
    assert said["layer"] == ["SCDependencyError", f"JaxSCDenseLayer needs JAX. {missing}", cause]


def test_a_jax_that_does_not_load_is_not_called_missing(broken_jax: BrokenJax) -> None:
    """The advice to install it would not help; the cause is the error of JAX."""
    said = broken_jax.run(USE_THE_BACKEND)
    raised = broken_jax.raised
    assert said["has_jax"] is False
    assert said["kept"] is True
    broken = "JAX is installed but cannot be loaded on this host; the cause of this error says why"
    assert said["functions"] == dict.fromkeys(FUNCTIONS, ["ImportError", broken, raised])
    assert said["pack"] == ["SCDependencyError", f"jax_pack_bitstream needs JAX. {broken}", raised]
    assert said["layer"] == ["SCDependencyError", f"JaxSCDenseLayer needs JAX. {broken}", raised]


def test_a_jax_with_a_damaged_module_is_not_called_missing(tmp_path: Path) -> None:
    """Its native module is empty here, which the loader reports as an ImportError as well."""
    environment = tmp_path / "environment"
    python = reduced_interpreter(environment, withheld=["jax", "jaxlib"])
    (site_packages,) = environment.glob("lib/python*/site-packages")
    (site_packages / "jax").mkdir()
    (site_packages / "jax" / "__init__.py").write_text("from jax import _native\n")
    (site_packages / "jax" / f"_native{EXTENSION_SUFFIXES[0]}").touch()
    said = run_in_reduced_interpreter(python, USE_THE_BACKEND)
    broken = "JAX is installed but cannot be loaded on this host; the cause of this error says why"
    assert said["layer"] == [
        "SCDependencyError",
        f"JaxSCDenseLayer needs JAX. {broken}",
        "ImportError",
    ]
    assert run_in_reduced_interpreter(python, RUN_THE_BENCHMARK_VARIANT, str(BENCHMARKS)) == {
        "status": "skipped",
        "reason": "JAX does not load on this host",
    }


def test_the_benchmark_variant_says_that_jax_is_missing(without_jax: Path) -> None:
    """The variant is skipped, not failed."""
    assert run_in_reduced_interpreter(without_jax, RUN_THE_BENCHMARK_VARIANT, str(BENCHMARKS)) == {
        "status": "skipped",
        "reason": "JAX not installed",
    }


def test_the_holonomic_adapters_step_with_numpy(without_jax: Path) -> None:
    """The keys follow from the seed, so two adapters give the same steps."""
    check_the_steps_with_numpy(run_in_reduced_interpreter(without_jax, STEP_THE_ADAPTERS))


def test_the_holonomic_adapters_step_with_numpy_where_jax_does_not_load(
    broken_jax: BrokenJax,
) -> None:
    """A JAX that does not load is the same to them as none."""
    check_the_steps_with_numpy(broken_jax.run(STEP_THE_ADAPTERS))


def check_the_steps_with_numpy(said: dict[str, Any]) -> None:
    """Compare the answers of ``STEP_THE_ADAPTERS`` with the ones of NumPy."""
    assert said["has_jax"] is False
    assert said["keys"] == [[0, 42], [0, 43], [0, 44]]
    assert len(set(said["uniform"])) == 4
    assert all(2.0 <= value < 3.0 for value in said["uniform"])
    assert len(set(said["normal"])) == 4
    assert said["unchanged"] is True
    assert said["alike"] == [True] * 16
