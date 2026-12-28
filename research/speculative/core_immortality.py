# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Saved weights and states of an agent

"""Keep the weights and states of an agent in a file and put them back later."""

from __future__ import annotations

import logging
import pickle
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

logger = logging.getLogger(__name__)


class _Agent(Protocol):
    """Anything that holds modules by name, such as ``CognitiveOrchestrator``."""

    @property
    def modules(self) -> Mapping[str, Any]:
        """Modules of the agent by name."""


class _SoulUnpickler(pickle.Unpickler):
    """Load plain values, arrays and the record itself, and refuse everything else."""

    _SAFE: ClassVar[dict[str, set[str]]] = {
        "builtins": {
            "list",
            "dict",
            "set",
            "tuple",
            "str",
            "int",
            "float",
            "bool",
            "bytes",
            "complex",
            "frozenset",
        },
        "collections": {"OrderedDict", "defaultdict"},
        "numpy": {"ndarray", "dtype", "float64", "float32", "int64", "int32", "array"},
        "numpy._core.multiarray": {"_reconstruct", "scalar"},
        "numpy._core.numeric": {"_frombuffer"},
        __name__: {"DigitalSoul"},
    }
    # Where the same things are now that files of NumPy 1 and of an earlier release name elsewhere.
    _MOVED: ClassVar[dict[str, str]] = {
        "numpy.core.multiarray": "numpy._core.multiarray",
        "numpy.core.numeric": "numpy._core.numeric",
        "sc_neurocore.core.immortality": __name__,
    }

    def find_class(self, module: str, name: str) -> Any:
        """Return a permitted type or function."""
        place = self._MOVED.get(module, module)
        if name in self._SAFE.get(place, ()):
            return super().find_class(place, name)
        raise pickle.UnpicklingError(f"Forbidden: {module}.{name}")


@dataclass
class DigitalSoul:
    """Hold copies of the weights and states of an agent's modules.

    Parameters
    ----------
    agent_id : str
        Name of the agent.
    state_data : dict of str to Any
        Copies, under the name of the module followed by ``_weights`` or ``_state``.
    """

    agent_id: str
    state_data: dict[str, Any] = field(default_factory=dict)

    def capture_agent(self, orchestrator: _Agent) -> None:
        """Copy what the modules hold now.

        Weights come from ``get_weights()`` or else from ``weights``, a state from ``get_state()``.
        A module without them is passed over.

        Parameters
        ----------
        orchestrator : object
            Holds the modules by name in ``modules``.
        """
        logger.info("Soul: Capturing state for Agent '%s'...", self.agent_id)
        for name, module in orchestrator.modules.items():
            if hasattr(module, "get_weights"):
                self.state_data[f"{name}_weights"] = deepcopy(module.get_weights())
            elif hasattr(module, "weights"):
                self.state_data[f"{name}_weights"] = deepcopy(module.weights)

            if hasattr(module, "get_state"):
                self.state_data[f"{name}_state"] = deepcopy(module.get_state())

        logger.info("Soul: Captured %d state components.", len(self.state_data))

    def save_soul(self, filepath: str) -> None:
        """Write the record to a file and replace a file of that name.

        Parameters
        ----------
        filepath : str
            Path of the file.

        Raises
        ------
        OSError
            If the file cannot be written.
        """
        try:
            with open(filepath, "wb") as f:
                pickle.dump(self, f)
        except OSError as exc:
            logger.error("Soul: Failed to save to %s: %s", filepath, exc)
            raise
        logger.info("Soul: Saved to %s", filepath)

    @classmethod
    def load_soul(cls, filepath: str) -> DigitalSoul:
        """Read a record from a file.

        Parameters
        ----------
        filepath : str
            Path of a file that :meth:`save_soul` wrote.

        Returns
        -------
        DigitalSoul
            The record.

        Raises
        ------
        OSError
            If the file cannot be read.
        pickle.UnpicklingError
            If the file names anything else than plain values, arrays and this class, or holds no
            record.
        """
        try:
            with open(filepath, "rb") as f:
                soul = _SoulUnpickler(f).load()
        except OSError as exc:
            logger.error("Soul: Failed to load from %s: %s", filepath, exc)
            raise
        if not isinstance(soul, cls):
            raise pickle.UnpicklingError(f"No record of an agent: {filepath}")
        return soul

    def reincarnate(self, orchestrator: _Agent) -> None:
        """Put copies of the record into the modules of the same names.

        Weights go to modules with an attribute ``weights``, whose packed copy is renewed if there
        is one. Of a state only the membrane voltage ``v`` is put back.

        Parameters
        ----------
        orchestrator : object
            Holds the modules by name in ``modules``.
        """
        logger.info("Soul: Reincarnating Agent '%s'...", self.agent_id)
        for name, module in orchestrator.modules.items():
            w_key = f"{name}_weights"
            s_key = f"{name}_state"

            if w_key in self.state_data:
                if hasattr(module, "weights"):
                    module.weights = deepcopy(self.state_data[w_key])
                if hasattr(module, "_refresh_packed_weights"):
                    module._refresh_packed_weights()

            if s_key in self.state_data:
                if hasattr(module, "v"):  # Typical for neurons
                    module.v = self.state_data[s_key].get("v", 0.0)
        logger.info("Soul: Reincarnation complete.")
