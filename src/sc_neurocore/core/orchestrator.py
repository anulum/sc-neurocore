# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Central Orchestrator for sc-neurocore Agents

"""TensorStream-aware orchestrator for sequencing registered processing modules."""

from __future__ import annotations

from typing import Any, Optional
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict
from .tensor_stream import TensorStream

logger = logging.getLogger(__name__)


@dataclass
class CognitiveOrchestrator:
    """Central orchestrator that sequences registered modules into a pipeline.

    Connects disparate processing modules and routes a :class:`TensorStream`
    through them in execution order.

    Attributes
    ----------
    modules : Dict[str, Any], default=field(default_factory=dict)
        Modules by name, each with a method ``forward`` or ``step``.
    active_goals : List[str], default=field(default_factory=list)
        Goals noted by an ensemble. The pipeline does not read them.
    attention_focus : Optional[str], default=None
        Module noted by :meth:`set_attention`. The pipeline does not read it either.
    """

    modules: Dict[str, Any] = field(default_factory=dict)
    active_goals: List[str] = field(default_factory=list)
    attention_focus: Optional[str] = None

    def register_module(self, name: str, module_obj: Any) -> None:
        """Register a named module object for later pipeline execution."""
        self.modules[name] = module_obj

    def set_attention(self, module_name: str) -> None:
        """Note a registered module as the focus; another name changes nothing."""
        if module_name in self.modules:
            self.attention_focus = module_name
            logger.info("Orchestrator: Attention focused on '%s'.", module_name)

    def execute_pipeline(self, pipeline: List[str], initial_input: TensorStream) -> TensorStream:
        """Execute a sequence of modules, handling TensorStream conversions.

        Parameters
        ----------
        pipeline : List[str]
            Ordered module names to execute; unknown names are skipped.
        initial_input : TensorStream
            Input stream fed to the first module in the pipeline.

        Returns
        -------
        TensorStream
            The stream produced by the final executed module.

        Raises
        ------
        TypeError
            A module has neither ``forward`` nor ``step``, or its ``forward`` returned nothing.
            Its input would otherwise go on as if it had been its output.
        """
        current_stream = initial_input

        for module_name in pipeline:
            if module_name not in self.modules:
                logger.warning("Module %s not found.", module_name)
                continue

            module = self.modules[module_name]

            # Smart dispatch based on module type/method
            if hasattr(module, "forward"):
                # Many layers use 'forward'
                # Check what input it expects (rough heuristic)
                if "Quantum" in module.__class__.__name__:
                    input_data = current_stream.to_bitstream()
                else:
                    input_data = current_stream.to_prob()

                output_data = module.forward(input_data)

                current_stream = _as_stream(module_name, output_data)

            elif hasattr(module, "step"):
                # Simple neurons or CPGs
                # Process scalar or vector step
                val = current_stream.to_prob()
                if isinstance(val, np.ndarray) and val.ndim > 0:
                    res = np.array([module.step(v) for v in val.flatten()]).reshape(val.shape)
                else:
                    res = module.step(val)
                current_stream = TensorStream.from_prob(res)

            else:
                raise TypeError(f"module {module_name!r} has neither forward nor step")

        return current_stream


def _as_stream(module_name: str, output: Any) -> TensorStream:
    """Return the output of a module as a stream in the domain that its type tells."""
    if isinstance(output, TensorStream):
        return output
    if output is None:
        raise TypeError(f"forward of module {module_name!r} returned nothing")
    data = np.asarray(output)
    if np.iscomplexobj(data):
        return TensorStream(data, "quantum")
    return TensorStream(data, "bitstream" if data.dtype == np.uint8 else "prob")
