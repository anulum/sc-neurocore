# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Framework integrations (Lava/Loihi, etc.)

"""Framework integrations (Lava/Loihi, etc.).

Always importable:
- ``HAS_LAVA``           — bool flag, True when ``lava-nc`` is on the path
- ``LoihiNetworkConfig`` — dataclass of an integer layer
- ``loihi_layer_step``   — one step of such a layer
- ``SCtoLavaConverter``  — dense layer or trained network → ``LoihiNetworkConfig``
- ``export_weights_loihi`` — SC ``[0, 1]`` weights → signed integers
- ``loihi_threshold_from_sc`` — SC normalised threshold → integer

Importable only when ``HAS_LAVA`` is True, that is when ``lava-nc`` is
installed (``lava-nc`` supports only Python 3.10, below this package's floor):
- ``SCDenseProcess``  — Lava ``Process`` wrapping an SC dense layer
- ``PySCDenseModel``  — Loihi-protocol Python model implementation

Direct imports of ``SCDenseProcess`` / ``PySCDenseModel`` from this
package raise ``ImportError`` when ``lava-nc`` is missing — callers
should branch on ``HAS_LAVA`` first.
"""

from .lava_bridge import HAS_LAVA
from .loihi_conversion import SCtoLavaConverter, export_weights_loihi, loihi_threshold_from_sc
from .loihi_layer import LoihiNetworkConfig, loihi_layer_step

__all__ = [
    "HAS_LAVA",
    "LoihiNetworkConfig",
    "SCtoLavaConverter",
    "export_weights_loihi",
    "loihi_layer_step",
    "loihi_threshold_from_sc",
]

if HAS_LAVA:
    from .lava_bridge import PySCDenseModel, SCDenseProcess

    __all__ += ["SCDenseProcess", "PySCDenseModel"]
