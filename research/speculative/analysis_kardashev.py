# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Kardashev scale estimator

"""The type of a civilisation on the Kardashev scale, from the power that it uses."""

import numpy as np


class KardashevEstimator:
    """Place a power or a rate of computing on the Kardashev scale."""

    @staticmethod
    def calculate_type(power_watts: float) -> float:
        """Return the type by Sagan's formula ``(log10(P) - 6) / 10``.

        Parameters
        ----------
        power_watts : float
            Power in watts.

        Returns
        -------
        float
            The type, or zero without power.
        """
        if power_watts <= 0:
            return 0.0
        return (np.log10(power_watts) - 6.0) / 10.0

    @staticmethod
    def estimate_from_compute(ops_per_second: float, efficiency_j_per_op: float = 1e-21) -> float:
        """Return the type of a civilisation that spends its power on computing.

        Parameters
        ----------
        ops_per_second : float
            Operations in a second.
        efficiency_j_per_op : float
            Energy of an operation in joules. The default is close to Landauer's limit at 100
            kelvin.

        Returns
        -------
        float
            The type.
        """
        power = ops_per_second * efficiency_j_per_op
        return KardashevEstimator.calculate_type(power)
