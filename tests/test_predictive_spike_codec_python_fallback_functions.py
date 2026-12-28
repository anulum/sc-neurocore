# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Test of the predictor that the codec keeps for reference

"""The rate predictor of the first codec, which no kernel uses any more."""

from __future__ import annotations

import numpy as np

from sc_neurocore.spike_codec.predictive_codec import _RatePredictor


def test_legacy_rate_predictor_contract() -> None:
    """Legacy EMA predictor should update, predict, and reset deterministically."""
    predictor = _RatePredictor(n_channels=3, alpha=0.5, threshold=0.25)
    np.testing.assert_array_equal(predictor.predict(), np.zeros(3, dtype=np.int8))

    predictor.update(np.array([1, 0, 1], dtype=np.int8))

    np.testing.assert_allclose(predictor.rates, np.array([0.5, 0.0, 0.5]))
    np.testing.assert_array_equal(predictor.predict(), np.array([1, 0, 1], dtype=np.int8))

    predictor.reset()

    np.testing.assert_allclose(predictor.rates, np.zeros(3, dtype=np.float64))
