# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia-backed neuron kernels (juliacall dispatch)

"""Python entry points for the Julia neuron kernels of this directory.

Each model has its own module, and this package only passes their names on.
Importing the package looks for ``juliacall`` and starts Julia where it is
installed. The source of a kernel is included and compiled on its first call
(about 5-10 s; later calls take less than a millisecond of overhead).
"""

from __future__ import annotations

from . import _runtime
from . import adaptive_threshold_if as _adaptive_threshold_if
from . import alpha as _alpha
from . import amari_field as _amari_field
from . import benda_herz as _benda_herz
from . import brunel_wang as _brunel_wang
from . import compte_wm as _compte_wm
from . import energy_lif as _energy_lif
from . import ermentrout_kopell_pop as _ermentrout_kopell_pop
from . import jansen_rit as _jansen_rit
from . import mat as _mat
from . import mckean as _mckean
from . import non_resetting_lif as _non_resetting_lif
from . import resonate_and_fire as _resonate_and_fire
from . import rk4_neurons as _rk4_neurons
from . import sigma_delta as _sigma_delta
from . import wilson_cowan as _wilson_cowan
from . import wong_wang as _wong_wang
from .adaptive_threshold_if import simulate_adaptive_threshold_if as simulate_adaptive_threshold_if
from .ermentrout_kopell_pop import simulate_ermentrout_kopell_pop as simulate_ermentrout_kopell_pop
from .jansen_rit import simulate_jansen_rit as simulate_jansen_rit
from .resonate_and_fire import simulate_resonate_and_fire as simulate_resonate_and_fire
from .rk4_neurons import simulate_rk4_neuron as simulate_rk4_neuron
from .wilson_cowan import simulate_wilson_cowan as simulate_wilson_cowan
from .wong_wang import simulate_wong_wang as simulate_wong_wang

_HAS_JULIA_NEURONS = _runtime.HAS_JULIA_NEURONS
is_julia_error = _runtime.is_julia_error

_ensure_adaptive_threshold_if_loaded = _adaptive_threshold_if._ensure_loaded
_ensure_alpha_loaded = _alpha._ensure_loaded
simulate_alpha = _alpha.simulate_alpha
_ensure_amari_field_loaded = _amari_field._ensure_amari_field_loaded
simulate_amari_field = _amari_field.simulate_amari_field
_ensure_benda_herz_loaded = _benda_herz._ensure_benda_herz_loaded
simulate_benda_herz = _benda_herz.simulate_benda_herz
_ensure_sc_stochastic_rate_adaptation_loaded = (
    _benda_herz._ensure_sc_stochastic_rate_adaptation_loaded
)
simulate_sc_stochastic_rate_adaptation = _benda_herz.simulate_sc_stochastic_rate_adaptation
_ensure_brunel_wang_loaded = _brunel_wang._ensure_brunel_wang_loaded
simulate_brunel_wang = _brunel_wang.simulate_brunel_wang
_ensure_compte_wm_loaded = _compte_wm._ensure_compte_wm_loaded
simulate_compte_wm = _compte_wm.simulate_compte_wm
_ensure_energy_lif_loaded = _energy_lif._ensure_energy_lif_loaded
simulate_energy_lif = _energy_lif.simulate_energy_lif
_ensure_sc_normalized_energy_lif_loaded = _energy_lif._ensure_sc_normalized_energy_lif_loaded
simulate_sc_normalized_energy_lif = _energy_lif.simulate_sc_normalized_energy_lif
_ensure_ermentrout_kopell_pop_loaded = _ermentrout_kopell_pop._ensure_ermentrout_kopell_pop_loaded
_ensure_jansen_rit_loaded = _jansen_rit._ensure_jansen_rit_loaded
_ensure_mat_loaded = _mat._ensure_mat_loaded
simulate_mat = _mat.simulate_mat
_ensure_sc_resetting_mat_loaded = _mat._ensure_sc_resetting_mat_loaded
simulate_sc_resetting_mat = _mat.simulate_sc_resetting_mat
_ensure_mckean_loaded = _mckean._ensure_mckean_loaded
simulate_mckean = _mckean.simulate_mckean
_ensure_sc_triangular_mckean_loaded = _mckean._ensure_sc_triangular_mckean_loaded
_ensure_non_resetting_lif_loaded = _non_resetting_lif._ensure_non_resetting_lif_loaded
simulate_non_resetting_lif = _non_resetting_lif.simulate_non_resetting_lif
_ensure_sc_non_resetting_adaptive_lif_loaded = (
    _non_resetting_lif._ensure_sc_non_resetting_adaptive_lif_loaded
)
simulate_sc_non_resetting_adaptive_lif = _non_resetting_lif.simulate_sc_non_resetting_adaptive_lif
_ensure_resonate_and_fire_loaded = _resonate_and_fire._ensure_resonate_and_fire_loaded
_ensure_rk4_neurons_loaded = _rk4_neurons._ensure_rk4_neurons_loaded
_ensure_sigma_delta_loaded = _sigma_delta._ensure_sigma_delta_loaded
simulate_sigma_delta = _sigma_delta.simulate_sigma_delta
_ensure_sc_sigma_delta_accumulator_loaded = _sigma_delta._ensure_sc_sigma_delta_accumulator_loaded
simulate_sc_sigma_delta_accumulator = _sigma_delta.simulate_sc_sigma_delta_accumulator
_ensure_wilson_cowan_loaded = _wilson_cowan._ensure_wilson_cowan_loaded
_ensure_wong_wang_loaded = _wong_wang._ensure_wong_wang_loaded
