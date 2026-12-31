# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — files of neuron models that changed without another computation
"""Know the files of earlier releases that compute what the installed ones compute.

A replay pack holds the digest of the whole file of its model. A file can change where no run that
gave a result looks. Since release 4.3.0 25 of the models listed here ask a shared function for
Julia, which the Studio does not use for a run. Seven others refuse a run in another way: a refused
batch leaves the state as it was, and a number beyond the range of a float is refused like any other
candidate that is not finite. Nothing else in their files computes anything new. The tests compare
each file with that release, so a row has to go when its model changes.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

_MODELS = "sc_neurocore.neurons.models."

#: SHA-256 of the file in release 4.3.0, by the name of the module below ``sc_neurocore.neurons.models``.
FILES_OF_4_3_0: Mapping[str, str] = MappingProxyType(
    {
        "adex": "ce354563f7a0df9db96f632cfd9784b833680e53823c077387c23fa5a122b668",
        "cazelles_map": "30e2108bfc7b320d85d2cc50e44ad4b9d216d6bb675de4093fbe50fa3782fa19",
        "chialvo_map": "4a19d8677e872b9b5bd7d8fcb02a0a66f73cd28efdda0c5961f7a7cde39c3d06",
        "coba_lif": "b75bfbe0ebdf0dccf568884ff593b3d886875c8ee2ed4ca265268c607df3cf2d",
        "courage_nekorkin_map": "27d47c53bf198bdd70f844c56da9719c810dc9ad5f0623740c21ab10eddf899a",
        "ermentrout_kopell_map_neuron": "c67d1d49fddbd3441b94dbc76c552dcc0741235ba45120bb8de1a31788bc5365",
        "expif": "c810a60142dfd959969826f5474102e46f72ddf4e56fb078b40ab9b0211bf56e",
        "fitzhugh_nagumo": "b8c9844bb4115b3a185bd64369da26c2216bd833965a22c5ba40e508ba7902e1",
        "fitzhugh_rinzel": "7554a6674c38df9e4e6c80768879feca4e33e53dc6952b67cb52174a16021f3a",
        "glif": "0cca55f6372df794c9f18de12155441dc6a9b15fa02ff5d5624fa445c6fbacb9",
        "hindmarsh_rose": "3edc211654daef740479b5f0c35e2846b43d13a9d06c3be1082e42e733b47d1e",
        "hodgkin_huxley": "ce34dfde4eb4101013a88319a945c09f49d5444f2df92fb6b8ffcc2eed2b5785",
        "ibarz_tanaka_map": "c6403232ce2ee83a3146dbbac1b1ce0654148a8c5ec7af7e7e3e1482361220a9",
        "ih_neuron": "e9f980b5d0c567e8a3a7fa7c8b814a407ebc1d3cb41f73a9d96445be021e7fcf",
        "izhikevich2007": "49168e6b6774ebd9400c424b77126b749755c56d112384519972bfd2a8832881",
        "medvedev_map": "4fccfa8b247ae86eccbf6789840dfb8f4a5a61f9f0e215e6951ba225f3b8dbdd",
        "mihalas_niebur": "13c2d1529a32a6bf45f03a7fac02c69e8406779a3df02cbc95835c952d9ef195",
        "morris_lecar": "7732c4bbb2ba350b04db329a051a7e0212ce22949f16c429b4546605c669a006",
        "pernarowski": "3529904b49d3ae67f6a9831bc6eb603ed2de0234c84864487da300873f941012",
        "persistent_na_neuron": "d5f5b08b29d669f43c6487be11321f6536015692d8914dad50c3c980211ba0b3",
        "rulkov_map": "3943fe6e2ff555043e30a61fa9706a82b9a5dbc169bfb93979bf00faefe77761",
        "sc_clipped_logistic_bursting_map": "d1382ab0e4cf7b4b743aa438eced8b1e0305df6b92dffafd1d9c7d4b439f310b",
        "sc_clipped_rational_recovery_map": "8e488c627bfad1c24482077688803f18e19a2152ab7bb3cec8bb243ca23cb5a0",
        "sc_four_state_glif": "2af472b569959e1767ed25e83498929b68083b83f97a6ac637c73404a3bf9a30",
        "sc_resetting_wilson_hr": "8ec622fcaa521041949b7260e863ca5e953dd9f8c037e706767f35d5fdcc924e",
        "sc_scaled_reset_adaptive_if": "614d44bcd26a5280e6ca50dace45d76bfe971a3cc51d3bfd04e11215d1c672f6",
        "sc_triangular_mckean": "2b7263700c1c82d30edf877ba315b1f3cc1256d759c5353deda7384df22eb805",
        "sc_upward_crossing_rulkov_map": "52e22b3ce3870d718004661711b2ab42c53ce1727e17eee29eb050e18e446c42",
        "sk_neuron": "884dfe090e4867a56e76b89b6c5990e80d9d81791861f484dea94ec7e3af71b8",
        "terman_wang": "0b245d54676a9ba2c284b59caa2f7aa089083d0de15657ba20780ee3bb0ffa81",
        "ttype_ca_neuron": "cc16d975a2863272ee46b4ea816d80d4f6ae6ec07ac2877125b2dbcab13f4abe",
        "wilson_hr": "c6a33a7ce431344ca4eb1a9a2edf53d9c8f7ea8d8b67fb6081db15be958b761a",
    }
)


def computes_the_same(module: str, sealed: object) -> bool:
    """Return whether an earlier file of a model computes what the installed file computes.

    Parameters
    ----------
    module : str
        Full name of the installed module.
    sealed : object
        SHA-256 of the earlier file, as a replay pack states it.

    Returns
    -------
    bool
        True for the file of release 4.3.0 of a model that is listed here. The installed file
        itself is not looked at.
    """
    return sealed is not None and FILES_OF_4_3_0.get(module.removeprefix(_MODELS)) == sealed
