<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

NIR files are checked before they are read, by `from_nir`, by the commands `compile-nir`, `deploy`, `map-nir`, `scnir
export` and `serve`, and by both routes of the Studio; `read_nir_graph` returns the checked graph itself. A file has
to hold all of its values itself, once and in full, stored plainly or with gzip, shuffle or Fletcher-32, and their
size in memory and the length of their names are limited. The trees by which HDF5 finds names and stored blocks need
an end; damage in another part of a file is left to HDF5 and can still end the process, so open a file that you do not
trust in a process of its own. The matrices of convolutions and poolings and the weights of the connections are
compared with the limit of a weight ROM before they are made, `from_scnetwork` takes that limit as `max_synapses`, and
a delay takes memory only for the steps that ran. A file that `nir.write` compressed with LZF or SZIP has to be
written again with gzip. The Studio exports and imports graphs with at most 8,000,000 pairs of joined neurons, and an
uploaded NIR file has the limit of 10 MiB on both routes, below the limit of a request where that is lower. The extra
`nir` needs h5py 3.9. Updating is recommended to everyone who opens NIR files of others.
