<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the isolated profile the launcher removes the folder of a finished job from the compute spool once no stream reads
it any more, and also what a killed API, a killed launcher or an earlier version left there. Before, every job kept its
folder for good, unfinished files included, until the disk was full. The API holds a lock on the folder of each job that
it uses, and the launcher starts no job without it, so update the API and the launcher together and stop the API first.
The temporary files of a worker and its tools now lie in the folder of the job, and a `spool_root` with a space is
refused, because some tools cannot work in such a path.
