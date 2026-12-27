<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Eleven benchmark programs reported less than they promise. `--allow-unavailable-backends` of the programs for the
McCulloch-Pitts, sigmoid-rate and threshold-linear-rate models ended with a traceback, after the whole measurement, on a
host without the engine or without one of the built libraries: the program now binds the libraries of the lanes that it
measured and writes its report. The programs for the theta, quadratic integrate-and-fire and DPI models ended the same
way on a host without `cargo`: the report now says that the safety module could not be run, and the exit code is 5 as in
the other programs. The digests grouped by the common name of several files held only the last of them, in the programs
for the theta, quadratic integrate-and-fire, Lapicque, perfect-integrator, exponential integrate-and-fire,
Ermentrout-Kopell-map and Ibarz-Tanaka-map models. The digests under the full path were complete all the time, so no
stored record binds less than it says; the grouped ones are complete from the next measurement on.
