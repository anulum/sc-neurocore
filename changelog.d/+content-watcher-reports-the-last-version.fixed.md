<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`GOTMWatcher` reports the last version of every file. A second change within `debounce_s` was
dropped for good and is now indexed when that time is over; a file written aside and renamed into
place was not seen by the native events, nor by the walk when its date was older. The first reading
of a file no longer waits for the time since the host was started to pass `debounce_s`. Both
backends leave out the folders that `index_gotm_repo` leaves out; the native events reported hidden
folders and `node_modules`. A full queue makes the watcher wait for the reader instead of dropping
chunks. Where the system refuses native events, `start` falls back to polling instead of raising an
error, and tries them again at the next start. With polling, `start` returns after it has walked the
tree once. A `debounce_s` or `poll_interval_s` that cannot be kept is refused at once. The extra
`quantum-cognition` installs `watchdog`, which the native events need.
