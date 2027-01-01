<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Four results of `energy_accounting.sustainability_profiler` were wrong; compute them again.

- The mean power of a solar source is the mean of its day curve, 2/π of the former value, so a device that the sun
  cannot feed is no longer called net-zero. `duty_cycle` is the share of the day with sun, also in `power_at`.
- `hourly_profile`, `simulate_storage` and `adaptive_duty_cycle_sim` have sun on each day, not only on the first one.
- `EnergyStorageSim` loses the share of `efficiency` once for a round trip. It lost it on the way in and again on the
  way out: 0.9 gave 0.81.
- `time_to_neutral_hours` is a time: the hours of harvest with the device switched off that make up for the deficit of
  the analysed hours. It was an energy in the wrong unit divided by the size of the storage, and 0 without a harvest
  and for stacked harvesters. It is infinite when nothing is harvested or nothing can be stored.
