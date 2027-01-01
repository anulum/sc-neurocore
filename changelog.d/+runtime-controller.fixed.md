<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The runtime controller reacts to correlation as it says.

- `AdaptationPolicy`: a stream of the greatest length that stays correlated changes its random source. The policy
  reported the same change of the length at every observation and never reached the other sources. Check bits stay on
  as long as the stream is longer than the length that turned them on.
- `SCRuntimeEngine.recover` counts the groups whose parity is wrong; it never looked at the parity.
- `RuntimeConfig.effective_length` is the length of a protected stream also when the last group is not full, and
  counts `ecc_overhead_bits`.
- `RuntimeReport.adaptation_rate(last_n)` is the rate over the last observations. It was one as soon as `last_n`
  adaptations had happened at any time.
- `AdaptiveController`: `enable_logging` decides whether the events are kept, `config_changed` says whether the
  configuration is another one, and the first drift waits for no cooldown.
