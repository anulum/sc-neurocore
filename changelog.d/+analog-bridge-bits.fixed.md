<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`analog_bridge`: three results of the bridge to analogue chips were wrong.

- `CalibrationRoutine.effective_resolution_bits` reported one bit more than the converter has, 6.98 for 6 bits.
- `EventDrivenInterface.events_to_current` could drop the last step and move an event to the step before, for clock
  periods that floating point cannot hold: 0.3 µs at a period of 0.1 µs had two steps. An event just before 0 counted
  as one at 0.
- A range that does not rise, a range that is not finite and a converter without a bit are refused.
