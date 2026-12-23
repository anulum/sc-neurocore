// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio tests of the words for a firing pattern

import { expect, it } from "vitest";

import { firingPatternText, spikeCountText } from "./firingPatternText";

it("gives the number of spikes where there are too few for a pattern", () => {
  expect(firingPatternText("single_spike", 1)).toBe("1 spike");
  expect(firingPatternText("single_spike", 2)).toBe("2 spikes");
  expect(firingPatternText("single_spike")).toBe("one or two spikes");
});

it("leaves every other name as it is, whatever the number", () => {
  for (const pattern of ["silent", "tonic", "bursting", "adapting", "irregular", "chaotic", "error"]) {
    expect([firingPatternText(pattern), firingPatternText(pattern, 2)]).toEqual([pattern, pattern]);
  }
});

it("counts spikes in words", () => {
  expect([0, 1, 2, 412].map(spikeCountText)).toEqual(["0 spikes", "1 spike", "2 spikes", "412 spikes"]);
});
