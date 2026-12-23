// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the two sides of an A/B comparison

import { describe, expect, it } from "vitest";

import { studioComparedModel, studioComparisonKey } from "./studioComparison";
import { studioInitialData } from "./stores/studioInitialState";

const page = {
  ...studioInitialData, models: [{ name: "AdExNeuron" }, { name: "ThetaNeuron" }], selectedModelName: "LapicqueNeuron", compareModel: "AdExNeuron",
};

describe("the model that the experiment is compared with", () => {
  it("is the chosen one", () => { expect(studioComparedModel(page)).toBe("AdExNeuron"); });

  it.each([
    ["none was chosen", { compareModel: "" }],
    ["it is the model of the experiment", { selectedModelName: "AdExNeuron" }],
    ["the catalogue does not have it", { models: [{ name: "ThetaNeuron" }] }],
  ])("is none when %s", (_, change) => { expect(studioComparedModel({ ...page, ...change })).toBe(""); });
});

it("a comparison is another one with another side A or B, and the same with the same two", () => {
  const key = studioComparisonKey(page);
  expect(studioComparisonKey({ ...page, duration: page.duration })).toBe(key);
  const others = [{ compareModel: "ThetaNeuron" }, { compareModel: "" }, { current: page.current + 1 }].map((change) => studioComparisonKey({ ...page, ...change }));
  expect(new Set([key, ...others]).size).toBe(4);
});
