// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the entries that are a whole number, no entry, or neither

import { describe, expect, it } from "vitest";
import { wholeNumberEntry } from "./wholeNumberEntry";

describe("an entry for a whole number", () => {
  it.each([
    ["8000", 8000], ["8e3", 8000], ["8E+3", 8000], ["2.56e2", 256], [".5e1", 5], ["8000.0", 8000], ["80000e-1", 8000],
    ["+7", 7], ["007", 7], [" 12 ", 12], ["3.", 3], ["9007199254740991", 9007199254740991],
  ])("reads %j as %d", (text, value) => { expect(wholeNumberEntry(text)).toBe(value); });

  it.each(["", " ", "\t"])("takes %j as no entry", (text) => { expect(wholeNumberEntry(text)).toBe("empty"); });

  it.each([
    "0", "-1", "0e5", "2.5", "25e-1", "5e-3", "1e", "e3", ".", ".e1", "+", "1,5", "1 000", "0x10", "Infinity", "NaN", "abc", "1e400",
    "9007199254740992", "9007199254740990.9", "0.99999999999999999999", "99999999999999999999e-20",
  ])("refuses %j", (text) => { expect(wholeNumberEntry(text)).toBe("unusable"); });
});
