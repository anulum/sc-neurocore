// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — tests of a count in words

import { expect, it } from "vitest";

import { countText } from "./countText";

it("gives one thing the singular and every other number the plural", () => {
  expect([0, 1, 2, 11].map((count) => countText(count, "row"))).toEqual(["0 rows", "1 row", "2 rows", "11 rows"]);
});

it("takes a count of records as the text it comes in, also one beyond the exact numbers", () => {
  expect(["1", "9007199254740993"].map((count) => countText(count, "record"))).toEqual(["1 record", "9007199254740993 records"]);
});
