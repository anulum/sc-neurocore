// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio accessibility baseline contract tests

import assert from "node:assert/strict";
import test from "node:test";
import { compareAccessibilityFindings, parseAccessibilityBaseline } from "./accessibilityBaseline.ts";

const existing = ["model:trace", "button-name", '["#control"]'] as const;
const introduced = ["ode:trace", "select-name", '["#template"]'] as const;
const grouped = [existing[1], existing[2], [existing[0]]] as const;

void test("equal scans pass regardless of the scanner's result order", () => {
  assert.deepEqual(parseAccessibilityBaseline([grouped, [introduced[1], introduced[2], [introduced[0]]]]), [existing, introduced]);
  assert.deepEqual(compareAccessibilityFindings([introduced, existing], [existing, introduced]),
    { added: [], resolved: [] });
});

void test("new violations and vanished baseline entries both fail equality", () => {
  assert.deepEqual(compareAccessibilityFindings([introduced], [existing]), {
    added: [introduced], resolved: [existing],
  });
});

void test("malformed and duplicate baseline identities are refused", () => {
  assert.throws(() => parseAccessibilityBaseline({}), /array/);
  assert.throws(() => parseAccessibilityBaseline([null]), /needs a rule/);
  assert.throws(() => parseAccessibilityBaseline([["model:trace", "button-name"]]), /needs a rule/);
  for (const position of [0, 1]) {
    for (const replacement of [" ", 7]) {
      assert.throws(() => parseAccessibilityBaseline([grouped.map((field, index) =>
        index === position ? replacement : field)]), /Rules and targets/);
    }
  }
  for (const surfaces of [null, [], [" "], [7]]) {
    assert.throws(() => parseAccessibilityBaseline([[grouped[0], grouped[1], surfaces]]), /non-empty strings/);
  }
  assert.throws(() => parseAccessibilityBaseline([grouped, grouped]), /Duplicate accessibility finding/);
  assert.deepEqual(parseAccessibilityBaseline([[grouped[0], grouped[1], ["one", "two"]]]),
    [["one", grouped[0], grouped[1]], ["two", grouped[0], grouped[1]]]);
});
