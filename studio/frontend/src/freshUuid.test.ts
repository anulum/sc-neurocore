// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the identifiers that the page makes

import { expect, it } from "vitest";

import { freshUuid } from "./freshUuid";
import { graphWorkspaceId } from "./graphJobRecovery";

it("makes random identifiers of version 4, each a new one, that the page takes back as those of a workspace", () => {
  const made = Array.from({ length: 500 }, freshUuid);
  for (const id of made) {
    expect(id).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    expect(graphWorkspaceId(id)).toBe(id);
  }
  expect(new Set(made).size).toBe(made.length);
  // Every other digit takes every value; 500 draws miss one of them in about one run in a trillion.
  for (const place of [0, 7, 9, 12, 15, 17, 20, 22, 24, 35]) {
    expect(new Set(made.map((id) => id[place])).size, `digit ${String(place)}`).toBe(16);
  }
});
