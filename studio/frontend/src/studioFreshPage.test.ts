// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

import { expect, it } from "vitest";

import { beginPage } from "./studioFreshPage";

// What a sign-out does with a page and its storage is shown on the live service in
// components/AuthControl.integration.test.tsx and in a browser in e2e/sign-out-live.spec.ts.
it("begins where there is no session storage at all", () => {
  const storage = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  if (storage === undefined) throw new Error("This runtime has no session storage to go without.");
  Reflect.deleteProperty(globalThis, "sessionStorage");
  try {
    expect(() => sessionStorage.length).toThrow(ReferenceError);
    expect(beginPage()).toBeNull();
  } finally {
    Object.defineProperty(globalThis, "sessionStorage", storage);
  }
  expect(beginPage()).toBeNull();
});
