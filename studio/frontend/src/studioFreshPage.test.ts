// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the fresh page after a sign-out

import { Window } from "happy-dom";
import { expect, it } from "vitest";

import { beginPage, openFreshPage } from "./studioFreshPage";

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

// This file runs without a DOM, on Node's own session storage: it has a real limit, which the storage of the DOM has not.
it("knows a sign-out whose reason found no room, and clears what came after it", () => {
  const page = new Window({ url: "http://127.0.0.1/studio/?view=trace#s=an-experiment" });
  page.happyDOM.settings.navigation.disableMainFrameNavigation = true;
  Object.assign(globalThis, { window: page });
  try {
    sessionStorage.setItem("sc-studio-fit-job", "sj_0123456789abcdef");
    sessionStorage.setItem("sc-studio-cohort-job", "sj_0123456789abcdef");
    // Another application's data takes all the room, down to the last character.
    let refusal: unknown = null;
    for (let size = 1 << 22; size >= 1; size >>= 1) {
      try { for (let part = 0; ; part += 1) sessionStorage.setItem(`filled-${String(size)}-${String(part)}`, "x".repeat(size)); }
      catch (error) { refusal = error; }
    }
    expect(refusal).toMatchObject({ name: "QuotaExceededError" });
    const others = sessionStorage.length - 2;

    openFreshPage("The session ended somewhere else before this sign-out arrived.");
    expect(page.location.href).toBe("http://127.0.0.1/studio/?view=trace");
    expect(sessionStorage.length).toBe(others + 1);
    // The page that is left runs on until the next one arrives, and stores the number of a job.
    sessionStorage.setItem("sc-studio-fit-job", "sj_fedcba9876543210");

    expect(beginPage()).toBe("This page has signed out, but the service did not confirm it.");
    expect(sessionStorage.getItem("sc-studio-fit-job")).toBeNull();
    expect(sessionStorage.length).toBe(others);
    expect(beginPage()).toBeNull();
  } finally {
    Reflect.deleteProperty(globalThis, "window");
    sessionStorage.clear();
  }
});
