// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the origin a hosted panel may write to

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { parseAllowedHostOrigin, resolveHostOrigin } from "./hostOrigin";

const page = window as unknown as Window;
const before = window.location.href;

beforeEach(() => { page.happyDOM.setURL("http://127.0.0.1:4173/panel?of=a#host"); });
afterEach(() => {
  delete document.documentElement.dataset.hostOrigin;
  page.happyDOM.setURL(before);
});

describe("an origin a message may go to", () => {
  it.each([
    [undefined], [null], [""], ["   "], ["*"], ["null"], ["not-a-url"], ["javascript:alert(1)"],
    ["file:///tmp/index.html"], ["blob:https://hub.example/0b5b"], ["wss://hub.example/"], ["ftp://hub.example/"], ["about:blank"],
  ])("is never %j", (candidate) => {
    expect(parseAllowedHostOrigin(candidate)).toBeNull();
  });

  it.each([
    ["http://127.0.0.1:4173/opaque.html?a=1", "http://127.0.0.1:4173"],
    [" https://studio.anulum.li/panel ", "https://studio.anulum.li"],
    ["https://user:word@studio.anulum.li:443/#part", "https://studio.anulum.li"],
  ])("is taken from the address %s without the rest of it", (candidate, origin) => {
    expect(parseAllowedHostOrigin(candidate)).toBe(origin);
  });
});

// That a frame knows the page around it is shown in Chromium by e2e/module-federation-opaque.spec.ts:
// this DOM has no list of ancestors.
describe("the origin of the host", () => {
  it("is what the caller names, then what the page names, then the page's own", () => {
    document.documentElement.dataset.hostOrigin = "https://named-by-the-page.example/hub";
    expect(resolveHostOrigin("https://named-by-the-caller.example/hub")).toBe("https://named-by-the-caller.example");
    expect(resolveHostOrigin()).toBe("https://named-by-the-page.example");
    delete document.documentElement.dataset.hostOrigin;
    expect(resolveHostOrigin()).toBe("http://127.0.0.1:4173");
  });

  it("is never one that would let anybody read the message", () => {
    document.documentElement.dataset.hostOrigin = "null";
    expect(resolveHostOrigin("*")).toBe("http://127.0.0.1:4173");
  });

  it("is that of the page which refers to the panel, before the panel's own", () => {
    // Set by hand: the test's own window cannot be reached by a link, and Chromium, the one browser of
    // the browser tests, always names the page around a frame, so it never comes to ask for the referrer.
    Object.defineProperty(document, "referrer", { configurable: true, value: "https://hub.example/studios?of=a" });
    try { expect(resolveHostOrigin()).toBe("https://hub.example"); }
    finally { Reflect.deleteProperty(document, "referrer"); }
    expect(resolveHostOrigin()).toBe("http://127.0.0.1:4173");
  });

  it("is unknown to a page that has none itself", () => {
    page.happyDOM.setURL("about:blank");
    expect(window.location.origin).toBe("null");
    expect(resolveHostOrigin()).toBeNull();
  });
});
