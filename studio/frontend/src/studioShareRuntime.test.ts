// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what a share link carries, and what is said when the browser does not take it

// @vitest-environment happy-dom

import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { parseStudioJson } from "./studioJson";
import {
  browserStudioShareRuntime,
  copyModelLinkInRuntime,
  copyStudioShareUrlInRuntime,
  scheduleStudioShareStatusClear,
  STUDIO_SHARE_STATUS_CLEAR_DELAY_MS,
  studioShareStatusClearedState,
  studioShareStatusState,
} from "./studioShareRuntime";
import { copyStudioShareUrl, decodeModelLinkHash, decodeStudioStartupHash, type StudioShareUrlInput } from "./studioUrlState";

const { clipboard } = navigator;
const input: StudioShareUrlInput = {
  sourceMode: "ode", selectedModelName: "AdExNeuron", equations: ["dψ/dt = (-ψ + I) / τ  # Ruhelage: ψ = 0 😀"],
  threshold: "ψ > 1", reset: "ψ = 0", detection: "level", modelParams: { tau: 10 }, odeParams: { τ: 20 }, odeInit: { ψ: 0.25 },
  dt: 0.05, duration: 250, current: 4, protocol: "step",
};
/** Both kinds of link, copied with what this browser offers. */
const links = [
  { kind: "a share link", copy: () => copyStudioShareUrlInRuntime(input) },
  { kind: "a model link", copy: () => copyModelLinkInRuntime("AdExNeuron") },
];

/**
 * Let the page write to the clipboard, or refuse it, as the reader answers the browser's question.
 *
 * @param state - The answer.
 */
async function permitCopying(state: PermissionState): Promise<void> {
  Object.assign(await navigator.permissions.query({ name: "clipboard-write" as PermissionName }), { state });
}

beforeEach(async () => {
  await permitCopying("granted");
  await clipboard.writeText("something else");
});
afterEach(() => { Reflect.deleteProperty(navigator, "clipboard"); });

describe("copying a link", () => {
  it("puts the whole experiment on the clipboard, letters outside ASCII included", async () => {
    const result = await copyStudioShareUrlInRuntime(input);
    const text = await clipboard.readText();
    expect(result).toEqual({ ok: true, url: text });
    const { origin, pathname, hash } = new URL(text);
    expect([origin, pathname]).toEqual([window.location.origin, window.location.pathname]);
    expect(parseStudioJson(atob(hash.slice(1)))).toEqual({
      m: "ode", mn: "AdExNeuron", eq: input.equations, th: "ψ > 1", rs: "ψ = 0", p: { τ: 20 }, i: { ψ: 0.25 },
      dt: 0.05, d: 250, c: 4, pr: "step",
    });
    expect(decodeStudioStartupHash(hash))
      .toEqual({ selectedModelName: "AdExNeuron", current: 4, duration: 250, protocol: "step" });
  });

  it("puts the address of one model on the clipboard", async () => {
    const result = await copyModelLinkInRuntime("AdExNeuron");
    const text = await clipboard.readText();
    expect(result).toEqual({ ok: true, url: text });
    expect(decodeModelLinkHash(new URL(text).hash)).toBe("AdExNeuron");
  });

  it("returns the link at once when the caller brings the clipboard", async () => {
    const url = copyStudioShareUrl(input, window.location, clipboard);
    await expect.poll(() => clipboard.readText()).toBe(url);
    expect(decodeStudioStartupHash(new URL(url).hash)?.selectedModelName).toBe("AdExNeuron");
  });

  it.each(links)("says why the browser refused $kind, and leaves the clipboard as it was", async ({ copy }) => {
    await permitCopying("denied");
    const refusal: unknown = await clipboard.writeText("probe").then(() => null, (error: unknown) => error);
    expect(refusal).toBeInstanceOf(Error);
    await expect(copy()).resolves.toEqual({ ok: false, message: (refusal as Error).message });
    await permitCopying("granted");
    expect(await clipboard.readText()).toBe("something else");
  });

  // A page over plain http has no clipboard, and a page around the Studio may have replaced it. This DOM always has
  // one that works, so the others are put in its place. The cases above use the real one, and
  // share-link-live.spec.ts uses that of a browser.
  it.each(links.flatMap((link) => [
    { ...link, offer: "no clipboard", value: undefined },
    { ...link, offer: "a clipboard that is null", value: null },
    { ...link, offer: "a clipboard that cannot write", value: {} },
    { ...link, offer: "a clipboard whose writer is no function", value: { writeText: "no" } },
  ]))("says that $kind cannot be copied in a browser with $offer", async ({ copy, value }) => {
    Object.defineProperty(navigator, "clipboard", { configurable: true, value });
    await expect(copy()).resolves
      .toEqual({ ok: false, message: "Clipboard access is unavailable in this browser session." });
  });

  it("offers no clipboard where the page is given no navigator", () => {
    // No browser is without a navigator, so none can be opened for this. The cases above use the real one.
    const { navigator: own } = globalThis;
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: undefined });
    try {
      expect(browserStudioShareRuntime()?.clipboard).toBeNull();
    } finally {
      Object.defineProperty(globalThis, "navigator", { configurable: true, value: own });
    }
    expect(browserStudioShareRuntime()?.clipboard).toBe(clipboard);
  });

  it("says why an experiment cannot be written into a link", async () => {
    await expect(copyStudioShareUrlInRuntime({ ...input, odeParams: { seed: Number.NaN } })).resolves
      .toEqual({ ok: false, message: "Studio JSON cannot replace a non-finite seed with a default" });
    expect(await clipboard.readText()).toBe("something else");
  });
});

describe("the notice of a copy", () => {
  it("confirms the copy, gives the reason of a refusal, and is taken away again", () => {
    expect(studioShareStatusState({ ok: true, url: "https://studio.example/#state" })).toEqual({ shareNotice: "URL copied to clipboard" });
    expect(studioShareStatusState({ ok: false, message: "Copying was refused." })).toEqual({ shareNotice: "Copying was refused." });
    expect(studioShareStatusClearedState()).toEqual({ shareNotice: null });
  });

  it("is taken away when its time is up, unless that was cancelled", async () => {
    const began = performance.now();
    const over: string[] = [];
    clearTimeout(scheduleStudioShareStatusClear(() => { over.push("cancelled"); }));
    await new Promise<void>((resolve) => { scheduleStudioShareStatusClear(() => { over.push("kept"); resolve(); }); });
    expect(over).toEqual(["kept"]);
    // A timer counts from the start of its turn, so it may seem a little early.
    expect(performance.now() - began).toBeGreaterThan(0.8 * STUDIO_SHARE_STATUS_CLEAR_DELAY_MS);
  });
});
