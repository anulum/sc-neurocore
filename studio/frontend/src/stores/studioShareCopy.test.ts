// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Copying a share link through the browser's own clipboard and timer

// @vitest-environment happy-dom

import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { parseStudioJson } from "../studioJson";
import { STUDIO_SHARE_STATUS_CLEAR_DELAY_MS } from "../studioShareRuntime";
import { useStudioStore } from "./studio";
import type { StudioState } from "./studioTypes";

const get = useStudioStore.getState;
const initial = get();
const { clipboard } = navigator;
const COPIED = "URL copied to clipboard";

// Every field holds a value of its own, so a link that drops or swaps one cannot match.
const settings = {
  sourceMode: "ode", selectedModelName: "LIF", equations: ["dv/dt = (-v + I) / tau"], threshold: "v > 1",
  reset: "v = 0", modelParams: { tau_m: 7 }, odeParams: { tau: 20 }, odeInit: { v: 0.25 }, dt: 0.05,
  duration: 250, current: 4, protocol: "constant",
} satisfies Partial<StudioState>;

/** The browser's permission to write to the clipboard, which its clipboard reads at every copy. */
const copyPermission = () => navigator.permissions.query({ name: "clipboard-write" as PermissionName });

/**
 * Let the page write to the clipboard, or refuse it, as the reader answers the browser's question.
 *
 * @param state - The answer.
 */
async function permitCopying(state: PermissionState): Promise<void> {
  Object.assign(await copyPermission(), { state });
}

/** The next change of the notice. */
const notice = async (text: string | null) => {
  await expect.poll(() => get().shareNotice, { interval: 10 }).toBe(text);
};

/** Resolves when a deadline that was set before this call has passed: the browser runs equal delays in their order. */
const deadlineSetBefore = () => new Promise<void>((resolve) => { setTimeout(resolve, STUDIO_SHARE_STATUS_CLEAR_DELAY_MS); });

beforeEach(async () => { await permitCopying("granted"); });
afterEach(async () => {
  await permitCopying("granted");
  await deadlineSetBefore();
  useStudioStore.setState(initial, true);
});

describe("copying a share link", () => {
  it.each([
    { sourceMode: "ode", p: settings.odeParams },
    { sourceMode: "model", p: settings.modelParams },
  ] as const)("puts every run setting of the $sourceMode source on the clipboard, says so and clears the notice", async ({ sourceMode, p }) => {
    useStudioStore.setState({ ...settings, sourceMode, error: "The simulation failed." });
    get().shareURL();
    await notice(COPIED);
    const link = new URL(await clipboard.readText());
    expect(`${link.origin}${link.pathname}`).toBe(`${window.location.origin}${window.location.pathname}`);
    expect(parseStudioJson(atob(link.hash.slice(1)))).toStrictEqual({
      m: sourceMode, mn: "LIF", eq: ["dv/dt = (-v + I) / tau"], th: "v > 1", rs: "v = 0", p, i: { v: 0.25 },
      dt: 0.05, d: 250, c: 4, pr: "constant",
    });
    await notice(null);
    expect(get().error).toBe("The simulation failed.");
  });

  it("shows why the link could not be copied, and leaves the clipboard as it was", async () => {
    await clipboard.writeText("something else");
    await permitCopying("denied");
    get().shareURL();
    await expect.poll(() => get().shareNotice, { interval: 10 }).toContain("The request is not allowed");
    await permitCopying("granted");
    expect(await clipboard.readText()).toBe("something else");
  });

  it("never shows the refusal of a first copy once a second one was asked for", async () => {
    const permission = await copyPermission();
    const shownBeforeTheSecond: boolean[] = [];
    // The refusal is a number of microtasks on its way. Ask again after each number that can fall on it.
    for (let steps = 0; steps <= 30; steps += 1) {
      const before: (string | null)[] = [], after: (string | null)[] = [];
      let shown = before;
      const stop = useStudioStore.subscribe((state, previous) => {
        if (state.shareNotice !== previous.shareNotice) shown.push(state.shareNotice);
      });
      Object.assign(permission, { state: "denied" });
      get().shareURL();
      for (let step = 0; step < steps; step += 1) await Promise.resolve();
      Object.assign(permission, { state: "granted" });
      shown = after;
      get().shareURL();
      await notice(COPIED);
      stop();
      expect(after.filter((text) => text !== null)).toStrictEqual([COPIED]);
      shownBeforeTheSecond.push(before.some((text) => text?.includes("The request is not allowed")));
    }
    // The numbers span the whole way: the refusal comes after the second request at first, and before it at the end.
    expect(shownBeforeTheSecond.at(0)).toBe(false);
    expect(shownBeforeTheSecond.at(-1)).toBe(true);
  });

  it("keeps the newer notice when the older one's time is up, and clears it at its own time", async () => {
    const scene = { late: true };
    let olderIsOver = Promise.resolve();
    // On a busy host the newer notice can come only when the older one's time is up, which shows nothing: play it again.
    while (scene.late) {
      await permitCopying("granted");
      scene.late = false;
      // Set before the older notice comes, so it is over no later than the time of that notice.
      void deadlineSetBefore().then(() => { scene.late = true; });
      get().shareURL();
      await notice(COPIED);
      olderIsOver = deadlineSetBefore();
      await permitCopying("denied");
      get().shareURL();
      await expect.poll(() => get().shareNotice, { interval: 10 })
        .toContain("The request is not allowed");
    }
    await olderIsOver;
    expect(get().shareNotice).toContain("The request is not allowed");
    await notice(null);
  });
});
