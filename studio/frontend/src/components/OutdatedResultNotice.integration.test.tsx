// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the plot, its name and its table once the page has moved on
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import App from "../App";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { OUTDATED_EXPORT, OUTDATED_RESULT } from "../studioResultInputs";
import SimulationPlot from "./SimulationPlot";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = {
  headers: settings.requestHeaders, url: dom.location.href,
  actFlag: Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT"),
};
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let host: HTMLDivElement;
let root: Root;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

beforeEach(() => {
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  act(() => { root.render(<SimulationPlot />); });
});

/**
 * Wait through the edit delay and the simulation it starts.
 *
 * @param delay - Also allow the notice's one-second grace period when it is in view.
 */
async function idle(delay = STUDIO_AUTO_SIMULATE_DELAY_MS): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => { setTimeout(resolve, delay + 50); });
    await expect.poll(() => get().isSimulating || get().simulationQueued, { interval: 25 }).toBe(false);
  });
}

afterEach(async () => {
  await idle();
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  dom.happyDOM.setURL(original.url);
  if (original.actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", original.actFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

const plotName = () => host.querySelector("canvas")?.getAttribute("aria-label") ?? "";
const caption = () => host.querySelector("caption")?.textContent ?? "";
const notice = () => host.querySelector('[data-testid="outdated-result"]');

it("says so in its name, above its table and, a moment later, above the plot, until the result is computed again", async () => {
  await act(async () => { await get().loadPreset("fpga_precision"); });
  await idle();
  expect(get()).toMatchObject({ activeTab: "precision", current: 30, error: null });
  const table = Array.from(host.querySelectorAll("button")).find((button) => button.textContent === "Data table");
  act(() => { table?.click(); });
  const former = { name: plotName(), caption: caption() };
  expect([former.name, former.caption].join()).not.toContain(OUTDATED_RESULT);
  expect(former.caption).not.toBe("");
  expect(notice()).toBeNull();

  act(() => { get().setCurrent(15); });
  expect({ name: plotName(), caption: caption() }).toEqual({ name: `${former.name} ${OUTDATED_RESULT}`, caption: `${former.caption}. ${OUTDATED_RESULT}` });
  // The region is there first and is filled then, so that a screen reader speaks it.
  expect(notice()?.getAttribute("role")).toBe("status");
  // It stands beside the panel of the plot, not in it: there it hid the lower part of the curves.
  expect(notice()?.nextElementSibling?.contains(host.querySelector("canvas"))).toBe(true);
  expect(notice()?.textContent).toBe("");
  // The notice timer and the new simulation start together. Wait for both on the real clock.
  await idle(1_000);
  expect(notice()?.textContent).toBe(OUTDATED_RESULT);
  expect(plotName()).toBe(`${former.name} ${OUTDATED_RESULT}`);

  // The trace followed the edit by itself.
  act(() => { get().setActiveTab("trace"); });
  expect(plotName()).not.toContain(OUTDATED_RESULT);
  expect(notice()).toBeNull();

  act(() => { get().setActiveTab("precision"); });
  await act(async () => { await get().runPrecision(); });
  expect(get().error).toBeNull();
  expect(plotName()).not.toBe(former.name);
  expect([plotName(), caption()].join()).not.toContain(OUTDATED_RESULT);
  expect(notice()).toBeNull();
});

it("says nothing of a view that shows no result yet", async () => {
  await act(async () => { await get().loadPreset("threshold"); });
  await idle();
  act(() => {
    get().setActiveTab("precision");
    get().setCurrent(12);
  });
  expect(notice()).toBeNull();
  expect(plotName()).not.toContain(OUTDATED_RESULT);

  // One variable makes no phase plane, so nothing of the run is on this plot.
  await idle();
  expect(Object.keys(get().result?.states ?? {})).toHaveLength(1);
  act(() => {
    get().setActiveTab("phase");
    get().setCurrent(11);
  });
  expect(notice()).toBeNull();
  expect(plotName()).not.toContain(OUTDATED_RESULT);
  act(() => { get().setActiveTab("trace"); });
  expect(plotName()).toContain(OUTDATED_RESULT);
});

it("takes the files of a result off the workbench until the result fits the settings again", async () => {
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  try {
    act(() => { root.render(<App />); });
    await act(async () => {
      await expect.poll(() => get().result !== null).toBe(true);
    });
    await idle();
    /** The three files on offer: which of them can be saved, and what each says of itself. */
    const files = () => Array.from(host.querySelectorAll<HTMLButtonElement>('[aria-label="Import and export"] button'))
      .filter(({ textContent }) => ["JSON", "CSV", "SVG"].includes(textContent)).map(({ disabled, title }) => [disabled, title]);
    const offered = [
      [false, "Download the current run as JSON"], [false, "Download the current trace as CSV"], [false, "Download the time trace as SVG"],
    ];
    expect(files()).toEqual(offered);
    act(() => { get().setCurrent(get().current + 1); });
    expect(files()).toEqual(offered.map(() => [true, OUTDATED_EXPORT]));
    // The trace follows the edit by itself.
    await idle();
    expect(files()).toEqual(offered);
    // In the view of an analysis the files still hold the run, and say so; two views have files of their own.
    const run = offered.map(([disabled, title]) => [disabled, `${String(title)}, not the result of this view`]);
    act(() => { get().setActiveTab("compare"); });
    expect(files()).toEqual(run);
    act(() => { get().setActiveTab("characterize"); });
    expect(files()).toEqual([...run.slice(0, 2), [true, "Download the characterisation plot as SVG"]]);
    act(() => { get().setActiveTab("freq"); });
    expect(files().map(([, title]) => title)).toEqual([
      "Download the frequency response as JSON", "Download the frequency response as CSV", "Download the frequency response as JSON or CSV",
    ]);
  } finally { localStorage.clear(); }
});
