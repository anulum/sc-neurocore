// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The closed view and the action buttons, on a live service without external tools

// @vitest-environment happy-dom

import { createServer } from "node:net";

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import App from "./App";
import { Btn, CapabilityUnavailable } from "./appChrome";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { panelCapabilityState } from "./capabilityShell";
import { useStudioStore } from "./stores/studio";

const NOT_READ = "The Studio has not read yet what the service offers, so this view stays closed.";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = {
  headers: settings.requestHeaders, interceptor: settings.interceptor, url: window.location.href,
  actFlag: Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT"),
};
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The live service, and an address where nothing listens. */
let origin = "", gone = "";
/** What the service's next list of capabilities waits for before the page has it, and what ends the wait. */
let held: Promise<void> | null = null;
let release: () => void = () => undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true);
  const listener = createServer();
  await new Promise<void>((resolve) => { listener.listen(0, "127.0.0.1", resolve); });
  const address = listener.address();
  await new Promise((resolve) => { listener.close(resolve); });
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  // No external tool is on this service's path, so the synthesis view is really closed.
  server = await startCandidateTestServer(undefined, undefined, "empty");
  origin = server.origin;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    // Only the delivery of the real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      if (new URL(request.url).pathname === "/api/studio/capabilities") await held;
    },
  };
});

beforeEach(() => {
  localStorage.clear();
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  dom.happyDOM.setURL(origin);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  held = null;
  release();
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  localStorage.clear();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  dom.happyDOM.setURL(original.url);
  if (original.actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", original.actFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

/** The parts of the closed view, in reading order; none while a view is open. */
const closed = () => Array.from(host.querySelectorAll(".capability-blocked-panel > *"), ({ textContent }) => textContent);

/** The guided flow's step that runs the simulation, as it reads. */
const simulateStep = () => host.querySelector('[aria-label="Guided flow"] li[data-step="simulate"]')?.textContent;

/**
 * Wait inside React's own time until something holds.
 *
 * @param holds - What is waited for.
 */
async function until(holds: () => boolean): Promise<void> {
  // The store changes as real requests finish, including between poll attempts.
  await act(async () => { await expect.poll(holds).toBe(true); });
}

describe("the toolbar", () => {
  it.each([
    ["Measure frequency response", "freq", "freqResult"],
    ["Run E-I network", "network", "networkResult"],
  ] as const)("runs what %s names, and opens its view", async (label, view, result) => {
    act(() => { root.render(<App />); });
    await until(() => get().capabilities.length > 0 && get().modelDetail !== null && !get().isSimulating && !get().simulationQueued);
    expect(get()[result]).toBeNull();
    const button = [...host.querySelectorAll<HTMLButtonElement>('[role="group"] button')].find(({ textContent }) => textContent === label);
    expect(button?.disabled).toBe(false);
    act(() => { button?.click(); });
    expect(get()).toMatchObject({ activeTab: view, isSimulating: true });
    await until(() => !get().isSimulating);
    expect(get()).toMatchObject({ activeTab: view, error: null });
    expect(get()[result]).not.toBeNull();
  });
});

describe("a view whose capability is not there", () => {
  it("says that the list has not been read while the answer is on its way, and opens with it", async () => {
    held = new Promise((resolve) => { release = resolve; });
    act(() => { root.render(<App />); });
    await until(() => get().models.length > 0);
    expect(get().capabilities).toEqual([]);
    expect(closed()).toEqual(["Trace", "unknown", NOT_READ, ""]);
    expect(simulateStep()).toContain(NOT_READ);

    held = null;
    release();
    await until(() => get().capabilities.length > 0);
    expect(closed()).toEqual([]);
    expect(simulateStep()).not.toContain(NOT_READ);
  });

  it("does not call the contract missing where the list could not be read", async () => {
    dom.happyDOM.setURL(gone);
    act(() => { root.render(<App />); });
    await until(() => get().capabilitiesError !== null);
    expect(host.querySelector('[data-testid="api-unreachable"]')?.textContent).toContain("could not read its capability registry");
    expect(closed()).toEqual(["Trace", "unknown", NOT_READ, ""]);
    expect(host.textContent).not.toContain("missing from the registry");
  });

  it("names what the service lacks for it, and links its documentation", async () => {
    // The page opens in the view: its tab cannot be chosen.
    get().setActiveTab("synth");
    act(() => { root.render(<App />); });
    await until(() => get().capabilities.length > 0);
    expect(closed()).toEqual([
      "Synthesis Dashboard", "unavailable", "One or more capability requirements are unavailable.",
      "yosys: executable not found on PATH",
      "Evidence: static_inventorySynthesis Dashboard documentation (opens in a new tab)",
    ]);
    const link = host.querySelector<HTMLAnchorElement>(".capability-blocked-panel a");
    expect([link?.getAttribute("href"), link?.target, link?.rel]).toEqual([
      "https://anulum.github.io/sc-neurocore/studio/synthesis-dashboard/", "_blank", "noreferrer",
    ]);
  });

  it("is missing from a list that has other entries, and says so", async () => {
    await act(async () => { await get().loadCapabilities(); });
    const others = get().capabilities.filter(({ capability_id }) => capability_id !== "studio.training_monitor");
    expect(others).toHaveLength(get().capabilities.length - 1);
    act(() => { root.render(<CapabilityUnavailable state={panelCapabilityState(others, "train")} />); });
    expect(closed()).toEqual(["Training", "unavailable", "Backend capability contract is missing from the registry.", ""]);
  });
});

describe("an action button", () => {
  it("has the weight of its place, and does what it is for unless it is closed", () => {
    let pressed = 0;
    const press = () => { pressed += 1; };
    act(() => {
      root.render(
        <>
          <Btn label="Simulate" onClick={press} title="Run the model" testId="run" />
          <Btn label="Bifurcation" onClick={press} outline />
          <Btn label="Reset" onClick={press} ghost />
          <Btn label="Characterize" onClick={press} outline ghost disabled />
        </>,
      );
    });
    const buttons = Array.from(host.querySelectorAll("button"));
    expect(buttons.map(({ textContent, className, disabled, title }) => [textContent, className, disabled, title])).toEqual([
      ["Simulate", "btn-simulate btn btn--primary", false, "Run the model"],
      ["Bifurcation", "btn-simulate btn btn--outline", false, ""],
      ["Reset", "btn-simulate btn btn--ghost", false, ""],
      ["Characterize", "btn-simulate btn btn--ghost", true, ""],
    ]);
    expect(host.querySelector('[data-testid="run"]')).toBe(buttons[0]);
    act(() => { for (const button of buttons) button.click(); });
    expect(pressed).toBe(3);
  });
});

/**
 * Use a saturated Poisson drive so every completed bin contains one spike.
 *
 * @param dt - Step length in milliseconds.
 * @param duration - Whole observation window in milliseconds.
 */
async function runAtEachStep(dt: number, duration: number): Promise<void> {
  act(() => { root.render(<App />); });
  await until(() => get().capabilities.length > 0 && get().modelDetail !== null && !get().isSimulating);
  await act(async () => { await get().selectModel("PoissonNeuron"); });
  act(() => { useStudioStore.setState({ current: 1000, duration, dt }); });
  await act(async () => { await get().runSimulation(); });
  expect(get().error).toBeNull();
  expect(get().result?.spikes).toEqual(Array.from({ length: duration / dt }, (_, k) => k));
  expect(get().result?.stats.rate_hz).toBe(1000 / dt);
}

it("shows a compact measured rate in the header after simulation", async () => {
  await runAtEachStep(3, 9);
  expect(get().result?.spike_count).toBe(3);
  expect(host.querySelector(".header-stats")?.textContent).toMatch(/ · 333\.3 Hz$/);
});

it("keeps a repeating rate short in the spoken status", async () => {
  await runAtEachStep(30, 360);
  expect(host.querySelector("#studio-run-status")?.textContent).toContain("12 spikes, 33.33 Hz,");
});

it("reports the completed run's count and measured rate on the workbench", async () => {
  await runAtEachStep(30, 90);
  expect(host.querySelector('[data-card="simulation"]')?.textContent).toContain("3 spikes, 33.33 Hz");
});
