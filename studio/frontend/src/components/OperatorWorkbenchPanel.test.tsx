// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the cards of the operator workbench tell, and that each does what its button says

// @vitest-environment happy-dom

import { loader } from "@monaco-editor/react";
import type { Window } from "happy-dom";
import type * as Monaco from "monaco-editor";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import App from "../App";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
/** The mark of a request from the page's own origin, without which the service refuses to run anything. */
const OWN = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let monaco: typeof Monaco;
/** The overview ruler as Monaco sets it by itself. */
let lanes = 0;
let host: HTMLElement;
let root: Root;
/** Holds the service's next answer from a path until it is let go; nothing in it is read or changed. */
let held: { path: string; until: Promise<void> } | null = null;
let letGo: () => void = () => undefined;

beforeAll(async () => {
  // The compiler's view has an editor. It asks the browser's clipboard for leave when it is loaded, which this DOM does
  // not have, and draws its overview ruler on a canvas, of which this DOM has none.
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
  monaco = await import("monaco-editor");
  lanes = monaco.editor.EditorOptions.overviewRulerLanes.defaultValue;
  monaco.editor.EditorOptions.overviewRulerLanes.defaultValue = 0;
  // The page loads the installed editor from its own address; here it comes from the same package.
  loader.config({ monaco });
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  settings.interceptor = {
    afterAsyncResponse: async ({ request }) => {
      if (held?.path !== new URL(request.url).pathname) return;
      const { until } = held;
      held = null;
      await until;
    },
  };
}, 300_000);

beforeEach(() => {
  localStorage.clear();
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  dom.happyDOM.setURL(server?.origin ?? "");
  settings.requestHeaders = OWN;
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  held = null;
  letGo();
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  monaco.editor.EditorOptions.overviewRulerLanes.defaultValue = lanes;
  Reflect.deleteProperty(navigator, "clipboard");
  await server?.stop();
});

/** Wait until the page has everything it asked the service for. */
const settle = () => act(async () => { await dom.happyDOM.waitUntilComplete(); });

/** Open the page and wait for its first run. */
async function open(): Promise<void> {
  act(() => { root.render(<App />); });
  await settle();
  await shows(() => !get().isSimulating && (get().result !== null || get().error !== null));
}

/**
 * Wait until the page has come to a state; what arrives is drawn between two looks.
 *
 * @param state - Whether it has.
 */
async function shows(state: () => boolean): Promise<void> {
  await expect.poll(async () => {
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
    return state();
  }, { timeout: 60_000, interval: 30 }).toBe(true);
}

/**
 * Find one card.
 *
 * @param key - Which one.
 * @returns The card.
 */
function card(key: string): HTMLElement {
  const found = host.querySelector(`.operator-workbench [data-card="${key}"]`);
  if (!(found instanceof HTMLElement)) throw new Error(`There is no card "${key}".`);
  return found;
}

/**
 * The one button of a card.
 *
 * @param key - Which card.
 * @returns Its button.
 */
function action(key: string): HTMLButtonElement {
  const [button, ...more] = card(key).querySelectorAll("button");
  if (button === undefined || more.length > 0) throw new Error(`The card "${key}" has no single button.`);
  return button;
}

/**
 * Read a card as the reader sees it.
 *
 * @param key - Which one.
 * @returns Its title, status, value and action.
 */
const told = (key: string) => [
  ...Array.from(card(key).querySelectorAll(".operator-workbench-card-top > span"), (part) => part.textContent),
  card(key).querySelector(".operator-workbench-value")?.textContent,
  action(key).textContent,
];

/**
 * Press the button of a card.
 *
 * @param key - Which card.
 */
async function press(key: string): Promise<void> {
  await act(async () => { action(key).click(); });
}

describe("a card of the operator workbench", { timeout: 120_000 }, () => {
  it("tells what the page holds, and offers no export before there is something to export", async () => {
    await open();
    expect(Array.from(host.querySelectorAll(".operator-workbench [data-card]"), (item) => item.getAttribute("data-card")))
      .toEqual(["workspace", "model", "simulation", "evidence", "compile", "export"]);
    expect(told("workspace")).toEqual(["Workspace", "check", "Unsaved", "Save project"]);
    expect(told("model")).toEqual(["Design source", "ready", get().selectedModelName, "Browse models"]);
    expect(told("simulation")).toEqual(["Simulation", "ready", "completed", "Inspect trace"]);
    expect(card("simulation").querySelector(".operator-workbench-detail")?.textContent)
      .toBe(`${String(get().result?.spike_count)} spikes, ${String(get().result?.stats.rate_hz)} Hz`);
    expect(told("evidence").slice(2)).toEqual([get().operatorStatus?.deployment_profile, "Open admin"]);
    expect(told("compile").at(-1)).toBe("Open compiler");
    expect([...told("export"), action("export").disabled]).toEqual(["Export", "blocked", "Not available", "Save project first", true]);
    const progress = host.querySelector('[aria-label="Operator workbench progress"]');
    expect(progress?.textContent).toMatch(/^[1-9]\/[0-9]+ lifecycle steps complete/);
  });

  it("saves the project, shows the projects, and exports and opens the project's evidence", async () => {
    await open();
    await press("workspace");
    const prompt = host.querySelector<HTMLDialogElement>("dialog.text-prompt[open]");
    const name = prompt?.querySelector("input");
    if (!prompt || !name) throw new Error("The page did not ask for a name.");
    expect(prompt.querySelector("h2")?.textContent).toBe("Save project");
    await act(async () => {
      Reflect.set(HTMLInputElement.prototype, "value", "from the card", name);
      name.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await act(async () => { prompt.querySelector<HTMLButtonElement>('button[type="submit"]')?.click(); });
    await shows(() => get().projectSaveResult !== null);
    expect(told("workspace")).toEqual(["Workspace", "ready", "from the card", "Open projects"]);
    await press("workspace");
    expect(document.activeElement?.id).toBe("projects-heading");

    expect([...told("export"), action("export").disabled]).toEqual(["Export", "ready", "project scope", "Export project bundle", false]);
    await press("export");
    await shows(() => !get().projectEvidenceBundleLoading);
    expect(get().projectEvidenceBundleError).toBeNull();
    expect(told("export")).toEqual(["Export", "ready", "Bundle ready", "Open project bundle"]);
    const [view, bundle] = [get().activeTab, get().projectEvidenceBundle?.bundle_id];
    await press("export");
    // The files of the bundle stand with the project; no view of the experiment shows them.
    const shown = document.activeElement;
    expect([shown?.getAttribute("aria-label"), shown?.textContent.includes(String(bundle)), get().activeTab]).toEqual(["Project evidence", true, view]);
    expect(Array.from(shown?.querySelectorAll("button") ?? [], (button) => button.getAttribute("aria-label")))
      .toContain("Download project evidence artefact evidence/project.json");
    expect(get().projectEvidenceBundle?.bundle_id).toBe(bundle);
  });

  it("shows where a model is chosen", async () => {
    await open();
    await press("model");
    expect(document.activeElement?.id).toBe("model-search");
  });

  it("runs the simulation if there is none, shows how it goes, and then its trace", async () => {
    // Without the page's mark the service refuses the first run.
    settings.requestHeaders = [];
    await open();
    expect([get().result, get().error === null]).toEqual([null, false]);
    expect(told("simulation")).toEqual(["Simulation", "blocked", "Not run", "Run simulation"]);

    settings.requestHeaders = OWN;
    held = { path: "/api/models/simulate", until: new Promise((resolve) => { letGo = resolve; }) };
    await press("simulation");
    await shows(() => held === null);
    expect(told("simulation")).toEqual(["Simulation", "active", "Running", "Inspect progress"]);
    await press("simulation");
    expect(document.activeElement?.id).toBe("studio-run-status");
    letGo();
    await shows(() => !get().isSimulating);
    expect([get().error, told("simulation")]).toEqual([null, ["Simulation", "ready", "completed", "Inspect trace"]]);

    const run = get().result;
    await act(async () => { get().setActiveTab("phase"); });
    await press("simulation");
    expect([get().activeTab, get().result === run]).toEqual(["trace", true]);
  });

  it("shows the state of the service", async () => {
    await open();
    await press("evidence");
    expect(get().activeTab).toBe("admin");
  });

  it("shows the compiler, and the synthesis once the model is compiled", async () => {
    await open();
    // The model that the page starts with has no way into hardware; this one has.
    await act(async () => { await get().selectModel("LapicqueNeuron"); });
    await press("compile");
    expect(get().activeTab).toBe("verilog");
    await act(async () => { await get().runCompile(); });
    expect(get().error).toBeNull();
    expect([told("compile")[2], told("compile")[3], told("export").at(-1)]).toEqual(["Compiled", "Open synthesis", "Export compile bundle"]);
    await press("compile");
    expect(get().activeTab).toBe("synth");
  });
});
