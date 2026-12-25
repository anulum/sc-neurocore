// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the list of equation templates, what a chosen one brings, and which one the list names
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import type { NeuronTemplate } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { settledEquationsState } from "../studioEquationWork";
import TemplateLibrary from "./TemplateLibrary";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor, url: dom.location.href };
/** How often the page has asked for the templates since it was opened. */
let asked = 0;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let served: NeuronTemplate[];
let host: HTMLDivElement;
let root: Root;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      if (new URL(request.url).pathname === "/api/templates") asked += 1;
      return Promise.resolve();
    },
  };
  served = await (await fetch(`${server.origin}/api/templates`)).json() as NeuronTemplate[];
}, 90_000);

/** Wait until nothing runs any more, and nothing is about to: an edit starts its run after a short delay. */
async function idle(): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
    await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 25 }).toBe(false);
  });
}

/**
 * Give a template's description, by which the reader knows it.
 *
 * @param name - The template's name.
 * @returns The description.
 */
const describedAs = (name: string) => served.find((template) => template.name === name)?.description;

/** The list as it is drawn now. */
function list(): HTMLSelectElement {
  const select = host.querySelector("select");
  if (select === null) throw new Error("The page has no list of templates.");
  return select;
}

/**
 * Choose from the list as a person does. The browser reports a choice only when it differs from the one on view. Where
 * equations of the reader's own would be lost, the page asks first (ExampleDialog), and here the reader goes on.
 *
 * @param name - The template's name, or an empty text for the line above them all.
 */
async function choose(name: string): Promise<void> {
  const select = list();
  if (select.value === name) return;
  await act(async () => {
    select.value = name;
    select.dispatchEvent(new Event("change", { bubbles: true }));
    await Promise.resolve();
  });
  const { exampleWaiting } = get();
  if (exampleWaiting !== null) {
    expect([exampleWaiting, list().value]).toEqual([{ kind: "template", id: name, title: describedAs(name) }, ""]);
    act(() => { get().selectTemplate(name, true); });
  }
  await idle();
}

beforeEach(async () => {
  // Nothing of a template is on the page yet.
  useStudioStore.setState({ sourceMode: "ode", ...settledEquationsState({
    ...get(), equations: ["dv/dt = 1"], threshold: "", reset: "", odeParams: {}, odeInit: { v: 0 },
  }) });
  asked = 0;
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  act(() => { root.render(<TemplateLibrary />); });
  // Before the service has answered, there is nothing to choose.
  expect([...list().options].map((option) => option.value)).toEqual([""]);
  await act(async () => { await expect.poll(() => get().templates.length, { timeout: 30_000 }).toBeGreaterThan(0); });
}, 60_000);

afterEach(async () => {
  await idle();
  act(() => { root.unmount(); });
  host.remove();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  dom.happyDOM.setURL(original.url);
  await server?.stop();
});

/** What a run is built from. */
const experiment = () => {
  const { sourceMode, equations, threshold, reset, odeParams, odeInit, dt, duration, current, protocol, seed, trial } = get();
  return { sourceMode, equations, threshold, reset, odeParams, odeInit, dt, duration, current, protocol, seed, trial };
};

describe("the list", () => {
  it("is named, and offers what the service lists, asked once, after a line that cannot be chosen", () => {
    expect(asked).toBe(1);
    expect(served.length).toBeGreaterThan(1);
    expect(list().getAttribute("aria-label")).toBe("ODE templates");
    expect([...list().options].map((option) => [option.value, option.textContent, option.disabled])).toEqual([
      ["", "ODE templates...", true], ...served.map(({ name, description }) => [name, description, false]),
    ]);
    expect(list().value).toBe("");
  });

  it("names a template only while it is on the page unchanged, and lets it be chosen again", async () => {
    await choose("lif");
    const chosen = experiment();
    expect(list().value).toBe("lif");
    for (const change of [
      () => { get().setOdeParam("tau_m", 21); }, () => { get().setOdeInit("v", -64); }, () => { get().setEquations(["dv/dt = I"]); },
      () => { get().setThreshold("v > 0"); }, () => { get().setReset("v = 0"); }, () => { get().setDt(0.2); },
      () => { get().setDuration(50); }, () => { get().setCurrent(9); }, () => { get().setProtocol("step"); },
      () => { get().setSeed(3); }, () => { get().setTrial("fresh"); },
    ]) {
      act(change);
      expect(list().value).toBe("");
      await choose("lif");
      expect([experiment(), list().value]).toEqual([chosen, "lif"]);
    }
  }, 120_000);

  it("names none after other work is opened, also when that work was saved from a changed template", async () => {
    await choose("lif");
    act(() => { get().setEquations(["dv/dt = -v + I"]); });
    await idle();
    expect(await get().saveProjectToServer("template-changed")).toBeNull();
    await choose("izhikevich");
    expect(list().value).toBe("izhikevich");
    await act(async () => { await get().loadProjectFromServer("template-changed"); });
    await idle();
    expect(list().value).toBe("");
    // The template chosen last can be chosen again.
    await choose("izhikevich");
    expect(get().equations).toEqual(served.find(({ name }) => name === "izhikevich")?.equations);
  }, 60_000);

  it("names a template that a project brings back as it was saved", async () => {
    await choose("adex");
    expect(await get().saveProjectToServer("template-unchanged")).toBeNull();
    await choose("lif");
    await act(async () => { await get().loadProjectFromServer("template-unchanged"); });
    await idle();
    expect(list().value).toBe("adex");
  }, 60_000);

  it("changes nothing when the line above the templates is chosen", async () => {
    await choose("lif");
    const before = experiment();
    await choose("");
    expect(experiment()).toEqual(before);
  });
});

it("a template runs the same whatever was set before it", async () => {
  await choose("lif");
  const chosen = experiment(), { result, modelQFormat, frequencyHz, equationIrConfig } = get();
  expect(chosen).toMatchObject({ protocol: "constant", seed: null, trial: "replay" });
  expect(result?.spike_count).toBeGreaterThan(0);
  for (const before of [
    { protocol: "sine", frequencyHz: 37 }, { protocol: "step", modelQFormat: "Q4.12" },
    // A seed and a fresh trial belong to equations with noise.
    { equations: ["dv/dt = -v + xi"], seed: 424242, trial: "fresh" as const,
      equationIrConfig: { ...equationIrConfig, model: { ...equationIrConfig.model, state_units: '["mV"]' } } },
  ]) {
    act(() => { useStudioStore.setState(before); });
    await choose("lif");
    expect(get()).toMatchObject({ error: null, modelQFormat, frequencyHz, equationIrConfig });
    expect(experiment()).toEqual(chosen);
    expect(get().result?.states).toEqual(result?.states);
  }
}, 120_000);
