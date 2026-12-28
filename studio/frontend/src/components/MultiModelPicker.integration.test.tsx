// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — choosing the models of an overlay, on the live catalogue

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { hostTime } from "../hostTime";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { useStudioStore } from "../stores/studio";
import MultiModelPicker, { MULTI_MODEL_LIMIT } from "./MultiModelPicker";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const originalHeaders = settings.requestHeaders;
const originalURL = dom.location.href;
const originalFlag = Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT");
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

const checkboxes = () => [...host.querySelectorAll<HTMLInputElement>("input[type=checkbox]")];
const nameOf = (box: HTMLInputElement) => box.closest("label")?.textContent ?? "";
const offered = () => checkboxes().map(nameOf);
const chosen = () => checkboxes().filter(({ checked }) => checked).map(nameOf);
const note = () => host.querySelector(".panel-note")?.textContent ?? null;
const button = () => {
  const found = host.querySelector("button");
  if (found === null) throw new Error("The panel has no button.");
  return found;
};

/** Tick or untick a model as a reader does. */
function click(name: string): void {
  const box = checkboxes().find((one) => nameOf(one) === name);
  if (box === undefined) throw new Error(`${name} is not offered.`);
  act(() => { box.click(); });
}

/** Type into the filter. */
function filter(text: string): void {
  const field = host.querySelector<HTMLInputElement>("input[type=search]");
  if (field === null) throw new Error("The panel has no filter.");
  act(() => {
    Reflect.set(HTMLInputElement.prototype, "value", text, field);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

/** Load the catalogue; the first model of it is opened and simulated. */
async function loadCatalogue(): Promise<void> {
  await act(async () => { await get().loadModels(); });
  await idle();
  expect(get()).toMatchObject({ error: null, modelsError: null });
}

/** Wait until nothing runs any more, and nothing is about to. */
async function idle(): Promise<void> {
  const settle = (ms: number) => act(() => new Promise<void>((resolve) => { setTimeout(resolve, ms); }));
  await settle(STUDIO_AUTO_SIMULATE_DELAY_MS + 50);
  const deadline = Date.now() + hostTime(60_000);
  while ((get().isSimulating || get().simulationQueued) && Date.now() < deadline) await settle(25);
  expect(get().isSimulating || get().simulationQueued).toBe(false);
}

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

beforeEach(() => {
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  act(() => { root.render(<MultiModelPicker />); });
});

afterEach(async () => {
  try {
    await idle();
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    host.remove();
    useStudioStore.setState(initial, true);
  }
});

afterAll(async () => {
  settings.requestHeaders = originalHeaders;
  dom.happyDOM.setURL(originalURL);
  if (originalFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", originalFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

it("says that the list has not come, and offers nothing to run, until it has", async () => {
  expect([offered(), note(), button().disabled]).toEqual([[], "The list of models is not loaded.", true]);
  await loadCatalogue();
  expect([offered(), note(), button().disabled]).toEqual([get().models.map(({ name }) => name), null, false]);
  expect(button().textContent).toBe("Overlay current");
});

it("shortens the list to the names that hold the text, and says so when none does", async () => {
  await loadCatalogue();
  filter(" FITZ ");
  expect(offered().length).toBeGreaterThan(1);
  expect(offered()).toEqual(get().models.map(({ name }) => name).filter((name) => name.toLowerCase().includes("fitz")));
  filter("no such name");
  expect([offered(), note()]).toEqual([[], "No model name contains “no such name”."]);
  filter("");
  expect(offered()).toHaveLength(get().models.length);
});

it("takes four models and no fifth, keeps them in sight, and gives a place back", async () => {
  await loadCatalogue();
  const four = ["AdExNeuron", "HodgkinHuxleyNeuron", "Izhikevich2007Neuron", "LapicqueNeuron"];
  four.forEach(click);
  expect(MULTI_MODEL_LIMIT).toBe(4);
  expect([chosen(), offered().slice(0, 4)]).toEqual([four, four]);
  expect(host.querySelector("h2")?.textContent).toBe("Multi-model (4 of 4)");
  // Every other model is out of reach, a chosen one is not.
  expect(checkboxes().filter(({ disabled }) => !disabled).map(nameOf)).toEqual(four);
  // The filter does not take a chosen model out of sight.
  filter("FitzHugh");
  expect(offered()).toEqual([...four, ...get().models.map(({ name }) => name).filter((name) => name.includes("FitzHugh"))]);

  click("HodgkinHuxleyNeuron");
  expect(chosen()).toEqual(["AdExNeuron", "Izhikevich2007Neuron", "LapicqueNeuron"]);
  expect(host.querySelector("h2")?.textContent).toBe("Multi-model (3 of 4)");
  click("FitzHughNagumoNeuron");
  expect(chosen()).toEqual(["AdExNeuron", "Izhikevich2007Neuron", "LapicqueNeuron", "FitzHughNagumoNeuron"]);
});

it("runs the chosen models together, and the open one when none is chosen", async () => {
  await loadCatalogue();
  const drawn = () => get().multiResults?.map(({ model_name: name }) => name);
  act(() => { button().click(); });
  // One run at a time.
  expect(button().disabled).toBe(true);
  await idle();
  expect([get().error, drawn()]).toEqual([null, [get().selectedModelName]]);
  expect(button().disabled).toBe(false);

  click("LapicqueNeuron");
  click("AdExNeuron");
  expect(button().textContent).toBe("Overlay 2");
  act(() => { button().click(); });
  await idle();
  expect([get().error, drawn()]).toEqual([null, ["LapicqueNeuron", "AdExNeuron"]]);
});
