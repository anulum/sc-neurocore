// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Models of the live catalogue side by side, beginning with the open one

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import ModelComparison, { SIDE_BY_SIDE_LIMIT } from "./ModelComparison";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.requestHeaders;
const get = useStudioStore.getState;
const initial = get();
const originalUrl = window.location.href;
const actFlag = Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT");
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true);
  server = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  dom.happyDOM.setURL(server.origin);
});

beforeEach(() => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => { root.render(<ModelComparison />); });
});

afterEach(() => {
  act(() => { root.unmount(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original;
  dom.happyDOM.setURL(originalUrl);
  if (actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", actFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

/** The heading, the ticked boxes and the columns of the table, by the labels a reader sees. */
const seen = () => ({
  heading: host.querySelector("h2")?.textContent,
  ticked: Array.from(host.querySelectorAll("label"))
    .filter((label) => label.querySelector("input")?.checked === true).map(({ textContent }) => textContent).sort(),
  columns: Array.from(host.querySelectorAll("th"), ({ textContent }) => textContent).slice(1),
});

/**
 * Find one model by its visible label.
 *
 * @param label - The model, as the list names it.
 * @returns The checkbox for that catalogue entry.
 */
function boxFor(label: string): HTMLInputElement {
  const row = Array.from(host.querySelectorAll("label")).find(({ textContent }) => textContent === label);
  const box = row?.querySelector("input");
  if (!box) throw new Error(`The list has no ${label}.`);
  return box;
}

/**
 * Choose a model or take it out of the comparison.
 *
 * @param label - The name shown beside the checkbox.
 */
function click(label: string): void {
  act(() => { boxFor(label).click(); });
}

/** The values the table has for one attribute. */
const values = (attribute: string) => Array.from(host.querySelectorAll("tbody tr"))
  .filter((row) => row.firstChild?.textContent === attribute)
  .flatMap((row) => Array.from(row.querySelectorAll("td"), ({ textContent }) => textContent).slice(1));

/**
 * Open a model on the running service and verify its first simulation.
 *
 * @param name - The full model name used by the service.
 */
async function openModel(name: string): Promise<void> {
  await act(async () => { await get().selectModel(name); });
  expect(get().error).toBeNull();
  expect(get().modelDetail?.name).toBe(name);
  expect(get().result?.model_name).toBe(name);
}

/** Load the catalogue after the reader already has a model open. */
async function showCatalogue(): Promise<void> {
  await openModel("MorrisLecarNeuron");
  await act(async () => { await get().loadModels(); });
  expect(get().modelsError).toBeNull();
  expect(get().models.length).toBeGreaterThan(SIDE_BY_SIDE_LIMIT);
}

/**
 * Save through the session menu's action and find the entry it added.
 *
 * @param name - The session title.
 * @returns The identifier for opening and deleting the saved entry.
 */
function saveSession(name: string) {
  act(() => { expect(get().saveSession(name).status).toBe("ok"); });
  const saved = get().savedSessions.find((session) => session.name === name);
  if (!saved) throw new Error(`The saved session ${name} was not listed.`);
  return saved.id;
}

/** What the comparison panel announces about missing catalogue entries. */
const notice = () => host.querySelector('[role="status"]')?.textContent;

it("starts with the first catalogue entry and runs that model on a fresh page", async () => {
  expect(get().models).toHaveLength(0);
  expect(get().selectedModelName).toBe("");
  expect(seen()).toEqual({ heading: "Side-by-side (0 of 4)", ticked: [], columns: [] });
  expect(notice()).toBeUndefined();

  await act(async () => { await get().loadModels(); });
  expect(get().modelsError).toBeNull();
  expect(get().error).toBeNull();
  const first = get().models[0];
  const label = host.querySelector("label")?.textContent.trim();
  if (!first || !label) throw new Error("The first catalogue entry has no label.");
  expect(get().selectedModelName).toBe(first.name);
  expect(get().modelDetail?.name).toBe(first.name);
  expect(get().result?.model_name).toBe(first.name);
  expect(seen()).toEqual({ heading: "Side-by-side (1 of 4)", ticked: [label], columns: [label] });
  expect(values("params")).toEqual([String(first.n_params)]);
  expect(values("state vars")).toEqual([String(first.n_state_vars)]);
  expect(notice()).toBeUndefined();
});

it("reports a missing name only once the catalogue arrives and follows the next open model", async () => {
  const missing = "FormerCatalogueNeuron";
  await act(async () => { await get().selectModel(missing); });
  expect(get().error).toContain(missing);
  expect(get().models).toHaveLength(0);
  expect(notice()).toBeUndefined();

  await act(async () => { await get().loadModels(); });
  expect(get().modelsError).toBeNull();
  expect(get().models.length).toBeGreaterThan(SIDE_BY_SIDE_LIMIT);
  expect(seen()).toEqual({ heading: "Side-by-side (0 of 4)", ticked: [], columns: [] });
  expect(notice()).toBe(`The catalogue does not include ${missing}.`);

  await openModel("AdExNeuron");
  expect(notice()).toBeUndefined();
  expect(seen()).toEqual({ heading: "Side-by-side (1 of 4)", ticked: ["AdEx"], columns: ["AdEx"] });
});

it("gives all four places back when a restored model is missing", async () => {
  await showCatalogue();
  const missing = "NoSuchNeuron";
  expect(get().models.some((model) => model.name === missing)).toBe(false);
  await act(async () => { await get().selectModel(missing); });
  expect(get().error).toContain(missing);
  expect(get().selectedModelName).toBe(missing);
  const id = saveSession("Old catalogue");
  try {
    await openModel("AdExNeuron");
    expect(seen().columns).toEqual(["AdEx"]);
    await act(async () => {
      get().loadSession(id);
      await expect.poll(() => get().error).toContain(missing);
    });
    expect(get().selectedModelName).toBe(missing);
    expect(get().modelDetail).toBeNull();
    expect(seen()).toEqual({ heading: "Side-by-side (0 of 4)", ticked: [], columns: [] });
    const restoredNotice = notice();
    const choices = ["AstrocyteModel", "AstrocyteNeuron", "AdEx", "MorrisLecar"];
    for (const label of choices) click(label);
    expect(seen().columns).toEqual(choices);
    expect(seen().heading).toBe("Side-by-side (4 of 4)");
    expect(restoredNotice).toBe(`The catalogue does not include ${missing}.`);
    expect(notice()).toBeUndefined();
    expect(boxFor("FitzHughNagumo").disabled).toBe(true);
    click("FitzHughNagumo");
    expect(seen().columns).toEqual(choices);
    click("AdEx");
    expect(boxFor("FitzHughNagumo").disabled).toBe(false);
    click("FitzHughNagumo");
    const replacement = ["AstrocyteModel", "AstrocyteNeuron", "MorrisLecar", "FitzHughNagumo"];
    expect(seen().columns).toEqual(replacement);
    await act(async () => { await get().loadModels(); });
    expect(get().modelsError).toBeNull();
    expect(seen().columns).toEqual(replacement);
    expect(get().selectedModelName).toBe(missing);
    expect(notice()).toBeUndefined();
    await openModel("AdExNeuron");
    expect(seen().columns).toEqual(replacement);
  } finally {
    act(() => { get().deleteSession(id); });
  }
});

it("offers every model of the catalogue in a group with a name of its own", async () => {
  await showCatalogue();
  // The overlay has a list of the same names; without this one a screen reader hears two alike.
  const group = host.querySelector('[role="group"]');
  expect(group?.getAttribute("aria-label")).toBe("Models to compare side by side");
  expect(group?.querySelectorAll('input[type="checkbox"]')).toHaveLength(get().models.length);
  const labels = Array.from(host.querySelectorAll("label"), (label) => label.textContent.trim());
  expect(labels).not.toContain("");
  expect(new Set(labels).size).toBe(get().models.length);
});

it("begins with the open model and follows it until the reader chooses", async () => {
  await showCatalogue();
  expect(seen()).toEqual({ heading: "Side-by-side (1 of 4)", ticked: ["MorrisLecar"], columns: ["MorrisLecar"] });
  await openModel("AdExNeuron");
  expect(seen()).toEqual({ heading: "Side-by-side (1 of 4)", ticked: ["AdEx"], columns: ["AdEx"] });
});

it("puts the next model beside the open one, with what the catalogue says of both", async () => {
  await showCatalogue();
  click("AdEx");
  expect(seen()).toEqual({ heading: "Side-by-side (2 of 4)", ticked: ["AdEx", "MorrisLecar"], columns: ["MorrisLecar", "AdEx"] });
  const { models } = get();
  const [lecar, adex] = ["MorrisLecarNeuron", "AdExNeuron"].map((name) => models.find((model) => model.name === name));
  expect(values("params")).toEqual([String(lecar?.n_params), String(adex?.n_params)]);
  expect(values("doi")).toEqual([lecar?.provenance?.doi, adex?.provenance?.doi].map((doi) => doi ?? "—"));

  // What was chosen stays when another model is opened.
  await openModel("HodgkinHuxleyNeuron");
  expect(seen().columns).toEqual(["MorrisLecar", "AdEx"]);
});

it("keeps the two astrocytes distinct in the list and under each table heading", async () => {
  await showCatalogue();
  click("MorrisLecar");
  const names = ["AstrocyteModel", "AstrocyteNeuron"];
  for (const name of names) click(name);
  expect(seen()).toEqual({ heading: "Side-by-side (2 of 4)", ticked: names, columns: names });
  const { models } = get();
  const chosen = names.map((name) => {
    const model = models.find((entry) => entry.name === name);
    if (!model) throw new Error(`No catalogue entry for ${name}.`);
    return model;
  });
  const params = chosen.map((model) => String(model.n_params));
  const states = chosen.map((model) => String(model.n_state_vars));
  expect(values("params")).toEqual(params);
  expect(values("state vars")).toEqual(states);
  expect(new Set(chosen.map((model) => `${String(model.n_params)}/${String(model.n_state_vars)}`)).size).toBe(2);
  click("AstrocyteModel");
  expect(seen().columns).toEqual(["AstrocyteNeuron"]);
  expect(values("params")).toEqual(params.slice(1));
});

it("is empty while no model is open, and has all four places then", async () => {
  expect(get().selectedModelName).toBe("");
  const id = saveSession("Before choosing a model");
  try {
    await showCatalogue();
    expect(seen().columns).toEqual(["MorrisLecar"]);
    act(() => { get().loadSession(id); });
    expect(get().selectedModelName).toBe("");
    expect(notice()).toBeUndefined();
  } finally {
    act(() => { get().deleteSession(id); });
  }
  expect(seen()).toEqual({ heading: "Side-by-side (0 of 4)", ticked: [], columns: [] });
  for (const label of ["AdEx", "HodgkinHuxley", "WangBuzsaki", "MorrisLecar"]) click(label);
  expect(seen().heading).toBe("Side-by-side (4 of 4)");
});

it("takes a model away again, down to none", async () => {
  await showCatalogue();
  click("AdEx");
  click("MorrisLecar");
  expect(seen()).toEqual({ heading: "Side-by-side (1 of 4)", ticked: ["AdEx"], columns: ["AdEx"] });
  click("AdEx");
  expect(seen()).toEqual({ heading: "Side-by-side (0 of 4)", ticked: [], columns: [] });
  expect(host.querySelector("table")).toBeNull();
});

it("closes the other boxes while the table is full, and opens them when a place is free", async () => {
  await showCatalogue();
  const open = () => Array.from(host.querySelectorAll("input")).filter(({ disabled }) => !disabled).length;
  const all = get().models.length;
  expect(open()).toBe(all);
  for (const label of ["AdEx", "HodgkinHuxley", "WangBuzsaki"]) click(label);
  expect(seen().columns).toHaveLength(SIDE_BY_SIDE_LIMIT);
  expect(open()).toBe(SIDE_BY_SIDE_LIMIT);
  click("FitzHughNagumo");
  expect(seen().columns).toEqual(["MorrisLecar", "AdEx", "HodgkinHuxley", "WangBuzsaki"]);
  click("MorrisLecar");
  expect(open()).toBe(all);
});
