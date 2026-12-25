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
const initial = useStudioStore.getState();
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true);
  server = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  dom.happyDOM.setURL(server.origin);
}, 90_000);

beforeEach(async () => {
  await useStudioStore.getState().loadModels();
  useStudioStore.setState({ selectedModelName: "MorrisLecarNeuron" });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => { root.render(<ModelComparison />); });
}, 60_000);

afterEach(() => {
  act(() => { root.unmount(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original;
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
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
 * Click the box of a model.
 *
 * @param label - The model, as the list names it.
 */
function click(label: string): void {
  const row = Array.from(host.querySelectorAll("label")).find(({ textContent }) => textContent === label);
  const box = row?.querySelector("input");
  if (!box) throw new Error(`The list has no ${label}.`);
  act(() => { box.click(); });
}

/** The values the table has for one attribute. */
const values = (attribute: string) => Array.from(host.querySelectorAll("tbody tr"))
  .filter((row) => row.firstChild?.textContent === attribute)
  .flatMap((row) => Array.from(row.querySelectorAll("td"), ({ textContent }) => textContent).slice(1));

it("offers every model of the catalogue in a group with a name of its own", () => {
  // The overlay has a list of the same names; without this one a screen reader hears two alike.
  const group = host.querySelector('[role="group"]');
  expect(group?.getAttribute("aria-label")).toBe("Models to compare side by side");
  expect(group?.querySelectorAll('input[type="checkbox"]')).toHaveLength(useStudioStore.getState().models.length);
});

it("begins with the open model and follows it until the reader chooses", () => {
  expect(seen()).toEqual({ heading: "Side-by-side (1 of 4)", ticked: ["MorrisLecar"], columns: ["MorrisLecar"] });
  act(() => { useStudioStore.setState({ selectedModelName: "AdExNeuron" }); });
  expect(seen()).toEqual({ heading: "Side-by-side (1 of 4)", ticked: ["AdEx"], columns: ["AdEx"] });
});

it("puts the next model beside the open one, with what the catalogue says of both", () => {
  click("AdEx");
  expect(seen()).toEqual({ heading: "Side-by-side (2 of 4)", ticked: ["AdEx", "MorrisLecar"], columns: ["MorrisLecar", "AdEx"] });
  const { models } = useStudioStore.getState();
  const [lecar, adex] = ["MorrisLecarNeuron", "AdExNeuron"].map((name) => models.find((model) => model.name === name));
  expect(values("params")).toEqual([String(lecar?.n_params), String(adex?.n_params)]);
  expect(values("doi")).toEqual([lecar?.provenance?.doi, adex?.provenance?.doi].map((doi) => doi ?? "—"));

  // What was chosen stays when another model is opened.
  act(() => { useStudioStore.setState({ selectedModelName: "HodgkinHuxleyNeuron" }); });
  expect(seen().columns).toEqual(["MorrisLecar", "AdEx"]);
});

it("is empty while no model is open, and has all four places then", () => {
  act(() => { useStudioStore.setState({ selectedModelName: "" }); });
  expect(seen()).toEqual({ heading: "Side-by-side (0 of 4)", ticked: [], columns: [] });
  for (const label of ["AdEx", "HodgkinHuxley", "WangBuzsaki", "MorrisLecar"]) click(label);
  expect(seen().heading).toBe("Side-by-side (4 of 4)");
});

it("takes a model away again, down to none", () => {
  click("AdEx");
  click("MorrisLecar");
  expect(seen()).toEqual({ heading: "Side-by-side (1 of 4)", ticked: ["AdEx"], columns: ["AdEx"] });
  click("AdEx");
  expect(seen()).toEqual({ heading: "Side-by-side (0 of 4)", ticked: [], columns: [] });
  expect(host.querySelector("table")).toBeNull();
});

it("closes the other boxes while the table is full, and opens them when a place is free", () => {
  const open = () => Array.from(host.querySelectorAll("input")).filter(({ disabled }) => !disabled).length;
  const all = useStudioStore.getState().models.length;
  expect(open()).toBe(all);
  for (const label of ["AdEx", "HodgkinHuxley", "WangBuzsaki"]) click(label);
  expect(seen().columns).toHaveLength(SIDE_BY_SIDE_LIMIT);
  expect(open()).toBe(SIDE_BY_SIDE_LIMIT);
  click("FitzHughNagumo");
  expect(seen().columns).toEqual(["MorrisLecar", "AdEx", "HodgkinHuxley", "WangBuzsaki"]);
  click("MorrisLecar");
  expect(open()).toBe(all);
});
