// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The candidate panel names what is missing before it says that no service answers
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { once } from "node:events";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { candidateFromCatalogue, simulateCandidate } from "../api/candidatesApi";
import { failureText } from "../failureText";
import { useStudioStore } from "../stores/studio";
import CandidatePanel from "./CandidatePanel";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, url: dom.location.href };
const initial = useStudioStore.getState();
let host: HTMLElement;
let root: Root;

/** What the panel says of the last action. */
const status = () => host.querySelector("#candidate-outcome")?.textContent;

/**
 * Type into a field of the panel.
 *
 * @param id - The field.
 * @param value - What it holds afterwards.
 */
function type(id: string, value: string): void {
  const field = host.querySelector<HTMLInputElement>(`#${id}`);
  if (field === null) throw new Error(`The panel has no field ${id}.`);
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(field, value);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

/**
 * Press a button of the panel.
 *
 * @param label - What stands on it.
 */
function press(label: string): void {
  const button = [...host.querySelectorAll("button")].find(({ textContent }) => textContent === label);
  if (button === undefined) throw new Error(`The panel has no button ${label}.`);
  act(() => { button.click(); });
}

/** Press the button that simulates the draft. */
const simulate = () => { press("Simulate"); };

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  const closed = createServer().listen(0, "127.0.0.1");
  await once(closed, "listening");
  const { port } = closed.address() as AddressInfo;
  closed.close();
  await once(closed, "close");
  // Nobody listens here any more.
  dom.happyDOM.setURL(`http://127.0.0.1:${String(port)}`);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

beforeEach(async () => {
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  await act(async () => { root.render(<CandidatePanel />); await Promise.resolve(); });
});

afterEach(async () => {
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(() => {
  settings.requestHeaders = original.headers;
  dom.happyDOM.setURL(original.url);
});

it("asks for the numbers, then for the draft, and only then says that the service does not answer", async () => {
  const numbers = "Enter a number for the current and for the steps.";
  type("candidate-steps", "");
  simulate();
  expect(status()).toBe(numbers);
  type("candidate-steps", "10");
  type("candidate-current", "");
  simulate();
  expect(status()).toBe(numbers);
  type("candidate-current", "1");
  simulate();
  expect(status()).toBe("The draft is empty: import a candidate package or write one.");

  act(() => { useStudioStore.getState().setCandidateDraft("{}"); });
  const refusal = await simulateCandidate({}, 1, 10).then(() => "", failureText);
  expect(refusal).not.toBe("");
  simulate();
  await expect.poll(async () => {
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
    return status();
  }).toBe(refusal);
});

it("says why no catalogue draft could be prepared, and only beside the model it was asked for", async () => {
  const refusal = await candidateFromCatalogue("AdExNeuron").then(() => "", failureText);
  expect(refusal).not.toBe("");
  const start = () => host.querySelector('[aria-label="Start candidate from catalogue"]')?.textContent;
  const choose = (selectedModelName: string) => { act(() => { useStudioStore.setState({ selectedModelName }); }); };
  const answered = () => act(async () => { await dom.happyDOM.waitUntilComplete(); });
  const idle = "Prepare catalogue draft", busy = "Preparing catalogue draft…";
  choose("AdExNeuron");
  press(idle);
  expect(start()).toBe(`Selected catalogue model: AdExNeuron${busy}`);
  await answered();
  expect(start()).toBe(`Selected catalogue model: AdExNeuron${idle}${refusal}`);

  press(idle);
  choose("HodgkinHuxleyNeuron");
  await answered();
  expect(start()).toBe(`Selected catalogue model: HodgkinHuxleyNeuron${idle}`);
});
