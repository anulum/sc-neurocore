// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Connecting populations on the canvas, and the files behind its buttons
// @vitest-environment happy-dom

/**
 * What a reader does on the canvas itself and in the row of buttons above it, with a network and files of the service.
 *
 * The browser checks drag a connection with a real pointer. These cases connect by a click on each of the two handles,
 * which the canvas offers too, and follow the files from the button to the network that they become.
 */

import { resolveObjectURL } from "node:buffer";
import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import NetworkCanvas from "./NetworkCanvas";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const navigation = dom.happyDOM.settings.navigation;
const original = {
  headers: settings.requestHeaders, main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL,
};
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;
/** The files the page has saved, each read while its address was live. */
const saved: { name: string; bytes: Promise<Buffer> }[] = [];
const noteSaved = (event: Event) => {
  const link = event.target;
  if (!(link instanceof HTMLAnchorElement) || link.download === "") return;
  const payload = resolveObjectURL(link.href);
  if (payload === undefined) throw new Error("The link's address was gone before the click.");
  saved.push({ name: link.download, bytes: payload.arrayBuffer().then((bytes) => Buffer.from(bytes)) });
};

/** Let the service answer everything that the page has asked it. */
const answered = () => act(async () => { await dom.happyDOM.waitUntilComplete(); });
/** Which populations are connected, by their place in the network. */
const connections = () => {
  const ids = get().graphPopulations.map(({ id }) => id);
  return get().graphProjections.map(({ source, target }) => [ids.indexOf(source), ids.indexOf(target)]);
};

/**
 * Find one element of the panel.
 *
 * @param selector - Where it is.
 * @returns The element.
 */
function find(selector: string): HTMLElement {
  const found = host.querySelector<HTMLElement>(selector);
  if (found === null) throw new Error(`The panel has no ${selector}.`);
  return found;
}

/**
 * Press the button with this text and wait for what it asks of the service.
 *
 * @param text - What stands on it.
 */
async function press(text: string): Promise<void> {
  const button = [...host.querySelectorAll("button")].find(({ textContent }) => textContent === text);
  if (button === undefined) throw new Error(`The panel has no button ${text}.`);
  act(() => { button.click(); });
  await answered();
}

/**
 * Click the handle of a population.
 *
 * @param place - The population's place in the network.
 * @param side - Where a connection begins, or where it ends.
 */
async function clickHandle(place: number, side: "source" | "target"): Promise<void> {
  const id = get().graphPopulations[place]?.id ?? "";
  const handle = find(`.react-flow__node[data-id="${id}"] .react-flow__handle.${side}`);
  act(() => { handle.click(); });
  await answered();
}

/**
 * Choose files for the import, as the system's own dialogue hands them over.
 *
 * @param files - The files, none when the dialogue was left without a choice.
 */
async function choose(...files: File[]): Promise<void> {
  const input = find('input[aria-label="Import NIR network file"]') as HTMLInputElement;
  const transfer = new DataTransfer();
  for (const file of files) transfer.items.add(file);
  input.files = transfer.files;
  act(() => { input.dispatchEvent(new Event("change", { bubbles: true })); });
  await answered();
}

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  // A click on a link that saves a file leaves the page where it is.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  settings.requestHeaders = [
    { url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } },
  ];
  document.addEventListener("click", noteSaved, true);
});

beforeEach(async () => {
  saved.length = 0;
  await get().addPopulation("excitatory");
  await get().addPopulation("inhibitory");
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  await act(async () => { root.render(<NetworkCanvas />); await Promise.resolve(); });
  await answered();
});

afterEach(async () => {
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  document.removeEventListener("click", noteSaved, true);
  settings.requestHeaders = original.headers;
  navigation.disableMainFrameNavigation = original.main;
  navigation.disableFallbackToSetURL = original.fallback;
  await server?.stop();
});

it("connects two populations by a click on the handle of each", async () => {
  await clickHandle(0, "source");
  expect(connections()).toEqual([]);
  await clickHandle(1, "target");
  expect(connections()).toEqual([[0, 1]]);
  expect(get().error).toBeNull();
});

it("saves the network as a NIR file and reads the chosen file back in its place", async () => {
  const before = get().graphPopulations.map(({ model, count }) => ({ model, count }));
  await press("Export NIR");
  expect(saved.map(({ name }) => name)).toEqual(["network.nir"]);
  const bytes = new Uint8Array(await saved[0]?.bytes ?? []);
  await press("+ Exc");
  const longer = get().graphPopulations;
  expect(longer).toHaveLength(3);

  // The button opens the system's dialogue. Left without a choice, it changes nothing.
  let opened = 0;
  find('input[aria-label="Import NIR network file"]').addEventListener("click", () => { opened += 1; });
  await press("Import NIR");
  expect(opened).toBe(1);
  await choose();
  expect(get().graphPopulations).toBe(longer);

  await choose(new File([bytes], "network.nir"));
  expect(get().error).toBeNull();
  expect(get().graphPopulations.map(({ model, count }) => ({ model, count }))).toEqual(before);
  expect(host.textContent).toContain("Imported a NIR file this Studio wrote");
  // Emptied, so that the same file can be chosen again.
  expect((find('input[aria-label="Import NIR network file"]') as HTMLInputElement).value).toBe("");
});

it("saves a notebook of the network", async () => {
  await press("Notebook");
  expect(saved.map(({ name }) => name)).toEqual(["network-tutorial.ipynb"]);
  expect(JSON.parse(String(await saved[0]?.bytes))).toMatchObject({ nbformat: 4 });
  expect(host.textContent).toContain("Notebook written");
});

it("warns beside a run whose populations spike as fast as its steps allow, and says all that the service sends", async () => {
  const [first] = get().graphPopulations;
  act(() => {
    useStudioStore.setState({ duration: 10 });
    get().updatePopulation(first?.id ?? "", { drive: { kind: "constant", current: 1e4 } });
  });
  await press("Simulate");
  expect(get().error).toBeNull();
  // The strip has a word in place of each of these. No run of this service needs one.
  expect(get().graphSimResult).toMatchObject({
    success: true, dt: 0.1, populations: [{ label: "Exc 0", mean_rate_hz: 10_000 }, { label: "Inh 1", mean_rate_hz: 0 }],
    topology: { n_synapses: 0 }, execution: { backend: { selected: "python", rejected: [{ name: "rust-network-runner" }] } },
  });
  expect(find('[data-testid="graph-saturation-warning"]').textContent).toMatch(/^Exc 0 spikes on 100 % of steps: the time step sets this rate/);
  // Every neuron spikes on each of the hundred steps.
  expect(host.textContent).toContain(`Exc 0: ${String((first?.count ?? 0) * 100)} spikes, `);
  expect(host.textContent).toContain("backend: python (rejected: rust-network-runner)");
});
