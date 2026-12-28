// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the delete key of the network canvas, on a running service

// @vitest-environment happy-dom

/**
 * What one press of the delete key takes out of the network, and what one step back returns.
 *
 * The canvas library reports one deletion in parts, the projections before the populations. These cases press the
 * keys a reader presses, on the canvas as the workbench shows it, with populations and projections the service made.
 */

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import KeyboardHelp from "./KeyboardHelp";
import NetworkCanvas from "./NetworkCanvas";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;
/** The populations of the network each case begins with, in the order they were made. */
let ids: string[] = [];

/** The network on the canvas, as the store holds it. */
const network = () => ({ populations: get().graphPopulations, projections: get().graphProjections });
/** Which populations and which connections are left, by their place in the network the case began with. */
const left = () => ({
  populations: get().graphPopulations.map(({ id }) => ids.indexOf(id)),
  projections: get().graphProjections.map(({ source, target }) => [ids.indexOf(source), ids.indexOf(target)]),
});

/**
 * Press and release a key.
 *
 * @param on - The element that has the focus.
 * @param key - The key.
 * @param held - Modifiers held down meanwhile.
 */
async function press(on: HTMLElement, key: string, held: KeyboardEventInit = {}): Promise<void> {
  for (const kind of ["keydown", "keyup"]) {
    await act(async () => {
      on.dispatchEvent(new KeyboardEvent(kind, { key, code: key, bubbles: true, cancelable: true, ...held }));
      await Promise.resolve();
    });
  }
}

/**
 * Find what the canvas draws for one population.
 *
 * @param place - The population's place in the network the case began with.
 * @returns The node.
 */
function nodeOf(place: number): HTMLElement {
  const node = host.querySelector<HTMLElement>(`.react-flow__node[data-id="${ids[place] ?? ""}"]`);
  if (node === null) throw new Error(`The canvas draws no population ${String(place)}.`);
  return node;
}

/**
 * Press the button with this accessible name.
 *
 * @param name - The name.
 */
async function click(name: string): Promise<void> {
  const button = host.querySelector<HTMLButtonElement>(`button[aria-label="${name}"]`);
  if (button === null) throw new Error(`The page has no button ${name}.`);
  await act(async () => { button.click(); await Promise.resolve(); });
}

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [
    { url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } },
  ];
});

beforeEach(async () => {
  for (const kind of ["excitatory", "inhibitory", "excitatory"] as const) await get().addPopulation(kind);
  ids = get().graphPopulations.map(({ id }) => id);
  const [first = "", second = "", third = ""] = ids;
  await get().addProjection(first, second);
  await get().addProjection(second, third);
  await get().addProjection(third, first);
  expect(left()).toEqual({ populations: [0, 1, 2], projections: [[0, 1], [1, 2], [2, 0]] });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  await act(async () => { root.render(<><NetworkCanvas /><KeyboardHelp /></>); await Promise.resolve(); });
  // The page asks for the list of models as it opens; no case is to end while that answer is still on its way.
  await act(async () => { await dom.happyDOM.waitUntilComplete(); });
  expect(get().graphModels).not.toEqual([]);
});

afterEach(async () => {
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = headers;
  await server?.stop();
});

describe("a frame drawn on the network canvas", () => {
  it("chooses the populations in it and opens none of the connections between them", async () => {
    const pane = host.querySelector(".react-flow__pane");
    if (pane === null) throw new Error("The canvas has no pane.");
    // The canvas reads from the pointer, too, that Shift is still held.
    const point = (kind: string, at: number) => pane.dispatchEvent(new PointerEvent(kind, {
      bubbles: true, cancelable: true, button: 0, clientX: at, clientY: at, isPrimary: true, pointerId: 1, pointerType: "mouse",
      shiftKey: true,
    }));
    const shift = async (kind: string) => {
      await act(async () => {
        window.dispatchEvent(new KeyboardEvent(kind, { key: "Shift", code: "ShiftLeft", shiftKey: kind === "keydown" }));
        await Promise.resolve();
      });
    };
    await shift("keydown");
    await act(async () => {
      point("pointerdown", 1);
      point("pointermove", 40);
      // The canvas moves under a frame at its border with every drawing until the button is let go, so all of it is one
      // step for React.
      for (let drawing = 0; drawing < 20; drawing += 1) {
        await new Promise((resolve) => { requestAnimationFrame(resolve); });
      }
      point("pointerup", 40);
    });
    await shift("keyup");
    expect([...get().selectedPopulationIds].sort()).toEqual([...ids].sort());
    expect(get().selectedProjectionId).toBeNull();
  });
});

describe("the delete key on the network canvas", () => {
  it.each(["Backspace", "Delete"])("takes a population with its projections by %s, and one step back returns them together", async (key) => {
    const before = network(), steps = get().graphHistory.past.length;
    await press(nodeOf(1), "Enter");
    await press(nodeOf(1), key);
    expect(left()).toEqual({ populations: [0, 2], projections: [[2, 0]] });
    expect(get().graphHistory.past).toHaveLength(steps + 1);
    await click("Undo the last graph edit");
    expect(network()).toEqual(before);
    await click("Redo the last undone graph edit");
    expect(left()).toEqual({ populations: [0, 2], projections: [[2, 0]] });
  });

  it("takes several chosen populations as one edit", async () => {
    const before = network(), steps = get().graphHistory.past.length;
    await press(nodeOf(1), "Enter");
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Control", code: "ControlLeft", ctrlKey: true }));
      await Promise.resolve();
    });
    await press(nodeOf(2), "Enter", { ctrlKey: true });
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keyup", { key: "Control", code: "ControlLeft" }));
      await Promise.resolve();
    });
    expect(get().selectedPopulationIds).toEqual([ids[1], ids[2]]);
    await press(nodeOf(2), "Backspace");
    expect(left()).toEqual({ populations: [0], projections: [] });
    expect(get().graphHistory.past).toHaveLength(steps + 1);
    await click("Undo the last graph edit");
    expect(network()).toEqual(before);
    await click("Redo the last undone graph edit");
    expect(left()).toEqual({ populations: [0], projections: [] });
  });

  it.each(["Backspace", "Delete"])("takes a chosen projection alone by %s, and one step back returns it", async (key) => {
    const before = network(), steps = get().graphHistory.past.length;
    await act(async () => { get().selectProjection(get().graphProjections[1]?.id ?? ""); await Promise.resolve(); });
    await press(host, key);
    expect(left()).toEqual({ populations: [0, 1, 2], projections: [[0, 1], [2, 0]] });
    expect(get().selectedProjectionId).toBeNull();
    expect(get().graphHistory.past).toHaveLength(steps + 1);
    await click("Undo the last graph edit");
    expect(network()).toEqual(before);
    await press(host, key);
    expect(network()).toEqual(before);
  });

  it("lets go of a projection when a population is chosen instead", async () => {
    await act(async () => { get().selectProjection(get().graphProjections[0]?.id ?? ""); await Promise.resolve(); });
    await press(nodeOf(2), "Enter");
    expect(get().selectedProjectionId).toBeNull();
    await press(nodeOf(2), "Delete");
    expect(left()).toEqual({ populations: [0, 1], projections: [[0, 1]] });
  });

  it("takes nothing while a dialogue is open, and the choice once it is closed", async () => {
    const before = network(), history = get().graphHistory;
    await press(nodeOf(1), "Enter");
    await press(nodeOf(1), "?");
    const dialogue = host.querySelector("dialog");
    if (!dialogue?.open) throw new Error("The help did not open.");
    const close = dialogue.querySelector("button");
    if (close === null) throw new Error("The help has no button.");
    await press(close, "Backspace");
    expect(network()).toEqual(before);
    expect(get().graphHistory).toBe(history);
    await act(async () => { close.click(); await Promise.resolve(); });
    expect(dialogue.open).toBe(false);
    await press(nodeOf(1), "Backspace");
    expect(left()).toEqual({ populations: [0, 2], projections: [[2, 0]] });
  });

  it("takes nothing while the table stands in for the canvas, and the choice once it is back", async () => {
    const before = network(), history = get().graphHistory;
    await press(nodeOf(1), "Enter");
    const toggle = host.querySelector<HTMLButtonElement>("button[aria-pressed]");
    if (toggle === null) throw new Error("The page has no button for the table.");
    await act(async () => { toggle.click(); await Promise.resolve(); });
    expect(host.querySelector("table")).not.toBeNull();
    await press(toggle, "Backspace");
    expect(network()).toEqual(before);
    expect(get().graphHistory).toBe(history);
    await act(async () => { toggle.click(); await Promise.resolve(); });
    await press(nodeOf(1), "Backspace");
    expect(left()).toEqual({ populations: [0, 2], projections: [[2, 0]] });
  });

  it("leaves the network and its history as they are when nothing is chosen", async () => {
    const before = network(), history = get().graphHistory;
    await press(nodeOf(1), "Backspace");
    expect(network()).toEqual(before);
    expect(get().graphHistory).toBe(history);
  });
});
