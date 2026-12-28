// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Mounted network editor with the real simulation API
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { beforeAll, expect, it } from "vitest";
import { fetchGraphModels, graphModelContract } from "../src/api/client";
import { startCandidateTestServer } from "../src/candidateTestServer";
import NetworkCanvas from "../src/components/NetworkCanvas";
import { useStudioStore } from "../src/stores/studio";

beforeAll(() => {
  const key = "IS_REACT_ACT_ENVIRONMENT";
  const prior = Object.getOwnPropertyDescriptor(globalThis, key);
  Reflect.set(globalThis, key, true);
  return () => {
    if (prior) Object.defineProperty(globalThis, key, prior);
    else Reflect.deleteProperty(globalThis, key);
  };
});

it("binds quick simulation totals to the network currently shown in the table", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const initial = useStudioStore.getState();
  const settings = dom.happyDOM.settings.fetch;
  const previous = settings.interceptor;
  const headers = settings.requestHeaders;
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  const state = useStudioStore.getState;
  const button = (title: string) => {
    const control = Array.from(container.querySelectorAll("button")).find(
      (item) => item.textContent.trim() === title,
    );
    if (!control) throw new Error(`Missing ${title}`);
    return control;
  };
  const click = (title: string) => { act(() => { button(title).click(); }); };
  const wait = async (ready: () => boolean) => {
    await act(async () => {
      await expect.poll(() => state().error ?? ready()).toBe(true);
    });
  };
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  let responses = 0;
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    settings.interceptor = {
      afterAsyncResponse: async ({ request, response }) => {
        if (new URL(request.url).pathname === "/api/graph/simulate" && response.ok && ++responses === 2) {
          await pending;
        }
      },
    };
    act(() => { root.render(<NetworkCanvas />); });
    expect(button("Simulate").disabled).toBe(true);
    click("Table view");
    click("+ Exc");
    click("+ Inh");
    await wait(() => state().graphPopulations.length === 2);
    const [source, target] = state().graphPopulations;
    if (!source || !target) throw new Error("Both populations are required");
    for (const [name, population] of [["source", source], ["target", target]] as const) {
      const select = container.querySelector<HTMLSelectElement>(`[aria-label="Projection ${name} population"]`);
      if (!select) throw new Error(`Missing ${name}`);
      act(() => {
        select.value = population.id;
        select.dispatchEvent(new Event("change", { bubbles: true }));
      });
    }
    click("Connect");
    await wait(() => state().graphProjections.length === 1);
    expect(state().graphProjections[0]).toMatchObject({ source: source.id, target: target.id });
    click("Simulate");
    expect(button("Simulating…").disabled).toBe(true);
    await wait(() => !state().isSimulating);
    expect(container.textContent).toContain(`Neurons: ${source.count + target.count}`);
    for (const population of [source, target]) {
      expect(container.textContent).toContain(`${population.label}: `);
    }
    const completed = state().graphSimResult;
    act(() => { state().updatePopulation(source.id, { position: { x: 80, y: 160 } }); });
    expect(state().graphSimResult).toBe(completed);
    const editEdge = container.querySelector<HTMLButtonElement>('button[aria-label^="Edit projection "]');
    if (!editEdge) throw new Error("Missing projection editor");
    act(() => { editEdge.click(); });
    expect(document.activeElement?.closest("section")?.getAttribute("aria-label")).toMatch(/^Projection /);
    expect(state().graphSimResult).toBe(completed);
    const remove = container.querySelector<HTMLButtonElement>('button[aria-label^="Delete "]');
    if (!remove) throw new Error("Missing projection removal");
    act(() => { remove.click(); });
    expect(state().graphProjections).toHaveLength(0);
    expect(container.textContent).not.toContain("Neurons:");
    click("Simulate");
    await wait(() => responses === 2);
    click("Undo");
    expect(state().graphProjections).toHaveLength(1);
    release();
    await wait(() => !state().isSimulating);
    expect(container.textContent).not.toContain("Neurons:");
    expect(state().graphSimResult).toBeNull();
    click("Simulate");
    await wait(() => !state().isSimulating);
    expect(container.textContent).toContain("Neurons:");
    const editTarget = container.querySelector<HTMLButtonElement>(`button[aria-label="Edit population ${target.label}"]`);
    if (!editTarget) throw new Error("Missing population editor");
    act(() => { editTarget.click(); });
    const editor = document.activeElement?.closest("section");
    expect(editor?.getAttribute("aria-label")).toBe(`Population ${target.label}`);
    const label = Array.from(container.querySelectorAll("label")).find((item) => item.textContent === "Neurons");
    const input = label && document.getElementById(label.htmlFor);
    if (!(input instanceof HTMLInputElement)) throw new Error("Missing neuron count");
    act(() => {
      Reflect.set(HTMLInputElement.prototype, "value", String(target.count + 1), input);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    expect(state().graphPopulations[1]?.count).toBe(target.count + 1);
    expect(container.textContent).not.toContain("Neurons:");
    click("Simulate");
    await wait(() => !state().isSimulating);
    expect(container.textContent).toContain(`Neurons: ${source.count + target.count + 1}`);
    act(() => { state().setDt(state().dt / 2); });
    expect(container.textContent).not.toContain("Neurons:");
    click("Simulate");
    await wait(() => !state().isSimulating);
    expect(container.textContent).toContain(`× ${state().dt} ms`);
    click("+ Exc");
    await wait(() => state().graphPopulations.length === 3);
    expect(container.textContent).not.toContain("Neurons:");
  } finally {
    release();
    act(() => { root.unmount(); });
    container.remove();
    // Let the last model request settle before restoring the shared store.
    await dom.happyDOM.waitUntilComplete();
    settings.interceptor = previous;
    settings.requestHeaders = headers;
    useStudioStore.setState(initial, true);
    await server.stop();
  }
});

it("keeps canvas selection on the copied population until undo", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const initial = useStudioStore.getState();
  const settings = dom.happyDOM.settings.fetch;
  const previous = settings.interceptor;
  const headers = settings.requestHeaders;
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  const state = useStudioStore.getState;
  const button = (title: string) => {
    const control = Array.from(container.querySelectorAll("button")).find(
      (item) => item.textContent.trim() === title,
    );
    if (!control) throw new Error(`Missing ${title}`);
    return control;
  };
  const click = (title: string) => { act(() => { button(title).click(); }); };
  const wait = async (ready: () => boolean) => {
    await act(async () => {
      await expect.poll(() => state().error ?? ready()).toBe(true);
    });
  };
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    act(() => { root.render(<NetworkCanvas />); });
    click("+ Exc");
    await wait(() => state().graphPopulations.length === 1);
    const source = state().graphPopulations[0];
    const node = container.querySelector(".react-flow__node");
    if (!source || !(node instanceof HTMLElement)) throw new Error("Missing population");
    const key = (value: string) => {
      act(() => { node.dispatchEvent(new KeyboardEvent("keydown", { key: value, bubbles: true })); });
    };
    key("Enter");
    expect(button("Duplicate").disabled).toBe(false);
    expect(state().selectedPopulationIds).toEqual([source.id]);
    expect(node.classList.contains("selected")).toBe(true);
    const history = state().graphHistory;
    key("ArrowRight");
    expect(state().graphPopulations[0]?.position.x).toBeGreaterThan(source.position.x);
    expect(state().graphHistory).toBe(history);
    act(() => { node.click(); });
    expect(state().selectedPopulationId).toBe(source.id);
    click("Duplicate");
    await wait(() => state().graphPopulations.length === 2);
    const copy = state().graphPopulations[1];
    if (!copy) throw new Error("Missing copy");
    expect(copy.label).toBe(source.label + " copy");
    expect(state().selectedPopulationIds).toEqual([copy.id]);
    expect(container.querySelector(".react-flow__node.selected")?.getAttribute("data-id")).toBe(copy.id);
    expect(state().selectedPopulationId).toBeNull();
    click("Undo");
    expect(state().graphPopulations.map(pop => pop.id)).toEqual([source.id]);
    expect(button("Duplicate").disabled).toBe(true);
    click("Redo");
    expect(state().graphPopulations[1]?.id).toBe(copy.id);
    expect(button("Duplicate").disabled).toBe(true);
    key("Enter");
    const pane = container.querySelector(".react-flow__pane");
    if (!(pane instanceof HTMLElement)) throw new Error("Missing canvas");
    act(() => { pane.click(); });
    expect(button("Duplicate").disabled).toBe(true);
  } finally {
    act(() => { root.unmount(); });
    container.remove();
    // Let the last model request settle before restoring the shared store.
    await dom.happyDOM.waitUntilComplete();
    settings.interceptor = previous;
    settings.requestHeaders = headers;
    useStudioStore.setState(initial, true);
    await server.stop();
  }
});

/**
 * Hold delivery of a real population creation while the user edits the graph.
 *
 * @param check - Intervening action and checks after releasing the response.
 */
async function withPendingCopy(
  check: (sourceId: string, finish: () => Promise<void>) => Promise<void>,
): Promise<void> {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const initial = useStudioStore.getState();
  const settings = dom.happyDOM.settings.fetch;
  const previous = settings.interceptor;
  const headers = settings.requestHeaders;
  const state = useStudioStore.getState;
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    await state().addPopulation("excitatory");
    const source = state().graphPopulations[0];
    if (!source) throw new Error("Missing population");
    state().selectPopulations([source.id]);
    let held = false;
    settings.interceptor = {
      afterAsyncResponse: async ({ request, response }) => {
        if (new URL(request.url).pathname === "/api/graph/population" && response.ok) {
          held = true;
          await pending;
        }
      },
    };
    const copy = state().duplicateSelection();
    await expect.poll(() => held).toBe(true);
    await check(source.id, async () => { release(); await copy; });
  } finally {
    release();
    settings.interceptor = previous;
    settings.requestHeaders = headers;
    useStudioStore.setState(initial, true);
    await server.stop();
  }
}

it("retires a pending copy when its source is deleted and keeps deletion undoable", async () => {
  await withPendingCopy(async (id, finish) => {
    const state = useStudioStore.getState;
    const original = state().graphPopulations;
    state().removePopulation(id);
    await finish();
    expect(state().selectedPopulationIds).toEqual([]);
    expect(state().graphPopulations).toEqual([]);
    expect(state().graphNotice).toContain("changed");
    state().undoGraphEdit();
    expect(state().graphPopulations).toEqual(original);
    state().redoGraphEdit();
    expect(state().graphPopulations).toEqual([]);
  });
});

it("leaves a reopened session untouched when a pending copy completes", async () => {
  await withPendingCopy(async (id, finish) => {
    const state = useStudioStore.getState;
    const context = state().graphContextToken;
    state().saveSession("before duplication");
    const saved = state().savedSessions.find(({ name }) => name === "before duplication")?.id ?? "not on view";
    state().loadSession(saved);
    expect(state().graphContextToken).not.toBe(context);
    await finish();
    expect(state().graphPopulations.map(pop => pop.id)).toEqual([id]);
    expect(state().graphHistory.past).toHaveLength(0);
    expect(state().selectedPopulationIds).toEqual([]);
    expect(state().graphNotice).toBeNull();
    state().deleteSession(saved);
  });
});

it("offers the parameters of a model chosen in the editor", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const initial = useStudioStore.getState();
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  const click = (name: string) => {
    const control = Array.from(container.querySelectorAll("button"))
      .find((button) => (button.getAttribute("aria-label") ?? button.textContent.trim()) === name);
    if (!control) throw new Error(`Missing ${name}`);
    act(() => { control.click(); });
  };
  const offered = () => Array.from(container.querySelectorAll('input[id^="population-params-"]'), (input) => input.id);
  const offers = async (model: string) => {
    const expected = await act(async () => {
      const contract = await graphModelContract(model);
      expect(contract.parameters.length).toBeGreaterThan(0);
      await expect.poll(() => useStudioStore.getState().populationModelContract).toEqual(contract);
      return contract.parameters.map(({ name }) => `population-params-${name}`);
    });
    expect(offered()).toEqual(expected);
  };
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    // The first request makes a new service read every model; the page is not what is slow then.
    expect(await fetchGraphModels()).toContain("AdExNeuron");
    act(() => { root.render(<NetworkCanvas />); });
    click("Table view");
    click("+ Exc");
    await act(async () => {
      await expect.poll(() => useStudioStore.getState().graphPopulations.length).toBe(1);
    });
    const [population] = useStudioStore.getState().graphPopulations;
    if (!population) throw new Error("A population is required");
    click(`Edit population ${population.label}`);
    await offers(population.model);

    const select = container.querySelector<HTMLSelectElement>("#population-model");
    if (!select) throw new Error("Missing the model");
    await act(async () => {
      await expect.poll(() => Array.from(select.options, (option) => option.value)).toContain("AdExNeuron");
    });
    act(() => {
      select.value = "AdExNeuron";
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(useStudioStore.getState().graphPopulations[0]?.model).toBe("AdExNeuron");
    await offers("AdExNeuron");
    expect(useStudioStore.getState().error).toBeNull();
  } finally {
    act(() => { root.unmount(); });
    container.remove();
    await dom.happyDOM.waitUntilComplete();
    settings.requestHeaders = headers;
    useStudioStore.setState(initial, true);
    await server.stop();
  }
});
