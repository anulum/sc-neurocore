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
import { expect, it, vi } from "vitest";
import { startCandidateTestServer } from "../src/candidateTestServer";
import NetworkCanvas from "../src/components/NetworkCanvas";
import { useStudioStore } from "../src/stores/studio";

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
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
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
      await expect.poll(() => state().error ?? ready(), { timeout: 15_000 }).toBe(true);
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
    settings.interceptor = previous;
    settings.requestHeaders = headers;
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 90_000);
