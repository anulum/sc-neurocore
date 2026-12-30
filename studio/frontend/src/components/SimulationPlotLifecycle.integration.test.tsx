// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — keep measurements accessible when a plot loses its viewport

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { flushSync } from "react-dom";
import { createRoot } from "react-dom/client";
import { expect, it } from "vitest";

import { startCandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import SimulationPlot from "./SimulationPlot";

const page = window as unknown as Window;

it("keeps a network run readable across a lost viewport and a preview closed on pointer exit", async () => {
  const server = await startCandidateTestServer();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  const get = useStudioStore.getState;
  const initial = get();
  const url = page.location.href;
  const actFlag = Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  const headers = page.happyDOM.settings.fetch.requestHeaders;
  const viewport = { width: page.innerWidth, height: page.innerHeight, devicePixelRatio: page.devicePixelRatio };
  const errors: string[] = [];
  const record = (event: ErrorEvent) => { errors.push(event.message); };
  const button = (label: string) => {
    const found = Array.from(host.querySelectorAll("button")).find(b => b.textContent === label);
    if (!found) throw new Error("Missing button " + label);
    return found;
  };
  const rows = () => Array.from(host.querySelectorAll<HTMLTableRowElement>("tbody tr"), row =>
    Array.from(row.cells, cell => cell.textContent));
  window.addEventListener("error", record);
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  try {
    page.happyDOM.setURL(server.origin);
    page.happyDOM.settings.fetch.requestHeaders = [{
      url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" },
    }];
    page.happyDOM.setViewport({ width: 900, height: 610, devicePixelRatio: 2 });
    // A host can close a preview on mouseout before React delivers the
    // corresponding mouseleave to the canvas in the same event dispatch.
    const close = () => { flushSync(() => { root.render(<p>Preview closed</p>); }); };
    act(() => {
      get().setActiveTab("network");
      get().setNetworkParam("n_exc", 50);
      get().setNetworkParam("ext_rate", 25);
      root.render(<div onMouseOut={close}><SimulationPlot /></div>);
    });
    await act(async () => {
      button("Run E-I network").click();
      await expect.poll(() => get().isSimulating).toBe(false);
    });
    expect(get().error).toBeNull();
    const run = get().networkResult;
    if (!run) throw new Error("The network run did not finish");
    const canvas = host.querySelector("canvas");
    if (!canvas) throw new Error("The plot did not mount");
    const name = canvas.getAttribute("aria-label");
    // Count the returned spikes independently of the rates the server supplies.
    // At 100 ms these population sizes give exact 0.2 Hz and 0.5 Hz increments.
    expect(run).toMatchObject({ n_exc: 50, n_inh: 20, duration: 100 });
    const excitatory = run.spike_neurons.filter(id => id < 50).length;
    const inhibitory = run.spike_neurons.length - excitatory;
    expect(excitatory).toBeGreaterThan(0);
    expect(inhibitory).toBeGreaterThan(0);
    expect(name).toContain(String(excitatory + inhibitory) + " spikes");
    act(() => { button("Data table").click(); });
    const data = rows();
    expect(data).toEqual([
      ["excitatory", "50", String(excitatory / 5)],
      ["inhibitory", "20", String(inhibitory / 2)],
    ]);

    // Chromium reports both an empty viewport and a zero scale on a detached frame.
    act(() => { page.happyDOM.setViewport({ width: 0, height: 0, devicePixelRatio: 0 }); });
    expect(window.devicePixelRatio).toBe(0);
    expect(rows()).toEqual(data);
    expect(canvas.getAttribute("aria-label")).toBe(name);
    act(() => {
      canvas.dispatchEvent(new MouseEvent("mouseout", { bubbles: true, relatedTarget: document.body }));
    });
    expect(canvas.isConnected).toBe(false);
    expect(host.textContent).toBe("Preview closed");
    act(() => {
      page.happyDOM.setViewport({ width: 480, height: 360, devicePixelRatio: 1 });
      root.render(<SimulationPlot />);
    });
    expect(host.querySelector("canvas")?.getAttribute("aria-label")).toBe(name);
    act(() => { button("Data table").click(); });
    expect(rows()).toEqual(data);
    expect(get().networkResult).toBe(run);
    expect(errors).toEqual([]);
  } finally {
    act(() => { root.unmount(); });
    window.removeEventListener("error", record);
    host.remove();
    useStudioStore.setState(initial, true);
    page.happyDOM.setViewport(viewport);
    page.happyDOM.settings.fetch.requestHeaders = headers;
    page.happyDOM.setURL(url);
    if (actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", actFlag);
    else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
    await server.stop();
  }
});
