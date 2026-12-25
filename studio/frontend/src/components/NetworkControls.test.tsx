// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the balanced-network controls, mounted with their store and a running service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import NetworkControls from "./NetworkControls";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
/** The body of every request the page sent, read as it left. */
const sent: unknown[] = [];
let server: CandidateTestServer | undefined;
let root: Root;
let container: HTMLDivElement;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // Observe only: the request passes unchanged.
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => { sent.push(JSON.parse(await request.clone().text())); },
  };
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

beforeEach(async () => {
  sent.length = 0;
  useStudioStore.setState({ ...initial, activeTab: "network", duration: 40 }, true);
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => { root.render(<NetworkControls />); await Promise.resolve(); });
});

afterEach(async () => {
  await act(async () => { root.unmount(); await Promise.resolve(); });
  container.remove();
});

/** The button that runs the network. */
function runButton(): HTMLButtonElement {
  const button = container.querySelector("button");
  if (button === null) throw new Error("the panel drew no run button");
  return button;
}

/**
 * Move a slider as a drag does.
 *
 * @param name - The slider's accessible name.
 * @param value - Where to.
 */
async function drag(name: string, value: string): Promise<void> {
  const input = container.querySelector<HTMLInputElement>(`input[aria-label="${name}"]`);
  if (input === null) throw new Error(`no slider is named ${name}`);
  await act(async () => {
    // The native setter, as the browser sets a dragged value; React tracks direct assignments and ignores them.
    Reflect.set(HTMLInputElement.prototype, "value", value, input);
    input.dispatchEvent(new Event("input", { bubbles: true }));
    await Promise.resolve();
  });
}

/** What each slider says, by its accessible name. */
const said = () => [...container.querySelectorAll<HTMLInputElement>("input[type=range]")]
  .map((input) => [input.getAttribute("aria-label"), input.getAttribute("aria-valuetext"), input.nextElementSibling?.textContent]);

describe("NetworkControls", () => {
  it("shows itself only in the E-I network view", async () => {
    expect(container.querySelector(".panel-header")?.textContent).toBe("E-I network");
    await act(async () => { useStudioStore.getState().setActiveTab("trace"); await Promise.resolve(); });
    expect(container.innerHTML).toBe("");
  });

  it("names every slider and says its value with its unit, at the precision of its step", () => {
    expect(said()).toEqual([
      ["Excitatory neurons", "80", "80"],
      ["Inhibitory neurons", "20", "20"],
      ["Weight excitatory to excitatory", "0.10 mV", "0.10 mV"],
      ["Weight excitatory to inhibitory", "0.10 mV", "0.10 mV"],
      ["Weight inhibitory to excitatory", "0.40 mV", "0.40 mV"],
      ["Weight inhibitory to inhibitory", "0.40 mV", "0.40 mV"],
      ["Connection probability", "0.20", "0.20"],
      ["Rate of each external input", "12.0 Hz", "12.0 Hz"],
    ]);
    expect(container.querySelectorAll(".slider-label[aria-hidden=true]")).toHaveLength(8);
  });

  it("runs the network that its sliders describe, each weight named post-pre as the model does", async () => {
    for (const [name, value] of [
      ["Excitatory neurons", "120"], ["Inhibitory neurons", "35"],
      ["Weight excitatory to excitatory", "0.21"], ["Weight excitatory to inhibitory", "0.22"],
      ["Weight inhibitory to excitatory", "0.23"], ["Weight inhibitory to inhibitory", "0.24"],
      ["Connection probability", "0.25"], ["Rate of each external input", "12.5"],
    ] as const) await drag(name, value);
    expect(said().map(([, value]) => value)).toEqual(["120", "35", "0.21 mV", "0.22 mV", "0.23 mV", "0.24 mV", "0.25", "12.5 Hz"]);

    expect([runButton().textContent, runButton().disabled]).toEqual(["Run E-I network", false]);
    await act(async () => { runButton().click(); await Promise.resolve(); });
    // Another run is refused by the button itself, which says that one is going on.
    expect([runButton().textContent, runButton().disabled]).toEqual(["Running…", true]);
    await act(async () => { runButton().click(); await dom.happyDOM.waitUntilComplete(); });

    expect(sent).toEqual([{
      n_exc: 120, n_inh: 35, w_ee: 0.21, w_ie: 0.22, w_ei: 0.23, w_ii: 0.24, p_conn: 0.25, ext_rate: 12.5, duration: 40, dt: 0.1,
    }]);
    const { error, networkResult } = useStudioStore.getState();
    expect(error).toBeNull();
    expect(networkResult).toMatchObject({ n_exc: 120, n_inh: 35, n_total: 155, duration: 40 });
    expect([runButton().textContent, runButton().disabled]).toEqual(["Run E-I network", false]);
  }, 60_000);
});
