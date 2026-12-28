// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The guided run takes a catalogue model to a routed design on the live service
// @vitest-environment happy-dom
// Name the DOM engine: its default WebKit token makes the code editor wait for the clipboard at every click.
// @vitest-environment-options {"settings":{"navigator":{"userAgent":"HappyDOM"}}}

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterAll, beforeAll, expect, it } from "vitest";

import { fetchModelDetail } from "./api/client";
import App from "./App";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { hostTime } from "./hostTime";
import { drawPageCanvases } from "./plots/plotTestSupport";
import { useStudioStore } from "./stores/studio";

// The RTL runs in Icarus Verilog against the generated kernel, and is synthesised and routed for an iCE40, so all these tools must be installed.
const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, url: dom.location.href, canvas: dom.happyDOM.settings.canvasAdapter,
  navigation: { ...dom.happyDOM.settings.navigation } };
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The same service where it finds no synthesis tool. */
let bare: CandidateTestServer | undefined;
/** An address where a service has stopped, so that a request to it fails. */
let gone = "";

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  drawPageCanvases(dom);
  // The page loads the installed editor from its own address; here it comes from the same package.
  const { loader } = await import("@monaco-editor/react");
  loader.config({ monaco: await import("monaco-editor") });
  let stopped: CandidateTestServer;
  [server, bare, stopped] = await Promise.all([
    startCandidateTestServer(), startCandidateTestServer(undefined, undefined, "empty"), startCandidateTestServer(),
  ]);
  gone = stopped.origin;
  await stopped.stop();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  dom.happyDOM.settings.canvasAdapter = original.canvas;
  dom.happyDOM.setURL(original.url);
  await Promise.all([server?.stop(), bare?.stop()]);
});

it("says of each step that failed why, and completes it when it is tried again", async () => {
  dom.happyDOM.setURL(server?.origin ?? "");
  const detail = await fetchModelDetail("PerfectIntegratorNeuron");
  const host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  const step = (key: string) => host.querySelector(`[aria-label="Guided flow"] li[data-step="${key}"]`)?.textContent;
  const idle = () => act(async () => {
    await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: hostTime(200_000), interval: 25 }).toBe(false);
  });
  /** Press the button of the guided run once it offers this action, and wait until the step is over. */
  const press = async (label: string) => {
    const button = () => Array.from(host.querySelectorAll<HTMLButtonElement>('[aria-label="Guided flow"] button'))
      .find((candidate) => candidate.textContent === `Run next step: ${label}` && !candidate.disabled);
    await act(async () => { await expect.poll(button, { timeout: hostTime(200_000), message: label }).toBeDefined(); });
    act(() => { button()?.click(); });
    await idle();
  };
  const saved: string[] = [];
  const watch = (event: Event) => {
    if (event.target instanceof HTMLAnchorElement && event.target.download !== "") saved.push(event.target.download);
  };
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  Object.assign(dom.happyDOM.settings.navigation, { disableMainFrameNavigation: true, disableFallbackToSetURL: true });
  document.addEventListener("click", watch, true);
  try {
    useStudioStore.setState({ sourceMode: "model", selectedModelName: detail.name, modelDetail: detail,
      modelParams: { v_threshold: 1 }, modelIntegrator: "map", modelQFormat: "Q8.8", dt: detail.dt, duration: 20, current: 0.5 });
    act(() => { root.render(<App />); });
    await idle();
    await press("Run simulation");
    await press("Run f-I analysis");
    await press("Skip training");
    await press("Compile RTL");
    expect(get().compileTraceability?.output.rtl_sha256).toMatch(/^[0-9a-f]{64}$/u);

    dom.happyDOM.setURL(gone);
    await press("Run RTL co-sim");
    expect(get()).toMatchObject({ cosimResult: null, stageFailure: { stage: "cosim", message: get().error } });
    expect(step("cosim")).toContain("failed");

    dom.happyDOM.setURL(server?.origin ?? "");
    await press("Retry: Run RTL co-sim");
    expect(get()).toMatchObject({ cosimResult: { bit_exact: true }, stageFailure: null, error: null });
    expect(step("cosim")).toContain("done");

    dom.happyDOM.setURL(gone);
    await press("Run synthesis");
    expect(get()).toMatchObject({ synthResult: null, stageFailure: { stage: "synthesise", message: get().error } });
    dom.happyDOM.setURL(bare?.origin ?? "");
    await press("Retry: Run synthesis");
    expect(step("synthesise")).toContain("failed: yosys not found");
    expect(get().stageFailure).toMatchObject({ stage: "synthesise", message: get().synthResult?.error });
    dom.happyDOM.setURL(server?.origin ?? "");
    await press("Retry: Run synthesis");
    expect(get().synthResult?.silicon_terminal).toMatchObject({ success: true, target: "ice40" });
    expect(step("synthesise")).toContain("done");

    await press("Export evidence");
    await act(async () => { await expect.poll(() => step("export"), { timeout: hostTime(60_000) }).toContain("done"); });
    expect(saved).toHaveLength(1);
    expect(host.querySelector('[aria-label="Guided flow"] button')?.textContent).toBe("Run next step: Workflow complete");
  } finally {
    document.removeEventListener("click", watch, true);
    Object.assign(dom.happyDOM.settings.navigation, original.navigation);
    await idle();
    act(() => { root.unmount(); });
    host.remove();
  }
});
