// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The guided run exports the evidence of equations that were run from the toolbar

// @vitest-environment happy-dom
// Name the DOM engine: its default WebKit token makes the code editor wait for the clipboard at every click.
// @vitest-environment-options {"settings":{"navigator":{"userAgent":"HappyDOM"}}}

import { loader } from "@monaco-editor/react";
import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterAll, beforeAll, expect, it } from "vitest";
import App from "./App";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { hostTime } from "./hostTime";
import { drawPageCanvases } from "./plots/plotTestSupport";
import { useStudioStore } from "./stores/studio";

/*
 * What was run from the toolbar is in no evidence cart, so the last step exports the bundle of the
 * synthesis itself. Every answer is the candidate service's own; the failure is a real refused
 * connection to a stopped service. Yosys must be installed.
 */
const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, url: dom.location.href, canvas: dom.happyDOM.settings.canvasAdapter };
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** An address where nothing listens any more. */
let gone = "";

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  loader.config({ monaco: await import("monaco-editor") });
  drawPageCanvases(dom);
  let stopped: CandidateTestServer;
  [server, stopped] = await Promise.all([startCandidateTestServer(), startCandidateTestServer()]);
  gone = stopped.origin;
  await stopped.stop();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:\d+\/api\//u, headers: { "sec-fetch-site": "same-origin" } }];
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  dom.happyDOM.settings.canvasAdapter = original.canvas;
  dom.happyDOM.setURL(original.url);
  await server?.stop();
});

it("reports an export that could not be made as failed, and completes the step when it is made", async () => {
  dom.happyDOM.setURL(server?.origin ?? "");
  const host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  const step = (key: string) => host.querySelector(`[aria-label="Guided flow"] li[data-step="${key}"]`)?.textContent;
  const idle = () => act(async () => {
    await expect.poll(() => get().isSimulating || get().simulationQueued || get().synthesisEvidenceBundleLoading,
      { timeout: hostTime(200_000), interval: 25 }).toBe(false);
  });
  /** Press the button of the guided run once it offers this action, and wait until the step is over. */
  const press = async (label: string) => {
    const button = () => Array.from(host.querySelectorAll<HTMLButtonElement>('[aria-label="Guided flow"] button'))
      .find((candidate) => candidate.textContent === `Run next step: ${label}` && !candidate.disabled);
    await act(async () => { await expect.poll(button, { timeout: hostTime(200_000), message: label }).toBeDefined(); });
    act(() => { button()?.click(); });
    await idle();
  };
  try {
    useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"], synthTarget: "ice40" });
    act(() => { root.render(<App />); });
    await idle();
    await act(async () => { await get().runSimulation(); });
    await act(async () => { await get().runFICurve(); });
    await press("Skip training");
    await press("Compile RTL");
    await press("Run synthesis");
    expect(get().synthResult).toMatchObject({ success: true });

    dom.happyDOM.setURL(gone);
    await press("Export evidence");
    expect(get().synthesisEvidenceBundleError).not.toBeNull();
    expect(step("export")).toContain(`failed: ${get().synthesisEvidenceBundleError ?? ""}`);

    dom.happyDOM.setURL(server?.origin ?? "");
    await press("Retry: Export evidence");
    expect(get().synthesisEvidenceBundleError).toBeNull();
    expect(step("export")).toContain("done");
  } finally {
    await idle();
    act(() => { root.unmount(); });
    host.remove();
  }
});
