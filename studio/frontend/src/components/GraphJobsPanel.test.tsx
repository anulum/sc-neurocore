// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Visible graph job controls through the real service
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { createHash } from "node:crypto";
import { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";
import { setStudioAuthToken } from "../api/http";
import { cancelGraphJob, getGraphJob, listGraphJobs } from "../api/graphJobsApi";
import { graphJobActive } from "../graphJobs";
import { graphWorkspaceId } from "../graphJobRecovery";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { studioInitialData } from "../stores/studioInitialState";
import GraphJobsPanel from "./GraphJobsPanel";
import { hostTime } from "../hostTime";

let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;
let root: Root;
let container: HTMLDivElement;
const dom = window as unknown as Window;

/** Require a visible production control by its accessible text. */
function button(label: string): HTMLButtonElement {
  const found = Array.from(container.querySelectorAll("button")).find((element) => element.textContent === label);
  if (found === undefined) throw new Error(`Graph control is missing: ${label}`);
  return found;
}

/** Await actual UI/network transitions under React's ordinary update boundary. */
async function until(condition: () => boolean): Promise<void> {
  const deadline = Date.now() + hostTime(120_000);
  while (!condition()) {
    if (Date.now() >= deadline) throw new Error(`Graph panel expired: ${container.textContent}`);
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 40)); });
  }
}

/** Make the real development session available, as the normal startup session request does. */
async function ready(): Promise<void> {
  await act(async () => { useStudioStore.setState({ authSession: { authenticated: false, principal_id: null, roles: [] } }); });
  await until(() => !button("Run background job").disabled);
}

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  stopServer = server.stop;
});
beforeEach(async () => {
  dom.happyDOM.setURL(server.origin);
  dom.happyDOM.settings.fetch.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
    headers: { "sec-fetch-site": "same-origin" } }];
  localStorage.clear(); sessionStorage.clear(); setStudioAuthToken(null);
  useStudioStore.setState({ ...studioInitialData, graphWorkspaceId: graphWorkspaceId(), graphContextToken: { restored: false },
    dt: 0.1, duration: 20, seed: 42,
    graphPopulations: [{ id: "e", type: "population", label: "Exc", model: "SCLapicqueLIFNeuron",
      count: 2, neuron_type: "excitatory", params: { tau: 10 }, position: { x: 10, y: 20 }, drive: { kind: "constant", current: 2 } }],
    graphProjections: [] });
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  await act(async () => { root.render(<GraphJobsPanel />); });
});
afterEach(async () => {
  await act(async () => { root.unmount(); });
  dom.happyDOM.setURL(server.origin); setStudioAuthToken(null);
  await dom.happyDOM.waitUntilComplete();
  // One deadline for every job the case left running, so several cannot add up past the hook's limit.
  const deadline = Date.now() + hostTime(120_000);
  for (const job of await listGraphJobs("local")) {
    if (graphJobActive(job)) {
      await cancelGraphJob(job.job_id, "local");
      while (graphJobActive(await getGraphJob(job.job_id, "local"))) {
        if (Date.now() >= deadline) throw new Error("Panel worker did not reap.");
        await new Promise((resolve) => setTimeout(resolve, 40));
      }
    }
  }
  container.remove();
});
afterAll(async () => { await stopServer?.(); });

/** The files the page has handed to the browser. */
const saved: { name: string; file: NonNullable<ReturnType<typeof resolveObjectURL>> }[] = [];
/**
 * Keep what the page hands to the browser, while the address of the file still holds.
 *
 * @param event - A click on the page.
 */
function keep({ target }: Event): void {
  if (!(target instanceof HTMLAnchorElement)) return;
  const file = resolveObjectURL(target.href);
  if (file === undefined) throw new Error(`Nothing stands behind ${target.download}.`);
  saved.push({ name: target.download, file });
}
beforeAll(() => { window.addEventListener("click", keep, true); });
afterAll(() => { window.removeEventListener("click", keep, true); });

it("gates the account, runs actual work and exports the exact verified original bytes", async () => {
  expect(button("Run background job").disabled).toBe(true);
  expect(container.textContent).toContain("Checking the Studio account");
  await ready();
  await act(async () => { button("Run background job").click(); });
  await until(() => !button("Export verified result").disabled && useStudioStore.getState().graphSimResult !== null);
  expect(container.querySelector('[data-testid="selected-graph-job"]')?.textContent).toContain("completed");
  expect(useStudioStore.getState().graphSimResult?.n_total).toBe(2);
  saved.length = 0;
  await act(async () => { button("Export verified result").click(); dom.happyDOM.setURL(server.origin); });
  const [first] = saved;
  if (first === undefined) throw new Error("The page saved no file.");
  const id = useStudioStore.getState().graphJobRecovery?.selectedJobId;
  if (id === null || id === undefined) throw new Error("No retained selected job");
  const job = await getGraphJob(id, "local");
  expect(createHash("sha256").update(Buffer.from(await first.file.arrayBuffer())).digest("hex")).toBe(job.result?.result_sha256);
  expect([saved.length, first.name]).toEqual([1, "network-result.json"]);
  const adopted = useStudioStore.getState().graphSimResult;
  // A browser that gives a file no address cannot save it. None of the tests' browsers is one; the saves before and after
  // this use the real method.
  const address = Object.getOwnPropertyDescriptor(URL, "createObjectURL");
  Object.defineProperty(URL, "createObjectURL", { configurable: true, value: undefined });
  try {
    await act(async () => { button("Export verified result").click(); });
  } finally {
    if (address === undefined) Reflect.deleteProperty(URL, "createObjectURL");
    else Object.defineProperty(URL, "createObjectURL", address);
  }
  expect(container.querySelector('[role="alert"]')?.textContent).toMatch(/Export failed: .*createObjectURL/);
  expect(saved.length).toBe(1);
  expect(useStudioStore.getState().graphSimResult).toBe(adopted);
  expect(button("Export verified result").disabled).toBe(false);
  await act(async () => { button("Export verified result").click(); dom.happyDOM.setURL(server.origin); });
  expect(container.querySelector('[role="alert"]')).toBeNull();
  const retried = Buffer.from(await saved[1]?.file.arrayBuffer() ?? new ArrayBuffer(0));
  expect(createHash("sha256").update(retried).digest("hex")).toBe(job.result?.result_sha256);
  await act(async () => { useStudioStore.getState().updatePopulation("e", { params: { tau: 11 } }); });
  expect(container.textContent).toContain("previous job result was withdrawn");
  await act(async () => { button("Refresh jobs").click(); });
  await until(() => container.textContent.includes("different graph"));
  expect(button("Export verified result").disabled).toBe(false);
  await act(async () => { button("Forget local selection").click(); });
  expect(container.querySelector('[data-testid="selected-graph-job"]')).toBeNull();
  await until(() => container.querySelector('ul[aria-label="Stored graph calculations"] button') !== null);
  await act(async () => { container.querySelector<HTMLButtonElement>('ul[aria-label="Stored graph calculations"] button')?.click(); });
  await until(() => !button("Export verified result").disabled);
});

it("reports corrupt browser recovery and resets only its local pointer before allowing another job", async () => {
  const workspace = useStudioStore.getState().graphWorkspaceId;
  localStorage.setItem(`sc-neurocore-graph-job:${workspace}:local`, "{corrupt");
  await act(async () => { useStudioStore.setState({ authSession: { authenticated: false, principal_id: null, roles: [] } }); });
  await until(() => container.querySelector('[role="alert"]') !== null);
  expect(button("Run background job").disabled).toBe(true);
  expect(container.textContent).toMatch(/Recovery could not be read: (?!\w*(?:Error|Exception): )\S/);
  await act(async () => { button("Forget local selection").click(); });
  expect(button("Run background job").disabled).toBe(false);
  expect(container.querySelector('[role="alert"]')).toBeNull();
  await act(async () => { useStudioStore.setState({ graphPopulations: [] }); });
  expect(button("Run background job").disabled).toBe(true);
});

it("cancels actual running background work through the visible authority control", async () => {
  await act(async () => { useStudioStore.setState({ dt: 1, duration: 1000 }); useStudioStore.getState().updatePopulation("e", { count: 2000 }); });
  await ready();
  await act(async () => { button("Run background job").click(); });
  await until(() => container.querySelector('[data-testid="selected-graph-job"]')?.textContent.includes(": running") === true);
  await act(async () => { button("Cancel selected job").click(); });
  await until(() => container.querySelector('[data-testid="selected-graph-job"]')?.textContent.includes(": cancelled") === true);
  expect(button("Export verified result").disabled).toBe(true);
  expect(useStudioStore.getState().graphSimResult).toBeNull();
});

it("shows an actual oversized complete-result failure without exposing a partial export", async () => {
  await act(async () => {
    useStudioStore.setState({ dt: 1, duration: 1000 });
    useStudioStore.getState().updatePopulation("e", { count: 1000, drive: { kind: "constant", current: 1e6 } });
  });
  await ready();
  await act(async () => { button("Run background job").click(); });
  await until(() => container.querySelector('[data-testid="selected-graph-job"]')?.textContent.includes(": failed") === true);
  expect(container.textContent).toContain("Graph job JSON exceeds its byte limit.");
  expect(button("Export verified result").disabled).toBe(true);
  expect(useStudioStore.getState().graphSimResult).toBeNull();
});
