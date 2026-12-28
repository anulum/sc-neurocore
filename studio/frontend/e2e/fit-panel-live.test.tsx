// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — parameter fitting through the mounted form and production worker
// @vitest-environment happy-dom

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../src/candidateTestServer";
import FitPanel from "../src/components/FitPanel";
import { useStudioStore } from "../src/stores/studio";
import { hostTime } from "../src/hostTime";

const dom = window as unknown as Window;
const initial = useStudioStore.getState();
let server: CandidateTestServer;
let root: Root;
let host: HTMLDivElement;

/**
 * Read the recordings and model used by the Chromium journey.
 *
 * @param name - Fixture file.
 * @returns The file contents.
 */
function fixture(name: string): string {
  return readFileSync(resolve(import.meta.dirname, "fixtures", name), "utf8");
}

/**
 * Require an element on the mounted panel.
 *
 * @param selector - Element selector.
 * @returns The matching control.
 */
function control(selector: string): HTMLElement {
  const node = host.querySelector<HTMLElement>(selector);
  if (!node) throw new Error("Missing control " + selector);
  return node;
}

/**
 * Type through React's native input event path.
 *
 * @param selector - Field selector.
 * @param value - Text to enter.
 */
function fill(selector: string, value: string): void {
  const field = control(selector);
  const descriptor = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), "value");

  act(() => {
    if (!descriptor?.set) throw new Error("No value setter for " + selector);
    descriptor.set.call(field, value);
    field.dispatchEvent(new Event(field instanceof HTMLSelectElement ? "change" : "input", { bubbles: true }));
  });
}

/**
 * Click a visible action by its label.
 *
 * @param name - Button text.
 */
function click(name: string): void {
  const button = [...host.querySelectorAll("button")].find((item) => item.textContent === name);
  if (!button || button.disabled) throw new Error("Action unavailable: " + name);
  act(() => { button.click(); });
}

/**
 * Import real File objects through the panel's file input.
 *
 * @param files - Recordings in selection order.
 */
async function upload(...files: File[]): Promise<void> {
  const transfer = new DataTransfer();
  for (const file of files) transfer.items.add(file);
  const input = control("#fit-recordings");
  if (!(input instanceof HTMLInputElement)) throw new Error("Missing recording picker");
  await act(async () => {
    input.files = transfer.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await dom.happyDOM.waitUntilComplete();
  });
}

/**
 * Wait for a visible job outcome across actual HTTP polling cycles.
 *
 * @param text - Expected status or result.
 */
async function outcome(text: string): Promise<void> {
  const deadline = Date.now() + hostTime(120_000);
  const panel = control("#fit-outcome");
  while (!panel.textContent.includes(text)) {
    if (Date.now() > deadline || /Background fit: (failed|timed_out|interrupted)/.test(panel.textContent)) {
      throw new Error("Expected " + text + ", received " + panel.textContent);
    }
    await act(async () => { await new Promise((resolveWait) => setTimeout(resolveWait, 80)); });
  }
}

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  const started = await startCandidateTestServer();
  server = started;
  return started.stop;
});

beforeEach(() => {
  dom.happyDOM.setURL(server.origin);
  dom.happyDOM.settings.fetch.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api\//, headers: { "sec-fetch-site": "same-origin" } }];
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => { root.render(<FitPanel />); });
});

afterEach(async () => {
  act(() => { root.unmount(); });
  await dom.happyDOM.waitUntilComplete();
  host.remove();
  sessionStorage.clear();
  useStudioStore.setState(initial, true);
});


/** Populate the candidate and select a known train and hold-out split. */
async function prepare(): Promise<void> {
  act(() => {
    useStudioStore.getState().setCandidateDraft(fixture("LeakyIntegratorToFit.candidate.json"));
    control('input[name="fit-source"]:not(:checked)').click();
  });
  fill('[aria-label="Parameter 1 name"]', "v_rest");
  fill('[aria-label="Parameter 1 low bound"]', "-80");
  fill('[aria-label="Parameter 1 high bound"]', "-50");
  click("Add parameter");
  fill('[aria-label="Parameter 2 name"]', "tau_m");
  fill('[aria-label="Parameter 2 low bound"]', "1");
  fill('[aria-label="Parameter 2 high bound"]', "50");
  act(() => { control('[aria-label="Parameter 2 on a log scale"]').click(); });
  fill("#fit-fixed", "current_gain=1\nC=1");
  fill("#fit-generations", "6");
  fill("#fit-population", "6");
  fill("#fit-seed", "7");
  await upload(...["step-plus-5.csv", "step-minus-4.csv", "step-plus-8.csv"].map((name) => new File([fixture(name)], name)));
  fill('[aria-label="Acquisition group of step-plus-8.csv"]', "validation");
  fill('[aria-label="Set of step-plus-8.csv"]', "holdout");
}

it("retains the actual model and split through edits, remount and replay", async () => {
  await prepare();
  click("Run fit");
  await outcome("Fitted parameters");
  const fitted = [...control("#fit-outcome").querySelectorAll("tbody tr")];
  expect(Number(fitted.find((row) => row.querySelector("th")?.textContent === "v_rest")?.querySelector("td")?.textContent)).toBeCloseTo(-65, 0);
  expect(Number(fitted.find((row) => row.querySelector("th")?.textContent === "tau_m")?.querySelector("td")?.textContent)).toBeCloseTo(10, 0);
  expect(control("#fit-outcome").textContent).toContain("step-plus-8.csv: RMSE");
  fill("#fit-observable", "other");
  act(() => { useStudioStore.getState().setCandidateDraft(""); });
  expect(control("#fit-outcome").textContent).toContain("LeakyIntegratorToFit");
  act(() => { root.unmount(); });
  root = createRoot(host);
  act(() => { root.render(<FitPanel />); });
  await outcome("Fitted parameters");
  expect(control("#fit-outcome").textContent).toContain("step-plus-5.csv");
  const receipt = sessionStorage.getItem("sc-studio-fit-job");
  click("Export result");
  // Happy DOM opens download links in this window. Restore its URL for the real replay request.
  dom.happyDOM.setURL(server.origin);
  expect(sessionStorage.getItem("sc-studio-fit-job")).toBe(receipt);
  click("Replay");
  await outcome("Replay reproduced the result");
});

it("replays the fit of a catalogue model, whose whole numbers this page reads without a decimal point", async () => {
  act(() => { useStudioStore.setState({ selectedModelName: "AdExNeuron" }); });
  fill('[aria-label="Parameter 1 name"]', "v_rest");
  fill('[aria-label="Parameter 1 low bound"]', "-80");
  fill('[aria-label="Parameter 1 high bound"]', "-50");
  fill("#fit-generations", "2");
  fill("#fit-population", "5");
  await upload(...["step-plus-5.csv", "step-plus-8.csv"].map((name) => new File([fixture(name)], name)));
  fill('[aria-label="Set of step-plus-8.csv"]', "holdout");
  click("Run fit");
  await outcome("Fitted parameters");
  click("Replay");
  await outcome("reproduce");
  expect(control("#fit-outcome").textContent).toContain("Replay reproduced the result");
});

it("rejects incomplete inputs before dispatch and distinguishes zero from a blank bound", async () => {
  const panel = control("#fit-outcome");
  click("Run fit");
  expect(panel.textContent).toContain("Select a catalogue model first");
  act(() => { control('input[name="fit-source"]:not(:checked)').click(); });
  click("Run fit");
  expect(panel.textContent).toContain("no model to fit");
  act(() => {
    useStudioStore.setState({ selectedModelName: "ATypeKNeuron" });
    control('input[name="fit-source"]:not(:checked)').click();
  });
  fill("#fit-fixed", "C=");
  click("Run fit");
  expect(panel.textContent).toContain("expected name=number");
  fill("#fit-fixed", "C=1");
  fill('[aria-label="Parameter 1 name"]', "R");
  fill('[aria-label="Parameter 1 high bound"]', "10");
  click("Run fit");
  expect(panel.textContent).toContain("finite low and high");
  fill('[aria-label="Parameter 1 low bound"]', "0");
  fill("#fit-seed", "");
  click("Run fit");
  expect(panel.textContent).toContain("Enter integers");
  fill("#fit-seed", "0");
  fill("#fit-constraints", "[");
  click("Run fit");
  expect(panel.textContent).toContain("valid JSON");
  expect(sessionStorage.getItem("sc-studio-fit-job")).toBeNull();
  fill("#fit-constraints", "[]");
  click("Run fit");
  await outcome("has no canonical schema to fit");
  expect(host.querySelector<HTMLInputElement>('[aria-label="Parameter 1 high bound"]')?.value).toBe("10");
  expect(sessionStorage.getItem("sc-studio-fit-job")).toBeNull();
});

it("keeps a previous hold-out untouched when a batch cannot be read or repeats a name", async () => {
  await prepare();
  const panel = control("#fit-outcome");
  const extra = new File(["1,2\n2,3"], "extra.csv");
  await upload(extra, new File(["1,\n2,3\n3,4"], "broken.csv"));
  expect(panel.textContent).toContain("broken.csv, line 1");
  await upload(extra, new File([new Uint8Array([255])], "binary.csv"));
  expect(panel.textContent).toContain("UTF-8 CSV");
  await upload(extra, new File(["1,3\n2,4"], "step-plus-8.csv"));
  expect(panel.textContent).toContain("unique: step-plus-8.csv");
  expect(host.querySelector('[aria-label="Set of extra.csv"]')).toBeNull();
  expect(host.querySelector<HTMLSelectElement>('[aria-label="Set of step-plus-8.csv"]')?.value).toBe("holdout");
  await upload(extra);
  expect(panel.textContent).toBe("");
  fill('[aria-label="Set of extra.csv"]', "holdout");
  fill('[aria-label="Set of extra.csv"]', "train");
  expect(host.querySelector<HTMLSelectElement>('[aria-label="Set of extra.csv"]')?.value).toBe("train");
  act(() => { control('[aria-label="Remove extra.csv"]').click(); });
  expect(host.querySelector('[aria-label="Set of extra.csv"]')).toBeNull();
  act(() => { control('[aria-label="Remove parameter 1"]').click(); });
  expect(host.querySelector<HTMLInputElement>('[aria-label="Parameter 1 name"]')?.value).toBe("tau_m");
});

it("cancels the submitted worker and recovers the terminal receipt without fitted values", async () => {
  await prepare();
  fill("#fit-generations", "80");
  click("Run fit");
  // A receipt can appear while the first status request is still in flight.
  await outcome("Cancel fit");
  const id = sessionStorage.getItem("sc-studio-fit-job");
  expect(id).toBeTruthy();
  click("Cancel fit");
  await outcome("Background fit: cancelled");
  act(() => { root.unmount(); });
  root = createRoot(host);
  act(() => { root.render(<FitPanel />); });
  await outcome("Background fit: cancelled");
  expect(control("#fit-outcome").textContent).toContain(id);
  expect(control("#fit-outcome").textContent).not.toContain("Fitted parameters");
});

it("identifies a nameless ratio-only model by its result and withholds individual errors", async () => {
  await prepare();
  const draft = JSON.parse(fixture("LeakyIntegratorToFit.candidate.json")) as { model: { metadata?: unknown } };
  delete draft.model.metadata;
  act(() => { useStudioStore.getState().setCandidateDraft(JSON.stringify(draft)); });
  fill('[aria-label="Parameter 1 name"]', "current_gain");
  fill('[aria-label="Parameter 1 low bound"]', "0.1");
  fill('[aria-label="Parameter 1 high bound"]', "10");
  act(() => { control('[aria-label="Parameter 1 on a log scale"]').click(); });
  fill('[aria-label="Parameter 2 name"]', "C");
  fill('[aria-label="Parameter 2 low bound"]', "0.1");
  fill('[aria-label="Parameter 2 high bound"]', "10");
  fill("#fit-fixed", "v_rest=-65\ntau_m=10");
  click("Run fit");
  await outcome("Fitted parameters");
  const result = control("#fit-outcome").textContent;
  expect(result).toMatch(/Saved run for unnamed model, observed v, seed 7 \(result [a-f0-9]{16}/);
  expect(result).toContain("The data do not constrain the combination");
  expect(result.match(/not stated/g)?.length).toBeGreaterThanOrEqual(2);
});

it("does not present a rejected point as a fit when no domain value satisfies the constraint", async () => {
  await prepare();
  fill("#fit-constraints", JSON.stringify([{ name: "impossible", coefficients: { tau_m: 1 }, low: 80, high: 90 }]));
  click("Run fit");
  await outcome("no feasible optimum was found");
  const panel = control("#fit-outcome");
  expect(panel.textContent).toContain("no feasible finite trial");
  expect(panel.textContent).toContain("Generation 1: no feasible trial");
  expect(panel.textContent).not.toContain("Fitted parameters");
  expect(panel.querySelector('[aria-label="Hold-out error"]')).toBeNull();
});
