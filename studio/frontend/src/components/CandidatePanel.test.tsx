// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The candidate panel keeps the draft and refuses to send what is not JSON
// @vitest-environment happy-dom

/**
 * What the panel does before any request: it keeps the workspace's draft as
 * typed, imports a file into it, and refuses to send a draft that is empty or
 * not JSON, saying why. The server-backed actions are exercised against a real
 * backend in the live browser suite.
 */

import { resolveObjectURL } from "node:buffer";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { useStudioStore } from "../stores/studio";
import CandidatePanel from "./CandidatePanel";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { getCandidateJob, listCandidateJobs } from "../api/candidatesApi";
import { hostTime } from "../hostTime";

let container: HTMLDivElement;
let root: Root;
let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;
beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  stopServer = server.stop;
  const dom = window as unknown as Window;
  dom.happyDOM.setURL(server.origin);
  dom.happyDOM.settings.fetch.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});
afterAll(async () => { await stopServer?.(); });

beforeEach(async () => {
  useStudioStore.setState({ candidates: [] });
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => { root.render(<CandidatePanel />); });
  // Mount starts the initial history read. Let it settle before typing or submitting.
  await act(async () => { await (window as unknown as Window).happyDOM.waitUntilComplete(); });
  expect(container.querySelector('[role="alert"]')).toBeNull();
  expect(stored()).toEqual((await listCandidateJobs()).map((job) => job.job_id));
});

afterEach(async () => {
  await act(async () => { root.unmount(); });
  container.remove();
  await (window as unknown as Window).happyDOM.waitUntilComplete();
});

/**
 * Find a button by its text.
 *
 * @param text - The button's label.
 * @returns The button.
 */
function button(text: string): HTMLButtonElement {
  const found = [...container.querySelectorAll("button")].find((each) => each.textContent === text);
  if (found === undefined) throw new Error(`no button ${text}`);
  return found;
}

/** The status region the panel reports into. */
function status(): string {
  return container.querySelector("#candidate-outcome")?.textContent ?? "";
}

/** The buttons of the stored jobs, newest first. */
const jobButtons = () => [...container.querySelectorAll<HTMLButtonElement>('[aria-label="Stored candidate jobs"] button')];

/** The numbers of the stored jobs that the history names. */
const stored = () => jobButtons().map((each) => /sj_[0-9a-f]{16}$/.exec(each.textContent)?.[0] ?? "");

/**
 * Find a stored job in the history.
 *
 * @param id - The job's number.
 * @returns The button that chooses it.
 */
function jobButton(id: string): HTMLButtonElement {
  const found = jobButtons().find((each) => each.textContent.endsWith(id));
  if (found === undefined) throw new Error(`The history does not name ${id}.`);
  return found;
}

/**
 * Choose a stored job in the history.
 *
 * @param id - The job's number.
 */
async function choose(id: string): Promise<void> {
  await act(async () => { jobButton(id).click(); });
}

/** The fields varied in the actual committed AdEx candidate fixture. */
interface CandidateFixture {
  name: string;
  parent: string | null;
  authors: string[];
  model: { parameters: Record<string, number>; dynamics: Record<string, string> };
  units: { state: Record<string, string> };
  reference_tests: { steps: number; expect: { spike_count: { min?: number; max?: number } } }[];
}

/** Read a fresh copy of the maintained candidate used by the browser suite. */
function candidateFixture(): CandidateFixture {
  return JSON.parse(readFileSync(resolve(import.meta.dirname, "../../e2e/fixtures/SlowAdaptationAdEx.candidate.json"), "utf8")) as CandidateFixture;
}

/** Enter text through the native DOM setter and React's actual input event. */
async function fill(selector: string, value: string): Promise<void> {
  const field = container.querySelector<HTMLInputElement | HTMLTextAreaElement>(selector);
  if (field === null) throw new Error(`No input ${selector}`);
  const prototype = field instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(prototype, "value")?.set?.bind(field);
  if (setter === undefined) throw new Error("Native input setter unavailable.");
  await act(async () => {
    setter(value);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

/** Observe real HTTP and worker completion without replacing timers or fetch. */
async function until(condition: () => boolean): Promise<void> {
  const deadline = Date.now() + hostTime(120_000);
  while (!condition()) {
    if (Date.now() >= deadline) throw new Error(`Candidate action expired: ${status()}`);
    await act(async () => { await new Promise((accept) => setTimeout(accept, 50)); });
  }
}

/** Click the actual panel action and observe its asynchronous result. */
async function press(label: string): Promise<void> {
  await act(async () => { button(label).click(); });
}

describe("CandidatePanel", () => {
  it("adopts actual canonical text only after the explicit workspace action", async () => {
    await act(async () => { useStudioStore.setState({ selectedModelName: "AdExNeuron" }); });
    await press("Prepare catalogue draft");
    await until(() => container.querySelector('[aria-label="Catalogue candidate preview"]') !== null);
    const text = container.querySelector<HTMLTextAreaElement>('[aria-label="Catalogue candidate preview"]')?.value;
    expect(useStudioStore.getState().candidates).toEqual([]);
    await press("Use catalogue draft");
    expect(useStudioStore.getState().candidates).toEqual([{ text }]);
    expect(container.querySelector<HTMLTextAreaElement>("#candidate-draft")?.value).toBe(text);
    expect(status()).toBe("");
  });

  it("says a candidate is a proposal and labels its draft", () => {
    expect(container.textContent).toContain("It is never listed as a catalogue model");
    const draft = container.querySelector<HTMLTextAreaElement>("#candidate-draft");
    if (draft === null) throw new Error("no draft field");
    expect(draft.labels[0]?.textContent).toBe("Candidate package (JSON)");
    expect(draft.getAttribute("aria-describedby")).toBe("candidate-outcome");
    expect(button("Export candidate").disabled).toBe(true);
    expect(button("Export review packet").disabled).toBe(true);
  });

  it("refuses to send an empty draft and says so", async () => {
    await act(async () => { button("Validate").click(); });
    expect(status()).toBe("The draft is empty: import a candidate package or write one.");
  });

  it("keeps a draft that is not JSON and refuses to send it", async () => {
    await act(async () => { useStudioStore.getState().setCandidateDraft('{"name": '); });
    await act(async () => { button("Simulate").click(); });
    expect(status()).toMatch(/^The draft is not JSON: /);
    expect(useStudioStore.getState().candidates).toEqual([{ text: '{"name": ' }]);
    expect(button("Export candidate").disabled).toBe(false);
  });

  it("imports a file into the workspace's draft exactly as it reads", async () => {
    const text = '{\n  "name": "Imported",\n  "notes": "kept as written"\n}\n';
    const input = container.querySelector<HTMLInputElement>('input[type="file"]');
    if (input === null) throw new Error("no file input");
    Object.defineProperty(input, "files", { value: [new File([text], "x.candidate.json")] });
    await act(async () => {
      input.dispatchEvent(new Event("change", { bubbles: true }));
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(useStudioStore.getState().candidates).toEqual([{ text }]);
    expect(container.querySelector<HTMLTextAreaElement>("#candidate-draft")?.value).toBe(text);
  });

  it("clears the draft from the workspace when it is emptied", async () => {
    await act(async () => { useStudioStore.getState().setCandidateDraft("{}"); });
    await act(async () => { useStudioStore.getState().setCandidateDraft(""); });
    expect(useStudioStore.getState().candidates).toEqual([]);
  });

  it("validates, diffs and simulates the typed scientific draft through real workers", async () => {
    const document = candidateFixture();
    await fill("#candidate-draft", JSON.stringify(document));
    expect(useStudioStore.getState().candidates[0]?.text).toBe(JSON.stringify(document));
    await press("Validate");
    await until(() => status().includes("Valid. Digest"));
    await press("Diff against parent");
    await until(() => status().includes("What the candidate changes against AdExNeuron"));
    expect(status()).toContain("tau_w");
    document.model.parameters.tau_w = 100;
    await fill("#candidate-draft", JSON.stringify(document));
    await press("Diff against parent");
    await until(() => status().includes("The candidate changes nothing against AdExNeuron"));
    document.parent = null;
    await fill("#candidate-draft", JSON.stringify(document));
    await press("Diff against parent");
    await until(() => status().includes("The candidate names no parent"));
    document.parent = "ATypeKNeuron";
    await fill("#candidate-draft", JSON.stringify(document));
    await press("Diff against parent");
    await until(() => status().includes("has no canonical schema"));
    await fill("#candidate-current", "800");
    await fill("#candidate-steps", "20");
    await press("Simulate");
    await until(() => status().includes("spikes in 20 steps"));
    expect(status()).toMatch(/^\d+ spikes in 20 steps \(euler, dt 0\.1 ms at 800 pA\); final state \w+=/);
    await until(() => container.querySelector('[aria-label="Stored candidate jobs"]') !== null);
    await press("Refresh candidate jobs");
  });

  it("asks for the number of an emptied field and starts nothing at zero", async () => {
    await fill("#candidate-draft", JSON.stringify(candidateFixture()));
    const initial = stored();
    const before = (await listCandidateJobs()).length;
    for (const [field, usual] of [["#candidate-current", "0"], ["#candidate-steps", "1000"]] as const) {
      await fill(field, "");
      await press("Simulate");
      expect(status(), field).toContain("Enter a number for the current and for the steps.");
      expect((await listCandidateJobs()).map((job) => job.job_id), field).toEqual(initial);
      expect(stored(), field).toEqual(initial);
      await fill(field, usual);
    }
    expect(await listCandidateJobs()).toHaveLength(before);
    await fill("#candidate-steps", "7");
    await press("Simulate");
    await until(() => status().includes("spikes in 7 steps"));
    expect(status()).toContain("at 0 pA");
    await until(() => stored().length === before + 1);
    const completed = await listCandidateJobs();
    expect(completed).toHaveLength(before + 1);
    expect(completed.slice(1).map((job) => job.job_id)).toEqual(initial);
    expect(completed[0]?.admission.projected_steps).toBe(7);
    expect(completed[0]?.status).toBe("completed");
    expect(stored()).toEqual(completed.map((job) => job.job_id));
  });

  it("shows the result of the stored job that is chosen, also while another one works and after it ended", async () => {
    await fill("#candidate-draft", JSON.stringify(candidateFixture()));
    await fill("#candidate-current", "800");
    const known = new Set((await listCandidateJobs()).map((job) => job.job_id));
    /** Start a simulation of the draft and find the job that the service made of it. */
    const start = async (steps: string): Promise<string> => {
      await fill("#candidate-steps", steps);
      await press("Simulate");
      await until(() => stored().some((id) => !known.has(id)));
      const [made] = stored().filter((id) => !known.has(id));
      if (made === undefined) throw new Error("The history does not name the new job.");
      known.add(made);
      return made;
    };
    const first = await start("20");
    await until(() => status().includes("spikes in 20 steps"));
    const result = status();
    const second = await start("20000");
    expect(status()).toBe("");
    await choose(first);
    await until(() => status() !== "");
    expect(status()).toBe(result);
    await act(async () => { await jobReaches(() => getCandidateJob(second), "completed"); });
    await press("Refresh candidate jobs");
    await until(() => jobButton(second).textContent.includes("completed"));
    expect(status()).toBe(result);
    expect([first, second].map((id) => jobButton(id).getAttribute("aria-pressed"))).toEqual(["true", "false"]);
    await choose(second);
    await until(() => status().includes("spikes in 20000 steps"));

    // The same page in front of a service that does not hold these jobs, as after a start on other files.
    const other = await startCandidateTestServer();
    const dom = window as unknown as Window;
    try {
      dom.happyDOM.setURL(other.origin);
      await choose(first);
      await until(() => container.querySelector('[role="alert"]') !== null);
      expect(container.querySelector('[role="alert"]')?.textContent)
        .toBe("Could not observe candidate job: The service has no such job of yours. It may have been removed since the list was read.");
      expect(status()).toBe("");
    } finally {
      dom.happyDOM.setURL(server.origin);
      await other.stop();
    }
    await choose(first);
    await until(() => status() !== "");
    expect(status()).toBe(result);
    expect(container.querySelector('[role="alert"]')).toBeNull();
  });

  it("distinguishes an unmeasured parameter from a measured voltage outside its bound", async () => {
    const document = candidateFixture();
    document.model.dynamics.v = "(v - v) / tau";
    const reference_tests = [{
      name: "fixed voltage", current: 0, steps: 4,
      expect: { spike_count: { max: 0 }, final_state: { v: { max: -66 }, v_rest: { max: -66 } } },
    }];
    await fill("#candidate-draft", JSON.stringify({ ...document, reference_tests }));
    await press("Run reference tests");
    await until(() => status().includes("Reference tests failed."));
    expect(status()).toContain("fixed voltage: failed · spike_count 0 · final_state.v -65 (outside bounds)");
    expect(status()).toContain("final_state.v_rest not measured");
    expect(status()).not.toContain("not measured (outside bounds)");
  });

  it("reports the step of divergence instead of claiming a final voltage", async () => {
    const document = candidateFixture();
    document.model.dynamics.v = "exp(1000) * v / tau";
    const reference_tests = [{
      name: "overflow", current: 0, steps: 2, expect: { final_state: { v: { max: -66 } } },
    }];
    await fill("#candidate-draft", JSON.stringify({ ...document, reference_tests }));
    await press("Run reference tests");
    await until(() => status().includes("Reference tests failed."));
    expect(status()).toContain("overflow: failed · diverged at step 0 · final_state.v not measured");
    expect(status()).not.toContain("outside bounds");
  });

  it("distinguishes a review without reference tests from a passing review", async () => {
    const document = candidateFixture();
    document.reference_tests = [];
    await fill("#candidate-draft", JSON.stringify(document));
    await press("Run reference tests");
    await until(() => status().includes("Packet "));
    expect(status()).toContain("No reference tests were supplied.");
    expect(status()).not.toContain("Reference tests passed.");
    expect(status()).not.toContain("Reference tests failed.");
    expect(button("Export review packet").disabled).toBe(false);
  });

  it("reports located refusals and preserves passing, failing and diverged reference results", async () => {
    const document = candidateFixture();
    document.reference_tests = document.reference_tests.slice(0, 1);
    const reference = document.reference_tests[0];
    if (reference === undefined) throw new Error("Missing actual candidate reference.");
    reference.steps = 3;
    document.units.state.v = "ms";
    await fill("#candidate-draft", JSON.stringify(document));
    await press("Validate");
    await until(() => container.querySelector('[aria-label="Candidate problems"]') !== null);
    expect(status()).toContain("/units/state/v");
    await press("Simulate");
    await until(() => status().includes("The candidate is not valid; fix the fields listed."));
    document.units.state.v = "mV";
    const authors = document.authors;
    document.authors = ["Invalid Unicode \ud800"];
    await fill("#candidate-draft", JSON.stringify(document));
    await press("Validate");
    await until(() => status().includes("(document)"));
    expect(status()).toContain("candidate text must contain valid Unicode");
    document.authors = authors;
    await fill("#candidate-draft", JSON.stringify(document));
    await press("Run reference tests");
    await until(() => status().includes("Reference tests passed."));
    expect(status()).toContain("Not established:");
    expect(button("Export review packet").disabled).toBe(false);
    reference.expect.spike_count = { min: 1 };
    await fill("#candidate-draft", JSON.stringify(document));
    await press("Run reference tests");
    await until(() => status().includes("Reference tests failed."));
    expect(status()).toContain("outside bounds");
    document.model.dynamics.v = "exp(1000) * v / tau";
    await fill("#candidate-draft", JSON.stringify(document));
    await press("Simulate");
    await until(() => status().includes("diverged at step"));
    expect(status()).not.toContain("final state");
  });

  it("exports original job bytes after draft changes and reports actual download and transport failures", async () => {
    const document = candidateFixture();
    document.reference_tests = document.reference_tests.slice(0, 1);
    const reference = document.reference_tests[0];
    if (reference === undefined) throw new Error("Missing actual candidate reference.");
    reference.steps = 3;
    const text = JSON.stringify(document, null, 2) + "\n";
    const saved: { name: string; file: NonNullable<ReturnType<typeof resolveObjectURL>> }[] = [];
    /** Keep what the page hands to the browser, while the address of the file still holds. */
    const keep = ({ target }: Event) => {
      if (!(target instanceof HTMLAnchorElement)) return;
      const file = resolveObjectURL(target.href);
      if (file === undefined) throw new Error(`Nothing stands behind ${target.download}.`);
      saved.push({ name: target.download, file });
    };
    /** The file saved last. */
    const last = () => {
      const file = saved.at(-1);
      if (file === undefined) throw new Error("The page saved no file.");
      return file;
    };
    const dom = window as unknown as Window;
    window.addEventListener("click", keep, true);
    try {
      await fill("#candidate-draft", text);
      const input = container.querySelector<HTMLInputElement>('input[type="file"]');
      if (input === null) throw new Error("Missing import input.");
      await press("Import candidate");
      await act(async () => { input.dispatchEvent(new Event("change", { bubbles: true })); });
      expect(useStudioStore.getState().candidates[0]?.text).toBe(text);
      await press("Export candidate");
      expect(await last().file.text()).toBe(text);
      expect(last().name).toBe(`${document.name}.candidate.json`);
      // Happy DOM navigates download anchors; Chromium separately checks file delivery.
      dom.happyDOM.setURL(server.origin);
      await fill("#candidate-draft", '{"name": ');
      await press("Export candidate");
      expect(last().name).toBe("candidate.candidate.json");
      dom.happyDOM.setURL(server.origin);
      await fill("#candidate-draft", text);
      await press("Run reference tests");
      await until(() => status().includes("Reference tests passed."));
      const [job] = await listCandidateJobs();
      if (job === undefined) throw new Error("Completed reference job was not retained.");
      expect(job.admission.candidate_operation).toBe("review");
      await fill("#candidate-draft", '{"name":"ChangedDraft"}');
      let count = saved.length;
      await press("Export review packet");
      await until(() => saved.length === count + 1);
      dom.happyDOM.setURL(server.origin);
      expect(last().name).toBe(`${document.name}.review.json`);
      const stored: unknown = JSON.parse(await last().file.text());
      expect(stored).toHaveProperty("candidate.name", document.name);
      expect(stored).toHaveProperty("candidate_sha256", job.admission.candidate_sha256);
      count = saved.length;
      await press("Download request.json");
      await until(() => saved.length === count + 1);
      dom.happyDOM.setURL(server.origin);
      expect(createHash("sha256").update(Buffer.from(await last().file.arrayBuffer())).digest("hex"))
        .toBe(job.admission.request_sha256);
      expect(last().name).toBe(`${job.job_id}.request.json`);
      const path = join(server.root, "jobs", job.job_id, "result.json");
      const original = readFileSync(path);
      try {
        writeFileSync(path, "{}");
        await press("Export review packet");
        await until(() => status().includes("The file of this job is gone from the service, or is not the one that the job recorded."));
        expect(status()).not.toMatch(/Error: The file/);
      } finally { writeFileSync(path, original); }
      const before = status();
      dom.happyDOM.setURL("http://127.0.0.1:1");
      await press("Validate");
      await until(() => status() !== before);
      expect(status()).toContain("ECONNREFUSED");
      expect(status()).not.toMatch(/NetworkError: /);
      expect(button("Validate").disabled).toBe(false);
    } finally {
      dom.happyDOM.setURL(server.origin);
      window.removeEventListener("click", keep, true);
    }
  });
});
