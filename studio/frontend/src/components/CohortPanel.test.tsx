// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — experiment cohorts on a live service
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { createHash } from "node:crypto";
import { openAsBlob, readFileSync } from "node:fs";
import { rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { laboratoryJob, submitCohort, type CohortResult } from "../api/fitsApi";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import CohortPanel from "./CohortPanel";

/** The parts of a cohort's document that a case changes. */
interface Protocol {
  name: string;
  samples: { split: string }[];
  models: {
    domains: { name: string; values: number[]; kind: string }[];
    constraints: { name: string; coefficients: Record<string, number>; low: number; high: number }[];
  }[];
}

/** A cohort's result with what the service notes about its making, and the same without its seal. */
type Result = CohortResult & { provenance: Record<string, unknown> };
type Made = Omit<Result, "result_sha256">;

const dom = window as unknown as Window;
const { fetch: settings, navigation } = dom.happyDOM.settings;
const original = {
  headers: settings.requestHeaders, interceptor: settings.interceptor,
  navigation: { main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL },
};
const KEY = "sc-studio-cohort-job";
const REPLAY = "/api/cohorts/replay", MEASUREMENTS = "/api/cohorts/measurements";
/** A cohort of two models with two trials each, all of which end well. */
const SHARED = JSON.parse(readFileSync(resolve(import.meta.dirname, "../../e2e/fixtures/SharedSampleCohort.json"), "utf8")) as Protocol;
/** What the page has saved, newest last. */
const saved: { name: string; type: string; text: Promise<string> }[] = [];
/** Holds the service's next answer from a path until released; nothing in it is read or changed. */
let hold: { path: string; until: Promise<void>; arrived: () => void } | null = null;
let release: () => void = () => undefined;
let server: CandidateTestServer | undefined;
/** A job of the shared cohort that has ended. */
let done = "";
let host: HTMLElement;
let root: Root;

/** Note a download as the browser would save it, and keep the page where it is. */
const watch = (event: Event): void => {
  const anchor = event.target;
  if (!(anchor instanceof HTMLAnchorElement) || anchor.download === "") return;
  const payload = resolveObjectURL(anchor.href);
  if (payload === undefined) throw new Error("The link leads to no file.");
  saved.push({ name: anchor.download, type: payload.type, text: payload.text() });
};

/**
 * Change a copy of the shared cohort.
 *
 * @param change - What to change in it.
 * @returns The changed copy.
 */
function cohort(change: (protocol: Protocol) => void): Protocol {
  const copy = structuredClone(SHARED);
  change(copy);
  return copy;
}

/**
 * Run a cohort on the service to its end.
 *
 * @param document - The cohort.
 * @returns The job's identity.
 */
async function ran(document: Protocol): Promise<string> {
  const { job_id } = await submitCohort(document);
  await jobReaches(() => laboratoryJob(job_id), "completed");
  return job_id;
}

/**
 * Read a finished job's result from the service.
 *
 * @param id - The job.
 * @returns The result.
 */
async function resultOf(id: string): Promise<Result> {
  const { result } = await laboratoryJob<Result>(id);
  if (result === null) throw new Error("The job has no result.");
  return result;
}

/**
 * Seal a document as the service does: with the digest of its JSON, keys in order.
 *
 * @param document - The document without its digest.
 * @param field - The field of the digest.
 * @returns The document with it.
 */
function sealed(document: object, field: string): Record<string, unknown> {
  const ordered = (value: unknown): unknown => {
    if (Array.isArray(value)) return value.map(ordered);
    if (typeof value !== "object" || value === null) return value;
    return Object.fromEntries(Object.entries(value).sort(([a], [b]) => (a < b ? -1 : 1)).map(([key, item]) => [key, ordered(item)]));
  };
  return { ...document, [field]: createHash("sha256").update(JSON.stringify(ordered(document))).digest("hex") };
}

/**
 * Hold the service's next answer from a path.
 *
 * @param path - The path.
 * @returns Settles once the answer is there.
 */
function holdAnswer(path: string): Promise<void> {
  const until = new Promise<void>((settle) => { release = settle; });
  return new Promise((arrived) => { hold = { path, until, arrived }; });
}

/**
 * Open the panel, with a job of this tab when there is one.
 *
 * @param job - The job the tab remembers.
 */
async function open(job?: string): Promise<void> {
  if (job !== undefined) sessionStorage.setItem(KEY, job);
  root.render(<CohortPanel />);
  await expect.poll(() => host.querySelector("h3")).not.toBeNull();
  if (job !== undefined) await expect.poll(() => host.querySelector("table"), { timeout: 60_000 }).not.toBeNull();
}

/**
 * Find a button by its text.
 *
 * @param text - The text.
 * @returns The button.
 */
function button(text: string): HTMLButtonElement {
  const found = [...host.querySelectorAll("button")].find((item) => item.textContent === text);
  if (found === undefined) throw new Error(`No button reads ${text}.`);
  return found;
}

/**
 * Pick files as a person does in the browser's dialogue.
 *
 * @param id - The input.
 * @param files - The files; none when the choice was taken back.
 */
function pick(id: "cohort-import" | "measurement-import", ...files: (Blob & { name: string })[]): void {
  const input = host.querySelector(`#${id}`);
  if (input === null) throw new Error(`No input ${id}.`);
  Object.assign(input, { files });
  input.dispatchEvent(new Event("change", { bubbles: true }));
}

/**
 * Make a JSON file.
 *
 * @param document - What it holds.
 * @param name - Its name.
 * @returns The file.
 */
function json(document: unknown, name = "document.json"): File {
  return new File([JSON.stringify(document)], name);
}

/**
 * Read a region that is announced.
 *
 * @param name - Its name.
 * @returns Its text.
 */
function told(name: "Cohort status" | "Cohort result status"): string | undefined {
  return host.querySelector(`[role="status"][aria-label="${name}"]`)?.textContent;
}

/** The text of the comparison, or nothing without one. */
const tradeoffs = (): string | undefined => host.querySelector('[aria-label="Measured tradeoffs"]')?.textContent;

/**
 * Read a table of the page row by row.
 *
 * @param table - Where the table stands.
 * @returns The texts of its cells.
 */
function rows(table: string): (string | null)[][] {
  return [...host.querySelectorAll(`${table} tbody tr`)].map((row) => [...row.children].map((entry) => entry.textContent));
}

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api\//, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    afterAsyncResponse: async ({ request }) => {
      if (hold?.path !== new URL(request.url).pathname) return;
      const { arrived, until } = hold;
      hold = null;
      arrived();
      await until;
    },
  };
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", watch, true);
  done = await ran(SHARED);
}, 120_000);

beforeEach(() => {
  saved.length = 0;
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  release();
  hold = null;
  root.unmount();
  await dom.happyDOM.waitUntilComplete();
  host.remove();
  sessionStorage.clear();
});

afterAll(async () => {
  document.removeEventListener("click", watch, true);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  navigation.disableMainFrameNavigation = original.navigation.main;
  navigation.disableFallbackToSetURL = original.navigation.fallback;
  await server?.stop();
});

describe("a cohort", () => {
  it("runs as it was imported, shows what became of every trial, and is saved whole", async () => {
    // One trial of the first model ends, one leaves the range of numbers, two are ruled out; the second model has none left.
    const sweep = cohort(({ models: [voltage, events] }) => {
      if (voltage === undefined || events === undefined) throw new Error("The shared cohort has two models.");
      voltage.domains = [{ name: "R", values: [1, 1e308], kind: "real" }, { name: "tau_m", values: [10, 20], kind: "real" }];
      voltage.constraints = [{ name: "faster than 15 ms", coefficients: { tau_m: 1 }, low: 0, high: 15 }];
      events.constraints = [
        { name: "gain below a half", coefficients: { R: 1 }, low: 0, high: 0.5 },
        { name: "gain above two", coefficients: { R: 1 }, low: 2.5, high: 9 },
      ];
    });
    await open();
    expect(button("Run cohort").disabled).toBe(true);
    expect(told("Cohort status")).toBe("");
    expect(host.querySelector("table")).toBeNull();

    pick("cohort-import", json(sweep, "sweep.json"));
    await expect.poll(() => told("Cohort status")).toBe("Imported sweep.json; execution validates units, splits and budgets.");
    button("Run cohort").click();
    await expect.poll(() => host.querySelector("table"), { timeout: 60_000 }).not.toBeNull();

    const id = sessionStorage.getItem(KEY) ?? "";
    expect(told("Cohort status")).toContain(`Background cohort: completed (${id})`);
    const result = await resultOf(id);
    expect(result.cohort).toEqual(sweep);
    expect(host.querySelector("caption")?.textContent).toBe("Complete sweep trials");
    expect([...host.querySelectorAll("table thead th")].map((entry) => entry.textContent))
      .toEqual(["Model", "Parameters", "Metric / unit", "Status", "Samples / split / value"]);
    const trace = "trace_rmse / mV", event = "event_disagreement / fraction", slow = "constraint_rejected (faster than 15 ms)";
    const neither = "constraint_rejected (gain below a half, gain above two)";
    expect(rows("table")).toEqual([
      ["voltage", "C=1, R=1, tau_m=10, v_rest=-65", trace, "completed", "train: train 0.0000; holdout: holdout 0.0000"],
      ["voltage", "C=1, R=1, tau_m=20, v_rest=-65", trace, slow, ""],
      ["voltage", "C=1, R=1e+308, tau_m=10, v_rest=-65", trace, "failed", "train: train 4.9962; holdout: holdout failed"],
      ["voltage", "C=1, R=1e+308, tau_m=20, v_rest=-65", trace, slow, ""],
      ["events", "C=1, R=1, tau_m=10, v_rest=-65", event, neither, ""],
      ["events", "C=1, R=2, tau_m=10, v_rest=-65", event, neither, ""],
    ]);
    expect([...host.querySelectorAll('ul[aria-label="Training-only model selection"] li')].map((entry) => entry.textContent))
      .toEqual(["voltage: training metric 0.0000", "events: no complete feasible trial"]);
    expect(host.textContent).toContain("not measured; no latency/resource/energy Pareto claim");

    button("Export full cohort result").click();
    expect(saved.map(({ name, type }) => [name, type])).toEqual([["cohort-result.json", "application/json"]]);
    expect(JSON.parse(await saved[0]?.text ?? "")).toEqual(result);

    // Another file waits to be run; what is on the page stays the result of the cohort before it, and says so.
    const named = `Saved run of the cohort ${sweep.name} (result ${result.result_sha256.slice(0, 16)}…).`;
    expect(host.textContent).toContain(named);
    pick("cohort-import", json(cohort((protocol) => { protocol.name = "a later cohort"; }), "later.json"));
    await expect.poll(() => told("Cohort status")).toContain("Imported later.json;");
    expect(host.textContent).toContain(`${named} Export, replay and comparison use this saved run, also after another file is imported.`);
    button("Export full cohort result").click();
    expect(JSON.parse(await saved[1]?.text ?? "")).toEqual(result);
  }, 120_000);

  it("is the only one of the tab while it runs, and can be cancelled", async () => {
    await open();
    pick("cohort-import", json(cohort(({ models }) => {
      for (const { domains } of models) for (const domain of domains) domain.values = Array.from({ length: 2000 }, (_, i) => 1 + i / 2000);
    })));
    await expect.poll(() => button("Run cohort").disabled).toBe(false);
    button("Run cohort").click();
    await expect.poll(() => told("Cohort status"), { timeout: 60_000 }).toContain("Background cohort: running (");
    expect(button("Run cohort").disabled).toBe(true);
    const id = sessionStorage.getItem(KEY) ?? "";

    button("Cancel cohort").click();
    await expect.poll(() => told("Cohort status"), { timeout: 60_000 }).toContain(`Background cohort: cancelled (${id})`);
    expect((await laboratoryJob(id)).status).toBe("cancelled");
    expect(button("Run cohort").disabled).toBe(false);
    expect([...host.querySelectorAll("button")].map((entry) => entry.textContent)).toEqual(["Run cohort"]);
    expect(host.querySelector("table")).toBeNull();
  }, 180_000);

  it.each([
    ["samples of one split alone", cohort((protocol) => { protocol.samples.length = 1; }), "a cohort needs both train and holdout samples"],
    ["a file without a document", null, "cohort: Input should be a valid dictionary"],
  ])("is refused with the service's own reason: %s", async (_, document, reason) => {
    await open();
    pick("cohort-import", json(document));
    await expect.poll(() => button("Run cohort").disabled).toBe(false);
    button("Run cohort").click();
    await expect.poll(() => told("Cohort status"), { timeout: 30_000 }).toContain(reason);
    expect(sessionStorage.getItem(KEY)).toBeNull();
    expect(button("Run cohort").disabled).toBe(false);
  }, 60_000);

  it("leaves nothing to run, and says why, when the file picked last cannot be read", async () => {
    const place = join(server?.root ?? "", "gone.json");
    await writeFile(place, JSON.stringify(SHARED));
    const gone = Object.assign(await openAsBlob(place), { name: "gone.json" });
    await rm(place);
    await open();
    for (const [file, reason] of [[new File(["{not json"], "broken.json"), /JSON/], [gone, /could not be read/]] as const) {
      pick("cohort-import", json(SHARED, "shared.json"));
      await expect.poll(() => told("Cohort status")).toContain("Imported shared.json");
      expect(button("Run cohort").disabled).toBe(false);
      pick("cohort-import", file);
      await expect.poll(() => told("Cohort status")).toMatch(reason);
      expect(button("Run cohort").disabled).toBe(true);
    }
  }, 30_000);

  it("is the one picked last, also when a file picked before it is read later", async () => {
    const place = join(server?.root ?? "", "slow.json");
    await writeFile(place, "{not json");
    // This one comes from the disk, the next from memory: the next one is read first.
    const slow = Object.assign(await openAsBlob(place), { name: "slow.json" });
    await open();
    pick("cohort-import", slow);
    pick("cohort-import", json(SHARED, "shared.json"));
    await expect.poll(() => told("Cohort status")).toContain("Imported shared.json");
    // Read again from its beginning, it has been read the first time too.
    await slow.text();
    await dom.happyDOM.waitUntilComplete();
    expect(told("Cohort status")).toBe("Imported shared.json; execution validates units, splits and budgets.");
    expect(button("Run cohort").disabled).toBe(false);
    await rm(place);
  }, 30_000);
});

describe("what is found about a result", () => {
  /**
   * Write receipts for the two trials of the first model. They are documents for this test, not measurements.
   *
   * @returns The receipts.
   */
  async function receipts(): Promise<Record<string, unknown>[]> {
    const { trials, provenance: { cohort_sha256 } } = await resultOf(done);
    const contract = {
      target: "document for a test", device_revision: "none", harness_sha256: "a".repeat(64), workload_sha256: cohort_sha256,
      warmup: "10 runs excluded", transport: "included", repeats: 3, aggregation: "median", resource_unit: "LUT",
      instrument: "none", calibration_sha256: "c".repeat(64),
    };
    return trials.slice(0, 2).map(({ trial_sha256 }, i) => sealed({
      schema_version: "sc-neurocore.measurement.v1", source_kind: "physical", cohort_sha256, trial_sha256, contract,
      latency_ms: 1 + i, resources: 120 + i, energy_j: 0.25 + i,
    }, "receipt_sha256"));
  }

  it("says that a replay came out the same, one replay at a time", async () => {
    await open(done);
    const answered = holdAnswer(REPLAY);
    button("Replay full cohort").click();
    await answered;
    expect(button("Replay full cohort").disabled).toBe(true);
    expect(told("Cohort result status")).toBe("");
    release();
    await expect.poll(() => told("Cohort result status"), { timeout: 30_000 }).toBe("Cohort replay reproduced the full result.");
    expect(button("Replay full cohort").disabled).toBe(false);
  }, 90_000);

  // What an update leaves in the ledger: results of an earlier release, each sealed under its own digest.
  it.each<[string, (made: Made) => object, string]>([
    ["came out otherwise", ({ provenance }) => ({ provenance: { ...provenance, sc_neurocore: "0.1.0" } }), "Cohort replay did not reproduce the full result."],
    ["is refused, in the service's words", (made) => ({ cohort: { ...made.cohort, schema_version: "sc-neurocore.cohort.v0" } }), "unsupported cohort document version"],
  ])("says that the replay of an earlier release's result %s", async (_, earlier, words) => {
    const id = await ran(SHARED);
    const { result_sha256, ...made } = await resultOf(id);
    const kept = sealed({ ...made, ...earlier(made) }, "result_sha256");
    expect(kept.result_sha256).not.toBe(result_sha256);
    const ledger = new DatabaseSync(join(server?.root ?? "", "jobs", "job_ledger.sqlite3"), { timeout: 30_000 });
    try {
      expect(ledger.prepare("UPDATE jobs SET result = ? WHERE job_id = ?").run(JSON.stringify(kept), id).changes).toBe(1);
    } finally { ledger.close(); }
    await open(id);
    button("Replay full cohort").click();
    await expect.poll(() => told("Cohort result status"), { timeout: 60_000 }).toBe(words);
    expect(button("Replay full cohort").disabled).toBe(false);
  }, 120_000);

  it("is not told of the result of another run", async () => {
    await open(done);
    const answered = holdAnswer(REPLAY);
    button("Replay full cohort").click();
    await answered;
    pick("cohort-import", json(SHARED));
    await expect.poll(() => button("Run cohort").disabled).toBe(false);
    button("Run cohort").click();
    await expect.poll(() => host.querySelector("table")).toBeNull();
    await expect.poll(() => host.querySelector("table"), { timeout: 60_000 }).not.toBeNull();
    expect(sessionStorage.getItem(KEY)).not.toBe(done);
    expect(button("Replay full cohort").disabled).toBe(false);
    release();
    await dom.happyDOM.waitUntilComplete();
    expect(told("Cohort result status")).toBe("");
    expect(host.textContent).not.toContain("Cohort replay");
  }, 120_000);

  it("compares measured trials with their units, and says which no other one beats", async () => {
    await open(done);
    expect(tradeoffs()).toBeUndefined();
    pick("measurement-import", json(await receipts()));
    await expect.poll(tradeoffs, { timeout: 30_000 })
      .toContain("operator-supplied receipts; instrument accuracy is not independently verified");
    const place = '[aria-label="Measured tradeoffs"]';
    expect([...host.querySelectorAll(`${place} thead th`)].map((entry) => entry.textContent))
      .toEqual(["Model", "Holdout error (mV)", "Latency (ms)", "Resources (LUT)", "Energy (J)", "Nondominated"]);
    const [first, second] = (await resultOf(done)).trials.map(({ samples }) => String(samples.find(({ split }) => split === "holdout")?.value));
    expect(rows(place)).toEqual([["voltage", first, "1", "120", "0.25", "yes"], ["voltage", second, "2", "121", "1.25", "no"]]);
    expect(Number(second)).toBeGreaterThan(Number(first));
  }, 60_000);

  it("says why there is no frontier, and why receipts could not be read, each instead of what stood there", async () => {
    await open(done);
    const none = "operator-supplied receipts; instrument accuracy is not independently verified"
      + "No frontier: at least two comparable measured trials are required";
    pick("measurement-import", json([]));
    await expect.poll(tradeoffs, { timeout: 30_000 }).toBe(none);
    pick("measurement-import", new File(["{not json"], "receipts.json"));
    await expect.poll(() => told("Cohort result status")).toMatch(/JSON/);
    expect(tradeoffs()).toBeUndefined();
    pick("measurement-import", json([]));
    await expect.poll(tradeoffs, { timeout: 30_000 }).toBe(none);
    expect(told("Cohort result status")).toBe("");
  }, 90_000);

  it.each([
    ["compared", receipts],
    ["refused", () => Promise.resolve({})],
  ])("goes by the receipts picked last, also when those picked before are %s later", async (_, before) => {
    await open(done);
    const answered = holdAnswer(MEASUREMENTS);
    pick("measurement-import", json(await before()));
    await answered;
    pick("measurement-import", json([]));
    await expect.poll(tradeoffs, { timeout: 30_000 }).toContain("No frontier: at least two");
    release();
    await dom.happyDOM.waitUntilComplete();
    expect(tradeoffs()).toContain("No frontier: at least two");
    expect(told("Cohort result status")).toBe("");
  }, 90_000);

  it("changes nothing when a choice of files is taken back", async () => {
    await open(done);
    const before = host.innerHTML;
    pick("cohort-import");
    pick("measurement-import");
    await dom.happyDOM.waitUntilComplete();
    expect(host.innerHTML).toBe(before);
  }, 60_000);
});

/*
 * The one stand-in of this file: a service of another make, which compares receipts without repeating
 * their contract and metric. The service of this repository always states both of a comparison; the form
 * of its answers leaves room for one without, and nothing else shows that the table then stays readable.
 * The nearest real case is the comparison above.
 */
describe("a service of another make", () => {
  it("that states no units leaves their places empty", async () => {
    const job = await laboratoryJob(done);
    const other = createServer((request, response) => {
      request.resume();
      response.setHeader("content-type", "application/json");
      response.end(JSON.stringify(request.url === MEASUREMENTS ? { comparable: true, custody: "Told by hand.", reason: null, rows: [] } : job));
    });
    await new Promise<void>((settle) => { other.listen(0, "127.0.0.1", settle); });
    try {
      const address = other.address();
      if (address === null || typeof address === "string") throw new Error("No port was given out.");
      dom.happyDOM.setURL(`http://127.0.0.1:${String(address.port)}`);
      await open(done);
      pick("measurement-import", json([]));
      await expect.poll(() => [...host.querySelectorAll('[aria-label="Measured tradeoffs"] thead th')].map((entry) => entry.textContent))
        .toEqual(["Model", "Holdout error ()", "Latency (ms)", "Resources ()", "Energy (J)", "Nondominated"]);
    } finally {
      dom.happyDOM.setURL(server?.origin ?? "");
      await new Promise((settle) => { other.close(settle); other.closeAllConnections(); });
    }
  }, 30_000);
});
