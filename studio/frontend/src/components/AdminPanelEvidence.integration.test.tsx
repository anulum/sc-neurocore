// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the panel's jobs and evidence bundles on the running service

// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { createHash, randomUUID } from "node:crypto";

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchStudioJobRecord, fetchStudioJobs, fetchStudioJobStatus, saveProject, setStudioAuthToken } from "../api/client";
import { compileVerilog } from "../api/compilerApi";
import { loadRecordingCatalogue, recordingStatus, stageRecording, submitRecording } from "../api/recordingsApi";
import { simulateODE } from "../api/simulationApi";
import type { StudioEvidenceBundleRequest, StudioJobRecord } from "../api/types";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import AdminPanel from "./AdminPanel";

const dom = window as unknown as Window;
const { fetch: settings, navigation } = dom.happyDOM.settings;
const original = {
  headers: settings.requestHeaders, interceptor: settings.interceptor,
  navigation: { main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL },
};
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const password = randomUUID();
let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;
/** A job that compiled an equation and one that failed on a file it could not read, as the service records them. */
let compiled: StudioJobRecord, failed: StudioJobRecord;
/** A result of the simulation, as an operator would paste it. */
let simulation: Awaited<ReturnType<typeof simulateODE>>;
/** Every request as it leaves: its method and path, and the body it sends. */
const requests: { call: string; body: unknown }[] = [];
/** Holds the service's answer to the first request for a path, once set, until released. */
let held: { path: string; until: Promise<void> } | null = null;
/** The files the page saved, each read while its address was live. */
const saved: { name: string; bytes: Promise<ArrayBuffer> }[] = [];
let root: Root;
let host: HTMLDivElement;

/**
 * Keep a file the page saves, as the browser would.
 *
 * @param event - A click anywhere on the page.
 */
function keep(event: Event): void {
  const anchor = event.target;
  if (!(anchor instanceof HTMLAnchorElement) || anchor.download === "") return;
  const payload = resolveObjectURL(anchor.href);
  if (payload === undefined) throw new Error("The saved file has no content.");
  saved.push({ name: anchor.download, bytes: payload.arrayBuffer() });
}

beforeAll(async () => {
  server = await startCandidateTestServer(password, ["studio.admin"], "empty");
  stopServer = server.stop;
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", keep, true);
  await get().loginBrowserUser("alice", password);
  await saveProject("demo", { equations: "dv/dt = -v" });
  simulation = await simulateODE({ equations: ["dv/dt = -v"], init: { v: 1 }, duration: 5 });
  await compileVerilog({ equations: ["dv/dt = -v"], init: { v: 1 } });
  const [compiler] = (await fetchStudioJobs()).jobs;
  if (compiler?.kind !== "compiler") throw new Error("The service recorded no job of the compiler.");
  compiled = compiler;
  const { signal } = new AbortController();
  const unreadable = await stageRecording(new File(["data"], "notes.npy"), "npy", await loadRecordingCatalogue(signal), signal, () => undefined);
  const { job_id } = await submitRecording("inspect", unreadable, {}, signal);
  await jobReaches(() => recordingStatus(job_id, signal), "failed");
  failed = await fetchStudioJobRecord(job_id);
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const text = request.headers.get("content-type") === "application/json" ? await request.clone().text() : "";
      requests.push({ call: `${request.method} ${new URL(request.url).pathname}`, body: text === "" ? null : JSON.parse(text) as unknown });
    },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      if (held?.path !== new URL(request.url).pathname) return;
      const { until } = held;
      held = null;
      await until;
    },
  };
}, 180_000);

beforeEach(async () => {
  await get().loginBrowserUser("alice", password);
  // Signing in reads the operator's view as well; leave the session alone, so that a case shows what its own action read.
  useStudioStore.setState({ ...initial, authSession: get().authSession }, true);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<AdminPanel />);
  await shows(() => host.querySelector(".admin-panel") !== null);
  requests.length = 0;
  saved.length = 0;
}, 60_000);

afterEach(() => {
  held = null;
  root.unmount();
  document.body.replaceChildren();
  sessionStorage.clear();
  setStudioAuthToken(null);
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  document.removeEventListener("click", keep, true);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  navigation.disableMainFrameNavigation = original.navigation.main;
  navigation.disableFallbackToSetURL = original.navigation.fallback;
  await stopServer?.();
});

const shows = async (seen: () => boolean) => { await expect.poll(seen, { timeout: 30_000, interval: 20 }).toBe(true); };
/**
 * A field by its accessible name.
 *
 * @param name - The aria-label.
 * @returns The field.
 */
function field(name: string): HTMLInputElement | HTMLTextAreaElement {
  const found = host.querySelector(`[aria-label="${name}"]`);
  if (!(found instanceof HTMLInputElement || found instanceof HTMLTextAreaElement)) throw new Error(`No field is named ${name}.`);
  return found;
}

/**
 * Type into a field, as React hears it.
 *
 * @param name - The field's aria-label.
 * @param text - What to type.
 */
function type(name: string, text: string): void {
  const target = field(name);
  const prototype = target instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(prototype, "value")?.set?.call(target, text);
  target.dispatchEvent(new Event("input", { bubbles: true }));
}

/**
 * A button by its accessible name.
 *
 * @param name - The aria-label.
 * @returns The button.
 */
function button(name: string): HTMLButtonElement {
  const found = host.querySelector(`button[aria-label="${name}"]`);
  if (!(found instanceof HTMLButtonElement)) throw new Error(`No button is named ${name}.`);
  return found;
}

/**
 * Hold the service's next answer to a path.
 *
 * @param path - The path.
 * @returns Lets the answer through.
 */
function holdAnswer(path: string): () => void {
  let release: () => void = () => undefined;
  held = { path, until: new Promise((resolve) => { release = resolve; }) };
  return release;
}

/** Every warning on the panel, in its order. */
const warnings = () => [...host.querySelectorAll('.admin-warning[role="alert"]')].map((warning) => warning.textContent);

const BUNDLE = "/api/studio/evidence/bundle";
/** What each row of a kind reads, part by part, without its buttons. */
const rows = (kind: string) => [...host.querySelectorAll(kind)].map((row) => [...row.querySelectorAll("span, strong, small")].map((part) => part.textContent));
/** The evidence section, and what its heading says of an export. */
const evidence = () => host.querySelector(".admin-evidence-section");
const exporting = () => evidence()?.querySelector(".admin-section-header span")?.textContent;
/** Show the service's jobs, and forget the requests that took. */
async function showJobs(): Promise<void> {
  button("Refresh job status").click();
  await shows(() => host.querySelector(".admin-job-row") !== null && !get().auditLoading);
  requests.length = 0;
}

describe("the jobs", () => {
  it("are listed with what they left behind and why one failed, the newest first", async () => {
    await showJobs();
    expect(rows(".admin-job-row").slice(-2)).toEqual([
      ["failed", `analysis - ${failed.job_id}`, `alice - process - ${failed.finished_at_utc ?? ""} - 0 artefacts - 0 evidence - ${failed.error ?? ""}`, "none"],
      ["completed", `compiler - ${compiled.job_id}`, `studio-compiler - process - ${compiled.finished_at_utc ?? ""} - 2 artefacts - 1 evidence`,
        "compiler/result.json, compiler/evidence.json"],
    ]);
    expect(failed.error).toMatch(/\S/);
    const { resource_profiles: profiles } = await fetchStudioJobStatus();
    expect(profiles.length).toBeGreaterThan(0);
    expect(rows(".admin-audit-row").filter(([label]) => label === "profile").map(([, limits]) => limits)).toEqual(profiles.map((profile) =>
      `${profile.kind}: ${profile.default_timeout_seconds}s, ${profile.max_artifact_bytes} bytes, ${profile.execution_models.join("+")}`));
  }, 60_000);

  it("are each added to a bundle once, after what was typed", async () => {
    await showJobs();
    type("Evidence job IDs", "sj_0, , ");
    const reads = () => field("Evidence job IDs").value;
    button(`Add ${compiled.job_id} to evidence bundle`).click();
    await shows(() => reads() !== "sj_0, , ");
    expect(reads()).toBe(`sj_0, ${compiled.job_id}`);
    button(`Add ${compiled.job_id} to evidence bundle`).click();
    button(`Add ${failed.job_id} to evidence bundle`).click();
    await shows(() => reads().includes(failed.job_id));
    expect(reads()).toBe(`sj_0, ${compiled.job_id}, ${failed.job_id}`);
  }, 60_000);
});

describe("a bundle", () => {
  it("is asked for exactly as the form reads, shown as the service made it, and its files can be saved", async () => {
    await showJobs();
    type("Evidence project name", " demo ");
    button(`Add ${compiled.job_id} to evidence bundle`).click();
    button(`Add ${failed.job_id} to evidence bundle`).click();
    type("Evidence simulation JSON", JSON.stringify(simulation));
    field("Include audit export").click();
    type("Evidence audit limit", "50");
    type("Evidence replay method", "POST");
    type("Evidence replay route", "/api/simulate");
    type("Evidence request SHA-256", "a".repeat(64));
    type("Evidence operator note", "for the review");
    await shows(() => field("Evidence job IDs").value.includes(failed.job_id));
    button("Create evidence bundle").click();
    await shows(() => exporting() === "exporting");
    await shows(() => exporting() === "ready" && !get().auditLoading);
    expect(warnings()).toEqual([]);
    expect(requests.map(({ call }) => call).sort()).toEqual(["GET /api/studio/jobs", "GET /api/studio/operator/status", `POST ${BUNDLE}`]);
    expect(requests.find(({ call }) => call === `POST ${BUNDLE}`)?.body).toEqual({
      analysis_results: [], audit_limit: 50, default_flow_attestations: [], default_flow_runs: [], include_audit: false,
      command_replay: { method: "POST", route: "/api/simulate", request_sha256: "a".repeat(64), note: "for the review" },
      job_ids: [compiled.job_id, failed.job_id], model_scan_results: [], project_name: "demo",
      simulation_results: [JSON.parse(JSON.stringify(simulation)) as Record<string, unknown>], weight_restore_attach_results: [], weight_restore_results: [],
    } satisfies StudioEvidenceBundleRequest);

    const made = get().evidenceBundle?.job_id ?? "", record = (job: StudioJobRecord) => `evidence/jobs/${job.job_id}/record.json`;
    expect(Object.fromEntries([...evidence()?.querySelectorAll(".admin-metrics > div") ?? []].map((figure) => [...figure.children].map((part) => part.textContent)))).toEqual({
      Bundle: `seb_${made}`, Job: made, Artefacts: "9", Entries: "8", Sources: "2 - analysis:1, compiler:1", Classes: "compile:1, project_workspace:1, simulation:1",
      Types: "action_evidence:1, command_replay:1, evidence_chain:1, job_artifact:1, job_record:2, project:1, simulation_result:1",
    });
    expect(rows(".admin-manifest-row")).toEqual([
      ["project", "evidence/project.json", "project_workspace - evidence/project.json"],
      ["simulation_result", "evidence/simulations/000.json", "simulation - evidence/simulations/000.json"],
      ["command_replay", "evidence/command-replay.json", "unclassified - evidence/command-replay.json"],
      ["job_record", record(compiled), `unclassified - ${record(compiled)}`],
      ["job_artifact", `job ${compiled.job_id}`, "unclassified - compiler/result.json"],
      ["action_evidence", `job ${compiled.job_id}`, "compile - compiler/evidence.json"],
      ["job_record", record(failed), `unclassified - ${record(failed)}`],
      ["evidence_chain", "evidence/chain.json", "unclassified - evidence/chain.json"],
    ]);
    expect(rows(".admin-job-row")[0]?.slice(0, 2)).toEqual(["completed", `evidence - ${made}`]);

    button("Download evidence artefact evidence/manifest.json").click();
    await shows(() => saved.length > 0 || warnings().length > 0);
    expect(warnings()).toEqual([]);
    expect(saved.map(({ name }) => name)).toEqual(["manifest.json"]);
    const manifest = Buffer.from(await saved[0]?.bytes ?? new ArrayBuffer(0));
    // The saved manifest states the size and digest of every other file; its own are those of what was saved.
    const { entries } = JSON.parse(manifest.toString("utf-8")) as { entries: { bundle_path: string; sha256: string; size_bytes: number }[] };
    const files = [...entries, { bundle_path: "evidence/manifest.json", sha256: createHash("sha256").update(manifest).digest("hex"), size_bytes: manifest.length }];
    expect(rows(".admin-artifact-row")).toEqual(files.map((file) => ["file", file.bundle_path, `${file.size_bytes} B - sha ${file.sha256.slice(0, 12)}`]));
    expect(files).toHaveLength(9);

    // Both jobs left a record, and each saved file says whose it is; a file that is alone with its name keeps it.
    const digests = new Map(files.map((file) => [file.bundle_path, file.sha256]));
    for (const [path, name] of [
      [record(compiled), `${compiled.job_id}.record.json`], [record(failed), `${failed.job_id}.record.json`],
      [`evidence/jobs/${compiled.job_id}/artifacts/compiler/result.json`, "result.json"],
    ] as const) {
      saved.length = 0;
      button(`Download evidence artefact ${path}`).click();
      await shows(() => saved.length > 0 || warnings().length > 0);
      expect(warnings()).toEqual([]);
      expect(saved.map((file) => file.name)).toEqual([name]);
      expect(createHash("sha256").update(Buffer.from(await saved[0]?.bytes ?? new ArrayBuffer(0))).digest("hex")).toBe(digests.get(path));
    }
  }, 90_000);

  it("gives way to the next one, whose form and jobs are locked while it is on its way", async () => {
    await showJobs();
    button("Create evidence bundle").click();
    await shows(() => host.querySelector(".admin-artifact-row") !== null && exporting() === "ready" && !get().auditLoading);
    // The form as it stands takes the log of the audit with it.
    expect(requests.find(({ call }) => call === `POST ${BUNDLE}`)?.body).toMatchObject({ include_audit: true, audit_limit: 100, command_replay: null });
    // Nobody named a command to replay, so the bundle does not say that it holds one.
    expect(rows(".admin-manifest-row").map(([type]) => type)).toEqual(["audit_export", "evidence_chain"]);
    const controls = () => [...host.querySelectorAll<HTMLButtonElement | HTMLInputElement | HTMLTextAreaElement>(
      ".admin-job-row button, .admin-evidence-section button, .admin-evidence-section input, .admin-evidence-section textarea")];
    const names = (locked: boolean) => controls().filter(({ disabled }) => disabled === locked).map((control) => control.getAttribute("aria-label"));
    const all = names(false);
    expect(names(true)).toEqual([]);
    expect(evidence()?.querySelectorAll("form input, form textarea, form button")).toHaveLength(16);
    expect(all).toEqual(expect.arrayContaining([
      `Add ${compiled.job_id} to evidence bundle`, "Download evidence artefact evidence/manifest.json", "Create evidence bundle", "Evidence job IDs",
    ]));
    const release = holdAnswer(BUNDLE);
    button("Create evidence bundle").click();
    await shows(() => held === null && exporting() === "exporting");
    // The files of the bundle before are not offered as if they were the new one's.
    expect(names(true)).toEqual(all.filter((name) => name?.startsWith("Download") === false));
    expect(names(false)).toEqual([]);
    release();
    await shows(() => exporting() === "ready");
    expect(names(true)).toEqual([]);
  }, 90_000);

  it("the service refuses is told with its reason, and the form stays as it was typed", async () => {
    type("Evidence job IDs", "sj_0000000000000000");
    type("Evidence operator note", "for the review");
    button("Create evidence bundle").click();
    await shows(() => warnings().length > 0);
    expect(warnings()).toEqual(["The service has no such job."]);
    expect(exporting()).toBe("ready");
    expect([field("Evidence job IDs").value, field("Evidence operator note").value]).toEqual(["sj_0000000000000000", "for the review"]);
    expect(host.querySelectorAll(".admin-manifest-row, .admin-artifact-row")).toHaveLength(0);
  }, 60_000);
});

describe("evidence typed for a bundle", () => {
  it("is refused by the page when it names a job twice, and goes out once it names it once", async () => {
    type("Evidence job IDs", `${compiled.job_id}, ${failed.job_id}, ${compiled.job_id}`);
    await ask();
    expect(bundles()).toEqual([]);
    expect(warnings()).toEqual([`Job IDs must name each job once: ${compiled.job_id}`]);
    type("Evidence job IDs", `${compiled.job_id}, ${failed.job_id}`);
    await ask();
    expect(bundles()).toMatchObject([{ job_ids: [compiled.job_id, failed.job_id] }]);
    await shows(() => exporting() === "ready" && get().evidenceBundle !== null);
    expect(warnings()).toEqual([]);
  }, 60_000);

  const bundles = () => requests.filter(({ call }) => call === "POST /api/studio/evidence/bundle").map(({ body }) => body);
  /** Ask for the bundle and wait until the page has either sent it or changed what it says; neither waits for an answer. */
  const ask = async () => {
    const before = warnings().join();
    button("Create evidence bundle").click();
    await expect.poll(() => bundles().length > 0 || warnings().join() !== before, { timeout: 10_000, interval: 20 }).toBe(true);
  };

  it.each([
    ["Evidence simulation JSON", "Simulation JSON", "simulation_results"],
    ["Evidence analysis JSON", "Analysis JSON", "analysis_results"],
    ["Evidence model-scan JSON", "Model Scan JSON", "model_scan_results"],
    ["Evidence weight-restore JSON", "Weight Restore JSON", "weight_restore_results"],
    ["Evidence weight-restore attach JSON", "Weight Restore Attach JSON", "weight_restore_attach_results"],
    ["Evidence default-flow run JSON", "Flow Run JSON", "default_flow_runs"],
    ["Evidence default-flow attestation JSON", "Flow Attestation JSON", "default_flow_attestations"],
  ])("in %s is refused by the page when it cannot be read, and goes out whole when it can", async (name, label, sentAs) => {
    const unreadable = `${label} must be valid JSON`, other = `${label} must be a JSON object or a list of them`;
    for (const [text, reason] of [
      ["null", other], ['{"run": 1', unreadable], ["42", other], ["run 1", unreadable], ['[{"run": 1}, 2]', other], ["{'run': 1}", unreadable],
    ] as const) {
      type(name, text);
      await ask();
      expect(bundles(), text).toEqual([]);
      expect(warnings(), text).toEqual([reason]);
    }

    type(name, ' [{"run": 1}, {"run": 2}] ');
    await ask();
    expect(bundles()).toMatchObject([{ [sentAs]: [{ run: 1 }, { run: 2 }] }]);
    await shows(() => !button("Create evidence bundle").disabled);
    expect(warnings()).not.toContain(unreadable);
  }, 90_000);
});
