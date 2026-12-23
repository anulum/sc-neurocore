// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — A project evidence artefact is verified against its bundle before the browser saves it, and a
// failed download reports only to its own panel, its own bundle and its latest attempt
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { createHash } from "node:crypto";
import { readdir, readFile, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { evidenceBundleArtifactDownloadPlan } from "../evidenceBundles";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const navigation = dom.happyDOM.settings.navigation;
const original = {
  headers: settings.requestHeaders,
  interceptor: settings.interceptor,
  navigation: { main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL },
};
const initial = useStudioStore.getState();
let server: CandidateTestServer | undefined;
/** A service started and stopped again: its port refuses every connection. */
let gone: CandidateTestServer | undefined;
/** Lets every held request through; called again after each test, so a failed assertion cannot leave one held. */
const releases: (() => void)[] = [];

/** One download link the page clicked, with the payload read while its URL was live. */
interface SeenDownload { name: string; bytes: Promise<Buffer> | null }
const seen: SeenDownload[] = [];
const watch = (event: Event) => {
  const anchor = event.target;
  if (!(anchor instanceof HTMLAnchorElement) || anchor.download === "") return;
  const payload = resolveObjectURL(anchor.href);
  seen.push({ name: anchor.download, bytes: payload === undefined ? null : payload.arrayBuffer().then((data) => Buffer.from(data)) });
};

beforeAll(async () => {
  server = await startCandidateTestServer();
  gone = await startCandidateTestServer();
  await gone.stop();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", watch, true);
}, 90_000);

afterEach(async () => {
  for (const release of releases.splice(0)) release();
  settings.interceptor = original.interceptor;
  dom.happyDOM.setURL(server?.origin ?? "");
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
  seen.length = 0;
});

afterAll(async () => {
  document.removeEventListener("click", watch, true);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  navigation.disableMainFrameNavigation = original.navigation.main;
  navigation.disableFallbackToSetURL = original.navigation.fallback;
  await server?.stop();
});

/**
 * Save the current workbench as a project and export its evidence bundle through the store.
 *
 * @param name - The project's name.
 * @returns The bundle the service built.
 */
async function exportProjectBundle(name: string) {
  const store = useStudioStore.getState();
  await store.saveProjectToServer(name);
  const { projectSaveNotice, error } = useStudioStore.getState();
  expect(useStudioStore.getState().projectSaveResult?.name, JSON.stringify({ projectSaveNotice, error })).toBe(name);
  await useStudioStore.getState().createEvidenceBundleForSurface("project", {
    audit_limit: 100, analysis_results: [], command_replay: null, default_flow_attestations: [], default_flow_runs: [],
    include_audit: false, job_ids: [], model_scan_results: [], project_name: name, simulation_results: [],
    weight_restore_results: [], weight_restore_attach_results: [],
  });
  const bundle = useStudioStore.getState().projectEvidenceBundle;
  if (bundle === null) throw new Error(`No project bundle: ${String(useStudioStore.getState().projectEvidenceBundleError)}`);
  return bundle;
}

/**
 * Find a stored artefact's file under the service's own job root.
 *
 * @param jobId - The bundle's job.
 * @param relativePath - The artefact's path within the job.
 * @returns The file's path on disk.
 */
async function storedArtefact(jobId: string, relativePath: string): Promise<string> {
  if (server === undefined) throw new Error("The candidate service did not start.");
  const jobs = join(server.root, "jobs");
  for (const entry of await readdir(jobs, { recursive: true })) {
    const path = join(jobs, entry);
    if (entry.includes(jobId) && entry.endsWith(relativePath) && (await stat(path)).isFile()) return path;
  }
  throw new Error(`The service stored no ${relativePath} for ${jobId}.`);
}

it("saves an artefact whose bytes match its bundle entry, as the named file", async () => {
  const bundle = await exportProjectBundle("artefact-download-match");
  const entry = bundle.artifacts.find((artefact) => artefact.relative_path === "evidence/project.json");
  if (entry === undefined) throw new Error("The bundle lists no project artefact.");
  await useStudioStore.getState().downloadEvidenceBundleArtifactForSurface("project", entry.relative_path);
  expect(useStudioStore.getState().projectEvidenceBundleError).toBeNull();
  expect(seen.map((download) => download.name)).toStrictEqual(["project.json"]);
  const bytes = await seen[0]?.bytes;
  if (bytes === undefined || bytes === null) throw new Error("The saved payload was not readable.");
  expect(createHash("sha256").update(bytes).digest("hex")).toBe(entry.sha256);
  expect(bytes.length).toBe(entry.size_bytes);
  expect(JSON.parse(bytes.toString("utf-8"))).toMatchObject({ name: "artefact-download-match" });
}, 120_000);

it("saves an artefact of the administration's own bundle", async () => {
  await useStudioStore.getState().saveProjectToServer("artefact-download-admin");
  await useStudioStore.getState().createEvidenceBundle({
    audit_limit: 100, analysis_results: [], command_replay: null, default_flow_attestations: [], default_flow_runs: [],
    include_audit: false, job_ids: [], model_scan_results: [], project_name: "artefact-download-admin",
    simulation_results: [], weight_restore_results: [], weight_restore_attach_results: [],
  });
  const { evidenceBundle } = useStudioStore.getState();
  const entry = evidenceBundle?.artifacts.find((artefact) => artefact.relative_path === "evidence/project.json");
  if (entry === undefined) throw new Error("The administration's bundle lists no project artefact.");
  await useStudioStore.getState().downloadEvidenceBundleArtifact(entry.relative_path);
  expect(seen.map((download) => download.name)).toStrictEqual(["project.json"]);
  const bytes = await seen[0]?.bytes;
  if (bytes === undefined || bytes === null) throw new Error("The saved payload was not readable.");
  expect(createHash("sha256").update(bytes).digest("hex")).toBe(entry.sha256);
}, 120_000);

it("saves nothing when the stored artefact changed after the bundle was sealed: the service refuses to serve it", async () => {
  const bundle = await exportProjectBundle("artefact-download-tampered");
  const path = await storedArtefact(bundle.job_id, "evidence/project.json");
  const bytes = await readFile(path);
  await writeFile(path, Buffer.from(bytes.toString("utf-8").replace("artefact", "ARTEFACT")));
  await useStudioStore.getState().downloadEvidenceBundleArtifactForSurface("project", "evidence/project.json");
  expect(seen).toStrictEqual([]);
  expect(useStudioStore.getState().projectEvidenceBundleError)
    .toBe("The file of this job is gone from the service, or is not the one that the job recorded.");
}, 120_000);

it("refuses before saving a payload whose size or digest differs from its bundle entry", async () => {
  // The service will not send such bytes, so the reader's own check is given them directly (ruling R1(b)).
  const bundle = await exportProjectBundle("artefact-download-checked");
  const entry = bundle.artifacts.find((artefact) => artefact.relative_path === "evidence/project.json");
  if (entry === undefined) throw new Error("The bundle lists no project artefact.");
  const plan = evidenceBundleArtifactDownloadPlan("project", entry.relative_path, useStudioStore.getState());
  if (!plan.available) throw new Error("The real bundle entry was refused.");
  await expect(plan.writePayload(new Blob(["x".repeat(entry.size_bytes)]))).rejects.toThrow("Evidence artefact SHA-256 mismatch");
  await expect(plan.writePayload(new Blob(["x".repeat(entry.size_bytes - 1)]))).rejects.toThrow("Evidence artefact size mismatch");
  expect(seen).toStrictEqual([]);
}, 120_000);

it("finishes a verified download that was in flight when a newer bundle replaced it, and leaves the newer bundle alone", async () => {
  const older = await exportProjectBundle("artefact-download-older");
  // Hold the older artefact's real reply until the newer bundle has arrived; the reply itself is not changed.
  let arrived!: () => void;
  const held = new Promise<void>((resolve) => { arrived = resolve; });
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  settings.interceptor = {
    afterAsyncResponse: async ({ request }) => {
      if (request.url.includes(older.job_id)) { arrived(); await gate; }
    },
  };
  const download = useStudioStore.getState().downloadEvidenceBundleArtifactForSurface("project", "evidence/project.json");
  await held;
  const newer = await exportProjectBundle("artefact-download-newer");
  expect(newer.job_id).not.toBe(older.job_id);
  release();
  await download;
  settings.interceptor = original.interceptor;
  expect(seen.map((item) => item.name)).toStrictEqual(["project.json"]);
  const bytes = await seen[0]?.bytes;
  if (bytes === undefined || bytes === null) throw new Error("The saved payload was not readable.");
  expect(JSON.parse(bytes.toString("utf-8"))).toMatchObject({ name: "artefact-download-older" });
  expect(useStudioStore.getState().projectEvidenceBundle).toBe(newer);
  expect(useStudioStore.getState().projectEvidenceBundleError).toBeNull();
}, 180_000);

/**
 * Point the page at the stopped service and hold the next request bound for it before it leaves.
 *
 * @returns When a request has reached the hold, and its release.
 */
function holdDepartureToStoppedService() {
  let arrived!: () => void;
  const reached = new Promise<void>((resolve) => { arrived = resolve; });
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      if (new URL(request.url).origin !== gone?.origin) return;
      arrived();
      await gate;
    },
  };
  dom.happyDOM.setURL(gone?.origin ?? "");
  return { reached, release };
}

// The downloader finds a surface's bundle and diagnostic through evidenceBundleDownloadSelection. Its slots for the
// admin, compile and synthesis surfaces are that function's pure tests (evidenceBundles.test.ts, ruling Q2); the
// project surface runs here, live, through the same function.

it("keeps a late download failure out of the bundle that replaced it", async () => {
  await exportProjectBundle("artefact-download-late-failure");
  const held = holdDepartureToStoppedService();
  const download = useStudioStore.getState().downloadEvidenceBundleArtifactForSurface("project", "evidence/project.json");
  await held.reached;
  dom.happyDOM.setURL(server?.origin ?? "");
  const newer = await exportProjectBundle("artefact-download-replacement");
  held.release();
  await download;
  expect(useStudioStore.getState().projectEvidenceBundle).toBe(newer);
  expect(useStudioStore.getState().projectEvidenceBundleError).toBeNull();
  expect(seen).toStrictEqual([]);
}, 180_000);

it("does not let an older download's failure replace a newer download's diagnostic", async () => {
  const bundle = await exportProjectBundle("artefact-download-newer-diagnostic");
  const held = holdDepartureToStoppedService();
  const older = useStudioStore.getState().downloadEvidenceBundleArtifactForSurface("project", "evidence/project.json");
  await held.reached;
  dom.happyDOM.setURL(server?.origin ?? "");
  // The newer download asks the live service for an artefact changed after the bundle was sealed; the service refuses.
  const path = await storedArtefact(bundle.job_id, "evidence/project.json");
  await writeFile(path, Buffer.from((await readFile(path)).toString("utf-8").replace("artefact", "ARTEFACT")));
  await useStudioStore.getState().downloadEvidenceBundleArtifactForSurface("project", "evidence/project.json");
  expect(useStudioStore.getState().projectEvidenceBundleError)
    .toBe("The file of this job is gone from the service, or is not the one that the job recorded.");
  held.release();
  await older;
  expect(useStudioStore.getState().projectEvidenceBundleError)
    .toBe("The file of this job is gone from the service, or is not the one that the job recorded.");
  expect(seen).toStrictEqual([]);
}, 180_000);

it("keeps each panel's download diagnostic to itself", async () => {
  await exportProjectBundle("artefact-download-own-panel");
  const held = holdDepartureToStoppedService();
  const project = useStudioStore.getState().downloadEvidenceBundleArtifactForSurface("project", "evidence/project.json");
  await held.reached;
  dom.happyDOM.setURL(server?.origin ?? "");
  // The compile panel holds no bundle, so its download is refused before any request leaves.
  await useStudioStore.getState().downloadEvidenceBundleArtifactForSurface("compile", "evidence/project.json");
  const compileRefusal = "No evidence bundle is available for artefact download.";
  expect(useStudioStore.getState().compileEvidenceBundleError).toBe(compileRefusal);
  held.release();
  await project;
  expect(useStudioStore.getState().projectEvidenceBundleError).toContain("ECONNREFUSED");
  expect(useStudioStore.getState().compileEvidenceBundleError).toBe(compileRefusal);
  expect(useStudioStore.getState().evidenceBundleError).toBeNull();
  expect(seen).toStrictEqual([]);
}, 180_000);
