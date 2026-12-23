// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — An analysis reaches an evidence bundle as the service made it
// @vitest-environment happy-dom

import { readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { evidenceCartReceiptId } from "./evidenceCart";
import { sealSha256 } from "./evidenceSeal";
import { useStudioStore } from "./stores/studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;

/** A result with the receipt that the service gave it when it was produced. */
interface Sealed { [field: string]: unknown; evidence_receipt: { receipt_id: string; seal_sha256: string; binding: string } }

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
}, 90_000);

afterEach(async () => {
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original;
  await server?.stop();
});

/**
 * Read a file of a bundle from the service's own store.
 *
 * @param jobId - The job that made the bundle.
 * @param path - The file's place in the bundle.
 * @returns What it holds.
 */
async function bundled(jobId: string, path: string): Promise<unknown> {
  const jobs = join(server?.root ?? "", "jobs");
  const found = (await readdir(jobs, { recursive: true })).find((entry) => entry.includes(jobId) && entry.endsWith(path));
  if (found === undefined) throw new Error(`The bundle holds no ${path}.`);
  return JSON.parse(await readFile(join(jobs, found), "utf-8"));
}

it.each([
  ["f-I curve", () => get().runFICurve(), () => get().fiResult],
  ["bifurcation sweep", () => get().runBifurcation(), () => get().bifResult],
  ["sensitivity analysis", () => get().runSensitivity(), () => get().sensResult],
  ["heatmap", () => get().runHeatmap(), () => get().heatmapResult],
])("a %s keeps the receipt of its run on the page and in a bundle", async (_, run, result) => {
  useStudioStore.setState({
    sourceMode: "ode", equations: ["dv/dt = (-(v + 65) + r*I)/tau"], threshold: "v > -50", reset: "v = -65",
    odeParams: { tau: 10, r: 1.5 }, odeInit: { v: -65 }, dt: 0.1, duration: 60, current: 20, sweepParam: "tau", sweepParamY: "r",
  });
  await run();
  expect(get().error).toBeNull();
  const shown = result() as Sealed | null;
  if (shown === null) throw new Error("The analysis brought no result.");
  const { evidence_receipt: receipt, ...rest } = shown;
  expect(receipt).toMatchObject({ lane: "analysis", binding: "produced" });
  // The seal is over everything but the receipt, so nothing may be missing and nothing changed.
  expect(await sealSha256(rest)).toBe(receipt.seal_sha256);
  expect(evidenceCartReceiptId(shown)).toBe(receipt.receipt_id);
  expect(rest).toHaveProperty("contract.definition");

  await get().createEvidenceBundle({
    audit_limit: 100, analysis_results: [shown], command_replay: null, default_flow_attestations: [], default_flow_runs: [],
    include_audit: false, job_ids: [], model_scan_results: [], project_name: null, simulation_results: [],
    weight_restore_results: [], weight_restore_attach_results: [],
  });
  const { evidenceBundle, evidenceBundleError } = get();
  expect(evidenceBundleError).toBeNull();
  const job = evidenceBundle?.job_id ?? "";
  expect(await bundled(job, "evidence/analyses/000.json")).toEqual(shown);
  expect(await bundled(job, "evidence/chain.json")).toMatchObject({
    verified: true, complete: true, entries: [{ name: "evidence/analyses/000.json", receipt_id: receipt.receipt_id, verdict: "verified" }],
  });
}, 120_000);
