// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Reading the jobs and the status again after finished work, with the live Studio service and without it
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, beforeAll, beforeEach, expect, it } from "vitest";
import { createStudioEvidenceBundle, fetchStudioJobs, fetchStudioOperatorStatus } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { readAgain, readServiceView } from "./studioReadAgain";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.requestHeaders;
let server: CandidateTestServer | undefined;
/** The origin of a service that has stopped: a real refused connection is the failure. */
let stoppedOrigin = "";

beforeAll(async () => {
  server = await startCandidateTestServer();
  const stopped = await startCandidateTestServer();
  stoppedOrigin = stopped.origin;
  await stopped.stop();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

beforeEach(() => { dom.happyDOM.setURL(server?.origin ?? ""); });

afterAll(async () => {
  settings.requestHeaders = original;
  await server?.stop();
});

it("reads the status of the service, its audit log and its jobs in the form the page keeps", async () => {
  const bundle = await createStudioEvidenceBundle({ audit_limit: 10, analysis_results: [], command_replay: null,
    default_flow_attestations: [], default_flow_runs: [], include_audit: true, job_ids: [], model_scan_results: [],
    project_name: null, simulation_results: [], weight_restore_results: [], weight_restore_attach_results: [] });
  const view = await readServiceView();
  expect(view.jobRecords.map((job) => job.job_id)).toContain(bundle.job_id);
  expect(view.jobRecords).toEqual((await fetchStudioJobs()).jobs);
  const status = await fetchStudioOperatorStatus();
  expect(view).toMatchObject({ operatorStatus: status, auditStatus: status.audit, jobStatus: status.jobs });
});

it("gives the newer state without a note while the service answers", async () => {
  const again = await readAgain("The work has finished");
  expect(again.note).toBeNull();
  expect(again.patch).toEqual(await readServiceView());
  expect(await readAgain("The work has finished", () => Promise.resolve({ auditExport: null })))
    .toEqual({ note: null, patch: { auditExport: null } });
});

it("keeps what the page showed, and says why, when the service cannot be reached any more", async () => {
  dom.happyDOM.setURL(stoppedOrigin);
  const refused = await fetchStudioJobs().then(() => null, (error: unknown) => error);
  if (!(refused instanceof Error)) throw new Error("The stopped service answered.");
  const note = "The work has finished, but the page could not read the new state of the service: ";
  expect(await readAgain("The work has finished", async () => ({ jobRecords: (await fetchStudioJobs()).jobs })))
    .toEqual({ patch: {}, note: `${note}${refused.message}` });
  // The status and the jobs are asked together, so either refusal can come first.
  const again = await readAgain("The work has finished");
  expect(again.patch).toEqual({});
  expect(again.note?.startsWith(note)).toBe(true);
});
