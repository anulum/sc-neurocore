// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Requests answered at once, where the page itself submits a job
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { connectStudioTrainingEventSource } from "../studioTrainingStream";
import { trainingRequestBody } from "../trainingRequest";
import { laboratoryJob, replayFit, runFit, submitFitReplay, type FitReplay, type FitRequestBody } from "./fitsApi";
import { fetchModels, fetchModelScan } from "./modelsApi";
import {
  attachTrainingWeights, attachTrainingWeightsLive, downloadTrainingCheckpoint, exportTrainingCheckpoint, fetchCellTypes,
  fetchTrainingJobs, fetchTrainingStatus, importTrainingCheckpoint, restoreTrainingWeights, startTraining, stopTraining,
} from "./trainingApi";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, url: dom.location.href };
let server: CandidateTestServer | undefined;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  dom.happyDOM.setURL(original.url);
  await server?.stop();
});

it("fits a model to recordings and runs the exported fit again to the same digest", async () => {
  const resting = (name: string, steps: number) => (
    { name, current: Array<number>(steps).fill(0), observed: Array<number>(steps).fill(-70) }
  );
  const problem: FitRequestBody = {
    catalogue_model: "AdExNeuron", observable: "v", fixed: {},
    domains: [{ name: "v_rest", low: -80, high: -50, scale: "linear" }],
    train: [resting("rest", 20)], holdout: [resting("rest again", 10)], seed: 2, generations: 3, population: 5,
  };
  const fit = await runFit(problem);
  expect(fit.fitted.v_rest).toBeGreaterThanOrEqual(-80);
  expect(fit.fitted.v_rest).toBeLessThanOrEqual(-50);
  expect(fit.holdout.map(({ recording }) => recording)).toEqual(["rest again"]);
  const again = await replayFit(fit);
  expect(again).toMatchObject({
    reproduced: true, exported_sha256: fit.result_sha256, replayed_sha256: fit.result_sha256,
  });

  // The panel leaves the replay to a worker: the answer is the same, and an incomplete export starts none.
  const { job_id, status_route } = await submitFitReplay(fit);
  expect(status_route).toBe(`/api/fits/jobs/${job_id}`);
  await jobReaches(() => laboratoryJob(job_id), "completed");
  expect(await laboratoryJob<FitReplay>(job_id)).toMatchObject({ admission: { laboratory_task: "fit_replay" }, error: null, result: again });
  await expect(submitFitReplay({ result_sha256: fit.result_sha256 })).rejects.toThrow();
  await expect(runFit({ ...problem, holdout: [] })).rejects.toThrow("at least one training and one hold-out recording");
});

it("lists the cells that a trained network can have, and whether this service can train them", async () => {
  const cells = await fetchCellTypes();
  expect(cells.map(({ name }) => name)).toContain("LIFCell");
  for (const { available } of cells) expect(typeof available).toBe("boolean");
});

describe("a finished training run", () => {
  const form = trainingRequestBody({ ...useStudioStore.getState().trainingConfig, epochs: 1 });
  let finished = "";
  beforeAll(async () => {
    finished = (await startTraining(form)).job_id;
    await jobReaches(() => fetchTrainingStatus(finished), "completed");
  });

  it("is known again from the text of its checkpoint, and not from the document read from it", async () => {
    const text = await (await downloadTrainingCheckpoint(finished)).text();
    const read = await exportTrainingCheckpoint(finished);
    const known = await importTrainingCheckpoint(text);
    expect(known).toMatchObject({ config_sha256: read.config_sha256, source_job_id: finished, source_status: "completed" });
    expect(known.weight_restore_plan?.source_job_id).toBe(finished);
    // The digests cover the spelling of the numbers, and a document that was read writes 1.0 as 1.
    expect(text).toMatch(/"max_grad_norm":\s*1\.0\b/);
    expect(JSON.stringify(read)).toContain('"max_grad_norm":1,');
    await expect(importTrainingCheckpoint(read)).rejects.toMatchObject({ status: 422 });
  });

  it("gives its weights only for the settings that were asked for, where the request names them", async () => {
    const { job_id: running } = await startTraining({ ...form, epochs: 1_000_000 });
    try {
      // The service takes weights once the process of the run works, which its first epoch shows.
      await new Promise<void>((resolve, reject) => {
        const events = connectStudioTrainingEventSource(running, {
          onEpoch: () => { events.close(); resolve(); },
          onDisconnected: () => { reject(new Error("The events of the run were lost.")); },
          onError: (message) => { reject(new Error(message)); }, onTerminal: (status) => { reject(new Error(status)); },
        });
      });
      const { materialization } = await restoreTrainingWeights(finished);
      const settingsOfRun = materialization.config_sha256, others = "0".repeat(64);

      expect((await restoreTrainingWeights(finished, settingsOfRun)).materialization.config_sha256).toBe(settingsOfRun);
      expect(await attachTrainingWeightsLive(running, finished, settingsOfRun)).toMatchObject({ source_job_id: finished, target_job_id: running });
      const started = await attachTrainingWeights(finished, form, settingsOfRun);
      expect(started).toMatchObject({ mode: "warm_start", source_job_id: finished });
      await jobReaches(() => fetchTrainingStatus(started.job_id), "completed");

      const listed = (await fetchTrainingJobs()).length;
      for (const request of [
        () => restoreTrainingWeights(finished, others),
        () => attachTrainingWeights(finished, form, others),
        () => attachTrainingWeightsLive(running, finished, others),
      ]) await expect(request()).rejects.toThrow(/config/i);
      // Nor was a run started from them.
      expect(await fetchTrainingJobs()).toHaveLength(listed);
    } finally { await stopTraining(running); }
  });
});

it("scans the behaviour of the catalogue under the names the catalogue lists", async () => {
  const scan = await fetchModelScan();
  expect(scan.schema_version).toBe("studio.model-scan.v1");
  const listed = new Set((await fetchModels()).map(({ name }) => name));
  expect(scan.models.length).toBeGreaterThan(0);
  expect(scan.models.filter(({ name }) => !listed.has(name))).toEqual([]);
});
