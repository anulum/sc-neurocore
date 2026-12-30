// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Portable checkpoint import through a mounted monitor and FastAPI
// @vitest-environment happy-dom

import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { importTrainingCheckpoint } from "../src/api/client";
import { startCandidateTestServer } from "../src/candidateTestServer";
import TrainingMonitor from "../src/components/TrainingMonitor";
import { useStudioStore } from "../src/stores/studio";
import { parseTrainingCheckpointPayload } from "../src/trainingCheckpoint";
import { trainingCheckpointExportPlan } from "../src/trainingExports";
import { hostTime } from "../src/hostTime";

/**
 * Create a portable document with the real producer and its digest algorithm.
 *
 * @returns A checkpoint whose integral float must survive transport.
 */
function portableDocument(): string {
  const repo = resolve(import.meta.dirname, "../../..");
  return execFileSync(process.env.SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON ?? "python", ["-c", [
    "import json",
    "from sc_neurocore.studio.platform.training_checkpoint import build_training_checkpoint",
    "doc = build_training_checkpoint(job_id='sj_portable', status='completed', config={'epochs':3,'max_grad_norm':0.0})",
    "print(json.dumps(doc.to_public_dict()))",
  ].join("\n")], {
    encoding: "utf8", timeout: hostTime(120_000), cwd: repo,
    env: { ...process.env, PYTHONPATH: `${repo}/src:${repo}/bridge:${repo}`, PYTHONDONTWRITEBYTECODE: "1" },
  });
}

it("restores a portable training file without adopting stale evidence or delayed imports", async () => {
  const text = portableDocument();
  const blob = new Blob([text], { type: "application/json" });
  const plan = trainingCheckpointExportPlan({ blob, job_id: "sj_portable" });
  expect(plan.export.filename).toBe("training_checkpoint_sj_portable.json");
  expect(await plan.export.blob.text()).toBe(text);
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const previous = settings.interceptor;
  const get = useStudioStore.getState;
  const initial = get();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  let release!: () => void;
  const hold = new Promise<void>(resolve => { release = resolve; });
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    useStudioStore.setState({
      trainingJobId: "sj_previous", trainingStatus: "completed", trainingObservedConfig: initial.trainingConfig,
      trainingWeightAttach: { mode: "exact_resume", source_job_id: "sj_base", job_id: "sj_previous",
        status: "running", architecture_fingerprint: "a".repeat(64) },
    });
    act(() => { root.render(<TrainingMonitor />); });
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    const input = host.querySelector<HTMLInputElement>('input[aria-label="Import training checkpoint file"]');
    const open = host.querySelector<HTMLButtonElement>('[title="Import training checkpoint"]');
    const save = host.querySelector<HTMLButtonElement>('[title="Export training checkpoint"]');
    if (!input || !open || !save) throw new Error("Missing checkpoint controls");
    expect(save.disabled).toBe(false);
    expect(host.textContent).toContain("exact resume");
    await act(async () => {
      save.click();
      await expect.poll(() => get().error).not.toBeNull();
    });
    const exportError = get().error;
    expect(exportError).toMatch(/\S/);
    expect(get().trainingCheckpointNotice).toBeNull();
    expect(get().trainingJobId).toBe("sj_previous");
    let opened = false;
    input.addEventListener("click", () => { opened = true; });
    open.click();
    expect(opened).toBe(true);
    input.dispatchEvent(new Event("change", { bubbles: true }));
    expect(get().trainingJobId).toBe("sj_previous");
    const transfer = new DataTransfer();
    transfer.items.add(new File([plan.export.blob], plan.export.filename, { type: "application/json" }));
    await act(async () => {
      input.files = transfer.files;
      input.dispatchEvent(new Event("change", { bubbles: true }));
      await expect.poll(() => get().trainingStatus).toBe("checkpoint:completed");
    });
    expect(get().trainingConfig).toMatchObject({ epochs: 3, max_grad_norm: 0 });
    expect(get().trainingJobId).toBe("sj_portable");
    // Importing a different checkpoint does not make the earlier download succeed.
    expect(get()).toMatchObject({ error: exportError, trainingCheckpointNotice: null });
    expect(save.disabled).toBe(true);
    expect(host.textContent).not.toContain("exact resume");
    expect(host.textContent).not.toContain("sj_previous");
    // The parsed object has lost 0.0, so it must fail the server digest check.
    await expect(importTrainingCheckpoint(parseTrainingCheckpointPayload(text))).rejects.toThrow();
    const restored = get().trainingConfig;
    await act(async () => {
      await get().importTrainingCheckpointText(text.replace('"epochs": 3', '"epochs": 8'));
    });
    expect(get().trainingCheckpointNotice).toContain("Studio could not validate this checkpoint.");
    expect(get().error).toBe(exportError);
    expect(get().trainingConfig).toBe(restored);
    let delivered = false;
    settings.interceptor = {
      afterAsyncResponse: async ({ request, response }) => {
        if (request.url.endsWith("/training/checkpoint/import") && response.ok) {
          delivered = true;
          await hold;
        }
      },
    };
    await act(async () => {
      const delayed = get().importTrainingCheckpointText(text);
      await expect.poll(() => delivered).toBe(true);
      const lateRead = get().importTrainingCheckpointText(hold.then(() => text));
      const lateError = get().importTrainingCheckpointText(hold.then(() => { throw new Error("old read"); }));
      await get().importTrainingCheckpointText(Promise.reject(new Error("latest read failed")));
      release();
      await Promise.all([delayed, lateRead, lateError]);
    });
    expect(get()).toMatchObject({ error: exportError, trainingCheckpointNotice: "latest read failed" });
    expect(get().trainingConfig).toBe(restored);
  } finally {
    release();
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    settings.interceptor = previous;
    settings.requestHeaders = headers;
    host.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
});
