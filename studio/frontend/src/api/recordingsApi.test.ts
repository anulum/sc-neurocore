// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — recording upload and download wire contracts
// @vitest-environment happy-dom

import { createHash } from "node:crypto";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { setStudioAuthToken } from "./http";
import {
  cancelRecording, discardRecording, downloadRecording, loadRecordingCatalogue,
  recordingStatus, stageRecording, submitRecording, type RecordingCatalogue, type RecordingJob,
} from "./recordingsApi";

const limits: RecordingCatalogue = {
  codecs: [], max_bytes: 5, chunk_bytes: 2,
  spike_log_available: false,
  nwb_available: false,
  aedat2_available: false,
  aedat31_available: false,
  tabular_dvs_available: false,
  aedat4_available: false,
  nmnist_available: false,
  prophesee_raw_available: false,
  prophesee_hdf5_available: false,
  dataset_attachment_available: false,
  dataset_export_available: false,
};
const sourceFile = new File(["hello"], "trace.npy");
const digest = createHash("sha256").update("hello").digest("hex");
const source = { kind: "npy", size: 5, sha256: digest } as const;
const transport = vi.fn<typeof fetch>();
let signal: AbortSignal;

/** The storage acknowledgement for an upload, optionally sealed. */
function ack(offset: number, sealed = false, upload_id = "u1"): Response {
  return Response.json({ upload_id, offset, sealed });
}

beforeEach(() => {
  signal = new AbortController().signal;
  transport.mockReset();
  vi.stubGlobal("fetch", transport);
  setStudioAuthToken("recording-test-token");
});

afterEach(() => {
  setStudioAuthToken(null);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("sends the digest of the selected bytes and advances only on acknowledged chunks", async () => {
  transport.mockResolvedValueOnce(Response.json(limits)).mockResolvedValueOnce(ack(0))
    .mockResolvedValueOnce(ack(2)).mockResolvedValueOnce(ack(4)).mockResolvedValueOnce(ack(5))
    .mockResolvedValueOnce(ack(5, true));
  const catalogue = await loadRecordingCatalogue(signal);
  const progress = vi.fn();
  expect(await stageRecording(sourceFile, "npy", catalogue, signal, progress)).toEqual({ upload_id: "u1", source });
  expect(transport.mock.calls.map(([url, init]) => [url, init?.method ?? "GET"])).toEqual([
    ["/api/recordings/catalogue", "GET"], ["/api/recordings/uploads", "POST"],
    ["/api/recordings/uploads/u1?offset=0", "PUT"], ["/api/recordings/uploads/u1?offset=2", "PUT"],
    ["/api/recordings/uploads/u1?offset=4", "PUT"], ["/api/recordings/uploads/u1/seal", "POST"],
  ]);
  for (const [, init] of transport.mock.calls) {
    expect(init?.signal).toBe(signal);
    expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer recording-test-token");
  }
  const declaration = transport.mock.calls[1]?.[1];
  expect(new Headers(declaration?.headers).get("Content-Type")).toBe("application/json");
  if (typeof declaration?.body !== "string") throw new Error("Expected a JSON source declaration");
  expect(JSON.parse(declaration.body)).toEqual(source);
  const chunks = transport.mock.calls.slice(2, 5).map(async ([, init]) => {
    const chunk = init?.body;
    if (!(chunk instanceof Blob)) throw new Error("Expected a recording chunk");
    return chunk.text();
  });
  expect(await Promise.all(chunks)).toEqual(["he", "ll", "o"]);
  expect(progress.mock.calls).toEqual([[2], [4], [5]]);
});

it.each(["", "excess"])("refuses an input of length %s outside the catalogue limits", async data => {
  await expect(stageRecording(new File([data], "trace.npy"), "npy", limits, signal, vi.fn()))
    .rejects.toThrow("Recording size exceeds");
  expect(transport).not.toHaveBeenCalled();
});

it("honours cancellation before storage receives an upload", async () => {
  await expect(stageRecording(sourceFile, "npy", limits, AbortSignal.abort(), vi.fn())).rejects.toThrow();
  expect(transport).not.toHaveBeenCalled();
});

it.each([
  ["chunk identity", [ack(2, false, "wrong")], "acknowledge", []],
  ["chunk offset", [ack(1)], "acknowledge", []],
  ["refused seal", [ack(2), ack(4), ack(5), ack(5)], "verify", [2, 4, 5]],
  ["short seal", [ack(2), ack(4), ack(5), ack(4, true)], "verify", [2, 4, 5]],
  ["seal identity", [ack(2), ack(4), ack(5), ack(5, true, "wrong")], "verify", [2, 4, 5]],
] as const)("discards the opened upload on an invalid %s", async (_, replies, error, acknowledged) => {
  transport.mockResolvedValueOnce(ack(0));
  for (const reply of replies) transport.mockResolvedValueOnce(reply);
  transport.mockRejectedValueOnce(new Error("offline during cleanup"));
  const progress = vi.fn();
  await expect(stageRecording(sourceFile, "npy", limits, signal, progress)).rejects.toThrow(error);
  expect(progress.mock.calls.flat()).toEqual(acknowledged);
  expect(transport).toHaveBeenLastCalledWith("/api/recordings/uploads/u1",
    { method: "DELETE", headers: { Authorization: "Bearer recording-test-token" } });
});

it("carries job options and fresh idempotency keys through submission, status and cancellation", async () => {
  const job = { job_id: "job-2", status: "pending", result: null, error: null };
  transport.mockImplementation(async () => Response.json(job));
  for (let attempt = 0; attempt < 2; attempt++) {
    expect(await submitRecording("encode", { upload_id: "u1", source }, { frame_rows: 42 }, signal)).toEqual(job);
  }
  const keys = transport.mock.calls.map(([url, init]) => {
    expect([url, init?.method, init?.signal]).toEqual(["/api/recordings/jobs", "POST", signal]);
    if (typeof init?.body !== "string") throw new Error("Expected a JSON job request");
    expect(JSON.parse(init.body)).toEqual({ action: "encode", upload_id: "u1", source, frame_rows: 42 });
    const headers = new Headers(init.headers);
    expect(headers.get("Authorization")).toBe("Bearer recording-test-token");
    expect(headers.get("Content-Type")).toBe("application/json");
    return headers.get("Idempotency-Key");
  });
  expect(keys[0]).toMatch(/^[0-9a-f-]{36}$/);
  expect(keys[1]).toMatch(/^[0-9a-f-]{36}$/);
  expect(keys[0]).not.toBe(keys[1]);
  expect(await recordingStatus("job-2", signal)).toEqual(job);
  expect(await cancelRecording("job-2")).toEqual(job);
  await discardRecording("u1");
  expect(transport.mock.calls.slice(2)).toEqual([
    ["/api/recordings/jobs/job-2", { headers: { Authorization: "Bearer recording-test-token" }, signal }],
    ["/api/recordings/jobs/job-2/cancel", { headers: { Authorization: "Bearer recording-test-token" }, method: "POST" }],
    ["/api/recordings/uploads/u1", { headers: { Authorization: "Bearer recording-test-token" }, method: "DELETE" }],
  ]);
});

const completed: RecordingJob = {
  job_id: "job-2", status: "completed", error: null,
  result: { rows: 5, channels: 1, sample_rate_hz: null, source_bytes: 5, artifact_bytes: 5, artifact_sha256: digest },
};

it.each([
  ["attachment; filename=trace.npz", "recording.npz"],
  ["attachment; filename=trace.sc-codec", "recording.sc-codec"],
  [null, "recording.sc-codec"],
])("downloads the returned bytes and releases the object URL for %s", async (disposition, expectedName) => {
  vi.useFakeTimers();
  try {
    const headers = new Headers({ "X-Studio-Artifact-SHA256": digest });
    if (disposition !== null) headers.set("Content-Disposition", disposition);
    transport.mockResolvedValue(new Response("hello", { headers }));
    const create = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:recording");
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      expect([this.download, this.href]).toEqual([expectedName, "blob:recording"]);
    });
    await downloadRecording(completed);
    expect(transport).toHaveBeenCalledWith("/api/recordings/jobs/job-2/artifact",
      { headers: { Authorization: "Bearer recording-test-token" } });
    expect(click).toHaveBeenCalledOnce();
    const downloaded = create.mock.calls[0]?.[0];
    if (!(downloaded instanceof Blob)) throw new Error("Expected a downloadable blob");
    expect(await downloaded.text()).toBe("hello");
    await vi.runAllTimersAsync();
    expect(revoke).toHaveBeenCalledWith("blob:recording");
  } finally {
    vi.useRealTimers();
  }
});

it.each([
  ["server refusal", completed, () => Response.json({ detail: "Artifact expired" }, { status: 410 }), "Artifact expired"],
  ["digest header mismatch", completed, () => new Response("hello"), "does not match"],
  ["short body", completed, () => new Response("hi", { headers: { "X-Studio-Artifact-SHA256": digest } }), "incomplete"],
] as const)("refuses to initiate a download on %s", async (_, job, reply, error) => {
  const click = vi.spyOn(HTMLAnchorElement.prototype, "click");
  transport.mockResolvedValue(reply());
  await expect(downloadRecording(job)).rejects.toThrow(error);
  expect(click).not.toHaveBeenCalled();
});

it("refuses a missing receipt before fetching an artifact", async () => {
  const click = vi.spyOn(HTMLAnchorElement.prototype, "click");
  await expect(downloadRecording({ ...completed, result: null })).rejects.toThrow(
    "The recording job has no downloadable artefact.",
  );
  expect(transport).not.toHaveBeenCalled();
  expect(click).not.toHaveBeenCalled();
});
