// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — recording upload and download wire contracts

// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { createHash, randomUUID } from "node:crypto";
import { createServer } from "node:http";
import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { loginStudioBrowserUser } from "./adminApi";
import { authHeaders, setStudioAuthToken } from "./http";
import {
  cancelRecording, discardRecording, downloadRecording, loadRecordingCatalogue, recordingStatus, stageRecording, submitRecording,
  type RecordingCatalogue, type RecordingJob, type SampleRecordingResult,
} from "./recordingsApi";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const { requestHeaders, interceptor } = settings;
const navigation = dom.happyDOM.settings.navigation;
const follows = { ...navigation };
const UPLOADS = "/api/recordings/uploads", JOBS = "/api/recordings/jobs";
let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;
let catalogue: RecordingCatalogue;
/** The sessions of the person who records and of somebody else. */
let own = "", foreign = "";
let signal: AbortSignal;

/** What left for the service and what the client reported meanwhile, in one order. */
const course: string[] = [];
/** Who sent each request that left, under which key, and its JSON. */
const sent: { line: string; bearer: string | null; key: string | null; body: unknown }[] = [];
/** Holds a request back before it leaves. */
let departure: ((line: string) => Promise<void>) | null = null;
/** The files that were saved, each read while its address was live. */
const saved: { name: string; bytes: Promise<ArrayBuffer> }[] = [];
const watch = (event: Event) => {
  const anchor = event.target;
  if (!(anchor instanceof HTMLAnchorElement) || anchor.download === "") return;
  const payload = resolveObjectURL(anchor.href);
  if (payload === undefined) throw new Error("The saved file has no content.");
  saved.push({ name: anchor.download, bytes: payload.arrayBuffer() });
};

/** Samples as a NumPy file of 16-bit integers: the format's own magic, version, header and little-endian data. */
function numpy(rows: number, channels: number, sample: (index: number) => number): File {
  const written = `{'descr': '<i2', 'fortran_order': False, 'shape': (${String(rows)}, ${String(channels)}), }`;
  const header = `${written.padEnd(117)}\n`;
  const data = new Int16Array(rows * channels).map((_, index) => sample(index));
  return new File([Uint8Array.of(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, header.length, 0), header, data], "source.npy");
}

/** Two channels of two samples each, 136 bytes. */
const file = numpy(2, 2, (index) => [0, 5, 1, -2][index] ?? 0);
const digest = async (bytes: Blob) => createHash("sha256").update(Buffer.from(await bytes.arrayBuffer())).digest("hex");
/** The uploads of a case, given back after it: the service keeps only a few of one person. */
const uploads: string[] = [];
/** Upload a file whole, as the service's own limits have it. */
async function stage(chosen = file, kind: "npy" | "sc-codec" = "npy"): ReturnType<typeof stageRecording> {
  const staged = await stageRecording(chosen, kind, catalogue, signal, () => undefined);
  uploads.push(staged.upload_id);
  return staged;
}
/** What the service says of an upload, asked past the client. */
const seal = async (upload: string) => (await fetch(`${UPLOADS}/${upload}/seal`, { method: "POST", headers: authHeaders() })).status;

/** Wait for a job, and read what the service recorded of it. */
async function ended(job: RecordingJob, status = "completed"): Promise<RecordingJob> {
  await jobReaches(() => recordingStatus(job.job_id, signal), status);
  return recordingStatus(job.job_id, signal);
}

/** The receipt of a job that left samples. */
function receipt(job: RecordingJob): SampleRecordingResult {
  if (job.result === null || !("rows" in job.result)) throw new Error("The service has no receipt of samples.");
  return job.result;
}

beforeAll(async () => {
  const password = randomUUID();
  server = await startCandidateTestServer(password);
  stopServer = server.stop;
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", watch, true);
  foreign = (await loginStudioBrowserUser("bob", password)).access_token;
  own = (await loginStudioBrowserUser("alice", password)).access_token;
  settings.interceptor = {
    // The request is read as it leaves; nothing in it is changed.
    beforeAsyncRequest: async ({ request }) => {
      const { pathname, search } = new URL(request.url), line = `${request.method} ${pathname}${search}`;
      await departure?.(line);
      // This DOM asks here first, and only then drops a request that was cancelled before it left.
      if (request.signal.aborted) return;
      course.push(line);
      const { headers } = request, body: unknown = headers.get("content-type") === "application/json" ? await request.clone().json() : undefined;
      sent.push({ line, bearer: headers.get("authorization"), key: headers.get("idempotency-key"), body });
    },
  };
}, 120_000);

beforeEach(async () => {
  signal = new AbortController().signal;
  dom.happyDOM.setURL(server.origin);
  setStudioAuthToken(own);
  catalogue = await loadRecordingCatalogue(signal);
  course.length = sent.length = saved.length = 0;
});

afterEach(async () => {
  departure = null;
  setStudioAuthToken(own);
  for (const upload of uploads.splice(0)) await discardRecording(upload);
});

afterAll(async () => {
  setStudioAuthToken(null);
  document.removeEventListener("click", watch, true);
  Object.assign(navigation, follows);
  settings.requestHeaders = requestHeaders;
  settings.interceptor = interceptor;
  await stopServer?.();
}, 60_000);

describe("a recording", () => {
  it("goes out in chunks, each after the last one was acknowledged, and is sealed under the digest of its bytes", async () => {
    // As large as the limit allows, in chunks smaller than those the service would take.
    const limits = { ...catalogue, max_bytes: file.size, chunk_bytes: 60 };
    const { upload_id: upload, source } = await stageRecording(file, "npy", limits, signal, (bytes) => { course.push(`acknowledged ${String(bytes)}`); });
    expect(source).toEqual({ kind: "npy", size: 136, sha256: await digest(file) });
    expect(upload).toMatch(/^[0-9a-f]{48}$/);
    expect(course).toEqual([
      `POST ${UPLOADS}`, `PUT ${UPLOADS}/${upload}?offset=0`, "acknowledged 60", `PUT ${UPLOADS}/${upload}?offset=60`, "acknowledged 120",
      `PUT ${UPLOADS}/${upload}?offset=120`, "acknowledged 136", `POST ${UPLOADS}/${upload}/seal`,
    ]);
    expect(sent[0]?.body).toEqual(source);
    expect(new Set(sent.map(({ bearer }) => bearer))).toEqual(new Set([`Bearer ${own}`]));

    // Given back, it is gone from the service.
    expect(await seal(upload)).toBe(200);
    await discardRecording(upload);
    expect(await seal(upload)).toBe(404);
  }, 60_000);

  it.each([["without a byte", 0, 0], ["one byte larger than the limit", 136, 135]])("%s is refused before anything leaves", async (_, size, limit) => {
    await expect(stageRecording(new File([file.slice(0, size)], "source.npy"), "npy", { ...catalogue, max_bytes: limit }, signal, () => undefined))
      .rejects.toThrow("Recording size exceeds the upload limit.");
    expect(course).toEqual([]);
  });

  it("cancelled before its upload began is not even offered to the service", async () => {
    const offered: string[] = [];
    departure = async (line) => { offered.push(line); await Promise.resolve(); };
    await expect(stageRecording(file, "npy", catalogue, AbortSignal.abort(), () => undefined)).rejects.toThrow(/abort/i);
    expect(offered).toEqual([]);
  });

  it("cancelled as its upload is about to be opened never leaves either", async () => {
    const reader = new AbortController();
    departure = async (line) => { if (line === `POST ${UPLOADS}`) reader.abort(); await Promise.resolve(); };
    await expect(stageRecording(file, "npy", catalogue, reader.signal, () => undefined)).rejects.toThrow(/abort/i);
    expect(course).toEqual([]);
  });

  it.each([["between two chunks", 60, 1], ["before the seal", 136, 3]])("cancelled %s goes no further, and the service gets its upload back", async (_, at, chunks) => {
    const reader = new AbortController();
    await expect(stageRecording(file, "npy", { ...catalogue, chunk_bytes: 60 }, reader.signal, (bytes) => { if (bytes === at) reader.abort(); }))
      .rejects.toThrow(/abort/i);
    await expect.poll(() => course.filter((line) => line.startsWith("DELETE"))).toHaveLength(1);
    expect(course).toHaveLength(1 + chunks + 1);
    expect(course.filter((line) => line.startsWith("PUT"))).toHaveLength(chunks);
    const upload = course.at(-1)?.split("/").at(-1) ?? "";
    await expect.poll(() => seal(upload)).toBe(404);
  }, 60_000);

  it("whose upload the service lost on the way fails with the reason of the service", async () => {
    departure = async (line) => {
      if (!line.endsWith("offset=60")) return;
      departure = null;
      await discardRecording(/uploads\/([0-9a-f]+)/.exec(line)?.[1] ?? "");
    };
    const acknowledged: number[] = [];
    await expect(stageRecording(file, "npy", { ...catalogue, chunk_bytes: 60 }, signal, (bytes) => { acknowledged.push(bytes); }))
      .rejects.toThrow("Recording or upload not found.");
    expect(acknowledged).toEqual([60]);
  }, 60_000);
});

/**
 * The service acknowledges exactly what it stored, so it never sends the replies below, and it always names the file it sends.
 * They come from a small HTTP service of another make. The nearest real cases are the upload the service lost, above,
 * and the receipt that belongs to another file, below.
 */
describe("a service of another make", () => {
  /** Serve prepared replies, one after another, as long as the work takes; a missing one breaks the connection. */
  async function withReplies(replies: { body: unknown; headers?: Record<string, string> }[], work: () => Promise<void>): Promise<void> {
    const other = createServer((request, response) => {
      request.resume();
      const reply = replies.shift();
      if (reply === undefined) { request.socket.destroy(); return; }
      response.writeHead(200, { "content-type": "application/json", ...reply.headers });
      response.end(typeof reply.body === "string" ? reply.body : JSON.stringify(reply.body));
    });
    await new Promise<void>((resolve) => { other.listen(0, "127.0.0.1", resolve); });
    try {
      const address = other.address();
      if (address === null || typeof address === "string") throw new Error("No port was given out.");
      dom.happyDOM.setURL(`http://127.0.0.1:${String(address.port)}`);
      await work();
    } finally {
      dom.happyDOM.setURL(server.origin);
      await new Promise((resolve) => { other.close(resolve); other.closeAllConnections(); });
    }
  }
  const ack = (offset: number, sealed = false, upload_id = "u1") => ({ body: { upload_id, offset, sealed } });
  const chunks = [ack(0), ack(60), ack(120), ack(136)];

  it.each([
    ["a chunk of another upload", [ack(0), ack(60, false, "u2")], "The server did not acknowledge the recording chunk.", []],
    ["a chunk it did not receive whole", [ack(0), ack(59)], "The server did not acknowledge the recording chunk.", []],
    ["the end without a seal", [...chunks, ack(136)], "The server did not verify the complete source.", [60, 120, 136]],
    ["the seal of fewer bytes", [...chunks, ack(120, true)], "The server did not verify the complete source.", [60, 120, 136]],
    ["the seal of another upload", [...chunks, ack(136, true, "u2")], "The server did not verify the complete source.", [60, 120, 136]],
  ])("that acknowledges %s is not believed, and is asked to release the upload, whether it can or not", async (_, replies, error, reported) => {
    const acknowledged: number[] = [], asked = replies.length;
    await withReplies([...replies], async () => {
      await expect(stageRecording(file, "npy", { ...catalogue, chunk_bytes: 60 }, signal, (bytes) => { acknowledged.push(bytes); })).rejects.toThrow(error);
      expect(acknowledged).toEqual(reported);
      // Nothing answers the release: its connection breaks, which the client leaves to the service's own expiry.
      await expect.poll(() => course).toHaveLength(asked + 1);
      expect(course.at(-1)).toBe(`DELETE ${UPLOADS}/u1`);
      expect(sent.at(-1)?.bearer).toBe(`Bearer ${own}`);
      await expect(discardRecording("u1")).resolves.toBeUndefined();
    });
  }, 60_000);

  it("that does not name the file it sends has it saved as a compressed recording", async () => {
    const sha256 = createHash("sha256").update("hello").digest("hex");
    const result = { rows: 5, channels: 1, sample_rate_hz: null, source_bytes: 5, artifact_bytes: 5, artifact_sha256: sha256 };
    await withReplies([{ body: "hello", headers: { "x-studio-artifact-sha256": sha256 } }], async () => {
      await downloadRecording({ job_id: "sj_0000000000000000", status: "completed", error: null, result });
    });
    expect(saved.map(({ name }) => name)).toEqual(["recording.sc-codec"]);
    expect(Buffer.from(await saved[0]?.bytes ?? new ArrayBuffer(0)).toString()).toBe("hello");
  });
});

describe("a job", () => {
  it("is a new one each time it is submitted, carries its options, and belongs to the person who submitted it", async () => {
    const staged = await stage();
    course.length = sent.length = 0;
    const options = { codec: "lossless_stream", variant: "lossless", backend: "python", sample_rate_hz: 250, frame_rows: 1 };
    const first = await submitRecording("encode", staged, options, signal), second = await submitRecording("encode", staged, options, signal);
    expect(second.job_id).not.toBe(first.job_id);
    expect(sent.map(({ line, body }) => [line, body])).toEqual([1, 2].map(() => [`POST ${JOBS}`, { action: "encode", ...staged, ...options }]));
    const keys = sent.map(({ key }) => key);
    const uuid: unknown = expect.stringMatching(/^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/);
    expect(keys).toEqual([uuid, uuid]);
    expect(keys[1]).not.toBe(keys[0]);
    for (const job of [first, second]) {
      expect(await ended(job)).toMatchObject({ job_id: job.job_id, error: null, result: { sample_rate_hz: 250, frames: 2, encode_backend: "python" } });
    }
    setStudioAuthToken(foreign);
    await expect(recordingStatus(first.job_id, signal)).rejects.toThrow("Recording job not found.");
    await expect(cancelRecording(first.job_id)).rejects.toThrow("Recording job not found.");
  }, 120_000);

  it("that is cancelled ends without a result, and has nothing to save", async () => {
    const staged = await stage(numpy(1_000_000, 8, (index) => (index * 7919) % 30_011));
    const job = await submitRecording("encode", staged, { codec: "lossless_stream", variant: "lossless", backend: "python" }, signal);
    expect((await cancelRecording(job.job_id)).job_id).toBe(job.job_id);
    const cancelled = await ended(job, "cancelled");
    expect(cancelled.result).toBeNull();
    course.length = 0;
    await expect(downloadRecording(cancelled)).rejects.toThrow("The recording job has no downloadable artefact.");
    expect([course, saved]).toEqual([[], []]);
  }, 120_000);

  it("asked about by a reader who has left asks nothing of the service", async () => {
    const left = AbortSignal.abort(), staged = { upload_id: "a".repeat(48), source: { kind: "npy", size: 136, sha256: "a".repeat(64) } } as const;
    await expect(loadRecordingCatalogue(left)).rejects.toThrow(/abort/i);
    await expect(submitRecording("inspect", staged, {}, left)).rejects.toThrow(/abort/i);
    await expect(recordingStatus("sj_0000000000000000", left)).rejects.toThrow(/abort/i);
    expect(course).toEqual([]);
  });
});

describe("the file of a job", () => {
  it("is saved as the service made it, under the name of its kind, and only when it is the one of the receipt", async () => {
    const encoded = await ended(await submitRecording("encode", await stage(), { codec: "lossless_stream", variant: "lossless", backend: "python" }, signal));
    await downloadRecording(encoded);
    const packet = new File([await saved[0]?.bytes ?? ""], "saved.sc-codec");
    expect(saved.map(({ name }) => name)).toEqual(["recording.sc-codec"]);
    expect([packet.size, await digest(packet)]).toEqual([receipt(encoded).artifact_bytes, receipt(encoded).artifact_sha256]);

    const back = await stage(packet, "sc-codec");
    const decoded = await ended(await submitRecording("export", back, {}, signal));
    await downloadRecording(decoded);
    expect(saved.map(({ name }) => name)).toEqual(["recording.sc-codec", "recording.npz"]);
    expect(await digest(new Blob([await saved[1]?.bytes ?? ""]))).toBe(receipt(decoded).artifact_sha256);
    expect(course.at(-1)).toBe(`GET ${JOBS}/${decoded.job_id}/artifact`);
    expect(sent.at(-1)?.bearer).toBe(`Bearer ${own}`);

    // The receipt of the one job does not vouch for the file of the other, nor for a file of another size.
    await expect(downloadRecording({ ...encoded, result: decoded.result })).rejects.toThrow("The download does not match the verified recording receipt.");
    const longer = { ...receipt(encoded), artifact_bytes: packet.size + 1 };
    await expect(downloadRecording({ ...encoded, result: longer })).rejects.toThrow("The download is incomplete.");
    setStudioAuthToken(foreign);
    await expect(downloadRecording(encoded)).rejects.toThrow("Recording or upload not found.");
    expect(saved).toHaveLength(2);
  }, 120_000);

  it("is not asked for when the job left none", async () => {
    const inspected = await ended(await submitRecording("inspect", await stage(), {}, signal));
    expect(receipt(inspected)).toMatchObject({ rows: 2, channels: 2 });
    course.length = 0;
    await expect(downloadRecording(inspected)).rejects.toThrow("The recording job has no downloadable artefact.");
    expect([course, saved]).toEqual([[], []]);
  }, 60_000);
});
