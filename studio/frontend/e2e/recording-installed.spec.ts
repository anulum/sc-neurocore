// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Lossless recording exchange between two installed Studio browsers

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";

import { chromium, expect, test, type Page, type Response } from "@playwright/test";
import { hostTime } from "../src/hostTime";

const samples = 1025;
const channels = 16;
const rate = 8000;
const frame = 256;
const jobs = "/api/recordings/jobs";
const uploads = "/api/recordings/uploads";

/** A job and the file that this browser actually submitted. */
interface Submission {
  upload: string;
  job: string;
  source: string;
}

/** A download must be attributable to the job that accepted this particular upload. */
interface Receipt extends Submission {
  result: { artifact_sha256: string; artifact_bytes: number };
}

/**
 * Place events either side of a frame boundary, leave an entire frame silent
 * and put two simultaneous events in the last one-sample frame.
 *
 * @returns The expected sample-major bytes independent of any Studio codec.
 */
function originalRaster(): Buffer {
  const raster = Buffer.alloc(samples * channels);
  for (const [sample, channel] of [
    [0, 0], [0, 15], [1, 5], [17, 2], [254, 8], [255, 2], [255, 15],
    [256, 2], [256, 3], [257, 0], [511, 12], [768, 7], [1023, 8], [1024, 0], [1024, 15],
  ] as const) raster[sample * channels + channel] = 1;
  return raster;
}

/**
 * Use NumPy only for the two public array formats, outside the Studio process.
 *
 * @param python - Interpreter checked against both wheels at startup.
 * @param code - Array reader or writer to run in isolated mode.
 * @param input - Bytes sent directly to the interpreter.
 * @returns The binary output, without a text encoding step.
 */
function numpy(python: string, code: string, input: Buffer): Buffer {
  const setup = "import io, sys, numpy as np\nsource = sys.stdin.buffer.read()\n";
  return execFileSync(python, ["-I", "-c", setup + code], { input, timeout: hostTime(120_000) });
}

/**
 * Start a new browser process with no existing uploads, settings or cookies.
 *
 * @param url - Workbench served by the installed launcher.
 * @param visit - Actions on the recording page during this visit.
 * @returns The evidence that survives closing this browser.
 */
async function inNewBrowser<T>(url: string, visit: (page: Page) => Promise<T>): Promise<T> {
  const browser = await chromium.launch({ executablePath: process.env.SC_NEUROCORE_STUDIO_BROWSER_EXECUTABLE });
  try {
    const page = await browser.newPage({ locale: "en-US", viewport: { width: 1560, height: 1050 } });
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(url);
    await page.getByRole("button", { name: "Skip tour", exact: true }).click();
    await page.getByRole("button", { name: "Recordings", exact: true }).click();
    await expect(page.getByLabel("Recording file", { exact: true })).toBeEnabled();
    await expect(page.getByRole("region", { name: "Recording result" })).toHaveCount(0);
    const observation = await visit(page);
    expect(errors).toEqual([]);
    return observation;
  } finally {
    await browser.close();
  }
}

/**
 * Follow the UI's own requests from the upload declaration to the last job poll.
 *
 * @param page - Page with a recording selected.
 * @param action - Operation chosen through the visible controls.
 * @param input - Exact bytes supplied to the file picker.
 * @param refusal - Error the service should explain to the user, if any.
 * @returns The linked upload, job and terminal service response.
 */
async function submit(
  page: Page, action: "encode" | "export", input: Buffer, refusal?: string,
): Promise<Submission & { terminal: Response }> {
  const encoding = action === "encode";
  const name = encoding ? "Compress" : "Export decoded arrays";
  const source = {
    kind: encoding ? "npy" : "sc-codec",
    size: input.length,
    sha256: createHash("sha256").update(input).digest("hex"),
  };
  const replies: Response[] = [];
  const observe = (reply: Response) => {
    if (reply.url().includes("/api/recordings/")) replies.push(reply);
  };
  page.on("response", observe);
  try {
    await page.getByRole("button", { name, exact: true }).click();
    if (refusal === undefined) {
      await expect(page.getByRole("status").filter({ hasText: "Recording verified." })).toBeVisible();
    } else {
      const alert = page.getByRole("alert").filter({ hasText: refusal });
      await expect(alert).toBeVisible();
      await expect(alert).toHaveText(refusal);
    }
  } finally {
    page.off("response", observe);
  }
  const opened = replies.find(reply => reply.url().endsWith(uploads));
  assert(opened);
  expect(opened.status()).toBe(201);
  expect(opened.request().postDataJSON()).toEqual(source);
  const { upload_id: upload } = await opened.json() as { upload_id: string };
  expect(upload).toMatch(/^[0-9a-f]{48}$/u);
  const sealed = replies.find(reply => reply.url().endsWith(uploads + "/" + upload + "/seal"));
  assert(sealed);
  expect(sealed.status()).toBe(200);
  expect(await sealed.json()).toMatchObject({ upload_id: upload, offset: input.length, sealed: true });
  const submitted = replies.find(reply => reply.url().endsWith(jobs));
  assert(submitted);
  expect(submitted.status()).toBe(202);
  const options = encoding
    ? { codec: "aer", variant: "lossless", backend: "rust", sample_rate_hz: rate, frame_rows: frame }
    : {};
  expect(submitted.request().postDataJSON()).toEqual({ action, upload_id: upload, source, ...options });
  const { job_id: job } = await submitted.json() as { job_id: string };
  expect(job).toMatch(/^sj_[0-9a-f]{16}$/u);
  const terminal = replies.filter(reply => reply.url().endsWith(jobs + "/" + job)).at(-1) ?? submitted;
  expect(terminal.status()).toBe(terminal === submitted ? 202 : 200);
  return { upload, job, source: source.sha256, terminal };
}

/**
 * Match a successful service result with the sample clock shown in the browser.
 *
 * @param page - Browser with the source file selected.
 * @param action - Requested operation.
 * @param input - Original or compressed bytes.
 * @returns The receipt for the download offered by the interface.
 */
async function complete(page: Page, action: "encode" | "export", input: Buffer): Promise<Receipt> {
  const { upload, job, source, terminal } = await submit(page, action, input);
  const completed = await terminal.json() as { result: Receipt["result"] };
  expect(completed).toMatchObject({
    job_id: job, status: "completed",
    result: {
      action, verified: true, codec: "aer", variant: "lossless", source_bytes: input.length,
      rows: samples, channels, sample_rate_hz: rate, frames: 5,
      ...(action === "encode" ? { encode_backend: "rust", decode_backend: "rust" } : {}),
    },
  });
  const receipt = page.getByRole("region", { name: "Recording result" });
  await expect(receipt).toContainText("1,025 × 16 channels");
  await expect(receipt).toContainText("8000 Hz");
  await expect(receipt).toContainText(/Verified frames\s*5/u);
  return { upload, job, source, result: completed.result };
}

/**
 * Check the file selected by the browser against the service and its job receipt.
 *
 * @param page - Browser displaying the completed result.
 * @param receipt - Upload and worker result for this visit.
 * @param filename - Public name of the expected download.
 * @returns The bytes saved by the browser before its temporary folder closes.
 */
async function download(page: Page, receipt: Receipt, filename: string): Promise<Buffer> {
  const endpoint = jobs + "/" + receipt.job + "/artifact";
  const [file, response] = await Promise.all([
    page.waitForEvent("download"),
    page.waitForResponse(reply => reply.url().endsWith(endpoint)),
    page.getByRole("button", { name: "Download verified recording", exact: true }).click(),
  ]);
  expect(response.status()).toBe(200);
  expect(file.suggestedFilename()).toBe(filename);
  const bytes = await readFile(await file.path());
  const digest = createHash("sha256").update(bytes).digest("hex");
  expect(receipt.result.artifact_sha256).toBe(digest);
  expect(receipt.result.artifact_bytes).toBe(bytes.length);
  expect(await response.headerValue("x-studio-artifact-sha256")).toBe(digest);
  expect(await response.headerValue("content-length")).toBe(String(bytes.length));
  return bytes;
}

/**
 * A damaged copy must not leave the last successful export on offer.
 *
 * @param page - The second browser, still showing the decoded result.
 * @param packet - Bytes of the verified recording.
 * @returns Identity of the rejected submission, separate from either download.
 */
async function refuseDamagedCopy(page: Page, packet: Buffer): Promise<Submission> {
  const damaged = Buffer.from(packet);
  const last = damaged.length - 1;
  damaged.writeUInt8(damaged.readUInt8(last) ^ 1, last);
  await page.getByLabel("Recording file", { exact: true }).setInputFiles({
    name: "recording.sc-codec", mimeType: "application/octet-stream", buffer: damaged,
  });
  const downloadButton = page.getByRole("button", { name: "Download verified recording", exact: true });
  await expect(downloadButton).toHaveCount(0);
  const error = "The codec file is damaged or was changed: its checksum does not match its content.";
  const { terminal, ...rejected } = await submit(page, "export", damaged, error);
  expect(await terminal.json()).toMatchObject({
    job_id: rejected.job, status: "failed", error, result: null, artifacts: [],
  });
  await expect(page.getByRole("region", { name: "Recording result" })).toHaveCount(0);
  await expect(downloadButton).toHaveCount(0);
  return rejected;
}

test("a saved recording carries every event and its sample clock into a new browser",
  { tag: "@installed-journey:recording-roundtrip" }, async ({ baseURL, browserName }, testInfo) => {
    expect(browserName).toBe("chromium");
    const python = process.env.SC_NEUROCORE_STUDIO_INSTALLED_PYTHON;
    assert(python && baseURL);
    const expected = originalRaster();
    const npy = numpy(python, [
      "out = io.BytesIO()",
      `np.save(out, np.frombuffer(source, dtype=np.int8).reshape(${samples}, ${channels}), allow_pickle=False)`,
      "sys.stdout.buffer.write(out.getvalue())",
    ].join("\n"), expected);
    const first = await inNewBrowser(baseURL, async page => {
      await page.getByLabel("Recording file", { exact: true }).setInputFiles({
        name: "events.npy", mimeType: "application/octet-stream", buffer: npy,
      });
      await page.getByRole("checkbox", { name: "Binary spike raster" }).check();
      await page.getByRole("combobox", { name: /^Family/u }).selectOption("aer");
      await page.getByRole("combobox", { name: /^Backend/u }).selectOption("rust");
      await page.getByRole("textbox", { name: "Sample rate (Hz)" }).fill(String(rate));
      await page.getByRole("textbox", { name: "Samples per frame" }).fill(String(frame));
      const receipt = await complete(page, "encode", npy);
      return { receipt, packet: await download(page, receipt, "recording.sc-codec") };
    });
    const second = await inNewBrowser(baseURL, async page => {
      await page.getByLabel("Recording file", { exact: true }).setInputFiles({
        name: "recording.sc-codec", mimeType: "application/octet-stream", buffer: first.packet,
      });
      await expect(page.getByRole("textbox", { name: "Sample rate (Hz)" })).toHaveCount(0);
      const receipt = await complete(page, "export", first.packet);
      expect(receipt.source).toBe(first.receipt.result.artifact_sha256);
      const npz = await download(page, receipt, "recording.npz");
      const rejected = await refuseDamagedCopy(page, first.packet);
      return { receipt, npz, rejected };
    });
    const attempts = [first.receipt, second.receipt, second.rejected];
    expect(new Set(attempts.map(item => item.upload)).size).toBe(3);
    expect(new Set(attempts.map(item => item.job)).size).toBe(3);
    expect(second.rejected.source).not.toBe(second.receipt.source);
    const decoded = numpy(python, [
      "with np.load(io.BytesIO(source), allow_pickle=False) as archive:",
      "    assert archive.files == ['raster'], archive.files",
      "    data = archive['raster']",
      `    assert data.shape == (${samples}, ${channels}), data.shape`,
      "    assert data.dtype == np.int8, data.dtype",
      "    sys.stdout.buffer.write(data.tobytes(order='C'))",
    ].join("\n"), second.npz);
    expect(decoded).toEqual(expected);
    await testInfo.attach("recording-roundtrip", {
      contentType: "application/json",
      body: JSON.stringify({
        rows: samples, channels, sample_rate_hz: rate, frame_rows: frame,
        checked_values: decoded.length, events: decoded.reduce((sum, value) => sum + value, 0),
        raster_sha256: createHash("sha256").update(decoded).digest("hex"),
        encode_job: first.receipt.job, export_job: second.receipt.job,
        refused_job: second.rejected.job, damaged_sha256: second.rejected.source,
        input_sha256: first.receipt.source, recording_sha256: second.receipt.source,
        export_sha256: second.receipt.result.artifact_sha256,
      }),
    });
  });
