// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — recordings read, compressed and cancelled on the running service

// @vitest-environment happy-dom

import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { resolveObjectURL } from "node:buffer";
import { rm } from "node:fs/promises";
import { createServer } from "node:http";
import { join } from "node:path";
import { promisify } from "node:util";
import type { Window } from "happy-dom";
import { StrictMode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { loginStudioBrowserUser } from "../api/adminApi";
import { authHeaders, setStudioAuthToken } from "../api/http";
import { loadRecordingCatalogue, recordingStatus, type RecordingCatalogue, type RecordingJob } from "../api/recordingsApi";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import RecordingsPanel from "./RecordingsPanel";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const { requestHeaders: headers, interceptor } = settings;
const navigation = dom.happyDOM.settings.navigation;
const follows = { ...navigation };
let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;
let catalogue: RecordingCatalogue;
/** The sessions of the person at the page and of somebody else. */
let own = "", foreign = "";
let host: HTMLElement;
let root: Root | null;

/** What the page asked of the service, in order. */
const requests: string[] = [];
/** The requests whose answer is kept from the page: told once it has arrived, let through once released. */
const holds: { line: RegExp; arrived: boolean; gate: Promise<void> }[] = [];
/** Lets every kept answer through; also after a case that failed before it did. */
const releases: (() => void)[] = [];
/** The page's last request for the list of formats and codecs. */
let listed: { signal: { aborted: boolean } } | null = null;
/** Told when the page gives back an upload, in the moment the request leaves. */
let givenBack: (() => void) | null = null;
/** The files the page saved, each read while its address was live. */
const saved: { name: string; bytes: Promise<ArrayBuffer> }[] = [];
const watch = (event: Event) => {
  const anchor = event.target;
  if (!(anchor instanceof HTMLAnchorElement) || anchor.download === "") return;
  const payload = resolveObjectURL(anchor.href);
  if (payload === undefined) throw new Error("The saved file has no content.");
  saved.push({ name: anchor.download, bytes: payload.arrayBuffer() });
};

const UPLOADS = "/api/recordings/uploads", JOBS = "/api/recordings/jobs";
const OPEN = new RegExp(`^POST ${UPLOADS}$`), CHUNK = new RegExp(`^PUT ${UPLOADS}/`), SEAL = new RegExp(`^POST ${UPLOADS}/[^/]+/seal$`);
const RELEASE = new RegExp(`^DELETE ${UPLOADS}/[0-9a-f]{48}$`), SUBMIT = new RegExp(`^POST ${JOBS}$`), CANCEL = new RegExp(`^POST ${JOBS}/[^/]+/cancel$`), POLL = new RegExp(`^GET ${JOBS}/[^/]+$`);
const asked = (line: RegExp) => requests.filter((request) => line.test(request)).length;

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
  setStudioAuthToken(own);
  catalogue = await loadRecordingCatalogue(new AbortController().signal);
  const line = (request: { method: string; url: string }) => `${request.method} ${new URL(request.url).pathname}`;
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      requests.push(line(request));
      if (line(request) === "GET /api/recordings/catalogue") listed = request;
      if (RELEASE.test(line(request))) givenBack?.();
    },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      const at = holds.findIndex((hold) => hold.line.test(line(request)));
      const [hold] = at < 0 ? [] : holds.splice(at, 1);
      if (hold === undefined) return;
      hold.arrived = true;
      await hold.gate;
    },
  };
});

beforeEach(() => {
  requests.length = 0;
  saved.length = 0;
  setStudioAuthToken(own);
  dom.happyDOM.setURL(server.origin);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  givenBack = null;
  holds.length = 0;
  for (const release of releases.splice(0)) release();
  root?.unmount();
  // The service keeps only a few uploads of one person. Those the page still had when the case ended are given back.
  const left = new Set(requests.map((line) => /uploads\/([0-9a-f]{48})/.exec(line)?.[1]).filter((id) => id !== undefined));
  await dom.happyDOM.abort();
  setStudioAuthToken(own);
  for (const upload of left) await fetch(`${UPLOADS}/${upload}`, { method: "DELETE", headers: authHeaders() });
  host.remove();
});

afterAll(async () => {
  setStudioAuthToken(null);
  document.removeEventListener("click", watch, true);
  Object.assign(navigation, follows);
  settings.requestHeaders = headers;
  settings.interceptor = interceptor;
  await stopServer?.();
});

/** Wait until the page shows something; the page runs by itself, as it does for a reader. */
async function shows(seen: () => boolean): Promise<void> {
  await expect.poll(seen, { interval: 10 }).toBe(true);
}

/** Open the panel, and wait until the service has said which formats and codecs it has. */
async function open(): Promise<void> {
  root?.render(<RecordingsPanel />);
  await shows(() => host.querySelector("fieldset")?.disabled === false);
}

/** Keep the next answer to a request from the page until it is released. */
function holdAnswer(line: RegExp): { answered: () => Promise<void>; release: () => void } {
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  const hold = { line, arrived: false, gate };
  holds.push(hold);
  return { answered: () => shows(() => hold.arrived), release };
}

/** The text of the page's status line. */
const status = () => host.querySelector("[role=status]")?.textContent ?? "";
/** The errors the page tells. */
const alerts = () => [...host.querySelectorAll("[role=alert]")].map((alert) => alert.textContent);
/** The receipt of the finished job. */
const receipt = () => host.querySelector('[aria-label="Recording result"]');

/** The button with a name, if the page has it. */
const find = (name: string) => [...host.querySelectorAll("button")].find((candidate) => candidate.textContent === name);

/** The button with a name. */
function button(name: string): HTMLButtonElement {
  const found = find(name);
  if (found === undefined) throw new Error(`The page has no button ${name}.`);
  return found;
}

/** Whether a reader can press the button: neither it nor the group around it is off. */
const usable = (name: string) => !button(name).disabled && button(name).closest("fieldset")?.disabled !== true;

/** Press a button as the reader does. */
function press(name: string): void {
  expect(usable(name)).toBe(true);
  button(name).click();
}

/** The field with a label, if the page has it. */
function field(label: string): HTMLInputElement | HTMLSelectElement | null {
  const row = [...host.querySelectorAll("label")].find((candidate) => candidate.textContent.trimStart().startsWith(label));
  const input = row?.querySelector("input,select");
  return input instanceof HTMLInputElement || input instanceof HTMLSelectElement ? input : null;
}

/** The choices of a list on the page. */
function choices(label: string): string[] {
  const list = field(label);
  if (!(list instanceof HTMLSelectElement)) throw new Error(`The page has no list ${label}.`);
  return [...list.options].map((option) => option.value);
}

/** Enter a value or choose it from a list as the reader does. */
async function enter(label: string, value: string): Promise<void> {
  const input = field(label);
  if (input === null) throw new Error(`The page has no field ${label}.`);
  const list = input instanceof HTMLSelectElement;
  // The page's own setter remembers the value; the reader's typing goes past it.
  Object.getOwnPropertyDescriptor(list ? HTMLSelectElement.prototype : HTMLInputElement.prototype, "value")?.set?.call(input, value);
  input.dispatchEvent(new Event(list ? "change" : "input", { bubbles: true }));
  await shows(() => field(label)?.value === value);
}

/** Choose a file as the reader does, or none. */
async function pick(file: File | null): Promise<void> {
  const input = field("Recording file");
  if (!(input instanceof HTMLInputElement)) throw new Error("The page takes no file.");
  const transfer = new DataTransfer();
  if (file !== null) transfer.items.add(file);
  input.files = transfer.files;
  input.dispatchEvent(new Event("change", { bubbles: true }));
  await new Promise((resolve) => { setTimeout(resolve, 0); });
}

/** Turn the choice of a binary spike raster over. */
async function toggleRaster(): Promise<void> {
  const box = field("Binary spike raster");
  if (!(box instanceof HTMLInputElement)) throw new Error("The page does not ask for a raster.");
  const before = box.checked;
  box.click();
  await shows(() => box.checked !== before);
}

/** The names of the installed codecs that take one of these kinds of samples. */
const families = (...kinds: string[]) => catalogue.codecs.filter((codec) => kinds.includes(codec.input_kind)).map((codec) => codec.name);

/** Write samples as a NumPy file, 16-bit integers unless told: the format's own magic, version, header and little-endian data. */
function numpy(name: string, rows: number, channels: number, sample: (index: number) => number, type: "<i2" | "<f8" = "<i2"): File {
  const written = `{'descr': '${type}', 'fortran_order': False, 'shape': (${String(rows)}, ${String(channels)}), }`;
  const header = `${written.padEnd(117)}\n`;
  const values = type === "<i2" ? new Int16Array(rows * channels) : new Float64Array(rows * channels);
  const data = values.map((_, index) => sample(index));
  return new File([Uint8Array.of(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, header.length, 0), header, data], name);
}

/** Two channels of two samples each. */
const source = () => numpy("source.npy", 2, 2, (index) => [0, 5, 1, -2][index] ?? 0);
/** A recording the Python codec works on long enough to be cancelled; without that it would be compressed in the end. */
const long = () => numpy("long.npy", 1_000_000, 8, (index) => (index * 7919) % 30_011);

/** Compress the chosen file with the slowest of the codecs that lose nothing. */
async function compressSlowly(): Promise<void> {
  await enter("Backend", "python");
  press("Compress");
}

/** The record of the job the page submitted last, as the service has it. */
async function record(): Promise<RecordingJob> {
  const polled = requests.map((line) => /jobs\/(sj_[0-9a-f]+)/.exec(line)?.[1]).filter((id) => id !== undefined).at(-1);
  if (polled === undefined) throw new Error("The page asked for no job.");
  return recordingStatus(polled, new AbortController().signal);
}

/**
 * Call the state of a running job unknown, as a second machine does that starts on the same storage: it finds the job
 * at work and cannot see its supervisor, which works on.
 *
 * @param job - The job.
 */
async function loseSight(job: string): Promise<void> {
  await promisify(execFile)(process.env.SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON ?? "python", ["-c", [
    "import sys",
    "from pathlib import Path",
    "from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger",
    "StudioJobLedger(root=Path(sys.argv[1]), supervisor='another-machine:1:1').transition(sys.argv[2], 'unknown')",
  ].join("\n"), join(server.root, "jobs"), job], { env: { ...process.env, PYTHONPATH: join(import.meta.dirname, "../../../../src") } });
}

/** Whether the service still has the upload the page opened last. */
async function uploadIsGone(): Promise<boolean> {
  const upload = requests.map((line) => /uploads\/([0-9a-f]{48})/.exec(line)?.[1]).filter((id) => id !== undefined).at(-1);
  if (upload === undefined) throw new Error("The page opened no upload.");
  return (await fetch(`${UPLOADS}/${upload}/seal`, { method: "POST", headers: authHeaders() })).status === 404;
}

describe("a recording", () => {
  it("is offered the codecs that take its samples, and its receipt shows what the service measured", async () => {
    await open();
    expect(usable("Inspect")).toBe(false);
    await pick(source());
    expect(choices("Family")).toEqual(families("numeric_waveform"));
    await toggleRaster();
    expect(choices("Family")).toEqual(families("binary_raster"));
    await pick(source());
    await shows(() => choices("Family")[0] === families("numeric_waveform")[0]);
    press("Inspect");
    await shows(() => status() === "Recording inspected.");
    // Only the inspection tells that the samples are 16-bit integers, which more codecs take.
    expect(choices("Family")).toEqual(families("numeric_waveform", "int16_waveform"));
    expect(receipt()?.textContent).toContain("2 × 2 channels");
    expect(receipt()?.textContent).not.toMatch(/Verified frames|Sample rate|Output size|Encode|Decode|Preview/);

    await enter("Family", "spike_events");
    await enter("Variant", "sample");
    const lossy = catalogue.codecs.find((codec) => codec.name === "spike_events")?.variants.find((variant) => variant.name === "sample");
    expect(lossy?.notes).not.toEqual([]);
    expect(host.textContent).toContain("Fidelity: lossy");
    expect([...host.querySelectorAll("li")].map((note) => note.textContent)).toEqual(lossy?.notes);
    await enter("Family", "lossless_stream");
    expect(host.querySelector("li")).toBeNull();
    await enter("Backend", "python");
    await enter("Sample rate", "250");
    await enter("Samples per frame", "1");
    press("Compress");
    // The receipt of the inspection goes when the next run starts.
    await shows(() => find("Cancel") !== undefined);
    expect(receipt()).toBeNull();
    await shows(() => status() === "Recording verified.");
    const { result } = await record();
    if (result === null || !("rows" in result)) throw new Error("The service has no receipt.");
    expect(result).toMatchObject({ codec: "lossless_stream", variant: "lossless", sample_rate_hz: 250, frames: 2 });
    // Compressing says nothing of the kind of the samples, so what the inspection told still holds.
    expect(choices("Family")).toEqual(families("numeric_waveform", "int16_waveform"));
    expect([...(receipt()?.querySelectorAll("dt,dd") ?? [])].map((part) => part.textContent)).toEqual([
      "Samples", "2 × 2 channels", "Sample rate", "250 Hz", "Input size", "136 bytes",
      "Output size", `${String(result.artifact_bytes)} bytes`, "Verified frames", "2",
      "Encode", `${result.encode_seconds?.toFixed(3) ?? ""} s (python)`, "Decode", `${result.decode_seconds?.toFixed(3) ?? ""} s (python)`,
    ]);
    expect([...(receipt()?.querySelectorAll("td") ?? [])].map((cell) => cell.textContent)).toEqual(["0", "5", "1", "-2"]);

    press("Download verified recording");
    await shows(() => saved.length === 1);
    const packet = await saved[0]?.bytes;
    if (packet === undefined) throw new Error("Nothing was saved.");
    expect(saved[0]?.name).toBe("recording.sc-codec");
    expect(packet.byteLength).toBe(result.artifact_bytes);

    // The service loses the file: the page tells it, and the next choice clears what belonged to the last one.
    await rm(join(server.root, "jobs", (await record()).job_id), { recursive: true });
    press("Download verified recording");
    await shows(() => alerts().length > 0);
    expect(alerts()).toEqual(["Recording storage is unavailable."]);
    expect(saved).toHaveLength(1);
    await pick(null);
    await shows(() => receipt() === null);
    expect(field("Format")?.value).toBe("npy");
    expect(alerts()).toEqual([]);
    expect(status()).toBe("");
    expect(usable("Inspect")).toBe(false);
    // What the inspection told of the last file says nothing about the same choice made again.
    await pick(source());
    expect(choices("Family")).toEqual(families("numeric_waveform"));
    expect(field("Sample rate")?.value).toBe("");

    // The saved file is a recording again: the same samples come back from it.
    await pick(new File([packet], "saved.sc-codec"));
    await shows(() => find("Verify") !== undefined);
    expect(field("Samples per frame")).toBeNull();
    expect(field("Sample rate (Hz)")).toBeNull();
    press("Verify");
    await shows(() => status() === "Recording verified.");
    expect([...(receipt()?.querySelectorAll("td") ?? [])].map((cell) => cell.textContent)).toEqual(["0", "5", "1", "-2"]);
    expect(find("Download verified recording")).toBeUndefined();
    press("Export decoded arrays");
    await shows(() => find("Download verified recording") !== undefined);
    expect(status()).toBe("Recording verified.");
    press("Download verified recording");
    await shows(() => saved.length === 2);
    expect(saved[1]?.name).toBe("recording.npz");
  });

  it("is compressed by the chosen variant, not by the first of its codec", async () => {
    await open();
    await pick(source());
    await enter("Family", "waveform");
    expect(choices("Variant").indexOf("lossless")).toBeGreaterThan(0);
    await enter("Variant", "lossless");
    press("Compress");
    await shows(() => status() === "Recording verified.");
    expect((await record()).result).toMatchObject({ codec: "waveform", variant: "lossless" });
    // Only an inspection widens the choice of codecs.
    expect(choices("Family")).toEqual(families("numeric_waveform"));
  });

  it("of broken numbers is offered no codec for integers, also after its inspection", async () => {
    await open();
    await pick(numpy("voltage.npy", 2, 2, (index) => index / 4, "<f8"));
    press("Inspect");
    await shows(() => status() === "Recording inspected.");
    expect(choices("Family")).toEqual(families("numeric_waveform"));
  });

  it("without a known shape needs one, and keeps only the choices of its own format", async () => {
    await open();
    for (const name of ["legacy.bin", "legacy.rle"]) {
      await pick(new File([Uint8Array.of(8, 0, 0, 0, 0, 1, 1, 2, 0, 3, 1, 2)], name));
      expect(field("Format")?.value).toBe("");
      expect(usable("Inspect")).toBe(false);
    }
    await enter("Format", "legacy-rle");
    expect(choices("Family")).toEqual(families("binary_raster"));
    expect(field("Binary spike raster")).toBeNull();
    // Another format is another recording: what was entered for the last one goes.
    await enter("Samples", "4");
    await enter("Format", "csv");
    expect(field("Samples")?.value).toBe("");
    await enter("Format", "legacy-rle");
    for (const [rows, channels, enough] of [["9007199254740992", "1", false], ["1e", "1", false], ["4", "0", false], ["", "2", false], ["4e0", "2", true]] as const) {
      await enter("Samples", rows);
      await enter("Channels", channels);
      await shows(() => usable("Inspect") === enough);
      expect(usable("Compress")).toBe(enough);
    }
    // An entry that is no number above zero is named beside its field, and nothing is sent with it or without it.
    const sent = requests.length;
    for (const [label, off] of [["Sample rate (Hz)", ["Inspect", "Compress"]], ["Samples per frame", ["Compress"]]] as const) {
      for (const entry of ["0", "-1", "2.5", "8e"]) {
        await enter(label, entry);
        await shows(() => alerts().length === 1);
        expect(alerts()).toEqual([`${label}: enter a whole number above zero, or leave the field empty.`]);
        const refused = field(label);
        expect(refused?.getAttribute("aria-invalid")).toBe("true");
        expect(document.getElementById(refused?.getAttribute("aria-describedby") ?? "")?.textContent).toBe(alerts()[0]);
        expect(["Inspect", "Compress"].filter((name) => !usable(name))).toEqual(off);
      }
      await enter(label, "");
      await shows(() => alerts().length === 0);
      expect(field(label)?.hasAttribute("aria-describedby")).toBe(false);
      expect(usable("Inspect") && usable("Compress")).toBe(true);
    }
    expect(requests).toHaveLength(sent);
    // An empty field leaves the choice to the service; a number counts in every spelling.
    press("Compress");
    await shows(() => status() === "Recording verified.");
    const free = await record();
    await enter("Sample rate (Hz)", "8e3");
    await enter("Samples per frame", "2.0");
    press("Compress");
    await shows(() => status() !== "Recording verified.");
    await shows(() => status() === "Recording verified.");
    expect((await record()).job_id).not.toBe(free.job_id);
    expect((await record()).result).toMatchObject({ rows: 4, sample_rate_hz: 8000, frames: 2 });
    await enter("Sample rate (Hz)", "");
    await enter("Samples per frame", "");
    press("Compress");
    await shows(() => status() !== "Recording verified.");
    await shows(() => status() === "Recording verified.");
    expect((await record()).result).toMatchObject({ codec: choices("Family")[0], rows: 4, channels: 2, sample_rate_hz: null, frames: 1 });
    expect([...(receipt()?.querySelectorAll("td") ?? [])].map((cell) => cell.textContent)).toEqual(["0", "1", "1", "0", "0", "0", "1", "1"]);

    await pick(new File(["sample,channel\n"], "events.csv"));
    await shows(() => field("Format")?.value === "csv");
    expect([field("Samples")?.value, field("Channels")?.value, field("Sample rate")?.value]).toEqual(["", "", ""]);
    await pick(new File(["RIFF"], "voice.WAV"));
    await shows(() => field("Format")?.value === "wav");
    expect(choices("Family")).toEqual(families("numeric_waveform", "int16_waveform"));
    expect(field("Sample rate (Hz)")).toBeNull();
  });

  it.each([
    ["csv", "sample,channel\n0,0\n4,1\n", "The events of the CSV must be sorted, unique and inside the given rows and channels."],
    ["legacy-rle", Uint8Array.of(8, 0, 0, 0, 1, 7), "The legacy RLE recording is damaged: its runs do not fill its raster."],
  ] as const)("checks only the header of %s until compression reads the recording", async (format, data, reason) => {
    await open();
    await pick(new File([data], format === "csv" ? "events.csv" : "legacy.rle"));
    await enter("Format", format);
    await enter("Samples", "4");
    await enter("Channels", "2");
    press("Inspect");
    await shows(() => status() !== "" && receipt() !== null);
    expect(status()).toBe("Header checked. Choose Compress to check every event or run.");
    press("Compress");
    await shows(() => alerts().length > 0);
    expect(alerts()).toEqual([reason]);
    expect(await record()).toMatchObject({ status: "failed", result: null });
    expect(receipt()).toBeNull();
    expect(status()).toBe("");
  });

  it.each([
    ["slog", "Spike Log inspection", "log.slog"], ["nwb", "NWB Units processing", "units.nwb"],
    ["aedat2", "AEDAT 2.0 recording processing", "camera.aedat2"], ["aedat31", "AEDAT 3.1 recording processing", "camera.aedat31"],
    ["tabular_dvs", "DVS event table processing", "events.npz"], ["aedat4", "AEDAT 4.0 DVS events processing", "camera.aedat4"],
    ["prophesee_raw", "Prophesee RAW recording processing", "camera.raw"], ["prophesee_hdf5", "Prophesee HDF5 recording processing", "camera.h5"],
  ] as const)("of a kind this installation has no reader for is refused before it is uploaded: %s", async (kind, what, name) => {
    // The readers belong to a bridge that this service has not installed; it says so itself.
    expect(catalogue[kind === "slog" ? "spike_log_available" : `${kind}_available` as const]).toBe(false);
    await open();
    const chooser = field("Recording file"), formats = field("Format");
    if (!(chooser instanceof HTMLInputElement) || !(formats instanceof HTMLSelectElement)) throw new Error("The page takes no recording.");
    expect(chooser.accept.split(",")).not.toContain(name.slice(name.lastIndexOf(".")));
    expect([...formats.options].find(({ value }) => value === kind)?.disabled).toBe(true);
    // A browser can still be told to show every file.
    await pick(new File(["data"], name));
    await shows(() => field("Format")?.value === kind);
    expect(alerts()).toEqual([`${what} is unavailable in this Studio installation.`]);
    expect(usable("Inspect")).toBe(false);
    button("Inspect").click();
    await dom.happyDOM.waitUntilComplete();
    expect(asked(OPEN)).toBe(0);
  });

  it("the service cannot read is refused with the reason the service gives, and is given back", async () => {
    await open();
    await pick(new File(["data"], "notes.npy"));
    press("Inspect");
    await shows(() => alerts().length > 0);
    const refused = await record();
    expect(refused).toMatchObject({ status: "failed", result: null });
    expect(refused.error).toMatch(/\S/);
    expect(alerts()).toEqual([refused.error]);
    expect(status()).toBe("");
    await expect.poll(uploadIsGone, { interval: 50 }).toBe(true);
  });

  it("whose upload the service gave up before the job was submitted is refused, and the page says it", async () => {
    await open();
    await pick(source());
    const sealed = holdAnswer(SEAL);
    press("Inspect");
    await sealed.answered();
    const upload = /uploads\/([0-9a-f]{48})/.exec(requests.at(-1) ?? "")?.[1] ?? "";
    // The service gives up an upload nobody used in time; asked for it, it does the same at once.
    expect((await fetch(`${UPLOADS}/${upload}`, { method: "DELETE", headers: authHeaders() })).status).toBe(204);
    requests.length = 0;
    sealed.release();
    await shows(() => alerts().length > 0);
    expect(alerts()).toEqual(["Recording or upload not found."]);
    expect(status()).toBe("");
    expect(asked(SUBMIT)).toBe(1);
    expect(asked(RELEASE)).toBe(1);
    // Asked again, the page forgets the refusal and reads the file.
    press("Inspect");
    await shows(() => alerts().length === 0);
    await shows(() => status() === "Recording inspected.");
  });
});

describe("the list of formats and codecs", () => {
  it("that cannot be had is told, and nothing can be chosen", async () => {
    const gone = createServer();
    await new Promise<void>((resolve) => { gone.listen(0, "127.0.0.1", resolve); });
    const address = gone.address();
    if (address === null || typeof address === "string") throw new Error("No port was given out.");
    await new Promise((resolve) => { gone.close(resolve); });
    dom.happyDOM.setURL(`http://127.0.0.1:${String(address.port)}`);
    root?.render(<RecordingsPanel />);
    await shows(() => alerts().length > 0);
    expect(alerts()).toEqual([expect.stringMatching(/^(?!NetworkError: ).*ECONNREFUSED/)]);
    expect(host.querySelector("fieldset")?.disabled).toBe(true);
  });

  it("is asked for no longer once the reader has left", async () => {
    listed = null;
    root?.render(<RecordingsPanel />);
    await expect.poll(() => listed, { interval: 1 }).not.toBeNull();
    const asking = listed;
    root?.unmount();
    root = null;
    expect(asking).toMatchObject({ signal: { aborted: true } });
  });

  it("asked for twice by a page that starts twice leaves no error of the first request", async () => {
    root?.render(<StrictMode><RecordingsPanel /></StrictMode>);
    await shows(() => host.querySelector("fieldset")?.disabled === false);
    expect(requests).toEqual(["GET /api/recordings/catalogue", "GET /api/recordings/catalogue"]);
    expect(alerts()).toEqual([]);
  });
});

/*
 * The one stand-in of this file: a service of another make, which has a codec for rasters alone, names its
 * fidelity in two words and ends a job without a result. The service of this repository always has its Python
 * codecs for every kind of samples, names a fidelity in one word, and a job it completes has a result; the
 * form of its answers leaves room for all three, and without them nothing shows that the page stays usable.
 * The nearest real cases are the choice of codecs and the recording the service cannot read, above.
 */
describe("a service of another make", () => {
  it("without a codec for the samples offers no compression, and a job it ends without a result is told as failed", async () => {
    const upload = "a".repeat(48), file = source();
    const answers: Record<string, unknown> = {
      "GET /api/recordings/catalogue": { ...catalogue, codecs: [
        { name: "raster", input_kind: "binary_raster", variants: [{ name: "near", fidelity: "bounded_error", notes: [], backends: ["python"] }] },
      ] },
      [`POST ${UPLOADS}`]: { upload_id: upload, offset: 0, sealed: false },
      [`PUT ${UPLOADS}/${upload}`]: { upload_id: upload, offset: file.size, sealed: false },
      [`POST ${UPLOADS}/${upload}/seal`]: { upload_id: upload, offset: file.size, sealed: true },
      [`POST ${JOBS}`]: { job_id: "sj_0000000000000000", status: "completed", result: null, error: null },
      [`DELETE ${UPLOADS}/${upload}`]: {},
    };
    const other = createServer((request, response) => {
      request.resume();
      response.setHeader("content-type", "application/json");
      response.end(JSON.stringify(answers[`${request.method ?? ""} ${(request.url ?? "").split("?")[0] ?? ""}`]));
    });
    await new Promise<void>((resolve) => { other.listen(0, "127.0.0.1", resolve); });
    try {
      const address = other.address();
      if (address === null || typeof address === "string") throw new Error("No port was given out.");
      dom.happyDOM.setURL(`http://127.0.0.1:${String(address.port)}`);
      await open();
      await pick(file);
      expect(choices("Family")).toEqual([]);
      expect(choices("Variant")).toEqual([]);
      expect(choices("Backend")).toEqual([]);
      expect(usable("Compress")).toBe(false);
      expect(host.textContent).not.toContain("Fidelity");
      await toggleRaster();
      expect([choices("Family"), choices("Variant"), choices("Backend")]).toEqual([["raster"], ["near"], ["python"]]);
      expect(host.textContent).toContain("Fidelity: bounded error");
      expect(host.querySelector("ul")).toBeNull();
      expect(usable("Compress")).toBe(true);
      press("Inspect");
      await shows(() => alerts().length > 0);
      expect(alerts()).toEqual(["Recording job failed."]);
      expect(status()).toBe("");
      expect(receipt()).toBeNull();
      await expect.poll(() => asked(RELEASE), { interval: 20 }).toBe(1);
    } finally {
      dom.happyDOM.setURL(server.origin);
      await new Promise((resolve) => { other.close(resolve); other.closeAllConnections(); });
    }
  });
});

describe("cancelling", () => {
  it("during the upload ends it, and the service gets the upload back", async () => {
    await open();
    const file = numpy("two-chunks.npy", catalogue.chunk_bytes / 2, 1, (index) => index % 100);
    expect(file.size).toBeGreaterThan(catalogue.chunk_bytes);
    await pick(file);
    const first = holdAnswer(CHUNK), second = holdAnswer(CHUNK);
    const inspect = button("Inspect");
    inspect.click();
    inspect.click();
    await first.answered();
    expect(status()).toBe("Reading recording…");
    expect(usable("Inspect")).toBe(false);
    first.release();
    await second.answered();
    await shows(() => status() === `Uploaded ${catalogue.chunk_bytes.toLocaleString()} of ${file.size.toLocaleString()} bytes`);
    expect(asked(OPEN)).toBe(1);
    press("Cancel");
    second.release();
    await shows(() => status() === "Upload cancelled.");
    expect(alerts()).toEqual([]);
    expect(find("Cancel")).toBeUndefined();
    expect(usable("Inspect")).toBe(true);
    await expect.poll(uploadIsGone, { interval: 50 }).toBe(true);
    expect(asked(SUBMIT)).toBe(0);
    expect(asked(CANCEL)).toBe(0);
  });

  it("while the job is being submitted reaches the job as soon as it has a name", async () => {
    await open();
    await pick(long());
    const submitted = holdAnswer(SUBMIT);
    await compressSlowly();
    await submitted.answered();
    expect(status()).toBe("Submitting recording…");
    press("Cancel");
    expect(asked(CANCEL)).toBe(0);
    const polled = holdAnswer(POLL);
    submitted.release();
    await polled.answered();
    expect(status()).toBe("Cancelling recording…");
    polled.release();
    await shows(() => status() === "Recording job cancelled.");
    expect(asked(CANCEL)).toBe(1);
    expect(alerts()).toEqual([]);
    expect(await record()).toMatchObject({ status: "cancelled", result: null });
    await expect.poll(uploadIsGone, { interval: 50 }).toBe(true);
  });

  it("refused by the service is told while the job goes on, and works when asked again", async () => {
    await open();
    await pick(long());
    await compressSlowly();
    await shows(() => status() === "Waiting for a worker…");
    await shows(() => status() === "Processing recording…");
    // For this one request the page speaks for somebody else, whose job it is not.
    setStudioAuthToken(foreign);
    press("Cancel");
    setStudioAuthToken(own);
    await shows(() => alerts().length > 0);
    expect(alerts()).toEqual(["Recording job not found."]);
    expect(status()).toBe("Processing recording…");
    expect((await record()).status).toBe("running");
    const stopping = holdAnswer(POLL);
    await stopping.answered();
    press("Cancel");
    await expect.poll(async () => (await record()).status, { interval: 20 }).not.toBe("running");
    stopping.release();
    await shows(() => status() === "Recording job cancelled.");
    expect(asked(CANCEL)).toBe(2);
  });

  it("reaches a job that another machine has lost sight of, and that the page still follows", async () => {
    await open();
    await pick(long());
    await compressSlowly();
    await shows(() => status() === "Processing recording…");
    const { job_id: job } = await record();
    await loseSight(job);
    await shows(() => status() === "The recording job may still be running: the service cannot tell its state at the moment.");
    const before = asked(POLL);
    await shows(() => asked(POLL) > before);
    expect(alerts()).toEqual([]);
    press("Cancel");
    await shows(() => status() === "Recording job cancelled.");
    expect(await record()).toMatchObject({ job_id: job, status: "cancelled", result: null });
  });

  it("by leaving the page stops the job", async () => {
    await open();
    await pick(long());
    await compressSlowly();
    await shows(() => status() === "Processing recording…");
    root?.unmount();
    root = null;
    await expect.poll(async () => (await record()).status, { interval: 50 }).toBe("cancelled");
    await expect.poll(uploadIsGone, { interval: 50 }).toBe(true);
  });

  it("by leaving the page is refused in silence, and the finished job gives its upload back", async () => {
    await open();
    await pick(source());
    press("Inspect");
    await shows(() => status() === "Waiting for a worker…" || status() === "Processing recording…");
    setStudioAuthToken(foreign);
    root?.unmount();
    root = null;
    setStudioAuthToken(own);
    // A refusal nobody handles would fail this run.
    await expect.poll(async () => (await record()).status, { interval: 50 }).toBe("completed");
    await expect.poll(() => asked(RELEASE), { interval: 50 }).toBe(1);
    expect(asked(CANCEL)).toBe(1);
  });

  it("in the moment the job ends asks nothing of the service, and the result stays", async () => {
    await open();
    await pick(source());
    press("Inspect");
    await shows(() => find("Cancel") !== undefined);
    const cancel = button("Cancel");
    let pressed = false;
    // The page gives the upload back when the job has ended, and draws the end only afterwards.
    givenBack = () => { queueMicrotask(() => { pressed = cancel.isConnected; cancel.click(); }); };
    // Compared as a whole, so that a run that ends otherwise says what the page showed instead.
    await expect.poll(() => ({ status: status(), alerts: alerts(), receipt: receipt() !== null }), { interval: 10 })
      .toEqual({ status: "Recording inspected.", alerts: [], receipt: true });
    expect(pressed).toBe(true);
    expect(cancel.isConnected).toBe(false);
    expect(asked(CANCEL)).toBe(0);
  });
});
