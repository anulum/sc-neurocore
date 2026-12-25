// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — event recording controls and project binding
// @vitest-environment happy-dom

import { createHash } from "node:crypto";
import { once } from "node:events";
import { createServer, type ServerResponse } from "node:http";
import type { Window as BrowserWindow } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { setStudioAuthToken } from "../api/http";
import { downloadRecording, type RecordingCatalogue, type RecordingResult } from "../api/recordingsApi";
import { useStudioStore } from "../stores/studio";
import RecordingsPanel from "./RecordingsPanel";

const catalogue: RecordingCatalogue = {
  codecs: [], max_bytes: 64, chunk_bytes: 4,
  spike_log_available: true, nwb_available: true, aedat2_available: true, aedat31_available: true,
  tabular_dvs_available: true, aedat4_available: true, nmnist_available: true,
  prophesee_raw_available: true, prophesee_hdf5_available: true,
  dataset_attachment_available: true, dataset_export_available: true,
};
const recordings = "/api/recordings";
const project = { name: "Saved recording", projectId: "e".repeat(64), revision: 7, stateSha256: null };
const datasets = "/api/project/Saved%20recording/datasets";
const uploadId = "c".repeat(48);
const jobId = "sj_0123456789abcdef";
const data = "camera preview";
const digest = createHash("sha256").update(data).digest("hex");
const conversion = { digest: "sha256:" + digest };
const nmnistResult = {
  source_kind: "nmnist", source_bytes: data.length,
  nmnist: {
    sample_id: "Test/0/00004.bin", label: 0, timestamp_mode: "orchard-y240",
    spike_count: "5293", clock_markers: "0", ticks_per_second: "1000000",
  },
} satisfies RecordingResult;
const initialStore = useStudioStore.getState();
interface RequestLog {
  method: string;
  path: string;
  auth: string | undefined;
  body: Buffer;
}
let requests: RequestLog[];
let current: RecordingCatalogue;
let result: RecordingResult;
let offset: number;
let attachRefusal: boolean;
let server: ReturnType<typeof createServer>;
let root: Root;
let panel: HTMLDivElement;

/** Send the route's JSON reply over real loopback HTTP. */
function send(response: ServerResponse, body: unknown, status = 200): void {
  response.writeHead(status, { "Content-Type": "application/json" });
  response.end(JSON.stringify(body));
}

/** Respond to a browser recording session and keep its original request payloads. */
function route(request: RequestLog, response: ServerResponse): void {
  const path = request.path.split("?")[0];
  if (path === recordings + "/catalogue") {
    send(response, current);
  } else if (path === recordings + "/uploads") {
    offset = 0;
    send(response, { upload_id: uploadId, offset });
  } else if (path === recordings + "/uploads/" + uploadId && request.method === "PUT") {
    offset += request.body.length;
    send(response, { upload_id: uploadId, offset });
  } else if (path === recordings + "/uploads/" + uploadId + "/seal") {
    send(response, { upload_id: uploadId, offset, sealed: true });
  } else if (path === recordings + "/jobs") {
    send(response, { job_id: jobId, status: "completed", result, error: null }, 202);
  } else if (path === recordings + "/jobs/" + jobId + "/artifact") {
    response.writeHead(200, { "X-Studio-Artifact-SHA256": digest, "Content-Type": "application/octet-stream" });
    response.end(data);
  } else if (path === datasets && request.method === "POST") {
    if (attachRefusal) send(response, { detail: "The project is now at revision 8." }, 409);
    else send(response, {});
  } else if (path === datasets && request.method === "GET") {
    send(response, []);
  } else if (path === recordings + "/uploads/" + uploadId && request.method === "DELETE") {
    response.writeHead(204).end();
  } else {
    send(response, { detail: "Unexpected test request" }, 404);
  }
}

beforeEach(async () => {
  current = { ...catalogue };
  result = nmnistResult;
  offset = 0;
  attachRefusal = false;
  requests = [];
  useStudioStore.setState({ projectRevision: null });
  setStudioAuthToken("recording-test-actor");
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  server = createServer((request, response) => {
    const chunks: Buffer[] = [];
    request.on("data", (chunk: Buffer) => { chunks.push(chunk); });
    request.on("end", () => {
      const entry = {
        method: request.method ?? "",
        path: request.url ?? "",
        auth: request.headers.authorization,
        body: Buffer.concat(chunks),
      };
      requests.push(entry);
      route(entry, response);
    });
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("Expected a loopback address");
  (window as unknown as BrowserWindow).happyDOM.setURL("http://127.0.0.1:" + String(address.port));
  panel = document.createElement("div");
  document.body.append(panel);
  root = createRoot(panel);
});

afterEach(async () => {
  await act(async () => { root.unmount(); });
  panel.remove();
  useStudioStore.setState(initialStore, true);
  setStudioAuthToken(null);
  vi.unstubAllGlobals();
  await new Promise<void>((resolve, reject) => {
    server.close(error => { if (error) reject(error); else resolve(); });
    server.closeAllConnections();
  });
});

/** Wait for a response to update the mounted recording panel. */
async function settled(present: () => boolean): Promise<void> {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 10)); });
    if (present()) return;
  }
  expect(present()).toBe(true);
}

/** Mount the real rendered controls after the catalogue arrives. */
async function mount(): Promise<void> {
  await act(async () => { root.render(<RecordingsPanel />); });
  await settled(() => panel.querySelector("fieldset")?.disabled === false);
}

/** Select a recording from the file chooser. */
async function pick(name: string, format?: string): Promise<void> {
  const input = panel.querySelector("input[type='file']");
  if (!input) throw new Error("Expected a recording file chooser");
  Object.defineProperty(input, "files", { value: [new File([data], name)], configurable: true });
  await act(async () => { input.dispatchEvent(new Event("change", { bubbles: true })); });
  if (format !== undefined) {
    const choice = panel.querySelector("select");
    if (!choice) throw new Error("Expected a format selector");
    await act(async () => {
      choice.value = format;
      choice.dispatchEvent(new Event("change", { bubbles: true }));
    });
  }
}

/** Find an action from the text actually shown to the operator. */
function button(label: string): HTMLButtonElement {
  const found = [...panel.querySelectorAll("button")].find(item => item.textContent === label);
  if (!found) throw new Error("Expected recording action " + label);
  return found;
}

/** Read the requests that reached a particular Studio route. */
function sent(method: string, path: string): RequestLog[] {
  return requests.filter(item => item.method === method && item.path === path);
}

const previewCases: { file: string; receipt: RecordingResult; section: string; text: string }[] = [
  { file: "selected.nwb", section: "NWB Units result", text: "Reference time", receipt: {
    source_kind: "nwb", source_bytes: data.length,
    nwb: { spike_count: "40835", unit_count: "25", epoch: "2023-01-01T00:00:00Z",
      ticks_per_second: "1000000", other_members: ["/acquisition"], conversion },
  } },
  { file: "irregular.nwb", section: "NWB Units result", text: "No exact tick scale", receipt: {
    source_kind: "nwb", source_bytes: data.length,
    nwb: { spike_count: "2", ticks_per_second: null, clock_reason: "No exact tick scale", other_members: [] },
  } },
  { file: "selected.aedat4", section: "AEDAT 4.0 result", text: "Retained in original", receipt: {
    source_kind: "aedat4", source_bytes: data.length,
    aedat4: { spike_count: "2", ticks_per_second: "1000000", compression: "LZ4", conversion,
      streams: [{ stream_id: "0", kind: "DVS", records: "2", selected: true },
        { stream_id: "1", kind: "IMU", records: "1", selected: false }] },
  } },
  { file: "uncompressed.aedat4", section: "AEDAT 4.0 result", text: "NONE", receipt: {
    source_kind: "aedat4", source_bytes: data.length,
    aedat4: { spike_count: "1", ticks_per_second: "1000000", compression: "NONE",
      streams: [{ stream_id: "0", kind: "DVS", records: "1", selected: true }] },
  } },
  { file: "selected.aedat2", section: "AEDAT 2.0 recording result", text: "DAVIS240C", receipt: {
    source_kind: "aedat2", source_bytes: data.length,
    aedat2: { layout: "aedat-2.0-davis240c", geometry: ["240", "180"], coordinate_origin: "lower_left",
      ticks_per_second: "1000000", spike_count: "2", physical_records: "2", timestamp_decreases: "0",
      streams: [{ kind: "dvs", stream_id: "0", records: "2", selected: true }] },
  } },
  { file: "selected.aedat31", section: "AEDAT 3.1 recording result", text: "APS frames", receipt: {
    source_kind: "aedat31", source_bytes: data.length,
    aedat31: { layout: "aedat-3.1-raw", coordinate_origin: "upper_left", ticks_per_second: "1000000",
      spike_count: "0", physical_records: "1", packet_count: "1", invalid_records_retained: false,
      streams: [{ source_id: "1", stream_id: "0", device: "Camera", kind: "frame", geometry: null,
        records: "1", valid_records: "1", selected: false }] },
  } },
  { file: "selected.npz", section: "DVS event table result", text: "Archive context retained", receipt: {
    source_kind: "tabular_dvs", source_bytes: data.length,
    tabular_dvs: { format: "NPZ", layout: "time-x-y-polarity", coordinate_origin: "upper_left",
      source_unit: "microsecond", ticks_per_second: "1000000", origin_ticks: "0", spike_count: "1",
      retained_csv_rows: {}, streams: [{ stream_id: "0", geometry: ["128", "128"], records: "1",
        source_polarity: "zero_one" }] },
  } },
  { file: "selected.raw", section: "Prophesee RAW recording result", text: "Unclocked words", receipt: {
    source_kind: "prophesee_raw", source_bytes: data.length,
    prophesee_raw: { encoding: "EVT3", geometry: ["1280", "720"], spike_count: "3", ticks_per_second: "1000000",
      clock_wraps: "1", unclocked_words: "0", streams: [] },
  } },
  { file: "selected.h5", section: "Prophesee HDF5 recording result", text: "Trigger edges", receipt: {
    source_kind: "prophesee_hdf5", source_bytes: data.length,
    prophesee_hdf5: { layout: "prophesee-events-1.0", geometry: ["1280", "720"], spike_count: "3",
      ticks_per_second: "1000000", trigger_count: "1", streams: [] },
  } },
];

it.each(previewCases)("uses the installed format and shows the selected receipt for $file", async ({ file, receipt, section, text }) => {
  result = receipt;
  await mount();
  await pick(file);
  await act(async () => { button("Inspect").click(); });
  await settled(() => panel.textContent.includes("Recording inspected."));
  expect(panel.querySelector('[aria-label="' + section + '"]')?.textContent).toContain(text);
  expect(panel.textContent).not.toContain("Sample rate (Hz)");
  const submitted = sent("POST", recordings + "/jobs")[0];
  expect(submitted).toBeDefined();
  expect(JSON.parse(submitted?.body.toString("utf8") ?? "null")).toEqual({
    action: "inspect", upload_id: uploadId,
    source: { kind: "source_kind" in receipt ? receipt.source_kind : "", size: data.length, sha256: digest },
  });
  expect(requests.every(item => item.auth === "Bearer recording-test-actor")).toBe(true);
  expect(sent("POST", datasets)).toHaveLength(0);
});

it("keeps the normal standalone import available when no project is saved", async () => {
  result = { ...nmnistResult, nmnist: { ...nmnistResult.nmnist, timestamp_mode: "plain" } };
  await mount();
  await pick("sample.bin", "nmnist");
  await act(async () => { button("Import N-MNIST sample").click(); });
  await settled(() => panel.textContent.includes("Recording verified."));
  expect(panel.textContent).toContain("Plain microseconds");
  expect(sent("POST", datasets)).toHaveLength(0);
});

it.each([false, true])("binds attachment to the original saved revision on import, refusal %s", async refused => {
  attachRefusal = refused;
  result = { ...nmnistResult, nmnist: { ...nmnistResult.nmnist, conversion } };
  useStudioStore.setState({ projectRevision: project });
  await mount();
  await pick("sample.bin", "nmnist");
  await act(async () => { button("Import N-MNIST sample into project").click(); });
  const message = refused ? "The project is now at revision 8." : "Recording verified and attached";
  await settled(() => panel.textContent.includes(message));
  expect(panel.textContent).toContain("Orchard clock markers");
  expect(panel.textContent).toContain(conversion.digest);
  const submitted = sent("POST", datasets);
  expect(submitted).toHaveLength(1);
  expect(JSON.parse(submitted[0]?.body.toString("utf8") ?? "null")).toEqual({
    expected_revision: project.revision, job_id: jobId, project_id: project.projectId,
  });
  await settled(() => sent("GET", `${datasets}?project_id=${project.projectId}`).length === (refused ? 1 : 2));
});

it("disables absent native providers before an upload can be started", async () => {
  current = { ...catalogue, spike_log_available: false, aedat2_available: false, aedat31_available: false };
  await mount();
  const control = panel.querySelector<HTMLInputElement>("input[type='file']");
  expect(control?.accept.split(",")).not.toContain(".slog");
  expect(control?.accept.split(",")).not.toContain(".aedat");
  await pick("missing.slog");
  expect(button("Inspect").disabled).toBe(true);
  expect(panel.textContent).toContain("Spike Log inspection is unavailable");
  await pick("missing.aedat31");
  expect(button("Inspect").disabled).toBe(true);
  expect(panel.textContent).toContain("AEDAT 3.1 recording processing is unavailable");
  expect(sent("POST", recordings + "/uploads")).toHaveLength(0);
});

it("shows Spike Log verification scope without offering a rewritten artifact", async () => {
  result = {
    source_kind: "slog", source_bytes: data.length,
    spike_log: {
      scope: "common", raw_digest: conversion.digest, event_count: "40835", chunk_count: "34",
      index_digest: conversion.digest, chain_root: conversion.digest, declared_header: null,
      verification: { authenticity: "unsigned", common: "eligible", current: "refused",
        domain: "not_evaluated", manifest: conversion, registry: conversion, policy: conversion },
    },
  };
  await mount();
  await pick("selected.slog");
  await act(async () => { button("Inspect").click(); });
  await settled(() => panel.querySelector('[aria-label="Spike Log inspection"]') !== null);
  expect(panel.textContent).toContain("Unsigned source verified for reproduction.");
  expect(panel.textContent).toContain("40835");
  expect(panel.textContent).not.toContain("Download verified recording");
});

it.each([
  ["aedat2", "recording.aedat2-import.zip"],
  ["aedat31", "recording.aedat31-import.zip"],
  ["tabular_dvs", "recording.dvs-table-import.zip"],
  ["prophesee_hdf5", "recording.prophesee-hdf5-import.zip"],
  ["prophesee_raw", "recording.prophesee-raw-import.zip"],
  ["nmnist", "recording.nmnist-import.zip"],
  ["aedat4", "recording.aedat4-import.zip"],
  ["nwb", "recording.nwb-import.zip"],
] as const)("downloads the checked %s artifact under its native import name", async (kind, filename) => {
  const sample = kind === "nmnist" ? nmnistResult : previewCases.find(({ receipt }) =>
    "source_kind" in receipt && receipt.source_kind === kind)?.receipt;
  if (!sample || !("source_kind" in sample) || sample.source_kind === "slog") {
    throw new Error("Expected an event recording import receipt");
  }
  const checked = { ...sample, artifact_bytes: data.length, artifact_sha256: digest };
  const downloaded: string[] = [];
  const keep = ({ target }: Event) => { if (target instanceof HTMLAnchorElement) downloaded.push(target.download); };
  // The file stays with the test; the page is not left for it.
  const { navigation } = (window as unknown as BrowserWindow).happyDOM.settings;
  const { disableMainFrameNavigation, disableFallbackToSetURL } = navigation;
  Object.assign(navigation, { disableMainFrameNavigation: true, disableFallbackToSetURL: true });
  window.addEventListener("click", keep, true);
  try {
    await downloadRecording({ job_id: jobId, status: "completed", result: checked, error: null });
  } finally {
    window.removeEventListener("click", keep, true);
    Object.assign(navigation, { disableMainFrameNavigation, disableFallbackToSetURL });
  }
  expect(sent("GET", recordings + "/jobs/" + jobId + "/artifact")).toHaveLength(1);
  expect(downloaded).toEqual([filename]);
});
