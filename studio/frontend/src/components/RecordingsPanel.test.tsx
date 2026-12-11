// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — recording editor workflows and worker lifetimes
// @vitest-environment happy-dom

import { act, StrictMode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, assert, beforeEach, expect, it, vi } from "vitest";
import * as api from "../api/recordingsApi";
import RecordingsPanel from "./RecordingsPanel";

const standard = { name: "standard", backends: ["cpu"], fidelity: "bit_exact", notes: [] };
const compact = { name: "compact", backends: ["cpu", "native"], fidelity: "bounded_error", notes: ["Measured error"] };
const catalogue: api.RecordingCatalogue = {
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
  max_bytes: 32, chunk_bytes: 4, codecs: [
    { name: "numeric", input_kind: "numeric_waveform", variants: [standard] },
    { name: "pcm", input_kind: "int16_waveform", variants: [standard, compact] },
    { name: "spikes", input_kind: "binary_raster", variants: [standard] },
  ],
};
const staged = { upload_id: "u1", source: { kind: "npy", size: 4, sha256: "source" } } as const;
const result: api.RecordingResult = { rows: 2, channels: 2, sample_rate_hz: null, source_bytes: 4, source_dtype: "int16" };
const job: api.RecordingJob = { job_id: "j1", status: "completed", result, error: null };
let container: HTMLElement;
let root: Root | null;

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.spyOn(api, "loadRecordingCatalogue").mockResolvedValue(catalogue);
  vi.spyOn(api, "stageRecording").mockResolvedValue(staged);
  vi.spyOn(api, "submitRecording").mockResolvedValue(job);
  vi.spyOn(api, "recordingStatus").mockResolvedValue(job);
  vi.spyOn(api, "cancelRecording").mockResolvedValue({ ...job, status: "cancelled", result: null });
  vi.spyOn(api, "downloadRecording").mockResolvedValue();
  vi.spyOn(api, "discardRecording").mockResolvedValue();
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

/** Release the mounted panel, letting its own cleanup cancel active work. */
async function unmount() {
  await act(async () => { root?.unmount(); });
  root = null;
}

afterEach(async () => {
  await unmount();
  container.remove();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

/** Render the public panel, including React's development effect replay when requested. */
async function mount(strict = false) {
  await act(async () => { root?.render(strict ? <StrictMode><RecordingsPanel /></StrictMode> : <RecordingsPanel />); });
}

/** Find a rendered action by its operator-visible text. */
function button(text: string): HTMLButtonElement {
  const control = [...container.querySelectorAll("button")].find(item => item.textContent === text);
  assert.isDefined(control, text);
  return control;
}

/** Activate the named action and flush React's resulting updates. */
async function click(text: string) {
  await act(async () => { button(text).click(); });
}

/** Find a labelled form control by its text. */
function control(label: string): HTMLInputElement | HTMLSelectElement {
  const row = [...container.querySelectorAll("label")].find(node => node.textContent.trimStart().startsWith(label));
  const input = row?.querySelector("input,select");
  if (!(input instanceof HTMLInputElement || input instanceof HTMLSelectElement)) throw new Error("No control: " + label);
  return input;
}

/** Enter text or select an option through the same event used by React. */
async function change(label: string, value: string) {
  const input = control(label);
  const select = input instanceof HTMLSelectElement;
  const descriptor = Object.getOwnPropertyDescriptor(select ? HTMLSelectElement.prototype : HTMLInputElement.prototype, "value");
  if (!descriptor?.set) throw new Error("Expected a writable form control");
  await act(async () => {
    descriptor.set?.call(input, value);
    input.dispatchEvent(new Event(select ? "change" : "input", { bubbles: true }));
  });
}

/** Select a four-byte file or clear the chooser. */
async function pick(name: string | null) {
  const input = control("Recording file");
  const files = name === null ? null : [new File(["data"], name)];
  Object.defineProperty(input, "files", { value: files, configurable: true });
  await act(async () => { input.dispatchEvent(new Event("change", { bubbles: true })); });
}

/** Return the operator-visible choices for one selector. */
function choices(label: string) {
  const select = control(label);
  assert.instanceOf(select, HTMLSelectElement);
  return [...select.options].map(option => option.value);
}

it("uses source metadata to offer codecs and presents the measured receipt and preview", async () => {
  await mount();
  expect(button("Inspect").disabled).toBe(true);
  await pick("source.npy");
  expect(choices("Family")).toEqual(["numeric"]);
  await act(async () => { control("Binary spike raster").click(); });
  expect(choices("Family")).toEqual(["spikes"]);
  await act(async () => { control("Binary spike raster").click(); });
  await click("Inspect");
  expect(api.submitRecording).toHaveBeenCalledWith("inspect", staged, {}, expect.any(AbortSignal));
  expect(container.textContent).toContain("Recording inspected.");
  expect(choices("Family")).toEqual(["numeric", "pcm"]);
  expect(container.textContent).not.toContain("Verified frames");
  await change("Family", "pcm");
  await change("Variant", "compact");
  await change("Backend", "native");
  await change("Sample rate", "250");
  await change("Samples per frame", "2");
  expect(container.textContent).toContain("Fidelity: bounded error");
  expect(container.textContent).toContain("Measured error");
  const encoded = { ...job, result: { ...result, sample_rate_hz: 250, artifact_bytes: 3, artifact_sha256: "artifact",
    frames: 1, encode_seconds: 0.023, decode_seconds: 0.015, encode_backend: "native", decode_backend: "cpu",
    preview: { samples: [[0, null], [1, 2]] } } };
  vi.mocked(api.submitRecording).mockResolvedValueOnce(encoded);
  await click("Compress");
  expect(api.submitRecording).toHaveBeenLastCalledWith("encode", staged,
    { codec: "pcm", variant: "compact", backend: "native", sample_rate_hz: 250, frame_rows: 2 }, expect.any(AbortSignal));
  const receipt = container.querySelector('[aria-label="Recording result"]');
  assert.isNotNull(receipt);
  for (const text of ["2 × 2 channels", "250 Hz", "3 bytes", "Verified frames1", "0.023 s (native)", "0.015 s (cpu)"]) {
    expect(receipt.textContent).toContain(text);
  }
  expect([...receipt.querySelectorAll("td")].map(cell => cell.textContent)).toEqual(["0", "Unavailable", "1", "2"]);
  vi.mocked(api.downloadRecording).mockRejectedValueOnce(new Error("Receipt expired"));
  await click("Download verified recording");
  expect(api.downloadRecording).toHaveBeenCalledWith(encoded);
  expect(container.querySelector('[role="alert"]')?.textContent).toContain("Receipt expired");
  await pick(null);
  expect(button("Inspect").disabled).toBe(true);
  expect(container.querySelector('[aria-label="Recording result"]')).toBeNull();
  expect(container.querySelector('[role="alert"]')).toBeNull();
});

it("requires legacy geometry and keeps codec and action choices specific to the selected file", async () => {
  await mount();
  for (const name of ["legacy.bin", "legacy.rle"]) {
    await pick(name);
    expect(control("Format").value).toBe("");
    expect(button("Inspect").disabled).toBe(true);
  }
  await change("Format", "legacy-rle");
  expect(choices("Family")).toEqual(["spikes"]);
  await change("Samples", "9007199254740992");
  await change("Channels", "1");
  expect(button("Inspect").disabled).toBe(true);
  await change("Samples", "4");
  await change("Channels", "0");
  expect(button("Inspect").disabled).toBe(true);
  await change("Channels", "2");
  expect(button("Inspect").disabled).toBe(false);
  await change("Sample rate", "0");
  await change("Samples per frame", "0");
  await click("Compress");
  expect(api.submitRecording).toHaveBeenLastCalledWith("encode", staged,
    { channels: 2, rows: 4, codec: "spikes", variant: "standard", backend: "cpu" }, expect.any(AbortSignal));
  await pick("events.csv");
  expect(control("Format").value).toBe("csv");
  expect(control("Samples").value).toBe("");
  await pick("voice.WAV");
  expect(choices("Family")).toEqual(["numeric", "pcm"]);
  expect(container.textContent).not.toContain("Sample rate (Hz)");
  await pick("saved.sc-codec");
  expect(container.textContent).not.toContain("Samples per frame");
  for (const [label, action] of [["Verify", "verify"], ["Export decoded arrays", "export"]] as const) {
    await click(label);
    expect(api.submitRecording).toHaveBeenLastCalledWith(action, staged, {}, expect.any(AbortSignal));
    expect(container.textContent).toContain("Recording verified.");
  }
});

it("disables compression when the installed catalogue has no usable variant", async () => {
  vi.mocked(api.loadRecordingCatalogue).mockResolvedValue({ ...catalogue, codecs: [] });
  await mount();
  await pick("source.npy");
  expect(choices("Family")).toEqual([]);
  expect(button("Compress").disabled).toBe(true);
  expect(button("Inspect").disabled).toBe(false);
});

it("shows a catalogue error and drops a rejection from an abandoned catalogue request", async () => {
  let rejectFirst!: (cause: Error) => void;
  vi.mocked(api.loadRecordingCatalogue).mockImplementationOnce(() => new Promise((_, reject) => { rejectFirst = reject; }))
    .mockRejectedValueOnce(new Error("Catalogue offline"));
  await mount(true);
  expect(container.querySelector('[role="alert"]')?.textContent).toContain("Catalogue offline");
  await act(async () => { rejectFirst(new Error("Abandoned")); });
  expect(container.querySelector('[role="alert"]')?.textContent).toContain("Catalogue offline");
});

it("reports acknowledged upload progress, admits a single run, and cancels before submission", async () => {
  let finish!: () => void;
  vi.mocked(api.stageRecording).mockImplementationOnce(async (file, _, __, signal, progress) => {
    progress(file.size);
    await new Promise<void>(resolve => { finish = resolve; });
    signal.throwIfAborted();
    return staged;
  });
  await mount();
  await pick("source.npy");
  await act(async () => { const inspect = button("Inspect"); inspect.click(); inspect.click(); });
  expect(api.stageRecording).toHaveBeenCalledOnce();
  expect(container.textContent).toContain("Uploaded 4 of 4 bytes");
  await click("Cancel");
  expect(vi.mocked(api.stageRecording).mock.calls[0]?.[3].aborted).toBe(true);
  await act(async () => { finish(); });
  expect(container.textContent).toContain("Upload cancelled.");
  expect(api.submitRecording).not.toHaveBeenCalled();
  expect(api.discardRecording).not.toHaveBeenCalled();
});

it("delivers a cancellation during submission to the newly assigned worker", async () => {
  let admit!: (record: api.RecordingJob) => void;
  vi.mocked(api.submitRecording).mockImplementationOnce(() => new Promise(resolve => { admit = resolve; }));
  await mount();
  await pick("source.npy");
  await click("Inspect");
  expect(container.textContent).toContain("Submitting recording");
  await click("Cancel");
  expect(api.cancelRecording).not.toHaveBeenCalled();
  expect(vi.mocked(api.submitRecording).mock.calls[0]?.[3].aborted).toBe(false);
  await act(async () => { admit({ ...job, status: "pending", result: null }); });
  expect(api.cancelRecording).toHaveBeenCalledWith("j1");
  expect(container.textContent).toContain("Recording job cancelled.");
  expect(api.discardRecording).toHaveBeenCalledWith("u1");
});

it("polls a pending worker through running and cancelling, including a refused cancellation", async () => {
  vi.useFakeTimers();
  vi.mocked(api.submitRecording).mockResolvedValueOnce({ ...job, status: "pending", result: null });
  vi.mocked(api.recordingStatus).mockResolvedValueOnce({ ...job, status: "running", result: null })
    .mockResolvedValueOnce({ ...job, status: "cancelling", result: null });
  vi.mocked(api.cancelRecording).mockRejectedValueOnce(new Error("Cancel refused"));
  await mount();
  await pick("source.npy");
  await click("Inspect");
  expect(container.textContent).toContain("Waiting for a worker");
  await click("Cancel");
  expect(api.cancelRecording).toHaveBeenCalledWith("j1");
  expect(container.querySelector('[role="alert"]')?.textContent).toContain("Cancel refused");
  for (const message of ["Processing recording", "Cancelling recording", "Recording inspected."]) {
    await act(async () => { await vi.advanceTimersByTimeAsync(300); });
    expect(container.textContent).toContain(message);
  }
  expect(api.recordingStatus).toHaveBeenCalledTimes(3);
});

it.each([
  ["server diagnostic", "failed", "Input shape unsupported", "Input shape unsupported"],
  ["no result", "completed", null, "Recording job failed."],
] as const)("surfaces the job's %s and releases its staged data", async (_, status, error, message) => {
  vi.mocked(api.submitRecording).mockResolvedValueOnce({ ...job, status, result: null, error });
  await mount();
  await pick("source.npy");
  await click("Inspect");
  expect(container.querySelector('[role="alert"]')?.textContent).toBe(message);
  expect(container.querySelector('[role="status"]')?.textContent).toBe("");
  expect(api.discardRecording).toHaveBeenCalledWith("u1");
});

it("shows an admission error and releases the already sealed source", async () => {
  vi.mocked(api.submitRecording).mockRejectedValueOnce(new Error("Worker unavailable"));
  await mount();
  await pick("source.npy");
  await click("Inspect");
  expect(container.querySelector('[role="alert"]')?.textContent).toContain("Worker unavailable");
  expect(api.discardRecording).toHaveBeenCalledWith("u1");
});

it("requests cancellation on unmount and tolerates a worker that already stopped", async () => {
  vi.useFakeTimers();
  vi.mocked(api.submitRecording).mockResolvedValueOnce({ ...job, status: "running", result: null });
  vi.mocked(api.cancelRecording).mockRejectedValueOnce(new Error("Already stopped"));
  await mount();
  await pick("source.npy");
  await click("Inspect");
  await unmount();
  expect(api.cancelRecording).toHaveBeenCalledWith("j1");
  await vi.advanceTimersByTimeAsync(300);
  expect(api.discardRecording).toHaveBeenCalledWith("u1");
});

it("ignores a pending Cancel click when the job completed before React painted its receipt", async () => {
  let complete!: (value: api.RecordingJob) => void;
  const admission = new Promise<api.RecordingJob>(resolve => { complete = resolve; });
  vi.mocked(api.submitRecording).mockReturnValueOnce(admission);
  await mount();
  await pick("source.npy");
  await click("Inspect");
  const cancel = button("Cancel");
  await act(async () => {
    complete(job);
    await admission;
    expect(api.discardRecording).toHaveBeenCalledWith("u1");
    expect(cancel.isConnected).toBe(true);
    cancel.click();
  });
  expect(api.cancelRecording).not.toHaveBeenCalled();
  expect(container.textContent).toContain("Recording inspected.");
  expect(cancel.isConnected).toBe(false);
});
