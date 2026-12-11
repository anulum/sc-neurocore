// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Standalone recording workflow

import { useEffect, useRef, useState } from "react";
import {
  cancelRecording, discardRecording, downloadRecording, loadRecordingCatalogue,
  recordingStatus, stageRecording, submitRecording,
  type RecordingAction, type RecordingCatalogue, type RecordingFormat, type RecordingJob,
  type RecordingOptions, type SampleRecordingResult,
} from "../api/recordingsApi";
import { attachProjectDataset } from "../api/projectDatasetsApi";
import { useStudioStore } from "../stores/studio";
import Aedat2RecordingDetails from "./Aedat2RecordingDetails";
import Aedat31RecordingDetails from "./Aedat31RecordingDetails";
import TabularDvsRecordingDetails from "./TabularDvsRecordingDetails";
import ProjectDatasets from "./ProjectDatasets";
import PropheseeRecordingDetails from "./PropheseeRecordingDetails";
import SpikeLogReceipt from "./SpikeLogReceipt";

/** State needed to cancel either staging or an admitted run. */
interface RecordingRun {
  controller: AbortController;
  jobId: string | null;
  submitting: boolean;
  cancelRequested: boolean;
}

/**
 * Abort staging or ask the authority to stop an admitted job.
 *
 * @param run - Active upload or job being cancelled.
 */
async function stopRun(run: RecordingRun): Promise<void> {
  run.cancelRequested = true;
  if (run.jobId !== null) await cancelRecording(run.jobId);
  else if (!run.submitting) run.controller.abort();
}

const LABELS: Record<RecordingFormat, string> = {
  npy: "NumPy array (.npy)",
  wav: "PCM16 waveform (.wav)",
  csv: "Sorted event CSV",
  "legacy-rle": "Legacy BCI RLE",
  "sc-codec": "Saved recording (.sc-codec)",
  slog: "Spike Log (.slog)",
  nwb: "Neurodata Without Borders (.nwb)",
  aedat2: "AEDAT 2.0 recording (.aedat, .aedat2)",
  aedat31: "AEDAT 3.1 recording (.aedat, .aedat31)",
  tabular_dvs: "DVS event table (.csv, .npy, .npz)",
  aedat4: "AEDAT 4.0 (.aedat4)",
  nmnist: "N-MNIST sample (.bin)",
  prophesee_raw: "Prophesee RAW recording (.raw)",
  prophesee_hdf5: "Prophesee HDF5 recording (.hdf5, .h5)",
};

const EVENT_FORMATS = {
  nwb: "NWB Units",
  aedat2: "AEDAT 2.0 recording",
  aedat31: "AEDAT 3.1 recording",
  tabular_dvs: "DVS event table",
  aedat4: "AEDAT 4.0 DVS events",
  nmnist: "N-MNIST sample",
  prophesee_raw: "Prophesee RAW recording",
  prophesee_hdf5: "Prophesee HDF5 recording",
};

/**
 * Identify formats imported through the event-recording bridge.
 *
 * @param value - Current recording format.
 * @returns Whether the format uses an event import.
 */
function eventFormat(value: string): value is keyof typeof EVENT_FORMATS {
  return Object.hasOwn(EVENT_FORMATS, value);
}

/**
 * Infer an unambiguous format from the file name.
 *
 * @param file - Recording selected by the operator.
 * @returns The inferred format or an empty selection for a legacy extension.
 */
function fileFormat(file: File): RecordingFormat | "" {
  const suffix = file.name.toLowerCase().split(".").at(-1);
  if (suffix === "npz") return "tabular_dvs";
  if (suffix === "raw") return "prophesee_raw";
  if (suffix === "hdf5" || suffix === "h5") return "prophesee_hdf5";
  if (suffix === "aedat2" || suffix === "aedat31") return suffix;
  if (suffix === "rle" || suffix === "bin" || suffix === "aedat") return "";
  if (suffix === "wav" || suffix === "csv" || suffix === "sc-codec" || suffix === "slog" || suffix === "nwb" || suffix === "aedat4") return suffix;
  return "npy";
}

/**
 * Parse an optional recording geometry input.
 *
 * @param text - Value entered by the operator.
 * @returns A positive safe integer when the entry is valid.
 */
function positiveInteger(text: string): number | undefined {
  if (!/^\d+$/.test(text)) return undefined;
  const value = Number(text);
  return Number.isSafeInteger(value) && value > 0 ? value : undefined;
}

/**
 * Format one measured job duration for the receipt.
 *
 * @param value - Measured duration in seconds.
 * @returns The duration rounded to milliseconds.
 */
function seconds(value: number): string {
  return value.toFixed(3) + " s";
}

/**
 * Show bounded verified preview and measured artifact information.
 *
 * @returns The recording receipt.
 */
function RecordingReceipt({ result }: { result: SampleRecordingResult }) {
  return (
    <section aria-label="Recording result">
      <dl>
        <dt>Samples</dt><dd>{result.rows.toLocaleString()} × {result.channels} channels</dd>
        {result.sample_rate_hz !== null && (
          <><dt>Sample rate</dt><dd>{result.sample_rate_hz} Hz</dd></>
        )}
        <dt>Input size</dt><dd>{result.source_bytes.toLocaleString()} bytes</dd>
        {result.artifact_bytes !== undefined && (
          <><dt>Output size</dt><dd>{result.artifact_bytes.toLocaleString()} bytes</dd></>
        )}
        {result.frames !== undefined && (
          <><dt>Verified frames</dt><dd>{result.frames.toLocaleString()}</dd></>
        )}
        {result.encode_seconds !== undefined && (
          <><dt>Encode</dt><dd>{seconds(result.encode_seconds)} ({result.encode_backend})</dd></>
        )}
        {result.decode_seconds !== undefined && (
          <><dt>Decode</dt><dd>{seconds(result.decode_seconds)} ({result.decode_backend})</dd></>
        )}
      </dl>
      {Object.entries(result.preview ?? {}).map(([name, rows]) => (
        <details key={name}>
          <summary>Preview {name}</summary>
          <table>
            <caption>First samples and channels</caption>
            <tbody>{rows.map((row, index) => (
              <tr key={index}>
                <th scope="row">{index}</th>
                {row.map((value, channel) => <td key={channel}>{value ?? "Unavailable"}</td>)}
              </tr>
            ))}</tbody>
          </table>
        </details>
      ))}
    </section>
  );
}

/**
 * Run the standalone file-to-codec workflow against the installed Studio API.
 *
 * @returns The standalone recording panel.
 */
export default function RecordingsPanel() {
  const projectRevision = useStudioStore(state => state.projectRevision);
  const [datasetRefresh, setDatasetRefresh] = useState(0);
  const [catalogue, setCatalogue] = useState<RecordingCatalogue | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [format, setFormat] = useState<RecordingFormat | "">("npy");
  const [rows, setRows] = useState("");
  const [channels, setChannels] = useState("");
  const [sampleRate, setSampleRate] = useState("");
  const [frameRows, setFrameRows] = useState("");
  const [binaryRaster, setBinaryRaster] = useState(false);
  const [codecName, setCodecName] = useState("");
  const [variantName, setVariantName] = useState("");
  const [backendName, setBackendName] = useState("");
  const [profile, setProfile] = useState<SampleRecordingResult | null>(null);
  const [job, setJob] = useState<RecordingJob | null>(null);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const active = useRef<RecordingRun | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    loadRecordingCatalogue(controller.signal).then(setCatalogue, (error: unknown) => {
      if (!controller.signal.aborted) setError(String(error));
    });
    return () => {
      controller.abort();
      if (active.current !== null) void stopRun(active.current).catch(() => undefined);
    };
  }, []);

  const explicitGeometry = format === "csv" || format === "legacy-rle";
  const saved = format === "sc-codec";
  const spikeLog = format === "slog";
  const eventImport = eventFormat(format);
  const eventLabel = eventImport ? EVENT_FORMATS[format] : "";
  const eventUnavailable = eventImport && catalogue?.[`${format}_available`] !== true;
  const spikeLogUnavailable = spikeLog && catalogue?.spike_log_available !== true;
  const compatible = (catalogue?.codecs ?? []).filter(codec => {
    if (explicitGeometry || binaryRaster) return codec.input_kind === "binary_raster";
    if (codec.input_kind === "binary_raster") return false;
    return codec.input_kind === "numeric_waveform" || format === "wav" ||
      profile?.source_dtype === "int16";
  });
  const codec = compatible.find(item => item.name === codecName) ?? compatible[0];
  const variant = codec?.variants.find(item => item.name === variantName) ?? codec?.variants[0];
  const backend = variant?.backends.includes(backendName) ? backendName : variant?.backends[0];
  const geometryReady = format !== "" && !spikeLogUnavailable && !eventUnavailable && (
    !explicitGeometry || !!(positiveInteger(rows) && positiveInteger(channels))
  );

  /**
   * Upload the selected source and follow the actual job to completion.
   *
   * @param action - Operation selected by the operator.
   */
  async function run(action: RecordingAction) {
    if (file === null || format === "" || catalogue === null || active.current !== null || !geometryReady) return;
    const target = action === "import" && catalogue.dataset_attachment_available ? projectRevision : null;
    const controller = new AbortController();
    const runState: RecordingRun = { controller, jobId: null, submitting: false, cancelRequested: false };
    active.current = runState;
    setBusy(true);
    setError("");
    setJob(null);
    setMessage("Reading recording…");
    let uploadId: string | undefined;
    try {
      const staged = await stageRecording(file, format, catalogue, controller.signal, bytes => {
        setMessage("Uploaded " + bytes.toLocaleString() + " of " + file.size.toLocaleString() + " bytes");
      });
      uploadId = staged.upload_id;
      const options: RecordingOptions = {};
      if (explicitGeometry) {
        options.rows = positiveInteger(rows);
        options.channels = positiveInteger(channels);
      }
      if (!spikeLog && !eventImport && positiveInteger(sampleRate) !== undefined) options.sample_rate_hz = positiveInteger(sampleRate);
      if (action === "encode" && codec && variant && backend) {
        Object.assign(options, { codec: codec.name, variant: variant.name, backend });
        if (positiveInteger(frameRows) !== undefined) options.frame_rows = positiveInteger(frameRows);
      }
      controller.signal.throwIfAborted();
      runState.submitting = true;
      setMessage("Submitting recording…");
      let current = await submitRecording(action, staged, options, controller.signal);
      runState.submitting = false;
      runState.jobId = current.job_id;
      if (runState.cancelRequested) current = await cancelRecording(current.job_id);
      while (current.status === "pending" || current.status === "running" || current.status === "cancelling") {
        setMessage(current.status === "pending" ? "Waiting for a worker…" :
          current.status === "cancelling" ? "Cancelling recording…" : "Processing recording…");
        await new Promise(resolve => setTimeout(resolve, 300));
        current = await recordingStatus(current.job_id, controller.signal);
      }
      setJob(current);
      if (current.status === "completed" && current.result !== null) {
        if (action === "inspect" && !("spike_log" in current.result) &&
            !("nwb" in current.result) && !("aedat4" in current.result) && !("nmnist" in current.result) &&
            !("aedat2" in current.result) && !("aedat31" in current.result) && !("tabular_dvs" in current.result) && !("prophesee_raw" in current.result) && !("prophesee_hdf5" in current.result)) {
          setProfile(current.result);
        }
        if (target !== null && !runState.cancelRequested) {
          setMessage("Verifying the signed project dataset…");
          await attachProjectDataset(target.name, target.revision, current.job_id, controller.signal);
          setDatasetRefresh(refresh => refresh + 1);
          setMessage("Recording verified and attached to the project.");
        } else {
          setMessage(action === "inspect" ? "Recording inspected." : "Recording verified.");
        }
      } else {
        setMessage(current.status === "cancelled" ? "Recording job cancelled." : "");
        if (current.status !== "cancelled") setError(current.error ?? "Recording job failed.");
      }
    } catch (error) {
      setMessage(controller.signal.aborted ? "Upload cancelled." : "");
      if (!controller.signal.aborted) setError(String(error));
    } finally {
      if (uploadId !== undefined) void discardRecording(uploadId);
      active.current = null;
      setBusy(false);
    }
  }

  /** Clear metadata and results that belonged to the previous source. */
  function resetSource() {
    setRows("");
    setChannels("");
    setSampleRate("");
    setBinaryRaster(false);
    setError("");
    setMessage("");
    setProfile(null);
    setJob(null);
  }

  return (
    <section aria-labelledby="recordings-heading">
      <h2 id="recordings-heading" className="panel-header">Recordings</h2>
      <fieldset disabled={busy || catalogue === null}>
        <legend>Source</legend>
        <label>
          Recording file
          <input type="file" accept={".npy,.wav,.csv,.rle,.bin,.sc-codec" + (catalogue?.spike_log_available ? ",.slog" : "") + (catalogue?.nwb_available ? ",.nwb" : "") + (catalogue?.aedat2_available || catalogue?.aedat31_available ? ",.aedat" : "") + (catalogue?.aedat2_available ? ",.aedat2" : "") + (catalogue?.aedat31_available ? ",.aedat31" : "") + (catalogue?.tabular_dvs_available ? ",.npz" : "") + (catalogue?.aedat4_available ? ",.aedat4" : "") + (catalogue?.prophesee_raw_available ? ",.raw" : "") + (catalogue?.prophesee_hdf5_available ? ",.hdf5,.h5" : "")} onChange={event => {
            const selected = event.target.files?.[0] ?? null;
            setFile(selected);
            if (selected !== null) setFormat(fileFormat(selected));
            resetSource();
          }} />
        </label>
        <label>
          Format
          <select value={format} onChange={event => {
            setFormat(event.target.value as RecordingFormat);
            resetSource();
          }}>
            <option value="" disabled>Choose a format</option>
            {Object.entries(LABELS).map(([name, label]) => (
              <option key={name} value={name} disabled={(name === "slog" && !catalogue?.spike_log_available) || (eventFormat(name) && !catalogue?.[`${name}_available`])}>
                {label}
              </option>
            ))}
          </select>
        </label>
        {explicitGeometry && <>
          <label>Samples <input type="number" min="1" value={rows} onChange={e => { setRows(e.target.value); }} /></label>
          <label>Channels <input type="number" min="1" value={channels} onChange={e => { setChannels(e.target.value); }} /></label>
        </>}
        {format !== "" && format !== "wav" && !saved && !spikeLog && !eventImport && (
          <label>Sample rate (Hz) <input type="number" min="1" value={sampleRate} onChange={e => { setSampleRate(e.target.value); }} /></label>
        )}
        {format === "npy" && (
          <label><input type="checkbox" checked={binaryRaster} onChange={e => { setBinaryRaster(e.target.checked); }} /> Binary spike raster</label>
        )}
        <button type="button" disabled={!file || !geometryReady} onClick={() => { void run("inspect"); }}>Inspect</button>
        {eventImport && (
          <button type="button" disabled={!file || !geometryReady} onClick={() => { void run("import"); }}>
            {catalogue?.dataset_attachment_available && projectRevision !== null
              ? "Import " + eventLabel + " into project" : "Import " + eventLabel}
          </button>
        )}
      </fieldset>
      {spikeLogUnavailable && catalogue !== null && (
        <p role="alert">Spike Log inspection is unavailable in this Studio installation.</p>
      )}
      {eventUnavailable && catalogue !== null && (
        <p role="alert">{eventLabel} processing is unavailable in this Studio installation.</p>
      )}
      {!saved && !spikeLog && !eventImport && format !== "" && file !== null && (
        <fieldset disabled={busy || catalogue === null || !geometryReady}>
          <legend>Codec</legend>
          <label>Family <select value={codec?.name ?? ""} onChange={e => { setCodecName(e.target.value); }}>
            {compatible.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}
          </select></label>
          <label>Variant <select value={variant?.name ?? ""} onChange={e => { setVariantName(e.target.value); }}>
            {codec?.variants.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}
          </select></label>
          <label>Backend <select value={backend ?? ""} onChange={e => { setBackendName(e.target.value); }}>
            {variant?.backends.map(item => <option key={item} value={item}>{item}</option>)}
          </select></label>
          <label>Samples per frame <input type="number" min="1" value={frameRows} onChange={e => { setFrameRows(e.target.value); }} /></label>
          {variant && <>
            <p>Fidelity: {variant.fidelity.replaceAll("_", " ")}</p>
            {variant.notes.length > 0 && (
              <ul>{variant.notes.map(note => <li key={note}>{note}</li>)}</ul>
            )}
          </>}
          <button type="button" disabled={backend === undefined} onClick={() => { void run("encode"); }}>Compress</button>
        </fieldset>
      )}
      {saved && <fieldset disabled={!file || busy || catalogue === null}>
        <legend>Saved recording</legend>
        <button type="button" onClick={() => { void run("verify"); }}>Verify</button>
        <button type="button" onClick={() => { void run("export"); }}>Export decoded arrays</button>
      </fieldset>}
      {busy && job === null && <button type="button" onClick={() => {
        if (active.current !== null) {
          void stopRun(active.current).catch((error: unknown) => { setError(String(error)); });
        }
      }}>Cancel</button>}
      <p role="status">{message}</p>
      {error && <p role="alert">{error}</p>}
      {job?.result && ("spike_log" in job.result
        ? <SpikeLogReceipt result={job.result} />
        : "nwb" in job.result
          ? <section aria-label="NWB Units result">
            <dl>
              <dt>Spikes</dt><dd>{job.result.nwb.spike_count}</dd>
              {job.result.nwb.unit_count !== undefined && <><dt>Units</dt><dd>{job.result.nwb.unit_count}</dd></>}
              {job.result.nwb.epoch !== undefined && <><dt>Reference time</dt><dd>{job.result.nwb.epoch}</dd></>}
              {job.result.nwb.ticks_per_second !== null && <><dt>Ticks per second</dt><dd>{job.result.nwb.ticks_per_second}</dd></>}
              {job.result.nwb.conversion !== undefined && <><dt>Conversion report</dt><dd>{job.result.nwb.conversion.digest}</dd></>}
            </dl>
            {job.result.nwb.clock_reason && <p>{job.result.nwb.clock_reason}</p>}
            {job.result.nwb.other_members && job.result.nwb.other_members.length > 0 && (
              <details><summary>Other members in the original file</summary>
                <ul>{job.result.nwb.other_members.map(path => <li key={path}>{path}</li>)}</ul>
              </details>
            )}
          </section>
          : "aedat4" in job.result
            ? <section aria-label="AEDAT 4.0 result">
              <dl>
                <dt>DVS events</dt><dd>{job.result.aedat4.spike_count}</dd>
                <dt>Ticks per second</dt><dd>{job.result.aedat4.ticks_per_second}</dd>
                <dt>Source compression</dt><dd>{job.result.aedat4.compression}</dd>
                {job.result.aedat4.conversion !== undefined &&
                  <><dt>Conversion report</dt><dd>{job.result.aedat4.conversion.digest}</dd></>}
              </dl>
              <ul aria-label="Original streams">
                {job.result.aedat4.streams.map(stream => <li key={stream.stream_id}>
                  {stream.kind} · {stream.records} records · {stream.selected ? "DVS conversion scope" : "Retained in original"}
                </li>)}
              </ul>
            </section>
            : "nmnist" in job.result
              ? <section aria-label="N-MNIST sample result">
                <dl>
                  <dt>Sample</dt><dd>{job.result.nmnist.sample_id}</dd>
                  <dt>Digit label</dt><dd>{job.result.nmnist.label}</dd>
                  <dt>DVS events</dt><dd>{job.result.nmnist.spike_count}</dd>
                  <dt>Clock markers</dt><dd>{job.result.nmnist.clock_markers}</dd>
                  <dt>Timestamp interpretation</dt>
                  <dd>{job.result.nmnist.timestamp_mode === "orchard-y240" ? "Orchard clock markers" : "Plain microseconds"}</dd>
                  {job.result.nmnist.conversion !== undefined &&
                    <><dt>Conversion report</dt><dd>{job.result.nmnist.conversion.digest}</dd></>}
                </dl>
              </section>
              : "prophesee_raw" in job.result || "prophesee_hdf5" in job.result
                ? <PropheseeRecordingDetails result={job.result} />
                : "aedat2" in job.result
                  ? <Aedat2RecordingDetails detail={job.result.aedat2} />
                  : "aedat31" in job.result
                    ? <Aedat31RecordingDetails detail={job.result.aedat31} />
                    : "tabular_dvs" in job.result
                      ? <TabularDvsRecordingDetails detail={job.result.tabular_dvs} />
                      : <RecordingReceipt result={job.result} />)}
      {job?.result && !("spike_log" in job.result) && job.result.artifact_sha256 && (
        <button type="button" onClick={() => {
          void downloadRecording(job).catch((error: unknown) => { setError(String(error)); });
        }}>Download verified recording</button>
      )}
      {projectRevision !== null && (
        <ProjectDatasets key={projectRevision.name} name={projectRevision.name} refresh={datasetRefresh} exportAvailable={catalogue?.dataset_export_available === true} />
      )}
    </section>
  );
}
