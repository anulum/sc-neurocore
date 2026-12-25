// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Project dataset proof list

import { useEffect, useRef, useState } from "react";
import { downloadProjectDataset, exportProjectDataset, listProjectDatasets, type DatasetExportFormat, type ProjectDataset } from "../api/projectDatasetsApi";
import { failureText } from "../failureText";
import { forWhoAsked } from "../personAtPage";

const EXPORT_FORMATS: readonly DatasetExportFormat[] = ["npz", "npy", "csv"];

const SOURCE_LABELS: Record<ProjectDataset["source_kind"], string> = {
  nwb: "NWB",
  aedat2: "AEDAT 2.0",
  aedat31: "AEDAT 3.1",
  tabular_dvs: "DVS event table",
  aedat4: "AEDAT 4.0",
  nmnist: "N-MNIST",
  prophesee_raw: "Prophesee RAW",
  prophesee_hdf5: "Prophesee HDF5",
};

/**
 * Apply the response only while the view still owns the request.
 *
 * @param signal - Cancellation of the view's request.
 * @param apply - State update for the live view.
 */
function applyWhileActive(signal: AbortSignal, apply: () => void): void {
  if (!signal.aborted) apply();
}

/**
 * Render the signed datasets attached to a saved project by the current actor.
 *
 * @param props - Saved project and last successful attachment.
 * @param props.name - Saved project name.
 * @param props.projectId - The project itself, or `null` when the service could not tell.
 * @param props.refresh - Changes when a new conversion has been attached.
 * @param props.exportAvailable - Whether the installation can produce verified DVS exports.
 * @returns The project dataset section.
 */
export default function ProjectDatasets({ name, projectId, refresh, exportAvailable }: {
  name: string; projectId: string | null; refresh: number; exportAvailable: boolean;
}) {
  // `null` until the service has answered once: only its answer says that there are none.
  const [datasets, setDatasets] = useState<ProjectDataset[] | null>(null);
  const [listError, setListError] = useState("");
  const [error, setError] = useState("");
  const [exporting, setExporting] = useState<{ datasetId: string; format: DatasetExportFormat } | null>(null);
  const [exportStatus, setExportStatus] = useState("");
  const exportRequest = useRef<AbortController | null>(null);

  useEffect(() => () => { exportRequest.current?.abort(); }, []);

  /**
   * Export the selected saved dataset.
   *
   * @param dataset - Exact actor-owned receipt.
   * @param format - Selected event table representation.
   */
  async function runExport(dataset: ProjectDataset, format: DatasetExportFormat): Promise<void> {
    if (exportRequest.current !== null) return;
    const request = new AbortController();
    exportRequest.current = request;
    setError("");
    setExportStatus("");
    setExporting({ datasetId: dataset.dataset_id, format });
    await forWhoAsked(() => exportProjectDataset(dataset, format, request.signal), () => {
      applyWhileActive(request.signal, () => {
        setExportStatus(`Verified ${format.toUpperCase()} export downloaded.`);
      });
    }, (failure) => {
      applyWhileActive(request.signal, () => { setError(failureText(failure)); });
    });
    exportRequest.current = null;
    applyWhileActive(request.signal, () => { setExporting(null); });
  }

  useEffect(() => {
    const request = new AbortController();
    listProjectDatasets(name, projectId, request.signal).then(rows => {
      applyWhileActive(request.signal, () => { setDatasets(rows); setListError(""); });
    }, (failure: unknown) => {
      applyWhileActive(request.signal, () => { setListError(failureText(failure)); });
    });
    return () => { request.abort(); };
  }, [name, projectId, refresh]);

  return (
    <section aria-labelledby="project-datasets-heading">
      <h3 id="project-datasets-heading">Project datasets</h3>
      {listError && <p role="alert">{listError}</p>}
      {error && <p role="alert">{error}</p>}
      {exportStatus && <p role="status">{exportStatus}</p>}
      {!listError && !datasets?.length && <p>{datasets === null ? "Loading signed datasets…" : "No signed datasets attached."}</p>}
      {datasets !== null && datasets.length > 0 && (
        <ul>
          {datasets.map(dataset => (
            <li key={dataset.dataset_id}>
              <p>{SOURCE_LABELS[dataset.source_kind]} to Spike Log · Revision {dataset.revision} · Verified lossless</p>
              <p>Current eligibility: {dataset.artifact.current_eligibility}</p>
              <details>
                <summary>Signed conversion evidence</summary>
                <dl>
                  <dt>Conversion report</dt><dd><code>{dataset.artifact.conversion.digest}</code></dd>
                  <dt>Signed manifest</dt><dd><code>{dataset.artifact.manifest.digest}</code></dd>
                  <dt>Signature evaluated at</dt><dd>{dataset.artifact.evaluation_time}</dd>
                </dl>
              </details>
              <button type="button" onClick={() => {
                void forWhoAsked(() => downloadProjectDataset(dataset), () => undefined, (failure) => { setError(failureText(failure)); });
              }}>Download Spike Log</button>
              {exportAvailable && dataset.source_kind !== "nwb" && EXPORT_FORMATS.map(format => {
                const active = exporting?.datasetId === dataset.dataset_id && exporting.format === format;
                const label = format.toUpperCase();
                return (
                  <button key={format} type="button" disabled={exporting !== null}
                    onClick={() => { void runExport(dataset, format); }}>
                    {active ? `Preparing ${label} export` : `Export ${label} with evidence`}
                  </button>
                );
              })}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
