// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Shared-sample experiment comparison

import { useRef, useState } from "react";
import { compareMeasurements, replayCohort, submitCohort, type CohortResult, type MeasuredPareto } from "../api/fitsApi";
import { downloadBrowserArtefact } from "../browserArtefactDownload";
import { useLaboratoryJob } from "../useLaboratoryJob";
import { failureText } from "../failureText";

/**
 * One complete result: its trials, its selection, its replay and its measurements.
 *
 * What a replay or a comparison finds holds for this result alone. It is kept here, so an answer that
 * comes when another cohort has run in the meantime has no place left to appear in.
 *
 * @param props - Component props.
 * @param props.result - The result.
 * @returns The result's tables and what can be done with it.
 */
function CohortResultView({ result }: { result: CohortResult }) {
  const [verdict, setVerdict] = useState<string | null>(null);
  const [replaying, setReplaying] = useState(false);
  const [refusal, setRefusal] = useState<string | null>(null);
  const [comparison, setComparison] = useState<MeasuredPareto | null>(null);
  const receipts = useRef<File | null>(null);

  /** Run the whole cohort again on the service and say whether it came out the same. */
  async function replay(): Promise<void> {
    setReplaying(true);
    try {
      const { reproduced } = await replayCohort(result);
      setVerdict(`Cohort replay ${reproduced ? "reproduced" : "did not reproduce"} the full result.`);
    } catch (caught) { setVerdict(failureText(caught)); }
    setReplaying(false);
  }

  /**
   * Compare the trials by receipts; those picked last are the ones that count.
   *
   * @param file - The receipts.
   */
  async function compare(file: File): Promise<void> {
    receipts.current = file;
    setComparison(null); setRefusal(null);
    try {
      const documents: unknown = JSON.parse(await file.text());
      const compared = await compareMeasurements(result, documents);
      if (receipts.current === file) setComparison(compared);
    } catch (caught) {
      if (receipts.current === file) setRefusal(failureText(caught));
    }
  }

  return <>
    <p>
      Saved run of the cohort {result.cohort.name} (result {result.result_sha256.slice(0, 16)}…).
      {" "}Export, replay and comparison use this saved run, also after another file is imported.
    </p>
    <table>
      <caption>Complete sweep trials</caption>
      <thead><tr>{["Model", "Parameters", "Metric / unit", "Status", "Samples / split / value"].map((heading) => <th key={heading} scope="col">{heading}</th>)}</tr></thead>
      <tbody>{result.trials.map((trial) => <tr key={trial.trial_sha256}>
        <th scope="row">{trial.model}</th>
        <td>{Object.entries(trial.parameters).map(([name, value]) => `${name}=${value}`).join(", ")}</td>
        <td>{trial.metric.kind} / {trial.metric.unit}</td>
        <td>{trial.status}{trial.rejected_constraints.length > 0 && ` (${trial.rejected_constraints.join(", ")})`}</td>
        <td>{trial.samples.map((sample) => `${sample.sample}: ${sample.split} ${sample.failed ? "failed" : sample.value?.toPrecision(5)}`).join("; ")}</td>
      </tr>)}</tbody>
    </table>
    <ul aria-label="Training-only model selection">{result.selection.map((row) => <li key={row.model}>
      {row.model}: {row.training_metric === undefined ? row.reason : `training metric ${row.training_metric.toPrecision(5)}`}
    </li>)}</ul>
    <p>{result.measurement_status}</p>
    <button type="button" onClick={() => {
      downloadBrowserArtefact(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }), "cohort-result.json");
    }}>Export full cohort result</button>{" "}
    <button type="button" disabled={replaying} onClick={() => { void replay(); }}>Replay full cohort</button>
    <p>Hardware tradeoffs require comparable externally acquired receipts. Simulation steps are never converted to energy.</p>
    <label htmlFor="measurement-import">Import measurement receipts JSON</label>{" "}
    <input id="measurement-import" type="file" accept=".json,application/json" onChange={(event) => {
      const file = event.target.files?.[0]; event.target.value = "";
      if (file !== undefined) void compare(file);
    }} />
    <div role="status" aria-label="Cohort result status">
      {verdict !== null && <p>{verdict}</p>}{refusal !== null && <p>{refusal}</p>}
    </div>
    {comparison !== null && <div aria-label="Measured tradeoffs">
      <p>{comparison.custody}</p>
      {!comparison.comparable ? <p>No frontier: {comparison.reason}</p> : <table>
        <caption>Comparable supplied measurements (all axes minimised)</caption>
        <thead><tr>{["Model", `Holdout error (${comparison.metric?.unit ?? ""})`, "Latency (ms)", `Resources (${comparison.contract?.resource_unit ?? ""})`, "Energy (J)", "Nondominated"].map((heading) => <th key={heading} scope="col">{heading}</th>)}</tr></thead>
        <tbody>{comparison.rows.map((row) => <tr key={row.trial_sha256}><th scope="row">{row.model}</th>
          <td>{row.holdout_error}</td><td>{row.latency_ms}</td><td>{row.resources}</td><td>{row.energy_j}</td><td>{row.nondominated ? "yes" : "no"}</td></tr>)}</tbody>
      </table>}
    </div>}
  </>;
}

/**
 * Execute complete imported protocols, preserving all trial outcomes and receipts.
 *
 * @returns The cohort workbench.
 */
export default function CohortPanel() {
  const [cohort, setCohort] = useState<{ document: unknown } | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const picked = useRef<File | null>(null);
  const task = useLaboratoryJob<CohortResult>("sc-studio-cohort-job");
  const cancel = task.cancel;
  const result = task.result;

  /**
   * Parse a protocol before sending it through scientific admission.
   *
   * The file picked last is the one that counts. One that cannot be read leaves nothing to run: the
   * cohort picked before it is not what the person asked for any more.
   *
   * @param file - Complete versioned cohort document.
   */
  async function importDocument(file: File): Promise<void> {
    picked.current = file;
    let next: { document: unknown } | null = null, said: string;
    try {
      next = { document: JSON.parse(await file.text()) as unknown };
      said = `Imported ${file.name}; execution validates units, splits and budgets.`;
    } catch (caught) { said = failureText(caught); }
    if (picked.current !== file) return;
    setCohort(next); setMessage(said);
  }

  const run = cohort === null ? undefined : () => { void task.start(() => submitCohort(cohort.document)); };

  return <section aria-label="Experiment cohorts">
    <h3>Experiment cohorts</h3>
    <p>Compare models over the same explicit input and noise samples. Sweep values, acquisition groups,
      training selection and held-out metrics are preserved in the full experiment document.</p>
    <label htmlFor="cohort-import">Import experiment cohort JSON</label>{" "}
    <input id="cohort-import" type="file" accept=".json,application/json" onChange={(event) => {
      const file = event.target.files?.[0]; event.target.value = "";
      if (file !== undefined) void importDocument(file);
    }} />
    <button type="button" disabled={run === undefined || task.busy} onClick={run}>Run cohort</button>
    {cancel !== null && <button type="button" onClick={() => { void cancel(); }}>Cancel cohort</button>}
    <div role="status" aria-label="Cohort status">
      {task.id !== null && <p>Background cohort: {task.status} ({task.id})</p>}
      {message !== null && <p>{message}</p>}{task.error !== null && <p>{task.error}</p>}
    </div>
    {result !== null && <CohortResultView result={result} />}
  </section>;
}
