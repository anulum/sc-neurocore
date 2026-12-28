// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Model Browser async model-scan job policy (outside UI)

/**
 * Scanning the whole model catalogue, as a state machine.
 *
 * A scan runs every model in the catalogue and reports how each behaves. It
 * takes long enough to be a job rather than a request, so the shape here is
 * the same as the analysis job's: submit, poll, stop when it stops.
 *
 * The phases separate the server's verdict on the job -- `failed`,
 * `cancelled`, `timed_out` -- from this build's verdict on the answer,
 * `malformed`. A scan that completes and returns something that is not a scan
 * result is not a failed scan; it is a server to fix, and the reader should be
 * told which they have.
 *
 * A scan's own failures are not job failures. A model that could not be run is
 * reported inside the result as a failed model with its reason, and the job
 * still completes: one broken model in a catalogue of hundreds should not cost
 * the reader the other results.
 */

import type {
  ModelBehavior,
  ModelScanJobReceipt,
  ModelScanMetadata,
  ModelScanResponse,
  StudioJobRecord,
} from "./api/client";
import {
  validateModelScanJobReceipt,
  validateModelScanJobResult,
  validateModelScanPollRecord,
} from "./modelScanJobValidation";
import { lostPollText, nextPollWait, pollWasLost, refusedPollText } from "./jobPolling";
import { jobWithoutResultText } from "./jobWithoutResult";
import { errorText } from "./failureText";

export { validateModelScanJobResult } from "./modelScanJobValidation";

/**
 * Where a scan is. `failed`, `cancelled` and `timed_out` are the server's
 * verdicts on the job; `malformed` is this build's verdict on the answer.
 * `unread` is no verdict: the service did not tell the state, and the scan may
 * still be running.
 */
export type ModelScanJobPhase =
  | "idle"
  | "submitting"
  | "pending"
  | "running"
  | "completed"
  | "failed"
  | "cancelled"
  | "timed_out"
  | "interrupted"
  | "unknown"
  | "unread"
  | "malformed";

/** Everything the control needs: where the scan is, and what it found. */
export interface ModelScanJobViewState {
  behaviors: Record<string, ModelBehavior>;
  error: string | null;
  jobId: string | null;
  phase: ModelScanJobPhase;
  scanMetadata: ModelScanMetadata | null;
  statusRoute: string | null;
}

/** Everything that can happen to a scan while the reader watches it. */
export type ModelScanJobEvent =
  | { type: "submit_started" }
  | { type: "submit_succeeded"; receipt: ModelScanJobReceipt }
  | { type: "submit_failed"; message: string }
  | { type: "poll"; record: StudioJobRecord }
  | { type: "poll_lost"; message: string }
  | { type: "poll_refused"; message: string };

/** The phases in which a scan is still going. */
const BUSY_PHASES: ReadonlySet<ModelScanJobPhase> = new Set([
  "submitting",
  "pending",
  "running",
  "unknown",
]);

/**
 * The state before any scan has been started.
 *
 * @returns The idle state.
 */
export function initialModelScanJobState(): ModelScanJobViewState {
  return {
    behaviors: {},
    error: null,
    jobId: null,
    phase: "idle",
    scanMetadata: null,
    statusRoute: null,
  };
}

/**
 * Whether a scan is still going.
 *
 * @param phase - The phase.
 * @returns Whether a submit or a poll is in flight. This is what stops a
 *   second click starting a second scan of the whole catalogue.
 */
export function isModelScanJobBusy(phase: ModelScanJobPhase): boolean {
  return BUSY_PHASES.has(phase);
}

/**
 * Whether a new scan may be started.
 *
 * @param state - The current state.
 * @returns Whether the control is free. A finished scan -- however it finished
 *   -- may be replaced.
 */
export function canSubmitModelScanJob(state: ModelScanJobViewState): boolean {
  return !isModelScanJobBusy(state.phase);
}

/**
 * Answer a click on the scan control.
 *
 * The control is disabled while a scan runs, and the session refuses a second
 * start. This check stands between the two, so a click that still arrives asks
 * the session for nothing.
 *
 * @param scan - Whether a scan may be started, and how to start one.
 */
export function startScanWhenPermitted(scan: { canSubmit: boolean; startScan: () => void }): void {
  if (scan.canSubmit) scan.startScan();
}

/**
 * Name a phase for the control's button.
 *
 * The idle label is `Scan` rather than `idle`, because the control is a button
 * and its label is what it will do, not what it is doing.
 *
 * @param phase - The phase.
 * @returns Its label.
 */
export function modelScanJobPhaseLabel(phase: ModelScanJobPhase): string {
  switch (phase) {
    case "idle":
      return "Scan";
    case "submitting":
      return "submitting";
    case "pending":
      return "pending";
    case "running":
      return "running";
    case "completed":
      return "Scanned";
    case "failed":
      return "failed";
    case "cancelled":
      return "cancelled";
    case "timed_out":
      return "timed_out";
    case "interrupted":
      return "interrupted";
    case "unknown":
      return "unknown";
    case "unread":
      return "state not read";
    case "malformed":
      return "invalid";
  }
}

/** What the page calls this job. */
const JOB = "The scan";

/**
 * Reduce a server error to something safe to show.
 *
 * Absolute paths under the deployment's own directories are replaced with
 * `[path]`: the message was written for an operator reading a log, and the
 * browser shows it to whoever opened the panel.
 *
 * @param raw - The server's message.
 * @returns The message to show, or that there was none when it was blank.
 */
function publicErrorMessage(raw: string | null | undefined): string {
  const trimmed = raw?.trim() ?? "";
  if (trimmed.length === 0) {
    return jobWithoutResultText(JOB, "failed");
  }
  // Strip absolute/home paths if a backend ever leaks them.
  return trimmed.replace(/\/(?:home|media|tmp|var)\/[^\s"']+/g, "[path]");
}

/**
 * Index a scan's models by name, for the browser to look them up.
 *
 * @param payload - The validated scan result.
 * @returns The models, keyed by name.
 */
function behaviorsFromPayload(payload: ModelScanResponse): Record<string, ModelBehavior> {
  const map: Record<string, ModelBehavior> = {};
  // No guard on the entries: `validateModelScanJobResult` has already refused
  // a payload whose models are not models, so a check here would be a second
  // opinion on a question already settled.
  for (const model of payload.models) {
    map[model.name] = model;
  }
  return map;
}

/**
 * Apply one event to the state.
 *
 * @param state - Where the scan was.
 * @param event - What happened.
 * @returns Where the scan is now. A transition that clears the results
 *   says so, rather than leaving the previous scan's models beside a new
 *   phase.
 */
export function reduceModelScanJob(
  state: ModelScanJobViewState,
  event: ModelScanJobEvent,
): ModelScanJobViewState {
  switch (event.type) {
    case "submit_started":
      if (!canSubmitModelScanJob(state)) {
        return state;
      }
      return {
        behaviors: {},
        error: null,
        jobId: null,
        phase: "submitting",
        scanMetadata: null,
        statusRoute: null,
      };
    case "submit_failed":
      return {
        ...state,
        behaviors: {},
        error: publicErrorMessage(event.message),
        jobId: null,
        phase: "failed",
        scanMetadata: null,
        statusRoute: null,
      };
    case "submit_succeeded": {
      const validatedReceipt = validateModelScanJobReceipt(event.receipt);
      if (!validatedReceipt.ok) {
        return {
          behaviors: {},
          error: validatedReceipt.error,
          jobId: null,
          phase: "malformed",
          scanMetadata: null,
          statusRoute: null,
        };
      }
      const receipt = validatedReceipt.value;
      const initialStatus = receipt.job.status;
      const phase: ModelScanJobPhase =
        initialStatus === "running" ? "running" : "pending";
      return {
        behaviors: {},
        error: null,
        jobId: receipt.job_id,
        phase,
        scanMetadata: null,
        statusRoute: receipt.status_route,
      };
    }
    case "poll_lost":
      return { ...state, error: publicErrorMessage(event.message), phase: "unknown" };
    case "poll_refused":
      return {
        ...state,
        behaviors: {},
        error: publicErrorMessage(event.message),
        phase: "unread",
        scanMetadata: null,
      };
    case "poll": {
      const bound = validateModelScanPollRecord(event.record, state.jobId);
      if (!bound.ok) {
        return {
          ...state,
          behaviors: {},
          error: bound.error,
          phase: "malformed",
          scanMetadata: null,
        };
      }
      const record = bound.value;
      const status = record.status;
      if (status === "pending") {
        return { ...state, phase: "pending", error: null };
      }
      if (status === "running" || status === "cancelling") {
        return { ...state, phase: "running", error: null };
      }
      if (status === "failed") {
        return {
          ...state,
          behaviors: {},
          error: publicErrorMessage(record.error),
          phase: "failed",
          scanMetadata: null,
        };
      }
      if (status === "cancelled") {
        return {
          ...state,
          behaviors: {},
          error: jobWithoutResultText(JOB, "cancelled"),
          phase: "cancelled",
          scanMetadata: null,
        };
      }
      if (status === "timed_out") {
        return {
          ...state,
          behaviors: {},
          error: jobWithoutResultText(JOB, "timed_out"),
          phase: "timed_out",
          scanMetadata: null,
        };
      }
      if (status === "interrupted" || status === "unknown") {
        return {
          ...state,
          behaviors: {},
          error: jobWithoutResultText(JOB, status),
          phase: status,
          scanMetadata: null,
        };
      }
      // Every other status has returned by now, so the record is completed.
      // There used to be a further `status === "completed"` test and a
      // `model_scan_job_status_unknown` fallback beneath it. The fallback was
      // unreachable: the poll record is validated against the contract's own
      // status list before it gets here, so an unknown status is refused there
      // and never reaches this reducer.
      const validated = validateModelScanJobResult(record.result);
      if (!validated.ok) {
        return {
          ...state,
          behaviors: {},
          error: validated.error,
          phase: "malformed",
          scanMetadata: null,
        };
      }
      return {
        ...state,
        behaviors: behaviorsFromPayload(validated.value),
        error: null,
        phase: "completed",
        scanMetadata: validated.value.scan_metadata,
      };
    }
  }
}

/** The two routes a scan needs: submit one, then ask about it. */
export interface ModelScanJobApi {
  fetchJob: (statusRoute: string) => Promise<StudioJobRecord>;
  submit: () => Promise<ModelScanJobReceipt>;
}

/**
 * What a session may be given instead of its defaults. The timer functions are
 * injectable so a test can run a poll loop without waiting for it.
 */
export interface ModelScanJobSessionOptions {
  api: ModelScanJobApi;
  clearTimeoutFn?: typeof clearTimeout;
  onChange?: (state: ModelScanJobViewState) => void;
  pollIntervalMs?: number;
  setTimeoutFn?: typeof setTimeout;
}

/**
 * A running session: read its state, start a scan, or throw it away. Disposing
 * stops the timers and silences every response still in flight.
 */
export interface ModelScanJobSession {
  dispose: () => void;
  getState: () => ModelScanJobViewState;
  startScan: () => Promise<void>;
}

/**
 * Start a session that can run one catalogue scan at a time.
 *
 * Generations are how a stale answer is dropped: every start bumps a
 * counter, and a response returning under an old one is discarded, so a
 * reader who starts a second scan never sees the first one's results
 * arrive.
 *
 * @param options - The API, the poll interval, where to report state, and
 *   the timer functions.
 * @returns The session.
 */
export function createModelScanJobSession(
  options: ModelScanJobSessionOptions,
): ModelScanJobSession {
  const pollIntervalMs = options.pollIntervalMs ?? 500;
  const setTimeoutFn = options.setTimeoutFn ?? setTimeout;
  const clearTimeoutFn = options.clearTimeoutFn ?? clearTimeout;
  let state = initialModelScanJobState();
  let disposed = false;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let generation = 0;

  // Every notification can synchronously dispose this session or start a
  // replacement after a terminal result. Check ownership again before I/O.
  const owns = (gen: number): boolean => !disposed && gen === generation;
  const apply = (event: ModelScanJobEvent) => {
    state = reduceModelScanJob(state, event);
    options.onChange?.(state);
  };

  const poll = async (gen: number, jobId: string, route: string, lostBefore = 0): Promise<void> => {
    let event: ModelScanJobEvent;
    try {
      event = { type: "poll", record: await options.api.fetchJob(route) };
    } catch (error: unknown) {
      const reason = errorText(error, "no reason was given");
      event = pollWasLost(error) ? { type: "poll_lost", message: lostPollText(reason) }
        : { type: "poll_refused", message: refusedPollText(JOB, jobId, reason) };
    }
    if (!owns(gen)) return;
    apply(event);
    if (owns(gen) && isModelScanJobBusy(state.phase)) {
      const lost = event.type === "poll_lost" ? lostBefore + 1 : 0;
      timer = setTimeoutFn(() => {
        timer = null;
        if (owns(gen)) void poll(gen, jobId, route, lost);
      }, nextPollWait(pollIntervalMs, lost));
    }
  };

  return {
    dispose: () => {
      disposed = true;
      if (timer !== null) {
        clearTimeoutFn(timer);
        timer = null;
      }
    },
    getState: () => state,
    startScan: async () => {
      if (disposed || !canSubmitModelScanJob(state)) return;
      const gen = ++generation;
      apply({ type: "submit_started" });
      if (!owns(gen)) return;
      let receipt: ModelScanJobReceipt;
      try {
        receipt = await options.api.submit();
      } catch (error: unknown) {
        if (owns(gen)) {
          const message = errorText(error, "The scan could not be started.");
          apply({ type: "submit_failed", message });
        }
        return;
      }
      if (!owns(gen)) return;
      apply({ type: "submit_succeeded", receipt });
      const { jobId, statusRoute } = state;
      if (owns(gen) && jobId !== null && statusRoute !== null) await poll(gen, jobId, statusRoute);
    },
  };
}
