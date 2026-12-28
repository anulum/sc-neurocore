// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Recoverable owned laboratory job lifecycle

import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { StudioRequestError } from "./api/http";
import { cancelLaboratoryJob, laboratoryJob, type LaboratorySubmission } from "./api/fitsApi";
import { failureText } from "./failureText";
import { jobWithoutResultText } from "./jobWithoutResult";

const TERMINAL_JOB_STATUSES = new Set([
  "completed",
  "failed",
  "cancelled",
  "timed_out",
  "interrupted",
]);

/** The state of a job whose supervisor the service cannot reach; it may still come to any end. */
const UNKNOWN = "unknown";

/** Milliseconds between two questions about a job. */
const ASK_AGAIN_MS = 400;

/** The same for a job of an unknown state, which can last until another machine is back. */
const ASK_AGAIN_UNKNOWN_MS = 5_000;

/**
 * Whether a job is known to be under way, so that it can be cancelled and holds back the next one.
 *
 * @param status - Its last observed state.
 * @returns Whether it is; a job of an unknown state would hold back the laboratory for as long as nobody knows more.
 */
function isUnderWay(status: string): boolean {
  return !TERMINAL_JOB_STATUSES.has(status) && status !== UNKNOWN;
}

/** Admission shared by every mount of the same workbench. */
interface LaboratorySubmissionState {
  pending: boolean;
  error: { receipt: string | null; message: string } | null;
}

/** Last observation, bound to the receipt being polled. */
interface ObservedLaboratoryJob<T> {
  id: string;
  status: string;
  result: T | null;
  error: string | null;
}

const idleSubmission: LaboratorySubmissionState = { pending: false, error: null };
const submissions = new Map<string, LaboratorySubmissionState>();
const views = new Map<string, number>();
const receiptEvents = new EventTarget();

/**
 * Publish admission and receipt changes to every mounted workbench.
 *
 * @param storageKey - Workbench whose receipt changed.
 * @param submission - Admission state after the change.
 */
function publishSubmission(storageKey: string, submission: LaboratorySubmissionState): void {
  submissions.set(storageKey, submission);
  receiptEvents.dispatchEvent(new Event(storageKey));
}

/** Actual server-owned task state and workbench actions. */
interface LaboratoryState<T> {
  id: string | null; status: string; result: T | null; error: string | null; busy: boolean;
  start: (submit: () => Promise<LaboratorySubmission>) => Promise<void>;
  cancel: (() => Promise<void>) | null;
}

/**
 * Poll one submitted task and recover its identity when the panel is reopened.
 *
 * A task that has ended is asked about no more. One whose state the service cannot tell may still end well: it is
 * asked about at longer intervals, and does not keep a person from starting another one.
 *
 * @param storageKey - Session-specific key for this independent workbench.
 * @returns Actual job status, result and submission/cancellation operations.
 */
export function useLaboratoryJob<T>(storageKey: string): LaboratoryState<T> {
  const subscribe = useCallback((notify: () => void) => {
    receiptEvents.addEventListener(storageKey, notify);
    views.set(storageKey, (views.get(storageKey) ?? 0) + 1);
    return () => {
      receiptEvents.removeEventListener(storageKey, notify);
      const remaining = Number(views.get(storageKey)) - 1;
      if (remaining === 0) views.delete(storageKey);
      else views.set(storageKey, remaining);
      // A refused admission left no job to return to: forget it with its last view.
      const settled = submissions.get(storageKey);
      if (remaining === 0 && settled !== undefined && !settled.pending && settled.error?.receipt === null) {
        submissions.delete(storageKey);
      }
    };
  }, [storageKey]);
  const id = useSyncExternalStore(subscribe, () => sessionStorage.getItem(storageKey));
  const submission = useSyncExternalStore(
    subscribe, () => submissions.get(storageKey) ?? idleSubmission,
  );
  const [observedJob, setObservedJob] = useState<ObservedLaboratoryJob<T> | null>(null);
  useEffect(() => {
    if (id === null) return;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      let pause = ASK_AGAIN_MS;
      try {
        const record = await laboratoryJob<T>(id);
        if (disposed) return;
        if (record.job_id !== id) throw new Error("The response belongs to a different job.");
        const unknown = record.status === UNKNOWN;
        setObservedJob({
          id, status: record.status, result: record.result,
          error: unknown ? jobWithoutResultText("The job", UNKNOWN) : record.error,
        });
        if (TERMINAL_JOB_STATUSES.has(record.status)) return;
        if (unknown) pause = ASK_AGAIN_UNKNOWN_MS;
      } catch (caught) {
        if (disposed) return;
        const unavailable = caught instanceof StudioRequestError && [401, 403, 404].includes(caught.status);
        setObservedJob({
          id,
          status: unavailable ? "unavailable" : "status unavailable; retrying",
          result: null,
          error: failureText(caught),
        });
        if (unavailable) return;
      }
      timer = setTimeout(() => { void poll(); }, pause);
    };
    void poll();
    return () => { disposed = true; if (timer !== undefined) clearTimeout(timer); };
  }, [id]);

  /**
   * Keep admission state shared until the actual receipt is available.
   *
   * @param submit - API call returning the actual job receipt.
   */
  async function start(submit: () => Promise<LaboratorySubmission>): Promise<void> {
    if (submissions.get(storageKey)?.pending) return;
    publishSubmission(storageKey, { pending: true, error: null });
    try {
      const receipt = await submit();
      sessionStorage.setItem(storageKey, receipt.job_id);
      publishSubmission(storageKey, idleSubmission);
    } catch (caught) {
      // A request may settle after its final subscriber has already gone.
      if (id === null && !views.has(storageKey)) {
        submissions.delete(storageKey);
        return;
      }
      publishSubmission(storageKey, {
        pending: false,
        error: { receipt: id, message: failureText(caught) },
      });
    }
  }

  const current = observedJob?.id === id ? observedJob : null;
  const status = current?.status ?? (id === null ? "idle" : "recovering");
  const admissionError = submission.error?.receipt === id ? submission.error.message : null;
  const hasActiveJob = id !== null && isUnderWay(status) && status !== "unavailable";

  /** Let the status reader report progress and preserve any terminal observation. */
  const cancel = !submission.pending && hasActiveJob && current !== null ? async () => {
    try {
      await cancelLaboratoryJob(current.id);
    } catch (caught) {
      setObservedJob((job) => job?.id === current.id && isUnderWay(job.status)
        ? { ...job, error: failureText(caught) } : job);
    }
  } : null;

  return {
    id,
    status,
    result: !submission.pending && admissionError === null && current?.status === "completed"
      ? current.result : null,
    error: submission.pending ? null : admissionError ?? current?.error ?? null,
    busy: submission.pending || hasActiveJob,
    start,
    cancel,
  };
}
