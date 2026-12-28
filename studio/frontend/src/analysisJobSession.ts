// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Analysis job timer/API session lifecycle

/**
 * The submit-and-poll loop for one analysis job.
 *
 * Two things make this more than a loop. **Generations**: every start bumps a
 * counter, and a response that comes back under an old generation is dropped,
 * so a reader who starts a second job never sees the first one's result
 * arrive. **Disposal**: the session can be thrown away mid-flight, and every
 * point after an `await` checks that before publishing anything.
 *
 * Polling stops as soon as the job stops. There is no maximum attempt count:
 * the server's own timeout is what ends a job that never finishes, and
 * inventing a second, shorter deadline here would report a running job as
 * failed. For the same reason a question that got no answer is asked again,
 * less often each time (`jobPolling.ts`); only a refusal ends the watching, and
 * then the page says that the job may still be running.
 *
 * What to show is decided in `analysisJob.ts`; this module owns only timers,
 * generations and disposal.
 */

import type {
  AnalysisJobReceipt,
  AnalysisJobRequestBody,
  StudioJobRecord,
} from "./api/client";
import {
  canSubmitAnalysisJob,
  initialAnalysisJobState,
  isAnalysisJobBusy,
  reduceAnalysisJob,
  type AnalysisJobEvent,
  type AnalysisJobViewState,
} from "./analysisJob";
import { lostPollText, nextPollWait, pollWasLost, refusedPollText } from "./jobPolling";
import { errorText } from "./failureText";

/** The two routes a session needs: submit one job, then ask about it. */
export interface AnalysisJobApi {
  fetchJob: (statusRoute: string) => Promise<StudioJobRecord>;
  submit: (request: AnalysisJobRequestBody) => Promise<AnalysisJobReceipt>;
}

/**
 * What a session may be given instead of its defaults. The timer functions are
 * injectable so a test can run a poll loop without waiting for it.
 */
export interface AnalysisJobSessionOptions {
  api: AnalysisJobApi;
  clearTimeoutFn?: typeof clearTimeout;
  onChange?: (state: AnalysisJobViewState) => void;
  pollIntervalMs?: number;
  setTimeoutFn?: typeof setTimeout;
}

/**
 * A running session: read its state, start a job, or throw it away. Disposing
 * stops the timers and silences every response still in flight.
 */
export interface AnalysisJobSession {
  dispose: () => void;
  getState: () => AnalysisJobViewState;
  startJob: (request: AnalysisJobRequestBody) => Promise<void>;
}

/**
 * Start a session that can run one analysis job at a time.
 *
 * @param options - The API, the poll interval, where to report state, and the
 *   timer functions -- replaceable so a test can drive the clock.
 * @returns The session. `startJob` resolves when the job has been submitted
 *   and its first poll answered, not when the job finishes; the rest arrives
 *   through `onChange`.
 */
export function createAnalysisJobSession(
  options: AnalysisJobSessionOptions,
): AnalysisJobSession {
  const pollIntervalMs = options.pollIntervalMs ?? 500;
  const setTimeoutFn = options.setTimeoutFn ?? setTimeout;
  const clearTimeoutFn = options.clearTimeoutFn ?? clearTimeout;
  let state = initialAnalysisJobState();
  let disposed = false;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let generation = 0;

  // An observer can dispose this session or start the next job synchronously.
  // Return the state produced by this event, even if the observer replaced it.
  const apply = (event: AnalysisJobEvent) => {
    const next = reduceAnalysisJob(state, event);
    state = next;
    options.onChange?.(next);
    return next;
  };

  const stopPolling = () => {
    if (timer !== null) {
      clearTimeoutFn(timer);
      timer = null;
    }
  };

  // Both the first read and every scheduled read cross the same two boundaries.
  // Disposal advances the generation, including during a synchronous notification.
  const poll = async (gen: number, jobId: string, route: string, lostBefore = 0): Promise<void> => {
    if (gen !== generation) return;
    let event: AnalysisJobEvent;
    try {
      event = { type: "poll", record: await options.api.fetchJob(route) };
    } catch (error: unknown) {
      const reason = errorText(error, "no reason was given");
      event = pollWasLost(error) ? { type: "poll_lost", message: lostPollText(reason) }
        : { type: "poll_refused", message: refusedPollText("The analysis", jobId, reason) };
    }
    if (gen !== generation) return;
    const next = apply(event);
    if (isAnalysisJobBusy(next.phase) && gen === generation) {
      const lost = event.type === "poll_lost" ? lostBefore + 1 : 0;
      timer = setTimeoutFn(() => {
        timer = null;
        void poll(gen, jobId, route, lost);
      }, nextPollWait(pollIntervalMs, lost));
    }
  };

  return {
    dispose: () => {
      disposed = true;
      generation += 1;
      stopPolling();
    },
    getState: () => state,
    startJob: async (request) => {
      if (disposed || !canSubmitAnalysisJob(state)) return;
      const gen = ++generation;
      stopPolling();
      apply({ type: "submit_started", analysis: request.analysis });
      if (gen !== generation) return;

      let event: AnalysisJobEvent;
      try {
        event = { type: "submit_succeeded", receipt: await options.api.submit(request) };
      } catch (error: unknown) {
        event = { type: "submit_failed", message: errorText(error, "The analysis could not be started.") };
      }
      if (gen !== generation) return;
      // Only a validated receipt supplies a job and its route. A refusal or
      // malformed receipt clears both, so neither can revive an earlier job.
      const { jobId, statusRoute } = apply(event);
      if (jobId !== null && statusRoute !== null) await poll(gen, jobId, statusRoute);
    },
  };
}
