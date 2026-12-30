// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Recoverable candidate job observation

import { useCallback, useEffect, useRef, useState } from "react";
import { cancelCandidateJob, getCandidateJob, listCandidateJobs } from "./api/candidatesApi";
import { bindCandidateJobObservation, candidateJobActive, type CandidateJob, type CandidateJobReceipt } from "./candidateJobs";
import { failureText } from "./failureText";

/**
 * Recover server history and observe one selected job without resubmitting it.
 *
 * History survives browser restarts in the server ledger. Transport failures
 * stop automatic observation and expose an explicit retry; they never start
 * another calculation or turn an unobserved job into a failed calculation.
 *
 * @returns History, selection, observation errors and explicit user actions.
 */
export function useCandidateJobs() {
  const [history, setHistory] = useState<CandidateJob[]>([]);
  const [selected, setSelected] = useState<CandidateJob | null>(null);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [observationError, setObservationError] = useState<string | null>(null);
  const [refreshToken, setRefreshToken] = useState(0);
  const mounted = useRef(false);
  const selection = useRef(0);
  const pendingHistory = useRef<Map<string, CandidateJob> | null>(null);

  const refresh = useCallback((): void => { setRefreshToken((value) => value + 1); }, []);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; selection.current += 1; };
  }, []);

  useEffect(() => {
    // A list snapshot may already be in flight when a detail request sees completion.
    const finished = new Map<string, CandidateJob>();
    pendingHistory.current = finished;
    void listCandidateJobs().then((jobs) => {
      if (pendingHistory.current !== finished) return;
      const rows = jobs.map((row) => {
        const newer = finished.get(row.job_id);
        return newer && candidateJobActive(row) ? bindCandidateJobObservation(row, newer) : row;
      });
      pendingHistory.current = null;
      setHistory(rows);
      setHistoryError(null);
    }).catch((failure: unknown) => {
      if (pendingHistory.current !== finished) return;
      pendingHistory.current = null;
      setHistoryError(`Could not load candidate history: ${failureText(failure)}`);
    });
    return () => { pendingHistory.current = null; };
  }, [refreshToken]);

  const observe = useCallback((job: CandidateJob): void => {
    setSelected(job);
    const summary = { ...job, result: null };
    if (!candidateJobActive(job)) pendingHistory.current?.set(job.job_id, summary);
    setHistory((jobs) => jobs.map((row) =>
      row.job_id === job.job_id && candidateJobActive(row) ? summary : row));
  }, []);

  const select = useCallback(async (jobId: string): Promise<void> => {
    const expected = selected?.job_id === jobId ? selected : history.find((job) => job.job_id === jobId);
    const generation = ++selection.current;
    setSelected(null);
    setObservationError(null);
    try {
      const observed = await getCandidateJob(jobId);
      const job = expected === undefined ? observed : bindCandidateJobObservation(expected, observed);
      if (mounted.current && generation === selection.current) observe(job);
    } catch (failure) {
      if (mounted.current && generation === selection.current) setObservationError(`Could not observe candidate job: ${failureText(failure)}`);
    }
  }, [history, selected, observe]);

  useEffect(() => {
    if (selected === null || !candidateJobActive(selected)) return;
    let disposed = false;
    const generation = selection.current;
    const timer = window.setTimeout(() => {
      void getCandidateJob(selected.job_id).then((observed) => {
        const job = bindCandidateJobObservation(selected, observed);
        if (!disposed && generation === selection.current) {
          observe(job);
          setObservationError(null);
        }
      }).catch((failure: unknown) => {
        if (!disposed && generation === selection.current) setObservationError(`Observation stopped; refresh to retry: ${failureText(failure)}`);
      });
    }, 400);
    return () => { disposed = true; window.clearTimeout(timer); };
  }, [selected, refreshToken, observe]);

  const accept = useCallback((receipt: CandidateJobReceipt): void => {
    selection.current += 1;
    setSelected(receipt.job);
    setObservationError(null);
    refresh();
  }, [refresh]);

  const cancel = useCallback(async (): Promise<void> => {
    if (selected === null || !candidateJobActive(selected)) return;
    const generation = ++selection.current;
    try {
      const job = bindCandidateJobObservation(selected, await cancelCandidateJob(selected.job_id));
      if (mounted.current && generation === selection.current) {
        observe(job); setObservationError(null); refresh();
      }
    } catch (failure) {
      if (mounted.current && generation === selection.current) setObservationError(`Could not request cancellation: ${failureText(failure)}`);
    }
  }, [selected, refresh, observe]);

  return { history, selected, error: observationError ?? historyError, refresh, select, accept, cancel };
}
