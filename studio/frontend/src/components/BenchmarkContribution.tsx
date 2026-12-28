// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Contributing a benchmark measurement, with a preview and consent

import { useEffect, useRef, useState } from "react";
import { benchmarkContributionBody } from "../api/benchmarksApi";
import {
  contributeBenchmark,
  fetchDatabank,
  runBenchmark,
  StudioRequestError,
  type BenchmarkSubmission,
  type DatabankLeaderboard,
} from "../api/client";
import { failureText } from "../failureText";
import FailureNote from "./FailureNote";

/** Where a contribution stands. A refusal is certain; without a clear answer nobody knows whether it was saved. */
interface Consent {
  phase: "ready" | "sending" | "saved" | "refused" | "unconfirmed";
  /** Why it was not saved, or why nobody knows. */
  reason: string | null;
}

/**
 * Read the service's acknowledgement before the consent preview is taken away.
 *
 * @param receipt - Untrusted JSON returned by the contribution endpoint.
 * @returns Saved only for an explicit boolean confirmation.
 */
export function contributionStatus(receipt: unknown): Consent {
  return typeof receipt === "object" && receipt !== null && "stored" in receipt && receipt.stored === true
    ? { phase: "saved", reason: null }
    : { phase: "unconfirmed", reason: "The service did not say that it was saved." };
}

/**
 * Tell a refusal, which saved nothing, from a failure after which nobody knows.
 *
 * @param failure - What the request failed with.
 * @returns Refused for an answer that blames the request, unconfirmed for anything else.
 */
export function contributionFailure(failure: unknown): Consent {
  return {
    phase: failure instanceof StudioRequestError && failure.status < 500 ? "refused" : "unconfirmed",
    reason: failureText(failure),
  };
}

/**
 * Exactly what a contribution would send, as text.
 *
 * Shown before contributing rather than described, because a submission
 * carries environment details and the reader is entitled to see them first.
 *
 * @param submission - The entire measurement returned by the benchmark.
 * @param handle - Current optional attribution.
 * @returns The full request before the user chooses to send it.
 */
export function contributionPreview(submission: BenchmarkSubmission, handle: string): string {
  return JSON.stringify(benchmarkContributionBody(submission, handle), null, 1);
}

/**
 * One measurement of this machine, backend by backend.
 *
 * @param props - The measurement.
 * @param props.result - What the service measured.
 * @returns The bars and what they were measured on.
 */
export function Measurement({ result }: { result: BenchmarkSubmission }) {
  const max = Math.max(...result.backends.map((b) => b.speedup_over_python), 1);
  return (
    <div style={{ display: "grid", gap: 3, marginBottom: 8 }}>
      {result.backends.map((b) => (
        <div key={b.backend} style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "var(--fs-body)" }}>
          <span style={{ width: 56, fontFamily: "var(--font-mono)" }}>{b.backend}</span>
          <div style={{ flex: 1, background: "var(--bg-tertiary)", borderRadius: 2, height: 13 }}>
            <div style={{
              width: `${(b.speedup_over_python / max) * 100}%`, height: "100%",
              background: "var(--success)", borderRadius: 2, minWidth: 2,
            }} />
          </div>
          <span style={{ width: 96, textAlign: "right", fontFamily: "var(--font-mono)" }}>
            {b.speedup_over_python.toFixed(1)}× · {b.median_call_ms.toFixed(3)}ms
          </span>
        </div>
      ))}
      <div style={{ fontSize: "var(--fs-body)", color: "var(--text-muted)" }}>
        {result.environment.cpu} · {result.environment.os}
        {result.parity.bit_exact_all ? " · all bit-exact" : " · ⚠ parity differs"}
      </div>
    </div>
  );
}

/**
 * Run a benchmark, see exactly what a contribution would send, then send it.
 *
 * @returns The panel.
 */
export default function BenchmarkContribution() {
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<BenchmarkSubmission | null>(null);
  const [handle, setHandle] = useState("");
  const [consent, setConsent] = useState<Consent>({ phase: "ready", reason: null });
  const sending = consent.phase === "sending";
  /** Why the last run gave no result. */
  const [failure, setFailure] = useState<string | null>(null);
  const [board, setBoard] = useState<DatabankLeaderboard | null>(null);
  /** Why the databank could not be read the last time it was asked for. */
  const [boardFailure, setBoardFailure] = useState<string | null>(null);
  const boardTurn = useRef(0);

  /** Read the contributed databank. Only the latest answer counts, and what was read before stays on a failure. */
  function loadBoard() {
    boardTurn.current += 1;
    const turn = boardTurn.current;
    void fetchDatabank().then(
      (read) => ({ read, unread: null }),
      (reason: unknown) => ({ read: null, unread: failureText(reason) }),
    ).then(({ read, unread }) => {
      if (turn !== boardTurn.current) return;
      if (read !== null) setBoard(read);
      setBoardFailure(unread);
    });
  }
  useEffect(loadBoard, []);

  /** Measure this machine, without contributing the result. */
  function run() {
    setRunning(true);
    setConsent({ phase: "ready", reason: null });
    setResult(null);
    setFailure(null);
    void runBenchmark({ n_channels: 512, n_taps: 32, repeats: 12 })
      .then(setResult, (reason: unknown) => { setFailure(failureText(reason)); })
      .finally(() => { setRunning(false); });
  }

  /**
   * Submit one measurement while keeping the preview and attribution fixed.
   *
   * @param measurement - Result displayed when the contributor confirmed.
   */
  function contribute(measurement: BenchmarkSubmission) {
    setConsent({ phase: "sending", reason: null });
    contributeBenchmark(measurement, handle).then(
      (receipt) => {
        setConsent(contributionStatus(receipt));
        loadBoard();
      },
      (failure: unknown) => { setConsent(contributionFailure(failure)); },
    );
  }

  return (
    <div style={{ marginTop: 16, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
      <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 6 }}>
        <div style={{ fontSize: "var(--fs-body)", color: "var(--text-muted)" }}>
          Run the same kernel on <b>your</b> machine — optionally contribute to the databank
        </div>
        <button type="button" onClick={run} disabled={running || sending} style={{
          fontSize: "var(--fs-body)", padding: "2px 10px", cursor: running ? "wait" : "pointer",
          background: "var(--accent)", color: "var(--bg-primary)", border: "none",
          borderRadius: "var(--radius)", fontWeight: 600,
        }}>
          {running ? "running…" : "Run on my machine"}
        </button>
      </div>

      {failure !== null && <p role="alert">The benchmark gave no result: {failure}</p>}

      {result && <Measurement result={result} />}

      {result && consent.phase !== "saved" && (
        <details style={{ fontSize: "var(--fs-body)", color: "var(--text-secondary)" }}>
          <summary style={{ cursor: "pointer", color: "var(--accent)" }}>
            Contribute to the databank (opt-in) — review exactly what is sent
          </summary>
          <pre style={{
            maxHeight: 160, overflow: "auto", margin: "4px 0", padding: 6, fontSize: "var(--fs-meta)",
            background: "var(--bg-primary)", border: "1px solid var(--border)",
            borderRadius: "var(--radius)", whiteSpace: "pre-wrap",
          }}>{contributionPreview(result, handle)}</pre>
          <div style={{ fontSize: "var(--fs-meta)", color: "var(--text-muted)", marginBottom: 4 }}>
            No hostname, user, IP or machine-id is collected. The handle is optional.
          </div>
          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <input disabled={sending} value={handle} onChange={(e) => { setHandle(e.target.value); }}
              placeholder="handle (optional)" maxLength={40} style={{
                fontSize: "var(--fs-body)", padding: "2px 6px", flex: 1,
                background: "var(--bg-tertiary)", color: "var(--text-primary)",
                border: "1px solid var(--control-border)", borderRadius: "var(--radius)",
              }} />
            <button type="button" disabled={sending} onClick={() => { contribute(result); }} style={{
              fontSize: "var(--fs-body)", padding: "2px 10px", cursor: "pointer",
              background: "var(--bg-secondary)", color: "var(--text-secondary)",
              border: "1px solid var(--control-border)", borderRadius: "var(--radius)",
            }}>{sending ? "Sending…" : "Contribute"}</button>
          </div>
          {consent.phase === "refused" && (
            <FailureNote what="The service refused the contribution. Nothing was saved." reason={consent.reason} />
          )}
          {consent.phase === "unconfirmed" && (
            <FailureNote what="Contribution unconfirmed. Check the databank before trying again." reason={consent.reason} />
          )}
        </details>
      )}

      {consent.phase === "saved" && (
        <div role="status" style={{ fontSize: "var(--fs-body)", color: "var(--success)" }}>✓ contributed — thank you</div>
      )}

      {boardFailure !== null && (
        <p role="alert">
          The contributed measurements could not be read: {boardFailure}{" "}
          <button type="button" onClick={loadBoard}>Read them again</button>
        </p>
      )}

      {board && board.count > 0 && (
        <div style={{ marginTop: 8 }}>
          <div style={{ fontSize: "var(--fs-body)", color: "var(--text-muted)", marginBottom: 3 }}>
            Databank leaderboard ({board.count})
          </div>
          {board.entries.slice(0, 5).map((e, i) => (
            <div key={i} style={{ fontSize: "var(--fs-body)", display: "flex", gap: 8, fontFamily: "var(--font-mono)" }}>
              <span style={{ color: "var(--success)", width: 70 }}>
                {e.fastest_backend} {e.speedup.toFixed(0)}×
              </span>
              <span style={{ color: "var(--text-muted)", flex: 1, overflow: "hidden", whiteSpace: "nowrap", textOverflow: "ellipsis" }}>
                {e.cpu}{e.handle ? ` · ${e.handle}` : ""}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
