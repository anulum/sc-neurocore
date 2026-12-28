// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio evidence cart orchestration (outside App.tsx)

/**
 * Deciding what belongs in the evidence cart, and what would be a duplicate.
 *
 * The rule this layer exists for is **identity by digest, not by shape**. Two
 * runs of the same model with the same parameters produce results of identical
 * shape and different values; comparing anything but the server's own
 * `result_sha256` would treat the second as a copy and drop it. So a run that
 * an entry of the cart holds already is skipped, whatever stood on the page
 * before it, and a run whose digest cannot be read is skipped too -- failing closed, because
 * queueing an artefact that cannot be identified puts an unverifiable entry
 * into a ledger whose whole purpose is verifiability.
 *
 * Every decision is returned with a stable reason, so the panel can say why a
 * successful run did not reach the cart; `queueSkipMessage` says it in words. Nothing here mutates the cart or
 * touches the store; `App.tsx` stays composition only.
 */

import type { SimulateResponse } from "./api/client";
import {
  analysisCartDraft,
  buildEvidenceCartExport,
  enqueueEvidenceCartArtefact,
  evidenceCartExportFilename,
  evidenceCartExportToBlob,
  simulationCartDraft,
  verifyEvidenceCartExportRoundTrip,
  type EvidenceCart,
  type EvidenceCartExportBundle,
  type EvidenceCartItemKind,
} from "./evidenceCart";
import { canonicalSealText } from "./evidenceSeal";
import { analysisResultIdentity, holdsAnalysis } from "./evidenceCartIdentity";

/** What the store reports after a simulation run. */
export interface SimulationQueueInput {
  /** True when the store reports the last run completed successfully. */
  runSucceeded: boolean;
  /** True when the settings changed during the run, so the page dropped its outcome. */
  outdated?: boolean;
  sourceMode: "model" | "ode";
  selectedModelName: string;
  result: SimulateResponse | null;
}

/** What the store reports after an analysis run. */
export interface AnalysisQueueInput {
  runSucceeded: boolean;
  sourceMode: "model" | "ode";
  selectedModelName: string;
  /** Only the analysis kind that just succeeded. */
  analysisKind: "fi_curve" | "bifurcation" | "sensitivity" | "heatmap" | "other";
  /** Exact successful analysis payload (not a bag of all store fields). */
  analysisResult: unknown;
}

/** Every reason a finished run is not queued, as a stable code a test can name. */
export const QUEUE_SKIP_REASONS = [
  "simulation_run_failed",
  "simulation_outdated",
  "simulation_in_cart",
  "simulation_result_identity_invalid",
  "analysis_run_failed",
  "analysis_in_cart",
  "analysis_result_identity_invalid",
  "entry_refused",
] as const;

/** Why a finished run was not queued. */
export type QueueSkipReason = (typeof QUEUE_SKIP_REASONS)[number];

/** A skipped run: its reason, and for an entry the cart refused, the cart's own words. */
export interface QueueSkip {
  reason: QueueSkipReason;
  detail?: string;
}

/** The cart with the artefact queued, or the reason it was not. */
export type QueueDecision =
  | { action: "enqueue"; cart: EvidenceCart; kind: EvidenceCartItemKind }
  | ({ action: "skip"; cart: EvidenceCart } & QueueSkip);

/** What follows "The run finished," or "The analysis finished," when a result cannot be identified. */
const UNIDENTIFIABLE_RESULT =
  "but its result carries no readable digest, so it was not added to the evidence cart: "
  + "an entry the cart cannot identify could not be verified.";

/** What follows "The run finished." or "The analysis finished." when the cart needs no second copy. */
const HELD_RESULT = "The evidence cart holds its result already, so it was not added again.";

/**
 * Say in words why a finished run was not queued, or nothing.
 *
 * What this returns is shown beside the cart and announced to a screen
 * reader, so no reason reaches it as a code. A failed run says nothing here,
 * because the run reports its own failure.
 *
 * @param skip - The reason, with the cart's own words for a refused entry.
 * @returns The sentence, or `null` when there is nothing to say.
 */
export function queueSkipMessage(skip: QueueSkip): string | null {
  switch (skip.reason) {
    case "simulation_run_failed":
    case "analysis_run_failed":
      return null;
    case "simulation_outdated":
      return "The settings changed during the run, so its result was not added to the evidence cart. "
        + "Start it again for the settings now on the page.";
    case "simulation_in_cart":
      return `The run finished. ${HELD_RESULT}`;
    case "analysis_in_cart":
      return `The analysis finished. ${HELD_RESULT}`;
    case "simulation_result_identity_invalid":
      return `The run finished, ${UNIDENTIFIABLE_RESULT}`;
    case "analysis_result_identity_invalid":
      return `The analysis finished, ${UNIDENTIFIABLE_RESULT}`;
    case "entry_refused": {
      const detail = skip.detail?.trim() ?? "";
      const said = "The result was not added to the evidence cart.";
      if (detail.length === 0) return said;
      return `${said} ${detail}${detail.endsWith(".") ? "" : "."}`;
    }
  }
}

/**
 * Identify a simulation result by what it contains.
 *
 * The server's own `result_sha256` is the identity. Two traces of the same
 * shape with different values must not collide, and only a digest over the
 * values distinguishes them.
 *
 * @param result - The untrusted HTTP result, or `null` when there is none.
 * @returns The server's 64-character lowercase hexadecimal digest, or `null`
 *   for absent or malformed metadata. This validates syntax, not authenticity. A result
 *   without a digest is unidentifiable, and the callers treat that as a reason
 *   to skip rather than a reason to queue.
 */
export function simulationResultIdentity(result: unknown): string | null {
  if (typeof result !== "object" || result === null || Array.isArray(result)
    || !("run_metadata" in result)) {
    return null;
  }
  const metadata = result.run_metadata;
  if (typeof metadata !== "object" || metadata === null || Array.isArray(metadata)
    || !("result_sha256" in metadata)) {
    return null;
  }
  const digest = metadata.result_sha256;
  return typeof digest === "string" && /^[0-9a-f]{64}$/.test(digest) ? digest : null;
}

/**
 * Decide whether a finished simulation belongs in the cart.
 *
 * The digest of a simulation covers the experiment it is of, so it is enough to
 * tell one run from another.
 *
 * @param cart - The cart as it stands.
 * @param input - What the store reports about the run.
 * @returns The new cart, or the reason nothing was queued.
 */
export function decideSimulationEnqueue(
  cart: EvidenceCart,
  input: SimulationQueueInput,
): QueueDecision {
  if (!input.runSucceeded || input.result === null) {
    return { action: "skip", reason: input.outdated === true ? "simulation_outdated" : "simulation_run_failed", cart };
  }
  const digest = simulationResultIdentity(input.result);
  if (digest === null) {
    return { action: "skip", reason: "simulation_result_identity_invalid", cart };
  }
  if (cart.items.some(({ kind, payload }) => kind === "simulation" && simulationResultIdentity(payload) === digest)) {
    return { action: "skip", reason: "simulation_in_cart", cart };
  }
  const sourceName =
    input.sourceMode === "ode"
      ? "ode"
      : input.selectedModelName.trim() || "unknown-model";
  const queued = enqueueEvidenceCartArtefact(
    cart,
    simulationCartDraft(sourceName, {
      ...input.result,
      model_name: input.result.model_name ?? sourceName,
      source_mode: input.sourceMode,
    }),
  );
  if (!queued.ok) {
    return { action: "skip", reason: "entry_refused", detail: queued.error, cart };
  }
  return { action: "enqueue", cart: queued.cart, kind: "simulation" };
}

/**
 * Decide whether a finished analysis belongs in the cart.
 *
 * The payload queued is the analysis that just succeeded, not a snapshot of
 * every analysis field the store happens to hold: a cart entry should be one
 * result, identifiable by its own digest.
 *
 * @param cart - The cart as it stands.
 * @param input - What the store reports about the run.
 * @returns The new cart, or the reason nothing was queued. An analysis whose
 *   identity cannot be read is skipped rather than queued unidentified.
 */
export function decideAnalysisEnqueue(
  cart: EvidenceCart,
  input: AnalysisQueueInput,
): QueueDecision {
  if (!input.runSucceeded || input.analysisResult === null || input.analysisResult === undefined) {
    return { action: "skip", reason: "analysis_run_failed", cart };
  }
  if (analysisResultIdentity(input.analysisResult) === null) {
    return { action: "skip", reason: "analysis_result_identity_invalid", cart };
  }
  if (cart.items.some(({ kind, payload }) => kind === "analysis" && holdsAnalysis(payload, input.analysisResult))) {
    return { action: "skip", reason: "analysis_in_cart", cart };
  }
  const sourceName =
    input.sourceMode === "ode"
      ? "ode"
      : input.selectedModelName.trim() || "unknown-model";
  const queued = enqueueEvidenceCartArtefact(
    cart,
    analysisCartDraft(sourceName, {
      analysis_kind: input.analysisKind,
      result: input.analysisResult,
      source_mode: input.sourceMode,
      source_name: sourceName,
    }),
  );
  if (!queued.ok) {
    return { action: "skip", reason: "entry_refused", detail: queued.error, cart };
  }
  return { action: "enqueue", cart: queued.cart, kind: "analysis" };
}

/**
 * Whether the guided flow's export step is satisfied by what has been exported.
 *
 * Counts, ordered identities, metadata and payloads must match the exported
 * snapshot. Same-count replacements are not already exported. This is a local
 * freshness check; cryptographic verification remains in the export operation.
 *
 * @param cart - The cart as it stands.
 * @param lastExport - The last bundle built, if any.
 * @param exportItemCount - How many items the cart held when it was built.
 * @returns Whether the step is satisfied.
 */
export function evidenceCartExportSatisfiesGuided(
  cart: EvidenceCart,
  lastExport: EvidenceCartExportBundle | null,
  exportItemCount: number | null,
): boolean {
  if (lastExport === null || exportItemCount === null) {
    return false;
  }
  if (cart.items.length === 0 || exportItemCount !== cart.items.length
    || lastExport.entry_count !== cart.items.length || lastExport.entries.length !== cart.items.length) return false;
  try {
    return cart.items.every((item, index) => {
      const entry = lastExport.entries[index];
      return entry?.id === item.id && item.kind === entry.kind
        && item.classification === entry.classification && item.label === entry.label
        && item.queuedAtUtc === entry.queued_at_utc && (item.sourceName ?? null) === entry.source_name
        && canonicalSealText(item.payload) === canonicalSealText(entry.payload);
    });
  } catch { return false; }
}

/**
 * Build the export and check it before handing it over.
 *
 * The verification is not ceremony: the bundle is what someone else will check
 * later, and a bundle that fails its own round-trip should never reach a
 * downloads folder where it looks like evidence.
 *
 * @param cart - The cart to export.
 * @param options - An export timestamp, for reproducible tests.
 * @returns The bundle with its bytes and filename, or the reason there is
 *   none.
 */
export async function exportEvidenceCartWithVerification(
  cart: EvidenceCart,
  options: { exportedAtUtc?: string } = {},
): Promise<
  | { ok: true; bundle: EvidenceCartExportBundle; blob: Blob; filename: string }
  | { ok: false; error: string }
> {
  const bundle = await buildEvidenceCartExport(cart, options);
  if ("error" in bundle) {
    return { ok: false, error: bundle.error };
  }
  const verified = await verifyEvidenceCartExportRoundTrip(bundle);
  if (!verified.ok) {
    return { ok: false, error: verified.error };
  }
  return {
    ok: true,
    bundle,
    blob: evidenceCartExportToBlob(bundle),
    filename: evidenceCartExportFilename(bundle),
  };
}
