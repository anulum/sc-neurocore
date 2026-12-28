// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Session evidence-cart React wiring (outside App.tsx)

/**
 * Owns evidence-cart React state and the exact success-only enqueue/export
 * handlers used by guided flow and the operator workbench.
 */

import { useCallback, useRef, useState } from "react";

import { downloadBrowserArtefact } from "./browserArtefactDownload";
import { forWhoAsked } from "./personAtPage";
import {
  emptyEvidenceCart,
  type EvidenceCart,
  type EvidenceCartExportBundle,
} from "./evidenceCart";
import {
  decideAnalysisEnqueue,
  decideSimulationEnqueue,
  evidenceCartExportSatisfiesGuided,
  exportEvidenceCartWithVerification,
  queueSkipMessage,
  type QueueDecision,
} from "./evidenceCartController";
import { failureText } from "./failureText";
import { useStudioStore } from "./stores/studio";
import { STUDIO_BUSY_REFUSAL } from "./studioAnalysisState";

/** What a panel needs: the cart, the last export, and the actions. */
export interface EvidenceCartSession {
  cart: EvidenceCart;
  error: string | null;
  exportBundle: EvidenceCartExportBundle | null;
  exportSatisfiesGuided: boolean;
  /**
   * Verify and hand the cart to the browser; display failures and reject for the caller. Once the person who
   * asks has asked to sign out, nothing is saved or displayed.
   */
  exportSessionCart: () => Promise<void>;
  runAnalysisIntoCart: () => Promise<void>;
  runSimulationIntoCart: () => Promise<void>;
}

/**
 * Hold the evidence cart for as long as the reader's session lasts.
 *
 * The actions here run a job **and then decide** whether its result belongs in
 * the cart, which is why they are one call rather than two: only the caller
 * that started the run knows the source it was of, and that it succeeded.
 *
 * @returns The cart, the last export, whether the guided flow's export step is
 *   satisfied, and the three actions a panel offers.
 */
export function useEvidenceCartSession(): EvidenceCartSession {
  const [cart, setCart] = useState<EvidenceCart>(() => emptyEvidenceCart());
  // Single synchronous decision cursor; React state is its rendered projection.
  // Never enqueue or call setters inside a replayable functional state updater.
  const cartRef = useRef(cart);
  const [exportBundle, setExportBundle] = useState<EvidenceCartExportBundle | null>(null);
  const [exportItemCount, setExportItemCount] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const applyDecision = useCallback((decision: QueueDecision) => {
    if (decision.action === "skip") {
      // Shown beside the cart and announced, so in words; a failed run says nothing, for the run itself does.
      const message = queueSkipMessage(decision);
      if (message !== null) setError(message);
      return;
    }
    cartRef.current = decision.cart;
    setCart(decision.cart);
    setError(null);
  }, []);

  const exportSessionCart = useCallback(() => forWhoAsked(() => exportEvidenceCartWithVerification(cart), (result) => {
    if (!result.ok) throw new Error(result.error);
    downloadBrowserArtefact(result.blob, result.filename);
    setExportBundle(result.bundle);
    setExportItemCount(cart.items.length);
    setError(null);
  }, (error) => {
    setError(failureText(error));
    throw error;
  }), [cart]);

  const runSimulationIntoCart = useCallback(async () => {
    const beforeState = useStudioStore.getState();
    if (beforeState.isSimulating) {
      setError(STUDIO_BUSY_REFUSAL);
      return;
    }
    const { selectedModelName, sourceMode } = beforeState;
    setError(null);
    await beforeState.runSimulation();
    const afterState = useStudioStore.getState();
    // A run succeeded when it left a new result; whether that result can be
    // identified, and whether the cart holds it, is the decision's to say.
    // A failed run leaves its reason; one without either was dropped for settings that changed meanwhile.
    const runSucceeded = afterState.result !== null && afterState.result !== beforeState.result;
    applyDecision(decideSimulationEnqueue(cartRef.current, {
        result: afterState.result,
        runSucceeded,
        outdated: !runSucceeded && afterState.error === null,
        selectedModelName,
        sourceMode,
    }));
  }, [applyDecision]);

  const runAnalysisIntoCart = useCallback(async () => {
    // Re-read the store only after runFICurve resolves (it runs through runStudioAnalysisJob).
    const beforeState = useStudioStore.getState();
    if (beforeState.isSimulating) {
      setError(STUDIO_BUSY_REFUSAL);
      return;
    }
    const { selectedModelName, sourceMode } = beforeState;
    setError(null);
    await beforeState.runFICurve();
    const afterState = useStudioStore.getState();
    const after = afterState.fiResult;
    const runSucceeded = after !== null && after !== beforeState.fiResult;
    applyDecision(decideAnalysisEnqueue(cartRef.current, {
        analysisKind: "fi_curve",
        analysisResult: after,
        runSucceeded,
        selectedModelName,
        sourceMode,
    }));
  }, [applyDecision]);

  return {
    cart,
    error,
    exportBundle,
    exportSatisfiesGuided: evidenceCartExportSatisfiesGuided(
      cart,
      exportBundle,
      exportItemCount,
    ),
    exportSessionCart,
    runAnalysisIntoCart,
    runSimulationIntoCart,
  };
}
