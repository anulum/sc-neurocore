// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Whether a compiled catalogue model may go to its place-and-route terminal

import type { CompileTraceability, ModelCosimReport } from "./api/client";
import { hasCosimParity, sameSha256 } from "./cosimVerdict";

/** The targets with a place-and-route terminal for a selected model's RTL. */
const MODEL_ROUTE_TARGETS: ReadonlySet<string> = new Set(["ice40", "ecp5"]);

/**
 * Say why a compiled and co-simulated model may not be routed, if it may not.
 *
 * Routing binds the synthesis to the RTL the co-simulation proved: the report
 * must establish parity, and it must be about the RTL the compile produced,
 * which both records name by its digest.
 * Only targets with a place-and-route terminal are accepted.
 *
 * @param compile - The traceability of the model's compiled RTL.
 * @param cosim - The co-simulation report for that model.
 * @param target - The chosen synthesis target.
 * @returns The refusal to show, or `null` when the model may be routed.
 */
export function modelRouteRefusal(
  compile: CompileTraceability, cosim: ModelCosimReport, target: string,
): string | null {
  if (!hasCosimParity(cosim) || !sameSha256(cosim.rtl.source_sha256, compile.output.rtl_sha256)) {
    return "Selected RTL does not have current bit-exact co-simulation parity.";
  }
  if (!MODEL_ROUTE_TARGETS.has(target)) {
    return `Target ${target} has no selected-RTL place-and-route terminal.`;
  }
  return null;
}
