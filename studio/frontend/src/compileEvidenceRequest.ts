// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Replayable compiler evidence requests

import type { StudioEvidenceBundleRequest } from "./api/types";
import type { StudioState } from "./stores/studioTypes";

/**
 * Build an export from the compiler result and the source it actually bound.
 *
 * @param state - The current native graph or RTL with its submitted request.
 * @returns The bundle request, or null when there is no replayable result.
 */
export function compileEvidenceRequest(
  state: Pick<StudioState, "irResult" | "compileTraceability" | "compiledRtlReplay">,
): StudioEvidenceBundleRequest | null {
  const { irResult, compileTraceability: trace, compiledRtlReplay } = state;
  const request: StudioEvidenceBundleRequest = {
    audit_limit: 100,
    analysis_results: [],
    command_replay: null,
    default_flow_attestations: [],
    default_flow_runs: [],
    include_audit: true,
    job_ids: [],
    model_scan_results: [],
    project_name: null,
    simulation_results: [],
    weight_restore_results: [],
    weight_restore_attach_results: [],
  };
  if (irResult?.valid && irResult.source_present) {
    request.command_replay = {
      method: "POST",
      route: "/api/ir/replay",
      body: { ir_text: irResult.ir_text },
      expected_source_graph_sha256: irResult.source_graph_sha256,
      note: "Recompile bound equation source and require identical native graph.",
    };
    request.job_ids = [irResult.studio_job_receipt.job_id];
    return request;
  }
  if (trace === null || compiledRtlReplay === null) return null;
  request.command_replay = {
    method: "POST",
    ...compiledRtlReplay,
    note: `compile trace ${trace.traceability_sha256}`,
    source_payload_sha256: trace.input_sha256,
    expected_rtl_sha256: trace.output.rtl_sha256,
  };
  return request;
}
