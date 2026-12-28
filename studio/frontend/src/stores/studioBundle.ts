// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Evidence bundle asynchronous ownership

import { createStudioEvidenceBundle } from "../api/client";
import { evidenceBundleSurfaceKeys, adminEvidenceBundleCreatedState,
  scopedEvidenceBundleCreatedState, type EvidenceBundleSurface } from "../evidenceBundles";
import { studioBundleContextKey as surfaceKey } from "../studioBundleContext";
import { readAgain } from "./studioReadAgain";
import type { StudioState } from "./studioTypes";
import { failureText } from "../failureText";

/**
 * Export one surface, accepting completion only while it remains current.
 *
 * Each slot owns its loading flag independently. Reruns withdraw old completion;
 * stale results or failures cannot restore it after source invalidation. A bundle
 * that was made stays also when the jobs cannot be read again afterwards. Admin
 * exports do not depend on the experiment selected on another panel.
 *
 * @param surface - Surface receiving the bundle.
 * @param request - Explicit evidence collection request.
 * @param get - Read live state across both export and operator-refresh awaits.
 * @param set - Apply owned patches without replacing unrelated state.
 */
export async function runStoreBundle(
  surface: EvidenceBundleSurface, request: Parameters<StudioState["createEvidenceBundle"]>[0],
  get: () => StudioState, set: (patch: Partial<StudioState>) => void,
): Promise<void> {
  const keys = surface === "admin" ? { bundle: "evidenceBundle", error: "evidenceBundleError", loading: "evidenceBundleLoading" } as const
    : evidenceBundleSurfaceKeys(surface);
  if (get()[keys.loading]) return;
  const bundleContexts = { ...get().bundleContexts, [surface]: undefined };
  set({ [keys.bundle]: null, [keys.error]: null, [keys.loading]: true, bundleContexts });
  let key: string | null = null;
  try {
    key = surfaceKey(surface, get());
    const bundle = await createStudioEvidenceBundle(request);
    const again = await readAgain("The evidence bundle was made");
    if (surfaceKey(surface, get()) !== key) { set({ [keys.loading]: false, [keys.error]: "The workspace changed during export. Export again for the current workspace." }); return; }
    set({ ...(surface === "admin" ? adminEvidenceBundleCreatedState(bundle) : scopedEvidenceBundleCreatedState(surface, bundle)),
      ...again.patch, [keys.error]: again.note,
      bundleContexts: { ...get().bundleContexts,
        [surface]: { key, bundleId: bundle.bundle_id, jobId: bundle.job_id } },
    });
  } catch (error: unknown) {
    let failure = error;
    try {
      if (key !== null && surfaceKey(surface, get()) !== key) { set({ [keys.loading]: false, [keys.error]: "The workspace changed during export. Export again for the current workspace." }); return; }
    } catch (currentInputError: unknown) { failure = currentInputError; }
    set({ [keys.loading]: false, [keys.error]: failureText(failure) });
  }
}
