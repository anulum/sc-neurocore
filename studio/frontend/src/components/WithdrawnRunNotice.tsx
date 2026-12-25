// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — says above a view why the last run started in it brought nothing

import { useStudioStore } from "../stores/studio";
import { withdrawnRunText } from "../withdrawnRuns";

/**
 * Say that the outcome of the view's last run was dropped, because the settings had changed.
 *
 * The region is always there and is only filled then, so that a screen reader speaks it.
 *
 * @returns The notice, without words while there is nothing to say.
 */
export default function WithdrawnRunNotice() {
  const view = useStudioStore(({ activeTab, withdrawnRuns }) => withdrawnRuns.includes(activeTab) ? activeTab : null);
  return (
    <div role="status" data-testid="withdrawn-run" style={{
      flex: "none", color: "var(--text-primary)", fontSize: "var(--fs-body)",
      ...(view !== null && { padding: "6px 12px", borderBottom: "1px solid var(--warning)", background: "var(--bg-secondary)" }),
    }}>{view !== null && withdrawnRunText(view)}</div>
  );
}
