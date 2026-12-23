// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — says beside a plot that the page has moved on

import { useEffect, useState } from "react";

import { OUTDATED_RESULT } from "../studioResultInputs";

/** An edited experiment is run again by itself; its trace is not called outdated during that time. */
const RENEWAL_MS = 1_000;

/**
 * Say above the plot that its result was computed with other settings.
 *
 * It is mounted while that is so, and speaks once it has been so for a moment.
 *
 * @returns The notice.
 */
export default function OutdatedResultNotice() {
  const [shown, setShown] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => { setShown(true); }, RENEWAL_MS);
    return () => { clearTimeout(timer); };
  }, []);
  return (
    <div role="status" data-testid="outdated-result" style={{
      flex: "none", color: "var(--text-primary)", fontSize: "var(--fs-body)",
      ...(shown && { padding: "6px 12px", borderBottom: "1px solid var(--warning)", background: "var(--bg-secondary)" }),
    }}>{shown && OUTDATED_RESULT}</div>
  );
}
