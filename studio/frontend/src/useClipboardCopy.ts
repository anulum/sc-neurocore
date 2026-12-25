// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — copying a text and saying what became of it

import { useState } from "react";

/** How the last attempt ended; `manual` when the reader has to copy the text themself. */
export type CopyStatus = "idle" | "copying" | "copied" | "manual";

/**
 * Copy a text, and know whether it was copied.
 *
 * A browser may have no clipboard for this page, or refuse to write to it later; both leave the text to the reader.
 * The parent keys the control by the text, so that a late reply does not speak for another one.
 *
 * @param text - What to copy.
 * @returns How the last attempt ended, and the attempt itself.
 */
export function useClipboardCopy(text: string): { status: CopyStatus; copy: () => Promise<void> } {
  const [status, setStatus] = useState<CopyStatus>("idle");
  return {
    status,
    copy: async () => {
      setStatus("copying");
      try {
        await navigator.clipboard.writeText(text);
        setStatus("copied");
      } catch {
        setStatus("manual");
      }
    },
  };
}
