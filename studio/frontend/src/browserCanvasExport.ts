// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio browser canvas export helper

/**
 * Saving the plot on screen as an image.
 *
 * The canvas is selected from the document rather than passed in, because the
 * plot components do not hold a ref to it and adding one to reach this call
 * would put an export concern into every plot. That is a trade, and the cost is
 * that this only works when exactly one canvas is on screen -- which is the
 * Studio's layout.
 */

import { clickDownloadLink } from "./browserArtefactDownload";

/** What the exported image is saved as. */
export const STUDIO_CANVAS_PNG_FILENAME = "sc_neurocore_plot.png";

/**
 * Save the plot on screen as a PNG.
 *
 * @returns Whether there was a canvas to save. `false` is not an error:
 *   a panel with no plot yet has nothing to export, and the caller shows
 *   that rather than a failure.
 */
export function downloadCanvasPng(): boolean {
  const canvas = document.querySelector("canvas");
  if (canvas === null) return false;
  clickDownloadLink(canvas.toDataURL("image/png"), STUDIO_CANVAS_PNG_FILENAME);
  return true;
}
